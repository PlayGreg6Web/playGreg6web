'use strict';

// Bounded LRU CPU shadow-buffer storage for device-loss recovery replay
// (Wave-10 Track 1 / Issue #2293, refs #1077).
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuReplayShadows) and Node.js CommonJS (module.exports).
//
// Keeps bounded CPU shadow copies of small/medium COPY_DST buffers so `replayRecordedResources()`
// can restore buffer contents onto a recovered GPUDevice without retaining unbounded host RAM.
// Evicting shadows is strictly lossless: live VRAM buffers are untouched; only redundant CPU
// recovery copies are reclaimed under memory pressure.
//
// A buffer evicted to fit the total budget is marked unshadowed and is not shadowed again
// until it is destroyed or the store is cleared (device loss). Re-creating its shadow on the
// next write would evict another buffer, so a working set over budget reallocated a full
// shadow on every write. Unshadowed buffers come back zeroed after a device loss.

(function (root) {
  const DEFAULT_MAX_ENTRY_BYTES = 2 * 1024 * 1024; // 2 MiB per buffer shadow
  const DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024; // 64 MiB total shadow budget
  const MAX_TRACKED_STAGING_IDS = 65536;
  const MAX_TRACKED_UNSHADOWED_IDS = 65536;

  // WebGPU GPUBufferUsage bitmasks for classifying upload/staging vs GPU-bindable buffers.
  const BUFFER_USAGE = Object.freeze({
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200,
  });

  const BUFFER_USAGE_STAGING_MAP = BUFFER_USAGE.MAP_READ | BUFFER_USAGE.MAP_WRITE;
  const BUFFER_USAGE_GPU_BINDABLE =
    BUFFER_USAGE.INDEX |
    BUFFER_USAGE.VERTEX |
    BUFFER_USAGE.UNIFORM |
    BUFFER_USAGE.STORAGE |
    BUFFER_USAGE.INDIRECT;

  /**
   * True when `usage` denotes a pure staging / upload / readback / copy-only buffer that
   * does not need CPU shadow mirroring for device-loss recovery:
   *   - has `MAP_WRITE` or `MAP_READ`, OR
   *   - has no GPU-bindable usage (`VERTEX | INDEX | UNIFORM | STORAGE | INDIRECT`).
   *
   * Returns `false` when `usage` is omitted / non-numeric so legacy callers that do not
   * supply usage flags continue mirroring writes as before.
   *
   * @param {number | null | undefined} usage
   * @returns {boolean}
   */
  function isStagingOnlyBufferUsage(usage) {
    if (typeof usage !== 'number' || !Number.isFinite(usage)) {
      return false;
    }
    const bits = usage >>> 0;
    return (
      (bits & BUFFER_USAGE_STAGING_MAP) !== 0 ||
      (bits & BUFFER_USAGE_GPU_BINDABLE) === 0
    );
  }

  function assertPositiveInteger(value, name) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got ${value}`);
    }
    return value;
  }

  function sanitizeNonNegativeInteger(value, fallback = 0) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.floor(value);
  }

  /**
   * Measure the CPU byte footprint of a shadow entry.
   * Supports both standard `{ data: Uint8Array, dirtyEnd: number }` entries and raw
   * `Uint8Array` / `ArrayBufferView` entries for backward compatibility.
   *
   * @param {object | Uint8Array | null | undefined} entry
   * @returns {number}
   */
  function getShadowEntryByteLength(entry) {
    if (!entry) {
      return 0;
    }
    if (entry instanceof Uint8Array) {
      return entry.byteLength;
    }
    if (entry.data && typeof entry.data.byteLength === 'number') {
      return entry.data.byteLength;
    }
    if (typeof entry.byteLength === 'number') {
      return entry.byteLength;
    }
    return 0;
  }

  /**
   * Compute the 4-byte-aligned replay write length for WebGPU `queue.writeBuffer()`.
   *
   * @param {{ data?: Uint8Array, dirtyEnd?: number } | Uint8Array | null | undefined} shadow
   * @returns {number}
   */
  function computeShadowWriteLength(shadow) {
    if (!shadow) {
      return 0;
    }
    const data = shadow instanceof Uint8Array ? shadow : shadow.data;
    if (!data || typeof data.byteLength !== 'number' || data.byteLength < 4) {
      return 0;
    }
    const maxLen = data.byteLength - (data.byteLength % 4);
    const dirtyEnd =
      shadow instanceof Uint8Array
        ? data.byteLength
        : typeof shadow.dirtyEnd === 'number' && Number.isFinite(shadow.dirtyEnd)
          ? Math.max(0, Math.min(data.byteLength, Math.floor(shadow.dirtyEnd)))
          : data.byteLength;
    if (dirtyEnd <= 0) {
      return 0;
    }
    const aligned = dirtyEnd + ((4 - (dirtyEnd % 4)) % 4);
    return Math.min(aligned, maxLen);
  }

  /**
   * Immediately drop the backing Uint8Array/ArrayBuffer reference from a retired
   * shadow entry object so GC can reclaim CPU RAM even if a caller briefly held the entry.
   *
   * @param {object | Uint8Array | null | undefined} entry
   */
  function releaseEntryData(entry) {
    if (entry && typeof entry === 'object' && !(entry instanceof Uint8Array)) {
      entry.data = null;
      entry.dirtyEnd = 0;
    }
  }

  /**
   * Extract a zero-copy `Uint8Array` view over `srcBytes` (`Uint8Array`, `ArrayBufferView`,
   * or `ArrayBuffer`). Returns `null` for unsupported inputs.
   *
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} srcBytes
   * @returns {Uint8Array | null}
   */
  function coerceUint8View(srcBytes) {
    if (srcBytes instanceof Uint8Array) {
      return srcBytes;
    }
    if (ArrayBuffer.isView(srcBytes)) {
      return new Uint8Array(srcBytes.buffer, srcBytes.byteOffset, srcBytes.byteLength);
    }
    if (srcBytes instanceof ArrayBuffer) {
      return new Uint8Array(srcBytes);
    }
    return null;
  }

  /**
   * Bounded LRU CPU shadow-buffer store for device-loss recovery replay.
   */
  class WgpuReplayShadows {
    /**
     * @param {{
     *   maxEntryBytes?: number,
     *   maxTotalBytes?: number,
     *   onBytesChanged?: (deltaBytes: number, totalBytes: number) => void,
     *   warn?: (message: string) => void,
     * }} [options]
     */
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('WgpuReplayShadows options must be an object');
      }
      const opts = options || {};

      const maxEntryBytes =
        opts.maxEntryBytes !== undefined
          ? assertPositiveInteger(opts.maxEntryBytes, 'maxEntryBytes')
          : DEFAULT_MAX_ENTRY_BYTES;
      const defaultTotal = Math.max(maxEntryBytes, DEFAULT_MAX_TOTAL_BYTES);
      const maxTotalBytes =
        opts.maxTotalBytes !== undefined
          ? assertPositiveInteger(opts.maxTotalBytes, 'maxTotalBytes')
          : defaultTotal;

      this._maxEntryBytes = maxEntryBytes;
      this._maxTotalBytes = maxTotalBytes;
      this._onBytesChanged =
        typeof opts.onBytesChanged === 'function' ? opts.onBytesChanged : null;
      this._warn =
        typeof opts.warn === 'function'
          ? opts.warn
          : typeof console !== 'undefined' && typeof console.warn === 'function'
            ? (message) => console.warn(message)
            : null;

      // Map insertion order implements O(1) LRU (oldest key first, MRU key last).
      this._entries = new Map();
      this._stagingBufferIds = new Set();
      // Buffers evicted for the total budget; writes to them are skipped (see header).
      this._unshadowedIds = new Set();
      this._budgetUnshadowLogged = false;
      this._hasMru = false;
      this._mruBufferId = undefined;
      this._totalBytes = 0;
      this._peakBytes = 0;
      this._evictions = 0;
      this._trimmedCount = 0;
      this._trimmedBytes = 0;
      this._writes = 0;
      this._bytesWritten = 0;
      this._skippedOversized = 0;
      this._skippedStagingWrites = 0;
      this._budgetUnshadowed = 0;
      this._unshadowedWritesSkipped = 0;
      this._reallocs = 0;
      this._destroyed = false;
    }

    get destroyed() {
      return this._destroyed;
    }

    get size() {
      return this._entries.size;
    }

    get totalBytes() {
      return this._totalBytes;
    }

    get maxEntryBytes() {
      return this._maxEntryBytes;
    }

    get maxTotalBytes() {
      return this._maxTotalBytes;
    }

    get evictions() {
      return this._evictions;
    }

    get skippedStagingWrites() {
      return this._skippedStagingWrites;
    }

    /**
     * True when `bufferId` was evicted for the total budget and is no longer shadowed.
     *
     * @param {number | string} bufferId
     * @returns {boolean}
     */
    isUnshadowed(bufferId) {
      return this._unshadowedIds.has(bufferId);
    }

    /**
     * Register a buffer's WebGPU usage flags at creation time so subsequent `recordWrite` /
     * `recordWriteView` calls can skip pure staging/upload buffers with zero allocations.
     *
     * @param {number | string} bufferId
     * @param {number} usage
     * @param {number} [_byteSize]
     * @returns {boolean} True if shadow-eligible, false if skipped as staging-only or invalid.
     */
    recordCreateBuffer(bufferId, usage, _byteSize) {
      if (
        this._destroyed ||
        bufferId === undefined ||
        bufferId === null ||
        Number.isNaN(bufferId)
      ) {
        return false;
      }
      this._unshadowedIds.delete(bufferId);
      if (isStagingOnlyBufferUsage(usage)) {
        if (this._entries.has(bufferId)) {
          this.delete(bufferId);
        }
        if (
          this._stagingBufferIds.size >= MAX_TRACKED_STAGING_IDS &&
          !this._stagingBufferIds.has(bufferId)
        ) {
          const oldestId = this._stagingBufferIds.values().next().value;
          this._stagingBufferIds.delete(oldestId);
        }
        this._stagingBufferIds.add(bufferId);
        return false;
      }
      this._stagingBufferIds.delete(bufferId);
      return true;
    }

    /**
     * Returns true if `bufferId` was registered via `recordCreateBuffer` as staging-only.
     *
     * @param {number | string} bufferId
     * @returns {boolean}
     */
    isStagingBuffer(bufferId) {
      return this._stagingBufferIds.has(bufferId);
    }

    _isValidWriteTarget(bufferId, offset) {
      return (
        bufferId !== undefined &&
        bufferId !== null &&
        !Number.isNaN(bufferId) &&
        typeof offset === 'number' &&
        Number.isSafeInteger(offset) &&
        offset >= 0
      );
    }

    _shouldSkipStagingWrite(bufferId, bufferUsage) {
      if (bufferUsage !== undefined && bufferUsage !== null) {
        return isStagingOnlyBufferUsage(bufferUsage);
      }
      return this._stagingBufferIds.size > 0 && this._stagingBufferIds.has(bufferId);
    }

    _noteSkippedStagingWrite(bufferId, bufferUsage) {
      if (this._entries.has(bufferId)) {
        const wasTrackedStaging = this._stagingBufferIds.has(bufferId);
        this.delete(bufferId);
        if (wasTrackedStaging && (bufferUsage === undefined || bufferUsage === null)) {
          this._stagingBufferIds.add(bufferId);
        }
      }
      this._skippedStagingWrites += 1;
    }

    /**
     * Backing LRU Map (`bufferId -> { data: Uint8Array, dirtyEnd: number }`).
     */
    get map() {
      return this._entries;
    }

    has(bufferId) {
      return this._entries.has(bufferId);
    }

    get(bufferId) {
      return this._entries.get(bufferId);
    }

    entries() {
      return this._entries.entries();
    }

    keys() {
      return this._entries.keys();
    }

    values() {
      return this._entries.values();
    }

    [Symbol.iterator]() {
      return this._entries.entries();
    }

    /**
     * Return the 4-byte-aligned replay write length for a shadow entry or buffer ID.
     *
     * @param {number | object} shadowOrId
     * @returns {number}
     */
    getWriteLength(shadowOrId) {
      if (shadowOrId && typeof shadowOrId === 'object') {
        return computeShadowWriteLength(shadowOrId);
      }
      return computeShadowWriteLength(this._entries.get(shadowOrId));
    }

    /**
     * Record a partial or full write to `bufferId` at byte `offset` from `srcBytes`.
     *
     * When `bufferByteSize` is supplied (known GPU buffer size), the shadow allocates up to
     * `bufferByteSize` bytes and clamps the write to `bufferByteSize - offset`. When omitted,
     * the shadow grows on demand up to `min(maxEntryBytes, maxTotalBytes)`.
     *
     * @param {number | string} bufferId
     * @param {number} offset
     * @param {Uint8Array | ArrayBufferView | ArrayBuffer} srcBytes
     * @param {number} [bufferByteSize]
     * @param {number} [bufferUsage]
     * @returns {boolean} True if recorded, false if skipped (empty, invalid, staging-only, or oversized).
     */
    recordWrite(bufferId, offset, srcBytes, bufferByteSize, bufferUsage) {
      if (this._destroyed || !this._isValidWriteTarget(bufferId, offset)) {
        return false;
      }
      if (this._shouldSkipStagingWrite(bufferId, bufferUsage)) {
        if (
          srcBytes &&
          (srcBytes instanceof Uint8Array ||
            ArrayBuffer.isView(srcBytes) ||
            srcBytes instanceof ArrayBuffer) &&
          srcBytes.byteLength > 0
        ) {
          this._noteSkippedStagingWrite(bufferId, bufferUsage);
        }
        return false;
      }
      const srcView = coerceUint8View(srcBytes);
      if (!srcView || srcView.byteLength === 0) {
        return false;
      }
      return this._recordWriteSlice(
        bufferId,
        offset,
        srcView.buffer,
        srcView.byteOffset,
        srcView.byteLength,
        bufferByteSize,
        srcView,
        bufferUsage
      );
    }

    /**
     * Fast path for recording directly from a command-stream `ArrayBuffer` slice without
     * allocating an intermediate copy before range validation.
     *
     * @param {number | string} bufferId
     * @param {number} offset
     * @param {number} bufferByteSize
     * @param {ArrayBufferLike} srcBuffer
     * @param {number} srcByteOffset
     * @param {number} srcByteLength
     * @param {number} [bufferUsage]
     * @returns {boolean}
     */
    recordWriteView(
      bufferId,
      offset,
      bufferByteSize,
      srcBuffer,
      srcByteOffset,
      srcByteLength,
      bufferUsage
    ) {
      if (
        this._destroyed ||
        !this._isValidWriteTarget(bufferId, offset) ||
        !srcBuffer ||
        typeof srcByteLength !== 'number' ||
        !Number.isSafeInteger(srcByteLength) ||
        srcByteLength <= 0
      ) {
        return false;
      }
      if (this._shouldSkipStagingWrite(bufferId, bufferUsage)) {
        this._noteSkippedStagingWrite(bufferId, bufferUsage);
        return false;
      }
      return this._recordWriteSlice(
        bufferId,
        offset,
        srcBuffer,
        srcByteOffset,
        srcByteLength,
        bufferByteSize,
        null,
        bufferUsage
      );
    }

    _evictLruForAdditionalBytes(additionalBytes, protectId) {
      if (additionalBytes <= 0 || this._totalBytes + additionalBytes <= this._maxTotalBytes) {
        return;
      }
      const projectedBytes = this._totalBytes + additionalBytes;
      if (projectedBytes > this._peakBytes) {
        this._peakBytes = projectedBytes;
      }
      const target = Math.max(0, this._maxTotalBytes - additionalBytes);
      const entries = this._entries;
      for (const [oldestId, oldest] of entries) {
        if (this._totalBytes <= target) {
          break;
        }
        if (oldestId === protectId) {
          continue;
        }
        this._evictForBudget(oldestId, oldest);
      }
    }

    _evictForBudget(bufferId, entry) {
      this._entries.delete(bufferId);
      if (this._hasMru && this._mruBufferId === bufferId) {
        this._hasMru = false;
        this._mruBufferId = undefined;
      }
      const byteLen = getShadowEntryByteLength(entry);
      releaseEntryData(entry);
      this._totalBytes = Math.max(0, this._totalBytes - byteLen);
      this._evictions += 1;

      const unshadowed = this._unshadowedIds;
      if (unshadowed.size >= MAX_TRACKED_UNSHADOWED_IDS) {
        unshadowed.delete(unshadowed.values().next().value);
      }
      unshadowed.add(bufferId);
      this._budgetUnshadowed += 1;
      if (!this._budgetUnshadowLogged) {
        this._budgetUnshadowLogged = true;
        if (this._warn !== null) {
          try {
            this._warn(
              `[wgpu_replay_shadows] shadow budget full (${this._maxTotalBytes} bytes): ` +
                'evicted buffers stop being shadowed and come back zeroed after a device loss ' +
                '(count: replayShadows.budgetUnshadowed)'
            );
          } catch (_) {
            // Logging must never interrupt shadow recording.
          }
        }
      }
    }

    _recordWriteSlice(
      bufferId,
      offset,
      srcBuffer,
      srcByteOffset,
      srcByteLength,
      bufferByteSize,
      srcView = null,
      bufferUsage = undefined
    ) {
      if (
        this._destroyed ||
        bufferId === undefined ||
        bufferId === null ||
        Number.isNaN(bufferId) ||
        typeof offset !== 'number' ||
        !Number.isSafeInteger(offset) ||
        offset < 0 ||
        !srcBuffer ||
        typeof srcBuffer.byteLength !== 'number' ||
        typeof srcByteOffset !== 'number' ||
        !Number.isSafeInteger(srcByteOffset) ||
        srcByteOffset < 0 ||
        typeof srcByteLength !== 'number' ||
        !Number.isSafeInteger(srcByteLength) ||
        srcByteLength <= 0
      ) {
        return false;
      }
      if (this._shouldSkipStagingWrite(bufferId, bufferUsage)) {
        this._noteSkippedStagingWrite(bufferId, bufferUsage);
        return false;
      }
      if (this._unshadowedIds.size > 0 && this._unshadowedIds.has(bufferId)) {
        this._unshadowedWritesSkipped += 1;
        return false;
      }

      const effectiveEntryCap = Math.min(this._maxEntryBytes, this._maxTotalBytes);
      const hasExplicitSize = bufferByteSize !== undefined && bufferByteSize !== null;
      let targetAllocSize = 0;
      let copyLen = srcByteLength;

      if (hasExplicitSize) {
        if (
          typeof bufferByteSize !== 'number' ||
          !Number.isSafeInteger(bufferByteSize) ||
          bufferByteSize < 4 ||
          offset >= bufferByteSize
        ) {
          return false;
        }
        if (bufferByteSize > effectiveEntryCap) {
          // Drop any stale smaller shadow for this ID so recovery never replays outdated bytes.
          if (this._entries.has(bufferId)) {
            this.delete(bufferId);
          }
          this._skippedOversized += 1;
          return false;
        }
        targetAllocSize = bufferByteSize;
        copyLen = Math.min(srcByteLength, bufferByteSize - offset);
        if (copyLen <= 0) {
          return false;
        }
      } else {
        const requiredEnd = offset + srcByteLength;
        if (!Number.isSafeInteger(requiredEnd) || requiredEnd > effectiveEntryCap) {
          // Drop any stale smaller shadow for this ID so partial pre-overflow bytes are not replayed.
          if (this._entries.has(bufferId)) {
            this.delete(bufferId);
          }
          this._skippedOversized += 1;
          return false;
        }
        targetAllocSize = requiredEnd;
      }

      // Validate source buffer bounds BEFORE evicting LRU entries or mutating shadow state.
      if (srcByteOffset + copyLen > srcBuffer.byteLength) {
        return false;
      }

      const entries = this._entries;
      let shadow = entries.get(bufferId);
      let deltaBytes = 0;

      if (shadow) {
        let wasNormalized = false;
        // Normalize raw Uint8Array entries if inserted externally.
        if (shadow instanceof Uint8Array) {
          shadow = { data: shadow, dirtyEnd: shadow.byteLength };
          wasNormalized = true;
        }

        const prevByteLen = shadow.data ? shadow.data.byteLength : 0;
        const neededSize = hasExplicitSize
          ? targetAllocSize
          : Math.max(prevByteLen, targetAllocSize);

        if (neededSize > prevByteLen) {
          this._evictLruForAdditionalBytes(neededSize - prevByteLen, bufferId);
          const grown = new Uint8Array(neededSize);
          this._reallocs += 1;
          if (shadow.data && prevByteLen > 0) {
            grown.set(shadow.data, 0);
          }
          shadow.data = grown;
          deltaBytes = neededSize - prevByteLen;
          this._totalBytes += deltaBytes;
        } else if (hasExplicitSize && targetAllocSize < prevByteLen) {
          // Buffer was resized smaller without drop: reallocate to match exact bufferByteSize.
          const shrunk = new Uint8Array(targetAllocSize);
          this._reallocs += 1;
          if (shadow.data) {
            shrunk.set(shadow.data.subarray(0, targetAllocSize), 0);
          }
          shadow.data = shrunk;
          shadow.dirtyEnd = Math.min(shadow.dirtyEnd, targetAllocSize);
          deltaBytes = targetAllocSize - prevByteLen;
          this._totalBytes = Math.max(0, this._totalBytes + deltaBytes);
        }

        // Promote to MRU position only when not already the MRU entry.
        if (wasNormalized) {
          entries.delete(bufferId);
          entries.set(bufferId, shadow);
        } else if (!this._hasMru || this._mruBufferId !== bufferId) {
          if (entries.size > 1) {
            entries.delete(bufferId);
            entries.set(bufferId, shadow);
          }
        }
      } else {
        this._evictLruForAdditionalBytes(targetAllocSize, bufferId);
        shadow = { data: new Uint8Array(targetAllocSize), dirtyEnd: 0 };
        this._reallocs += 1;
        deltaBytes = targetAllocSize;
        this._totalBytes += targetAllocSize;
        entries.set(bufferId, shadow);
      }

      this._hasMru = true;
      this._mruBufferId = bufferId;

      const copySrc =
        srcView !== null && srcView.byteLength === copyLen
          ? srcView
          : new Uint8Array(srcBuffer, srcByteOffset, copyLen);
      shadow.data.set(copySrc, offset);
      const writeEnd = offset + copyLen;
      if (writeEnd > shadow.dirtyEnd) {
        shadow.dirtyEnd = writeEnd;
      }

      this._writes += 1;
      this._bytesWritten += copyLen;
      if (this._totalBytes > this._peakBytes) {
        this._peakBytes = this._totalBytes;
      }

      // Enforce total byte budget by evicting oldest (LRU) entries first in a single pass.
      if (this._totalBytes > this._maxTotalBytes && entries.size > 1) {
        for (const [oldestId, oldest] of entries) {
          if (this._totalBytes <= this._maxTotalBytes || entries.size <= 1) {
            break;
          }
          this._evictForBudget(oldestId, oldest);
        }
      }

      if (this._onBytesChanged !== null && deltaBytes > 0) {
        try {
          this._onBytesChanged(deltaBytes, this._totalBytes);
        } catch (_) {
          // Observer errors must never interrupt shadow recording.
        }
      }

      return true;
    }

    /**
     * Remove one shadow entry by `bufferId` and reclaim its byte accounting,
     * immediately releasing the entry's backing Uint8Array/ArrayBuffer reference.
     *
     * @param {number | string} bufferId
     * @returns {boolean}
     */
    delete(bufferId) {
      this._stagingBufferIds.delete(bufferId);
      this._unshadowedIds.delete(bufferId);
      const shadow = this._entries.get(bufferId);
      if (!shadow) {
        return false;
      }
      this._entries.delete(bufferId);
      if (this._hasMru && this._mruBufferId === bufferId) {
        this._hasMru = false;
        this._mruBufferId = undefined;
      }
      const byteLen = getShadowEntryByteLength(shadow);
      releaseEntryData(shadow);
      this._totalBytes = Math.max(0, this._totalBytes - byteLen);
      return true;
    }

    /**
     * Alias for `delete(bufferId)` matching the WebGPU worker resource teardown convention.
     *
     * @param {number | string} bufferId
     * @returns {boolean}
     */
    destroyResource(bufferId) {
      return this.delete(bufferId);
    }

    /**
     * Evict oldest (LRU) shadow entries until `totalBytes <= targetBytes`.
     * Strictly lossless: drops only redundant CPU recovery copies already in VRAM.
     *
     * @param {number} [targetBytes=0]
     * @returns {{
     *   evictedCount: number,
     *   reclaimedBytes: number,
     *   remainingBytes: number,
     *   remainingCount: number,
     * }}
     */
    trimToBytes(targetBytes = 0) {
      const target = sanitizeNonNegativeInteger(targetBytes, 0);
      const entries = this._entries;
      let evictedCount = 0;
      let reclaimedBytes = 0;

      if (this._totalBytes > target && entries.size > 0) {
        if (target === 0) {
          for (const oldest of entries.values()) {
            const byteLen = getShadowEntryByteLength(oldest);
            releaseEntryData(oldest);
            evictedCount += 1;
            reclaimedBytes += byteLen;
          }
          entries.clear();
          this._totalBytes = 0;
          this._hasMru = false;
          this._mruBufferId = undefined;
        } else {
          for (const [oldestId, oldest] of entries) {
            if (this._totalBytes <= target) {
              break;
            }
            entries.delete(oldestId);
            if (this._hasMru && this._mruBufferId === oldestId) {
              this._hasMru = false;
              this._mruBufferId = undefined;
            }
            const byteLen = getShadowEntryByteLength(oldest);
            releaseEntryData(oldest);
            this._totalBytes = Math.max(0, this._totalBytes - byteLen);
            evictedCount += 1;
            reclaimedBytes += byteLen;
          }
        }
      }

      if (entries.size === 0 && this._totalBytes !== 0) {
        this._totalBytes = 0;
      }

      if (evictedCount > 0) {
        this._evictions += evictedCount;
        this._trimmedCount += evictedCount;
        this._trimmedBytes += reclaimedBytes;
      }

      return {
        evictedCount,
        reclaimedBytes,
        remainingBytes: this._totalBytes,
        remainingCount: entries.size,
      };
    }

    /**
     * Respond to a lossless memory-pressure level (`normal` | `low` | `moderate` | `high` | `critical`)
     * by trimming redundant CPU recovery shadows already resident in VRAM.
     *
     * @param {'normal' | 'low' | 'moderate' | 'high' | 'critical'} level
     */
    onMemoryPressure(level) {
      const normalized = typeof level === 'string' ? level.trim().toLowerCase() : 'normal';
      if (normalized === 'critical') {
        return this.trimToBytes(0);
      }
      if (normalized === 'high') {
        return this.trimToBytes(Math.floor(this._maxTotalBytes * 0.25));
      }
      if (normalized === 'moderate') {
        return this.trimToBytes(Math.floor(this._maxTotalBytes * 0.5));
      }
      return {
        evictedCount: 0,
        reclaimedBytes: 0,
        remainingBytes: this._totalBytes,
        remainingCount: this._entries.size,
      };
    }

    /**
     * Drop all stored shadow buffers immediately and release backing ArrayBuffer references.
     *
     * @returns {{ clearedCount: number, clearedBytes: number }}
     */
    clear() {
      const clearedCount = this._entries.size;
      const clearedBytes = this._totalBytes;
      for (const entry of this._entries.values()) {
        releaseEntryData(entry);
      }
      this._entries.clear();
      this._stagingBufferIds.clear();
      this._unshadowedIds.clear();
      this._totalBytes = 0;
      this._hasMru = false;
      this._mruBufferId = undefined;
      return { clearedCount, clearedBytes };
    }

    /**
     * Clear all stored shadow buffers for device-lost recovery while keeping the store usable.
     * Pass `{ resetStats: true }` to also zero cumulative telemetry counters.
     *
     * @param {{ resetStats?: boolean }} [options]
     * @returns {{ clearedCount: number, clearedBytes: number }}
     */
    reset(options) {
      const cleared = this.clear();
      if (options && typeof options === 'object' && options.resetStats === true) {
        this.resetStats();
      }
      return cleared;
    }

    /**
     * Idempotently clear all stored shadows and release observer callbacks on worker teardown.
     *
     * @returns {{ clearedCount: number, clearedBytes: number }}
     */
    destroy() {
      if (this._destroyed) {
        return { clearedCount: 0, clearedBytes: 0 };
      }
      this._destroyed = true;
      const cleared = this.clear();
      this._onBytesChanged = null;
      return cleared;
    }

    /**
     * Reset telemetry counters while preserving currently stored shadow buffers.
     */
    resetStats() {
      this._peakBytes = this._totalBytes;
      this._evictions = 0;
      this._trimmedCount = 0;
      this._trimmedBytes = 0;
      this._writes = 0;
      this._bytesWritten = 0;
      this._skippedOversized = 0;
      this._skippedStagingWrites = 0;
      this._budgetUnshadowed = 0;
      this._unshadowedWritesSkipped = 0;
      this._reallocs = 0;
    }

    /**
     * Return a fresh sanitized telemetry snapshot.
     */
    getStats() {
      return {
        count: this._entries.size,
        totalBytes: this._totalBytes,
        peakBytes: this._peakBytes,
        maxEntryBytes: this._maxEntryBytes,
        maxTotalBytes: this._maxTotalBytes,
        evictions: this._evictions,
        trimmedCount: this._trimmedCount,
        trimmedBytes: this._trimmedBytes,
        writes: this._writes,
        bytesWritten: this._bytesWritten,
        skippedOversized: this._skippedOversized,
        skippedStagingWrites: this._skippedStagingWrites,
        unshadowedCount: this._unshadowedIds.size,
        budgetUnshadowed: this._budgetUnshadowed,
        unshadowedWritesSkipped: this._unshadowedWritesSkipped,
        reallocs: this._reallocs,
      };
    }
  }

  WgpuReplayShadows.computeWriteLength = computeShadowWriteLength;
  WgpuReplayShadows.getEntryByteLength = getShadowEntryByteLength;
  WgpuReplayShadows.isStagingOnlyBufferUsage = isStagingOnlyBufferUsage;

  function createWgpuReplayShadows(options) {
    return new WgpuReplayShadows(options);
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_ENTRY_BYTES,
    DEFAULT_MAX_TOTAL_BYTES,
    BUFFER_USAGE,
    isStagingOnlyBufferUsage,
    computeShadowWriteLength,
    getShadowEntryByteLength,
    WgpuReplayShadows,
    createWgpuReplayShadows,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuReplayShadows = exportedApi;
  } else if (root) {
    root.PlayGta6WgpuReplayShadows = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
