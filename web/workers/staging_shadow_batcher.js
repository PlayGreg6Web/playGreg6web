'use strict';

// Pooled CPU shadow Uint8Array chunk batcher for GpuStagingPool 'writeBuffer' mode.
// Accumulates small/medium staged buffer uploads into reusable non-shared CPU shadow
// chunks and flushes each dirty chunk in a single 4-byte-aligned queue.writeBuffer
// call on rollover, prepareSubmit(), or flush().
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6StagingShadowBatcher) and Node.js CommonJS (module.exports).

(function initPlayGta6StagingShadowBatcher(root) {
  if (root && root.PlayGta6StagingShadowBatcher && typeof root.PlayGta6StagingShadowBatcher.StagingShadowBatcher === 'function') {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6StagingShadowBatcher;
    return;
  }

  const WEBGPU_BUFFER_ALIGNMENT = 4;
  const DEFAULT_MAX_POOLED_CHUNKS = 8;
  const DEFAULT_MAX_POOLED_BYTES = 32 * 1024 * 1024;
  const SMALL_COPY_LOOP_LIMIT = 256;
  const DIRTY_CLEAN = 0x7fffffff;

  function alignUp4(value) {
    if (value <= 0) return WEBGPU_BUFFER_ALIGNMENT;
    if (value <= 0x7ffffffc) return (value + 3) & ~3;
    const rem = value % WEBGPU_BUFFER_ALIGNMENT;
    return rem === 0 ? value : value + (WEBGPU_BUFFER_ALIGNMENT - rem);
  }

  function alignDown4(value) {
    if (value <= 0) return 0;
    return value <= 0x7fffffff ? (value & ~3) : value - (value % WEBGPU_BUFFER_ALIGNMENT);
  }

  function toNonNegInt(value, fallback) {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.floor(value) : fallback;
  }

  function queueSupportsRangeWrite(queue) {
    if (!queue || typeof queue.writeBuffer !== 'function') return false;
    if (queue._supportsWriteBufferRange === true) return true;
    if (queue._supportsWriteBufferRange === false) return false;
    if (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) return true;
    return queue.writeBuffer.length >= 5;
  }

  function toUint8View(src) {
    if (src instanceof Uint8Array) return src;
    if (ArrayBuffer.isView(src)) return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
    if (src instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && src instanceof SharedArrayBuffer)) {
      return new Uint8Array(src);
    }
    throw new TypeError('StagingShadowBatcher expects a Uint8Array, ArrayBufferView, ArrayBuffer, or SharedArrayBuffer');
  }

  /**
   * Zero-alloc copy of `[srcOffset, srcOffset + byteLength)` from `srcBytes` into `dst` at
   * `dstOffset`, zero-padding `[dstOffset + byteLength, dstOffset + alignedLength)` when requested.
   */
  function copyRangeBytes(dst, dstOffset, srcBytes, srcOffset, byteLength, alignedLength = 0) {
    if (byteLength > 0) {
      if (srcOffset === 0 && byteLength === srcBytes.byteLength) {
        dst.set(srcBytes, dstOffset);
      } else if (byteLength <= SMALL_COPY_LOOP_LIMIT) {
        let d = dstOffset;
        let s = srcOffset;
        const end = s + byteLength;
        while (s < end) dst[d++] = srcBytes[s++];
      } else {
        dst.set(srcBytes.subarray(srcOffset, srcOffset + byteLength), dstOffset);
      }
    }
    if (alignedLength > byteLength) {
      const padEnd = dstOffset + alignedLength;
      for (let p = dstOffset + byteLength; p < padEnd; p += 1) dst[p] = 0;
    }
  }

  class StagingShadowBatcher {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._maxPooledChunks = toNonNegInt(opts ? opts.maxPooledChunks : undefined, DEFAULT_MAX_POOLED_CHUNKS);
      this._maxPooledBytes = toNonNegInt(opts ? opts.maxPooledBytes : undefined, DEFAULT_MAX_POOLED_BYTES);
      const rawMaxWrite = opts ? opts.maxWriteChunkBytes : 0;
      this._maxWriteChunkBytes =
        typeof rawMaxWrite === 'number' && Number.isFinite(rawMaxWrite) && rawMaxWrite >= WEBGPU_BUFFER_ALIGNMENT
          ? alignDown4(Math.floor(rawMaxWrite))
          : 0;
      this._shadows = []; this._sizes = []; this._gpuBuffers = []; this._copies = [];
      this._dirtyStart = []; this._dirtyEnd = []; this._inDirty = [];
      this._dirtyList = []; this._freeSlots = [];
      this._pool = []; this._poolBytes = 0;
      this._activeCount = 0; this._activeBytes = 0;
      this._cachedQueue = null; this._cachedQueueSupportsRange = false;
      this._destroyed = false;
      this._writesCount = 0; this._bytesWritten = 0;
      this._flushesCount = 0; this._writeBufferCalls = 0; this._bytesFlushed = 0;
      this._poolHits = 0; this._poolMisses = 0; this._poolEvictions = 0;
    }

    _takeShadowBuffer(alignedSize) {
      const pool = this._pool;
      for (let i = pool.length - 1; i >= 0; i -= 1) {
        const candidate = pool[i];
        if (candidate.byteLength === alignedSize) {
          const last = pool.pop();
          if (i < pool.length) pool[i] = last;
          this._poolBytes = Math.max(0, this._poolBytes - candidate.byteLength);
          this._poolHits += 1;
          return candidate;
        }
      }
      this._poolMisses += 1;
      return new Uint8Array(alignedSize);
    }

    _returnShadowBuffer(buf) {
      if (!buf) return;
      if (this._destroyed || this._maxPooledChunks === 0 || this._maxPooledBytes === 0 || buf.byteLength > this._maxPooledBytes) {
        this._poolEvictions += 1;
        return;
      }
      while (
        this._pool.length >= this._maxPooledChunks ||
        (this._pool.length > 0 && this._poolBytes + buf.byteLength > this._maxPooledBytes)
      ) {
        const dropped = this._pool.shift();
        this._poolBytes = Math.max(0, this._poolBytes - dropped.byteLength);
        this._poolEvictions += 1;
      }
      this._pool.push(buf);
      this._poolBytes += buf.byteLength;
    }

    _removeFromList(list, value) {
      for (let i = list.length - 1; i >= 0; i -= 1) {
        if (list[i] === value) {
          const last = list.pop();
          if (i < list.length) list[i] = last;
          return;
        }
      }
    }

    _initSlot(idx, shadow, alignedSize, gpuBuffer) {
      this._shadows[idx] = shadow; this._sizes[idx] = alignedSize; this._gpuBuffers[idx] = gpuBuffer || null;
      if (!this._copies[idx]) this._copies[idx] = [];
      else this._copies[idx].length = 0;
      this._dirtyStart[idx] = DIRTY_CLEAN; this._dirtyEnd[idx] = 0; this._inDirty[idx] = 0;
      this._activeCount += 1; this._activeBytes += shadow.byteLength;
      return idx;
    }

    acquireChunk(byteSize, gpuBuffer = null) {
      if (this._destroyed) throw new Error('StagingShadowBatcher has been destroyed');
      if (typeof byteSize !== 'number' || !Number.isInteger(byteSize) || byteSize < 1) {
        throw new RangeError(`byteSize must be a positive integer, got ${byteSize}`);
      }
      const alignedSize = alignUp4(byteSize);
      const idx = this._freeSlots.length > 0 ? this._freeSlots.pop() : this._shadows.length;
      return this._initSlot(idx, this._takeShadowBuffer(alignedSize), alignedSize, gpuBuffer);
    }

    ensureChunk(chunkIdx, byteSize, gpuBuffer = null) {
      if (this._destroyed) throw new Error('StagingShadowBatcher has been destroyed');
      if (!Number.isInteger(chunkIdx) || chunkIdx < 0) {
        throw new RangeError(`chunkIdx must be a non-negative integer, got ${chunkIdx}`);
      }
      const alignedSize = alignUp4(byteSize);
      if (this._shadows[chunkIdx] && this._sizes[chunkIdx] >= alignedSize) {
        if (gpuBuffer) this._gpuBuffers[chunkIdx] = gpuBuffer;
        return chunkIdx;
      }
      if (this._shadows[chunkIdx]) this.releaseChunk(chunkIdx);
      while (this._shadows.length <= chunkIdx) {
        const s = this._shadows.length;
        this._shadows.push(null); this._sizes.push(0); this._gpuBuffers.push(null); this._copies.push(null);
        this._dirtyStart.push(DIRTY_CLEAN); this._dirtyEnd.push(0); this._inDirty.push(0);
        if (s < chunkIdx) this._freeSlots.push(s);
      }
      this._removeFromList(this._freeSlots, chunkIdx);
      return this._initSlot(chunkIdx, this._takeShadowBuffer(alignedSize), alignedSize, gpuBuffer);
    }

    writeRange(chunkIdx, dstOffset, srcBytes, srcOffset = 0, byteLength = undefined, alignedLength = 0) {
      const shadow = this._shadows[chunkIdx];
      if (!shadow) throw new RangeError(`StagingShadowBatcher chunkIdx ${chunkIdx} is not active`);
      const src = srcBytes instanceof Uint8Array ? srcBytes : toUint8View(srcBytes);
      const off = srcOffset > 0 ? srcOffset : 0;
      const len = byteLength !== undefined ? byteLength : src.byteLength - off;
      if (len <= 0) return 0;
      const writeLen = alignedLength > len ? alignedLength : len;
      if (dstOffset < 0 || dstOffset + writeLen > this._sizes[chunkIdx] || off + len > src.byteLength) {
        throw new RangeError(
          `StagingShadowBatcher writeRange out of bounds (dst=${dstOffset}+${writeLen}/${this._sizes[chunkIdx]}, src=${off}+${len}/${src.byteLength})`
        );
      }
      copyRangeBytes(shadow, dstOffset, src, off, len, writeLen);
      if (dstOffset < this._dirtyStart[chunkIdx]) this._dirtyStart[chunkIdx] = dstOffset;
      const end = dstOffset + writeLen;
      if (end > this._dirtyEnd[chunkIdx]) this._dirtyEnd[chunkIdx] = end;
      if (this._inDirty[chunkIdx] === 0) {
        this._inDirty[chunkIdx] = 1;
        this._dirtyList.push(chunkIdx);
      }
      this._writesCount += 1;
      this._bytesWritten += len;
      return writeLen;
    }

    enqueueCopy(chunkIdx, encoder, dstBuffer, srcOffset, dstOffset, copySize) {
      const c = this._copies[chunkIdx];
      if (c) c.push(encoder, dstBuffer, srcOffset, dstOffset, copySize);
    }

    _drainCopies(chunkIdx, targetBuf, replay) {
      const c = this._copies[chunkIdx];
      if (!c || c.length === 0) return;
      for (let i = 0; i < c.length; i += 5) {
        if (replay && targetBuf && c[i]) {
          c[i].copyBufferToBuffer(targetBuf, c[i + 2], c[i + 1], c[i + 3], c[i + 4]);
        }
        c[i] = null; c[i + 1] = null;
      }
      c.length = 0;
    }

    _flushChunkCore(queue, gpuBuffer, chunkIdx) {
      const shadow = this._shadows[chunkIdx];
      if (!shadow) return 0;
      const dStart = this._dirtyStart[chunkIdx];
      const dEnd = this._dirtyEnd[chunkIdx];
      this._dirtyStart[chunkIdx] = DIRTY_CLEAN;
      this._dirtyEnd[chunkIdx] = 0;
      this._inDirty[chunkIdx] = 0;
      const targetBuf = gpuBuffer || this._gpuBuffers[chunkIdx];
      if (dStart >= dEnd) { this._drainCopies(chunkIdx, targetBuf, false); return 0; }
      if (!queue || typeof queue.writeBuffer !== 'function' || !targetBuf) {
        this._drainCopies(chunkIdx, targetBuf, false);
        return 0;
      }

      const alignedStart = alignDown4(dStart);
      const maxLen = this._sizes[chunkIdx];
      let alignedEnd = alignUp4(dEnd);
      if (alignedEnd > maxLen) alignedEnd = maxLen;
      for (let i = alignedStart; i < dStart; i += 1) shadow[i] = 0;
      for (let i = dEnd; i < alignedEnd; i += 1) shadow[i] = 0;

      if (this._cachedQueue !== queue) {
        this._cachedQueue = queue;
        this._cachedQueueSupportsRange = queueSupportsRangeWrite(queue);
      }
      const useRange = this._cachedQueueSupportsRange;
      const totalLen = alignedEnd - alignedStart;
      const maxChunk = this._maxWriteChunkBytes;
      let calls = 0;
      if (maxChunk > 0 && totalLen > maxChunk) {
        for (let off = alignedStart; off < alignedEnd; off += maxChunk) {
          const len = Math.min(maxChunk, alignedEnd - off);
          if (useRange) queue.writeBuffer(targetBuf, off, shadow, off, len);
          else queue.writeBuffer(targetBuf, off, shadow.subarray(off, off + len));
          calls += 1;
        }
      } else {
        if (useRange) queue.writeBuffer(targetBuf, alignedStart, shadow, alignedStart, totalLen);
        else queue.writeBuffer(targetBuf, alignedStart, shadow.subarray(alignedStart, alignedEnd));
        calls = 1;
      }

      this._drainCopies(chunkIdx, targetBuf, true);
      this._flushesCount += 1;
      this._writeBufferCalls += calls;
      this._bytesFlushed += totalLen;
      return calls;
    }

    flushChunk(queue, gpuBuffer, chunkIdx) {
      if (this._inDirty[chunkIdx] === 1) this._removeFromList(this._dirtyList, chunkIdx);
      return this._flushChunkCore(queue, gpuBuffer, chunkIdx);
    }

    flushAndReleaseChunk(queue, gpuBuffer, chunkIdx) {
      const calls = this.flushChunk(queue, gpuBuffer, chunkIdx);
      this.releaseChunk(chunkIdx);
      return calls;
    }

    flushAll(queue, releaseAfterFlush = false) {
      const dl = this._dirtyList;
      if (dl.length === 0) return 0;
      let totalCalls = 0;
      for (let i = 0; i < dl.length; i += 1) {
        const idx = dl[i];
        totalCalls += this._flushChunkCore(queue, null, idx);
        if (releaseAfterFlush) this._releaseChunkCore(idx);
      }
      dl.length = 0;
      return totalCalls;
    }

    _releaseChunkCore(chunkIdx) {
      const shadow = this._shadows[chunkIdx];
      if (!shadow) return false;
      this._drainCopies(chunkIdx, null, false);
      this._shadows[chunkIdx] = null; this._sizes[chunkIdx] = 0; this._gpuBuffers[chunkIdx] = null;
      this._dirtyStart[chunkIdx] = DIRTY_CLEAN; this._dirtyEnd[chunkIdx] = 0; this._inDirty[chunkIdx] = 0;
      this._activeCount = Math.max(0, this._activeCount - 1);
      this._activeBytes = Math.max(0, this._activeBytes - shadow.byteLength);
      this._freeSlots.push(chunkIdx);
      this._returnShadowBuffer(shadow);
      return true;
    }

    releaseChunk(chunkIdx) {
      if (this._inDirty[chunkIdx] === 1) this._removeFromList(this._dirtyList, chunkIdx);
      return this._releaseChunkCore(chunkIdx);
    }

    hasDirty(chunkIdx) { return this._shadows[chunkIdx] != null && this._dirtyStart[chunkIdx] < this._dirtyEnd[chunkIdx]; }
    hasAnyDirty() { return this._dirtyList.length > 0; }
    getDirtyRange(chunkIdx) { return this.hasDirty(chunkIdx) ? { start: this._dirtyStart[chunkIdx], end: this._dirtyEnd[chunkIdx] } : null; }
    getPoolBytes() { return this._poolBytes; }

    setMaxWriteChunkBytes(bytes) {
      this._maxWriteChunkBytes =
        typeof bytes === 'number' && Number.isFinite(bytes) && bytes >= WEBGPU_BUFFER_ALIGNMENT
          ? alignDown4(Math.floor(bytes))
          : 0;
    }

    trimPool(targetBytes = 0) {
      const target = toNonNegInt(targetBytes, 0);
      let reclaimed = 0;
      while (this._pool.length > 0 && this._poolBytes > target) {
        const dropped = this._pool.pop();
        this._poolBytes = Math.max(0, this._poolBytes - dropped.byteLength);
        reclaimed += dropped.byteLength;
        this._poolEvictions += 1;
      }
      return reclaimed;
    }

    reset(releasePool = true) {
      for (let i = 0; i < this._shadows.length; i += 1) {
        this._drainCopies(i, null, false);
        const shadow = this._shadows[i];
        if (shadow && !releasePool) this._returnShadowBuffer(shadow);
        this._shadows[i] = null; this._gpuBuffers[i] = null;
      }
      this._shadows.length = 0; this._sizes.length = 0; this._gpuBuffers.length = 0; this._copies.length = 0;
      this._dirtyStart.length = 0; this._dirtyEnd.length = 0; this._inDirty.length = 0;
      this._dirtyList.length = 0; this._freeSlots.length = 0;
      this._activeCount = 0; this._activeBytes = 0;
      this._cachedQueue = null; this._cachedQueueSupportsRange = false;
      if (releasePool) { this._pool.length = 0; this._poolBytes = 0; }
    }

    destroy() { this._destroyed = true; this.reset(true); }

    getStats() {
      return {
        destroyed: this._destroyed, activeChunks: this._activeCount, activeBytes: this._activeBytes,
        dirtyChunks: this._dirtyList.length, pooledChunks: this._pool.length, pooledBytes: this._poolBytes,
        maxPooledChunks: this._maxPooledChunks, maxPooledBytes: this._maxPooledBytes,
        writesCount: this._writesCount, bytesWritten: this._bytesWritten,
        flushesCount: this._flushesCount, writeBufferCalls: this._writeBufferCalls, bytesFlushed: this._bytesFlushed,
        poolHits: this._poolHits, poolMisses: this._poolMisses, poolEvictions: this._poolEvictions,
      };
    }
  }

  const exportedApi = Object.freeze({
    StagingShadowBatcher,
    createStagingShadowBatcher: (options) => new StagingShadowBatcher(options),
    copyRangeBytes,
    queueSupportsRangeWrite,
    WEBGPU_BUFFER_ALIGNMENT,
    DEFAULT_MAX_POOLED_CHUNKS,
    DEFAULT_MAX_POOLED_BYTES,
    SMALL_COPY_LOOP_LIMIT,
  });

  if (root && typeof root === 'object') root.PlayGta6StagingShadowBatcher = exportedApi;
  if (typeof globalThis !== 'undefined' && globalThis !== root) globalThis.PlayGta6StagingShadowBatcher = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
