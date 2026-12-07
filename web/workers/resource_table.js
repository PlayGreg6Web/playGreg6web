'use strict';

// Hardened WebGPU ResourceTable for CreateTexture2 (ABI v2 opcode 35),
// BC1..BC7 feature fallback & 4x4 dimension alignment, and WebGPU buffer
// size/write 4-byte alignment padding.
// Zero external dependencies; UMD/CommonJS/ESM compatible for classic Web Workers
// (importScripts -> globalThis.PlayGta6ResourceTable), browsers, and Node.js.
//
// Descriptor keying, 64-bit bind-group hashing, format/usage validators, and
// metadata normalization live in web/workers/resource_table_codec.js
// (`globalThis.PlayGta6ResourceTableCodec`).
// Bounded LRU bind-group eviction, generation tracking, and deferred GPU
// destruction live in web/workers/resource_table_lru.js
// (`globalThis.PlayGta6ResourceTableLru`).

(function (globalScope) {
  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (globalScope && globalScope[globalKey]) {
      return globalScope[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
        if (globalScope && globalScope[globalKey]) {
          return globalScope[globalKey];
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    return null;
  }

  function bindExtractedFn(mod, globalKey, fnName) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function deferredExtractedHelper() {
      const live =
        (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
        (globalScope && globalScope[globalKey]) ||
        null;
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(live, arguments);
      }
      throw new Error(`${globalKey}.${fnName} is unavailable; load sibling worker helper scripts`);
    };
  }

  const codecMod = resolveSiblingModule('PlayGta6ResourceTableCodec', './resource_table_codec.js');
  const lruMod = resolveSiblingModule('PlayGta6ResourceTableLru', './resource_table_lru.js');
  const sharedUploadProbe = (function () {
    const ext = resolveSiblingModule('PlayGta6SharedUploadProbe', './shared_upload_probe.js');
    if (ext && typeof ext.tryWriteBufferShared === 'function') return ext;
    const wb = typeof WeakMap === 'function' ? new WeakMap() : null;
    const isTE = (e) => e instanceof TypeError || (e !== null && typeof e === 'object' && e.name === 'TypeError');
    return {
      isSharedBufferSource: (v) =>
        typeof SharedArrayBuffer !== 'undefined' &&
        Boolean(v && (v instanceof SharedArrayBuffer || (ArrayBuffer.isView(v) && v.buffer instanceof SharedArrayBuffer))),
      tryWriteBufferShared(q, b, o, d, doff, sz) {
        if (!q || typeof q.writeBuffer !== 'function' || (wb && wb.get(q) === false)) return false;
        try {
          if (doff === undefined && sz === undefined) q.writeBuffer(b, o, d);
          else if (sz === undefined) q.writeBuffer(b, o, d, doff);
          else q.writeBuffer(b, o, d, doff, sz);
          if (wb) wb.set(q, true);
          return true;
        } catch (e) { if (isTE(e)) { if (wb) wb.set(q, false); return false; } throw e; }
      },
    };
  })();

  function getLru() {
    if (lruMod) {
      return lruMod;
    }
    const live =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceTableLru) ||
      (globalScope && globalScope.PlayGta6ResourceTableLru) ||
      null;
    if (live) {
      return live;
    }
    throw new Error(
      'PlayGta6ResourceTableLru is unavailable; load ./resource_table_lru.js before ./resource_table.js'
    );
  }

  // Re-exported constants from resource_table_codec.js (strict === identity).
  const CREATE_TEXTURE2_OPCODE = codecMod ? codecMod.CREATE_TEXTURE2_OPCODE : 35;
  const CREATE_TEXTURE2_PAYLOAD_BYTES = codecMod ? codecMod.CREATE_TEXTURE2_PAYLOAD_BYTES : 40;
  const MAX_TEXTURE_VIEW_FORMATS = codecMod ? codecMod.MAX_TEXTURE_VIEW_FORMATS : 8;
  const TEXTURE_COMPRESSION_BC_FEATURE = codecMod
    ? codecMod.TEXTURE_COMPRESSION_BC_FEATURE
    : 'texture-compression-bc';
  const BC_FALLBACK_FORMAT = codecMod ? codecMod.BC_FALLBACK_FORMAT : 'rgba8unorm';
  const BUFFER_ALIGNMENT_BYTES = codecMod ? codecMod.BUFFER_ALIGNMENT_BYTES : 4;
  const UNIFORM_BUFFER_MIN_BYTES = codecMod ? codecMod.UNIFORM_BUFFER_MIN_BYTES : 16;
  const DEFAULT_MAX_WRITE_CHUNK_BYTES = codecMod
    ? codecMod.DEFAULT_MAX_WRITE_CHUNK_BYTES
    : 4 * 1024 * 1024;
  const MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES = 2 * 1024 * 1024;
  const LOW_RAM_MAX_WRITE_CHUNK_BYTES = 1 * 1024 * 1024;
  const DEFAULT_FAST_SLOT_CAPACITY = codecMod ? codecMod.DEFAULT_FAST_SLOT_CAPACITY : 1024;
  const RES_KIND_BUFFER = 1;
  const RES_KIND_TEXTURE = 2;
  const RES_KIND_TEXTURE_VIEW = 4;
  const RES_KIND_SAMPLER = 8;
  const RES_KIND_SHADER_MODULE = 16;

  function resolveTableMemoryProfile(profile) {
    if (typeof profile !== 'string' || profile.trim().length === 0) {
      return 'default';
    }
    const key = profile.trim().toLowerCase();
    if (key === 'low-ram' || key === 'low' || key === '16gb') {
      return key;
    }
    if (key === 'balanced' || key === 'high' || key === 'default') {
      return key;
    }
    return 'default';
  }

  function isLowRamProfile(profileName) {
    return profileName === 'low-ram' || profileName === 'low' || profileName === '16gb';
  }

  function alignWriteChunkBytesDown(bytes) {
    const floored = Math.floor(bytes);
    const aligned = floored - (floored % BUFFER_ALIGNMENT_BYTES);
    return aligned >= BUFFER_ALIGNMENT_BYTES ? aligned : BUFFER_ALIGNMENT_BYTES;
  }
  const DEFAULT_MAX_BIND_GROUPS = codecMod ? codecMod.DEFAULT_MAX_BIND_GROUPS : 4096;
  const DEFAULT_FAST_BIND_GROUP_BUCKETS = codecMod
    ? codecMod.DEFAULT_FAST_BIND_GROUP_BUCKETS
    : 512;

  const GPU_BUFFER_USAGE = codecMod ? codecMod.GPU_BUFFER_USAGE : Object.freeze({});
  const GPU_TEXTURE_USAGE = codecMod ? codecMod.GPU_TEXTURE_USAGE : Object.freeze({});
  const V1_TEXTURE_FORMAT_NAMES = codecMod ? codecMod.V1_TEXTURE_FORMAT_NAMES : Object.freeze([]);
  const TEXTURE_FORMAT_NAMES = codecMod ? codecMod.TEXTURE_FORMAT_NAMES : Object.freeze([]);
  const TEXTURE_DIMENSION_NAMES = codecMod
    ? codecMod.TEXTURE_DIMENSION_NAMES
    : Object.freeze(['1d', '2d', '3d']);
  const BC_TEXTURE_FORMATS = codecMod ? codecMod.BC_TEXTURE_FORMATS : Object.freeze([]);
  const EMPTY_VIEW_FORMATS = codecMod ? codecMod.EMPTY_VIEW_FORMATS : Object.freeze([]);

  const bindCodec = (fnName) => bindExtractedFn(codecMod, 'PlayGta6ResourceTableCodec', fnName);

  // Re-exported codec functions (strict === identity when sibling module is loaded).
  const isBcFormat = bindCodec('isBcFormat');
  const estimateTextureByteSize = bindCodec('estimateTextureByteSize');
  const isViewDimensionCompatible = bindCodec('isViewDimensionCompatible');
  const deviceSupportsBc = bindCodec('deviceSupportsBc');
  const computeMaxMipLevels = bindCodec('computeMaxMipLevels');
  const clampMipLevelCount = bindCodec('clampMipLevelCount');
  const clampSampleCount = bindCodec('clampSampleCount');
  const alignBcDimension = bindCodec('alignBcDimension');
  const alignBufferSize = bindCodec('alignBufferSize');
  const padBufferUploadData = bindCodec('padBufferUploadData');
  const createCreateTexture2DecodeScratch = bindCodec('createCreateTexture2DecodeScratch');
  const decodeCreateTexture2Into = bindCodec('decodeCreateTexture2Into');
  const decodeCreateTexture2 = bindCodec('decodeCreateTexture2');
  const sanitizeTextureDescriptor = bindCodec('sanitizeTextureDescriptor');
  const computeBindGroupHashFast = bindCodec('computeBindGroupHashFast');
  const canonicalizeTextureViewDescriptorKey = bindCodec('canonicalizeTextureViewDescriptorKey');
  const canonicalizeSlotDescriptorKey = bindCodec('canonicalizeSlotDescriptorKey');

  // Internal codec helpers.
  const isValidSlotIndex = bindCodec('isValidSlotIndex');
  const normalizeBufferUploadView = bindCodec('normalizeBufferUploadView');
  const normalizeBufferCreateArgs = bindCodec('normalizeBufferCreateArgs');
  const normalizeExternalTextureMeta = bindCodec('normalizeExternalTextureMeta');
  const resolveActualTextureDimension = bindCodec('resolveActualTextureDimension');
  const sanitizeViewDescriptorForTextureInto = bindCodec('sanitizeViewDescriptorForTextureInto');
  const parseSlotDescriptorInto = bindCodec('parseSlotDescriptorInto');
  const buildSlotSnapshot = bindCodec('buildSlotSnapshot');
  const buildCustomSlotViewDescriptor = bindCodec('buildCustomSlotViewDescriptor');
  const normalizeGenerationBucket = bindCodec('normalizeGenerationBucket');
  const normalizeGenerationBucketFast = bindCodec('normalizeGenerationBucketFast');

  /**
   * Hardened WebGPU resource table managing buffers, textures (v1 & ABI v2
   * CreateTexture2), texture views, samplers, and shader modules with
   * automatic BC fallback/alignment, mip/sample clamping, and 4-byte buffer
   * alignment/padding.
   */
  class ResourceTable {
    /**
     * @param {object} device WebGPU GPUDevice
     * @param {{
     *   resourceRegistry?: object | null,
     *   registry?: object | null,
     *   onWarning?: ((event: { kind: string, id: number, detail: string }) => void) | null,
     *   fastSlotCapacity?: number,
     *   maxBindGroups?: number,
     *   deferDestroys?: boolean,
     *   promote1DTo2D?: boolean,
     * }} [options]
     */
    constructor(device, options = {}) {
      if (!device || typeof device !== 'object') {
        throw new TypeError('ResourceTable requires a valid WebGPU device object');
      }
      if (options === null || typeof options !== 'object') {
        throw new TypeError('ResourceTable options must be an object');
      }

      this.device = device;
      this.resourceRegistry = options.resourceRegistry || options.registry || null;
      this._onWarning = typeof options.onWarning === 'function' ? options.onWarning : null;

      /** @type {Map<number, object>} */
      this.buffers = new Map();
      /** @type {Map<number, object>} */
      this._bufferMeta = new Map();
      /** @type {Map<number, object>} */
      this.textures = new Map();
      /** @type {Map<number, object>} */
      this.textureViews = new Map();
      /** @type {Map<number, object>} */
      this._textureMeta = new Map();
      /** @type {Map<number, object>} */
      this.samplers = new Map();
      /** @type {Map<number, object>} */
      this.shaderModules = new Map();
      /** @type {Map<number, number>} Per-handle kind bitmask to avoid probing unrelated maps */
      this._idKindMask = new Map();
      this._cachedWriteQueue = null;
      this._cachedWriteQueue5Arg = false;

      // Sanitized hardening counters exposed in getStats().
      this._bcFormatFallbackCount = 0;
      this._bcDimensionAlignCount = 0;
      this._bufferAlignPadCount = 0;
      this._mipClampCount = 0;
      this._sampleClampCount = 0;

      // Sanitized lifecycle counters.
      this._buffersCreated = 0;
      this._texturesCreated = 0;
      this._texture2Created = 0;
      this._samplersCreated = 0;
      this._shaderModulesCreated = 0;
      this._bufferWrites = 0;
      this._destroyCount = 0;
      this._errors = 0;
      this._lastError = null;

      // Sanitized occupancy, overwrite & lookup telemetry counters.
      this._peakLiveHandles = 0;
      this._overwrites = 0;
      this._missingLookups = 0;
      this._totalInserts = 0;
      this._totalDeletes = 0;

      // Profile-aware bounded writeBuffer chunking & opt-in lazy buffer materialization (#2392).
      const memoryProfile = resolveTableMemoryProfile(options.memoryProfile);
      const explicitChunk =
        options.maxWriteBufferChunkBytes !== undefined
          ? options.maxWriteBufferChunkBytes
          : options.maxWriteChunkBytes;
      let resolvedChunkCap;
      if (explicitChunk !== undefined) {
        if (!Number.isInteger(explicitChunk) || explicitChunk < BUFFER_ALIGNMENT_BYTES) {
          throw new RangeError(
            `ResourceTable maxWriteBufferChunkBytes must be an integer >= ${BUFFER_ALIGNMENT_BYTES}, got ${explicitChunk}`
          );
        }
        resolvedChunkCap = alignWriteChunkBytesDown(explicitChunk);
      } else {
        resolvedChunkCap = isLowRamProfile(memoryProfile)
          ? LOW_RAM_MAX_WRITE_CHUNK_BYTES
          : DEFAULT_MAX_WRITE_CHUNK_BYTES;
      }

      const rawMaxEager =
        options.maxEagerBufferBytes !== undefined ? options.maxEagerBufferBytes : 0;
      if (
        typeof rawMaxEager !== 'number' ||
        !Number.isFinite(rawMaxEager) ||
        !Number.isInteger(rawMaxEager) ||
        rawMaxEager < 0
      ) {
        throw new RangeError(
          `ResourceTable maxEagerBufferBytes must be a non-negative integer, got ${rawMaxEager}`
        );
      }

      const lruInitOpts =
        explicitChunk !== undefined || isLowRamProfile(memoryProfile)
          ? { ...options, maxWriteChunkBytes: resolvedChunkCap }
          : options;
      getLru().initLruAndLifecycleState(this, lruInitOpts);

      this._memoryProfile = memoryProfile;
      this._pressureLevel = 'normal';
      this._baseMaxWriteChunkBytes = this._maxWriteChunkBytes;
      this._writeChunkCalls = 0;
      this._peakWriteBufferCallBytes = 0;
      this._writeScratchSubLen = -1;
      this._writeScratchSubView = null;
      this._scratchTex2Decode = createCreateTexture2DecodeScratch();
      this._boundFastSlotIndices = [];

      // Opt-in lazy GPUBuffer materialization when maxEagerBufferBytes > 0 (default 0 = eager).
      this._maxEagerBufferBytes = rawMaxEager;
      /** @type {Map<number, object>} */
      this._deferredBuffers = new Map();
      this._deferredBufferBytes = 0;
      this._lazyBuffersCreated = 0;
      this._lazyBuffersMaterialized = 0;
      this._lazyBuffersDestroyedUnmaterialized = 0;
      this._deferredBufferBytesSaved = 0;
    }

    // -------------------------------------------------------------------------
    // Monotonic version, generation tracking & view-parent lineage (delegated)
    // -------------------------------------------------------------------------

    _getResourceVersionBucket(kind) {
      return getLru().getResourceVersionBucket(kind);
    }

    _getResourceVersion(kind, handle) {
      return getLru().getResourceVersionOnTable(this, kind, handle);
    }

    _bumpResourceVersion(bucket, id) {
      return getLru().bumpResourceVersionOnTable(this, bucket, id);
    }

    _addSlotResourceRef(kind, handle, slotIndex) {
      return getLru().addSlotResourceRefOnTable(this, kind, handle, slotIndex);
    }

    _removeSlotResourceRef(kind, handle, slotIndex) {
      return getLru().removeSlotResourceRefOnTable(this, kind, handle, slotIndex);
    }

    _invalidateSlotsForResource(bucket, id, newResourceVersion) {
      return getLru().invalidateSlotsForResourceOnTable(this, bucket, id, newResourceVersion);
    }

    _normalizeGenerationBucket(kind) {
      return normalizeGenerationBucket(kind);
    }

    _normalizeGenerationBucketFast(kind) {
      return normalizeGenerationBucketFast(kind);
    }

    _resourceRefKey(bucket, handle) {
      return getLru().resourceRefKey(bucket, handle);
    }

    _advanceResourceGeneration(bucket, id, isLive) {
      return getLru().advanceResourceGenerationOnTable(this, bucket, id, isLive);
    }

    _trackObjectOrigin(obj, kind, handle, generation, parentTextureHandle, parentTextureGeneration) {
      return getLru().trackObjectOriginOnTable(this, obj, kind, handle, generation, parentTextureHandle, parentTextureGeneration);
    }

    _linkTextureViewParent(viewId, textureId) { return getLru().linkTextureViewParentOnTable(this, viewId, textureId); }
    _unlinkTextureViewParent(viewId) { return getLru().unlinkTextureViewParentOnTable(this, viewId); }
    getResourceGeneration(kind, handle) { return getLru().getResourceGenerationOnTable(this, kind, handle); }
    isResourceGenerationCurrent(kind, handle, generation) { return getLru().isResourceGenerationCurrentOnTable(this, kind, handle, generation); }

    _getLiveHandleCount() {
      return (
        this.buffers.size +
        this._deferredBuffers.size +
        this.textures.size +
        this.samplers.size +
        this.shaderModules.size
      );
    }

    _updatePeakLiveHandles() {
      const live = this._getLiveHandleCount();
      if (live > this._peakLiveHandles) {
        this._peakLiveHandles = live;
      }
    }

    _recordInsert(wasOverwrite) {
      this._totalInserts += 1;
      if (wasOverwrite) {
        this._overwrites += 1;
      }
      this._updatePeakLiveHandles();
    }

    _warn(kind, id, detail) {
      if (this._onWarning) {
        this._onWarning({ kind, id, detail });
      }
    }

    _recordError(message) {
      this._errors += 1;
      this._lastError = String(message);
    }

    _setIdKindBit(id, bit) { this._idKindMask.set(id, (this._idKindMask.get(id) || 0) | bit); }
    _clearIdKindBit(id, bit) {
      const prev = this._idKindMask.get(id);
      if (prev !== undefined) {
        const next = prev & ~bit;
        if (next === 0) this._idKindMask.delete(id); else this._idKindMask.set(id, next);
      }
    }
    _queueSupports5ArgWriteBuffer(queue) {
      if (queue === this._cachedWriteQueue) return this._cachedWriteQueue5Arg;
      this._cachedWriteQueue = queue;
      return (this._cachedWriteQueue5Arg = Boolean(
        queue && typeof queue.writeBuffer === 'function' &&
        ((typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) || queue.writeBuffer.length >= 5)
      ));
    }

    // -------------------------------------------------------------------------
    // Profile-aware writeBuffer chunk budget & memory pressure hooks (#2392)
    // -------------------------------------------------------------------------

    get maxWriteBufferChunkBytes() {
      return this._maxWriteChunkBytes;
    }

    get maxWriteChunkBytes() {
      return this._maxWriteChunkBytes;
    }

    get memoryProfile() {
      return this._memoryProfile;
    }

    get pressureLevel() {
      return this._pressureLevel;
    }

    get maxEagerBufferBytes() {
      return this._maxEagerBufferBytes;
    }

    setMaxWriteBufferChunkBytes(bytes) {
      if (
        typeof bytes !== 'number' ||
        !Number.isFinite(bytes) ||
        bytes < BUFFER_ALIGNMENT_BYTES
      ) {
        throw new RangeError(
          `ResourceTable maxWriteBufferChunkBytes must be a finite number >= ${BUFFER_ALIGNMENT_BYTES}, got ${bytes}`
        );
      }
      const aligned = alignWriteChunkBytesDown(bytes);
      this._baseMaxWriteChunkBytes = aligned;
      if (this._pressureLevel === 'high' || this._pressureLevel === 'critical') {
        this._maxWriteChunkBytes = Math.min(aligned, LOW_RAM_MAX_WRITE_CHUNK_BYTES);
      } else if (this._pressureLevel === 'moderate') {
        this._maxWriteChunkBytes = Math.min(aligned, MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES);
      } else {
        this._maxWriteChunkBytes = aligned;
      }
      if (this._writeScratch && this._writeScratch.byteLength > this._maxWriteChunkBytes) {
        this._writeScratch = null;
        this._writeScratchSubLen = -1;
        this._writeScratchSubView = null;
      }
      return this._maxWriteChunkBytes;
    }

    setMemoryProfile(profile) {
      const normalized = resolveTableMemoryProfile(profile);
      this._memoryProfile = normalized;
      const baseCap = isLowRamProfile(normalized)
        ? LOW_RAM_MAX_WRITE_CHUNK_BYTES
        : DEFAULT_MAX_WRITE_CHUNK_BYTES;
      this.setMaxWriteBufferChunkBytes(baseCap);
      return this._memoryProfile;
    }

    /**
     * Adjust `queue.writeBuffer` chunk cap and release reusable scratch under memory pressure.
     *
     * @param {'normal' | 'low' | 'moderate' | 'high' | 'critical'} level
     */
    onMemoryPressure(level) {
      if (typeof level !== 'string') {
        throw new RangeError(
          `ResourceTable pressure level must be 'normal', 'low', 'moderate', 'high', or 'critical', got ${String(level)}`
        );
      }
      const normalized = level.trim().toLowerCase();
      if (
        normalized !== 'normal' &&
        normalized !== 'low' &&
        normalized !== 'moderate' &&
        normalized !== 'high' &&
        normalized !== 'critical'
      ) {
        throw new RangeError(
          `ResourceTable pressure level must be 'normal', 'low', 'moderate', 'high', or 'critical', got ${level}`
        );
      }
      this._pressureLevel = normalized;
      let scratchBytesReclaimed = 0;
      let deferredDestroysFlushed = 0;

      if (normalized === 'normal' || normalized === 'low') {
        this._maxWriteChunkBytes = this._baseMaxWriteChunkBytes;
      } else if (normalized === 'moderate') {
        this._maxWriteChunkBytes = Math.min(
          this._baseMaxWriteChunkBytes,
          MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES
        );
        if (this._writeScratch && this._writeScratch.byteLength > this._maxWriteChunkBytes) {
          scratchBytesReclaimed = this.trimWriteScratch();
        }
      } else {
        // 'high' or 'critical'
        this._maxWriteChunkBytes = Math.min(
          this._baseMaxWriteChunkBytes,
          LOW_RAM_MAX_WRITE_CHUNK_BYTES
        );
        scratchBytesReclaimed = this.trimWriteScratch();
        if (normalized === 'critical' && !this._inFrame) {
          deferredDestroysFlushed = this.flushDeferredDestroys();
        }
      }

      return {
        level: normalized,
        maxWriteBufferChunkBytes: this._maxWriteChunkBytes,
        scratchBytesReclaimed,
        deferredDestroysFlushed,
      };
    }

    // -------------------------------------------------------------------------
    // Buffer lifecycle & chunked 4-byte-aligned queue.writeBuffer
    // -------------------------------------------------------------------------

    /**
     * Materialize a lazily deferred buffer (when opt-in `maxEagerBufferBytes > 0`) on first
     * actual write, lookup, or slot bind. Returns the live `GPUBuffer` or `undefined`.
     *
     * @param {number} id
     * @returns {object | undefined}
     */
    materializeBuffer(id) {
      const existing = this.buffers.get(id);
      if (existing !== undefined) {
        return existing;
      }
      const rec = this._deferredBuffers.get(id);
      if (!rec) {
        return undefined;
      }
      const buffer = this.device.createBuffer(rec.createDesc);
      this._deferredBuffers.delete(id);
      this._deferredBufferBytes = Math.max(0, this._deferredBufferBytes - rec.aligned.alignedSize);
      this.buffers.set(id, buffer);
      const meta = this._bufferMeta.get(id);
      if (meta) {
        meta.materialized = true;
      } else {
        this._bufferMeta.set(id, {
          id,
          requestedSize: rec.aligned.requestedSize,
          alignedSize: rec.aligned.alignedSize,
          usage: rec.usageFlags,
          isUniform: rec.aligned.isUniform,
          padded: rec.aligned.padded,
          label: rec.label,
          materialized: true,
        });
      }
      this._liveBufferBytes += rec.aligned.alignedSize;
      if (this._liveBufferBytes > this._peakBufferBytes) {
        this._peakBufferBytes = this._liveBufferBytes;
      }
      if (this._deferredResourceBytes !== null && buffer && typeof buffer === 'object') {
        this._deferredResourceBytes.set(buffer, rec.aligned.alignedSize);
      }
      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        this.resourceRegistry.register('buffer', id, buffer, {
          byteSize: rec.aligned.alignedSize,
          label: rec.label,
        });
      }
      const liveGen = this._liveResourceGenerations.buffer.get(id) || this.getResourceGeneration('buffer', id);
      if (liveGen > 0) {
        this._trackObjectOrigin(buffer, 'buffer', id, liveGen);
      }
      this._lazyBuffersMaterialized += 1;
      return buffer;
    }

    createBuffer(id, descOrSize, usageArg) {
      const { usageFlags, label, aligned, createDesc } = normalizeBufferCreateArgs(
        id,
        descOrSize,
        usageArg
      );
      if (aligned.padded) {
        this._bufferAlignPadCount += 1;
        this._warn(
          'buffer_size_align',
          id,
          `aligned buffer size ${aligned.requestedSize} -> ${aligned.alignedSize}`
        );
      }

      const existed =
        this.buffers.has(id) || (this._deferredBuffers.size > 0 && this._deferredBuffers.has(id));
      if (existed) {
        this._destroyBufferInternal(id, false);
      }

      // Opt-in lazy GPUBuffer materialization for oversized buffers when maxEagerBufferBytes > 0.
      const mappedAtCreation = Boolean(createDesc && createDesc.mappedAtCreation);
      if (
        this._maxEagerBufferBytes > 0 &&
        !mappedAtCreation &&
        aligned.alignedSize > this._maxEagerBufferBytes
      ) {
        const deferredHandle = {
          __deferredBuffer: true,
          id,
          size: aligned.alignedSize,
          usage: usageFlags,
          label,
        };
        this._deferredBuffers.set(id, {
          id,
          createDesc,
          usageFlags,
          label,
          aligned,
        });
        this._bufferMeta.set(id, {
          id,
          requestedSize: aligned.requestedSize,
          alignedSize: aligned.alignedSize,
          usage: usageFlags,
          isUniform: aligned.isUniform,
          padded: aligned.padded,
          label,
          materialized: false,
        });
        this._deferredBufferBytes += aligned.alignedSize;
        this._lazyBuffersCreated += 1;
        this._setIdKindBit(id, RES_KIND_BUFFER);
        this._advanceResourceGeneration('buffer', id, true);
        this._invalidateBindGroupsForBucketHandle('buffer', id);
        const bufResVer = this._bumpResourceVersion('buffer', id);
        this._invalidateSlotsForResource('buffer', id, bufResVer);
        this._buffersCreated += 1;
        this._recordInsert(existed);
        return deferredHandle;
      }

      let buffer;
      try {
        buffer = this.device.createBuffer(createDesc);
      } catch (err) {
        if (existed) {
          this._totalDeletes += 1;
          this._resourceVersions.buffer.delete(id);
          this._invalidateSlotsForResource('buffer', id, 0);
        }
        throw err;
      }
      this.buffers.set(id, buffer);
      this._setIdKindBit(id, RES_KIND_BUFFER);
      this._bufferMeta.set(id, {
        id,
        requestedSize: aligned.requestedSize,
        alignedSize: aligned.alignedSize,
        usage: usageFlags,
        isUniform: aligned.isUniform,
        padded: aligned.padded,
        label,
        materialized: true,
      });
      this._liveBufferBytes += aligned.alignedSize;
      if (this._liveBufferBytes > this._peakBufferBytes) {
        this._peakBufferBytes = this._liveBufferBytes;
      }
      if (this._deferredResourceBytes !== null && buffer && typeof buffer === 'object') {
        this._deferredResourceBytes.set(buffer, aligned.alignedSize);
      }

      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        this.resourceRegistry.register('buffer', id, buffer, {
          byteSize: aligned.alignedSize,
          label,
        });
      }

      const bufGen = this._advanceResourceGeneration('buffer', id, true);
      this._trackObjectOrigin(buffer, 'buffer', id, bufGen);
      this._invalidateBindGroupsForBucketHandle('buffer', id);
      const bufResVer = this._bumpResourceVersion('buffer', id);
      this._invalidateSlotsForResource('buffer', id, bufResVer);

      this._buffersCreated += 1;
      this._recordInsert(existed);
      return buffer;
    }

    _acquireWriteScratch(requiredBytes) {
      if (requiredBytes <= 0) {
        return null;
      }
      if (
        this._writeScratch &&
        this._writeScratch.byteLength >= requiredBytes &&
        this._writeScratch.byteLength <= this._maxWriteChunkBytes
      ) {
        return this._writeScratch;
      }
      if (requiredBytes > this._maxWriteChunkBytes) {
        return null;
      }
      const allocBytes =
        this._writeScratch && this._writeScratch.byteLength <= this._maxWriteChunkBytes
          ? Math.min(this._maxWriteChunkBytes, Math.max(requiredBytes, this._writeScratch.byteLength * 2))
          : requiredBytes;
      this._writeScratch = new Uint8Array(allocBytes);
      this._writeScratchSubLen = -1;
      this._writeScratchSubView = null;
      return this._writeScratch;
    }

    _getWriteScratchView(scratch, byteLength) {
      if (!scratch) {
        return new Uint8Array(byteLength);
      }
      if (scratch.byteLength === byteLength) {
        return scratch;
      }
      if (this._writeScratchSubLen === byteLength && this._writeScratchSubView !== null) {
        return this._writeScratchSubView;
      }
      const view = scratch.subarray(0, byteLength);
      this._writeScratchSubLen = byteLength;
      this._writeScratchSubView = view;
      return view;
    }

    writeBuffer(idOrBuffer, bufferOffset, data, dataOffset, size) {
      let buffer = null;
      let resourceId = -1;
      if (typeof idOrBuffer === 'number') {
        resourceId = idOrBuffer;
        buffer = this.buffers.get(idOrBuffer);
        if (buffer === undefined) {
          buffer =
            this._deferredBuffers.size > 0 ? this.materializeBuffer(idOrBuffer) || null : null;
        }
        if (!buffer) {
          this._missingLookups += 1;
        }
      } else if (idOrBuffer && typeof idOrBuffer === 'object') {
        if (idOrBuffer.__deferredBuffer === true && typeof idOrBuffer.id === 'number') {
          resourceId = idOrBuffer.id;
          buffer = this.materializeBuffer(idOrBuffer.id) || null;
        } else {
          buffer = idOrBuffer;
        }
      }
      if (!buffer) {
        return false;
      }

      const dstOffset = Math.max(0, Math.floor(Number(bufferOffset) || 0));
      let srcBytes;
      let srcBaseOffset = 0;
      let originalByteLength = 0;
      if (data instanceof Uint8Array) {
        srcBytes = data;
        const numOff = dataOffset !== undefined ? Number(dataOffset) : 0;
        srcBaseOffset = Number.isFinite(numOff) && numOff > 0 ? Math.floor(numOff) : 0;
        const maxLen = Math.max(0, data.byteLength - srcBaseOffset);
        if (size === undefined) {
          originalByteLength = maxLen;
        } else {
          const numSz = Number(size);
          originalByteLength = Number.isFinite(numSz) && numSz > 0 ? Math.min(maxLen, Math.floor(numSz)) : 0;
        }
      } else {
        srcBytes = normalizeBufferUploadView(data, dataOffset, size);
        originalByteLength = srcBytes.byteLength;
      }
      if (originalByteLength === 0) return true;

      const remainder = originalByteLength & (BUFFER_ALIGNMENT_BYTES - 1);
      const padded = remainder !== 0;
      const alignedByteLength = padded ? originalByteLength + (BUFFER_ALIGNMENT_BYTES - remainder) : originalByteLength;
      const isShared = sharedUploadProbe.isSharedBufferSource(srcBytes);

      if (padded) {
        this._bufferAlignPadCount += 1;
        this._warn('buffer_write_pad', resourceId, `padded writeBuffer ${originalByteLength} -> ${alignedByteLength} bytes`);
      }

      const queue = this.device.queue;
      const can5Arg = this._queueSupports5ArgWriteBuffer(queue);
      const chunkMax = this._maxWriteChunkBytes;
      if (alignedByteLength <= chunkMax) {
        const isFullView = srcBaseOffset === 0 && originalByteLength === srcBytes.byteLength;
        if (!padded && !isShared) {
          if (can5Arg) queue.writeBuffer(buffer, dstOffset, srcBytes, srcBaseOffset, originalByteLength);
          else queue.writeBuffer(buffer, dstOffset, isFullView ? srcBytes : srcBytes.subarray(srcBaseOffset, srcBaseOffset + originalByteLength));
        } else if (
          !padded && isShared &&
          (can5Arg
            ? sharedUploadProbe.tryWriteBufferShared(queue, buffer, dstOffset, srcBytes, srcBaseOffset, originalByteLength)
            : sharedUploadProbe.tryWriteBufferShared(queue, buffer, dstOffset, isFullView ? srcBytes : srcBytes.subarray(srcBaseOffset, srcBaseOffset + originalByteLength)))
        ) {
          // Zero-copy SAB direct writeBuffer succeeded.
        } else {
          const dstBuf = this._acquireWriteScratch(alignedByteLength) || new Uint8Array(alignedByteLength);
          if (isFullView) dstBuf.set(srcBytes, 0);
          else if (originalByteLength <= 256) {
            for (let i = 0; i < originalByteLength; i += 1) dstBuf[i] = srcBytes[srcBaseOffset + i];
          } else dstBuf.set(srcBytes.subarray(srcBaseOffset, srcBaseOffset + originalByteLength), 0);
          if (padded) dstBuf.fill(0, originalByteLength, alignedByteLength);
          if (can5Arg) queue.writeBuffer(buffer, dstOffset, dstBuf, 0, alignedByteLength);
          else queue.writeBuffer(buffer, dstOffset, this._getWriteScratchView(dstBuf, alignedByteLength));
        }
        this._writeChunkCalls += 1;
        if (alignedByteLength > this._peakWriteBufferCallBytes) this._peakWriteBufferCallBytes = alignedByteLength;
      } else {
        for (let off = 0; off < originalByteLength; off += chunkMax) {
          const rawLen = Math.min(chunkMax, originalByteLength - off);
          const chunkRem = rawLen & (BUFFER_ALIGNMENT_BYTES - 1);
          const chunkAlignedLen = chunkRem === 0 ? rawLen : rawLen + (BUFFER_ALIGNMENT_BYTES - chunkRem);
          const chunkSrcOff = srcBaseOffset + off;
          if (!isShared && chunkRem === 0) {
            if (can5Arg) queue.writeBuffer(buffer, dstOffset + off, srcBytes, chunkSrcOff, rawLen);
            else queue.writeBuffer(buffer, dstOffset + off, srcBytes.subarray(chunkSrcOff, chunkSrcOff + rawLen));
          } else if (
            isShared && chunkRem === 0 &&
            (can5Arg
              ? sharedUploadProbe.tryWriteBufferShared(queue, buffer, dstOffset + off, srcBytes, chunkSrcOff, rawLen)
              : sharedUploadProbe.tryWriteBufferShared(queue, buffer, dstOffset + off, srcBytes.subarray(chunkSrcOff, chunkSrcOff + rawLen)))
          ) {
            // Zero-copy SAB chunk writeBuffer succeeded.
          } else {
            const dstBuf = this._acquireWriteScratch(chunkAlignedLen) || new Uint8Array(chunkAlignedLen);
            dstBuf.set(srcBytes.subarray(chunkSrcOff, chunkSrcOff + rawLen), 0);
            if (chunkRem !== 0) dstBuf.fill(0, rawLen, chunkAlignedLen);
            if (can5Arg) queue.writeBuffer(buffer, dstOffset + off, dstBuf, 0, chunkAlignedLen);
            else queue.writeBuffer(buffer, dstOffset + off, this._getWriteScratchView(dstBuf, chunkAlignedLen));
          }
          this._writeChunkCalls += 1;
          if (chunkAlignedLen > this._peakWriteBufferCallBytes) this._peakWriteBufferCallBytes = chunkAlignedLen;
        }
        this._chunkedWrites += 1;
      }

      this._bufferWrites += 1;
      return true;
    }

    // -------------------------------------------------------------------------
    // Deferred GPU destruction & live/peak byte accounting (delegated)
    // -------------------------------------------------------------------------

    beginFrame() {
      this._inFrame = true;
      return true;
    }

    _destroySingleResourceNow(resource, kind) {
      return getLru().destroySingleResourceNowOnTable(this, resource, kind);
    }

    _releaseDeferredBatch(batch) {
      return getLru().releaseDeferredBatchOnTable(this, batch);
    }

    _destroyBatchNow(batch) {
      return getLru().destroyBatchNowOnTable(this, batch);
    }

    _destroyOrDefer(resource, kind = '') {
      return getLru().destroyOrDeferOnTable(this, resource, kind);
    }

    _getPendingDeferredDestroyCount() {
      return getLru().getPendingDeferredDestroyCountOnTable(this);
    }

    endFrame(queue) {
      return getLru().endFrameOnTable(this, queue);
    }

    flushDeferredDestroys() {
      return getLru().flushDeferredDestroysOnTable(this);
    }

    trimWriteScratch() {
      this._writeScratchSubLen = -1;
      this._writeScratchSubView = null;
      return getLru().trimWriteScratchOnTable(this);
    }

    getMemoryStats() {
      const base = getLru().getMemoryStatsOnTable(this);
      base.deferredBuffersActive = this._deferredBuffers.size;
      base.deferredBufferBytes = this._deferredBufferBytes;
      base.deferredBufferBytesSaved = this._deferredBufferBytesSaved;
      base.maxEagerBufferBytes = this._maxEagerBufferBytes;
      base.maxWriteBufferChunkBytes = this._maxWriteChunkBytes;
      base.memoryProfile = this._memoryProfile;
      base.pressureLevel = this._pressureLevel;
      return base;
    }

    // -------------------------------------------------------------------------
    // Texture, texture view, sampler & shader module lifecycle
    // -------------------------------------------------------------------------

    isViewDimensionCompatible(textureDimension, viewDimension) {
      return isViewDimensionCompatible(textureDimension, viewDimension);
    }

    _resolveActualTextureDimension(texture, textureId) {
      return resolveActualTextureDimension(texture, this._textureMeta, textureId);
    }

    _sanitizeViewDescriptorForTexture(texture, viewDesc, textureId) {
      const out = sanitizeViewDescriptorForTextureInto(
        this._scratchSanitizedViewResult,
        texture,
        viewDesc,
        this._textureMeta,
        textureId
      );
      if (out.adjusted) {
        this._viewDimensionGuardCount += 1;
        this._warn(
          'texture_view_dimension_guard',
          typeof textureId === 'number' ? textureId : -1,
          `adjusted incompatible view dimension ${String(out.requestedDim)} -> ${out.textureDimension} for ${out.textureDimension} texture`
        );
      }
      return out;
    }

    createTexture(id, descriptor, options = {}) {
      const promote1DTo2D =
        options && options.promote1DTo2D !== undefined
          ? Boolean(options.promote1DTo2D)
          : this._promote1DTo2D;
      const sanitized = sanitizeTextureDescriptor(descriptor, this.device, {
        useV1FormatTable: Boolean(options && options.useV1FormatTable),
        promote1DTo2D,
      });

      if (sanitized.promoted1DTo2D) {
        this._promoted1DTo2DCount += 1;
        this._warn(
          'promote_1d_to_2d',
          id,
          `promoted 1d texture to 2d (${sanitized.descriptor.size.width}x1)`
        );
      }
      if (sanitized.bcFormatFallback) {
        this._bcFormatFallbackCount += 1;
        this._warn(
          'bc_format_fallback',
          id,
          `${sanitized.originalFormat} -> ${sanitized.effectiveFormat}`
        );
      }
      if (sanitized.bcDimensionAligned) {
        this._bcDimensionAlignCount += 1;
        this._warn(
          'bc_dimension_align',
          id,
          `aligned BC dimensions to ${sanitized.descriptor.size.width}x${sanitized.descriptor.size.height}`
        );
      }
      if (sanitized.mipClamped) {
        this._mipClampCount += 1;
        this._warn(
          'mip_clamp',
          id,
          `clamped mipLevelCount to ${sanitized.descriptor.mipLevelCount}`
        );
      }
      if (sanitized.sampleClamped) {
        this._sampleClampCount += 1;
        this._warn(
          'sample_clamp',
          id,
          `clamped sampleCount to ${sanitized.descriptor.sampleCount}`
        );
      }

      const existed = this.textures.has(id);
      this._destroyTextureInternal(id, false);

      let texture;
      try {
        texture = this.device.createTexture(sanitized.descriptor);
      } catch (err) {
        if (existed) {
          this._totalDeletes += 1;
          this._resourceVersions.texture.delete(id);
          this._invalidateSlotsForResource('texture', id, 0);
        }
        throw err;
      }

      let textureView = null;
      if (texture && typeof texture.createView === 'function') {
        try {
          textureView = texture.createView();
        } catch (err) {
          // Ensure newly allocated GPUTexture is not leaked if createView() throws.
          this._destroySingleResourceNow(texture, 'texture');
          if (existed) {
            this._totalDeletes += 1;
            this._resourceVersions.texture.delete(id);
            this._invalidateSlotsForResource('texture', id, 0);
          }
          throw err;
        }
      }

      this.textures.set(id, texture);
      this._setIdKindBit(id, textureView ? RES_KIND_TEXTURE | RES_KIND_TEXTURE_VIEW : RES_KIND_TEXTURE);
      const texGen = this._advanceResourceGeneration('texture', id, true);
      this._trackObjectOrigin(texture, 'texture', id, texGen);

      if (textureView) {
        this.textureViews.set(id, textureView);
        this._linkTextureViewParent(id, id);
        const viewGen = this._advanceResourceGeneration('textureView', id, true);
        this._trackObjectOrigin(textureView, 'textureView', id, viewGen, id, texGen);
      } else {
        this._unlinkTextureViewParent(id);
        this._liveResourceGenerations.textureView.delete(id);
      }

      const estimatedBytes = estimateTextureByteSize(
        sanitized.descriptor.size.width,
        sanitized.descriptor.size.height,
        sanitized.descriptor.size.depthOrArrayLayers,
        sanitized.descriptor.mipLevelCount,
        sanitized.effectiveFormat,
        sanitized.descriptor.dimension,
        sanitized.descriptor.sampleCount
      );
      const meta = {
        id,
        width: sanitized.descriptor.size.width,
        height: sanitized.descriptor.size.height,
        depthOrArrayLayers: sanitized.descriptor.size.depthOrArrayLayers,
        mipLevelCount: sanitized.descriptor.mipLevelCount,
        sampleCount: sanitized.descriptor.sampleCount,
        dimension: sanitized.descriptor.dimension,
        format: sanitized.effectiveFormat,
        originalFormat: sanitized.originalFormat,
        usage: sanitized.descriptor.usage,
        byteSize: estimatedBytes,
        viewFormats:
          sanitized.descriptor.viewFormats && sanitized.descriptor.viewFormats.length > 0
            ? sanitized.descriptor.viewFormats.slice()
            : EMPTY_VIEW_FORMATS,
        bcFormatFallback: sanitized.bcFormatFallback,
        bcDimensionAligned: sanitized.bcDimensionAligned,
        mipClamped: sanitized.mipClamped,
        sampleClamped: sanitized.sampleClamped,
        promoted1DTo2D: sanitized.promoted1DTo2D,
      };
      this._textureMeta.set(id, meta);
      this._liveTextureBytes += estimatedBytes;
      if (this._liveTextureBytes > this._peakTextureBytes) {
        this._peakTextureBytes = this._liveTextureBytes;
      }
      if (this._deferredResourceBytes !== null && texture && typeof texture === 'object') {
        this._deferredResourceBytes.set(texture, estimatedBytes);
      }

      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        const label = sanitized.descriptor.label || `texture:${id}`;
        this.resourceRegistry.register('texture', id, texture, {
          byteSize: estimatedBytes,
          label,
        });
        if (textureView) {
          this.resourceRegistry.register('textureView', id, textureView, {
            byteSize: 0,
            label: `textureView:${id}`,
          });
        }
      }

      this._invalidateBindGroupsForBucketHandle('texture', id);
      this._invalidateBindGroupsForBucketHandle('textureView', id);
      const texResVer = this._bumpResourceVersion('texture', id);
      this._invalidateSlotsForResource('texture', id, texResVer);

      this._texturesCreated += 1;
      if (options.isTexture2) {
        this._texture2Created += 1;
      }
      this._recordInsert(existed);
      return texture;
    }

    setTexture(id, texture, options = {}) {
      if (!texture || typeof texture !== 'object') {
        throw new TypeError('ResourceTable setTexture requires a texture object');
      }
      const existing = this.textures.get(id);
      if (existing === texture) {
        return texture;
      }

      const opts = options && typeof options === 'object' ? options : {};
      const { estimatedBytes, meta } = normalizeExternalTextureMeta(id, texture, opts);

      let textureView = null;
      if (opts.view && typeof opts.view === 'object') {
        textureView = opts.view;
      } else if (opts.createView !== false && typeof texture.createView === 'function') {
        if (opts.viewDescriptor !== undefined) {
          const guarded = this._sanitizeViewDescriptorForTexture(texture, opts.viewDescriptor, id);
          textureView =
            guarded.viewDesc !== undefined
              ? texture.createView(guarded.viewDesc)
              : texture.createView();
        } else {
          textureView = texture.createView();
        }
      }

      const existed = this.textures.has(id);
      if (existed) {
        this._destroyTextureInternal(id, false);
      }

      this.textures.set(id, texture);
      this._setIdKindBit(id, textureView ? RES_KIND_TEXTURE | RES_KIND_TEXTURE_VIEW : RES_KIND_TEXTURE);
      const texGen = this._advanceResourceGeneration('texture', id, true);
      this._trackObjectOrigin(texture, 'texture', id, texGen);

      if (textureView) {
        this.textureViews.set(id, textureView);
        this._linkTextureViewParent(id, id);
        const viewGen = this._advanceResourceGeneration('textureView', id, true);
        this._trackObjectOrigin(textureView, 'textureView', id, viewGen, id, texGen);
      } else {
        this._unlinkTextureViewParent(id);
        this._liveResourceGenerations.textureView.delete(id);
      }

      this._textureMeta.set(id, meta);
      this._liveTextureBytes += estimatedBytes;
      if (this._liveTextureBytes > this._peakTextureBytes) {
        this._peakTextureBytes = this._liveTextureBytes;
      }
      if (this._deferredResourceBytes !== null && texture && typeof texture === 'object') {
        this._deferredResourceBytes.set(texture, estimatedBytes);
      }

      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        const label = opts.label || texture.label || `texture:${id}`;
        this.resourceRegistry.register('texture', id, texture, {
          byteSize: estimatedBytes,
          label,
        });
        if (textureView) {
          this.resourceRegistry.register('textureView', id, textureView, {
            byteSize: 0,
            label: `textureView:${id}`,
          });
        }
      }

      this._invalidateBindGroupsForBucketHandle('texture', id);
      this._invalidateBindGroupsForBucketHandle('textureView', id);
      const texResVer = this._bumpResourceVersion('texture', id);
      this._invalidateSlotsForResource('texture', id, texResVer);

      this._recordInsert(existed);
      return texture;
    }

    createTexture2(idOrView, descriptorOrOffset, payloadBytes, options) {
      if (idOrView instanceof DataView) {
        return this.createTexture2FromPacket(
          idOrView,
          typeof descriptorOrOffset === 'number' ? descriptorOrOffset : 0,
          typeof payloadBytes === 'number' ? payloadBytes : undefined,
          payloadBytes && typeof payloadBytes === 'object' ? payloadBytes : options
        );
      }
      const opts =
        payloadBytes && typeof payloadBytes === 'object'
          ? payloadBytes
          : options && typeof options === 'object'
            ? options
            : {};
      return this.createTexture(idOrView, descriptorOrOffset, {
        useV1FormatTable: false,
        isTexture2: true,
        promote1DTo2D: opts.promote1DTo2D,
      });
    }

    createTexture2FromPacket(view, payloadOffset = 0, payloadBytes, options = {}) {
      const decoded = decodeCreateTexture2Into(
        this._scratchTex2Decode,
        view,
        payloadOffset,
        payloadBytes
      );
      if (decoded.error) {
        this._recordError(decoded.error);
        return { id: decoded.id, error: decoded.error };
      }

      const opts = options && typeof options === 'object' ? options : {};
      try {
        const texture = this.createTexture(decoded.id, decoded.descriptor, {
          useV1FormatTable: false,
          isTexture2: true,
          promote1DTo2D: opts.promote1DTo2D,
        });
        return {
          id: decoded.id,
          texture,
          view: this.textureViews.get(decoded.id) || null,
          meta: this._textureMeta.get(decoded.id) || null,
        };
      } catch (err) {
        const msg = `CreateTexture2 ${decoded.id}: ${String(err && err.message ? err.message : err)}`;
        this._recordError(msg);
        return { id: decoded.id, error: msg };
      }
    }

    createTextureView(id, textureIdOrDescriptor, viewDescriptorArg) {
      let textureId = id;
      let viewDesc;
      if (typeof textureIdOrDescriptor === 'number') {
        textureId = textureIdOrDescriptor;
        viewDesc = viewDescriptorArg;
      } else {
        viewDesc = textureIdOrDescriptor;
      }

      const texture = this.textures.get(textureId);
      if (!texture || typeof texture.createView !== 'function') {
        this._missingLookups += 1;
        return undefined;
      }

      const guarded = this._sanitizeViewDescriptorForTexture(texture, viewDesc, textureId);
      const view =
        guarded.viewDesc !== undefined ? texture.createView(guarded.viewDesc) : texture.createView();

      const existed = this.textureViews.has(id);
      if (existed) {
        this._advanceResourceGeneration('textureView', id, false);
        this._invalidateBindGroupsForBucketHandle('textureView', id);
      }

      this.textureViews.set(id, view);
      this._setIdKindBit(id, RES_KIND_TEXTURE_VIEW);
      this._linkTextureViewParent(id, textureId);

      const parentTexGen = this._liveResourceGenerations.texture.get(textureId) || 0;
      const viewGen = this._advanceResourceGeneration('textureView', id, true);
      this._trackObjectOrigin(view, 'textureView', id, viewGen, textureId, parentTexGen);
      this._invalidateBindGroupsForBucketHandle('textureView', id);

      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        this.resourceRegistry.register('textureView', id, view, {
          byteSize: 0,
          label: (viewDesc && viewDesc.label) || `textureView:${id}`,
        });
      }

      const texResVer = this._bumpResourceVersion('texture', textureId);
      this._invalidateSlotsForResource('texture', textureId, texResVer);
      if (id !== textureId) {
        const viewSlotVer = this._bumpResourceVersion('texture', id);
        this._invalidateSlotsForResource('texture', id, viewSlotVer);
      }

      return view;
    }

    createSampler(id, descriptor = {}) {
      const existed = this.samplers.has(id);
      const sampler = this.device.createSampler(descriptor);
      if (existed) {
        this._advanceResourceGeneration('sampler', id, false);
        this._invalidateBindGroupsForBucketHandle('sampler', id);
      }
      this.samplers.set(id, sampler);
      this._setIdKindBit(id, RES_KIND_SAMPLER);
      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        this.resourceRegistry.register('sampler', id, sampler, {
          byteSize: 0,
          label: descriptor.label || `sampler:${id}`,
        });
      }
      const sampGen = this._advanceResourceGeneration('sampler', id, true);
      this._trackObjectOrigin(sampler, 'sampler', id, sampGen);
      this._invalidateBindGroupsForBucketHandle('sampler', id);
      const sampResVer = this._bumpResourceVersion('sampler', id);
      this._invalidateSlotsForResource('sampler', id, sampResVer);
      this._samplersCreated += 1;
      this._recordInsert(existed);
      return sampler;
    }

    createShaderModule(id, descriptor) {
      const existed = this.shaderModules.has(id);
      const mod = this.device.createShaderModule(descriptor);
      if (existed) {
        this._advanceResourceGeneration('shaderModule', id, false);
        this._invalidateBindGroupsForBucketHandle('shaderModule', id);
      }
      this.shaderModules.set(id, mod);
      this._setIdKindBit(id, RES_KIND_SHADER_MODULE);
      if (this.resourceRegistry && typeof this.resourceRegistry.register === 'function') {
        this.resourceRegistry.register('shaderModule', id, mod, {
          byteSize: 0,
          label: (descriptor && descriptor.label) || `shaderModule:${id}`,
        });
      }
      const modGen = this._advanceResourceGeneration('shaderModule', id, true);
      this._trackObjectOrigin(mod, 'shaderModule', id, modGen);
      this._invalidateBindGroupsForBucketHandle('shaderModule', id);
      const modResVer = this._bumpResourceVersion('shaderModule', id);
      this._invalidateSlotsForResource('shaderModule', id, modResVer);
      this._shaderModulesCreated += 1;
      this._recordInsert(existed);
      return mod;
    }

    getBuffer(id) {
      let value = this.buffers.get(id);
      if (value === undefined && this._deferredBuffers.size > 0 && this._deferredBuffers.has(id)) {
        value = this.materializeBuffer(id);
      }
      if (value === undefined) {
        this._missingLookups += 1;
      }
      return value;
    }

    getBufferMeta(id) {
      const meta = this._bufferMeta.get(id);
      if (meta === undefined) {
        this._missingLookups += 1;
        return undefined;
      }
      return {
        id: meta.id,
        requestedSize: meta.requestedSize,
        alignedSize: meta.alignedSize,
        usage: meta.usage,
        isUniform: meta.isUniform,
        padded: meta.padded,
        label: meta.label,
        materialized: meta.materialized !== false,
      };
    }

    hasBuffer(id) {
      return this.buffers.has(id) || (this._deferredBuffers.size > 0 && this._deferredBuffers.has(id));
    }

    getTexture(id) {
      const value = this.textures.get(id);
      if (value === undefined) {
        this._missingLookups += 1;
      }
      return value;
    }

    getTextureView(id) {
      const value = this.textureViews.get(id);
      if (value === undefined) {
        this._missingLookups += 1;
      }
      return value;
    }

    getTextureMeta(id) {
      const meta = this._textureMeta.get(id);
      if (meta === undefined) {
        this._missingLookups += 1;
        return undefined;
      }
      return {
        id: meta.id,
        width: meta.width,
        height: meta.height,
        depthOrArrayLayers: meta.depthOrArrayLayers,
        mipLevelCount: meta.mipLevelCount,
        sampleCount: meta.sampleCount,
        dimension: meta.dimension,
        format: meta.format,
        originalFormat: meta.originalFormat,
        usage: meta.usage,
        byteSize: meta.byteSize,
        viewFormats: meta.viewFormats.length > 0 ? meta.viewFormats.slice() : [],
        bcFormatFallback: meta.bcFormatFallback,
        bcDimensionAligned: meta.bcDimensionAligned,
        mipClamped: meta.mipClamped,
        sampleClamped: meta.sampleClamped,
        promoted1DTo2D: meta.promoted1DTo2D,
      };
    }

    hasTexture(id) {
      return this.textures.has(id);
    }

    getSampler(id) {
      const value = this.samplers.get(id);
      if (value === undefined) {
        this._missingLookups += 1;
      }
      return value;
    }

    getShaderModule(id) {
      const value = this.shaderModules.get(id);
      if (value === undefined) {
        this._missingLookups += 1;
      }
      return value;
    }

    _destroyBufferInternal(id, countDelete) {
      const existing = this.buffers.get(id);
      if (!existing) {
        const deferred = this._deferredBuffers.get(id);
        if (!deferred) {
          return false;
        }
        this._deferredBuffers.delete(id);
        this._clearIdKindBit(id, RES_KIND_BUFFER);
        this._bufferMeta.delete(id);
        const savedBytes = deferred.aligned ? deferred.aligned.alignedSize : 0;
        this._deferredBufferBytes = Math.max(0, this._deferredBufferBytes - savedBytes);
        this._deferredBufferBytesSaved += savedBytes;
        this._lazyBuffersDestroyedUnmaterialized += 1;
        this._destroyCount += 1;
        this._advanceResourceGeneration('buffer', id, false);
        this._invalidateBindGroupsForBucketHandle('buffer', id);
        if (countDelete) {
          this._totalDeletes += 1;
          this._resourceVersions.buffer.delete(id);
          this._invalidateSlotsForResource('buffer', id, 0);
        }
        return true;
      }
      if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
        const retired = this.resourceRegistry.retire('buffer', id);
        if (!retired && typeof existing.destroy === 'function') {
          this._destroyOrDefer(existing, 'buffer');
        }
      } else if (typeof existing.destroy === 'function') {
        this._destroyOrDefer(existing, 'buffer');
      }
      const prevMeta = this._bufferMeta.get(id);
      if (prevMeta && typeof prevMeta.alignedSize === 'number' && prevMeta.alignedSize > 0) {
        this._liveBufferBytes = Math.max(0, this._liveBufferBytes - prevMeta.alignedSize);
      }
      this.buffers.delete(id);
      this._deferredBuffers.delete(id);
      this._clearIdKindBit(id, RES_KIND_BUFFER);
      this._bufferMeta.delete(id);
      this._destroyCount += 1;
      this._advanceResourceGeneration('buffer', id, false);
      this._invalidateBindGroupsForBucketHandle('buffer', id);
      if (countDelete) {
        this._totalDeletes += 1;
        this._resourceVersions.buffer.delete(id);
        this._invalidateSlotsForResource('buffer', id, 0);
      }
      return true;
    }

    destroyBuffer(id) {
      return this._destroyBufferInternal(id, true);
    }

    _destroyTextureInternal(id, countDelete) {
      const existing = this.textures.get(id);
      if (!existing) {
        if (this.textureViews.delete(id)) {
          this._clearIdKindBit(id, RES_KIND_TEXTURE_VIEW);
          this._unlinkTextureViewParent(id);
          this._advanceResourceGeneration('textureView', id, false);
          this._invalidateBindGroupsForBucketHandle('textureView', id);
        }
        this._textureMeta.delete(id);
        return false;
      }
      if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
        const retiredTex = this.resourceRegistry.retire('texture', id);
        this.resourceRegistry.retire('textureView', id);
        if (!retiredTex && typeof existing.destroy === 'function') {
          this._destroyOrDefer(existing, 'texture');
        }
      } else if (typeof existing.destroy === 'function') {
        this._destroyOrDefer(existing, 'texture');
      }
      const childViews = this._textureChildViews.get(id);
      if (childViews !== undefined) {
        this._textureChildViews.delete(id);
      }

      const prevTexMeta = this._textureMeta.get(id);
      if (prevTexMeta && typeof prevTexMeta.byteSize === 'number' && prevTexMeta.byteSize > 0) {
        this._liveTextureBytes = Math.max(0, this._liveTextureBytes - prevTexMeta.byteSize);
      }
      this.textures.delete(id);
      this.textureViews.delete(id);
      this._clearIdKindBit(id, RES_KIND_TEXTURE | RES_KIND_TEXTURE_VIEW);
      this._textureViewParents.delete(id);
      this._textureMeta.delete(id);
      this._destroyCount += 1;

      this._advanceResourceGeneration('texture', id, false);
      this._advanceResourceGeneration('textureView', id, false);
      this._invalidateBindGroupsForBucketHandle('texture', id);
      this._invalidateBindGroupsForBucketHandle('textureView', id);

      if (childViews !== undefined) {
        for (const childViewId of childViews) {
          if (childViewId === id) {
            continue;
          }
          this.textureViews.delete(childViewId);
          this._clearIdKindBit(childViewId, RES_KIND_TEXTURE_VIEW);
          this._textureViewParents.delete(childViewId);
          if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
            this.resourceRegistry.retire('textureView', childViewId);
          }
          this._advanceResourceGeneration('textureView', childViewId, false);
          this._invalidateBindGroupsForBucketHandle('textureView', childViewId);
          this._resourceVersions.texture.delete(childViewId);
          this._invalidateSlotsForResource('texture', childViewId, 0);
        }
      }

      if (countDelete) {
        this._totalDeletes += 1;
        this._resourceVersions.texture.delete(id);
        this._invalidateSlotsForResource('texture', id, 0);
      }
      return true;
    }

    destroyTexture(id) {
      return this._destroyTextureInternal(id, true);
    }

    destroyTextureView(id) {
      if (!this.textureViews.delete(id)) {
        return false;
      }
      this._clearIdKindBit(id, RES_KIND_TEXTURE_VIEW);
      const parentId = this._unlinkTextureViewParent(id);
      if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
        this.resourceRegistry.retire('textureView', id);
      }
      this._advanceResourceGeneration('textureView', id, false);
      this._invalidateBindGroupsForBucketHandle('textureView', id);
      if (parentId !== undefined && parentId !== id) {
        this._resourceVersions.texture.delete(id);
      }
      this._invalidateSlotsForResource('texture', id, 0);
      return true;
    }

    destroySampler(id) {
      if (!this.samplers.delete(id)) {
        return false;
      }
      this._clearIdKindBit(id, RES_KIND_SAMPLER);
      if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
        this.resourceRegistry.retire('sampler', id);
      }
      this._destroyCount += 1;
      this._totalDeletes += 1;
      this._resourceVersions.sampler.delete(id);
      this._advanceResourceGeneration('sampler', id, false);
      this._invalidateBindGroupsForBucketHandle('sampler', id);
      this._invalidateSlotsForResource('sampler', id, 0);
      return true;
    }

    destroyShaderModule(id) {
      if (!this.shaderModules.delete(id)) {
        return false;
      }
      this._clearIdKindBit(id, RES_KIND_SHADER_MODULE);
      if (this.resourceRegistry && typeof this.resourceRegistry.retire === 'function') {
        this.resourceRegistry.retire('shaderModule', id);
      }
      this._destroyCount += 1;
      this._totalDeletes += 1;
      this._resourceVersions.shaderModule.delete(id);
      this._advanceResourceGeneration('shaderModule', id, false);
      this._invalidateBindGroupsForBucketHandle('shaderModule', id);
      this._invalidateSlotsForResource('shaderModule', id, 0);
      return true;
    }

    destroy(id) {
      if (arguments.length === 0 || id === undefined) {
        if (this._destroyed) {
          return { destroyedDeferred: 0, clearedBindGroups: 0, releasedScratchBytes: 0, clearedSlots: 0 };
        }
        this.destroyAll();
        this._cachedWriteQueue = null;
        this._cachedWriteQueue5Arg = false;
        return getLru().destroyLruAndLifecycleStateOnTable(this);
      }
      const mask = this._idKindMask.get(id);
      if (mask === undefined) {
        return 0;
      }
      let count = 0;
      if ((mask & RES_KIND_BUFFER) !== 0 && this.destroyBuffer(id)) count += 1;
      if ((mask & (RES_KIND_TEXTURE | RES_KIND_TEXTURE_VIEW)) !== 0 && this.destroyTexture(id)) count += 1;
      if ((mask & RES_KIND_SAMPLER) !== 0 && this.destroySampler(id)) count += 1;
      if ((mask & RES_KIND_SHADER_MODULE) !== 0 && this.destroyShaderModule(id)) count += 1;
      return count;
    }

    // -------------------------------------------------------------------------
    // Fast descriptor slot cache & monotonic versioned bind-group invalidation
    // -------------------------------------------------------------------------

    get tableVersion() {
      return this._tableVersion;
    }

    get maxSlots() {
      return this._maxSlots;
    }

    get deviceLost() {
      return this._deviceLost;
    }

    get isDestroyed() {
      return this._destroyed;
    }

    getTableVersion() {
      return this._tableVersion;
    }

    _getSlotEntry(slotIndex) {
      if (!isValidSlotIndex(slotIndex, this._maxSlots)) {
        return undefined;
      }
      return slotIndex < this._fastSlotCapacity
        ? this._fastSlots[slotIndex]
        : this._overflowSlots.get(slotIndex);
    }

    getSlotVersion(slotIndex) {
      if (!isValidSlotIndex(slotIndex, this._maxSlots)) {
        return 0;
      }
      const entry =
        slotIndex < this._fastSlotCapacity
          ? this._fastSlots[slotIndex]
          : this._overflowSlots.get(slotIndex);
      return entry !== undefined ? entry.version : this._slotVersionFloor;
    }

    hasSlot(slotIndex) {
      const entry = this._getSlotEntry(slotIndex);
      return Boolean(entry && entry.bound);
    }

    _buildSlotSnapshot(entry) {
      return buildSlotSnapshot(entry);
    }

    getSlot(slotIndex) {
      this._slotLookups += 1;
      const entry = this._getSlotEntry(slotIndex);
      if (!entry || !entry.bound) {
        return undefined;
      }
      if (entry.snapshot === null) {
        entry.snapshot = this._buildSlotSnapshot(entry);
      }
      return entry.snapshot;
    }

    setSlot(slotIndex, descriptorOrHandle, viewParamsArg) {
      if (!isValidSlotIndex(slotIndex, this._maxSlots)) {
        throw new RangeError(
          `ResourceTable slotIndex must be an integer in [0, ${this._maxSlots - 1}], got ${slotIndex}`
        );
      }

      if (descriptorOrHandle === null || descriptorOrHandle === undefined) {
        const cleared = this.clearSlot(slotIndex);
        if (cleared) {
          this._slotWrites += 1;
          return true;
        }
        this._elidedNoOpWrites += 1;
        return false;
      }

      const parsed = parseSlotDescriptorInto(
        this._scratchSlotDesc,
        descriptorOrHandle,
        viewParamsArg
      );
      const kind = parsed.kind;
      const handle = parsed.handle;
      const directResource = parsed.directResource;
      const offset = parsed.offset;
      const size = parsed.size;
      const format = parsed.format;
      const dimension = parsed.dimension;
      const aspect = parsed.aspect;
      const baseMipLevel = parsed.baseMipLevel;
      const mipLevelCount = parsed.mipLevelCount;
      const baseArrayLayer = parsed.baseArrayLayer;
      const arrayLayerCount = parsed.arrayLayerCount;
      const usage = parsed.usage;
      const extraViewParams = parsed.extraViewParams;
      const extraViewKey = parsed.extraViewKey;
      const resourceVersion =
        directResource !== null ? 0 : this._getResourceVersion(kind, handle);

      const useFastArray = slotIndex < this._fastSlotCapacity;
      let entry = useFastArray
        ? this._fastSlots[slotIndex]
        : this._overflowSlots.get(slotIndex);

      if (
        entry !== undefined &&
        entry.bound &&
        entry.kind === kind &&
        entry.handle === handle &&
        entry.resource === directResource &&
        entry.resourceVersion === resourceVersion &&
        entry.offset === offset &&
        entry.size === size &&
        entry.format === format &&
        entry.dimension === dimension &&
        entry.aspect === aspect &&
        entry.baseMipLevel === baseMipLevel &&
        entry.mipLevelCount === mipLevelCount &&
        entry.baseArrayLayer === baseArrayLayer &&
        entry.arrayLayerCount === arrayLayerCount &&
        entry.usage === usage &&
        entry.extraViewKey === extraViewKey
      ) {
        this._elidedNoOpWrites += 1;
        return false;
      }

      const wasBound = Boolean(entry && entry.bound);
      const prevKind = wasBound ? entry.kind : null;
      const prevHandle = wasBound ? entry.handle : null;
      const refChanged = !wasBound || prevKind !== kind || prevHandle !== handle;
      if (wasBound && prevHandle !== null && refChanged) {
        this._removeSlotResourceRef(prevKind, prevHandle, slotIndex);
      }

      if (entry === undefined) {
        const initVersion = this._slotVersionFloor + 1;
        if (initVersion > this._maxSlotVersionSeen) {
          this._maxSlotVersionSeen = initVersion;
        }
        entry = {
          slot: slotIndex,
          bound: true,
          version: initVersion,
          kind,
          handle,
          resource: directResource,
          resourceVersion,
          offset,
          size,
          format,
          dimension,
          aspect,
          baseMipLevel,
          mipLevelCount,
          baseArrayLayer,
          arrayLayerCount,
          usage,
          extraViewParams,
          extraViewKey,
          cachedView: null,
          snapshot: null,
          _boundListIdx: -1,
        };
        if (useFastArray) {
          this._fastSlots[slotIndex] = entry;
        } else {
          this._overflowSlots.set(slotIndex, entry);
        }
      } else {
        if (!useFastArray && this._overflowSlotTombstones.size > 0) {
          this._overflowSlotTombstones.delete(slotIndex);
        }
        entry.bound = true;
        entry.version += 1;
        if (entry.version > this._maxSlotVersionSeen) {
          this._maxSlotVersionSeen = entry.version;
        }
        entry.kind = kind;
        entry.handle = handle;
        entry.resource = directResource;
        entry.resourceVersion = resourceVersion;
        entry.offset = offset;
        entry.size = size;
        entry.format = format;
        entry.dimension = dimension;
        entry.aspect = aspect;
        entry.baseMipLevel = baseMipLevel;
        entry.mipLevelCount = mipLevelCount;
        entry.baseArrayLayer = baseArrayLayer;
        entry.arrayLayerCount = arrayLayerCount;
        entry.usage = usage;
        entry.extraViewParams = extraViewParams;
        entry.extraViewKey = extraViewKey;
        entry.cachedView = null;
        entry.snapshot = null;
      }

      if (handle !== null && refChanged) {
        this._addSlotResourceRef(kind, handle, slotIndex);
      }

      if (!wasBound) {
        if (useFastArray) {
          entry._boundListIdx = this._boundFastSlotIndices.length;
          this._boundFastSlotIndices.push(slotIndex);
        }
        this._activeSlots += 1;
      } else {
        getLru().invalidateBindGroupsForSlotOnTable(this, slotIndex);
      }
      this._tableVersion += 1;
      this._slotWrites += 1;
      return true;
    }

    _recordOverflowSlotTombstone(slotIndex) {
      return getLru().recordOverflowSlotTombstoneOnTable(this, slotIndex);
    }

    _resetBoundSlotEntry(entry) {
      entry.bound = false;
      entry.handle = null;
      entry.resource = null;
      entry.resourceVersion = 0;
      entry.offset = 0;
      entry.size = undefined;
      entry.format = undefined;
      entry.dimension = undefined;
      entry.aspect = undefined;
      entry.baseMipLevel = 0;
      entry.mipLevelCount = undefined;
      entry.baseArrayLayer = 0;
      entry.arrayLayerCount = undefined;
      entry.usage = undefined;
      entry.extraViewParams = null;
      entry.extraViewKey = '';
      entry.cachedView = null;
      entry.snapshot = null;
      entry._boundListIdx = -1;
      entry.version += 1;
      if (entry.version > this._maxSlotVersionSeen) {
        this._maxSlotVersionSeen = entry.version;
      }
    }

    clearSlot(slotIndex) {
      const entry = this._getSlotEntry(slotIndex);
      if (!entry || !entry.bound) {
        return false;
      }
      if (entry.handle !== null) {
        this._removeSlotResourceRef(entry.kind, entry.handle, slotIndex);
      }
      const listIdx = entry._boundListIdx;
      if (listIdx >= 0) {
        const list = this._boundFastSlotIndices;
        const lastIdx = list.length - 1;
        if (listIdx !== lastIdx) {
          const movedSlot = list[lastIdx];
          list[listIdx] = movedSlot;
          const movedEntry = this._fastSlots[movedSlot];
          if (movedEntry) {
            movedEntry._boundListIdx = listIdx;
          }
        }
        list.pop();
      }
      this._resetBoundSlotEntry(entry);
      if (slotIndex >= this._fastSlotCapacity) {
        this._recordOverflowSlotTombstone(slotIndex);
      }
      getLru().invalidateBindGroupsForSlotOnTable(this, slotIndex);
      this._activeSlots -= 1;
      this._tableVersion += 1;
      return true;
    }

    clearSlots() {
      if (this._activeSlots === 0) {
        return 0;
      }
      let cleared = 0;
      const list = this._boundFastSlotIndices;
      for (let i = 0; i < list.length; i += 1) {
        const entry = this._fastSlots[list[i]];
        if (entry && entry.bound) {
          this._resetBoundSlotEntry(entry);
          cleared += 1;
        }
      }
      list.length = 0;
      if (this._overflowSlots.size > 0) {
        for (const entry of this._overflowSlots.values()) {
          if (entry && entry.bound) {
            this._resetBoundSlotEntry(entry);
            this._recordOverflowSlotTombstone(entry.slot);
            cleared += 1;
          }
        }
      }
      this._resourceSlotRefs.buffer.clear();
      this._resourceSlotRefs.texture.clear();
      this._resourceSlotRefs.sampler.clear();
      this._resourceSlotRefs.shaderModule.clear();
      this._resourceSlotRefs.generic.clear();
      getLru().invalidateBindGroupsForAllSlotsOnTable(this);
      this._activeSlots = 0;
      if (cleared > 0) {
        this._tableVersion += 1;
      }
      return cleared;
    }

    _resolveSlotEntry(entry) {
      if (entry.resource !== null) {
        return entry.resource;
      }
      if (entry.handle === null) {
        return undefined;
      }
      if (entry.kind === 'buffer') {
        const buf = this.buffers.get(entry.handle);
        return buf !== undefined
          ? buf
          : this._deferredBuffers.size > 0
            ? this.materializeBuffer(entry.handle)
            : undefined;
      }
      if (entry.kind === 'texture' || entry.kind === 'textureView') {
        const hasCustomView =
          entry.format !== undefined ||
          entry.dimension !== undefined ||
          entry.aspect !== undefined ||
          entry.baseMipLevel !== 0 ||
          entry.mipLevelCount !== undefined ||
          entry.baseArrayLayer !== 0 ||
          entry.arrayLayerCount !== undefined ||
          entry.usage !== undefined;
        if (hasCustomView) {
          if (entry.cachedView !== null) {
            return entry.cachedView;
          }
          const tex = this.textures.get(entry.handle);
          if (!tex || typeof tex.createView !== 'function') {
            return undefined;
          }
          const viewDesc = buildCustomSlotViewDescriptor(entry);
          const guarded = this._sanitizeViewDescriptorForTexture(tex, viewDesc, entry.handle);
          entry.cachedView = tex.createView(guarded.viewDesc);
          const texGen = this._liveResourceGenerations.texture.get(entry.handle) || 0;
          this._trackObjectOrigin(entry.cachedView, 'texture', entry.handle, texGen);
          return entry.cachedView;
        }
        return this.textureViews.get(entry.handle);
      }
      if (entry.kind === 'sampler') {
        return this.samplers.get(entry.handle);
      }
      if (entry.kind === 'shaderModule') {
        return this.shaderModules.get(entry.handle);
      }
      const mask = this._idKindMask.get(entry.handle);
      if (mask === undefined) return undefined;
      if ((mask & RES_KIND_BUFFER) !== 0) {
        const b = this.buffers.get(entry.handle) || (this._deferredBuffers.size > 0 ? this.materializeBuffer(entry.handle) : undefined);
        if (b !== undefined) return b;
      }
      if ((mask & RES_KIND_TEXTURE_VIEW) !== 0) { const v = this.textureViews.get(entry.handle); if (v !== undefined) return v; }
      if ((mask & RES_KIND_SAMPLER) !== 0) { const s = this.samplers.get(entry.handle); if (s !== undefined) return s; }
      if ((mask & RES_KIND_SHADER_MODULE) !== 0) return this.shaderModules.get(entry.handle);
      return undefined;
    }

    resolveSlot(slotIndex) {
      this._slotLookups += 1;
      const entry = this._getSlotEntry(slotIndex);
      if (!entry || !entry.bound) {
        return undefined;
      }
      return this._resolveSlotEntry(entry);
    }

    getSlotResource(slotIndex) {
      return this.resolveSlot(slotIndex);
    }

    getBindGroupEntry(binding, slotIndex, out) {
      this._slotLookups += 1;
      const entry = this._getSlotEntry(slotIndex);
      if (!entry || !entry.bound) {
        return null;
      }
      const res = this._resolveSlotEntry(entry);
      if (!res) {
        return null;
      }
      if (out && typeof out === 'object') {
        out.binding = binding;
        if (entry.kind === 'buffer') {
          let bufBinding = out._bufBinding;
          if (!bufBinding || typeof bufBinding !== 'object') {
            bufBinding = { buffer: res, offset: entry.offset };
            out._bufBinding = bufBinding;
          } else {
            bufBinding.buffer = res;
            bufBinding.offset = entry.offset;
          }
          if (entry.size !== undefined) {
            bufBinding.size = entry.size;
          } else if ('size' in bufBinding) {
            delete bufBinding.size;
          }
          out.resource = bufBinding;
        } else {
          out.resource = res;
        }
        return out;
      }
      if (entry.kind === 'buffer') {
        const bufBinding = { buffer: res, offset: entry.offset };
        if (entry.size !== undefined) {
          bufBinding.size = entry.size;
        }
        return { binding, resource: bufBinding };
      }
      return { binding, resource: res };
    }

    captureSlotVersions(slotIndices) {
      const len = slotIndices ? slotIndices.length : 0;
      const slots = new Array(len);
      const versions = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const s = slotIndices[i];
        slots[i] = s;
        versions[i] = this.getSlotVersion(s);
      }
      return {
        tableVersion: this._tableVersion,
        slots,
        versions,
      };
    }

    isSlotSnapshotValid(snapshot) {
      if (!snapshot || typeof snapshot !== 'object') {
        return false;
      }
      if (snapshot.tableVersion === this._tableVersion) {
        return true;
      }
      const slots = snapshot.slots;
      const versions = snapshot.versions;
      if (!Array.isArray(slots) || !Array.isArray(versions) || slots.length !== versions.length) {
        return false;
      }
      for (let i = 0; i < slots.length; i += 1) {
        if (this.getSlotVersion(slots[i]) !== versions[i]) {
          return false;
        }
      }
      snapshot.tableVersion = this._tableVersion;
      return true;
    }

    isBindGroupCacheValid(snapshot) {
      return this.isSlotSnapshotValid(snapshot);
    }

    getSlotVersionKey(slotIndices) {
      if (!slotIndices || slotIndices.length === 0) {
        return '';
      }
      let key = '';
      for (let i = 0; i < slotIndices.length; i += 1) {
        const s = slotIndices[i];
        if (i > 0) key += '|';
        key += `${s}:${this.getSlotVersion(s)}`;
      }
      return key;
    }

    // -------------------------------------------------------------------------
    // Generation-stamped bounded LRU GPUBindGroup cache (delegated to lruMod)
    // -------------------------------------------------------------------------

    get maxBindGroups() { return this._maxBindGroups; }
    _getNumericLayoutId(layout) { return getLru().getNumericLayoutIdOnTable(this, layout); }
    _getLayoutId(layout) { return getLru().getLayoutIdOnTable(this, layout); }
    _detachFastBgSlot(entry) { return getLru().detachFastBgSlotOnTable(this, entry); }
    _getExternalObjectId(obj) { return getLru().getExternalObjectIdOnTable(this, obj); }
    _addBindGroupResourceRefs(cacheKey, stamps) { return getLru().addBindGroupResourceRefsOnTable(this, cacheKey, stamps); }
    _removeBindGroupResourceRefs(cacheKey, stamps) { return getLru().removeBindGroupResourceRefsOnTable(this, cacheKey, stamps); }
    _evictBindGroupEntry(cacheKey, entry, reason) { return getLru().evictBindGroupEntryOnTable(this, cacheKey, entry, reason); }
    _invalidateBindGroupsForBucketHandle(bucket, handle) { return getLru().invalidateBindGroupsForBucketHandleOnTable(this, bucket, handle); }
    invalidateBindGroupsForResource(kind, handle) { return getLru().invalidateBindGroupsForResourceOnTable(this, kind, handle); }
    _isBindGroupEntryValid(entry) { return getLru().isBindGroupEntryValidOnTable(this, entry); }
    _appendStamp(stamps, seenKeys, kind, handle, generation, directResources) {
      return getLru().appendStampOnTable(this, stamps, seenKeys, kind, handle, generation, directResources);
    }
    _normalizeBindGroupStamps(resourceRefs, requireLive) { return getLru().normalizeBindGroupStampsOnTable(this, resourceRefs, requireLive); }
    _storeBindGroupEntryRecord(cacheKey, bindGroup, stamps, directResources, slotSnapshot) {
      return getLru().storeBindGroupEntryRecordOnTable(this, cacheKey, bindGroup, stamps, directResources, slotSnapshot);
    }
    _storeBindGroupEntry(cacheKey, bindGroup, stamps, directResources, slotSnapshot) {
      return this._storeBindGroupEntryRecord(cacheKey, bindGroup, stamps, directResources, slotSnapshot) !== null;
    }
    setBindGroup(key, bindGroup, resourceRefs = []) { return getLru().setBindGroupOnTable(this, key, bindGroup, resourceRefs); }
    getBindGroup(key) { return getLru().getBindGroupOnTable(this, key); }
    hasBindGroup(key) { return getLru().hasBindGroupOnTable(this, key); }
    getBindGroupMeta(key) { return getLru().getBindGroupMetaOnTable(this, key); }
    deleteBindGroup(key) { return getLru().deleteBindGroupOnTable(this, key); }
    clearBindGroups() { return getLru().clearBindGroupsOnTable(this); }
    evictStaleBindGroups() { return getLru().evictStaleBindGroupsOnTable(this); }
    _resolveBindGroupEntries(rawEntries, rawSlots, needEntriesKey) {
      return getLru().resolveBindGroupEntriesOnTable(this, rawEntries, rawSlots, needEntriesKey);
    }
    _extractFastBindGroupProbe(entries, slots) { return getLru().extractFastBindGroupProbeOnTable(this, entries, slots); }
    _isSlotEntryLiveForFastProbe(slotEntry) { return getLru().isSlotEntryLiveForFastProbeOnTable(this, slotEntry); }
    _hashFastProbe(layoutId, entryCount) { return getLru().hashFastProbeOnTable(this, layoutId, entryCount); }
    _fastSlotMatchesProbe(slot, layoutId, entryCount) { return getLru().fastSlotMatchesProbeOnTable(this, slot, layoutId, entryCount); }
    _probeFastBindGroupCache(layoutId, entryCount) { return getLru().probeFastBindGroupCacheOnTable(this, layoutId, entryCount); }
    _insertFastBindGroupEntry(entry, layoutId, entryCount) { return getLru().insertFastBindGroupEntryOnTable(this, entry, layoutId, entryCount); }
    getOrCreateBindGroup(arg0, arg1, arg2, arg3) { return getLru().getOrCreateBindGroupOnTable(this, arg0, arg1, arg2, arg3); }

    // -------------------------------------------------------------------------
    // Full teardown & sanitized telemetry
    // -------------------------------------------------------------------------

    destroyAll() {
      const prevSuppressDefer = this._suppressDeferDestroys;
      this._suppressDeferDestroys = true;
      this._inFrame = false;
      try {
        for (const id of this.buffers.keys()) this.destroyBuffer(id);
        for (const id of this._deferredBuffers.keys()) this.destroyBuffer(id);
        for (const id of this.textures.keys()) this.destroyTexture(id);
        for (const id of this.textureViews.keys()) this.destroyTextureView(id);
        for (const id of this.samplers.keys()) this.destroySampler(id);
        for (const id of this.shaderModules.keys()) this.destroyShaderModule(id);
        this._idKindMask.clear();
        this.flushDeferredDestroys();
        this._deferredBatchPool.length = 0;
        this._writeScratch = null;
        this._writeScratchSubLen = -1;
        this._writeScratchSubView = null;
        this._liveBufferBytes = 0;
        this._deferredBufferBytes = 0;
        this._liveTextureBytes = 0;
      } finally {
        this._suppressDeferDestroys = prevSuppressDefer;
      }
    }

    clear(options = {}) {
      this.clearSlots();
      this.destroyAll();
      this.clearBindGroups();
      this._bufferMeta.clear();
      this.textureViews.clear();
      this._textureViewParents.clear();
      this._textureChildViews.clear();
      this._textureMeta.clear();
      if (this._primitiveLayoutIds) {
        this._primitiveLayoutIds.clear();
      }
      this._probeEpoch = (this._probeEpoch + 1) >>> 0;
      if (options && options.resetStats) {
        this.resetStats();
      }
    }

    reset(optionsOrDevice) {
      const isNewDevice =
        optionsOrDevice &&
        typeof optionsOrDevice === 'object' &&
        (typeof optionsOrDevice.createBuffer === 'function' ||
          typeof optionsOrDevice.createTexture === 'function');
      const opts = !isNewDevice && optionsOrDevice && typeof optionsOrDevice === 'object'
        ? optionsOrDevice
        : null;
      this.destroyAll();
      this._cachedWriteQueue = null;
      this._cachedWriteQueue5Arg = false;
      const res = getLru().resetLruAndLifecycleStateOnTable(this);
      this._bufferMeta.clear();
      this._textureMeta.clear();
      if (isNewDevice) {
        this.device = optionsOrDevice;
        this._deviceLost = false;
        this._destroyed = false;
      } else if (opts && opts.device && typeof opts.device === 'object') {
        this.device = opts.device;
        this._deviceLost = false;
        this._destroyed = false;
      } else if (!this._destroyed) {
        this._deviceLost = false;
      }
      if (opts && opts.resetStats) {
        this.resetStats();
      }
      return res;
    }

    onDeviceLost(info) {
      this.destroyAll();
      this._cachedWriteQueue = null;
      this._cachedWriteQueue5Arg = false;
      return getLru().onDeviceLostOnTable(this, info);
    }

    getStats() {
      const totalBindGroupLookups = this._bindGroupHits + this._bindGroupMisses;
      const rawHitRate =
        totalBindGroupLookups > 0 ? this._bindGroupHits / totalBindGroupLookups : 0;
      const bindGroupHitRate = Math.min(1, Math.max(0, rawHitRate));

      const pendingDeferredDestroys = this._getPendingDeferredDestroyCount();
      const writeScratchBytes =
        this._writeScratch && typeof this._writeScratch.byteLength === 'number'
          ? this._writeScratch.byteLength
          : 0;

      return {
        bcFormatFallbackCount: this._bcFormatFallbackCount,
        bcDimensionAlignCount: this._bcDimensionAlignCount,
        bufferAlignPadCount: this._bufferAlignPadCount,
        mipClampCount: this._mipClampCount,
        sampleClampCount: this._sampleClampCount,
        buffersCreated: this._buffersCreated,
        texturesCreated: this._texturesCreated,
        texture2Created: this._texture2Created,
        samplersCreated: this._samplersCreated,
        shaderModulesCreated: this._shaderModulesCreated,
        bufferWrites: this._bufferWrites,
        buffersActive: this.buffers.size,
        deferredBuffersActive: this._deferredBuffers.size,
        texturesActive: this.textures.size,
        textureViewsActive: this.textureViews.size,
        samplersActive: this.samplers.size,
        shaderModulesActive: this.shaderModules.size,
        liveBufferBytes: this._liveBufferBytes,
        peakBufferBytes: this._peakBufferBytes,
        deferredBufferBytes: this._deferredBufferBytes,
        deferredBufferBytesSaved: this._deferredBufferBytesSaved,
        maxEagerBufferBytes: this._maxEagerBufferBytes,
        lazyBuffersCreated: this._lazyBuffersCreated,
        lazyBuffersMaterialized: this._lazyBuffersMaterialized,
        lazyBuffersDestroyedUnmaterialized: this._lazyBuffersDestroyedUnmaterialized,
        liveTextureBytes: this._liveTextureBytes,
        peakTextureBytes: this._peakTextureBytes,
        writeScratchBytes,
        destroyCount: this._destroyCount,
        destroyedBuffers: this._destroyedBuffers,
        destroyedTextures: this._destroyedTextures,
        chunkedWrites: this._chunkedWrites,
        writeChunkCalls: this._writeChunkCalls,
        peakWriteBufferCallBytes: this._peakWriteBufferCallBytes,
        maxWriteChunkBytes: this._maxWriteChunkBytes,
        maxWriteBufferChunkBytes: this._maxWriteChunkBytes,
        deferredDestroyCount: this._deferredDestroyCount,
        pendingDeferredDestroyCount: pendingDeferredDestroys,
        pendingDeferredDestroys,
        pendingDeferredDestroyBytes: this._pendingDeferredDestroyBytes,
        viewDimensionGuardCount: this._viewDimensionGuardCount,
        promoted1DTo2DCount: this._promoted1DTo2DCount,
        errors: this._errors,
        liveHandles: this._getLiveHandleCount(),
        peakLiveHandles: this._peakLiveHandles,
        overwrites: this._overwrites,
        missingLookups: this._missingLookups,
        totalInserts: this._totalInserts,
        totalDeletes: this._totalDeletes,
        slotWrites: this._slotWrites,
        elidedNoOpWrites: this._elidedNoOpWrites,
        slotLookups: this._slotLookups,
        tableVersion: this._tableVersion,
        activeSlots: this._activeSlots,
        bindGroupHits: this._bindGroupHits,
        bindGroupMisses: this._bindGroupMisses,
        bindGroupHitRate,
        staleBindGroupEvictions: this._staleBindGroupEvictions,
        lruBindGroupEvictions: this._lruBindGroupEvictions,
        cachedBindGroups: this._bindGroupCache.size,
        maxBindGroups: this._maxBindGroups,
        zeroAllocKeyProbes: this._zeroAllocKeyProbes,
        zeroAllocKeyHits: this._zeroAllocKeyHits,
        hashCollisions: this._hashCollisions,
        maxSlots: this._maxSlots,
        deviceLostCount: this._deviceLostCount,
      };
    }

    resetStats() {
      this._bcFormatFallbackCount = 0;
      this._bcDimensionAlignCount = 0;
      this._bufferAlignPadCount = 0;
      this._mipClampCount = 0;
      this._sampleClampCount = 0;
      this._buffersCreated = 0;
      this._texturesCreated = 0;
      this._texture2Created = 0;
      this._samplersCreated = 0;
      this._shaderModulesCreated = 0;
      this._bufferWrites = 0;
      this._destroyCount = 0;
      this._destroyedBuffers = 0;
      this._destroyedTextures = 0;
      this._chunkedWrites = 0;
      this._writeChunkCalls = 0;
      this._peakWriteBufferCallBytes = 0;
      this._lazyBuffersCreated = 0;
      this._lazyBuffersMaterialized = 0;
      this._lazyBuffersDestroyedUnmaterialized = 0;
      this._deferredBufferBytesSaved = 0;
      this._deferredDestroyCount = 0;
      this._viewDimensionGuardCount = 0;
      this._promoted1DTo2DCount = 0;
      this._errors = 0;
      this._lastError = null;
      this._peakLiveHandles = this._getLiveHandleCount();
      this._peakBufferBytes = this._liveBufferBytes;
      this._peakTextureBytes = this._liveTextureBytes;
      this._overwrites = 0;
      this._missingLookups = 0;
      this._totalInserts = 0;
      this._totalDeletes = 0;
      this._slotWrites = 0;
      this._elidedNoOpWrites = 0;
      this._slotLookups = 0;
      this._bindGroupHits = 0;
      this._bindGroupMisses = 0;
      this._staleBindGroupEvictions = 0;
      this._lruBindGroupEvictions = 0;
      this._zeroAllocKeyProbes = 0;
      this._zeroAllocKeyHits = 0;
      this._hashCollisions = 0;
    }
  }

  ResourceTable.isViewDimensionCompatible = isViewDimensionCompatible;
  ResourceTable.canonicalizeTextureViewDescriptorKey = canonicalizeTextureViewDescriptorKey;
  ResourceTable.canonicalizeSlotDescriptorKey = canonicalizeSlotDescriptorKey;

  let exportsObj;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      CREATE_TEXTURE2_OPCODE,
      CREATE_TEXTURE2_PAYLOAD_BYTES,
      MAX_TEXTURE_VIEW_FORMATS,
      GPU_BUFFER_USAGE,
      GPU_TEXTURE_USAGE,
      V1_TEXTURE_FORMAT_NAMES,
      TEXTURE_FORMAT_NAMES,
      TEXTURE_DIMENSION_NAMES,
      BC_TEXTURE_FORMATS,
      BC_FALLBACK_FORMAT,
      TEXTURE_COMPRESSION_BC_FEATURE,
      BUFFER_ALIGNMENT_BYTES,
      UNIFORM_BUFFER_MIN_BYTES,
      DEFAULT_MAX_WRITE_CHUNK_BYTES,
      MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES,
      LOW_RAM_MAX_WRITE_CHUNK_BYTES,
      DEFAULT_FAST_SLOT_CAPACITY,
      DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS,
      isBcFormat,
      estimateTextureByteSize,
      isViewDimensionCompatible,
      deviceSupportsBc,
      computeMaxMipLevels,
      clampMipLevelCount,
      clampSampleCount,
      alignBcDimension,
      alignBufferSize,
      padBufferUploadData,
      decodeCreateTexture2,
      sanitizeTextureDescriptor,
      computeBindGroupHashFast,
      canonicalizeTextureViewDescriptorKey,
      canonicalizeSlotDescriptorKey,
      ResourceTable,
      GpuResourceTable: ResourceTable,
    };
    exportsObj = Object.freeze(module.exports);
  } else {
    exportsObj = Object.freeze({
      CREATE_TEXTURE2_OPCODE, CREATE_TEXTURE2_PAYLOAD_BYTES, MAX_TEXTURE_VIEW_FORMATS,
      GPU_BUFFER_USAGE, GPU_TEXTURE_USAGE, V1_TEXTURE_FORMAT_NAMES, TEXTURE_FORMAT_NAMES,
      TEXTURE_DIMENSION_NAMES, BC_TEXTURE_FORMATS, BC_FALLBACK_FORMAT,
      TEXTURE_COMPRESSION_BC_FEATURE, BUFFER_ALIGNMENT_BYTES, UNIFORM_BUFFER_MIN_BYTES,
      DEFAULT_MAX_WRITE_CHUNK_BYTES, MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES,
      LOW_RAM_MAX_WRITE_CHUNK_BYTES, DEFAULT_FAST_SLOT_CAPACITY, DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS, isBcFormat, estimateTextureByteSize,
      isViewDimensionCompatible, deviceSupportsBc, computeMaxMipLevels, clampMipLevelCount,
      clampSampleCount, alignBcDimension, alignBufferSize, padBufferUploadData,
      decodeCreateTexture2, sanitizeTextureDescriptor, computeBindGroupHashFast,
      canonicalizeTextureViewDescriptorKey, canonicalizeSlotDescriptorKey,
      ResourceTable, GpuResourceTable: ResourceTable,
    });
  }

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ResourceTable = exportsObj;
  } else if (globalScope) {
    globalScope.PlayGta6ResourceTable = exportsObj;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
