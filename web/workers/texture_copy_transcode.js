'use strict';

// BCn <-> uncompressed texture copy transcode (kGpuOpcodeCopyTexture with reserved & 1 =
// kCopyTextureTranscode) layout validation, bounded LRU GPU scratch-buffer pool, and
// texture -> scratch-buffer -> texture command encoder helper.
//
// Mirrors runtime/gpu/native_exec/native_executor.cpp record_texture_transcode_copy and
// runtime/abi/playgta6_abi.h kCopyTextureTranscode = 1 for 100% lossless byte-for-byte
// Browser WebGPU <-> Native Dawn parity.
//
// Zero external dependencies; dual UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6TextureCopyTranscode) and Node.js CommonJS (module.exports).

(function (root) {
  const COPY_TEXTURE_FLAG_TRANSCODE = 1;
  const TRANSCODE_BYTES_PER_ROW_ALIGNMENT = 256;

  // WebGPU GPUBufferUsage / GPUTextureUsage numeric constants (safe in Node & workers without globals).
  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const BUFFER_USAGE_COPY_DST = 0x0008;
  const TRANSCODE_BUFFER_USAGE = BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST;
  const TEXTURE_USAGE_COPY_SRC = 0x0001;
  const TEXTURE_USAGE_COPY_DST = 0x0002;

  const DEFAULT_MAX_SCRATCH_POOL_ENTRIES = 8;
  const DEFAULT_MAX_SCRATCH_POOL_BYTES = 16 * 1024 * 1024; // 16 MiB bounded VRAM cap
  const TRANSCODE_MIN_POOLED_BUFFER_BYTES = 4096;

  const TRANSCODE_DEPTH_STENCIL_FORMATS = new Set([
    'stencil8',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);

  function makeMetric(bytesPerBlock, blockWidth, blockHeight, compressed) {
    return Object.freeze({ bytesPerBlock, blockWidth, blockHeight, compressed });
  }

  const U1 = makeMetric(1, 1, 1, false);
  const U2 = makeMetric(2, 1, 1, false);
  const U4 = makeMetric(4, 1, 1, false);
  const U8 = makeMetric(8, 1, 1, false);
  const U16 = makeMetric(16, 1, 1, false);
  const BC8 = makeMetric(8, 4, 4, true);
  const BC16 = makeMetric(16, 4, 4, true);

  // Canonical WebGPU color format block geometry (bytes per texel / bytes per 4x4 BC block).
  const TEXTURE_COPY_FORMAT_METRICS = Object.freeze({
    // 1 byte/texel
    r8unorm: U1,
    r8snorm: U1,
    r8uint: U1,
    r8sint: U1,
    // 2 bytes/texel
    r16unorm: U2,
    r16snorm: U2,
    r16uint: U2,
    r16sint: U2,
    r16float: U2,
    rg8unorm: U2,
    rg8snorm: U2,
    rg8uint: U2,
    rg8sint: U2,
    // 4 bytes/texel
    r32uint: U4,
    r32sint: U4,
    r32float: U4,
    rg16unorm: U4,
    rg16snorm: U4,
    rg16uint: U4,
    rg16sint: U4,
    rg16float: U4,
    rgba8unorm: U4,
    'rgba8unorm-srgb': U4,
    rgba8snorm: U4,
    rgba8uint: U4,
    rgba8sint: U4,
    bgra8unorm: U4,
    'bgra8unorm-srgb': U4,
    rgb9e5ufloat: U4,
    rgb10a2uint: U4,
    rgb10a2unorm: U4,
    rg11b10ufloat: U4,
    // 8 bytes/texel (matches BC1 / BC4 8-byte 4x4 blocks)
    rg32uint: U8,
    rg32sint: U8,
    rg32float: U8,
    rgba16unorm: U8,
    rgba16snorm: U8,
    rgba16uint: U8,
    rgba16sint: U8,
    rgba16float: U8,
    // 16 bytes/texel (matches BC2 / BC3 / BC5 / BC6H / BC7 16-byte 4x4 blocks)
    rgba32uint: U16,
    rgba32sint: U16,
    rgba32float: U16,
    // 8 bytes/block BCn (4x4)
    'bc1-rgba-unorm': BC8,
    'bc1-rgba-unorm-srgb': BC8,
    'bc4-r-unorm': BC8,
    'bc4-r-snorm': BC8,
    // 16 bytes/block BCn (4x4)
    'bc2-rgba-unorm': BC16,
    'bc2-rgba-unorm-srgb': BC16,
    'bc3-rgba-unorm': BC16,
    'bc3-rgba-unorm-srgb': BC16,
    'bc5-rg-unorm': BC16,
    'bc5-rg-snorm': BC16,
    'bc6h-rgb-ufloat': BC16,
    'bc6h-rgb-float': BC16,
    'bc7-rgba-unorm': BC16,
    'bc7-rgba-unorm-srgb': BC16,
  });

  function isCopyTextureTranscode(reserved) {
    return typeof reserved === 'number' && ((reserved >>> 0) & COPY_TEXTURE_FLAG_TRANSCODE) !== 0;
  }

  function getTextureCopyFormatMetrics(format) {
    if (typeof format !== 'string' || format.length === 0) {
      return null;
    }
    const direct = TEXTURE_COPY_FORMAT_METRICS[format];
    if (direct !== undefined) {
      return direct;
    }
    const lower = format.toLowerCase();
    return TEXTURE_COPY_FORMAT_METRICS[lower] || null;
  }

  function alignUp(value, alignment) {
    if (alignment <= 1) {
      return value;
    }
    const rem = value % alignment;
    return rem === 0 ? value : value + (alignment - rem);
  }

  function mipDim(dim, mip) {
    if (mip >= 32) {
      return 1;
    }
    return Math.max(1, dim >>> mip);
  }

  function nextPowerOfTwoClamped(required, minBytes, maxBytes) {
    let size = minBytes;
    while (size < required && size < maxBytes) {
      size *= 2;
    }
    if (size > maxBytes) {
      size = maxBytes;
    }
    if (size < required) {
      size = required;
    }
    return alignUp(size, TRANSCODE_BYTES_PER_ROW_ALIGNMENT);
  }

  /**
   * Pure validation and layout planner for `CopyTexture` with `reserved & kCopyTextureTranscode`.
   *
   * Mirrors `native_executor.cpp:record_texture_transcode_copy`:
   * - Single-sample 2D color textures only (not 1D-promoted, not BC-3D fallback, not depth/stencil).
   * - One texture is block-compressed (4x4) and the other is uncompressed (1x1) with identical
   *   `bytesPerBlock` (e.g. `rgba32uint <-> bc3-rgba-unorm`, `rg32uint <-> bc1-rgba-unorm`).
   * - `params.width` / `params.height` are in source texels; destination extent is derived as
   *   `(width / srcBlockW) * dstBlockW` x `(height / srcBlockH) * dstBlockH`.
   * - Scratch buffer layout uses 256-byte aligned `bytesPerRow` and `rowsPerImage = rows`.
   */
  function planTextureCopyTranscode(dstInfo, srcInfo, params, options = null) {
    if (!dstInfo || !srcInfo) {
      return {
        status: 'missing',
        error: `CopyTexture: unknown texture ${!dstInfo ? params.dstId : params.srcId}`,
      };
    }

    const dstFmtLower = typeof dstInfo.format === 'string' ? dstInfo.format.toLowerCase() : '';
    const srcFmtLower = typeof srcInfo.format === 'string' ? srcInfo.format.toLowerCase() : '';

    if (
      dstInfo.dimension !== '2d' ||
      srcInfo.dimension !== '2d' ||
      dstInfo.promoted1D ||
      srcInfo.promoted1D ||
      dstInfo.bc3dFallback ||
      srcInfo.bc3dFallback ||
      dstInfo.sampleCount !== 1 ||
      srcInfo.sampleCount !== 1 ||
      TRANSCODE_DEPTH_STENCIL_FORMATS.has(dstFmtLower) ||
      TRANSCODE_DEPTH_STENCIL_FORMATS.has(srcFmtLower)
    ) {
      return {
        status: 'invalid',
        error: 'CopyTexture: block reinterpretation needs single-sample 2D color textures',
      };
    }

    const sf = getTextureCopyFormatMetrics(srcFmtLower);
    const df = getTextureCopyFormatMetrics(dstFmtLower);
    if (
      !sf ||
      !df ||
      sf.bytesPerBlock === 0 ||
      sf.bytesPerBlock !== df.bytesPerBlock ||
      sf.compressed === df.compressed
    ) {
      return {
        status: 'invalid',
        error: 'CopyTexture: block reinterpretation formats do not match',
      };
    }

    if (
      typeof srcInfo.usage === 'number' &&
      srcInfo.usage !== 0 &&
      (srcInfo.usage & TEXTURE_USAGE_COPY_SRC) === 0
    ) {
      return {
        status: 'invalid',
        error: `CopyTexture: source texture ${params.srcId} lacks COPY_SRC usage`,
      };
    }

    if (
      typeof dstInfo.usage === 'number' &&
      dstInfo.usage !== 0 &&
      (dstInfo.usage & TEXTURE_USAGE_COPY_DST) === 0
    ) {
      return {
        status: 'invalid',
        error: `CopyTexture: destination texture ${params.dstId} lacks COPY_DST usage`,
      };
    }

    const srcMip = params.srcMip >>> 0;
    const dstMip = params.dstMip >>> 0;
    if (srcMip >= srcInfo.mipLevelCount || dstMip >= dstInfo.mipLevelCount) {
      return {
        status: 'invalid',
        error: 'CopyTexture: mip level out of range',
      };
    }

    const width = params.width >>> 0;
    const height = params.height >>> 0;
    const depthOrArrayLayers = params.depthOrArrayLayers >>> 0;
    if (width === 0 || height === 0 || depthOrArrayLayers === 0) {
      return { status: 'noop' };
    }

    const srcX = params.srcX >>> 0;
    const srcY = params.srcY >>> 0;
    const srcZ = params.srcZ >>> 0;
    const dstX = params.dstX >>> 0;
    const dstY = params.dstY >>> 0;
    const dstZ = params.dstZ >>> 0;

    const sbw = sf.compressed ? sf.blockWidth : 1;
    const sbh = sf.compressed ? sf.blockHeight : 1;
    const dbw = df.compressed ? df.blockWidth : 1;
    const dbh = df.compressed ? df.blockHeight : 1;

    if (
      width % sbw !== 0 ||
      height % sbh !== 0 ||
      srcX % sbw !== 0 ||
      srcY % sbh !== 0 ||
      dstX % dbw !== 0 ||
      dstY % dbh !== 0
    ) {
      return {
        status: 'invalid',
        error: 'CopyTexture: block reinterpretation region is not block aligned',
      };
    }

    const cols = width / sbw;
    const rows = height / sbh;
    const dstWidth = cols * dbw;
    const dstHeight = rows * dbh;

    const sw = alignUp(mipDim(srcInfo.width, srcMip), sbw);
    const sh = alignUp(mipDim(srcInfo.height, srcMip), sbh);
    const pw = alignUp(mipDim(dstInfo.width, dstMip), dbw);
    const ph = alignUp(mipDim(dstInfo.height, dstMip), dbh);

    if (
      srcX + width > sw ||
      srcY + height > sh ||
      srcZ + depthOrArrayLayers > srcInfo.depthOrArrayLayers ||
      dstX + dstWidth > pw ||
      dstY + dstHeight > ph ||
      dstZ + depthOrArrayLayers > dstInfo.depthOrArrayLayers
    ) {
      return {
        status: 'invalid',
        error: 'CopyTexture: block reinterpretation region out of range',
      };
    }

    const rowBytes = cols * sf.bytesPerBlock;
    const bytesPerRow = alignUp(rowBytes, TRANSCODE_BYTES_PER_ROW_ALIGNMENT);
    const requiredBytes = bytesPerRow * rows * depthOrArrayLayers;

    if (!Number.isSafeInteger(requiredBytes) || requiredBytes <= 0) {
      return {
        status: 'invalid',
        error: 'CopyTexture: block reinterpretation scratch size overflow',
      };
    }

    const maxBufferSize =
      options &&
      typeof options.maxBufferSize === 'number' &&
      Number.isFinite(options.maxBufferSize) &&
      options.maxBufferSize > 0
        ? options.maxBufferSize
        : 0;
    if (maxBufferSize > 0 && requiredBytes > maxBufferSize) {
      return {
        status: 'invalid',
        error: `CopyTexture: block reinterpretation scratch size ${requiredBytes} exceeds device maxBufferSize ${maxBufferSize}`,
      };
    }

    return {
      status: 'valid',
      plan: {
        cols,
        rows,
        srcWidth: width,
        srcHeight: height,
        dstWidth,
        dstHeight,
        depthOrArrayLayers,
        bytesPerBlock: sf.bytesPerBlock,
        rowBytes,
        bytesPerRow,
        rowsPerImage: rows,
        requiredBytes,
      },
    };
  }

  function safeDestroyBuffer(buffer) {
    if (buffer && typeof buffer.destroy === 'function') {
      try {
        buffer.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device buffers.
      }
    }
  }

  /**
   * Bounded LRU scratch-buffer pool for BCn <-> uncompressed `CopyTexture` transcodes.
   *
   * - Zero per-copy allocations on hot paths once warmed (reuses smallest pooled buffer >= size).
   * - Bounded entry count and total VRAM byte budget.
   * - Never destroys an evicted or oversized ephemeral buffer synchronously if an `onEvict`
   *   retirement hook is provided, preventing WebGPU "destroyed buffer used in a submit" errors.
   * - Automatically invalidates if the `GPUDevice` reference changes (device-loss recovery).
   */
  class TextureCopyTranscodeScratchPool {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxEntries =
        Number.isInteger(opts.maxEntries) && opts.maxEntries > 0
          ? opts.maxEntries
          : DEFAULT_MAX_SCRATCH_POOL_ENTRIES;
      this._maxTotalBytes =
        Number.isInteger(opts.maxTotalBytes) && opts.maxTotalBytes >= TRANSCODE_BYTES_PER_ROW_ALIGNMENT
          ? opts.maxTotalBytes
          : DEFAULT_MAX_SCRATCH_POOL_BYTES;
      this._minBufferBytes =
        Number.isInteger(opts.minBufferBytes) && opts.minBufferBytes >= TRANSCODE_BYTES_PER_ROW_ALIGNMENT
          ? alignUp(opts.minBufferBytes, TRANSCODE_BYTES_PER_ROW_ALIGNMENT)
          : TRANSCODE_MIN_POOLED_BUFFER_BYTES;
      if (this._minBufferBytes > this._maxTotalBytes) {
        this._minBufferBytes = alignUp(this._maxTotalBytes, TRANSCODE_BYTES_PER_ROW_ALIGNMENT);
      }
      this._onEvict = typeof opts.onEvict === 'function' ? opts.onEvict : null;
      this._device = null;
      this._entries = [];
      this._totalBytes = 0;
      this._seq = 0;
      this._hits = 0;
      this._misses = 0;
      this._evictions = 0;
      this._ephemeralAllocations = 0;
      this._resets = 0;
      // Reusable result slot for zero-alloc hot-path acquire calls.
      this._acquireResult = { buffer: null, size: 0, pooled: false };
    }

    acquire(device, requiredBytes, onEvict = null) {
      if (!device || typeof device.createBuffer !== 'function') {
        throw new Error('device lacks createBuffer');
      }
      if (typeof requiredBytes !== 'number' || !Number.isFinite(requiredBytes) || requiredBytes <= 0) {
        throw new RangeError(
          `TextureCopyTranscodeScratchPool.acquire: requiredBytes must be a positive finite number, got ${requiredBytes}`
        );
      }
      const need = alignUp(Math.max(TRANSCODE_BYTES_PER_ROW_ALIGNMENT, Math.ceil(requiredBytes)), 4);
      if (this._device !== null && this._device !== device) {
        this.reset();
      }
      this._device = device;

      // Best-fit search across bounded entries (zero allocations), pruning any externally destroyed buffer.
      const entries = this._entries;
      let bestEntry = null;
      let bestSize = Infinity;
      for (let i = entries.length - 1; i >= 0; i -= 1) {
        const entry = entries[i];
        if (!entry.buffer || entry.buffer.destroyed === true) {
          this._totalBytes -= entry.size;
          entries.splice(i, 1);
          continue;
        }
        if (entry.size >= need && entry.size < bestSize) {
          bestEntry = entry;
          bestSize = entry.size;
        }
      }

      if (bestEntry !== null) {
        bestEntry.lastUsedSeq = ++this._seq;
        this._hits += 1;
        this._acquireResult.buffer = bestEntry.buffer;
        this._acquireResult.size = bestEntry.size;
        this._acquireResult.pooled = true;
        return this._acquireResult;
      }

      this._misses += 1;
      const evictHook = typeof onEvict === 'function' ? onEvict : this._onEvict;

      // Oversized single copy exceeding pool budget -> allocate ephemeral buffer (not pooled).
      if (need > this._maxTotalBytes) {
        const ephemeral = device.createBuffer({
          size: need,
          usage: TRANSCODE_BUFFER_USAGE,
        });
        this._ephemeralAllocations += 1;
        this._acquireResult.buffer = ephemeral;
        this._acquireResult.size = need;
        this._acquireResult.pooled = false;
        return this._acquireResult;
      }

      const allocSize = nextPowerOfTwoClamped(need, this._minBufferBytes, this._maxTotalBytes);

      // Evict LRU entries until entry count and byte budget fit the new buffer.
      while (
        entries.length > 0 &&
        (entries.length >= this._maxEntries || this._totalBytes + allocSize > this._maxTotalBytes)
      ) {
        let lruIdx = 0;
        let lruSeq = entries[0].lastUsedSeq;
        for (let i = 1; i < entries.length; i += 1) {
          if (entries[i].lastUsedSeq < lruSeq) {
            lruSeq = entries[i].lastUsedSeq;
            lruIdx = i;
          }
        }
        const evicted = entries[lruIdx];
        entries.splice(lruIdx, 1);
        this._totalBytes -= evicted.size;
        this._evictions += 1;
        if (evictHook) {
          evictHook(evicted.buffer, evicted.size);
        } else {
          safeDestroyBuffer(evicted.buffer);
        }
      }

      const buffer = device.createBuffer({
        size: allocSize,
        usage: TRANSCODE_BUFFER_USAGE,
      });
      entries.push({
        buffer,
        size: allocSize,
        lastUsedSeq: ++this._seq,
      });
      this._totalBytes += allocSize;
      this._acquireResult.buffer = buffer;
      this._acquireResult.size = allocSize;
      this._acquireResult.pooled = true;
      return this._acquireResult;
    }

    reset(destroyFn = null) {
      const destroy = typeof destroyFn === 'function' ? destroyFn : safeDestroyBuffer;
      const entries = this._entries;
      for (let i = 0; i < entries.length; i += 1) {
        destroy(entries[i].buffer);
      }
      entries.length = 0;
      this._totalBytes = 0;
      this._device = null;
      this._acquireResult.buffer = null;
      this._acquireResult.size = 0;
      this._acquireResult.pooled = false;
      this._resets += 1;
    }

    destroy(destroyFn = null) {
      this.reset(destroyFn);
    }

    getStats() {
      return {
        entries: this._entries.length,
        totalBytes: this._totalBytes,
        maxEntries: this._maxEntries,
        maxTotalBytes: this._maxTotalBytes,
        hits: this._hits,
        misses: this._misses,
        evictions: this._evictions,
        ephemeralAllocations: this._ephemeralAllocations,
        resets: this._resets,
      };
    }
  }

  function createTextureCopyTranscodeScratchPool(options = null) {
    return new TextureCopyTranscodeScratchPool(options);
  }

  /**
   * Record `copyTextureToBuffer` -> `copyBufferToTexture` for a validated `kCopyTextureTranscode`
   * copy onto `encoder`, acquiring a scratch buffer from `scratchPool` (or creating an ephemeral
   * one when no pool is supplied).
   *
   * When an evicted or ephemeral buffer must be destroyed, `onRetireBuffer(buffer, size)` is
   * invoked so callers can defer `.destroy()` until after `device.queue.submit(...)`.
   */
  function encodeTextureCopyTranscodeOnEncoder(
    encoder,
    device,
    copyParams,
    scratchPool = null,
    onRetireBuffer = null
  ) {
    if (
      !encoder ||
      typeof encoder.copyTextureToBuffer !== 'function' ||
      typeof encoder.copyBufferToTexture !== 'function'
    ) {
      throw new Error('encoder lacks copyTextureToBuffer or copyBufferToTexture');
    }
    if (!device || typeof device.createBuffer !== 'function') {
      throw new Error('device lacks createBuffer');
    }

    let scratchBuffer;
    let scratchSize;
    let pooled;
    if (scratchPool && typeof scratchPool.acquire === 'function') {
      const acquired = scratchPool.acquire(device, copyParams.requiredBytes, onRetireBuffer);
      scratchBuffer = acquired.buffer;
      scratchSize = acquired.size;
      pooled = acquired.pooled;
    } else {
      scratchSize = alignUp(Math.max(TRANSCODE_BYTES_PER_ROW_ALIGNMENT, copyParams.requiredBytes), 4);
      scratchBuffer = device.createBuffer({
        size: scratchSize,
        usage: TRANSCODE_BUFFER_USAGE,
      });
      pooled = false;
    }

    if (
      !Number.isInteger(copyParams.bytesPerRow) ||
      copyParams.bytesPerRow <= 0 ||
      copyParams.bytesPerRow % TRANSCODE_BYTES_PER_ROW_ALIGNMENT !== 0
    ) {
      throw new RangeError(
        `encodeTextureCopyTranscodeOnEncoder: bytesPerRow must be a positive multiple of ${TRANSCODE_BYTES_PER_ROW_ALIGNMENT}, got ${copyParams.bytesPerRow}`
      );
    }
    const effectiveRowsPerImage =
      Number.isInteger(copyParams.rowsPerImage) && copyParams.rowsPerImage > 0
        ? copyParams.rowsPerImage
        : 1;
    const effectiveDepthOrLayers =
      Number.isInteger(copyParams.depthOrArrayLayers) && copyParams.depthOrArrayLayers > 0
        ? copyParams.depthOrArrayLayers
        : 1;

    const bufCopy = {
      buffer: scratchBuffer,
      offset: 0,
      bytesPerRow: copyParams.bytesPerRow,
      rowsPerImage: effectiveRowsPerImage,
    };

    encoder.copyTextureToBuffer(
      {
        texture: copyParams.srcTexture,
        mipLevel: copyParams.srcMip,
        origin: { x: copyParams.srcX, y: copyParams.srcY, z: copyParams.srcZ },
        aspect: 'all',
      },
      bufCopy,
      {
        width: copyParams.width,
        height: copyParams.height,
        depthOrArrayLayers: effectiveDepthOrLayers,
      }
    );

    encoder.copyBufferToTexture(
      bufCopy,
      {
        texture: copyParams.dstTexture,
        mipLevel: copyParams.dstMip,
        origin: { x: copyParams.dstX, y: copyParams.dstY, z: copyParams.dstZ },
        aspect: 'all',
      },
      {
        width: copyParams.dstWidth,
        height: copyParams.dstHeight,
        depthOrArrayLayers: effectiveDepthOrLayers,
      }
    );

    if (!pooled && typeof onRetireBuffer === 'function') {
      onRetireBuffer(scratchBuffer, scratchSize);
    }

    return {
      scratchBuffer,
      scratchSize,
      pooled,
    };
  }

  const exportedApi = {
    COPY_TEXTURE_FLAG_TRANSCODE,
    TRANSCODE_BYTES_PER_ROW_ALIGNMENT,
    TRANSCODE_BUFFER_USAGE,
    DEFAULT_MAX_SCRATCH_POOL_ENTRIES,
    DEFAULT_MAX_SCRATCH_POOL_BYTES,
    TRANSCODE_MIN_POOLED_BUFFER_BYTES,
    TRANSCODE_DEPTH_STENCIL_FORMATS,
    TEXTURE_COPY_FORMAT_METRICS,
    isCopyTextureTranscode,
    getTextureCopyFormatMetrics,
    planTextureCopyTranscode,
    TextureCopyTranscodeScratchPool,
    createTextureCopyTranscodeScratchPool,
    encodeTextureCopyTranscodeOnEncoder,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6TextureCopyTranscode = exportedApi;
  }
  if (typeof module !== 'undefined' && module && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
