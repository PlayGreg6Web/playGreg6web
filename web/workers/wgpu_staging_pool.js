'use strict';

// Reusable WebGPU staging buffer/texture upload pool, 256-byte row alignment & chunking helpers,
// ClearTexture zero-staging, GPU detile source staging, and pressure-trimmable idle-staging
// bookkeeping extracted from web/workers/wgpu_worker.js (Wave-11 Track 4 / Issue #2309).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuStagingPool) and Node.js CommonJS (module.exports).
// Strictly lossless: never caps mips, never downscales textures, and never mutates live VRAM.

(function (root) {
  const sharedUploadProbe = (function () {
    const ext = (root && root.PlayGta6SharedUploadProbe) || (typeof globalThis !== 'undefined' && globalThis.PlayGta6SharedUploadProbe) ||
      (typeof require === 'function' ? (() => { try { return require('./shared_upload_probe.js'); } catch (_) { return null; } })() : null);
    if (ext && typeof ext.tryWriteBufferShared === 'function' && typeof ext.tryWriteTextureShared === 'function') return ext;
    const wb = typeof WeakMap === 'function' ? new WeakMap() : null;
    const wt = typeof WeakMap === 'function' ? new WeakMap() : null;
    const isTE = (e) => e instanceof TypeError || (e !== null && typeof e === 'object' && e.name === 'TypeError');
    return {
      isSharedBufferSource: (v) => typeof SharedArrayBuffer !== 'undefined' && Boolean(v && (v instanceof SharedArrayBuffer || (ArrayBuffer.isView(v) && v.buffer instanceof SharedArrayBuffer))),
      getWriteBufferSharedSupport: (q) => (wb && q && typeof q === 'object' && typeof wb.get(q) === 'boolean' ? wb.get(q) : null),
      tryWriteBufferShared(q, b, o, d, bo, bl) {
        if (!q || typeof q.writeBuffer !== 'function' || (wb && wb.get(q) === false)) return false;
        try { if (bo === undefined && bl === undefined) q.writeBuffer(b, o, d); else if (bl === undefined) q.writeBuffer(b, o, d, bo); else q.writeBuffer(b, o, d, bo, bl); if (wb) wb.set(q, true); return true; }
        catch (e) { if (isTE(e)) { if (wb) wb.set(q, false); return false; } throw e; }
      },
      tryWriteTextureShared(q, d, s, l, c) {
        if (!q || typeof q.writeTexture !== 'function' || (wt && wt.get(q) === false)) return false;
        try { q.writeTexture(d, s, l, c); if (wt) wt.set(q, true); return true; }
        catch (e) { if (isTE(e)) { if (wt) wt.set(q, false); return false; } throw e; }
      },
    };
  })();

  const WEBGPU_BUFFER_COPY_ALIGNMENT = 4;
  const WEBGPU_TEXTURE_ROW_ALIGNMENT = 256;
  const CLEAR_TEXTURE_ROW_ALIGN = 256;
  const CLEAR_TEXTURE_ZERO_BUFFER_MIN_BYTES = 64 * 1024;
  const CLEAR_TEXTURE_ZERO_BUFFER_BYTES = 4 * 1024 * 1024;
  const CLEAR_TEXTURE_ZERO_SCRATCH_MAX_BYTES = 4 * 1024 * 1024;
  const MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES = 4 * 1024 * 1024;
  const MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES = 2 * 1024 * 1024;
  const LOW_RAM_WRITE_BUFFER_CHUNK_BYTES = 1 * 1024 * 1024;
  const MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES = 2 * 1024 * 1024;
  const LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES = 1 * 1024 * 1024;
  const GPU_DETILE_SRC_BUFFER_GRANULARITY = 4096;
  const DEFAULT_MAX_STAGING_POOL_BYTES = 64 * 1024 * 1024;
  const LOW_RAM_MAX_STAGING_POOL_BYTES = 16 * 1024 * 1024;
  const DEFAULT_MAX_IDLE_SLABS = 16;
  const DEFAULT_IDLE_SHRINK_FRAMES = 120;
  const BEST_FIT_MAX_OVERALLOC_RATIO = 4;
  const BEST_FIT_SMALL_SLAB_BYTES = 256 * 1024;

  const PRESSURE_BUDGET_RATIOS = Object.freeze({
    normal: 1.0,
    low: 1.0,
    moderate: 0.5,
    high: 0.25,
    critical: 0.0,
  });

  const MEMORY_PROFILES = Object.freeze({
    default: Object.freeze({
      name: 'default',
      maxWriteBufferChunkBytes: MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: DEFAULT_MAX_STAGING_POOL_BYTES,
    }),
    balanced: Object.freeze({
      name: 'balanced',
      maxWriteBufferChunkBytes: MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: DEFAULT_MAX_STAGING_POOL_BYTES,
    }),
    high: Object.freeze({
      name: 'high',
      maxWriteBufferChunkBytes: MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: DEFAULT_MAX_STAGING_POOL_BYTES,
    }),
    'low-ram': Object.freeze({
      name: 'low-ram',
      maxWriteBufferChunkBytes: LOW_RAM_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: LOW_RAM_MAX_STAGING_POOL_BYTES,
    }),
    low: Object.freeze({
      name: 'low',
      maxWriteBufferChunkBytes: LOW_RAM_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: LOW_RAM_MAX_STAGING_POOL_BYTES,
    }),
    '16gb': Object.freeze({
      name: '16gb',
      maxWriteBufferChunkBytes: LOW_RAM_WRITE_BUFFER_CHUNK_BYTES,
      maxWriteTextureChunkBytes: LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES,
      maxPoolBytes: LOW_RAM_MAX_STAGING_POOL_BYTES,
    }),
  });

  function resolveMemoryProfile(profile) {
    if (typeof profile !== 'string' || profile.length === 0) {
      return MEMORY_PROFILES.default;
    }
    if (Object.prototype.hasOwnProperty.call(MEMORY_PROFILES, profile)) {
      return MEMORY_PROFILES[profile];
    }
    const key = profile.trim().toLowerCase();
    if (key.length === 0) {
      return MEMORY_PROFILES.default;
    }
    return Object.prototype.hasOwnProperty.call(MEMORY_PROFILES, key)
      ? MEMORY_PROFILES[key]
      : MEMORY_PROFILES.default;
  }

  function normalizePressureLevel(level) {
    if (typeof level !== 'string') {
      throw new RangeError(
        `WgpuStagingPool pressure level must be 'normal', 'low', 'moderate', 'high', or 'critical', got ${String(level)}`
      );
    }
    if (Object.prototype.hasOwnProperty.call(PRESSURE_BUDGET_RATIOS, level)) {
      return level;
    }
    const normalized = level.trim().toLowerCase();
    if (normalized === 'elevated') {
      return 'moderate';
    }
    if (!Object.prototype.hasOwnProperty.call(PRESSURE_BUDGET_RATIOS, normalized)) {
      throw new RangeError(
        `WgpuStagingPool pressure level must be 'normal', 'low', 'moderate', 'high', or 'critical', got ${level}`
      );
    }
    return normalized;
  }

  function roundUpToAlignment(v, a) {
    return Math.ceil(v / a) * a;
  }

  function mipLevelDim(base, m) {
    return m >= 31 ? 1 : Math.max(1, base >>> m);
  }

  function removeAtIndexInPlace(arr, idx) {
    const item = arr[idx];
    const lastIdx = arr.length - 1;
    for (let i = idx; i < lastIdx; i += 1) {
      arr[i] = arr[i + 1];
    }
    arr.pop();
    return item;
  }

  function alignChunkCapDown(value, fallback) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < WEBGPU_BUFFER_COPY_ALIGNMENT) {
      return fallback;
    }
    const floored = Math.floor(value);
    const aligned = floored - (floored % WEBGPU_BUFFER_COPY_ALIGNMENT);
    return aligned >= WEBGPU_BUFFER_COPY_ALIGNMENT ? aligned : WEBGPU_BUFFER_COPY_ALIGNMENT;
  }

  const CLEAR_TEXTURE_ZERO_COLOR = Object.freeze({ r: 0, g: 0, b: 0, a: 0 });

  const CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS = Object.freeze(
    new Set([
      'stencil8',
      'depth16unorm',
      'depth24plus',
      'depth24plus-stencil8',
      'depth32float',
      'depth32float-stencil8',
    ])
  );

  const CLEAR_TEXTURE_NON_RENDERABLE_FORMATS = Object.freeze(
    new Set(['r8snorm', 'rg8snorm', 'rgba8snorm', 'rgb9e5ufloat'])
  );

  const BUFFER_USAGE_FALLBACK = Object.freeze({
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    STORAGE: 0x0080,
  });

  const TEXTURE_USAGE_FALLBACK = Object.freeze({
    COPY_SRC: 0x0001,
    COPY_DST: 0x0002,
    TEXTURE_BINDING: 0x0004,
    STORAGE_BINDING: 0x0008,
    RENDER_ATTACHMENT: 0x0010,
  });

  const TEXTURE_FORMAT_BPP = Object.freeze({
    r8unorm: 1,
    r8snorm: 1,
    r8uint: 1,
    r8sint: 1,
    stencil8: 1,
    r16unorm: 2,
    r16snorm: 2,
    r16uint: 2,
    r16sint: 2,
    r16float: 2,
    rg8unorm: 2,
    rg8snorm: 2,
    rg8uint: 2,
    rg8sint: 2,
    depth16unorm: 2,
    r32uint: 4,
    r32sint: 4,
    r32float: 4,
    rg16unorm: 4,
    rg16snorm: 4,
    rg16uint: 4,
    rg16sint: 4,
    rg16float: 4,
    rgba8unorm: 4,
    'rgba8unorm-srgb': 4,
    rgba8snorm: 4,
    rgba8uint: 4,
    rgba8sint: 4,
    bgra8unorm: 4,
    'bgra8unorm-srgb': 4,
    rgb9e5ufloat: 4,
    rgb10a2uint: 4,
    rgb10a2unorm: 4,
    rg11b10ufloat: 4,
    depth24plus: 4,
    'depth24plus-stencil8': 4,
    depth32float: 4,
    rg32uint: 8,
    rg32sint: 8,
    rg32float: 8,
    rgba16unorm: 8,
    rgba16snorm: 8,
    rgba16uint: 8,
    rgba16sint: 8,
    rgba16float: 8,
    'depth32float-stencil8': 8,
    rgba32uint: 16,
    rgba32sint: 16,
    rgba32float: 16,
  });

  const TEXTURE_BLOCK_FORMAT_BYTES = Object.freeze({
    'bc1-rgba-unorm': 8,
    'bc1-rgba-unorm-srgb': 8,
    'bc2-rgba-unorm': 16,
    'bc2-rgba-unorm-srgb': 16,
    'bc3-rgba-unorm': 16,
    'bc3-rgba-unorm-srgb': 16,
    'bc4-r-unorm': 8,
    'bc4-r-snorm': 8,
    'bc5-rg-unorm': 16,
    'bc5-rg-snorm': 16,
    'bc6h-rgb-ufloat': 16,
    'bc6h-rgb-float': 16,
    'bc7-rgba-unorm': 16,
    'bc7-rgba-unorm-srgb': 16,
  });

  function toNonNegativeInt(value, fallback = 0) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.floor(value);
  }

  /**
   * Align a non-negative integer up to a positive multiple of `alignment`
   * without 32-bit bitwise truncation.
   *
   * @param {number} value
   * @param {number} alignment
   * @returns {number}
   */
  function alignUp(value, alignment) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(`value must be a non-negative finite number, got ${value}`);
    }
    if (typeof alignment !== 'number' || !Number.isInteger(alignment) || alignment < 1) {
      throw new RangeError(`alignment must be a positive integer, got ${alignment}`);
    }
    const v = Math.ceil(value);
    const rem = v % alignment;
    return rem === 0 ? v : v + (alignment - rem);
  }

  /**
   * Align a WebGPU buffer copy size to a 4-byte multiple (minimum 4 bytes).
   *
   * @param {number} size
   * @returns {number}
   */
  function alignBufferSize(size) {
    if (typeof size !== 'number' || !Number.isFinite(size) || size < 0) {
      throw new RangeError(`size must be a non-negative finite number, got ${size}`);
    }
    if (size === 0) {
      return WEBGPU_BUFFER_COPY_ALIGNMENT;
    }
    return alignUp(size, WEBGPU_BUFFER_COPY_ALIGNMENT);
  }

  /**
   * Align a WebGPU texture copy `bytesPerRow` to a 256-byte multiple (minimum 256 bytes).
   *
   * @param {number} bytesPerRow
   * @returns {number}
   */
  function alignBytesPerRow(bytesPerRow) {
    if (typeof bytesPerRow !== 'number' || !Number.isFinite(bytesPerRow) || bytesPerRow < 0) {
      throw new RangeError(`bytesPerRow must be a non-negative finite number, got ${bytesPerRow}`);
    }
    if (bytesPerRow === 0) {
      return WEBGPU_TEXTURE_ROW_ALIGNMENT;
    }
    return alignUp(bytesPerRow, WEBGPU_TEXTURE_ROW_ALIGNMENT);
  }

  /**
   * Compute WebGPU 256-byte-aligned texture upload layout metrics for uncompressed and
   * block-compressed (BCn) formats without capping dimensions or mips.
   *
   * @param {{
   *   width: number,
   *   height?: number,
   *   depthOrArrayLayers?: number,
   *   format?: string,
   *   bytesPerRow?: number,
   *   rowsPerImage?: number,
   * }} desc
   */
  function computeTextureUploadLayout(desc) {
    const d = desc && typeof desc === 'object' ? desc : {};
    const width = Math.max(1, Math.floor(Number(d.width) || 1));
    const height = Math.max(1, Math.floor(Number(d.height) || 1));
    const depthOrArrayLayers = Math.max(1, Math.floor(Number(d.depthOrArrayLayers) || 1));
    const fmtKey = typeof d.format === 'string' ? d.format.trim().toLowerCase() : 'rgba8unorm';
    const bcBlockBytes = TEXTURE_BLOCK_FORMAT_BYTES[fmtKey] || 0;
    const isCompressed = bcBlockBytes > 0;
    const blockW = isCompressed ? 4 : 1;
    const blockH = isCompressed ? 4 : 1;
    const blockBytes = isCompressed ? bcBlockBytes : TEXTURE_FORMAT_BPP[fmtKey] || 4;
    const blocksX = Math.ceil(width / blockW);
    const blocksY = Math.ceil(height / blockH);
    const tightBytesPerRow = blocksX * blockBytes;
    const srcBytesPerRow =
      typeof d.bytesPerRow === 'number' && Number.isFinite(d.bytesPerRow) && d.bytesPerRow > 0
        ? Math.floor(d.bytesPerRow)
        : tightBytesPerRow;
    const alignedBytesPerRow = alignBytesPerRow(Math.max(tightBytesPerRow, srcBytesPerRow));
    const rowsPerImage =
      typeof d.rowsPerImage === 'number' && Number.isFinite(d.rowsPerImage) && d.rowsPerImage > 0
        ? Math.floor(d.rowsPerImage)
        : blocksY;
    const sliceBytes = alignedBytesPerRow * rowsPerImage;
    const totalBytes = sliceBytes * depthOrArrayLayers;
    return {
      width,
      height,
      depthOrArrayLayers,
      format: fmtKey,
      isCompressed,
      blockW,
      blockH,
      blockBytes,
      blocksX,
      blocksY,
      tightBytesPerRow,
      srcBytesPerRow,
      bytesPerRow: alignedBytesPerRow,
      rowsPerImage,
      sliceBytes,
      totalBytes,
    };
  }

  /**
   * Plan 4-byte-aligned chunk spans for uploading a buffer exceeding `maxChunkBytes`.
   *
   * @param {number} byteLength
   * @param {number} [maxChunkBytes]
   * @returns {Array<{ offset: number, rawLength: number, alignedLength: number }>}
   */
  function planBufferUploadChunks(byteLength, maxChunkBytes = MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES) {
    const total = toNonNegativeInt(byteLength, 0);
    if (total === 0) {
      return [];
    }
    const rawCap = Math.max(
      WEBGPU_BUFFER_COPY_ALIGNMENT,
      Math.floor(Number(maxChunkBytes) || MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES)
    );
    const cap = rawCap - (rawCap % WEBGPU_BUFFER_COPY_ALIGNMENT) || WEBGPU_BUFFER_COPY_ALIGNMENT;
    const chunks = [];
    for (let offset = 0; offset < total; offset += cap) {
      const rawLength = Math.min(cap, total - offset);
      const rem = rawLength % WEBGPU_BUFFER_COPY_ALIGNMENT;
      const alignedLength = rem === 0 ? rawLength : rawLength + (WEBGPU_BUFFER_COPY_ALIGNMENT - rem);
      chunks.push({ offset, rawLength, alignedLength });
    }
    return chunks;
  }

  /**
   * Plan block-aligned row bands for chunking large 2D `queue.writeTexture` uploads.
   *
   * @param {{
   *   height: number,
   *   bytesPerRow: number,
   *   totalBytes: number,
   *   rowsPerImage?: number,
   *   originY?: number,
   *   format?: string,
   *   blockH?: number,
   *   maxChunkBytes?: number,
   * }} params
   */
  function planTextureUploadChunks(params) {
    const p = params && typeof params === 'object' ? params : {};
    const height = Math.max(0, Math.floor(Number(p.height) || 0));
    const bytesPerRow = Math.max(0, Math.floor(Number(p.bytesPerRow) || 0));
    const totalBytes = Math.max(0, Math.floor(Number(p.totalBytes) || 0));
    const rowsPerImage = Math.max(0, Math.floor(Number(p.rowsPerImage) || 0));
    const originY = Math.max(0, Math.floor(Number(p.originY) || 0));
    const maxChunkBytes = Math.max(
      256,
      Math.floor(Number(p.maxChunkBytes) || MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES)
    );
    const fmtKey = typeof p.format === 'string' ? p.format.trim().toLowerCase() : '';
    const blockH =
      typeof p.blockH === 'number' && Number.isInteger(p.blockH) && p.blockH >= 1
        ? p.blockH
        : TEXTURE_BLOCK_FORMAT_BYTES[fmtKey] > 0
          ? 4
          : 1;
    if (height <= 0 || bytesPerRow <= 0 || totalBytes <= 0 || originY % blockH !== 0) {
      return [];
    }
    const maxBlockRows = Math.max(1, Math.floor(maxChunkBytes / bytesPerRow));
    const chunkH = maxBlockRows * blockH;
    const chunks = [];
    for (let yOff = 0; yOff < height; yOff += chunkH) {
      const sliceH = Math.min(chunkH, height - yOff);
      const sliceBlockRows = Math.ceil(sliceH / blockH);
      const byteStart = (yOff / blockH) * bytesPerRow;
      const byteEnd = Math.min(totalBytes, byteStart + sliceBlockRows * bytesPerRow);
      if (byteStart >= byteEnd) {
        break;
      }
      chunks.push({
        originY: originY + yOff,
        height: sliceH,
        byteStart,
        byteEnd,
        rowsPerImage: rowsPerImage > 0 ? Math.min(rowsPerImage, sliceBlockRows) : sliceBlockRows,
      });
    }
    return chunks;
  }

  /**
   * Plan 256-byte row-aligned bounded copy chunks to zero every mip level and layer/slice of
   * a texture via `copyBufferToTexture` or `queue.writeTexture`.
   *
   * @param {{
   *   width?: number,
   *   height?: number,
   *   depthOrArrayLayers?: number,
   *   mipLevelCount?: number,
   *   dimension?: string,
   *   blockW?: number,
   *   blockH?: number,
   *   blockBytes?: number,
   * }} geom
   * @param {number} [maxChunkBytes]
   */
  function planClearTextureCopies(geom, maxChunkBytes = CLEAR_TEXTURE_ZERO_BUFFER_BYTES) {
    const width = Math.max(1, Math.floor(Number(geom && geom.width) || 1));
    const dimension = geom && typeof geom.dimension === 'string' ? geom.dimension : '2d';
    const is1D = dimension === '1d';
    const is3D = dimension === '3d';
    const height = is1D ? 1 : Math.max(1, Math.floor(Number(geom && geom.height) || 1));
    const depthOrLayers = is1D
      ? 1
      : Math.max(1, Math.floor(Number(geom && geom.depthOrArrayLayers) || 1));
    const mips = is1D ? 1 : Math.max(1, Math.floor(Number(geom && geom.mipLevelCount) || 1));
    const blockW = Math.max(1, Math.floor(Number(geom && geom.blockW) || 1));
    const blockH = Math.max(1, Math.floor(Number(geom && geom.blockH) || 1));
    const blockBytes = Math.max(1, Math.floor(Number(geom && geom.blockBytes) || 4));

    const widestBlocksX = roundUpToAlignment(width, blockW) / blockW;
    const widestRow = roundUpToAlignment(widestBlocksX * blockBytes, CLEAR_TEXTURE_ROW_ALIGN);
    const cap = Math.max(
      widestRow,
      Math.floor(Number(maxChunkBytes) || CLEAR_TEXTURE_ZERO_BUFFER_BYTES)
    );

    const copies = [];
    let maxRequiredBytes = 0;
    for (let m = 0; m < mips; m += 1) {
      const mw = roundUpToAlignment(mipLevelDim(width, m), blockW);
      const mh = is1D ? 1 : roundUpToAlignment(mipLevelDim(height, m), blockH);
      const md = is3D ? mipLevelDim(depthOrLayers, m) : depthOrLayers;
      const blocksX = mw / blockW;
      const rowsFull = mh / blockH;
      const tightRow = blocksX * blockBytes;
      const bytesPerRow = roundUpToAlignment(tightRow, CLEAR_TEXTURE_ROW_ALIGN);
      const sliceBytes = rowsFull * bytesPerRow;
      if (sliceBytes <= cap) {
        const per = Math.max(1, Math.min(md, Math.floor(cap / sliceBytes)));
        for (let s = 0; s < md; s += per) {
          const n = Math.min(per, md - s);
          const copyBytes = sliceBytes * n;
          if (copyBytes > maxRequiredBytes) {
            maxRequiredBytes = copyBytes;
          }
          copies.push({
            mip: m,
            y: 0,
            z: s,
            width: mw,
            height: mh,
            depth: n,
            bytesPerRow,
            rowsPerImage: rowsFull,
            copyBytes,
            tightBytes: tightRow * rowsFull * n,
          });
        }
      } else {
        const perRows = Math.max(1, Math.floor(cap / bytesPerRow));
        for (let s = 0; s < md; s += 1) {
          for (let r = 0; r < rowsFull; r += perRows) {
            const nRows = Math.min(perRows, rowsFull - r);
            const copyBytes = nRows * bytesPerRow;
            if (copyBytes > maxRequiredBytes) {
              maxRequiredBytes = copyBytes;
            }
            copies.push({
              mip: m,
              y: r * blockH,
              z: s,
              width: mw,
              height: nRows * blockH,
              depth: 1,
              bytesPerRow,
              rowsPerImage: nRows,
              copyBytes,
              tightBytes: tightRow * nRows,
            });
          }
        }
      }
    }
    return { copies, maxRequiredBytes, widestRow };
  }

  /**
   * Estimate full-mip GPU byte footprint for a WebGPU texture without any mip capping.
   */
  function estimateTextureBytes(
    width,
    height,
    depthOrArrayLayers,
    mipLevelCount,
    format,
    dimension,
    sampleCount = 1
  ) {
    const w0 = Math.max(1, Math.floor(Number(width) || 1));
    const is1D = dimension === '1d';
    const is3D = dimension === '3d';
    const h0 = is1D ? 1 : Math.max(1, Math.floor(Number(height) || 1));
    const d0 = is1D ? 1 : Math.max(1, Math.floor(Number(depthOrArrayLayers) || 1));
    const mips = Math.max(1, Math.floor(Number(mipLevelCount) || 1));
    const samples = Math.max(1, Math.floor(Number(sampleCount) || 1));
    let bcBlockBytes = 0;
    let bpp = 4;
    if (typeof format === 'string' && format.length > 0) {
      if (Object.prototype.hasOwnProperty.call(TEXTURE_BLOCK_FORMAT_BYTES, format)) {
        bcBlockBytes = TEXTURE_BLOCK_FORMAT_BYTES[format];
        bpp = 0;
      } else if (Object.prototype.hasOwnProperty.call(TEXTURE_FORMAT_BPP, format)) {
        bpp = TEXTURE_FORMAT_BPP[format];
      } else {
        const fmtKey = format.trim().toLowerCase();
        bcBlockBytes = TEXTURE_BLOCK_FORMAT_BYTES[fmtKey] || 0;
        bpp = bcBlockBytes > 0 ? 0 : TEXTURE_FORMAT_BPP[fmtKey] || 4;
      }
    }

    let total = 0;
    let mw = w0;
    let mh = h0;
    let md = d0;
    for (let mip = 0; mip < mips; mip += 1) {
      if (bcBlockBytes > 0) {
        total += Math.ceil(mw / 4) * Math.ceil(mh / 4) * bcBlockBytes * md * samples;
      } else {
        total += mw * mh * md * bpp * samples;
      }
      if (mw > 1) mw = Math.floor(mw / 2);
      if (!is1D && mh > 1) mh = Math.floor(mh / 2);
      if (is3D && md > 1) md = Math.floor(md / 2);
    }
    return total;
  }

  /**
   * Zero-alloc measurement of trimmable idle staging bytes on a `GpuStagingPool` or compatible pool.
   *
   * @param {object | null | undefined} pool
   * @param {number} [extraScratchBytes=0]
   * @returns {number}
   */
  function getTrimmableStagingBytes(pool, extraScratchBytes = 0) {
    const extra = toNonNegativeInt(extraScratchBytes, 0);
    if (!pool || pool._destroyed) {
      return extra;
    }
    if (typeof pool.getTrimmableBytes === 'function') {
      try {
        return toNonNegativeInt(pool.getTrimmableBytes(), 0) + extra;
      } catch (_) {
        return extra;
      }
    }
    if (typeof pool._recycledBytes === 'number' && Number.isFinite(pool._recycledBytes)) {
      const recycled = pool._recycledBytes > 0 ? Math.floor(pool._recycledBytes) : 0;
      const scratch =
        pool._uploadScratch && typeof pool._uploadScratch.byteLength === 'number'
          ? pool._uploadScratch.byteLength
          : 0;
      return recycled + scratch + extra;
    }
    if (typeof pool.getStats === 'function') {
      try {
        const stats = pool.getStats();
        const recycled = toNonNegativeInt(
          stats && (stats.recycledBytes !== undefined ? stats.recycledBytes : stats.idleBytes),
          0
        );
        const scratch = toNonNegativeInt(stats && stats.scratchBytes, 0);
        return recycled + scratch + extra;
      } catch (_) {
        return extra;
      }
    }
    return extra;
  }

  /**
   * Losslessly reclaim idle/recycled staging slabs and upload scratch already finished on GPU.
   * Never touches active/in-flight uploads or VRAM texture quality.
   *
   * @param {object | null | undefined} pool
   * @param {number} [targetBytes=0]
   * @param {string} [level]
   * @returns {number} Reclaimed bytes
   */
  function trimIdleStagingPool(pool, targetBytes = 0, level = 'moderate') {
    if (!pool || pool._destroyed) {
      return 0;
    }
    if (typeof pool.trimToBytes === 'function') {
      try {
        const res = pool.trimToBytes(targetBytes, { level });
        return toNonNegativeInt(
          res && (res.reclaimedBytes !== undefined ? res.reclaimedBytes : res.bytesReclaimed),
          0
        );
      } catch (_) {
        // Staging trim errors must never disrupt pressure handling.
        return 0;
      }
    }
    let reclaimedBytes = 0;
    if (typeof pool.trimForSceneTransition === 'function') {
      try {
        const res = pool.trimForSceneTransition({
          includeAllLargeSlabs: true,
          keepOversizedSlabs: 0,
        });
        reclaimedBytes += toNonNegativeInt(res && res.reclaimedBytes, 0);
      } catch (_) {
        // Staging trim errors must never disrupt pressure handling.
      }
    } else if (typeof pool.trimIdleSlabs === 'function') {
      try {
        const res = pool.trimIdleSlabs(targetBytes, { level });
        reclaimedBytes += toNonNegativeInt(
          res && (res.bytesReclaimed !== undefined ? res.bytesReclaimed : res.reclaimedBytes),
          0
        );
      } catch (_) {
        // Staging trim errors must never disrupt pressure handling.
      }
    }
    const remaining = getTrimmableStagingBytes(pool, 0);
    if (
      (remaining > targetBytes || level === 'critical' || level === 'high') &&
      typeof pool.reclaimIdleChunks === 'function'
    ) {
      try {
        const idleRes = pool.reclaimIdleChunks(0);
        reclaimedBytes += toNonNegativeInt(idleRes && idleRes.reclaimedBytes, 0);
      } catch (_) {
        // Ignore idle chunk reclaim errors on custom staging mocks.
      }
    }
    return reclaimedBytes;
  }

  function defaultSafeDestroy(resource) {
    if (resource && typeof resource.destroy === 'function') {
      try {
        resource.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost GPU resources.
      }
    }
  }

  function resolveWriteBufferCoalescerCtor() {
    const load = (gKey, prop, rel) => {
      if (root && root[gKey] && typeof root[gKey][prop] === 'function') return root[gKey][prop];
      if (typeof importScripts === 'function') {
        try { importScripts(rel); if (root && root[gKey] && typeof root[gKey][prop] === 'function') return root[gKey][prop]; } catch (_) {}
      }
      if (typeof require === 'function') {
        try { const m = require(rel); if (m && typeof m[prop] === 'function') return m[prop]; } catch (_) {}
      }
      return null;
    };
    return (
      load('PlayGta6WriteBufferBatchRing', 'WriteBufferBatchRing', './write_buffer_batch_ring.js') ||
      load('PlayGta6WriteBufferCoalescer', 'WriteBufferCoalescer', './write_buffer_coalescer.js')
    );
  }

  /** Cohesive staging-pool & upload helper for `WgpuCommandProcessor` (and standalone use). */
  class WgpuStagingPool {
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('WgpuStagingPool options must be an object');
      }
      const opts = options || {};
      const profile = resolveMemoryProfile(opts.memoryProfile);
      this.device = opts.device || null;
      this.backingPool = opts.backingPool || null;
      this._memoryProfile = profile.name;
      this._pressureLevel = 'normal';
      this._maxPoolBytes =
        typeof opts.maxPoolBytes === 'number' && Number.isInteger(opts.maxPoolBytes) && opts.maxPoolBytes >= 256
          ? opts.maxPoolBytes
          : profile.maxPoolBytes;
      this._effectiveMaxPoolBytes = this._maxPoolBytes;
      this._maxIdleSlabs =
        typeof opts.maxIdleSlabs === 'number' && Number.isInteger(opts.maxIdleSlabs) && opts.maxIdleSlabs >= 0
          ? opts.maxIdleSlabs
          : DEFAULT_MAX_IDLE_SLABS;
      this._idleShrinkFrames =
        typeof opts.idleShrinkFrames === 'number' &&
        Number.isInteger(opts.idleShrinkFrames) &&
        opts.idleShrinkFrames >= 0
          ? opts.idleShrinkFrames
          : DEFAULT_IDLE_SHRINK_FRAMES;
      const rawWriteChunk =
        opts.maxWriteBufferChunkBytes !== undefined
          ? opts.maxWriteBufferChunkBytes
          : opts.maxDirectWriteChunkBytes;
      this._baseMaxDirectWriteChunkBytes =
        rawWriteChunk !== undefined
          ? alignChunkCapDown(rawWriteChunk, profile.maxWriteBufferChunkBytes)
          : profile.maxWriteBufferChunkBytes;
      this._maxDirectWriteChunkBytes = this._baseMaxDirectWriteChunkBytes;
      this._baseMaxDirectWriteTextureChunkBytes =
        typeof opts.maxDirectWriteTextureChunkBytes === 'number' &&
        Number.isInteger(opts.maxDirectWriteTextureChunkBytes) &&
        opts.maxDirectWriteTextureChunkBytes >= 256
          ? opts.maxDirectWriteTextureChunkBytes
          : profile.maxWriteTextureChunkBytes;
      this._maxDirectWriteTextureChunkBytes = this._baseMaxDirectWriteTextureChunkBytes;

      this._destroyed = false;
      this._currentFrame = 0;
      this._lruSeq = 0;
      this._idleSlabsReclaimed = 0;

      // Standalone reusable GPU staging slabs (idle + active).
      this._idleSlabs = [];
      this._activeSlabs = new Set();
      this._idleBytes = 0;
      this._activeBytes = 0;
      this._peakBytes = 0;
      this._acquireCount = 0;
      this._hitCount = 0;
      this._missCount = 0;
      this._releaseCount = 0;
      this._evictionCount = 0;
      this._trimCount = 0;
      this._slabsTrimmed = 0;
      this._bytesReclaimed = 0;
      this._reclaimedBytesTotal = 0;
      this._writeBufferChunkCalls = 0;
      this._chunkedWriteBufferUploads = 0;
      this._directSharedWriteBufferCalls = 0;
      this._sharedWriteBufferFallbackCount = 0;
      this._sharedWriteBufferQueue = null;
      this._cachedWriteSrcBuf = null;
      this._cachedWriteSrcBytes = null;
      this._cachedWriteSrcIsShared = false;
      this._cachedRangeQueue = null;
      this._cachedQueueSupportsRange = false;
      this._sharedWriteBufferSupported = null;
      this._writeCoalescer = opts.writeBufferCoalescer || null;
      this._WriteBufferCoalescerCtor =
        typeof opts.WriteBufferCoalescer === 'function' ? opts.WriteBufferCoalescer : null;
      this._writeCoalescerCapacityBytes = opts.writeCoalescerCapacityBytes;
      this._activeWriteBufferId = -1;
      this._deferShadowMirror = false;
      this._shadowMirrorDeferred = false;
      this._pendingEncoderTextureWrites = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._pendingEncoderCopyOrClearTextures = typeof WeakMap === 'function' ? new WeakMap() : null;

      // Worker-shared upload / clear / detile scratch resources.
      this._directWriteScratch = null;
      this._directWriteScratchSubLen = -1;
      this._directWriteScratchSubView = null;
      this._lastDirectWriteScratchUseFrame = -1;
      this._clearZeroBuffer = null;
      this._clearZeroBufferBytes = 0;
      this._lastClearZeroBufferUseFrame = -1;
      this._clearZeroScratch = null;
      this._clearZeroScratchSubLen = -1;
      this._clearZeroScratchSubView = null;
      this._lastClearZeroScratchUseFrame = -1;
      this._gpuDetileSrcBuffer = null;
      this._gpuDetileSrcBufferBytes = 0;
      this._lastGpuDetileSrcBufferUseFrame = -1;

      // Pre-allocated zero-alloc descriptor scratches for writeBuffer/writeTexture.
      this._stageOutScratch = {
        buffer: null, offset: 0, size: 0, srcByteLength: 0,
        bytesPerRow: 0, unalignedBytesPerRow: 0, rowsPerImage: 0,
        width: 0, height: 0, depthOrArrayLayers: 1,
      };
      this._wtOriginScratch = { x: 0, y: 0, z: 0 };
      this._wtDstScratch = { texture: null, mipLevel: 0, origin: this._wtOriginScratch };
      this._wtSizeScratch = { width: 0, height: 0, depthOrArrayLayers: 1 };
      this._wtLayoutOffsetOnlyScratch = { offset: 0 };
      this._wtLayoutBprScratch = { offset: 0, bytesPerRow: 0 };
      this._wtLayoutRpiScratch = { offset: 0, rowsPerImage: 0 };
      this._wtLayoutFullScratch = { offset: 0, bytesPerRow: 0, rowsPerImage: 0 };
      this._wtStageLayoutScratch = {
        width: 0, height: 0, depthOrArrayLayers: 1, mipLevel: 0,
        origin: this._wtOriginScratch, bytesPerRow: undefined, rowsPerImage: undefined,
      };
    }

    get isDestroyed() {
      return this._destroyed;
    }

    get idleBytes() {
      return this._idleBytes;
    }

    get activeBytes() {
      return this._activeBytes;
    }

    get totalBytes() {
      return this._idleBytes + this._activeBytes;
    }

    get maxWriteBufferChunkBytes() {
      return this._maxDirectWriteChunkBytes;
    }

    get maxDirectWriteChunkBytes() {
      return this._maxDirectWriteChunkBytes;
    }

    get maxDirectWriteTextureChunkBytes() {
      return this._maxDirectWriteTextureChunkBytes;
    }

    get effectiveMaxPoolBytes() {
      return this._effectiveMaxPoolBytes;
    }

    get pressureLevel() {
      return this._pressureLevel;
    }

    get memoryProfile() {
      return this._memoryProfile;
    }

    get idleShrinkFrames() {
      return this._idleShrinkFrames;
    }

    /**
     * Dynamically update the bounded `queue.writeBuffer` chunk ceiling (4-byte aligned, >= 4).
     * Immediately drops any retained direct-write scratch larger than the new ceiling.
     *
     * @param {number} bytes
     * @returns {number} Effective 4-byte-aligned chunk ceiling
     */
    setMaxWriteBufferChunkBytes(bytes) {
      if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < WEBGPU_BUFFER_COPY_ALIGNMENT) {
        throw new RangeError(
          `maxWriteBufferChunkBytes must be a finite number >= ${WEBGPU_BUFFER_COPY_ALIGNMENT}, got ${bytes}`
        );
      }
      const aligned = alignChunkCapDown(bytes, this._baseMaxDirectWriteChunkBytes);
      this._baseMaxDirectWriteChunkBytes = aligned;
      if (this._pressureLevel === 'high' || this._pressureLevel === 'critical') {
        this._maxDirectWriteChunkBytes = Math.min(aligned, LOW_RAM_WRITE_BUFFER_CHUNK_BYTES);
      } else if (this._pressureLevel === 'moderate') {
        this._maxDirectWriteChunkBytes = Math.min(aligned, MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES);
      } else {
        this._maxDirectWriteChunkBytes = aligned;
      }
      if (
        this._directWriteScratch &&
        this._directWriteScratch.byteLength > this._maxDirectWriteChunkBytes
      ) {
        this._clearDirectWriteScratch();
      }
      return this._maxDirectWriteChunkBytes;
    }

    _clearDirectWriteScratch() {
      this._directWriteScratch = null;
      this._directWriteScratchSubLen = -1;
      this._directWriteScratchSubView = null;
      this._lastDirectWriteScratchUseFrame = -1;
    }

    _clearClearZeroScratch() {
      this._clearZeroScratch = null;
      this._clearZeroScratchSubLen = -1;
      this._clearZeroScratchSubView = null;
      this._lastClearZeroScratchUseFrame = -1;
    }

    _getClearZeroScratchView(zeroScratch, requiredBytes) {
      if (zeroScratch.byteLength === requiredBytes) {
        return zeroScratch;
      }
      if (
        this._clearZeroScratchSubLen === requiredBytes &&
        this._clearZeroScratchSubView !== null &&
        this._clearZeroScratchSubView.buffer === zeroScratch.buffer
      ) {
        return this._clearZeroScratchSubView;
      }
      const view = zeroScratch.subarray(0, requiredBytes);
      this._clearZeroScratchSubLen = requiredBytes;
      this._clearZeroScratchSubView = view;
      return view;
    }

    _getDirectWriteScratchView(requiredBytes) {
      const scratch = this.acquireDirectWriteScratch(requiredBytes);
      if (!scratch) {
        return new Uint8Array(requiredBytes);
      }
      if (scratch.byteLength === requiredBytes) {
        return scratch;
      }
      if (this._directWriteScratchSubLen === requiredBytes && this._directWriteScratchSubView !== null) {
        return this._directWriteScratchSubView;
      }
      const view = scratch.subarray(0, requiredBytes);
      this._directWriteScratchSubLen = requiredBytes;
      this._directWriteScratchSubView = view;
      return view;
    }

    /**
     * Switch memory profile (`'default'`, `'balanced'`, `'low-ram'`, `'low'`, `'16gb'`, `'high'`),
     * updating chunk ceilings and trimming idle staging slabs exceeding the new budget.
     *
     * @param {string} profileName
     */
    setMemoryProfile(profileName) {
      const profile = resolveMemoryProfile(profileName);
      this._memoryProfile = profile.name;
      this._maxPoolBytes = profile.maxPoolBytes;
      this._baseMaxDirectWriteChunkBytes = profile.maxWriteBufferChunkBytes;
      this._baseMaxDirectWriteTextureChunkBytes = profile.maxWriteTextureChunkBytes;
      const ratio = PRESSURE_BUDGET_RATIOS[this._pressureLevel] ?? 1.0;
      this._effectiveMaxPoolBytes = Math.floor(this._maxPoolBytes * ratio);
      if (this._pressureLevel === 'high' || this._pressureLevel === 'critical') {
        this._maxDirectWriteChunkBytes = Math.min(
          this._baseMaxDirectWriteChunkBytes,
          LOW_RAM_WRITE_BUFFER_CHUNK_BYTES
        );
        this._maxDirectWriteTextureChunkBytes = Math.min(
          this._baseMaxDirectWriteTextureChunkBytes,
          LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES
        );
      } else if (this._pressureLevel === 'moderate') {
        this._maxDirectWriteChunkBytes = Math.min(
          this._baseMaxDirectWriteChunkBytes,
          MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES
        );
        this._maxDirectWriteTextureChunkBytes = Math.min(
          this._baseMaxDirectWriteTextureChunkBytes,
          LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES
        );
      } else {
        this._maxDirectWriteChunkBytes = this._baseMaxDirectWriteChunkBytes;
        this._maxDirectWriteTextureChunkBytes = this._baseMaxDirectWriteTextureChunkBytes;
      }
      if (
        this._directWriteScratch &&
        this._directWriteScratch.byteLength > this._maxDirectWriteChunkBytes
      ) {
        this._clearDirectWriteScratch();
      }
      if (this._idleBytes > this._effectiveMaxPoolBytes) {
        this.trimIdleSlabs(this._effectiveMaxPoolBytes, { level: this._pressureLevel });
      }
      return this._memoryProfile;
    }

    setDevice(device) {
      const next = device || null;
      if (this.device !== next && this._writeCoalescer) this._writeCoalescer.reset(false);
      this.device = next;
    }

    setBackingPool(pool) {
      this.backingPool = pool || null;
    }

    /**
     * Acquire a reusable 4-byte-aligned (or custom-aligned) GPU staging slab from the idle pool,
     * creating a new `GPUBuffer` when no idle slab satisfies `sizeBytes`.
     *
     * @param {number} sizeBytes
     * @param {{ alignment?: number, usage?: number, label?: string }} [opts]
     * @returns {{ buffer: GPUBuffer, size: number, usage: number, inUse: boolean }}
     */
    acquire(sizeBytes, opts = null) {
      if (this._destroyed) {
        throw new Error('WgpuStagingPool has been destroyed');
      }
      if (!this.device || typeof this.device.createBuffer !== 'function') {
        throw new Error('WgpuStagingPool requires a GPUDevice with createBuffer()');
      }
      const rawAlignment =
        opts && typeof opts.alignment === 'number' && Number.isInteger(opts.alignment) && opts.alignment >= 4
          ? opts.alignment
          : WEBGPU_BUFFER_COPY_ALIGNMENT;
      const alignment =
        rawAlignment % WEBGPU_BUFFER_COPY_ALIGNMENT === 0
          ? rawAlignment
          : rawAlignment % 2 === 0
            ? rawAlignment * 2
            : rawAlignment * WEBGPU_BUFFER_COPY_ALIGNMENT;
      const alignedSize = sizeBytes === 0 ? alignment : alignUp(sizeBytes, alignment);
      const copySrc =
        typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_SRC === 'number'
          ? GPUBufferUsage.COPY_SRC
          : BUFFER_USAGE_FALLBACK.COPY_SRC;
      const copyDst =
        typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
          ? GPUBufferUsage.COPY_DST
          : BUFFER_USAGE_FALLBACK.COPY_DST;
      const usage =
        opts && typeof opts.usage === 'number' && opts.usage > 0 ? opts.usage : copySrc | copyDst;

      this._acquireCount += 1;

      // Best-fit search across idle slabs with matching usage (purging externally destroyed slabs).
      // Cap acceptable oversize ratio for large slabs so tiny steady-state draws never pin multi-MiB
      // burst slabs, and tie-break equal sizes by MRU so duplicate cold slabs age out cleanly.
      const maxBestFitBytes = Math.max(
        alignedSize * BEST_FIT_MAX_OVERALLOC_RATIO,
        BEST_FIT_SMALL_SLAB_BYTES
      );
      const idleSlabs = this._idleSlabs;
      let bestIdx = -1;
      let bestSize = Infinity;
      let bestSeq = -1;
      for (let i = 0; i < idleSlabs.length; ) {
        const candidate = idleSlabs[i];
        if (!candidate.buffer || candidate.buffer.destroyed === true) {
          removeAtIndexInPlace(idleSlabs, i);
          this._idleBytes = Math.max(0, this._idleBytes - candidate.size);
          continue;
        }
        if (
          candidate.usage === usage &&
          candidate.size >= alignedSize &&
          candidate.size <= maxBestFitBytes &&
          (candidate.size < bestSize ||
            (candidate.size === bestSize && (candidate.lastUsedSeq || 0) > bestSeq))
        ) {
          bestIdx = i;
          bestSize = candidate.size;
          bestSeq = candidate.lastUsedSeq || 0;
        }
        i += 1;
      }

      if (bestIdx !== -1) {
        const slab = removeAtIndexInPlace(idleSlabs, bestIdx);
        this._idleBytes = Math.max(0, this._idleBytes - slab.size);
        slab.inUse = true;
        slab.destroyOnRelease = this._effectiveMaxPoolBytes === 0;
        slab.lastUsedFrame = this._currentFrame;
        slab.lastUsedSeq = ++this._lruSeq;
        this._activeSlabs.add(slab);
        this._activeBytes += slab.size;
        this._hitCount += 1;
        return slab;
      }

      const maxDeviceBufferSize =
        this.device.limits &&
        typeof this.device.limits.maxBufferSize === 'number' &&
        Number.isFinite(this.device.limits.maxBufferSize) &&
        this.device.limits.maxBufferSize > 0
          ? Math.floor(this.device.limits.maxBufferSize)
          : 0;
      if (maxDeviceBufferSize > 0 && alignedSize > maxDeviceBufferSize) {
        throw new RangeError(
          `WgpuStagingPool allocation (${alignedSize} bytes) exceeds device.limits.maxBufferSize (${maxDeviceBufferSize} bytes)`
        );
      }

      // Evict oldest idle slabs if adding this slab would exceed effective pool budget.
      const poolBudget = this._effectiveMaxPoolBytes;
      while (
        idleSlabs.length > 0 &&
        this._activeBytes + this._idleBytes + alignedSize > poolBudget
      ) {
        const evicted = removeAtIndexInPlace(idleSlabs, 0);
        this._idleBytes = Math.max(0, this._idleBytes - evicted.size);
        this._evictionCount += 1;
        this._reclaimedBytesTotal += evicted.size;
        defaultSafeDestroy(evicted.buffer);
      }

      const buffer = this.device.createBuffer({
        label: (opts && typeof opts.label === 'string' && opts.label) || 'playgta6-wgpu-staging-slab',
        size: alignedSize,
        usage,
      });
      const slab = {
        buffer,
        size: alignedSize,
        usage,
        inUse: true,
        destroyOnRelease: poolBudget === 0,
        lastUsedFrame: this._currentFrame,
        lastUsedSeq: ++this._lruSeq,
      };
      this._activeSlabs.add(slab);
      this._activeBytes += alignedSize;
      const total = this._activeBytes + this._idleBytes;
      if (total > this._peakBytes) {
        this._peakBytes = total;
      }
      this._missCount += 1;
      return slab;
    }

    /**
     * Return a previously acquired staging slab to the bounded idle pool, or destroy it
     * immediately when marked `destroyOnRelease` by memory pressure / `trimIdleSlabs`.
     *
     * @param {{ buffer: GPUBuffer, size: number, usage: number, inUse: boolean, destroyOnRelease?: boolean }} slab
     * @returns {boolean}
     */
    release(slab) {
      if (!slab || !this._activeSlabs.has(slab)) {
        return false;
      }
      this._activeSlabs.delete(slab);
      this._activeBytes = Math.max(0, this._activeBytes - slab.size);
      slab.inUse = false;
      const markedDestroy = slab.destroyOnRelease === true;
      slab.destroyOnRelease = false;
      this._releaseCount += 1;

      const budget = this._effectiveMaxPoolBytes;
      const bufferAlive = Boolean(slab.buffer && slab.buffer.destroyed !== true);
      if (
        this._destroyed ||
        !bufferAlive ||
        this._maxIdleSlabs === 0 ||
        markedDestroy ||
        budget === 0 ||
        slab.size > budget
      ) {
        if (bufferAlive && !this._destroyed && (markedDestroy || budget === 0 || slab.size > budget)) {
          this._slabsTrimmed += 1;
          this._evictionCount += 1;
          this._bytesReclaimed += slab.size;
          this._reclaimedBytesTotal += slab.size;
        }
        defaultSafeDestroy(slab.buffer);
        return true;
      }

      slab.lastUsedFrame = this._currentFrame;
      slab.lastUsedSeq = ++this._lruSeq;
      this._idleSlabs.push(slab);
      this._idleBytes += slab.size;

      // Enforce bounded idle slab count and effective pool byte cap (FIFO oldest eviction).
      const idleSlabs = this._idleSlabs;
      while (
        idleSlabs.length > this._maxIdleSlabs ||
        (idleSlabs.length > 0 && this._activeBytes + this._idleBytes > budget)
      ) {
        const evicted = removeAtIndexInPlace(idleSlabs, 0);
        this._idleBytes = Math.max(0, this._idleBytes - evicted.size);
        this._evictionCount += 1;
        this._reclaimedBytesTotal += evicted.size;
        defaultSafeDestroy(evicted.buffer);
      }
      return true;
    }

    /**
     * Measure zero-alloc trimmable idle staging bytes across own idle slabs, CPU direct-write
     * scratch, and optional backing `GpuStagingPool`.
     *
     * @param {object | null} [backingPoolOverride]
     * @returns {number}
     */
    getTrimmableBytes(backingPoolOverride = undefined) {
      const backing = backingPoolOverride !== undefined ? backingPoolOverride : this.backingPool;
      const ownScratch =
        (this._directWriteScratch ? this._directWriteScratch.byteLength : 0) +
        (this._clearZeroScratch ? this._clearZeroScratch.byteLength : 0);
      const ownIdle = this._idleBytes + ownScratch;
      if (backing && !backing._destroyed) {
        return getTrimmableStagingBytes(backing, ownIdle);
      }
      return ownIdle;
    }

    /**
     * Destroy idle staging `GPUBuffer` slabs exceeding `targetMaxBytes` (evicting largest idle
     * slabs first so oversized spikes are freed before small reusable slabs).
     *
     * In-use slabs are NEVER destroyed early — any active slabs pushing total pool bytes above
     * `targetMaxBytes` (or all active slabs when `targetMaxBytes === 0`) are marked
     * `destroyOnRelease = true` so they are immediately destroyed when `release(slab)` runs.
     *
     * @param {number} [targetMaxBytes=0]
     * @param {{
     *   level?: string,
     *   backingPool?: object | null,
     *   reclaimAuxBuffers?: boolean,
     *   hasPendingGpuDetile?: boolean,
     * }} [options]
     */
    trimIdleSlabs(targetMaxBytes = 0, options = null) {
      const target = toNonNegativeInt(targetMaxBytes, 0);
      const opts = options && typeof options === 'object' ? options : null;
      const level =
        opts && typeof opts.level === 'string'
          ? opts.level
          : target === 0
            ? 'critical'
            : 'moderate';
      const backing =
        opts && opts.backingPool !== undefined ? opts.backingPool : this.backingPool;
      let bytesReclaimed = 0;
      let slabsTrimmed = 0;
      let activeMarkedForDestroy = 0;

      if (backing && !backing._destroyed) {
        bytesReclaimed += trimIdleStagingPool(backing, target, level);
      }
      const backingRemaining =
        backing && !backing._destroyed ? getTrimmableStagingBytes(backing, 0) : 0;
      const ownTarget = target > backingRemaining ? target - backingRemaining : 0;

      // Evict idle slabs exceeding ownTarget (largest first, FIFO tie-break).
      const idleSlabs = this._idleSlabs;
      if (idleSlabs.length > 0) {
        if (ownTarget === 0 || level === 'critical') {
          for (let i = 0; i < idleSlabs.length; i += 1) {
            const evicted = idleSlabs[i];
            bytesReclaimed += evicted.size;
            slabsTrimmed += 1;
            this._evictionCount += 1;
            defaultSafeDestroy(evicted.buffer);
          }
          idleSlabs.length = 0;
          this._idleBytes = 0;
        } else {
          while (idleSlabs.length > 0 && this._idleBytes > ownTarget) {
            let evictIdx = 0;
            if (idleSlabs.length > 1) {
              let maxSize = idleSlabs[0].size;
              for (let i = 1; i < idleSlabs.length; i += 1) {
                if (idleSlabs[i].size > maxSize) {
                  maxSize = idleSlabs[i].size;
                  evictIdx = i;
                }
              }
            }
            const evicted = removeAtIndexInPlace(idleSlabs, evictIdx);
            this._idleBytes = Math.max(0, this._idleBytes - evicted.size);
            bytesReclaimed += evicted.size;
            slabsTrimmed += 1;
            this._evictionCount += 1;
            defaultSafeDestroy(evicted.buffer);
          }
        }
      }

      // NEVER destroy in-use slabs early; mark excess active slabs for destroy-on-release.
      if (this._activeSlabs.size > 0) {
        if (target === 0 || level === 'critical') {
          for (const slab of this._activeSlabs) {
            if (!slab.destroyOnRelease) {
              slab.destroyOnRelease = true;
            }
            activeMarkedForDestroy += 1;
          }
        } else if (this._activeBytes + this._idleBytes > ownTarget) {
          let retainedBytes = this._idleBytes;
          for (const slab of this._activeSlabs) {
            if (slab.destroyOnRelease) {
              activeMarkedForDestroy += 1;
              continue;
            }
            if (retainedBytes + slab.size > ownTarget) {
              slab.destroyOnRelease = true;
              activeMarkedForDestroy += 1;
            } else {
              retainedBytes += slab.size;
            }
          }
        }
      }

      // Trim CPU direct-write and clear-zero scratch when over target or critical.
      const scratchBytes =
        (this._directWriteScratch ? this._directWriteScratch.byteLength : 0) +
        (this._clearZeroScratch ? this._clearZeroScratch.byteLength : 0);
      if (
        scratchBytes > 0 &&
        (ownTarget === 0 || level === 'critical' || this._idleBytes + scratchBytes > ownTarget)
      ) {
        if (this._directWriteScratch) {
          bytesReclaimed += this._directWriteScratch.byteLength;
          this._clearDirectWriteScratch();
        }
        if (this._clearZeroScratch) {
          bytesReclaimed += this._clearZeroScratch.byteLength;
          this._clearClearZeroScratch();
        }
      }

      // Optionally reclaim idle auxiliary GPU buffers (ClearTexture zero buffer & detile src)
      // when explicitly requested (e.g. critical memory pressure with no pending GPU detile).
      if (opts && opts.reclaimAuxBuffers === true) {
        if (this._clearZeroBuffer) {
          bytesReclaimed += this._clearZeroBufferBytes;
          defaultSafeDestroy(this._clearZeroBuffer);
          this._clearZeroBuffer = null;
          this._clearZeroBufferBytes = 0;
        }
        if (this._gpuDetileSrcBuffer && opts.hasPendingGpuDetile !== true) {
          bytesReclaimed += this._gpuDetileSrcBufferBytes;
          defaultSafeDestroy(this._gpuDetileSrcBuffer);
          this._gpuDetileSrcBuffer = null;
          this._gpuDetileSrcBufferBytes = 0;
        }
      }

      if (slabsTrimmed > 0) {
        this._slabsTrimmed += slabsTrimmed;
      }
      if (bytesReclaimed > 0) {
        this._trimCount += 1;
        this._bytesReclaimed += bytesReclaimed;
        this._reclaimedBytesTotal += bytesReclaimed;
      }

      const remainingIdleBytes = this.getTrimmableBytes(backing);
      return {
        slabsTrimmed,
        bytesReclaimed,
        reclaimedSlabs: slabsTrimmed,
        reclaimedBytes: bytesReclaimed,
        activeMarkedForDestroy,
        remainingIdleBytes,
        remainingActiveBytes: this._activeBytes,
        targetMaxBytes: target,
      };
    }

    /**
     * React to memory pressure (`'normal'`, `'low'`, `'moderate'`, `'high'`, `'critical'`).
     *
     * Tightens the staging pool budget (`100%` normal/low, `50%` moderate, `25%` high, `0` critical)
     * and lowers `maxWriteBufferChunkBytes` (`2 MiB` moderate, `1 MiB` high/critical) so Dawn's
     * Chrome GPU-process internal upload ring never balloons on large uploads. In-use slabs are
     * marked for destroy-on-release rather than destroyed while still referenced by GPU commands.
     *
     * @param {'normal' | 'low' | 'moderate' | 'high' | 'critical'} level
     * @param {{ targetMaxBytes?: number, backingPool?: object | null, hasPendingGpuDetile?: boolean }} [options]
     */
    onMemoryPressure(level, options = null) {
      const normalized = normalizePressureLevel(level);
      const opts = options && typeof options === 'object' ? options : null;
      this._pressureLevel = normalized;

      const ratio = PRESSURE_BUDGET_RATIOS[normalized];
      const targetMaxBytes =
        opts && typeof opts.targetMaxBytes === 'number'
          ? toNonNegativeInt(opts.targetMaxBytes, 0)
          : Math.floor(this._maxPoolBytes * ratio);
      this._effectiveMaxPoolBytes = targetMaxBytes;

      const backing =
        opts && opts.backingPool !== undefined ? opts.backingPool : this.backingPool;
      if (backing && !backing._destroyed && typeof backing.setPressureLevel === 'function') {
        try {
          backing.setPressureLevel(normalized, { targetMaxBytes });
        } catch (_) {
          // Ignore backing pool pressure propagation failures.
        }
      }

      if (normalized === 'normal' || normalized === 'low') {
        this._maxDirectWriteChunkBytes = this._baseMaxDirectWriteChunkBytes;
        this._maxDirectWriteTextureChunkBytes = this._baseMaxDirectWriteTextureChunkBytes;
        for (const slab of this._activeSlabs) {
          slab.destroyOnRelease = false;
        }
        if (this._idleBytes > this._effectiveMaxPoolBytes) {
          const trimRes = this.trimIdleSlabs(this._effectiveMaxPoolBytes, {
            level: normalized,
            backingPool: opts ? opts.backingPool : undefined,
          });
          trimRes.level = normalized;
          trimRes.maxWriteBufferChunkBytes = this._maxDirectWriteChunkBytes;
          return trimRes;
        }
        return {
          level: normalized,
          targetMaxBytes,
          slabsTrimmed: 0,
          bytesReclaimed: 0,
          reclaimedSlabs: 0,
          reclaimedBytes: 0,
          activeMarkedForDestroy: 0,
          remainingIdleBytes: this.getTrimmableBytes(opts ? opts.backingPool : undefined),
          remainingActiveBytes: this._activeBytes,
          maxWriteBufferChunkBytes: this._maxDirectWriteChunkBytes,
        };
      }

      if (normalized === 'moderate') {
        this._maxDirectWriteChunkBytes = Math.min(
          this._baseMaxDirectWriteChunkBytes,
          MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES
        );
        this._maxDirectWriteTextureChunkBytes = Math.min(
          this._baseMaxDirectWriteTextureChunkBytes,
          LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES
        );
      } else {
        // 'high' or 'critical'
        this._maxDirectWriteChunkBytes = Math.min(
          this._baseMaxDirectWriteChunkBytes,
          LOW_RAM_WRITE_BUFFER_CHUNK_BYTES
        );
        this._maxDirectWriteTextureChunkBytes = Math.min(
          this._baseMaxDirectWriteTextureChunkBytes,
          LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES
        );
      }

      let scratchShrunkBytes = 0;
      if (
        this._directWriteScratch &&
        this._directWriteScratch.byteLength > this._maxDirectWriteChunkBytes
      ) {
        scratchShrunkBytes = this._directWriteScratch.byteLength;
        this._clearDirectWriteScratch();
      }

      const trimRes = this.trimIdleSlabs(targetMaxBytes, {
        level: normalized,
        backingPool: opts ? opts.backingPool : undefined,
        reclaimAuxBuffers: true,
        hasPendingGpuDetile: Boolean(opts && opts.hasPendingGpuDetile === true),
      });

      if (scratchShrunkBytes > 0) {
        this._bytesReclaimed += scratchShrunkBytes;
        this._reclaimedBytesTotal += scratchShrunkBytes;
        trimRes.bytesReclaimed += scratchShrunkBytes;
        trimRes.reclaimedBytes += scratchShrunkBytes;
        trimRes.remainingIdleBytes = this.getTrimmableBytes(opts ? opts.backingPool : undefined);
      }

      trimRes.level = normalized;
      trimRes.maxWriteBufferChunkBytes = this._maxDirectWriteChunkBytes;
      return trimRes;
    }

    /**
     * Trim idle staging slabs and scratch buffers down to `targetBytes` (never touches
     * active/in-flight slabs). Coordinates with an attached backing `GpuStagingPool` when present.
     *
     * @param {number} [targetBytes=0]
     * @param {string} [level='moderate']
     * @param {object | null} [backingPoolOverride]
     * @returns {{ reclaimedBytes: number, reclaimedSlabs: number, remainingIdleBytes: number }}
     */
    trimIdleToBytes(targetBytes = 0, level = 'moderate', backingPoolOverride = undefined) {
      return this.trimIdleSlabs(targetBytes, {
        level,
        backingPool: backingPoolOverride,
        reclaimAuxBuffers: false,
      });
    }

    /**
     * Alias for standalone callers: trims idle slabs to `targetBytes`.
     */
    trim(targetBytes = 0, level = 'moderate') {
      return this.trimIdleToBytes(targetBytes, level);
    }

    /**
     * Destroy idle staging slabs (and idle CPU upload/clear scratches, plus optional idle
     * auxiliary GPU buffers) that have not been used for at least `maxIdleFrames` frames.
     * Never touches active/in-use slabs.
     *
     * @param {number} [maxIdleFrames]
     * @param {{ reclaimAuxBuffers?: boolean, includeAuxBuffers?: boolean, hasPendingGpuDetile?: boolean }} [options]
     */
    reclaimIdleSlabs(maxIdleFrames = this._idleShrinkFrames, options = null) {
      if (this._destroyed) {
        return {
          reclaimedSlabs: 0,
          reclaimedBytes: 0,
          scratchBytesReclaimed: 0,
          auxBytesReclaimed: 0,
          remainingIdleBytes: 0,
        };
      }
      if (
        typeof maxIdleFrames !== 'number' ||
        !Number.isInteger(maxIdleFrames) ||
        maxIdleFrames < 0
      ) {
        throw new RangeError(`maxIdleFrames must be a non-negative integer, got ${maxIdleFrames}`);
      }
      const opts = options && typeof options === 'object' ? options : null;
      const nowFrame = this._currentFrame;
      let reclaimedSlabs = 0;
      let slabBytesReclaimed = 0;
      let scratchBytesReclaimed = 0;
      let auxBytesReclaimed = 0;

      const idleSlabs = this._idleSlabs;
      for (let i = 0; i < idleSlabs.length; ) {
        const slab = idleSlabs[i];
        const age = nowFrame - (slab.lastUsedFrame || 0);
        if (!slab.buffer || slab.buffer.destroyed === true || age >= maxIdleFrames) {
          removeAtIndexInPlace(idleSlabs, i);
          this._idleBytes = Math.max(0, this._idleBytes - slab.size);
          if (slab.buffer && slab.buffer.destroyed !== true) {
            defaultSafeDestroy(slab.buffer);
            reclaimedSlabs += 1;
            slabBytesReclaimed += slab.size;
            this._evictionCount += 1;
          }
          continue;
        }
        i += 1;
      }

      if (
        this._directWriteScratch &&
        this._lastDirectWriteScratchUseFrame >= 0 &&
        nowFrame - this._lastDirectWriteScratchUseFrame >= maxIdleFrames
      ) {
        scratchBytesReclaimed += this._directWriteScratch.byteLength;
        this._clearDirectWriteScratch();
      }
      if (
        this._clearZeroScratch &&
        this._lastClearZeroScratchUseFrame >= 0 &&
        nowFrame - this._lastClearZeroScratchUseFrame >= maxIdleFrames
      ) {
        scratchBytesReclaimed += this._clearZeroScratch.byteLength;
        this._clearClearZeroScratch();
      }

      const reclaimAux = Boolean(
        opts && (opts.reclaimAuxBuffers === true || opts.includeAuxBuffers === true)
      );
      if (reclaimAux) {
        if (
          this._clearZeroBuffer &&
          this._lastClearZeroBufferUseFrame >= 0 &&
          nowFrame - this._lastClearZeroBufferUseFrame >= maxIdleFrames
        ) {
          auxBytesReclaimed += this._clearZeroBufferBytes;
          defaultSafeDestroy(this._clearZeroBuffer);
          this._clearZeroBuffer = null;
          this._clearZeroBufferBytes = 0;
          this._lastClearZeroBufferUseFrame = -1;
        }
        if (
          this._gpuDetileSrcBuffer &&
          !(opts && opts.hasPendingGpuDetile === true) &&
          this._lastGpuDetileSrcBufferUseFrame >= 0 &&
          nowFrame - this._lastGpuDetileSrcBufferUseFrame >= maxIdleFrames
        ) {
          auxBytesReclaimed += this._gpuDetileSrcBufferBytes;
          defaultSafeDestroy(this._gpuDetileSrcBuffer);
          this._gpuDetileSrcBuffer = null;
          this._gpuDetileSrcBufferBytes = 0;
          this._lastGpuDetileSrcBufferUseFrame = -1;
        }
      }

      const reclaimedBytes = slabBytesReclaimed + scratchBytesReclaimed + auxBytesReclaimed;
      if (reclaimedSlabs > 0) {
        this._idleSlabsReclaimed += reclaimedSlabs;
        this._slabsTrimmed += reclaimedSlabs;
      }
      if (reclaimedBytes > 0) {
        this._trimCount += 1;
        this._bytesReclaimed += reclaimedBytes;
        this._reclaimedBytesTotal += reclaimedBytes;
      }

      return {
        reclaimedSlabs,
        reclaimedBytes,
        scratchBytesReclaimed,
        auxBytesReclaimed,
        remainingIdleBytes: this.getTrimmableBytes(),
      };
    }

    /**
     * Advance the frame counter and automatically reclaim idle burst slabs and CPU upload
     * scratches older than `idleShrinkFrames` (when > 0).
     *
     * @param {number} [frameIndex]
     */
    beginFrame(frameIndex, options = null) {
      if (this._destroyed) {
        throw new Error('WgpuStagingPool has been destroyed');
      }
      if (frameIndex === undefined) {
        this._currentFrame += 1;
      } else {
        if (typeof frameIndex !== 'number' || !Number.isInteger(frameIndex) || frameIndex < 0) {
          throw new RangeError(`frameIndex must be a non-negative integer, got ${frameIndex}`);
        }
        this._currentFrame = frameIndex;
      }
      let auxReclaimed = 0;
      if (this._gpuDetileSrcBuffer && !(options && options.hasPendingGpuDetile === true) && this._lastGpuDetileSrcBufferUseFrame >= 0 && this._currentFrame - this._lastGpuDetileSrcBufferUseFrame >= 30) {
        auxReclaimed = this._gpuDetileSrcBufferBytes;
        defaultSafeDestroy(this._gpuDetileSrcBuffer);
        this._gpuDetileSrcBuffer = null; this._gpuDetileSrcBufferBytes = 0; this._lastGpuDetileSrcBufferUseFrame = -1;
        this._trimCount += 1; this._bytesReclaimed += auxReclaimed; this._reclaimedBytesTotal += auxReclaimed;
      }
      if (this._idleShrinkFrames > 0) {
        const res = this.reclaimIdleSlabs(this._idleShrinkFrames);
        return { frameIndex: this._currentFrame, reclaimedSlabs: res.reclaimedSlabs, reclaimedBytes: res.reclaimedBytes + auxReclaimed, remainingIdleBytes: res.remainingIdleBytes };
      }
      return { frameIndex: this._currentFrame, reclaimedSlabs: 0, reclaimedBytes: auxReclaimed, remainingIdleBytes: this.getTrimmableBytes() };
    }

    endFrame() {
      if (this._destroyed) {
        return { frameIndex: this._currentFrame, remainingIdleBytes: 0 };
      }
      return {
        frameIndex: this._currentFrame,
        remainingIdleBytes: this.getTrimmableBytes(),
      };
    }

    acquireDirectWriteScratch(requiredBytes) {
      if (this._destroyed) {
        return null;
      }
      const maxChunk = this._maxDirectWriteChunkBytes;
      if (requiredBytes <= 0 || requiredBytes > maxChunk) {
        return null;
      }
      if (this._directWriteScratch && this._directWriteScratch.byteLength >= requiredBytes) {
        this._lastDirectWriteScratchUseFrame = this._currentFrame;
        return this._directWriteScratch;
      }
      const allocBytes = this._directWriteScratch
        ? Math.min(maxChunk, Math.max(requiredBytes, this._directWriteScratch.byteLength * 2))
        : requiredBytes;
      this._directWriteScratch = new Uint8Array(allocBytes);
      this._directWriteScratchSubLen = -1;
      this._directWriteScratchSubView = null;
      this._lastDirectWriteScratchUseFrame = this._currentFrame;
      return this._directWriteScratch;
    }

    trimDirectWriteScratch() {
      if (!this._directWriteScratch) {
        return 0;
      }
      const released = this._directWriteScratch.byteLength;
      this._clearDirectWriteScratch();
      return released;
    }

    acquireClearZeroBuffer(
      device,
      requiredBytes,
      minChunkBytes = CLEAR_TEXTURE_ROW_ALIGN,
      onRetire = null,
      onRetireCtx = null
    ) {
      if (this._destroyed) {
        return null;
      }
      const dev = device || this.device;
      if (!dev || typeof dev.createBuffer !== 'function') {
        return null;
      }
      const maxCap = Math.max(CLEAR_TEXTURE_ZERO_BUFFER_BYTES, minChunkBytes);
      const alignedReq = Math.max(
        CLEAR_TEXTURE_ZERO_BUFFER_MIN_BYTES,
        Math.ceil(
          Math.min(Math.max(CLEAR_TEXTURE_ROW_ALIGN, requiredBytes), maxCap) / CLEAR_TEXTURE_ROW_ALIGN
        ) * CLEAR_TEXTURE_ROW_ALIGN
      );
      if (this._clearZeroBuffer && this._clearZeroBufferBytes >= alignedReq) {
        this._lastClearZeroBufferUseFrame = this._currentFrame;
        return this._clearZeroBuffer;
      }
      const prev = this._clearZeroBuffer;
      const prevBytes = this._clearZeroBufferBytes;
      const nextSize = prev
        ? Math.min(maxCap, Math.max(alignedReq, prevBytes * 2))
        : Math.min(maxCap, alignedReq);
      const usage =
        typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_SRC === 'number'
          ? GPUBufferUsage.COPY_SRC
          : BUFFER_USAGE_FALLBACK.COPY_SRC;
      const buffer = dev.createBuffer({
        size: nextSize,
        usage,
      });
      this._clearZeroBuffer = buffer;
      this._clearZeroBufferBytes = nextSize;
      this._lastClearZeroBufferUseFrame = this._currentFrame;
      if (prev) {
        if (typeof onRetire === 'function') {
          if (onRetireCtx !== null) {
            onRetire.call(onRetireCtx, prev, prevBytes);
          } else {
            onRetire(prev, prevBytes);
          }
        } else {
          defaultSafeDestroy(prev);
        }
      }
      return buffer;
    }

    acquireClearZeroScratch(requiredBytes, minChunkBytes = CLEAR_TEXTURE_ROW_ALIGN) {
      if (this._destroyed) {
        return null;
      }
      const maxCap = Math.max(CLEAR_TEXTURE_ZERO_SCRATCH_MAX_BYTES, minChunkBytes);
      const targetBytes = Math.min(
        maxCap,
        Math.max(
          CLEAR_TEXTURE_ROW_ALIGN,
          Math.ceil(requiredBytes / CLEAR_TEXTURE_ROW_ALIGN) * CLEAR_TEXTURE_ROW_ALIGN
        )
      );
      if (this._clearZeroScratch && this._clearZeroScratch.byteLength >= targetBytes) {
        this._lastClearZeroScratchUseFrame = this._currentFrame;
        return this._clearZeroScratch;
      }
      const nextSize = this._clearZeroScratch
        ? Math.min(maxCap, Math.max(targetBytes, this._clearZeroScratch.byteLength * 2))
        : targetBytes;
      this._clearZeroScratch = new Uint8Array(nextSize);
      this._clearZeroScratchSubLen = -1;
      this._clearZeroScratchSubView = null;
      this._lastClearZeroScratchUseFrame = this._currentFrame;
      return this._clearZeroScratch;
    }

    acquireGpuDetileSrcBuffer(device, requiredBytes, onRetire = null) {
      if (this._destroyed) {
        return null;
      }
      const dev = device || this.device;
      if (!dev || typeof dev.createBuffer !== 'function' || requiredBytes <= 0) {
        return null;
      }
      const maxStorageSize =
        dev.limits &&
        typeof dev.limits.maxStorageBufferBindingSize === 'number' &&
        Number.isFinite(dev.limits.maxStorageBufferBindingSize) &&
        dev.limits.maxStorageBufferBindingSize > 0
          ? Math.floor(dev.limits.maxStorageBufferBindingSize)
          : 0;
      const maxDeviceBufferSize =
        dev.limits &&
        typeof dev.limits.maxBufferSize === 'number' &&
        Number.isFinite(dev.limits.maxBufferSize) &&
        dev.limits.maxBufferSize > 0
          ? Math.floor(dev.limits.maxBufferSize)
          : 0;
      const effectiveMaxSize =
        maxStorageSize > 0 && maxDeviceBufferSize > 0
          ? Math.min(maxStorageSize, maxDeviceBufferSize)
          : maxStorageSize > 0
            ? maxStorageSize
            : maxDeviceBufferSize;
      if (effectiveMaxSize > 0 && requiredBytes > effectiveMaxSize) {
        return null;
      }
      if (
        this._gpuDetileSrcBuffer &&
        this._gpuDetileSrcBuffer.destroyed !== true &&
        this._gpuDetileSrcBufferBytes >= requiredBytes
      ) {
        this._lastGpuDetileSrcBufferUseFrame = this._currentFrame;
        return this._gpuDetileSrcBuffer;
      }
      const prev = this._gpuDetileSrcBuffer;
      const prevBytes = this._gpuDetileSrcBufferBytes;
      const align = requiredBytes > 16777216 ? 1048576 : GPU_DETILE_SRC_BUFFER_GRANULARITY;
      const alignedReq = Math.max(align, Math.ceil(requiredBytes / align) * align);
      let nextSize = requiredBytes > 16777216 ? alignedReq : prev ? Math.max(alignedReq, Math.min(16777216, prevBytes * 2)) : alignedReq;
      if (effectiveMaxSize > 0 && nextSize > effectiveMaxSize) {
        nextSize = Math.floor(effectiveMaxSize / 4) * 4;
        if (nextSize < requiredBytes) return null;
      }
      const usage =
        typeof GPUBufferUsage !== 'undefined' &&
        typeof GPUBufferUsage.STORAGE === 'number' &&
        typeof GPUBufferUsage.COPY_DST === 'number'
          ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
          : BUFFER_USAGE_FALLBACK.STORAGE | BUFFER_USAGE_FALLBACK.COPY_DST;
      const buffer = dev.createBuffer({
        label: 'playgta6-gpu-detile-src',
        size: nextSize,
        usage,
      });
      if (!buffer) {
        return null;
      }
      this._gpuDetileSrcBuffer = buffer;
      this._gpuDetileSrcBufferBytes = nextSize;
      this._lastGpuDetileSrcBufferUseFrame = this._currentFrame;
      if (prev) {
        if (typeof onRetire === 'function') {
          onRetire(prev, prevBytes);
        } else {
          defaultSafeDestroy(prev);
        }
      }
      return buffer;
    }

    /**
     * Record a pending GPU texture write (GPU detile or staged copyBufferToTexture) on `encoder`
     * so a subsequent direct `queue.writeTexture` to the same texture flushes `encoder` first
     * without forcing flushes for unrelated textures (#2543).
     *
     * @param {GPUCommandEncoder|null} encoder
     * @param {GPUTexture|null} texture
     */
    recordPendingEncoderTextureWrite(encoder, texture) {
      if (!encoder || !texture || !this._pendingEncoderTextureWrites) {
        return;
      }
      let set = this._pendingEncoderTextureWrites.get(encoder);
      if (!set) {
        set = typeof WeakSet === 'function' ? new WeakSet() : new Set();
        this._pendingEncoderTextureWrites.set(encoder, set);
      }
      set.add(texture);
    }

    /**
     * Record a batched CopyTexture / ClearTexture reference on `encoder` so subsequent direct
     * `queue.writeTexture` calls to the same texture flush `encoder` first without causing
     * redundant flushes between chained batched copies/clears.
     *
     * @param {GPUCommandEncoder|null} encoder
     * @param {GPUTexture|null} texture
     */
    recordPendingEncoderCopyOrClearTexture(encoder, texture) {
      if (!encoder || !texture || !this._pendingEncoderCopyOrClearTextures) {
        return;
      }
      let set = this._pendingEncoderCopyOrClearTextures.get(encoder);
      if (!set) {
        set = typeof WeakSet === 'function' ? new WeakSet() : new Set();
        this._pendingEncoderCopyOrClearTextures.set(encoder, set);
      }
      set.add(texture);
    }

    /**
     * Check whether `encoder` has a pending GPU detile, staged upload, or batched copy/clear
     * referencing `texture` (used before direct `queue.writeTexture`).
     *
     * @param {GPUCommandEncoder|null} encoder
     * @param {GPUTexture|null} texture
     * @returns {boolean}
     */
    hasPendingEncoderTextureWrite(encoder, texture) {
      if (!encoder || !texture) {
        return false;
      }
      if (this._pendingEncoderTextureWrites) {
        const set = this._pendingEncoderTextureWrites.get(encoder);
        if (set && set.has(texture)) {
          return true;
        }
      }
      if (this._pendingEncoderCopyOrClearTextures) {
        const copySet = this._pendingEncoderCopyOrClearTextures.get(encoder);
        if (copySet && copySet.has(texture)) {
          return true;
        }
      }
      return false;
    }

    /**
     * Check whether `encoder` specifically has a pending staged upload or GPU detile targeting
     * `texture` (excludes batched copy/clear ops so copy/clear chains stay batched).
     *
     * @param {GPUCommandEncoder|null} encoder
     * @param {GPUTexture|null} texture
     * @returns {boolean}
     */
    hasPendingEncoderUploadOrDetile(encoder, texture) {
      if (!encoder || !texture || !this._pendingEncoderTextureWrites) {
        return false;
      }
      const set = this._pendingEncoderTextureWrites.get(encoder);
      return Boolean(set && set.has(texture));
    }

    /**
     * Clear tracked pending texture writes for a flushed/consumed `encoder`.
     *
     * @param {GPUCommandEncoder|null} encoder
     */
    clearPendingEncoderTextureWrites(encoder) {
      if (encoder && this._pendingEncoderTextureWrites) {
        this._pendingEncoderTextureWrites.delete(encoder);
      }
      if (encoder && this._pendingEncoderCopyOrClearTextures) {
        this._pendingEncoderCopyOrClearTextures.delete(encoder);
      }
    }

    // Track staged upload/clear ops on host._pendingEncoder so flushPresent / coalesceIntermediatePresent
    // can submit heavy pre-pass upload bursts separately from 3D render/compute passes (without
    // calling _flushPendingUploads(true) mid-frame, which would run stagingPool.endFrame() and
    // _drainDeferredGpuDestroys() while _passCommands still reference resources queued earlier).
    _notePendingUploadOp(host) {
      if (!host) return;
      host._pendingUploadOpCount = (host._pendingUploadOpCount || 0) + 1;
    }

    /**
     * Flush `host._pendingEncoder`, unmapping staged uploads via `stagingPool.prepareSubmit()`,
     * submitting the encoder, draining deferred destroys, and optionally retiring staging slabs.
     *
     * @param {object} host WgpuCommandProcessor instance
     * @param {boolean} [retireStaging=true]
     * @returns {boolean}
     */
    flushPendingUploads(host, retireStaging = true) {
      this.flushPendingWrites();
      if (
        host._textureClearTracker &&
        host._textureClearTracker.pendingCount > 0 &&
        typeof host._ensurePendingEncoder === 'function'
      ) {
        this.encodePendingTextureClearsOnEncoder(host, null);
      }
      if (!host._pendingEncoder) {
        host._hasPendingBatchedCopyOrClear = false;
        return false;
      }
      const encoder = host._pendingEncoder;
      host._pendingEncoder = null;
      const hadCommands = host._hasPendingUploadCommands;
      host._hasPendingUploadCommands = false;
      host._hasPendingGpuDetile = false;
      host._hasPendingBatchedCopyOrClear = false;
      host._pendingUploadOpCount = 0;
      this.clearPendingEncoderTextureWrites(encoder);
      const tpExt =
        typeof host._getTexturePacketsExtension === 'function'
          ? host._getTexturePacketsExtension()
          : null;
      if (tpExt && tpExt._pendingStagedTextures && typeof tpExt._pendingStagedTextures.clear === 'function') {
        tpExt._pendingStagedTextures.clear();
      }

      if (!hadCommands || !host.device || !host.device.queue) {
        return false;
      }

      if (
        host.stagingPool &&
        !host.stagingPool._destroyed &&
        !host.stagingPool._deviceLost &&
        typeof host.stagingPool.prepareSubmit === 'function'
      ) {
        host.stagingPool.prepareSubmit();
      }
      const uploadSubmitStartMs = host._gpuStallWarnMs > 0 ? host._getNowMs() : 0;
      host.device.queue.submit([encoder.finish()]);
      if (host._gpuStallWarnMs > 0) {
        host._maybeWarnGpuStall('queue.submit', uploadSubmitStartMs, null, 0, 0);
      }
      host._drainDeferredGpuDestroys();
      if (
        retireStaging &&
        host.stagingPool &&
        !host.stagingPool._destroyed &&
        !host.stagingPool._deviceLost &&
        typeof host.stagingPool.endFrame === 'function'
      ) {
        host.stagingPool.endFrame();
      }
      if (this._idleBytes > this._effectiveMaxPoolBytes) {
        this.trimIdleSlabs(this._effectiveMaxPoolBytes, {
          level: this._pressureLevel,
          backingPool: retireStaging ? host.stagingPool : null,
        });
      }
      return true;
    }

    _getWriteCoalescer() {
      if (this._writeCoalescer) return this._writeCoalescer;
      const Ctor = this._WriteBufferCoalescerCtor || resolveWriteBufferCoalescerCtor();
      if (!Ctor) return null;
      this._writeCoalescer = new Ctor(
        this._writeCoalescerCapacityBytes > 0 ? { capacityBytes: this._writeCoalescerCapacityBytes, slotCount: 16, maxRunsPerBuffer: 16 } : { slotCount: 16, maxRunsPerBuffer: 16 }
      );
      return this._writeCoalescer;
    }

    flushPendingWrites() {
      const c = this._writeCoalescer;
      if (!c || !c.hasPending) return 0;
      const emitted = c.flush();
      this._writeBufferChunkCalls += emitted;
      return emitted;
    }

    flushPendingWritesForBuffer(bufferOrId) {
      const c = this._writeCoalescer;
      if (!c || !c.hasPending) return 0;
      const emitted = typeof c.flushBuffer === 'function' ? c.flushBuffer(bufferOrId) : c.flush();
      this._writeBufferChunkCalls += emitted;
      return emitted;
    }

    _tryWriteBufferShared(queue, buffer, dstOffset, srcView, byteOffset, byteLen) {
      const prev = sharedUploadProbe.getWriteBufferSharedSupport(queue);
      if (sharedUploadProbe.tryWriteBufferShared(queue, buffer, dstOffset, srcView, byteOffset, byteLen)) {
        this._sharedWriteBufferQueue = queue;
        this._sharedWriteBufferSupported = true;
        this._directSharedWriteBufferCalls += 1;
        return true;
      }
      this._sharedWriteBufferQueue = queue;
      this._sharedWriteBufferSupported = false;
      if (prev !== false) this._sharedWriteBufferFallbackCount += 1;
      return false;
    }

    _writeTextureMaybeShared(queue, dst, raw, layout, size, isShared) {
      if (!isShared || raw.byteLength === 0) {
        queue.writeTexture(dst, raw, layout, size);
        return;
      }
      if (sharedUploadProbe.tryWriteTextureShared(queue, dst, raw, layout, size)) return;
      const upload = this._getDirectWriteScratchView(raw.byteLength);
      upload.set(raw, 0);
      queue.writeTexture(dst, upload, layout, size);
    }

    _tryStageBufferRange(host, buffer, dstOffset, srcBytes, srcOffset, dataLen) {
      const sp = host && host.stagingPool;
      if (!sp || sp._destroyed || sp._deviceLost || (dstOffset & 3) !== 0) return false;
      const rem = dataLen % 4;
      const copySize = rem === 0 ? dataLen : dataLen + (4 - rem);
      if (typeof buffer.size === 'number' && dstOffset + copySize > buffer.size) return false;
      const hasRange = typeof sp.stageBufferUploadRange === 'function';
      if (!hasRange && typeof sp.stageBufferUpload !== 'function') return false;
      if (this._writeCoalescer && this._writeCoalescer.hasPending) this.flushPendingWritesForBuffer(buffer);
      const encoder = host._ensurePendingEncoder();
      if (encoder && typeof encoder.copyBufferToBuffer === 'function') {
        try {
          if (hasRange) sp.stageBufferUploadRange(encoder, buffer, dstOffset, srcBytes, srcOffset, dataLen, this._stageOutScratch);
          else sp.stageBufferUpload(encoder, buffer, dstOffset, srcOffset === 0 && dataLen === srcBytes.byteLength ? srcBytes : srcBytes.subarray(srcOffset, srcOffset + dataLen), this._stageOutScratch);
          this._stageOutScratch.buffer = null;
          host._hasPendingUploadCommands = true;
          this._notePendingUploadOp(host);
          return true;
        } catch (err) {
          this._stageOutScratch.buffer = null;
          if (err instanceof RangeError) host._flushPendingUploads(true);
          else throw err;
        }
      } else if (!host._hasPendingUploadCommands) host._pendingEncoder = null;
      return false;
    }

    writeBuffer(host, buffer, dstOffset, data) {
      if (this._writeCoalescer && this._writeCoalescer.hasPending) this.flushPendingWritesForBuffer(buffer);
      const bytes =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      const dataLen = bytes.byteLength;
      if (dataLen === 0) {
        return;
      }
      if (this._tryStageBufferRange(host, buffer, dstOffset, bytes, 0, dataLen)) {
        return;
      }

      const queue =
        host && host.device && host.device.queue
          ? host.device.queue
          : host && host.queue
            ? host.queue
            : this.device && this.device.queue
              ? this.device.queue
              : null;
      if (!queue || typeof queue.writeBuffer !== 'function') {
        return;
      }

      const isShared = sharedUploadProbe.isSharedBufferSource(bytes);
      const chunkMax = this._maxDirectWriteChunkBytes;
      if (dataLen > chunkMax) {
        for (let off = 0; off < dataLen; off += chunkMax) {
          const rawLen = Math.min(chunkMax, dataLen - off);
          const rem = rawLen & 3;
          const srcSlice = bytes.subarray(off, off + rawLen);
          if (!isShared && rem === 0) {
            queue.writeBuffer(buffer, dstOffset + off, srcSlice);
          } else if (isShared && rem === 0 && this._tryWriteBufferShared(queue, buffer, dstOffset + off, srcSlice)) {
            // Direct zero-copy SAB chunk write succeeded.
          } else {
            const alignedLen = rem === 0 ? rawLen : rawLen + (4 - rem);
            const dst = this._getDirectWriteScratchView(alignedLen);
            dst.set(srcSlice, 0);
            if (rem !== 0) dst.fill(0, rawLen, alignedLen);
            queue.writeBuffer(buffer, dstOffset + off, dst);
          }
          this._writeBufferChunkCalls += 1;
        }
        this._chunkedWriteBufferUploads += 1;
        if (host && typeof host._chunkedWriteBufferUploads === 'number') host._chunkedWriteBufferUploads += 1;
        return;
      }

      const rem = dataLen & 3;
      if (!isShared && rem === 0) {
        queue.writeBuffer(buffer, dstOffset, bytes);
        this._writeBufferChunkCalls += 1;
        return;
      }
      if (isShared && rem === 0 && this._tryWriteBufferShared(queue, buffer, dstOffset, bytes)) {
        this._writeBufferChunkCalls += 1;
        return;
      }
      const alignedLen = rem === 0 ? dataLen : dataLen + (4 - rem);
      const dst = this._getDirectWriteScratchView(alignedLen);
      dst.set(bytes, 0);
      if (rem !== 0) dst.fill(0, dataLen, alignedLen);
      queue.writeBuffer(buffer, dstOffset, dst);
      this._writeBufferChunkCalls += 1;
    }

    /**
     * Zero-alloc range fast-path for `WriteBuffer` packets when `queue.writeBuffer` accepts
     * the standard 5-argument WebGPU signature `(buffer, bufferOffset, data, dataOffset, size)`.
     */
    writeBufferRange(host, buffer, dstOffset, srcBuffer, srcByteOffset, dataLen) {
      if (dataLen <= 0 || !buffer || buffer.destroyed === true) return;
      if (this._cachedWriteSrcBuf !== srcBuffer || this._cachedWriteSrcBytes === null) {
        this._cachedWriteSrcBuf = srcBuffer;
        this._cachedWriteSrcBytes = new Uint8Array(srcBuffer);
        this._cachedWriteSrcIsShared = sharedUploadProbe.isSharedBufferSource(this._cachedWriteSrcBytes);
      }
      const srcBytes = this._cachedWriteSrcBytes;
      const isShared = this._cachedWriteSrcIsShared;
      if (this._tryStageBufferRange(host, buffer, dstOffset, srcBytes, srcByteOffset, dataLen)) return;
      const queue = (host && host.device && host.device.queue) || (host && host.queue) || (this.device && this.device.queue) || null;
      if (!queue || typeof queue.writeBuffer !== 'function') return;
      if (this._cachedRangeQueue !== queue) {
        this._cachedRangeQueue = queue;
        this._cachedQueueSupportsRange =
          (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) ||
          queue._supportsWriteBufferRange === true ||
          queue.writeBuffer.length >= 5;
      }
      if (!this._cachedQueueSupportsRange) {
        this.writeBuffer(host, buffer, dstOffset, new Uint8Array(srcBuffer, srcByteOffset, dataLen));
        return;
      }
      const chunkMax = this._maxDirectWriteChunkBytes;
      if (dataLen > chunkMax) {
        if (this._writeCoalescer && this._writeCoalescer.hasPending) this.flushPendingWritesForBuffer(buffer);
        for (let off = 0; off < dataLen; off += chunkMax) {
          const rawLen = Math.min(chunkMax, dataLen - off);
          const rem = rawLen & 3;
          const srcOff = srcByteOffset + off;
          if (!isShared && rem === 0) {
            queue.writeBuffer(buffer, dstOffset + off, srcBytes, srcOff, rawLen);
          } else if (isShared && rem === 0 && this._tryWriteBufferShared(queue, buffer, dstOffset + off, srcBytes, srcOff, rawLen)) {
            // Direct zero-copy SAB chunk write succeeded.
          } else {
            const alignedLen = rem === 0 ? rawLen : rawLen + (4 - rem);
            const scratch = this.acquireDirectWriteScratch(alignedLen);
            if (rawLen <= 256) {
              for (let i = 0; i < rawLen; i += 1) scratch[i] = srcBytes[srcOff + i];
            } else {
              scratch.set(srcBytes.subarray(srcOff, srcOff + rawLen), 0);
            }
            for (let i = rawLen; i < alignedLen; i += 1) scratch[i] = 0;
            queue.writeBuffer(buffer, dstOffset + off, scratch, 0, alignedLen);
          }
          this._writeBufferChunkCalls += 1;
        }
        this._chunkedWriteBufferUploads += 1;
        if (host && typeof host._chunkedWriteBufferUploads === 'number') host._chunkedWriteBufferUploads += 1;
        return;
      }
      const rem = dataLen & 3;
      if (!isShared && rem === 0) {
        if (this._writeCoalescer && this._writeCoalescer.hasPending) this.flushPendingWritesForBuffer(buffer);
        queue.writeBuffer(buffer, dstOffset, srcBytes, srcByteOffset, dataLen);
        this._writeBufferChunkCalls += 1;
        return;
      }
      const alignedLen = rem === 0 ? dataLen : dataLen + (4 - rem);
      if (isShared) {
        const c = this._getWriteCoalescer();
        const shadowHost = this._deferShadowMirror ? host : null;
        let tryBatch = Boolean(c && typeof c.shouldCoalesce === 'function' && c.shouldCoalesce(buffer, dstOffset, alignedLen));
        if (!tryBatch) {
          if (c && c.hasPending) this.flushPendingWritesForBuffer(buffer);
          if (rem === 0 && sharedUploadProbe.getWriteBufferSharedSupport(queue) !== false && this._tryWriteBufferShared(queue, buffer, dstOffset, srcBytes, srcByteOffset, dataLen)) {
            this._writeBufferChunkCalls += 1;
            return;
          }
          tryBatch = Boolean(c && alignedLen <= c.capacity);
        }
        if (tryBatch) {
          const prev = c.flushesOut;
          if (c.enqueue(queue, buffer, dstOffset, srcBytes, srcByteOffset, dataLen, this._activeWriteBufferId, shadowHost)) {
            this._writeBufferChunkCalls += c.flushesOut - prev;
            if (shadowHost && c.lastEnqueueDeferredShadow) this._shadowMirrorDeferred = true;
            return;
          }
        }
      } else if (this._writeCoalescer && this._writeCoalescer.hasPending) this.flushPendingWritesForBuffer(buffer);
      const scratch = this.acquireDirectWriteScratch(alignedLen);
      if (dataLen <= 256) {
        for (let i = 0; i < dataLen; i += 1) scratch[i] = srcBytes[srcByteOffset + i];
      } else {
        scratch.set(srcBytes.subarray(srcByteOffset, srcByteOffset + dataLen), 0);
      }
      for (let i = dataLen; i < alignedLen; i += 1) scratch[i] = 0;
      queue.writeBuffer(buffer, dstOffset, scratch, 0, alignedLen);
      this._writeBufferChunkCalls += 1;
    }

    writeTexture(host, texture, textureId, data, params) {
      const {
        mipLevel,
        originX,
        originY,
        originZ,
        width,
        height,
        depthOrArrayLayers,
        bytesPerRow,
        rowsPerImage,
      } = params;
      const dataLen = data.byteLength;

      const origin = this._wtOriginScratch;
      origin.x = originX;
      origin.y = originY;
      origin.z = originZ;

      if (
        host.stagingPool &&
        !host.stagingPool._destroyed &&
        !host.stagingPool._deviceLost &&
        typeof host.stagingPool.stageTextureUpload === 'function' &&
        width > 0 &&
        height > 0 &&
        dataLen > 0
      ) {
        const effectiveRowsPerImage = rowsPerImage > 0 ? rowsPerImage : height;
        const totalRows = effectiveRowsPerImage * depthOrArrayLayers;
        const canStage =
          bytesPerRow > 0
            ? dataLen >= bytesPerRow * totalRows
            : totalRows > 0 && dataLen % totalRows === 0;
        if (canStage) {
          const encoder = host._ensurePendingEncoder();
          if (encoder && typeof encoder.copyBufferToTexture === 'function') {
            const stageLayout = this._wtStageLayoutScratch;
            stageLayout.width = width;
            stageLayout.height = height;
            stageLayout.depthOrArrayLayers = depthOrArrayLayers;
            stageLayout.mipLevel = mipLevel;
            stageLayout.bytesPerRow = bytesPerRow > 0 ? bytesPerRow : undefined;
            stageLayout.rowsPerImage = rowsPerImage > 0 ? rowsPerImage : undefined;
            try {
              host.stagingPool.stageTextureUpload(encoder, texture, data, stageLayout, this._stageOutScratch);
              this._stageOutScratch.buffer = null;
              host._hasPendingUploadCommands = true;
              this.recordPendingEncoderTextureWrite(encoder, texture);
              this._notePendingUploadOp(host);
              return;
            } catch (err) {
              this._stageOutScratch.buffer = null;
              if (err instanceof RangeError) {
                host._flushPendingUploads(true);
              } else {
                throw err;
              }
            }
          }
          if (!host._hasPendingUploadCommands) {
            host._pendingEncoder = null;
          }
        }
      }

      // #2543: Prevent direct queue.writeTexture from overtaking an earlier GPU detile or
      // staged copyBufferToTexture to the same texture on host._pendingEncoder (while keeping
      // unrelated textures batched without flushing).
      if (host && host._pendingEncoder && host._hasPendingUploadCommands) {
        const tpExt =
          typeof host._getTexturePacketsExtension === 'function'
            ? host._getTexturePacketsExtension()
            : null;
        const hasPendingStaged = Boolean(
          tpExt && tpExt._pendingStagedTextures && tpExt._pendingStagedTextures.has(texture)
        );
        const hasPendingOnEncoder =
          hasPendingStaged || this.hasPendingEncoderTextureWrite(host._pendingEncoder, texture);
        if (hasPendingOnEncoder && typeof host._flushPendingUploads === 'function') {
          host._flushPendingUploads(false);
        }
      }

      // Preserve stream order if an earlier CopyTexture targeting/reading this texture is
      // queued in host._passCommands: encode the write via copyBufferToTexture after it.
      if (
        host &&
        host._resourceOps &&
        typeof host._resourceOps.hasQueuedCopyTexture === 'function' &&
        host._resourceOps.hasQueuedCopyTexture(texture) &&
        typeof host._resourceOps.enqueueOrderedWriteTexture === 'function'
      ) {
        const queued = host._resourceOps.enqueueOrderedWriteTexture(host, texture, data, {
          mipLevel,
          originX,
          originY,
          originZ,
          width,
          height,
          depthOrArrayLayers,
          bytesPerRow,
          rowsPerImage,
        });
        if (queued) {
          return;
        }
      }

      let dataLayout;
      if (bytesPerRow > 0) {
        if (rowsPerImage > 0) {
          dataLayout = this._wtLayoutFullScratch;
          dataLayout.bytesPerRow = bytesPerRow;
          dataLayout.rowsPerImage = rowsPerImage;
        } else {
          dataLayout = this._wtLayoutBprScratch;
          dataLayout.bytesPerRow = bytesPerRow;
        }
      } else if (rowsPerImage > 0) {
        dataLayout = this._wtLayoutRpiScratch;
        dataLayout.rowsPerImage = rowsPerImage;
      } else {
        dataLayout = this._wtLayoutOffsetOnlyScratch;
      }

      const dst = this._wtDstScratch;
      dst.texture = texture;
      dst.mipLevel = mipLevel;

      const size = this._wtSizeScratch;
      size.width = width;
      size.height = height;
      size.depthOrArrayLayers = depthOrArrayLayers;

      const isShared = sharedUploadProbe.isSharedBufferSource(data);

      try {
        let chunked = false;
        const maxTexChunk = isShared
          ? Math.min(this._maxDirectWriteTextureChunkBytes, this._maxDirectWriteChunkBytes)
          : this._maxDirectWriteTextureChunkBytes;
        const texMeta =
          host && host._textureMeta && typeof host._textureMeta.get === 'function'
            ? host._textureMeta.get(textureId)
            : null;
        const fmtKey =
          texMeta && typeof texMeta.format === 'string'
            ? texMeta.format.trim().toLowerCase()
            : texture && typeof texture.format === 'string' ? texture.format.trim().toLowerCase() : '';
        const blockH = TEXTURE_BLOCK_FORMAT_BYTES[fmtKey] > 0 ? 4 : 1;

        // Split by layers, block rows and, when needed, block columns. A write
        // must contain its last row but need not include trailing row/slice padding.
        // Validate the complete source first: otherwise partial writes would turn
        // an invalid upload into silently incomplete work.
        const blockW = blockH;
        const blockBytes = TEXTURE_BLOCK_FORMAT_BYTES[fmtKey] || TEXTURE_FORMAT_BPP[fmtKey] || 0;
        const blocksWide = Math.ceil(width / blockW);
        const blockRows = Math.ceil(height / blockH);
        const rowBytes = blocksWide * blockBytes;
        const rowsPerSlice = rowsPerImage > 0 ? rowsPerImage : blockRows;
        const requiredBytes = (depthOrArrayLayers - 1) * rowsPerSlice * bytesPerRow +
          (blockRows - 1) * bytesPerRow + rowBytes;
        const texWidth = (texMeta && texMeta.width) || (texture && texture.width);
        const texHeight = (texMeta && texMeta.height) || (texture && texture.height);
        const texDepth = (texMeta && texMeta.depthOrArrayLayers) || (texture && texture.depthOrArrayLayers);
        const texDimension = (texMeta && texMeta.dimension) || (texture && texture.dimension);
        const mipCount = (texMeta && texMeta.mipLevelCount) || (texture && texture.mipLevelCount);
        const usage = texture && Number.isInteger(texture.usage) ? texture.usage : texMeta && texMeta.usage;
        const samples = texture && Number.isInteger(texture.sampleCount) ? texture.sampleCount : texMeta && texMeta.sampleCount;
        const mipWidth = Math.max(1, Math.floor(texWidth / 2 ** mipLevel));
        const mipHeight = Math.max(1, Math.floor(texHeight / 2 ** mipLevel));
        const mipDepth = texDimension === '3d'
          ? Math.max(1, Math.floor(texDepth / 2 ** mipLevel)) : texDepth;
        const validBounds = Number.isInteger(texWidth) && Number.isInteger(texHeight) &&
          Number.isInteger(texDepth) && Number.isInteger(mipLevel) && mipLevel >= 0 &&
          (!mipCount || mipLevel < mipCount) &&
          originX + width <= mipWidth && originY + height <= mipHeight &&
          originZ + depthOrArrayLayers <= mipDepth;
        if (dataLen > maxTexChunk && blockBytes > 0 && bytesPerRow > 0 && validBounds &&
            Number.isInteger(usage) && (usage & 0x02) !== 0 && samples === 1 &&
            !fmtKey.startsWith('depth') && fmtKey !== 'stencil8' &&
            width > 0 && height > 0 && depthOrArrayLayers > 0 &&
            originX % blockW === 0 && originY % blockH === 0 &&
            width % blockW === 0 && height % blockH === 0 &&
            (depthOrArrayLayers === 1 || rowsPerImage > 0) &&
            bytesPerRow >= rowBytes && rowsPerSlice >= blockRows &&
            Number.isSafeInteger(requiredBytes) && requiredBytes <= dataLen) {
          chunked = true;
          const blocksPerWrite = Math.max(1, Math.floor(maxTexChunk / blockBytes));
          const sliceStride = rowsPerSlice * bytesPerRow;
          const sliceDataBytes = (blockRows - 1) * bytesPerRow + rowBytes;
          // Preserve batching for small array layers when each complete batch fits.
          if (depthOrArrayLayers > 1 && sliceDataBytes <= maxTexChunk) {
            const layersPerWrite = Math.max(1, Math.floor((maxTexChunk - sliceDataBytes) / sliceStride) + 1);
            for (let z = 0; z < depthOrArrayLayers; z += layersPerWrite) {
              const layers = Math.min(layersPerWrite, depthOrArrayLayers - z);
              const byteStart = z * sliceStride;
              const byteLength = (layers - 1) * sliceStride + sliceDataBytes;
              const raw = data.subarray(byteStart, byteStart + byteLength);
              origin.z = originZ + z;
              size.depthOrArrayLayers = layers;
              const layout = this._wtLayoutFullScratch;
              layout.bytesPerRow = bytesPerRow;
              layout.rowsPerImage = rowsPerSlice;
              this._writeTextureMaybeShared(host.device.queue, dst, raw, layout, size, isShared);
            }
          } else for (let z = 0; z < depthOrArrayLayers; ++z) {
            origin.z = originZ + z;
            size.depthOrArrayLayers = 1;
            for (let x = 0; x < blocksWide; x += blocksPerWrite) {
              const blocks = Math.min(blocksPerWrite, blocksWide - x);
              const writeRowBytes = blocks * blockBytes;
              const rowsPerWrite = Math.max(1, Math.floor((maxTexChunk - writeRowBytes) / bytesPerRow) + 1);
              origin.x = originX + x * blockW;
              size.width = Math.min(width - x * blockW, blocks * blockW);
              for (let y = 0; y < blockRows; y += rowsPerWrite) {
                const writeRows = Math.min(rowsPerWrite, blockRows - y);
                const byteStart = (z * rowsPerSlice + y) * bytesPerRow + x * blockBytes;
                const byteLength = (writeRows - 1) * bytesPerRow + writeRowBytes;
                const rawSlice = data.subarray(byteStart, byteStart + byteLength);
                origin.y = originY + y * blockH;
                size.height = Math.min(height - y * blockH, writeRows * blockH);
                const layout = writeRows === 1 ? this._wtLayoutOffsetOnlyScratch : this._wtLayoutBprScratch;
                if (writeRows !== 1) layout.bytesPerRow = bytesPerRow;
                this._writeTextureMaybeShared(host.device.queue, dst, rawSlice, layout, size, isShared);
              }
            }
          }
        }

        if (!chunked) {
          this._writeTextureMaybeShared(host.device.queue, dst, data, dataLayout, size, isShared);
        }
      } finally {
        dst.texture = null;
      }
    }

    /**
     * Resolve full texture geometry & metadata for ClearTexture (opcode 63).
     */
    resolveClearTextureInfo(host, textureId, extMeta = null) {
      const texture = host.textures.get(textureId);
      if (!texture || texture.destroyed === true) {
        return null;
      }
      const renderStateExt =
        typeof host._getRenderStateExtension === 'function' ? host._getRenderStateExtension() : null;
      const rsMeta =
        extMeta ||
        (renderStateExt &&
        renderStateExt.textureMeta &&
        typeof renderStateExt.textureMeta.get === 'function'
          ? renderStateExt.textureMeta.get(textureId) || null
          : null);
      const meta = host._textureMeta.get(textureId) || null;
      const desc = texture && typeof texture.desc === 'object' ? texture.desc : null;
      const descSize = desc && typeof desc.size === 'object' ? desc.size : null;

      const dimension =
        (typeof texture.dimension === 'string' && texture.dimension.length > 0 ? texture.dimension : null) ||
        (rsMeta && typeof rsMeta.dimension === 'string' && rsMeta.dimension.length > 0 ? rsMeta.dimension : null) ||
        (meta && typeof meta.dimension === 'string' && meta.dimension.length > 0 ? meta.dimension : null) ||
        (desc && typeof desc.dimension === 'string' && desc.dimension.length > 0 ? desc.dimension : null) ||
        '2d';
      const is1D = dimension === '1d';

      const width = Math.max(
        1,
        Math.floor(
          Number(
            (typeof texture.width === 'number' && texture.width > 0 ? texture.width : 0) ||
              (rsMeta && rsMeta.width > 0 ? rsMeta.width : 0) ||
              (meta && meta.width > 0 ? meta.width : 0) ||
              (descSize && descSize.width > 0 ? descSize.width : 0) ||
              (Array.isArray(descSize) && descSize[0] > 0 ? descSize[0] : 0) ||
              1
          )
        )
      );
      const height = is1D
        ? 1
        : Math.max(
            1,
            Math.floor(
              Number(
                (typeof texture.height === 'number' && texture.height > 0 ? texture.height : 0) ||
                  (rsMeta && rsMeta.height > 0 ? rsMeta.height : 0) ||
                  (meta && meta.height > 0 ? meta.height : 0) ||
                  (descSize && descSize.height > 0 ? descSize.height : 0) ||
                  (Array.isArray(descSize) && descSize[1] > 0 ? descSize[1] : 0) ||
                  1
              )
            )
          );
      const depthOrArrayLayers = is1D
        ? 1
        : Math.max(
            1,
            Math.floor(
              Number(
                (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
                  ? texture.depthOrArrayLayers
                  : 0) ||
                  (rsMeta && rsMeta.depthOrArrayLayers > 0 ? rsMeta.depthOrArrayLayers : 0) ||
                  (meta && meta.depthOrArrayLayers > 0 ? meta.depthOrArrayLayers : 0) ||
                  (descSize && descSize.depthOrArrayLayers > 0 ? descSize.depthOrArrayLayers : 0) ||
                  (Array.isArray(descSize) && descSize[2] > 0 ? descSize[2] : 0) ||
                  1
              )
            )
          );
      const mipLevelCount = is1D
        ? 1
        : Math.max(
            1,
            Math.floor(
              Number(
                (typeof texture.mipLevelCount === 'number' && texture.mipLevelCount > 0
                  ? texture.mipLevelCount
                  : 0) ||
                  (rsMeta && rsMeta.mipLevelCount > 0 ? rsMeta.mipLevelCount : 0) ||
                  (meta && meta.mipLevelCount > 0 ? meta.mipLevelCount : 0) ||
                  (desc && desc.mipLevelCount > 0 ? desc.mipLevelCount : 0) ||
                  1
              )
            )
          );
      const sampleCount = Math.max(
        1,
        Math.floor(
          Number(
            (typeof texture.sampleCount === 'number' && texture.sampleCount > 0
              ? texture.sampleCount
              : 0) ||
              (rsMeta && rsMeta.sampleCount > 0 ? rsMeta.sampleCount : 0) ||
              (meta && meta.sampleCount > 0 ? meta.sampleCount : 0) ||
              (desc && desc.sampleCount > 0 ? desc.sampleCount : 0) ||
              1
          )
        )
      );
      const rawFormat =
        (rsMeta && typeof rsMeta.format === 'string' && rsMeta.format.length > 0 ? rsMeta.format : null) ||
        (typeof texture.format === 'string' && texture.format.length > 0 ? texture.format : null) ||
        (meta && typeof meta.format === 'string' && meta.format.length > 0 ? meta.format : null) ||
        (desc && typeof desc.format === 'string' && desc.format.length > 0 ? desc.format : null) ||
        'rgba8unorm';
      const format = rawFormat.trim().toLowerCase();
      const usage =
        typeof texture.usage === 'number'
          ? texture.usage
          : rsMeta && typeof rsMeta.usage === 'number'
            ? rsMeta.usage
            : meta && typeof meta.usage === 'number'
              ? meta.usage
              : desc && typeof desc.usage === 'number'
                ? desc.usage
                : 0;

      return {
        texture,
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        sampleCount,
        format,
        dimension,
        usage,
      };
    }

    /**
     * Encode a single `PendingTextureClear` (from `TextureClearTracker`) onto `encoder` (or
     * `host._ensurePendingEncoder()` when `encoder` is null), falling back to `queue.writeTexture`
     * when `copyBufferToTexture` is unavailable.
     */
    _encodePendingClearEntry(host, encoder, textureId, pending) {
      if (!pending || !host || !host.textures) {
        return 0;
      }
      const liveTex = host.textures.get(textureId);
      const texture =
        liveTex && liveTex.destroyed !== true
          ? liveTex
          : pending.info && pending.info.texture && pending.info.texture.destroyed !== true
            ? pending.info.texture
            : null;
      if (!texture) {
        return 0;
      }
      const plan = pending.planZeroCopies(CLEAR_TEXTURE_ZERO_BUFFER_BYTES);
      if (!plan || plan.copies.length === 0) {
        return 0;
      }

      const retireFn =
        typeof host._retireOrDestroyGpuResource === 'function'
          ? host._retireOrDestroyGpuResource
          : null;
      const retireCtx = retireFn !== null ? host : null;

      let targetEncoder = encoder;
      if (
        !targetEncoder &&
        host.device &&
        typeof host.device.createBuffer === 'function' &&
        typeof host._ensurePendingEncoder === 'function'
      ) {
        targetEncoder = host._ensurePendingEncoder();
      }

      if (
        targetEncoder &&
        typeof targetEncoder.copyBufferToTexture === 'function' &&
        host.device &&
        typeof host.device.createBuffer === 'function'
      ) {
        try {
          const zeroBuffer = this.acquireClearZeroBuffer(
            host.device,
            plan.maxRequiredBytes,
            plan.widestRow,
            retireFn,
            retireCtx
          );
          if (zeroBuffer) {
            for (let i = 0; i < plan.copies.length; i += 1) {
              const c = plan.copies[i];
              targetEncoder.copyBufferToTexture(
                {
                  buffer: zeroBuffer,
                  offset: 0,
                  bytesPerRow: c.bytesPerRow,
                  rowsPerImage: c.rowsPerImage,
                },
                {
                  texture,
                  mipLevel: c.mip,
                  origin: { x: 0, y: c.y, z: c.z },
                  aspect: 'all',
                },
                {
                  width: c.width,
                  height: c.height,
                  depthOrArrayLayers: c.depth,
                }
              );
            }
            if (targetEncoder === host._pendingEncoder) {
              host._hasPendingUploadCommands = true;
              host._hasPendingBatchedCopyOrClear = true;
              this.recordPendingEncoderCopyOrClearTexture(targetEncoder, texture);
            }
            host._clearTextureStats.copyClears += 1;
            host._clearTextureStats.batchedClears = (host._clearTextureStats.batchedClears || 0) + 1;
            host._clearTextureStats.copies += plan.copies.length;
            return plan.copies.length;
          }
        } catch (err) {
          if (!host.device.queue || typeof host.device.queue.writeTexture !== 'function') {
            host._clearTextureStats.invalid += 1;
            if (typeof host._recordOpValidationError === 'function') {
              host._recordOpValidationError(
                'ClearTexture',
                `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`
              );
            }
            return 0;
          }
        }
      }

      if (host.device && host.device.queue && typeof host.device.queue.writeTexture === 'function') {
        try {
          const zeroScratch = this.acquireClearZeroScratch(plan.maxRequiredBytes, plan.widestRow);
          for (let i = 0; i < plan.copies.length; i += 1) {
            const c = plan.copies[i];
            const data = this._getClearZeroScratchView(zeroScratch, c.copyBytes);
            host.device.queue.writeTexture(
              {
                texture,
                mipLevel: c.mip,
                origin: { x: 0, y: c.y, z: c.z },
                aspect: 'all',
              },
              data,
              {
                offset: 0,
                bytesPerRow: c.bytesPerRow,
                rowsPerImage: c.rowsPerImage,
              },
              {
                width: c.width,
                height: c.height,
                depthOrArrayLayers: c.depth,
              }
            );
          }
          host._clearTextureStats.writeTextureClears += 1;
          host._clearTextureStats.copies += plan.copies.length;
          return plan.copies.length;
        } catch (err) {
          host._clearTextureStats.invalid += 1;
          if (typeof host._recordOpValidationError === 'function') {
            host._recordOpValidationError(
              'ClearTexture',
              `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`
            );
          }
          return 0;
        }
      }

      return 0;
    }

    /**
     * Drain deferred pending clears from `host._textureClearTracker` and encode them onto
     * `encoder` (or `host._ensurePendingEncoder()` when `encoder` is null).
     * When `onlyIds` (a single numeric ID or array of IDs) is supplied, drains only those IDs.
     */
    encodePendingTextureClearsOnEncoder(host, encoder = null, onlyIds = null) {
      const tracker = host && host._textureClearTracker;
      if (!tracker || tracker.pendingCount === 0) {
        return 0;
      }
      let encodedCount = 0;
      if (typeof onlyIds === 'number') {
        const pending = tracker.takePendingClear(onlyIds);
        if (pending && this._encodePendingClearEntry(host, encoder, onlyIds, pending) > 0) {
          encodedCount += 1;
        }
        return encodedCount;
      }
      if (Array.isArray(onlyIds)) {
        for (let i = 0; i < onlyIds.length; i += 1) {
          const id = onlyIds[i];
          const pending = tracker.takePendingClear(id);
          if (pending && this._encodePendingClearEntry(host, encoder, id, pending) > 0) {
            encodedCount += 1;
          }
        }
        return encodedCount;
      }
      tracker.drainPendingClears((textureId, pending) => {
        if (this._encodePendingClearEntry(host, encoder, textureId, pending) > 0) {
          encodedCount += 1;
        }
      });
      return encodedCount;
    }

    /**
     * Encode an immediate render-pass or copyBufferToTexture clear onto an existing `encoder`.
     * Used both for `_pendingEncoder` batching and for queued pass-command clears.
     */
    _encodeClearOnEncoder(host, encoder, textureId, info, canRenderPassClear, plan) {
      const { texture, depthOrArrayLayers, mipLevelCount } = info;
      if (canRenderPassClear && encoder && typeof encoder.beginRenderPass === 'function') {
        for (let mip = 0; mip < mipLevelCount; mip += 1) {
          for (let layer = 0; layer < depthOrArrayLayers; layer += 1) {
            const view = texture.createView({
              dimension: '2d',
              baseMipLevel: mip,
              mipLevelCount: 1,
              baseArrayLayer: layer,
              arrayLayerCount: 1,
            });
            const pass = encoder.beginRenderPass({
              colorAttachments: [
                {
                  view,
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: CLEAR_TEXTURE_ZERO_COLOR,
                },
              ],
            });
            pass.end();
          }
        }
        return { mode: 'renderPass', count: mipLevelCount * depthOrArrayLayers };
      }

      if (
        plan &&
        plan.copies.length > 0 &&
        encoder &&
        typeof encoder.copyBufferToTexture === 'function' &&
        host.device &&
        typeof host.device.createBuffer === 'function'
      ) {
        const retireFn =
          typeof host._retireOrDestroyGpuResource === 'function'
            ? host._retireOrDestroyGpuResource
            : null;
        const retireCtx = retireFn !== null ? host : null;
        const zeroBuffer = this.acquireClearZeroBuffer(
          host.device,
          plan.maxRequiredBytes,
          plan.widestRow,
          retireFn,
          retireCtx
        );
        if (zeroBuffer) {
          for (let i = 0; i < plan.copies.length; i += 1) {
            const c = plan.copies[i];
            encoder.copyBufferToTexture(
              {
                buffer: zeroBuffer,
                offset: 0,
                bytesPerRow: c.bytesPerRow,
                rowsPerImage: c.rowsPerImage,
              },
              {
                texture,
                mipLevel: c.mip,
                origin: { x: 0, y: c.y, z: c.z },
                aspect: 'all',
              },
              {
                width: c.width,
                height: c.height,
                depthOrArrayLayers: c.depth,
              }
            );
          }
          return { mode: 'copyBufferToTexture', count: plan.copies.length };
        }
      }
      return null;
    }

    _flushIfTextureHasPendingUpload(host, texture) {
      if (!host._pendingEncoder || !host._hasPendingUploadCommands) {
        return;
      }
      const hasPendingThisTex =
        this.hasPendingEncoderUploadOrDetile(host._pendingEncoder, texture) ||
        Boolean(
          host._resourceOps &&
            typeof host._resourceOps.hasPendingEncoderUploadOrDetile === 'function' &&
            host._resourceOps.hasPendingEncoderUploadOrDetile(host, host._pendingEncoder, texture)
        );
      if (hasPendingThisTex && typeof host._flushPendingUploads === 'function') {
        host._flushPendingUploads(false);
      }
    }

    /**
     * Execute ClearTexture (opcode 63): zero every mip level and layer/slice of `textureId`
     * via render-pass clear, zero-buffer `copyBufferToTexture`, or zero-scratch `writeTexture`.
     *
     * #2530 + clear_model.h parity:
     * - Skips clean (freshly created / already zero-cleared) non-RT/non-storage textures completely.
     * - Defers COPY_DST clears when `_passCommands.length === 0` so a full-subresource WriteTexture
     *   elides the pending clear, and batches remaining clears onto `_pendingEncoder` (or into
     *   `_passCommands` when pass commands are already queued) instead of submitting a standalone
     *   CommandEncoder per texture.
     */
    clearTextureById(host, textureId, extMeta = null) {
      const info = this.resolveClearTextureInfo(host, textureId, extMeta);
      if (!info) {
        host._clearTextureStats.missing += 1;
        return { status: 'missing' };
      }
      const {
        texture,
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        sampleCount,
        format,
        dimension,
        usage,
      } = info;

      if (CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS.has(format)) {
        host._clearTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `ClearTexture ${textureId}: depth/stencil format '${format}' is not supported`,
        };
      }
      if (sampleCount > 1) {
        host._clearTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `ClearTexture ${textureId}: multisampled texture (sampleCount=${sampleCount}) is not supported`,
        };
      }

      const bcBlockBytes = TEXTURE_BLOCK_FORMAT_BYTES[format] || 0;
      const isCompressed = bcBlockBytes > 0;
      const blockW = isCompressed ? 4 : 1;
      const blockH = isCompressed ? 4 : 1;
      const blockBytes = isCompressed ? bcBlockBytes : TEXTURE_FORMAT_BPP[format] || 0;
      if (blockBytes <= 0) {
        host._clearTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `ClearTexture ${textureId}: unsupported texture format '${format}'`,
        };
      }

      const hasRenderAttachment = (usage & TEXTURE_USAGE_FALLBACK.RENDER_ATTACHMENT) !== 0;
      const hasCopyDst = (usage & TEXTURE_USAGE_FALLBACK.COPY_DST) !== 0;
      const canRenderPassClear =
        hasRenderAttachment &&
        !isCompressed &&
        dimension === '2d' &&
        !CLEAR_TEXTURE_NON_RENDERABLE_FORMATS.has(format) &&
        typeof texture.createView === 'function' &&
        host.device &&
        typeof host.device.createCommandEncoder === 'function' &&
        host.device.queue &&
        typeof host.device.queue.submit === 'function';

      if (!canRenderPassClear && !hasCopyDst) {
        host._clearTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `ClearTexture ${textureId}: not a single-sample color COPY_DST or RENDER_ATTACHMENT texture`,
        };
      }

      const tracker = host._textureClearTracker || null;
      const hasPassCommands = Array.isArray(host._passCommands) && host._passCommands.length > 0;
      const canBatchOnPendingEncoder = typeof host._ensurePendingEncoder === 'function';
      const clearGeom = {
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        dimension,
        usage,
        blockW,
        blockH,
        blockBytes,
        info,
      };

      // Non-render-pass COPY_DST path with TextureClearTracker & no open pass commands:
      // skip clean textures immediately, or record as deferred pending clear so full-subresource
      // WriteTexture packets elide it and remaining clears batch onto _pendingEncoder.
      if (
        !canRenderPassClear &&
        !hasPassCommands &&
        canBatchOnPendingEncoder &&
        tracker &&
        typeof tracker.scheduleClear === 'function' &&
        host.device &&
        host.device.queue &&
        (typeof host.device.createBuffer === 'function' ||
          typeof host.device.queue.writeTexture === 'function')
      ) {
        const scheduled = tracker.scheduleClear(textureId, clearGeom);
        if (scheduled.skipped) {
          host._clearTextureStats.skippedClean = (host._clearTextureStats.skippedClean || 0) + 1;
          host._clearTextureStats.bytesSkipped =
            (host._clearTextureStats.bytesSkipped || 0) + (scheduled.bytesSkipped || 0);
          return {
            status: 'cleared',
            mode: 'skippedClean',
            skippedClean: true,
            copies: 0,
          };
        }
        // Flush any earlier staged upload/detile to THIS texture BEFORE the deferred clear lands
        // (preserving exact WriteTexture -> ClearTexture ordering).
        // Temporarily hold pending clear out of flushPendingUploads so flush submits ONLY prior work.
        if (host._pendingEncoder && host._hasPendingUploadCommands) {
          const hasPendingThisTex =
            this.hasPendingEncoderUploadOrDetile(host._pendingEncoder, texture) ||
            Boolean(
              host._resourceOps &&
                typeof host._resourceOps.hasPendingEncoderUploadOrDetile === 'function' &&
                host._resourceOps.hasPendingEncoderUploadOrDetile(host, host._pendingEncoder, texture)
            );
          if (hasPendingThisTex && typeof host._flushPendingUploads === 'function') {
            const savedPending = tracker.takePendingClear(textureId);
            host._flushPendingUploads(false);
            if (savedPending && tracker._pendingClears) {
              tracker._pendingClears.set(textureId, savedPending);
            }
          }
        }
        host._clearTextureStats.cleared += 1;
        host._clearTextureStats.deferredClears = (host._clearTextureStats.deferredClears || 0) + 1;
        return {
          status: 'cleared',
          mode: 'deferred',
          deferred: true,
        };
      }

      // Evaluate clean-skip for render-pass / queued-pass / direct clear paths.
      if (tracker && typeof tracker.evaluateClear === 'function') {
        const evalRes = tracker.evaluateClear(textureId, clearGeom);
        if (evalRes.skipped) {
          host._clearTextureStats.skippedClean = (host._clearTextureStats.skippedClean || 0) + 1;
          host._clearTextureStats.bytesSkipped =
            (host._clearTextureStats.bytesSkipped || 0) + (evalRes.bytesSkipped || 0);
          return {
            status: 'cleared',
            mode: 'skippedClean',
            skippedClean: true,
            copies: 0,
          };
        }
        if (typeof tracker.takePendingClear === 'function') {
          tracker.takePendingClear(textureId);
        }
      }

      this._flushIfTextureHasPendingUpload(host, texture);

      // If pass commands are already queued in this frame, enqueue the clear into `_passCommands`
      // in exact stream order (ending any active render/compute pass before clearing).
      if (hasPassCommands) {
        const plan = canRenderPassClear
          ? null
          : planClearTextureCopies(
              {
                width,
                height,
                depthOrArrayLayers,
                mipLevelCount,
                dimension,
                blockW,
                blockH,
                blockBytes,
              },
              CLEAR_TEXTURE_ZERO_BUFFER_BYTES
            );
        if (!canRenderPassClear && plan && plan.copies.length === 0) {
          host._clearTextureStats.cleared += 1;
          return { status: 'cleared', mode: 'noop', copies: 0 };
        }
        if (
          host._resourceOps &&
          typeof host._resourceOps.recordQueuedCopyTexture === 'function'
        ) {
          host._resourceOps.recordQueuedCopyTexture(texture);
        }
        const stagingSelf = this;
        host._passCommands.push({
          type: 'clearTexture',
          textureId,
          _wgpuMeta: { kind: 'ClearTexture' },
          run: (pc) => {
            if (pc && typeof pc.endPass === 'function') {
              pc.endPass();
            }
            const enc = pc ? pc.encoder : null;
            try {
              const res = stagingSelf._encodeClearOnEncoder(
                host,
                enc,
                textureId,
                info,
                canRenderPassClear,
                plan
              );
              if (!res && hasCopyDst && plan && plan.copies.length > 0 && host.device && host.device.queue && typeof host.device.queue.writeTexture === 'function') {
                const zeroScratch = stagingSelf.acquireClearZeroScratch(plan.maxRequiredBytes, plan.widestRow);
                for (let i = 0; i < plan.copies.length; i += 1) {
                  const c = plan.copies[i];
                  const data = stagingSelf._getClearZeroScratchView(zeroScratch, c.copyBytes);
                  host.device.queue.writeTexture(
                    { texture, mipLevel: c.mip, origin: { x: 0, y: c.y, z: c.z }, aspect: 'all' },
                    data,
                    { offset: 0, bytesPerRow: c.bytesPerRow, rowsPerImage: c.rowsPerImage },
                    { width: c.width, height: c.height, depthOrArrayLayers: c.depth }
                  );
                }
              }
            } catch (err) {
              if (typeof host._recordOpValidationError === 'function') {
                host._recordOpValidationError(
                  'ClearTexture',
                  `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`
                );
              }
            }
          },
        });
        host._clearTextureStats.cleared += 1;
        host._clearTextureStats.batchedClears = (host._clearTextureStats.batchedClears || 0) + 1;
        if (canRenderPassClear) {
          host._clearTextureStats.renderPassClears += 1;
          host._clearTextureStats.copies += mipLevelCount * depthOrArrayLayers;
          return {
            status: 'cleared',
            mode: 'renderPass',
            queued: true,
            subresources: mipLevelCount * depthOrArrayLayers,
          };
        }
        host._clearTextureStats.copyClears += 1;
        host._clearTextureStats.copies += plan ? plan.copies.length : 0;
        return {
          status: 'cleared',
          mode: 'copyBufferToTexture',
          queued: true,
          copies: plan ? plan.copies.length : 0,
        };
      }

      if (canRenderPassClear) {
        try {
          if (canBatchOnPendingEncoder) {
            const encoder = host._ensurePendingEncoder();
            if (encoder && typeof encoder.beginRenderPass === 'function') {
              this._encodeClearOnEncoder(host, encoder, textureId, info, true, null);
              host._hasPendingUploadCommands = true;
              host._hasPendingBatchedCopyOrClear = true;
              this.recordPendingEncoderCopyOrClearTexture(encoder, texture);
              this._notePendingUploadOp(host);
              host._clearTextureStats.cleared += 1;
              host._clearTextureStats.renderPassClears += 1;
              host._clearTextureStats.batchedClears = (host._clearTextureStats.batchedClears || 0) + 1;
              host._clearTextureStats.copies += mipLevelCount * depthOrArrayLayers;
              return {
                status: 'cleared',
                mode: 'renderPass',
                batched: true,
                subresources: mipLevelCount * depthOrArrayLayers,
              };
            }
          }
          const encoder = host.device.createCommandEncoder();
          if (
            encoder &&
            typeof encoder.beginRenderPass === 'function' &&
            typeof encoder.finish === 'function'
          ) {
            this._encodeClearOnEncoder(host, encoder, textureId, info, true, null);
            host.device.queue.submit([encoder.finish()]);
            host._clearTextureStats.cleared += 1;
            host._clearTextureStats.renderPassClears += 1;
            host._clearTextureStats.copies += mipLevelCount * depthOrArrayLayers;
            return {
              status: 'cleared',
              mode: 'renderPass',
              subresources: mipLevelCount * depthOrArrayLayers,
            };
          }
        } catch (err) {
          if (!hasCopyDst) {
            host._clearTextureStats.invalid += 1;
            return {
              status: 'invalid',
              error: `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`,
            };
          }
        }
      }

      const plan = planClearTextureCopies(
        {
          width,
          height,
          depthOrArrayLayers,
          mipLevelCount,
          dimension,
          blockW,
          blockH,
          blockBytes,
        },
        CLEAR_TEXTURE_ZERO_BUFFER_BYTES
      );
      if (plan.copies.length === 0) {
        host._clearTextureStats.cleared += 1;
        return { status: 'cleared', mode: 'noop', copies: 0 };
      }

      const retireFn =
        typeof host._retireOrDestroyGpuResource === 'function'
          ? host._retireOrDestroyGpuResource
          : null;
      const retireCtx = retireFn !== null ? host : null;

      // Prefer GPU-side copyBufferToTexture from a reusable zero-initialized GPUBuffer (no CPU upload).
      if (
        host.device &&
        typeof host.device.createBuffer === 'function' &&
        typeof host.device.createCommandEncoder === 'function' &&
        host.device.queue &&
        typeof host.device.queue.submit === 'function'
      ) {
        if (canBatchOnPendingEncoder) {
          const encoder = host._ensurePendingEncoder();
          if (encoder && typeof encoder.copyBufferToTexture === 'function') {
            try {
              const res = this._encodeClearOnEncoder(host, encoder, textureId, info, false, plan);
              if (res) {
                host._hasPendingUploadCommands = true;
                host._hasPendingBatchedCopyOrClear = true;
                this.recordPendingEncoderCopyOrClearTexture(encoder, texture);
                this._notePendingUploadOp(host);
                host._clearTextureStats.cleared += 1;
                host._clearTextureStats.copyClears += 1;
                host._clearTextureStats.batchedClears = (host._clearTextureStats.batchedClears || 0) + 1;
                host._clearTextureStats.copies += plan.copies.length;
                return {
                  status: 'cleared',
                  mode: 'copyBufferToTexture',
                  batched: true,
                  copies: plan.copies.length,
                };
              }
            } catch (err) {
              if (!host.device.queue || typeof host.device.queue.writeTexture !== 'function') {
                host._clearTextureStats.invalid += 1;
                return {
                  status: 'invalid',
                  error: `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`,
                };
              }
            }
          }
        } else {
          let encoder = null;
          try {
            encoder = host.device.createCommandEncoder();
          } catch (_) {
            encoder = null;
          }
          if (
            encoder &&
            typeof encoder.copyBufferToTexture === 'function' &&
            typeof encoder.finish === 'function'
          ) {
            try {
              const zeroBuffer = this.acquireClearZeroBuffer(
                host.device,
                plan.maxRequiredBytes,
                plan.widestRow,
                retireFn,
                retireCtx
              );
              if (zeroBuffer) {
                for (let i = 0; i < plan.copies.length; i += 1) {
                  const c = plan.copies[i];
                  encoder.copyBufferToTexture(
                    {
                      buffer: zeroBuffer,
                      offset: 0,
                      bytesPerRow: c.bytesPerRow,
                      rowsPerImage: c.rowsPerImage,
                    },
                    {
                      texture,
                      mipLevel: c.mip,
                      origin: { x: 0, y: c.y, z: c.z },
                      aspect: 'all',
                    },
                    {
                      width: c.width,
                      height: c.height,
                      depthOrArrayLayers: c.depth,
                    }
                  );
                }
                host.device.queue.submit([encoder.finish()]);
                host._clearTextureStats.cleared += 1;
                host._clearTextureStats.copyClears += 1;
                host._clearTextureStats.copies += plan.copies.length;
                return { status: 'cleared', mode: 'copyBufferToTexture', copies: plan.copies.length };
              }
            } catch (err) {
              if (!host.device.queue || typeof host.device.queue.writeTexture !== 'function') {
                host._clearTextureStats.invalid += 1;
                return {
                  status: 'invalid',
                  error: `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`,
                };
              }
            }
          }
        }
      }

      // Fallback when copyBufferToTexture is unavailable: writeTexture with a bounded reusable zero Uint8Array.
      if (host.device && host.device.queue && typeof host.device.queue.writeTexture === 'function') {
        try {
          const zeroScratch = this.acquireClearZeroScratch(plan.maxRequiredBytes, plan.widestRow);
          for (let i = 0; i < plan.copies.length; i += 1) {
            const c = plan.copies[i];
            const data = this._getClearZeroScratchView(zeroScratch, c.copyBytes);
            host.device.queue.writeTexture(
              {
                texture,
                mipLevel: c.mip,
                origin: { x: 0, y: c.y, z: c.z },
                aspect: 'all',
              },
              data,
              {
                offset: 0,
                bytesPerRow: c.bytesPerRow,
                rowsPerImage: c.rowsPerImage,
              },
              {
                width: c.width,
                height: c.height,
                depthOrArrayLayers: c.depth,
              }
            );
          }
          host._clearTextureStats.cleared += 1;
          host._clearTextureStats.writeTextureClears += 1;
          host._clearTextureStats.copies += plan.copies.length;
          return { status: 'cleared', mode: 'writeTexture', copies: plan.copies.length };
        } catch (err) {
          host._clearTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: `ClearTexture ${textureId}: ${String(err && err.message ? err.message : err)}`,
          };
        }
      }

      host._clearTextureStats.invalid += 1;
      return {
        status: 'invalid',
        error: `ClearTexture ${textureId}: device lacks copyBufferToTexture and queue.writeTexture`,
      };
    }

    getStats() {
      let pendingDestroyOnReleaseSlabs = 0;
      for (const slab of this._activeSlabs) {
        if (slab && slab.destroyOnRelease === true) {
          pendingDestroyOnReleaseSlabs += 1;
        }
      }
      return {
        destroyed: this._destroyed,
        memoryProfile: this._memoryProfile,
        pressureLevel: this._pressureLevel,
        maxPoolBytes: this._maxPoolBytes,
        effectiveMaxPoolBytes: this._effectiveMaxPoolBytes,
        maxIdleSlabs: this._maxIdleSlabs,
        idleShrinkFrames: this._idleShrinkFrames,
        currentFrame: this._currentFrame,
        idleSlabsReclaimed: this._idleSlabsReclaimed,
        maxWriteBufferChunkBytes: this._maxDirectWriteChunkBytes,
        maxDirectWriteChunkBytes: this._maxDirectWriteChunkBytes,
        maxDirectWriteTextureChunkBytes: this._maxDirectWriteTextureChunkBytes,
        idleSlabs: this._idleSlabs.length,
        activeSlabs: this._activeSlabs.size,
        pendingDestroyOnReleaseSlabs,
        idleBytes: this._idleBytes,
        activeBytes: this._activeBytes,
        totalBytes: this._idleBytes + this._activeBytes,
        peakBytes: this._peakBytes,
        acquireCount: this._acquireCount,
        hitCount: this._hitCount,
        missCount: this._missCount,
        releaseCount: this._releaseCount,
        evictionCount: this._evictionCount,
        trimCount: this._trimCount,
        slabsTrimmed: this._slabsTrimmed,
        bytesReclaimed: this._bytesReclaimed,
        reclaimedBytesTotal: this._reclaimedBytesTotal,
        writeBufferChunkCalls: this._writeBufferChunkCalls,
        chunkedWriteBufferUploads: this._chunkedWriteBufferUploads,
        directSharedWriteBufferCalls: this._directSharedWriteBufferCalls,
        sharedWriteBufferFallbackCount: this._sharedWriteBufferFallbackCount,
        directWriteScratchBytes: this._directWriteScratch ? this._directWriteScratch.byteLength : 0,
        clearZeroBufferBytes: this._clearZeroBufferBytes,
        clearZeroScratchBytes: this._clearZeroScratch ? this._clearZeroScratch.byteLength : 0,
        gpuDetileSrcBufferBytes: this._gpuDetileSrcBufferBytes,
        trimmableBytes: this.getTrimmableBytes(),
        writeCoalescer: this._writeCoalescer ? this._writeCoalescer.getStats() : null,
      };
    }

    /**
     * Release all device-bound staging buffers and CPU upload scratch on device loss.
     * The pool remains usable after `setDevice(newDevice)`.
     */
    resetForDeviceLoss(safeDestroy = defaultSafeDestroy) {
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      for (let i = 0; i < this._idleSlabs.length; i += 1) {
        destroyFn(this._idleSlabs[i].buffer);
      }
      this._idleSlabs.length = 0;
      this._idleBytes = 0;
      for (const slab of this._activeSlabs) {
        slab.inUse = false;
        slab.destroyOnRelease = false;
        destroyFn(slab.buffer);
      }
      this._activeSlabs.clear();
      this._activeBytes = 0;

      if (this._clearZeroBuffer) {
        destroyFn(this._clearZeroBuffer);
        this._clearZeroBuffer = null;
        this._clearZeroBufferBytes = 0;
        this._lastClearZeroBufferUseFrame = -1;
      }
      this._clearClearZeroScratch();
      if (this._gpuDetileSrcBuffer) {
        destroyFn(this._gpuDetileSrcBuffer);
        this._gpuDetileSrcBuffer = null;
        this._gpuDetileSrcBufferBytes = 0;
        this._lastGpuDetileSrcBufferUseFrame = -1;
      }
      this._clearDirectWriteScratch();
      this._stageOutScratch.buffer = null;
      this._wtDstScratch.texture = null;
      this._sharedWriteBufferQueue = null;
      this._cachedWriteSrcBuf = null;
      this._cachedWriteSrcBytes = null;
      this._cachedWriteSrcIsShared = false;
      this._cachedRangeQueue = null;
      this._cachedQueueSupportsRange = false;
      this._sharedWriteBufferSupported = null;
      if (this._writeCoalescer) {
        if (!this._destroyed && typeof this._writeCoalescer.flushShadowsOnly === 'function') this._writeCoalescer.flushShadowsOnly();
        this._writeCoalescer.reset(true);
      }
      this._pendingEncoderTextureWrites = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._pendingEncoderCopyOrClearTextures = typeof WeakMap === 'function' ? new WeakMap() : null;
    }

    /**
     * Alias for `resetForDeviceLoss(safeDestroy)` for device-lost teardown.
     */
    reset(safeDestroy = defaultSafeDestroy) {
      this.resetForDeviceLoss(safeDestroy);
    }

    /**
     * Handle WebGPU device loss: safely destroy all device-bound buffers, release CPU scratch,
     * and drop the lost device reference so stale buffers can never be reused until `setDevice()`.
     */
    onDeviceLost(safeDestroy = defaultSafeDestroy) {
      this.resetForDeviceLoss(safeDestroy);
      this.device = null;
    }

    /**
     * Idempotently destroy all owned GPU staging buffers and CPU scratch allocations.
     */
    destroy(safeDestroy = defaultSafeDestroy) {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.resetForDeviceLoss(safeDestroy);
      this.device = null;
      this.backingPool = null;
    }
  }

  function createWgpuStagingPool(options) {
    return new WgpuStagingPool(options);
  }

  const exportedApi = Object.freeze({
    WgpuStagingPool,
    createWgpuStagingPool,
    WEBGPU_BUFFER_COPY_ALIGNMENT,
    WEBGPU_TEXTURE_ROW_ALIGNMENT,
    CLEAR_TEXTURE_ROW_ALIGN,
    CLEAR_TEXTURE_ZERO_BUFFER_MIN_BYTES,
    CLEAR_TEXTURE_ZERO_BUFFER_BYTES,
    CLEAR_TEXTURE_ZERO_SCRATCH_MAX_BYTES,
    CLEAR_TEXTURE_ZERO_COLOR,
    CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS,
    CLEAR_TEXTURE_NON_RENDERABLE_FORMATS,
    MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
    MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES,
    LOW_RAM_WRITE_BUFFER_CHUNK_BYTES,
    MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
    LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES,
    GPU_DETILE_SRC_BUFFER_GRANULARITY,
    DEFAULT_MAX_STAGING_POOL_BYTES,
    LOW_RAM_MAX_STAGING_POOL_BYTES,
    DEFAULT_MAX_IDLE_SLABS,
    DEFAULT_IDLE_SHRINK_FRAMES,
    PRESSURE_BUDGET_RATIOS,
    MEMORY_PROFILES,
    TEXTURE_FORMAT_BPP,
    TEXTURE_BLOCK_FORMAT_BYTES,
    alignUp,
    alignBufferSize,
    alignBytesPerRow,
    computeTextureUploadLayout,
    planBufferUploadChunks,
    planTextureUploadChunks,
    planClearTextureCopies,
    estimateTextureBytes,
    getTrimmableStagingBytes,
    trimIdleStagingPool,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuStagingPool = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
