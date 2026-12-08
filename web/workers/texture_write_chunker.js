// Bounded <= 4 MiB chunking engine for direct `queue.writeTexture` uploads (#2419).
// Splits oversized uploads (> maxChunkBytes, default 4 MiB matching Dawn's DynamicUploader
// ring and writeBuffer cap) into lossless whole-slice batches or block-aligned row strips
// (and column tiles when a single row exceeds maxChunkBytes), using a bounded reusable
// scratch buffer for SharedArrayBuffer sources without ever allocating full-image copies.
//
// Dual-compatible with classic Web Workers (`importScripts` -> `globalThis.PlayGta6TextureWriteChunker`)
// and Node.js CommonJS (`module.exports`). Zero top-level lexical declarations.

(function (globalScope) {
  'use strict';

  const DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MiB (Dawn DynamicUploader ring cap)
  const MIN_WRITE_TEXTURE_CHUNK_BYTES = 256;
  const GPU_TEXTURE_USAGE_COPY_DST = 0x02;
  const EMPTY_UINT8 = new Uint8Array(0);

  function isSharedBuffer(buffer) {
    return typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer;
  }

  function calcMipDimension(baseDim, mipLevel) {
    const dim = Number.isFinite(baseDim) ? Math.floor(baseDim) : 1;
    if (dim <= 1) return 1;
    const mip = Number.isFinite(mipLevel) ? Math.floor(mipLevel) : 0;
    if (mip <= 0) return dim;
    return mip >= 32 ? 1 : Math.max(1, Math.floor(dim / Math.pow(2, mip)));
  }

  function resolveEffectiveBytesPerRow(layoutBytesPerRow, blocksX, blockBytes) {
    if (layoutBytesPerRow === undefined) return blocksX * blockBytes;
    return Number.isInteger(layoutBytesPerRow) && layoutBytesPerRow > 0 ? layoutBytesPerRow : 0;
  }

  function createEmptyChunkPlan() {
    return {
      canChunk: false, bw: 1, bh: 1, blockBytes: 0, blocksX: 0, blocksY: 0,
      rowBytes: 0, effectiveBytesPerRow: 0, rpi: 0, required: 0, sliceStride: 0, sliceDataBytes: 0,
    };
  }

  function createEmptyChunkResult() {
    return {
      handled: false, chunkCount: 0, totalUploadedBytes: 0,
      fromSab: false, anyReusedScratch: false, chunked: false,
    };
  }

  function resolveTextureIntField(texture, texMeta, key, fallback) {
    if (texture && Number.isInteger(texture[key])) return texture[key];
    if (texMeta && Number.isInteger(texMeta[key])) return texMeta[key];
    const texDesc = texture && texture.desc;
    return texDesc && Number.isInteger(texDesc[key]) ? texDesc[key] : fallback;
  }

  function computeChunkPlanInfo(params, outPlan, fallbackChunkMax) {
    const plan = outPlan || createEmptyChunkPlan();
    plan.canChunk = false;
    if (!params || !params.hasSize || !params.blockInfo) return plan;

    const rawMax = params.chunkMax;
    const chunkMax = Number.isInteger(rawMax) && rawMax >= MIN_WRITE_TEXTURE_CHUNK_BYTES ? rawMax : fallbackChunkMax;
    const { effW, effH, effD, blockInfo, layoutRowsPerImage, layoutOffset } = params;
    if (!Number.isInteger(chunkMax) || chunkMax < MIN_WRITE_TEXTURE_CHUNK_BYTES || !(effW > 0) || !(effH > 0) || !(effD >= 1)) {
      return plan;
    }

    const { blockWidth: bw, blockHeight: bh, bytesPerBlock: blockBytes } = blockInfo;
    if (!(bw >= 1) || !(bh >= 1) || !(blockBytes >= 1)) return plan;

    const blocksX = Math.ceil(effW / bw);
    const blocksY = Math.ceil(effH / bh);
    const rowBytes = blocksX * blockBytes;
    const effectiveBytesPerRow = resolveEffectiveBytesPerRow(params.layoutBytesPerRow, blocksX, blockBytes);
    if (effectiveBytesPerRow < rowBytes) return plan;
    if (layoutRowsPerImage !== undefined && (!Number.isInteger(layoutRowsPerImage) || layoutRowsPerImage < blocksY)) return plan;
    if (effD > 1 && layoutRowsPerImage === undefined) return plan;
    if (!Number.isInteger(layoutOffset) || layoutOffset < 0) return plan;

    const rpi = Number.isInteger(layoutRowsPerImage) && layoutRowsPerImage > 0 ? layoutRowsPerImage : blocksY;
    const sliceStride = rpi * effectiveBytesPerRow;
    const sliceDataBytes = (blocksY - 1) * effectiveBytesPerRow + rowBytes;
    const required = (effD - 1) * sliceStride + sliceDataBytes;
    if (!Number.isSafeInteger(required) || required <= 0 || required > params.srcAvailBytes || required <= chunkMax) return plan;

    const { texture, texMeta, textureFormat, effMipLevel, effOx, effOy, effOz } = params;
    if (!texMeta) return plan;
    const usage = resolveTextureIntField(texture, texMeta, 'usage', undefined);
    if (!Number.isInteger(usage) || (usage & GPU_TEXTURE_USAGE_COPY_DST) === 0) return plan;
    if (resolveTextureIntField(texture, texMeta, 'sampleCount', 1) !== 1) return plan;
    if (typeof textureFormat !== 'string' || textureFormat.startsWith('depth') || textureFormat === 'stencil8') return plan;
    if (effMipLevel < 0 || effMipLevel >= texMeta.mipLevelCount || effOx < 0 || effOy < 0 || effOz < 0) return plan;
    if (effOx % bw !== 0 || effOy % bh !== 0) return plan;

    const logicalMipW = calcMipDimension(texMeta.width, effMipLevel);
    const logicalMipH = texMeta.dimension === '1d' ? 1 : calcMipDimension(texMeta.height, effMipLevel);
    const physicalWidth = Math.ceil(logicalMipW / bw) * bw;
    const physicalHeight = Math.ceil(logicalMipH / bh) * bh;
    const physicalDepth = texMeta.dimension === '3d'
      ? calcMipDimension(texMeta.depthOrArrayLayers, effMipLevel)
      : texMeta.depthOrArrayLayers;

    const widthValid =
      (effW % bw === 0 && effOx + effW <= physicalWidth) ||
      (effOx + effW === logicalMipW && effOx + blocksX * bw <= physicalWidth);
    const heightValid =
      (effH % bh === 0 && effOy + effH <= physicalHeight) ||
      (effOy + effH === logicalMipH && effOy + blocksY * bh <= physicalHeight);
    if (!widthValid || !heightValid || effOz + effD > physicalDepth) return plan;

    plan.canChunk = true;
    plan.bw = bw;
    plan.bh = bh;
    plan.blockBytes = blockBytes;
    plan.blocksX = blocksX;
    plan.blocksY = blocksY;
    plan.rowBytes = rowBytes;
    plan.effectiveBytesPerRow = effectiveBytesPerRow;
    plan.rpi = rpi;
    plan.required = required;
    plan.sliceStride = sliceStride;
    plan.sliceDataBytes = sliceDataBytes;
    return plan;
  }

  class TextureWriteChunker {
    constructor(options) {
      const opts = options && typeof options === 'object' ? options : {};
      const rawMax = opts.maxChunkBytes;
      this._maxChunkBytes =
        Number.isInteger(rawMax) && rawMax >= MIN_WRITE_TEXTURE_CHUNK_BYTES
          ? rawMax
          : DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES;
      this._scratchBuffer = null;
      this._scratchView = null;
      this._scratchViewLen = -1;

      this._reusableOrigin = { x: 0, y: 0, z: 0 };
      this._reusableCopyTexture = { texture: null, mipLevel: 0, origin: this._reusableOrigin, aspect: 'all' };
      this._reusableDataLayout = { offset: 0, bytesPerRow: undefined, rowsPerImage: undefined };
      this._reusableCopySize = { width: 1, height: 1, depthOrArrayLayers: 1 };
      this._reusablePrepared = { data: null, copiedFromSab: false, reusedScratch: false };
      this._reusablePlan = createEmptyChunkPlan();
      this._reusableResult = createEmptyChunkResult();
      this.stats = { chunkedWrites: 0, chunksDispatched: 0, bytesDispatched: 0, scratchAllocations: 0, scratchReuses: 0 };
    }

    get maxChunkBytes() {
      return this._maxChunkBytes;
    }

    _prepareOwnedChunkData(src, byteStart, byteLen, maxScratchBytes) {
      const out = this._reusablePrepared;
      const slice = byteStart === 0 && byteLen === src.byteLength ? src : src.subarray(byteStart, byteStart + byteLen);
      if (!isSharedBuffer(src.buffer)) {
        out.data = slice;
        out.copiedFromSab = false;
        out.reusedScratch = false;
        return out;
      }
      if (byteLen <= 0) {
        out.data = EMPTY_UINT8;
        out.copiedFromSab = true;
        out.reusedScratch = false;
        return out;
      }
      const cap = Math.max(MIN_WRITE_TEXTURE_CHUNK_BYTES, maxScratchBytes);
      let reused = false;
      if (this._scratchBuffer && this._scratchBuffer.byteLength >= byteLen) {
        reused = true;
        this.stats.scratchReuses += 1;
      } else {
        const grown = this._scratchBuffer ? this._scratchBuffer.byteLength * 2 : byteLen;
        const allocLen = Math.min(cap, Math.max(byteLen, grown));
        this._scratchBuffer = new Uint8Array(allocLen >= byteLen ? allocLen : byteLen);
        this._scratchView = null;
        this._scratchViewLen = -1;
        this.stats.scratchAllocations += 1;
      }
      if (this._scratchViewLen !== byteLen || !this._scratchView) {
        this._scratchView = byteLen === this._scratchBuffer.byteLength
          ? this._scratchBuffer
          : this._scratchBuffer.subarray(0, byteLen);
        this._scratchViewLen = byteLen;
      }
      this._scratchView.set(slice, 0);
      out.data = this._scratchView;
      out.copiedFromSab = true;
      out.reusedScratch = reused;
      return out;
    }

    _emitChunk(
      result, queue, src, byteStart, byteLen, chunkMax, texture, mipLevel, ox, oy, oz, aspect,
      bpr, rpi, width, height, depth, extPrepare, extDst, extLayout, extSize
    ) {
      const prepared = extPrepare
        ? extPrepare(src, byteStart, byteLen)
        : this._prepareOwnedChunkData(src, byteStart, byteLen, chunkMax);
      let dst;
      if (extDst) {
        dst = extDst(texture, mipLevel, ox, oy, oz, aspect);
      } else {
        this._reusableOrigin.x = ox;
        this._reusableOrigin.y = oy;
        this._reusableOrigin.z = oz;
        this._reusableCopyTexture.texture = texture;
        this._reusableCopyTexture.mipLevel = mipLevel;
        this._reusableCopyTexture.aspect = aspect;
        dst = this._reusableCopyTexture;
      }
      let layout;
      if (extLayout) {
        layout = extLayout(0, bpr, rpi);
      } else {
        this._reusableDataLayout.offset = 0;
        this._reusableDataLayout.bytesPerRow = bpr;
        this._reusableDataLayout.rowsPerImage = rpi;
        layout = this._reusableDataLayout;
      }
      let size;
      if (extSize) {
        size = extSize(width, height, depth);
      } else {
        this._reusableCopySize.width = width;
        this._reusableCopySize.height = height;
        this._reusableCopySize.depthOrArrayLayers = depth;
        size = this._reusableCopySize;
      }
      queue.writeTexture(dst, prepared.data, layout, size);
      result.totalUploadedBytes += prepared.data.byteLength;
      if (prepared.reusedScratch) result.anyReusedScratch = true;
      prepared.data = null;
      result.chunkCount += 1;
    }

    dispatch(queue, src, params, hooks, outResult) {
      const result = outResult || this._reusableResult;
      result.handled = false;
      result.chunkCount = 0;
      result.totalUploadedBytes = 0;
      result.fromSab = false;
      result.anyReusedScratch = false;
      result.chunked = false;
      if (!queue || typeof queue.writeTexture !== 'function' || !src || !params) return result;

      const chunkMax =
        Number.isInteger(params.chunkMax) && params.chunkMax >= MIN_WRITE_TEXTURE_CHUNK_BYTES
          ? params.chunkMax
          : this._maxChunkBytes;
      const plan = computeChunkPlanInfo(params, this._reusablePlan, chunkMax);
      if (!plan.canChunk) return result;

      const extPrepare = hooks && typeof hooks.prepareChunkData === 'function' ? hooks.prepareChunkData : null;
      const extDst = hooks && typeof hooks.fillCopyTexture === 'function' ? hooks.fillCopyTexture : null;
      const extLayout = hooks && typeof hooks.fillDataLayout === 'function' ? hooks.fillDataLayout : null;
      const extSize = hooks && typeof hooks.fillCopySize === 'function' ? hooks.fillCopySize : null;

      const { texture, effMipLevel, effOx, effOy, effOz, effW, effH, effD, layoutOffset } = params;
      const dstAspect = params.dstAspect || 'all';
      const { bw, bh, blockBytes, blocksX, blocksY, effectiveBytesPerRow, rpi, sliceStride, sliceDataBytes } = plan;

      if (effD > 1 && sliceDataBytes <= chunkMax) {
        const slicesPerWrite = Math.max(1, Math.floor((chunkMax - sliceDataBytes) / sliceStride) + 1);
        for (let z = 0; z < effD; z += slicesPerWrite) {
          const slices = Math.min(slicesPerWrite, effD - z);
          const byteStart = layoutOffset + z * sliceStride;
          const byteLen = (slices - 1) * sliceStride + sliceDataBytes;
          const bpr = slices > 1 || blocksY > 1 ? effectiveBytesPerRow : undefined;
          this._emitChunk(
            result, queue, src, byteStart, byteLen, chunkMax,
            texture, effMipLevel, effOx, effOy, effOz + z, dstAspect,
            bpr, slices > 1 ? rpi : undefined, effW, effH, slices,
            extPrepare, extDst, extLayout, extSize
          );
        }
      } else {
        const blocksPerWrite = Math.max(1, Math.floor(chunkMax / blockBytes));
        for (let z = 0; z < effD; z += 1) {
          for (let x = 0; x < blocksX; x += blocksPerWrite) {
            const blocks = Math.min(blocksPerWrite, blocksX - x);
            const writeRowBytes = blocks * blockBytes;
            const rowsPerWrite = Math.max(1, Math.floor((chunkMax - writeRowBytes) / effectiveBytesPerRow) + 1);
            const copyW = Math.min(effW - x * bw, blocks * bw);
            for (let y = 0; y < blocksY; y += rowsPerWrite) {
              const rows = Math.min(rowsPerWrite, blocksY - y);
              const byteStart = layoutOffset + (z * rpi + y) * effectiveBytesPerRow + x * blockBytes;
              const byteLen = (rows - 1) * effectiveBytesPerRow + writeRowBytes;
              this._emitChunk(
                result, queue, src, byteStart, byteLen, chunkMax,
                texture, effMipLevel, effOx + x * bw, effOy + y * bh, effOz + z, dstAspect,
                rows > 1 ? effectiveBytesPerRow : undefined, undefined,
                copyW, Math.min(effH - y * bh, rows * bh), 1,
                extPrepare, extDst, extLayout, extSize
              );
            }
          }
        }
      }

      if (!extDst) this._reusableCopyTexture.texture = null;
      if (result.chunkCount > 1) this.stats.chunkedWrites += 1;
      this.stats.chunksDispatched += result.chunkCount;
      this.stats.bytesDispatched += result.totalUploadedBytes;

      result.handled = true;
      result.fromSab = isSharedBuffer(src.buffer);
      result.chunked = result.chunkCount > 1;
      return result;
    }

    trimScratch() {
      const freed = this._scratchBuffer ? this._scratchBuffer.byteLength : 0;
      this._scratchBuffer = null;
      this._scratchView = null;
      this._scratchViewLen = -1;
      return freed;
    }

    resetStats() {
      this.stats.chunkedWrites = this.stats.chunksDispatched = this.stats.bytesDispatched = 0;
      this.stats.scratchAllocations = this.stats.scratchReuses = 0;
    }

    getStats() {
      return { ...this.stats, maxChunkBytes: this._maxChunkBytes, scratchBufferBytes: this._scratchBuffer ? this._scratchBuffer.byteLength : 0 };
    }

    destroy() {
      this.trimScratch();
      this._reusableCopyTexture.texture = null;
      this._reusablePrepared.data = null;
    }
  }

  const exportedApi = {
    TextureWriteChunker, computeChunkPlanInfo, resolveEffectiveBytesPerRow,
    calcMipDimension, DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES, MIN_WRITE_TEXTURE_CHUNK_BYTES,
  };

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6TextureWriteChunker = exportedApi;
  else if (globalScope) globalScope.PlayGta6TextureWriteChunker = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
