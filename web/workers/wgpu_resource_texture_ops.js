'use strict';

// Buffer/texture creation, ordered/chunked GPU uploads, descriptor normalization,
// safe texture-view caching, external texture reconciliation, and ClearTexture
// extracted from web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceTextureOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourceTextureOps(TargetProto, deps) {
    const {
      BUFFER_USAGE,
      COMBINED_DEPTH_STENCIL_ASPECT_FORMATS,
      DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS,
      FROZEN_VIEW_DIM_DESCS,
      HIGH_LIVE_VRAM_PRESSURE_BYTES,
      HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES,
      MAX_CACHED_VIEWS_PER_TEXTURE,
      PROMOTABLE_SHADER_GEOMETRY_BUFFER_USAGE,
      PROMOTED_SHADER_BUFFER_USAGE,
      TEXTURE_DIMENSION_NAMES,
      TEXTURE_FORMAT_NAMES,
      TEXTURE_FORMAT_NAMES_V2,
      TEXTURE_SRGB_TO_LINEAR,
      TEXTURE_USAGE,
      isNeverStorageFormat,
      normalizeGuestBufferUsage,
      srgbStorageViewPolicy,
    } = deps;

    const _normOptsScratch = {
      processor: null,
      device: null,
      promote1DTo2D: true,
      isNeverStorageFormat,
    };

    function getSrgbPolicy() {
      return (
        srgbStorageViewPolicy || (root && root.PlayGta6SrgbStorageViewPolicy) || null
      );
    }

    let _cachedReusePoolMod = null;
    function getTextureReusePoolMod() {
      if (_cachedReusePoolMod) return _cachedReusePoolMod;
      let mod = (root && root.PlayGta6TextureReusePool) || (typeof globalThis !== 'undefined' && globalThis.PlayGta6TextureReusePool) || null;
      if (!mod && typeof importScripts === 'function') {
        try { importScripts('./texture_reuse_pool.js'); mod = (root && root.PlayGta6TextureReusePool) || (typeof globalThis !== 'undefined' && globalThis.PlayGta6TextureReusePool) || null; } catch (_) {}
      }
      if (!mod && typeof require === 'function') {
        try { mod = require('./texture_reuse_pool.js'); } catch (_) {}
      }
      if (mod) _cachedReusePoolMod = mod;
      return mod;
    }

    TargetProto._retireOrPoolDestroyedTexture = function _retireOrPoolDestroyedTexture(processor, id, existing, meta, byteSize) {
      const reuseMod = getTextureReusePoolMod();
      if (reuseMod && typeof reuseMod.tryReleaseForProcessor === 'function' && reuseMod.tryReleaseForProcessor(processor, id, existing, meta)) {
        return true;
      }
      let retiredTex = false;
      if (processor.resourceRegistry && typeof processor.resourceRegistry.retire === 'function') {
        retiredTex = Boolean(processor.resourceRegistry.retire('texture', id));
        processor.resourceRegistry.retire('textureView', id);
        if (processor.resourceRegistry._hasFenceDonePending && typeof processor.resourceRegistry.collectFenceDone === 'function') {
          processor.resourceRegistry.collectFenceDone();
        } else if (
          retiredTex &&
          typeof processor.resourceRegistry.collect === 'function' &&
          processor._liveTextureBytes + processor._liveBufferBytes >= HIGH_LIVE_VRAM_PRESSURE_BYTES &&
          processor.resourceRegistry._pendingRetireBytes >= HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES
        ) {
          processor.resourceRegistry.collect(false);
        }
      }
      if (!retiredTex) processor._retireOrDestroyGpuResource(existing, byteSize);
      return false;
    };

    function bumpEpochTracked(processor) {
      if (!processor || typeof processor !== 'object') {
        return 0;
      }
      const policy = getSrgbPolicy();
      if (policy && typeof policy.bumpResourceMutationEpochTracked === 'function') {
        return policy.bumpResourceMutationEpochTracked(processor);
      }
      if (processor._resourceMutationEpochTracked !== false) {
        processor._resourceMutationEpochTracked = true;
      }
      const next = ((processor._resourceMutationEpoch | 0) + 1) >>> 0;
      processor._resourceMutationEpoch = next;
      return next;
    }

    /**
     * Stage a `WriteTexture` into a temporary COPY_SRC GPUBuffer and enqueue `copyBufferToTexture`
     * onto `processor._passCommands` so it executes strictly AFTER an earlier queued `CopyTexture`
     * touching the same texture in stream order.
     */
    TargetProto.enqueueOrderedWriteTexture = function enqueueOrderedWriteTexture(processor, texture, rawData, params) {
      if (
        !processor ||
        !processor.device ||
        typeof processor.device.createBuffer !== 'function' ||
        !processor.device.queue ||
        typeof processor.device.queue.writeBuffer !== 'function' ||
        !Array.isArray(processor._passCommands) ||
        !texture ||
        !rawData ||
        !params
      ) {
        return false;
      }
      let src =
        rawData instanceof Uint8Array
          ? rawData
          : ArrayBuffer.isView(rawData)
            ? new Uint8Array(rawData.buffer, rawData.byteOffset, rawData.byteLength)
            : new Uint8Array(rawData);
      const width = Math.max(0, params.width | 0);
      const height = Math.max(0, params.height | 0);
      const depthOrArrayLayers = Math.max(1, params.depthOrArrayLayers | 0);
      if (width === 0 || height === 0 || src.byteLength === 0) {
        return false;
      }
      const mipLevel = Math.max(0, params.mipLevel | 0);
      const originX = Math.max(0, params.originX | 0);
      const originY = Math.max(0, params.originY | 0);
      const originZ = Math.max(0, params.originZ | 0);
      const aspect = params.aspect || 'all';

      const fmtKey =
        typeof params.format === 'string' && params.format.length > 0
          ? params.format.trim().toLowerCase()
          : texture && typeof texture.format === 'string'
            ? texture.format.trim().toLowerCase()
            : '';
      const isBlock = (this._textureBlockFormatBytes[fmtKey] || 0) > 0;
      const bw = isBlock ? 4 : 1;
      const bh = isBlock ? 4 : 1;
      const bpb = this._textureBlockFormatBytes[fmtKey] || this._textureFormatBpp[fmtKey] || 4;
      const blocksX = Math.ceil(width / bw);
      const blocksY = Math.ceil(height / bh);
      const tightRowBytes = blocksX * bpb;
      const srcBytesPerRow =
        typeof params.bytesPerRow === 'number' && params.bytesPerRow > 0
          ? params.bytesPerRow
          : tightRowBytes;
      const srcRowsPerImage =
        typeof params.rowsPerImage === 'number' && params.rowsPerImage > 0
          ? params.rowsPerImage
          : blocksY;
      const alignedBytesPerRow = Math.ceil(Math.max(1, tightRowBytes) / 256) * 256;
      const totalRows = blocksY * depthOrArrayLayers;
      const totalBytes = alignedBytesPerRow * totalRows;
      const bufSize = Math.ceil(Math.max(4, totalBytes) / 4) * 4;

      const srcOffsetBase = typeof params.offset === 'number' && params.offset > 0 ? params.offset : 0;
      const availBytes = Math.max(0, src.byteLength - srcOffsetBase);
      let stagedBytes;
      if (
        srcBytesPerRow === alignedBytesPerRow &&
        srcRowsPerImage === blocksY &&
        availBytes >= totalBytes &&
        !(typeof SharedArrayBuffer !== 'undefined' && src.buffer instanceof SharedArrayBuffer)
      ) {
        stagedBytes =
          srcOffsetBase === 0 && src.byteLength === totalBytes
            ? src
            : src.subarray(srcOffsetBase, srcOffsetBase + totalBytes);
      } else {
        stagedBytes = new Uint8Array(totalBytes);
        for (let z = 0; z < depthOrArrayLayers; z += 1) {
          for (let y = 0; y < blocksY; y += 1) {
            const srcRowOff = srcOffsetBase + (z * srcRowsPerImage + y) * srcBytesPerRow;
            const dstRowOff = (z * blocksY + y) * alignedBytesPerRow;
            const copyLen = Math.min(tightRowBytes, Math.max(0, src.byteLength - srcRowOff));
            if (copyLen > 0) {
              stagedBytes.set(src.subarray(srcRowOff, srcRowOff + copyLen), dstRowOff);
            }
          }
        }
      }

      const stagingBuffer = processor.device.createBuffer({
        label: 'playgta6-ordered-write-texture-staging',
        size: bufSize,
        usage: BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
      });
      this._writeBufferChunkedDirect(processor, stagingBuffer, 0, stagedBytes);
      // Drop CPU-side staging slice references immediately before enqueueing the pass command closure.
      stagedBytes = null;
      src = null;
      rawData = null;
      if (typeof processor._deferGpuDestroy === 'function') {
        processor._deferGpuDestroy(stagingBuffer, bufSize);
      }

      const copySrc = {
        buffer: stagingBuffer,
        offset: 0,
        bytesPerRow: alignedBytesPerRow,
        rowsPerImage: blocksY,
      };
      const copyDst = {
        texture,
        mipLevel,
        origin: { x: originX, y: originY, z: originZ },
        aspect,
      };
      const copySize = {
        width: isBlock ? blocksX * bw : width,
        height: isBlock ? blocksY * bh : height,
        depthOrArrayLayers,
      };
      processor._passCommands.push({
        type: 'copyBufferToTexture',
        _wgpuMeta: { kind: 'OrderedWriteTexture' },
        run: (pc) => {
          if (pc && typeof pc.endPass === 'function') {
            pc.endPass();
          }
          const ps = processor._presentState || null;
          const liveEncoder =
            (ps && ps.encoder) ||
            (pc && (!ps || !ps.lastFinishedEncoder || pc.encoder !== ps.lastFinishedEncoder)
              ? pc.encoder
              : null);
          if (
            texture &&
            texture.destroyed !== true &&
            stagingBuffer &&
            stagingBuffer.destroyed !== true &&
            liveEncoder &&
            typeof liveEncoder.copyBufferToTexture === 'function'
          ) {
            liveEncoder.copyBufferToTexture(copySrc, copyDst, copySize);
            if (processor._textureTwins) {
              if (typeof processor._textureTwins.markTextureObjectSubresourceWritten === 'function' && copyDst && Number.isInteger(copyDst.mipLevel)) {
                processor._textureTwins.markTextureObjectSubresourceWritten(texture, copyDst.mipLevel, copyDst.origin && Number.isInteger(copyDst.origin.z) ? copyDst.origin.z : 0, copySize && Number.isInteger(copySize.depthOrArrayLayers) ? copySize.depthOrArrayLayers : 1);
              } else if (typeof processor._textureTwins.markTextureObjectWritten === 'function') {
                processor._textureTwins.markTextureObjectWritten(texture);
              }
            }
          }
        },
      });
      return true;
    };

    TargetProto._getMaxDirectWriteChunkBytes = function _getMaxDirectWriteChunkBytes(processor) {
      const helper = processor && processor._stagingHelper;
      const raw =
        helper && typeof helper._maxDirectWriteChunkBytes === 'number'
          ? helper._maxDirectWriteChunkBytes
          : this._defaultMaxDirectWriteChunkBytes;
      if (!Number.isFinite(raw) || raw < 4) {
        return this._defaultMaxDirectWriteChunkBytes;
      }
      const floored = Math.floor(raw);
      const aligned = floored - (floored % 4);
      return aligned >= 4 ? aligned : 4;
    };

    TargetProto._getMaxDirectWriteTextureChunkBytes = function _getMaxDirectWriteTextureChunkBytes(processor) {
      const helper = processor && processor._stagingHelper;
      const raw =
        helper && typeof helper._maxDirectWriteTextureChunkBytes === 'number'
          ? helper._maxDirectWriteTextureChunkBytes
          : this._defaultMaxDirectWriteTextureChunkBytes;
      return Number.isFinite(raw) && raw >= 256
        ? Math.floor(raw)
        : this._defaultMaxDirectWriteTextureChunkBytes;
    };

    TargetProto._acquireBoundedScratch = function _acquireBoundedScratch(processor, requiredBytes, chunkMax) {
      if (requiredBytes <= 0 || requiredBytes > chunkMax) {
        return null;
      }
      if (processor && typeof processor._acquireDirectWriteScratch === 'function') {
        const s = processor._acquireDirectWriteScratch(requiredBytes);
        if (s && s.byteLength >= requiredBytes && s.byteLength <= chunkMax) {
          return s;
        }
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.acquireDirectWriteScratch === 'function') {
        const s = helper.acquireDirectWriteScratch(requiredBytes);
        if (s && s.byteLength >= requiredBytes && s.byteLength <= chunkMax) {
          return s;
        }
      }
      if (
        this._fallbackWriteScratch &&
        this._fallbackWriteScratch.byteLength >= requiredBytes &&
        this._fallbackWriteScratch.byteLength <= chunkMax
      ) {
        return this._fallbackWriteScratch;
      }
      const allocBytes =
        this._fallbackWriteScratch && this._fallbackWriteScratch.byteLength <= chunkMax
          ? Math.min(chunkMax, Math.max(requiredBytes, this._fallbackWriteScratch.byteLength * 2))
          : requiredBytes;
      this._fallbackWriteScratch = new Uint8Array(allocBytes);
      return this._fallbackWriteScratch;
    };

    /**
     * #2392: Bounded, 4-byte-aligned chunked `queue.writeBuffer` upload reusing a single
     * bounded scratch `Uint8Array` (<= chunkMax) with zero oversized temporary allocations.
     */
    TargetProto._writeBufferChunkedDirect = function _writeBufferChunkedDirect(processor, buffer, dstOffset, dataView) {
      const queue = processor && processor.device && processor.device.queue;
      if (
        !queue ||
        typeof queue.writeBuffer !== 'function' ||
        !buffer ||
        buffer.destroyed === true ||
        !dataView
      ) {
        return 0;
      }
      const dataLen = dataView.byteLength;
      if (dataLen === 0) {
        return 0;
      }
      const isShared =
        typeof SharedArrayBuffer !== 'undefined' && dataView.buffer instanceof SharedArrayBuffer;
      const chunkMax = this._getMaxDirectWriteChunkBytes(processor);
      let calls = 0;

      if (dataLen > chunkMax) {
        for (let off = 0; off < dataLen; off += chunkMax) {
          const rawLen = Math.min(chunkMax, dataLen - off);
          const rem = rawLen % 4;
          const alignedLen = rem === 0 ? rawLen : rawLen + (4 - rem);
          const srcSlice = dataView.subarray(off, off + rawLen);
          if (!isShared && rem === 0) {
            queue.writeBuffer(buffer, dstOffset + off, srcSlice);
          } else {
            const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
            const dst = scratch
              ? scratch.byteLength === alignedLen
                ? scratch
                : scratch.subarray(0, alignedLen)
              : new Uint8Array(alignedLen);
            dst.set(srcSlice, 0);
            if (rem !== 0) {
              dst.fill(0, rawLen, alignedLen);
            }
            queue.writeBuffer(buffer, dstOffset + off, dst);
          }
          calls += 1;
        }
        if (typeof processor._chunkedWriteBufferUploads === 'number') {
          processor._chunkedWriteBufferUploads += 1;
        }
        return calls;
      }

      const rem = dataLen % 4;
      if (!isShared && rem === 0) {
        queue.writeBuffer(buffer, dstOffset, dataView);
        return 1;
      }
      // #2153: Direct zero-copy SharedArrayBuffer queue.writeBuffer on modern WebGPU queues
      // with automatic one-time per-queue TypeError probe fallback to bounded reusable scratch.
      if (isShared && rem === 0) {
        if (queue !== this._sharedWriteBufferQueue) {
          this._sharedWriteBufferQueue = queue;
          this._sharedWriteBufferSupported = null;
        }
        if (this._sharedWriteBufferSupported !== false) {
          try {
            queue.writeBuffer(buffer, dstOffset, dataView);
            this._sharedWriteBufferSupported = true;
            this._directSharedWriteBufferCalls += 1;
            return 1;
          } catch (error) {
            if (!(error instanceof TypeError) && (!error || error.name !== 'TypeError')) {
              throw error;
            }
            this._sharedWriteBufferSupported = false;
            this._sharedWriteBufferFallbackCount += 1;
          }
        }
      }
      const alignedLen = rem === 0 ? dataLen : dataLen + (4 - rem);
      const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
      const dst = scratch
        ? scratch.byteLength === alignedLen
          ? scratch
          : scratch.subarray(0, alignedLen)
        : new Uint8Array(alignedLen);
      dst.set(dataView, 0);
      if (rem !== 0) {
        dst.fill(0, dataLen, alignedLen);
      }
      queue.writeBuffer(buffer, dstOffset, dst);
      return 1;
    };

    TargetProto.handleCreateBuffer = function handleCreateBuffer(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const usage = view.getUint32(payloadOffset + 4, true);
      let effectiveUsage = normalizeGuestBufferUsage(usage);
      const byteSize = Number(view.getBigUint64(payloadOffset + 8, true));
      const safeBytes = Number.isFinite(byteSize) && byteSize > 0 ? Math.trunc(byteSize) : 0;
      // Mirror Native Dawn #2227/#2226 and D3D12/Xbox Series aliasing (#2419, #663) when enabled
      // on the live browser worker: any non-mappable shader/geometry buffer (VERTEX, INDEX, UNIFORM,
      // STORAGE, INDIRECT) gains STORAGE | UNIFORM | COPY_SRC so vertex-pulling / skinning /
      // relocation / CBV shaders bind real buffers cleanly and undersized buffers can be zero-pad
      // copied instead of falling back to all-zero dummies (buffer_usage_mismatch).
      // normalizeGuestBufferUsage already covers the STORAGE case unconditionally.
      if (
        processor._promoteStorageBufferUniform === true &&
        (usage & (BUFFER_USAGE.MAP_READ | BUFFER_USAGE.MAP_WRITE)) === 0 &&
        (usage & PROMOTABLE_SHADER_GEOMETRY_BUFFER_USAGE) !== 0
      ) {
        effectiveUsage = (effectiveUsage | PROMOTED_SHADER_BUFFER_USAGE) >>> 0;
      }
      processor._destroyBufferIfPresent(id);
      const buffer = processor.device.createBuffer({
        size: byteSize,
        usage: effectiveUsage,
      });
      processor.buffers.set(id, buffer);
      processor._bufferMeta.set(id, {
        usage: effectiveUsage,
        requestedUsage: usage,
        byteSize: safeBytes,
      });
      processor._liveBufferBytes += safeBytes;
      if (processor._liveBufferBytes > processor._peakBufferBytes) {
        processor._peakBufferBytes = processor._liveBufferBytes;
      }
      if (processor._deferredResourceBytes !== null && buffer && typeof buffer === 'object') {
        processor._deferredResourceBytes.set(buffer, safeBytes);
      }
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('buffer', id, buffer, {
          byteSize: safeBytes,
          label: `buffer:${id}`,
        });
      }
      bumpEpochTracked(processor);
    };

    function queueSupportsWriteBufferRange(queue) {
      if (!queue || typeof queue.writeBuffer !== 'function') return false;
      if (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) return true;
      return queue._supportsWriteBufferRange === true || queue.writeBuffer.length >= 5;
    }

    TargetProto._getCachedWriteSrcBytes = function _getCachedWriteSrcBytes(srcBuffer) {
      if (this._cachedWriteSrcBuf === srcBuffer && this._cachedWriteSrcBytes !== null) {
        return this._cachedWriteSrcBytes;
      }
      const bytes = new Uint8Array(srcBuffer);
      this._cachedWriteSrcBuf = srcBuffer;
      this._cachedWriteSrcBytes = bytes;
      return bytes;
    };

    /**
     * Zero-alloc range upload for WriteBuffer when `queue.writeBuffer` supports the standard
     * 5-argument WebGPU signature `(buffer, bufferOffset, data, dataOffset, size)`.
     */
    TargetProto._writeBufferChunkedDirectRange = function _writeBufferChunkedDirectRange(
      processor,
      buffer,
      dstOffset,
      srcBuffer,
      srcByteOffset,
      dataLen
    ) {
      const queue = processor && processor.device && processor.device.queue;
      if (
        !queue ||
        typeof queue.writeBuffer !== 'function' ||
        !buffer ||
        buffer.destroyed === true ||
        dataLen <= 0
      ) {
        return 0;
      }
      if (!queueSupportsWriteBufferRange(queue)) {
        return this._writeBufferChunkedDirect(
          processor,
          buffer,
          dstOffset,
          new Uint8Array(srcBuffer, srcByteOffset, dataLen)
        );
      }
      const srcBytes = this._getCachedWriteSrcBytes(srcBuffer);
      const isShared =
        typeof SharedArrayBuffer !== 'undefined' && srcBuffer instanceof SharedArrayBuffer;
      const chunkMax = this._getMaxDirectWriteChunkBytes(processor);
      if (dataLen > chunkMax) {
        let calls = 0;
        for (let off = 0; off < dataLen; off += chunkMax) {
          const rawLen = Math.min(chunkMax, dataLen - off);
          const rem = rawLen & 3;
          const alignedLen = rem === 0 ? rawLen : rawLen + (4 - rem);
          if (!isShared && rem === 0) {
            queue.writeBuffer(buffer, dstOffset + off, srcBytes, srcByteOffset + off, rawLen);
          } else {
            const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
            const dst = scratch || new Uint8Array(alignedLen);
            if (rawLen <= 256) {
              const base = srcByteOffset + off;
              for (let i = 0; i < rawLen; i += 1) dst[i] = srcBytes[base + i];
            } else {
              dst.set(new Uint8Array(srcBuffer, srcByteOffset + off, rawLen), 0);
            }
            for (let i = rawLen; i < alignedLen; i += 1) dst[i] = 0;
            queue.writeBuffer(buffer, dstOffset + off, dst, 0, alignedLen);
          }
          calls += 1;
        }
        if (typeof processor._chunkedWriteBufferUploads === 'number') {
          processor._chunkedWriteBufferUploads += 1;
        }
        return calls;
      }

      const rem = dataLen & 3;
      if (!isShared && rem === 0) {
        queue.writeBuffer(buffer, dstOffset, srcBytes, srcByteOffset, dataLen);
        return 1;
      }
      if (isShared && rem === 0) {
        if (queue !== this._sharedWriteBufferQueue) {
          this._sharedWriteBufferQueue = queue;
          this._sharedWriteBufferSupported = null;
        }
        if (this._sharedWriteBufferSupported !== false) {
          try {
            queue.writeBuffer(buffer, dstOffset, srcBytes, srcByteOffset, dataLen);
            this._sharedWriteBufferSupported = true;
            this._directSharedWriteBufferCalls += 1;
            return 1;
          } catch (error) {
            if (!(error instanceof TypeError) && (!error || error.name !== 'TypeError')) {
              throw error;
            }
            this._sharedWriteBufferSupported = false;
            this._sharedWriteBufferFallbackCount += 1;
          }
        }
      }
      const alignedLen = rem === 0 ? dataLen : dataLen + (4 - rem);
      const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
      const dst = scratch || new Uint8Array(alignedLen);
      if (dataLen <= 256) {
        for (let i = 0; i < dataLen; i += 1) dst[i] = srcBytes[srcByteOffset + i];
      } else {
        dst.set(new Uint8Array(srcBuffer, srcByteOffset, dataLen), 0);
      }
      for (let i = dataLen; i < alignedLen; i += 1) dst[i] = 0;
      queue.writeBuffer(buffer, dstOffset, dst, 0, alignedLen);
      return 1;
    };

    TargetProto.handleWriteBuffer = function handleWriteBuffer(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const dstOffset = view.getUint32(payloadOffset + 4, true);
      const dataLen = view.getUint32(payloadOffset + 8, true);
      if (dataLen === 0 || 16 + dataLen > payloadBytes) return;

      const buffer = processor.buffers.get(id);
      if (!buffer || buffer.destroyed === true) return;

      const srcByteOffset = view.byteOffset + payloadOffset + 16;
      const helper = processor._stagingHelper;
      let data = null;
      if (helper && typeof helper.writeBufferRange === 'function') {
        helper.writeBufferRange(processor, buffer, dstOffset, view.buffer, srcByteOffset, dataLen);
      } else if (helper && typeof helper.writeBuffer === 'function') {
        data = new Uint8Array(view.buffer, srcByteOffset, dataLen);
        helper.writeBuffer(processor, buffer, dstOffset, data);
      } else {
        this._writeBufferChunkedDirectRange(processor, buffer, dstOffset, view.buffer, srcByteOffset, dataLen);
      }
      // Keep zero-padded CBV/storage twins live across per-frame WriteBuffer updates.
      const rsExt =
        processor.extension || processor.renderStateProcessor || processor._renderStatePackets || null;
      if (
        rsExt &&
        rsExt._paddedBuffersBySourceId &&
        rsExt._paddedBuffersBySourceId.size > 0 &&
        typeof rsExt.syncPaddedBuffersForWrite === 'function'
      ) {
        if (data === null) {
          data = new Uint8Array(view.buffer, srcByteOffset, dataLen);
        }
        rsExt.syncPaddedBuffersForWrite(id, dstOffset, data);
      }
    };

    TargetProto.normalizeTextureDescriptor = function normalizeTextureDescriptor(processor, descriptor) {
      if (!descriptor || typeof descriptor !== 'object') {
        return descriptor;
      }
      const policy = getSrgbPolicy();
      if (policy && typeof policy.normalizeTextureDescriptorWithSrgbPolicy === 'function') {
        _normOptsScratch.processor = processor || null;
        _normOptsScratch.device = processor && processor.device ? processor.device : null;
        _normOptsScratch.promote1DTo2D = !processor || processor._promote1DTo2D !== false;
        let normalized;
        try {
          normalized = policy.normalizeTextureDescriptorWithSrgbPolicy(descriptor, _normOptsScratch);
        } finally {
          _normOptsScratch.processor = null;
          _normOptsScratch.device = null;
        }
        return normalized ? normalized.descriptor : descriptor;
      }
      return descriptor;
    };

    TargetProto.createSafeTextureView = function createSafeTextureView(processor, texture, viewDescriptor = null, textureId = null) {
      if (!texture || typeof texture.createView !== 'function') {
        return null;
      }
      if (!viewDescriptor || typeof viewDescriptor !== 'object') {
        let perTex = processor._textureViewCache ? processor._textureViewCache.get(texture) : null;
        if (perTex) {
          const cachedDefault = perTex.get('__default__');
          if (cachedDefault !== undefined) {
            if (cachedDefault.destroyed !== true) {
              if (perTex.size > 1) {
                perTex.delete('__default__');
                perTex.set('__default__', cachedDefault);
              }
              processor._textureViewCacheHits += 1;
              return cachedDefault;
            }
            perTex.delete('__default__');
          }
        }
        processor._textureViewCacheMisses += 1;
        const defaultView = texture.createView();
        if (defaultView && typeof defaultView === 'object') {
          try {
            if (defaultView._wgpuOwnerTexture === undefined) {
              Object.defineProperty(defaultView, '_wgpuOwnerTexture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
            if (
              typeof texture.width === 'number' &&
              texture.width > 0 &&
              defaultView.texture === undefined
            ) {
              Object.defineProperty(defaultView, 'texture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
          } catch (_) {
            // Non-extensible / frozen mock view.
          }
        }
        if (defaultView && processor._textureViewCache) {
          if (!perTex) {
            perTex = new Map();
            processor._textureViewCache.set(texture, perTex);
          } else if (perTex.size >= MAX_CACHED_VIEWS_PER_TEXTURE) {
            const oldestKey = perTex.keys().next().value;
            if (oldestKey !== undefined) {
              perTex.delete(oldestKey);
            }
          }
          perTex.set('__default__', defaultView);
        }
        return defaultView;
      }

      const meta =
        (textureId !== null && textureId !== undefined && processor._textureMeta
          ? processor._textureMeta.get(textureId) || null
          : null) ||
        (processor._textureObjMeta ? processor._textureObjMeta.get(texture) || null : null);
      let rsMeta = null;
      if (textureId !== null && textureId !== undefined && typeof processor._getRenderStateExtension === 'function') {
        const renderStateExt = processor._getRenderStateExtension();
        if (
          renderStateExt &&
          renderStateExt.textureMeta &&
          typeof renderStateExt.textureMeta.get === 'function'
        ) {
          rsMeta = renderStateExt.textureMeta.get(textureId) || null;
        }
      }
      const texDesc = texture.desc && typeof texture.desc === 'object' ? texture.desc : null;
      const texDescSize = texDesc && typeof texDesc.size === 'object' ? texDesc.size : null;

      const texDim =
        (typeof texture.dimension === 'string' && texture.dimension) ||
        (texDesc && typeof texDesc.dimension === 'string' && texDesc.dimension) ||
        (rsMeta && typeof rsMeta.dimension === 'string' && rsMeta.dimension) ||
        (meta && typeof meta.dimension === 'string' && meta.dimension) ||
        null;
      const texFormat =
        (typeof texture.format === 'string' && texture.format) ||
        (rsMeta && typeof rsMeta.format === 'string' && rsMeta.format) ||
        (meta && typeof meta.format === 'string' && meta.format) ||
        (texDesc && typeof texDesc.format === 'string' && texDesc.format) ||
        null;
      const texLayers =
        (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
          ? Math.floor(texture.depthOrArrayLayers)
          : 0) ||
        (texDescSize && typeof texDescSize.depthOrArrayLayers === 'number' && texDescSize.depthOrArrayLayers > 0
          ? Math.floor(texDescSize.depthOrArrayLayers)
          : 0) ||
        (rsMeta && typeof rsMeta.depthOrArrayLayers === 'number' && rsMeta.depthOrArrayLayers > 0
          ? Math.floor(rsMeta.depthOrArrayLayers)
          : 0) ||
        (meta && typeof meta.depthOrArrayLayers === 'number' && meta.depthOrArrayLayers > 0
          ? Math.floor(meta.depthOrArrayLayers)
          : 0);
      const texMips =
        (typeof texture.mipLevelCount === 'number' && texture.mipLevelCount > 0
          ? Math.floor(texture.mipLevelCount)
          : 0) ||
        (texDesc && typeof texDesc.mipLevelCount === 'number' && texDesc.mipLevelCount > 0
          ? Math.floor(texDesc.mipLevelCount)
          : 0) ||
        (rsMeta && typeof rsMeta.mipLevelCount === 'number' && rsMeta.mipLevelCount > 0
          ? Math.floor(rsMeta.mipLevelCount)
          : 0) ||
        (meta && typeof meta.mipLevelCount === 'number' && meta.mipLevelCount > 0
          ? Math.floor(meta.mipLevelCount)
          : 0);

      let rewrittenFormat = null;
      let rewrittenUsage = undefined;
      let rewrittenDimension = null;
      let rewrittenAspect = null;
      let rewrittenBaseLayer = undefined;
      let rewrittenLayerCount = undefined;
      let dropLayerCount = false;
      let rewrittenMipCount = undefined;
      let srgbPolicyResult = null;

      const reqUsage = typeof viewDescriptor.usage === 'number' ? viewDescriptor.usage >>> 0 : 0;
      const viewRequestsStorage = (reqUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;

      // 1. Dimension & array-layer normalization across 1D, 2D/2D-array/cube/cube-array, and 3D.
      if (texDim === '1d') {
        if (viewDescriptor.dimension && viewDescriptor.dimension !== '1d') {
          rewrittenDimension = '1d';
        }
      } else if (texDim === '3d') {
        // WebGPU 3D textures: view dimension must be '3d', baseArrayLayer must be 0,
        // and arrayLayerCount must be omitted or 1 (never clamped to 3D depthOrArrayLayers).
        if (viewDescriptor.dimension && viewDescriptor.dimension !== '3d') {
          rewrittenDimension = '3d';
        }
        if (typeof viewDescriptor.baseArrayLayer === 'number' && viewDescriptor.baseArrayLayer !== 0) {
          rewrittenBaseLayer = 0;
        }
        if (viewDescriptor.arrayLayerCount !== undefined && viewDescriptor.arrayLayerCount !== 1) {
          dropLayerCount = true;
        }
      } else if (texDim === '2d') {
        let targetDim = viewDescriptor.dimension || null;
        if (viewRequestsStorage && (targetDim === 'cube' || targetDim === 'cube-array')) {
          targetDim = '2d-array';
          rewrittenDimension = '2d-array';
        }
        const baseLayer =
          typeof viewDescriptor.baseArrayLayer === 'number' && Number.isFinite(viewDescriptor.baseArrayLayer)
            ? Math.max(0, Math.floor(viewDescriptor.baseArrayLayer))
            : 0;
        const availLayers = texLayers > baseLayer ? texLayers - baseLayer : 0;
        const reqLayerCount =
          typeof viewDescriptor.arrayLayerCount === 'number' && Number.isFinite(viewDescriptor.arrayLayerCount)
            ? Math.floor(viewDescriptor.arrayLayerCount)
            : undefined;
        if (targetDim === '2d') {
          if (reqLayerCount !== undefined && reqLayerCount !== 1) {
            rewrittenLayerCount = 1;
          } else if (reqLayerCount === undefined && texLayers > 1) {
            rewrittenLayerCount = 1;
          }
        } else if (targetDim === 'cube') {
          if (availLayers >= 6 && (reqLayerCount === undefined || reqLayerCount !== 6)) {
            rewrittenLayerCount = 6;
          }
        } else if (targetDim === 'cube-array') {
          if (availLayers >= 6) {
            const want = reqLayerCount !== undefined ? Math.min(reqLayerCount, availLayers) : availLayers;
            const aligned = Math.floor(want / 6) * 6;
            if (aligned >= 6 && reqLayerCount !== undefined && aligned !== reqLayerCount) {
              rewrittenLayerCount = aligned;
            }
          }
        } else if (targetDim === '2d-array' && availLayers > 0 && reqLayerCount !== undefined && reqLayerCount > availLayers) {
          rewrittenLayerCount = availLayers;
        }
      }

      // 2. Storage texture views must target a single mip level (2D, 2D-array, and 3D).
      if (viewRequestsStorage) {
        if (
          (viewDescriptor.mipLevelCount === undefined && texMips > 1) ||
          (typeof viewDescriptor.mipLevelCount === 'number' && viewDescriptor.mipLevelCount > 1)
        ) {
          rewrittenMipCount = 1;
        }
      }

      // 3. sRGB view format policy for STORAGE_BINDING textures (Wave 3 / R5 Bug 2):
      //    Preserve *-srgb RTV/SRV views via GPUTextureViewDescriptor.usage excluding
      //    STORAGE_BINDING when supported, while keeping UAV storage views linear and
      //    falling back cleanly to linear if viewFormats omit *-srgb or device rejects it.
      const reqFormat = viewDescriptor.format;
      const srgbPolicyMod = getSrgbPolicy();
      if (typeof reqFormat === 'string' && reqFormat.endsWith('-srgb')) {
        if (srgbPolicyMod && typeof srgbPolicyMod.resolveSrgbStorageViewPolicy === 'function') {
          srgbPolicyResult = srgbPolicyMod.resolveSrgbStorageViewPolicy(
            processor && processor.device ? processor.device : null,
            texture,
            viewDescriptor,
            meta,
            rsMeta,
            texDesc,
            texFormat,
            viewRequestsStorage
          );
          if (srgbPolicyResult.rewrittenFormat !== null) {
            rewrittenFormat = srgbPolicyResult.rewrittenFormat;
          }
          if (srgbPolicyResult.rewrittenUsage !== undefined) {
            rewrittenUsage = srgbPolicyResult.rewrittenUsage;
          }
        } else {
          const linearSibling = Object.prototype.hasOwnProperty.call(TEXTURE_SRGB_TO_LINEAR, reqFormat)
            ? TEXTURE_SRGB_TO_LINEAR[reqFormat]
            : null;
          if (linearSibling) {
            rewrittenFormat = linearSibling;
          }
        }
      }

      // 4. Depth/stencil aspect view normalization (combined depth-stencil & single-aspect formats).
      if (texFormat && DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS.has(texFormat)) {
        const reqAspect = viewDescriptor.aspect || 'all';
        const combinedMap = Object.prototype.hasOwnProperty.call(
          COMBINED_DEPTH_STENCIL_ASPECT_FORMATS,
          texFormat
        )
          ? COMBINED_DEPTH_STENCIL_ASPECT_FORMATS[texFormat]
          : null;
        if (combinedMap) {
          if (reqAspect === 'depth-only') {
            if (typeof reqFormat === 'string' && reqFormat.length > 0 && reqFormat !== combinedMap['depth-only']) {
              rewrittenFormat = combinedMap['depth-only'];
            }
          } else if (reqAspect === 'stencil-only') {
            if (typeof reqFormat === 'string' && reqFormat.length > 0 && reqFormat !== 'stencil8') {
              rewrittenFormat = 'stencil8';
            }
          } else if (reqFormat === 'stencil8') {
            rewrittenAspect = 'stencil-only';
          } else if (reqFormat === combinedMap['depth-only']) {
            rewrittenAspect = 'depth-only';
          }
        } else if (texFormat === 'stencil8') {
          if (reqAspect === 'depth-only') {
            rewrittenAspect = 'stencil-only';
          }
        } else if (reqAspect === 'stencil-only') {
          rewrittenAspect = 'depth-only';
        }
      }

      const needsRewrite =
        rewrittenFormat !== null ||
        rewrittenUsage !== undefined ||
        rewrittenDimension !== null ||
        rewrittenAspect !== null ||
        rewrittenBaseLayer !== undefined ||
        rewrittenLayerCount !== undefined ||
        dropLayerCount ||
        rewrittenMipCount !== undefined;

      const effFormat = rewrittenFormat !== null ? rewrittenFormat : (viewDescriptor.format ?? '');
      const effDimension = rewrittenDimension !== null ? rewrittenDimension : (viewDescriptor.dimension ?? '');
      const effAspect = rewrittenAspect !== null ? rewrittenAspect : (viewDescriptor.aspect ?? '');
      const effBaseMip = viewDescriptor.baseMipLevel ?? '';
      const effMipCount = rewrittenMipCount !== undefined ? rewrittenMipCount : (viewDescriptor.mipLevelCount ?? '');
      const effBaseLayer = rewrittenBaseLayer !== undefined ? rewrittenBaseLayer : (viewDescriptor.baseArrayLayer ?? '');
      const effLayerCount = dropLayerCount
        ? ''
        : rewrittenLayerCount !== undefined
          ? rewrittenLayerCount
          : (viewDescriptor.arrayLayerCount ?? '');
      const effUsage = rewrittenUsage !== undefined ? rewrittenUsage : (viewDescriptor.usage ?? '');
      const effSwizzle = typeof viewDescriptor.swizzle === 'string' && viewDescriptor.swizzle.length > 0 ? `|${viewDescriptor.swizzle}` : '';
      let cacheKey = `${effFormat}|${effDimension}|${effAspect}|${effBaseMip}|${effMipCount}|${effBaseLayer}|${effLayerCount}|${effUsage}${effSwizzle}`;

      let perTex = processor._textureViewCache ? processor._textureViewCache.get(texture) : null;
      if (perTex) {
        const cached = perTex.get(cacheKey);
        if (cached !== undefined) {
          if (cached.destroyed !== true) {
            if (perTex.size > 1) {
              perTex.delete(cacheKey);
              perTex.set(cacheKey, cached);
            }
            processor._textureViewCacheHits += 1;
            return cached;
          }
          perTex.delete(cacheKey);
        }
      }

      processor._textureViewCacheMisses += 1;
      let createdView;
      let effectiveViewDesc = viewDescriptor;
      if (needsRewrite) {
        const safeDesc = { ...viewDescriptor };
        if (rewrittenDimension !== null) safeDesc.dimension = rewrittenDimension;
        if (rewrittenFormat !== null) safeDesc.format = rewrittenFormat;
        if (rewrittenUsage !== undefined) safeDesc.usage = rewrittenUsage;
        if (rewrittenAspect !== null) safeDesc.aspect = rewrittenAspect;
        if (rewrittenBaseLayer !== undefined) safeDesc.baseArrayLayer = rewrittenBaseLayer;
        if (dropLayerCount) {
          delete safeDesc.arrayLayerCount;
        } else if (rewrittenLayerCount !== undefined) {
          safeDesc.arrayLayerCount = rewrittenLayerCount;
        }
        if (rewrittenMipCount !== undefined) safeDesc.mipLevelCount = rewrittenMipCount;
        effectiveViewDesc = safeDesc;
      }
      if (
        srgbPolicyResult &&
        srgbPolicyResult.canFallbackToLinear &&
        srgbPolicyMod &&
        typeof srgbPolicyMod.createTextureViewWithSrgbFallback === 'function'
      ) {
        const viewRes = srgbPolicyMod.createTextureViewWithSrgbFallback(
          processor,
          texture,
          viewDescriptor,
          effectiveViewDesc,
          srgbPolicyResult
        );
        createdView = viewRes.view;
        effectiveViewDesc = viewRes.effectiveViewDesc;
        if (viewRes.fellBackToLinear) {
          const fbFmt = effectiveViewDesc.format ?? '';
          const fbUsage = effectiveViewDesc.usage ?? '';
          cacheKey = `${fbFmt}|${effDimension}|${effAspect}|${effBaseMip}|${effMipCount}|${effBaseLayer}|${effLayerCount}|${fbUsage}`;
        }
      } else {
        createdView = texture.createView(effectiveViewDesc);
      }
      if (createdView && typeof createdView === 'object') {
        try {
          if (createdView._wgpuOwnerTexture === undefined) {
            Object.defineProperty(createdView, '_wgpuOwnerTexture', {
              value: texture,
              writable: true,
              configurable: true,
              enumerable: false,
            });
          }
          if (typeof texture.width === 'number' && texture.width > 0) {
            if (createdView.texture === undefined) {
              Object.defineProperty(createdView, 'texture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
            if (effectiveViewDesc && typeof effectiveViewDesc === 'object' && createdView.viewDesc === undefined) {
              Object.defineProperty(createdView, 'viewDesc', {
                value: effectiveViewDesc,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
          }
        } catch (_) {
          // Non-extensible / frozen mock view.
        }
      }
      if (createdView && processor._textureViewCache) {
        if (!perTex) {
          perTex = new Map();
          processor._textureViewCache.set(texture, perTex);
        } else if (perTex.size >= MAX_CACHED_VIEWS_PER_TEXTURE) {
          const oldestKey = perTex.keys().next().value;
          if (oldestKey !== undefined) {
            perTex.delete(oldestKey);
          }
        }
        perTex.set(cacheKey, createdView);
      }
      return createdView;
    };

    TargetProto.createTrackedTexture = function createTrackedTexture(processor, id, descriptor, was1D = false) {
      let effectiveDescriptor = processor._normalizeTextureDescriptor(descriptor);
      // Always include GPUTextureUsage.COPY_SRC (0x01) on STORAGE_BINDING (0x08) or
      // RENDER_ATTACHMENT (0x10) textures so PassAliasResolver can scratch-copy aliased
      // TextureBinding|Storage(write-only) textures cleanly without hitting unfixableTexCopySrc.
      if (
        effectiveDescriptor &&
        typeof effectiveDescriptor.usage === 'number' &&
        (effectiveDescriptor.usage & (0x08 | 0x10)) !== 0 &&
        (effectiveDescriptor.usage & 0x01) === 0
      ) {
        effectiveDescriptor = {
          ...effectiveDescriptor,
          usage: (effectiveDescriptor.usage | 0x01) >>> 0,
        };
      }
      const promotedFrom1D = Boolean(was1D && effectiveDescriptor.dimension === '2d');

      processor._destroyTextureIfPresent(id);
      const srgbPolicy = getSrgbPolicy();
      const reuseMod = getTextureReusePoolMod();
      let texture = reuseMod && typeof reuseMod.tryAcquireForProcessor === 'function'
        ? reuseMod.tryAcquireForProcessor(processor, id, effectiveDescriptor)
        : null;
      if (!texture) {
        if (srgbPolicy && typeof srgbPolicy.createTextureWithSrgbStorageFallback === 'function') {
          const created = srgbPolicy.createTextureWithSrgbStorageFallback(processor.device, effectiveDescriptor);
          texture = created.texture;
          effectiveDescriptor = created.descriptor;
        } else {
          texture = processor.device.createTexture(effectiveDescriptor);
        }
      }
      if (texture && processor._textureViewCache) {
        processor._textureViewCache.delete(texture);
      }
      processor.textures.set(id, texture);
      let textureView = null;
      if (texture && typeof texture.createView === 'function') {
        textureView = promotedFrom1D
          ? processor._createSafeTextureView(texture, FROZEN_VIEW_DIM_DESCS['2d'], id)
          : processor._createSafeTextureView(texture, null, id);
        processor.textureViews.set(id, textureView);
      }
      const size = effectiveDescriptor.size || {};
      const sampleCount = Math.max(1, Math.floor(Number(effectiveDescriptor.sampleCount) || 1));
      const byteSize = this._estimateTextureBytes(
        size.width || 1,
        size.height || 1,
        size.depthOrArrayLayers || 1,
        effectiveDescriptor.mipLevelCount || 1,
        effectiveDescriptor.format,
        effectiveDescriptor.dimension,
        sampleCount
      );
      processor._recordTextureByteAccounting(id, texture, {
        byteSize,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: effectiveDescriptor.mipLevelCount || 1,
        sampleCount,
        format: effectiveDescriptor.format || 'rgba8unorm',
        dimension: effectiveDescriptor.dimension || '2d',
        promoted1DTo2D: promotedFrom1D,
        usage: typeof effectiveDescriptor.usage === 'number' ? effectiveDescriptor.usage : 0,
        viewFormats: Array.isArray(effectiveDescriptor.viewFormats)
          ? effectiveDescriptor.viewFormats
          : null,
      });
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('texture', id, texture, {
          byteSize,
          label: `texture:${id}`,
        });
        if (textureView) {
          processor.resourceRegistry.register('textureView', id, textureView, {
            byteSize: 0,
            label: `textureView:${id}`,
          });
        }
      }
      this.maybeReclaimStallTimeVram(processor);
      bumpEpochTracked(processor);
    };

    TargetProto.recordTextureByteAccounting = function recordTextureByteAccounting(processor, id, texture, meta) {
      const safeBytes =
        meta && typeof meta.byteSize === 'number' && Number.isFinite(meta.byteSize) && meta.byteSize > 0
          ? Math.trunc(meta.byteSize)
          : 0;
      const prev = processor._textureMeta.get(id);
      if (prev && prev.texture === texture) {
        return;
      }
      if (prev && typeof prev.byteSize === 'number' && prev.byteSize > 0) {
        processor._liveTextureBytes = Math.max(0, processor._liveTextureBytes - prev.byteSize);
      }
      const entry = {
        texture,
        byteSize: safeBytes,
        width: meta.width || 1,
        height: meta.height || 1,
        depthOrArrayLayers: meta.depthOrArrayLayers || 1,
        mipLevelCount: meta.mipLevelCount || 1,
        sampleCount: meta.sampleCount || 1,
        format: meta.format || 'rgba8unorm',
        dimension: meta.dimension || '2d',
        promoted1DTo2D: Boolean(meta.promoted1DTo2D),
        usage: typeof meta.usage === 'number' ? meta.usage : 0,
      };
      if (meta && 'viewFormats' in meta) {
        entry.viewFormats = Array.isArray(meta.viewFormats) ? meta.viewFormats : null;
      }
      processor._textureMeta.set(id, entry);
      if (processor._textureObjMeta && texture && typeof texture === 'object') {
        processor._textureObjMeta.set(texture, entry);
      }
      processor._liveTextureBytes += safeBytes;
      if (processor._liveTextureBytes > processor._peakTextureBytes) {
        processor._peakTextureBytes = processor._liveTextureBytes;
      }
      if (processor._deferredResourceBytes !== null && texture && typeof texture === 'object') {
        processor._deferredResourceBytes.set(texture, safeBytes);
      }
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.registerTexture === 'function'
      ) {
        processor._textureClearTracker.registerTexture(id, entry);
      }
      const reuseMod = getTextureReusePoolMod();
      if (reuseMod && typeof reuseMod.armRecycledTextureIfPending === 'function') {
        reuseMod.armRecycledTextureIfPending(processor, id, texture, false);
      }
    };

    /**
     * #1077: Reconcile live/peak GPU texture byte accounting for textures created by packet ABI
     * extensions (`TexturePackets` / `RenderStatePackets`), which register directly into
     * `this.textures` without going through `_createTrackedTexture`. O(1) no-op when already
     * accounted for the same `GPUTexture` instance.
     */
    TargetProto.reconcileTrackedTextureAfterExternalCreate = function reconcileTrackedTextureAfterExternalCreate(processor, id, view, payloadOffset, isV2) {
      const texture = processor.textures.get(id);
      if (!texture) {
        return;
      }
      const existing = processor._textureMeta.get(id);
      if (existing && existing.texture === texture) {
        return;
      }
      if (existing && existing.texture && existing.texture !== texture) {
        const cachedViewSet = this._invalidateCachedViewsForTexture(processor, existing.texture);
        if (this._queuedCopyTextures.size > 0) {
          this._queuedCopyTextures.delete(existing.texture);
        }
        if (processor._textureObjMeta) {
          processor._textureObjMeta.delete(existing.texture);
        }
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`tex:${id}`, existing.texture);
          processor._invalidateBindGroupReuseFor(`texv:${id}`, null);
        }
        if (cachedViewSet !== null) {
          cachedViewSet.add(existing.texture);
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, cachedViewSet);
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, cachedViewSet);
        } else {
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, existing.texture);
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, existing.texture);
        }
      }
      if (processor._textureViewCache) {
        processor._textureViewCache.delete(texture);
      }
      const renderStateExt = processor._getRenderStateExtension();
      const rsMeta =
        renderStateExt &&
        renderStateExt.textureMeta &&
        typeof renderStateExt.textureMeta.get === 'function'
          ? renderStateExt.textureMeta.get(id)
          : null;
      const texDesc = texture && typeof texture.desc === 'object' ? texture.desc : null;
      const texDescSize = texDesc && typeof texDesc.size === 'object' ? texDesc.size : null;

      let width =
        (rsMeta && rsMeta.width > 0 ? rsMeta.width : 0) ||
        (typeof texture.width === 'number' && texture.width > 0 ? texture.width : 0) ||
        (texDescSize && texDescSize.width > 0 ? texDescSize.width : 0);
      let height =
        (rsMeta && rsMeta.height > 0 ? rsMeta.height : 0) ||
        (typeof texture.height === 'number' && texture.height > 0 ? texture.height : 0) ||
        (texDescSize && texDescSize.height > 0 ? texDescSize.height : 0);
      let depthOrArrayLayers =
        (rsMeta && rsMeta.depthOrArrayLayers > 0 ? rsMeta.depthOrArrayLayers : 0) ||
        (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
          ? texture.depthOrArrayLayers
          : 0) ||
        (texDescSize && texDescSize.depthOrArrayLayers > 0 ? texDescSize.depthOrArrayLayers : 0);
      let mipLevelCount =
        (rsMeta && rsMeta.mipLevelCount > 0 ? rsMeta.mipLevelCount : 0) ||
        (typeof texture.mipLevelCount === 'number' && texture.mipLevelCount > 0
          ? texture.mipLevelCount
          : 0) ||
        (texDesc && texDesc.mipLevelCount > 0 ? texDesc.mipLevelCount : 0);
      let sampleCount =
        (rsMeta && rsMeta.sampleCount > 0 ? rsMeta.sampleCount : 0) ||
        (typeof texture.sampleCount === 'number' && texture.sampleCount > 0
          ? texture.sampleCount
          : 0) ||
        (texDesc && texDesc.sampleCount > 0 ? texDesc.sampleCount : 0);
      let format =
        (rsMeta && typeof rsMeta.format === 'string' && rsMeta.format.length > 0
          ? rsMeta.format
          : null) ||
        (typeof texture.format === 'string' && texture.format.length > 0 ? texture.format : null) ||
        (texDesc && typeof texDesc.format === 'string' && texDesc.format.length > 0
          ? texDesc.format
          : null);
      let dimension =
        (rsMeta && typeof rsMeta.dimension === 'string' && rsMeta.dimension.length > 0
          ? rsMeta.dimension
          : null) ||
        (typeof texture.dimension === 'string' && texture.dimension.length > 0
          ? texture.dimension
          : null) ||
        (texDesc && typeof texDesc.dimension === 'string' && texDesc.dimension.length > 0
          ? texDesc.dimension
          : null);
      let usage =
        rsMeta && typeof rsMeta.usage === 'number'
          ? rsMeta.usage
          : typeof texture.usage === 'number'
            ? texture.usage
            : texDesc && typeof texDesc.usage === 'number'
              ? texDesc.usage
              : null;

      if (view && typeof payloadOffset === 'number') {
        if (isV2 && payloadOffset + 32 <= view.byteLength) {
          if (!width) width = Math.max(1, view.getUint32(payloadOffset + 4, true));
          if (!height) height = Math.max(1, view.getUint32(payloadOffset + 8, true));
          if (!depthOrArrayLayers) {
            depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
          }
          if (!mipLevelCount) mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
          if (!sampleCount) sampleCount = Math.max(1, view.getUint32(payloadOffset + 20, true));
          if (usage === null) usage = view.getUint32(payloadOffset + 24, true);
          if (!dimension) {
            dimension = TEXTURE_DIMENSION_NAMES[view.getUint8(payloadOffset + 28)] || '2d';
          }
          if (!format) {
            const fmtCode = view.getUint8(payloadOffset + 29);
            format = (fmtCode > 0 && TEXTURE_FORMAT_NAMES_V2[fmtCode]) || 'rgba8unorm';
          }
        } else if (!isV2 && payloadOffset + 32 <= view.byteLength) {
          if (!width) width = Math.max(1, view.getUint32(payloadOffset + 4, true));
          if (!height) height = Math.max(1, view.getUint32(payloadOffset + 8, true));
          if (!depthOrArrayLayers) {
            depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
          }
          if (!mipLevelCount) mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
          if (!format) {
            format = TEXTURE_FORMAT_NAMES[view.getUint32(payloadOffset + 20, true)] || 'rgba8unorm';
          }
          if (usage === null) usage = view.getUint32(payloadOffset + 24, true);
          if (!dimension) {
            dimension = TEXTURE_DIMENSION_NAMES[view.getUint32(payloadOffset + 28, true)] || '2d';
          }
        }
      }

      width = Math.max(1, width || 1);
      height = Math.max(1, height || 1);
      depthOrArrayLayers = Math.max(1, depthOrArrayLayers || 1);
      mipLevelCount = Math.max(1, mipLevelCount || 1);
      sampleCount = Math.max(1, sampleCount || 1);
      format = format || 'rgba8unorm';
      dimension = dimension || '2d';
      usage = typeof usage === 'number' ? usage : 0;

      const byteSize = this._estimateTextureBytes(
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        format,
        dimension,
        sampleCount
      );
      const accountedMeta = {
        byteSize,
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        sampleCount,
        format,
        dimension,
        usage,
      };
      if (rsMeta && 'viewFormats' in rsMeta) {
        accountedMeta.viewFormats = Array.isArray(rsMeta.viewFormats) ? rsMeta.viewFormats : null;
      } else if (Array.isArray(texture.viewFormats)) {
        accountedMeta.viewFormats = texture.viewFormats;
      } else if (texDesc && Array.isArray(texDesc.viewFormats)) {
        accountedMeta.viewFormats = texDesc.viewFormats;
      }
      processor._recordTextureByteAccounting(id, texture, accountedMeta);
      // Fix CreateTexture2 / extension byteSize: 0 blind spot in resourceRegistry so
      // resourceRegistry.totalBytes and stats.vramBytes accurately reflect 3D v2 textures
      // and soft-budget VRAM reclaim triggers reliably.
      if (
        byteSize > 0 &&
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.register === 'function'
      ) {
        processor.resourceRegistry.register('texture', id, texture, {
          byteSize,
          label: `texture:${id}`,
          width,
          height,
          depthOrArrayLayers,
          mipLevelCount,
          sampleCount,
          format,
          dimension,
          usage,
        });
      }
      this.maybeReclaimStallTimeVram(processor);
      bumpEpochTracked(processor);
    };

    TargetProto.handleCreateTexture = function handleCreateTexture(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const width = view.getUint32(payloadOffset + 4, true);
      const height = view.getUint32(payloadOffset + 8, true);
      const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
      const mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
      const formatCode = view.getUint32(payloadOffset + 20, true);
      const usage = view.getUint32(payloadOffset + 24, true);
      const dimensionCode = view.getUint32(payloadOffset + 28, true);

      const format = TEXTURE_FORMAT_NAMES[formatCode] || 'rgba8unorm';
      const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode] || '2d';

      processor._createTrackedTexture(
        id,
        {
          size: {
            width,
            height,
            depthOrArrayLayers,
          },
          mipLevelCount,
          format,
          usage,
          dimension,
        },
        dimension === '1d'
      );
    };

    TargetProto.handleCreateTexture2 = function handleCreateTexture2(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const width = Math.max(1, view.getUint32(payloadOffset + 4, true));
      const height = Math.max(1, view.getUint32(payloadOffset + 8, true));
      const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
      const mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
      const sampleCount = Math.max(1, view.getUint32(payloadOffset + 20, true));
      const usage = view.getUint32(payloadOffset + 24, true);
      const dimensionCode = view.getUint8(payloadOffset + 28);
      const formatCode = view.getUint8(payloadOffset + 29);
      const viewFormatCount = Math.min(8, view.getUint8(payloadOffset + 30));

      const format = (formatCode > 0 && TEXTURE_FORMAT_NAMES_V2[formatCode]) || 'rgba8unorm';
      const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode] || '2d';
      const descriptor = {
        size: {
          width,
          height,
          depthOrArrayLayers,
        },
        mipLevelCount,
        sampleCount,
        format,
        usage,
        dimension,
      };
      if (viewFormatCount > 0) {
        const viewFormats = [];
        for (let i = 0; i < viewFormatCount; i += 1) {
          const code = view.getUint8(payloadOffset + 32 + i);
          const name = code > 0 ? TEXTURE_FORMAT_NAMES_V2[code] : undefined;
          if (name) {
            viewFormats.push(name);
          }
        }
        if (viewFormats.length > 0) {
          descriptor.viewFormats = viewFormats;
        }
      }
      processor._createTrackedTexture(id, descriptor, dimension === '1d');
    };

    TargetProto.handleWriteTexture = function handleWriteTexture(processor, view, payloadOffset, payloadBytes) {
      const textureId = view.getUint32(payloadOffset, true);
      const mipLevel = view.getUint32(payloadOffset + 4, true);
      const originX = view.getUint32(payloadOffset + 8, true);
      const originY = view.getUint32(payloadOffset + 12, true);
      const originZ = view.getUint32(payloadOffset + 16, true);
      const width = view.getUint32(payloadOffset + 20, true);
      const height = view.getUint32(payloadOffset + 24, true);
      const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 28, true));
      const bytesPerRow = view.getUint32(payloadOffset + 32, true);
      const rowsPerImage = view.getUint32(payloadOffset + 36, true);
      const dataLen = view.getUint32(payloadOffset + 40, true);
      if (48 + dataLen > payloadBytes) return;

      const texture = processor.textures.get(textureId);
      if (!texture || texture.destroyed === true) return;

      const data = new Uint8Array(view.buffer, view.byteOffset + payloadOffset + 48, dataLen);
      const params = processor._wtParamsScratch;
      params.mipLevel = mipLevel;
      params.originX = originX;
      params.originY = originY;
      params.originZ = originZ;
      params.width = width;
      params.height = height;
      params.depthOrArrayLayers = depthOrArrayLayers;
      params.bytesPerRow = bytesPerRow;
      params.rowsPerImage = rowsPerImage;
      processor._stagingHelper.writeTexture(processor, texture, textureId, data, params);
      if (processor._textureTwins) {
        if (typeof processor._textureTwins.markTextureSubresourceWritten === 'function') {
          processor._textureTwins.markTextureSubresourceWritten(textureId, mipLevel, originZ, depthOrArrayLayers);
        } else if (typeof processor._textureTwins.markTextureWritten === 'function') {
          processor._textureTwins.markTextureWritten(textureId);
        }
      }
    };

    TargetProto.handleClearTexture = function handleClearTexture(processor, view, payloadOffset) {
      const textureId = view.getUint32(payloadOffset, true);
      const result = processor._clearTextureById(textureId);
      if (result.status === 'invalid' && result.error) {
        processor._recordOpValidationError('ClearTexture', result.error);
      } else if (
        result.status === 'cleared' &&
        processor._textureTwins &&
        typeof processor._textureTwins.markTextureWritten === 'function'
      ) {
        processor._textureTwins.markTextureWritten(textureId);
      }
    };
  }

  const api = {
    installWgpuResourceTextureOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceTextureOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
