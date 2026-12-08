'use strict';

// GFX10 compute detiling and CopyTexture (opcode 62) transcode/encoding
// extracted from web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceDetileCopyOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourceDetileCopyOps(TargetProto, deps) {
    const {
      ASYNC_DEFERRED_DESTROY_FLUSH_BYTES,
      COPY_TEXTURE_FLAG_TRANSCODE,
      TEXTURE_SRGB_TO_LINEAR,
      TEXTURE_USAGE,
      computeMipDim,
      deviceSupportsComputeDetile,
      resolveTextureCopyTranscodeApi,
      roundUpToBlock,
      toUint8ArrayView,
    } = deps;

    TargetProto.getGpuDetilerApi = function getGpuDetilerApi(processor) {
      if (processor._gpuDetilerApi) {
        return processor._gpuDetilerApi;
      }
      const resolved = this._resolveGpuDetilerApi(null);
      if (resolved) {
        processor._gpuDetilerApi = resolved;
      }
      return resolved;
    };

    TargetProto.resolveGpuDetilerCtor = function resolveGpuDetilerCtor(processor) {
      if (typeof processor._GpuTextureDetilerCtor === 'function') {
        return processor._GpuTextureDetilerCtor;
      }
      const api = processor._getGpuDetilerApi();
      return api && typeof api.GpuTextureDetiler === 'function' ? api.GpuTextureDetiler : null;
    };

    TargetProto.isGpuDetilerAvailable = function isGpuDetilerAvailable(processor) {
      if (processor._destroyed || !processor._gpuDetilerEnabled) {
        return false;
      }
      if (processor._gpuDetiler) {
        return processor._gpuDetiler.isDestroyed !== true;
      }
      return deviceSupportsComputeDetile(processor.device) && processor._resolveGpuDetilerCtor() !== null;
    };

    TargetProto.ensureGpuDetiler = function ensureGpuDetiler(processor) {
      if (processor._destroyed || !processor._gpuDetilerEnabled) {
        return null;
      }
      if (processor._gpuDetiler) {
        if (processor._gpuDetiler.isDestroyed !== true) {
          return processor._gpuDetiler;
        }
        processor._gpuDetiler = null;
        processor._ownsGpuDetiler = false;
      }
      if (!deviceSupportsComputeDetile(processor.device)) {
        return null;
      }
      const Ctor = processor._resolveGpuDetilerCtor();
      if (!Ctor) {
        return null;
      }
      try {
        const detiler = processor._gpuDetilerOptions
          ? new Ctor({ ...processor._gpuDetilerOptions, device: processor.device })
          : new Ctor(processor.device);
        if (!detiler || typeof detiler !== 'object') {
          return null;
        }
        processor._gpuDetiler = detiler;
        processor._ownsGpuDetiler = true;
        return detiler;
      } catch (_) {
        return null;
      }
    };

    /**
     * #2269: Upload a GFX10-tiled 2D texture onto the GPU via the cross-GPU standard WebGPU
     * compute-shader detiler (`gpu_detiler.js`), falling back automatically to bit-exact CPU
     * `detile2DReference` + `queue.writeTexture` whenever the layout is unsupported, GPU detiling
     * is disabled/unavailable, or compute dispatch throws.
     *
     * @param {number} texId
     * @param {Uint8Array | ArrayBufferView | ArrayBuffer} tiledBytes
     * @param {object} [layoutDesc]
     * @param {object} [options]
     */
    TargetProto.writeTiledTextureToGpu = function writeTiledTextureToGpu(processor, texId, tiledBytes, layoutDesc = {}, options = {}) {
      if (processor._destroyed) {
        return { ok: false, usedGpu: false, fallback: false, error: 'processor destroyed' };
      }
      if (!processor.device || !processor.device.queue) {
        return { ok: false, usedGpu: false, fallback: false, error: 'missing GPUDevice' };
      }
      const texture = processor.textures.get(texId);
      if (!texture || texture.destroyed === true) {
        return { ok: false, usedGpu: false, fallback: false, error: 'unknown texture id' };
      }
      const srcView = toUint8ArrayView(tiledBytes);
      if (!srcView || srcView.byteLength === 0) {
        return { ok: false, usedGpu: false, fallback: false, error: 'invalid tiledBytes' };
      }

      const layout = layoutDesc && typeof layoutDesc === 'object' ? layoutDesc : {};
      const opts = options && typeof options === 'object' ? options : {};
      const texMeta = processor._textureMeta.get(texId) || null;
      const format =
        (typeof layout.format === 'string' && layout.format.length > 0 ? layout.format : null) ||
        (typeof opts.format === 'string' && opts.format.length > 0 ? opts.format : null) ||
        (texMeta && typeof texMeta.format === 'string' && texMeta.format.length > 0
          ? texMeta.format
          : null) ||
        (typeof texture.format === 'string' && texture.format.length > 0 ? texture.format : null) ||
        'rgba8unorm';
      const fmtKey = format.trim().toLowerCase();
      const bcBlockBytes = this._textureBlockFormatBytes[fmtKey] || 0;
      const defaultBlockW = bcBlockBytes > 0 ? 4 : 1;
      const defaultBlockH = bcBlockBytes > 0 ? 4 : 1;
      const defaultBytesPerBlock = bcBlockBytes > 0 ? bcBlockBytes : this._textureFormatBpp[fmtKey] || 4;

      const blockWidth =
        Number.isInteger(layout.blockWidth) && layout.blockWidth > 0
          ? layout.blockWidth
          : Number.isInteger(opts.blockWidth) && opts.blockWidth > 0
            ? opts.blockWidth
            : defaultBlockW;
      const blockHeight =
        Number.isInteger(layout.blockHeight) && layout.blockHeight > 0
          ? layout.blockHeight
          : Number.isInteger(opts.blockHeight) && opts.blockHeight > 0
            ? opts.blockHeight
            : defaultBlockH;
      const bytesPerBlock =
        Number.isInteger(layout.bytesPerBlock) && layout.bytesPerBlock > 0
          ? layout.bytesPerBlock
          : Number.isInteger(opts.bytesPerBlock) && opts.bytesPerBlock > 0
            ? opts.bytesPerBlock
            : defaultBytesPerBlock;

      const mipLevel =
        Number.isInteger(opts.mipLevel) && opts.mipLevel >= 0
          ? opts.mipLevel
          : Number.isInteger(layout.mipLevel) && layout.mipLevel >= 0
            ? layout.mipLevel
            : 0;
      const originObj =
        opts.origin && typeof opts.origin === 'object'
          ? opts.origin
          : layout.origin && typeof layout.origin === 'object'
            ? layout.origin
            : null;
      const originX =
        originObj && Number.isInteger(originObj.x) && originObj.x >= 0 ? originObj.x : 0;
      const originY =
        originObj && Number.isInteger(originObj.y) && originObj.y >= 0 ? originObj.y : 0;
      const arrayLayer =
        Number.isInteger(opts.arrayLayer) && opts.arrayLayer >= 0
          ? opts.arrayLayer
          : Number.isInteger(layout.arrayLayer) && layout.arrayLayer >= 0
            ? layout.arrayLayer
            : originObj && Number.isInteger(originObj.z) && originObj.z >= 0
              ? originObj.z
              : 0;
      const originZ =
        originObj && Number.isInteger(originObj.z) && originObj.z >= 0 ? originObj.z : arrayLayer;

      const dimension =
        opts.dimension !== undefined
          ? opts.dimension
          : layout.dimension !== undefined
            ? layout.dimension
            : (texMeta && texMeta.dimension) || texture.dimension || '2d';
      const depth =
        opts.depth !== undefined
          ? opts.depth
          : layout.depth !== undefined
            ? layout.depth
            : opts.depthOrArrayLayers !== undefined
              ? opts.depthOrArrayLayers
              : layout.depthOrArrayLayers !== undefined
                ? layout.depthOrArrayLayers
                : dimension === '3d'
                  ? (texMeta && texMeta.depthOrArrayLayers) || texture.depthOrArrayLayers || 1
                  : 1;

      const baseWidth = Math.max(1, (texMeta && texMeta.width) || texture.width || 1);
      const baseHeight = Math.max(1, (texMeta && texMeta.height) || texture.height || 1);
      const mipBaseW = mipLevel >= 31 ? 1 : Math.max(1, baseWidth >>> mipLevel);
      const mipBaseH = mipLevel >= 31 ? 1 : Math.max(1, baseHeight >>> mipLevel);
      const explicitW =
        Number.isInteger(layout.width) && layout.width > 0
          ? layout.width
          : Number.isInteger(opts.width) && opts.width > 0
            ? opts.width
            : 0;
      const explicitH =
        Number.isInteger(layout.height) && layout.height > 0
          ? layout.height
          : Number.isInteger(opts.height) && opts.height > 0
            ? opts.height
            : 0;

      const blocksX =
        Number.isInteger(layout.blocksX) && layout.blocksX > 0
          ? layout.blocksX
          : Number.isInteger(opts.blocksX) && opts.blocksX > 0
            ? opts.blocksX
            : Math.ceil((explicitW || mipBaseW) / blockWidth);
      const blocksY =
        Number.isInteger(layout.blocksY) && layout.blocksY > 0
          ? layout.blocksY
          : Number.isInteger(opts.blocksY) && opts.blocksY > 0
            ? opts.blocksY
            : Math.ceil((explicitH || mipBaseH) / blockHeight);
      const copyWidth =
        Number.isInteger(opts.copyWidth) && opts.copyWidth > 0
          ? opts.copyWidth
          : Number.isInteger(layout.copyWidth) && layout.copyWidth > 0
            ? layout.copyWidth
            : explicitW > 0
              ? Math.ceil(explicitW / blockWidth) * blockWidth
              : blocksX * blockWidth;
      const copyHeight =
        Number.isInteger(opts.copyHeight) && opts.copyHeight > 0
          ? opts.copyHeight
          : Number.isInteger(layout.copyHeight) && layout.copyHeight > 0
            ? layout.copyHeight
            : explicitH > 0
              ? Math.ceil(explicitH / blockHeight) * blockHeight
              : blocksY * blockHeight;
      const pitchInBlocks =
        Number.isInteger(layout.pitchInBlocks) && layout.pitchInBlocks > 0
          ? layout.pitchInBlocks
          : Number.isInteger(opts.pitchInBlocks) && opts.pitchInBlocks > 0
            ? opts.pitchInBlocks
            : blocksX;
      const pipeBankXor =
        layout.pipeBankXor !== undefined
          ? layout.pipeBankXor
          : opts.pipeBankXor !== undefined
            ? opts.pipeBankXor
            : 0;
      const srcByteOffset =
        Number.isInteger(layout.srcByteOffset) && layout.srcByteOffset >= 0
          ? layout.srcByteOffset
          : Number.isInteger(opts.srcByteOffset) && opts.srcByteOffset >= 0
            ? opts.srcByteOffset
            : 0;
      const dstByteOffset =
        Number.isInteger(layout.dstByteOffset) && layout.dstByteOffset >= 0
          ? layout.dstByteOffset
          : Number.isInteger(opts.dstByteOffset) && opts.dstByteOffset >= 0
            ? opts.dstByteOffset
            : 0;
      const rawSrcByteLimit =
        layout.srcByteLimit !== undefined ? layout.srcByteLimit : opts.srcByteLimit;
      const srcByteLimit =
        Number.isInteger(rawSrcByteLimit) && rawSrcByteLimit >= 0
          ? Math.min(rawSrcByteLimit, srcView.byteLength)
          : srcView.byteLength;
      const dstRowPitchBytes =
        layout.dstRowPitchBytes !== undefined ? layout.dstRowPitchBytes : opts.dstRowPitchBytes;
      const aspect =
        typeof opts.aspect === 'string'
          ? opts.aspect
          : typeof layout.aspect === 'string'
            ? layout.aspect
            : 'all';
      const swizzleMode =
        layout.swizzleMode !== undefined ? layout.swizzleMode : opts.swizzleMode;
      const d3d12Layout =
        layout.d3d12Layout !== undefined ? layout.d3d12Layout : opts.d3d12Layout;

      const detileDesc = {
        ...(swizzleMode !== undefined ? { swizzleMode } : {}),
        ...(d3d12Layout !== undefined ? { d3d12Layout } : {}),
        blocksX,
        blocksY,
        bytesPerBlock,
        blockWidth,
        blockHeight,
        copyWidth,
        copyHeight,
        pitchInBlocks,
        pipeBankXor,
        srcByteOffset,
        srcByteLimit,
        dstByteOffset,
        ...(dstRowPitchBytes !== undefined ? { dstRowPitchBytes } : {}),
        mipLevel,
        arrayLayer,
        origin: { x: originX, y: originY, z: originZ },
        aspect,
        dimension,
        depth,
      };

      // Mark texture dirty for #2530 clean-clear tracking and handle any pending deferred clear.
      if (typeof processor._noteTextureWrite === 'function') {
        const writeDepth = Number.isInteger(depth) && depth > 1 ? depth : 1;
        processor._noteTextureWrite(
          texId,
          mipLevel,
          originX,
          originY,
          originZ,
          copyWidth,
          copyHeight,
          writeDepth
        );
      }

      let fallbackReason = null;
      const detiler = processor._ensureGpuDetiler();
      if (!detiler) {
        fallbackReason = !processor._gpuDetilerEnabled
          ? 'gpu detiler disabled'
          : 'gpu detiler unavailable';
      } else if (typeof detiler.canDetile === 'function' && !detiler.canDetile(detileDesc)) {
        fallbackReason = 'layout unsupported by gpu detiler';
      } else if (typeof detiler.detileToTexture !== 'function') {
        fallbackReason = 'gpu detiler missing detileToTexture';
      } else {
        try {
          const uploadBytes = Math.ceil(srcView.byteLength / 4) * 4;
          const srcBuffer = processor._acquireGpuDetileSrcBuffer(uploadBytes);
          if (!srcBuffer) {
            fallbackReason = 'failed to allocate tiled staging buffer';
          } else {
            const ps = processor._presentState || null;
            let encoder = opts.encoder || null;
            if (encoder && ps && ps.lastFinishedEncoder && encoder === ps.lastFinishedEncoder) {
              encoder = ps.encoder || null;
            }
            let ownsEncoder = false;
            let usedPendingEncoder = false;
            if (!encoder) {
              if (processor._pendingEncoder) {
                if (processor._hasPendingGpuDetile) {
                  processor._flushPendingUploads(false);
                  encoder = processor._ensurePendingEncoder();
                } else {
                  encoder = processor._pendingEncoder;
                }
                usedPendingEncoder = Boolean(encoder);
              } else if (typeof processor.device.createCommandEncoder === 'function') {
                encoder = processor.device.createCommandEncoder();
                ownsEncoder = true;
              }
            }

            if (!encoder) {
              fallbackReason = 'unable to acquire GPUCommandEncoder';
            } else {
              // #2392: Chunk srcBuffer upload <= maxWriteBufferChunkBytes with reusable
              // bounded scratch so large tiled textures never spike Dawn's upload ring.
              this._writeBufferChunkedDirect(processor, srcBuffer, 0, srcView);
              const dispatchRes = detiler.detileToTexture(encoder, {
                ...detileDesc,
                srcBuffer,
                dstTexture: texture,
              });
              if (dispatchRes && dispatchRes.ok) {
                if (ownsEncoder) {
                  if (typeof processor.device.queue.submit === 'function') {
                    processor.device.queue.submit([encoder.finish()]);
                  }
                } else if (usedPendingEncoder) {
                  processor._hasPendingUploadCommands = true;
                  processor._hasPendingGpuDetile = true;
                  this.recordPendingEncoderTextureWrite(processor, encoder, texture);
                }
                const bytesDetiled =
                  typeof dispatchRes.bytesDetiled === 'number' &&
                  Number.isFinite(dispatchRes.bytesDetiled) &&
                  dispatchRes.bytesDetiled >= 0
                    ? dispatchRes.bytesDetiled
                    : blocksX * blocksY * bytesPerBlock;
                processor._gpuDetileDispatches += 1;
                processor._gpuDetileBytes += bytesDetiled;
                return {
                  ok: true,
                  usedGpu: true,
                  fallback: false,
                  bytesDetiled,
                  bytesPerRow: dispatchRes.bytesPerRow,
                  rowsPerImage: dispatchRes.rowsPerImage,
                  workgroupsX: dispatchRes.workgroupsX,
                  workgroupsY: dispatchRes.workgroupsY,
                  copiedToTexture: dispatchRes.copiedToTexture !== false,
                  srcBuffer,
                };
              }
              fallbackReason =
                (dispatchRes && dispatchRes.reason) || 'gpu detile dispatch returned not ok';
            }
          }
        } catch (err) {
          fallbackReason = this._sanitizeGpuErrorDetail(err) || 'gpu detile dispatch threw';
        }
      }

      // Graceful bit-exact CPU fallback via detile2DReference + queue.writeTexture (never throws).
      processor._gpuDetileFallbackCount += 1;
      const api = processor._getGpuDetilerApi();
      const detileRef =
        typeof opts.detile2DReference === 'function'
          ? opts.detile2DReference
          : api && typeof api.detile2DReference === 'function'
            ? api.detile2DReference
            : null;
      if (!detileRef) {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason || 'gpu detiler unavailable',
          error: 'detile2DReference unavailable',
        };
      }

      const effectiveDepth = Number.isInteger(depth) && depth > 1 ? depth : 1;
      const tightRowBytes = blocksX * bytesPerBlock;
      const cpuRowPitchBytes =
        Number.isInteger(dstRowPitchBytes) && dstRowPitchBytes >= tightRowBytes
          ? dstRowPitchBytes
          : tightRowBytes;
      const sliceDstBytes = cpuRowPitchBytes * blocksY;
      let linearOut = null;
      let bytesWritten = 0;

      if (effectiveDepth === 1) {
        const refRes = detileRef(
          {
            ...(swizzleMode !== undefined ? { swizzleMode } : {}),
            ...(d3d12Layout !== undefined ? { d3d12Layout } : {}),
            blocksX,
            blocksY,
            bytesPerBlock,
            pitchInBlocks,
            pipeBankXor,
            srcByteOffset,
            srcByteLimit,
            dstByteOffset: 0,
            dstRowPitchBytes: cpuRowPitchBytes,
          },
          srcView
        );
        if (!refRes || !refRes.ok || !refRes.dstBytes) {
          return {
            ok: false,
            usedGpu: false,
            fallback: true,
            reason: fallbackReason || 'cpu fallback failed',
            error: (refRes && refRes.error) || 'detile2DReference failed',
          };
        }
        linearOut = refRes.dstBytes;
        bytesWritten = refRes.bytesWritten;
      } else {
        const footprintFn =
          api && typeof api.computeGfx10TiledFootprint2D === 'function'
            ? api.computeGfx10TiledFootprint2D
            : null;
        const decodeFn =
          api && typeof api.decodeD3d12Layout === 'function' ? api.decodeD3d12Layout : null;
        const resolvedMode =
          swizzleMode !== undefined
            ? swizzleMode
            : d3d12Layout !== undefined && decodeFn
              ? decodeFn(d3d12Layout)
              : 255;
        const sliceSrcFootprint = footprintFn
          ? footprintFn(resolvedMode, blocksX, blocksY, bytesPerBlock, pitchInBlocks)
          : 0;
        if (sliceSrcFootprint <= 0) {
          return {
            ok: false,
            usedGpu: false,
            fallback: true,
            reason: fallbackReason || 'unsupported 3d tiled layout',
            error: 'unsupported swizzleMode or bytesPerBlock',
          };
        }
        linearOut = new Uint8Array(sliceDstBytes * effectiveDepth);
        for (let z = 0; z < effectiveDepth; z += 1) {
          const refRes = detileRef(
            {
              swizzleMode: resolvedMode,
              blocksX,
              blocksY,
              bytesPerBlock,
              pitchInBlocks,
              pipeBankXor,
              srcByteOffset: srcByteOffset + z * sliceSrcFootprint,
              srcByteLimit,
              dstByteOffset: z * sliceDstBytes,
              dstRowPitchBytes: cpuRowPitchBytes,
            },
            srcView,
            linearOut
          );
          if (!refRes || !refRes.ok) {
            return {
              ok: false,
              usedGpu: false,
              fallback: true,
              reason: fallbackReason || 'cpu 3d fallback failed',
              error: (refRes && refRes.error) || 'detile2DReference failed',
            };
          }
          bytesWritten += refRes.bytesWritten;
        }
      }

      if (typeof processor.device.queue.writeTexture !== 'function') {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason || 'queue.writeTexture unavailable',
          error: 'device.queue.writeTexture unavailable',
        };
      }

      try {
        // #2543: Flush _pendingEncoder before CPU fallback queue.writeTexture if the same
        // texture already has a pending GPU detile or staged upload on _pendingEncoder.
        if (
          processor._pendingEncoder &&
          processor._hasPendingUploadCommands &&
          this.hasPendingEncoderTextureWrite(processor, processor._pendingEncoder, texture) &&
          typeof processor._flushPendingUploads === 'function'
        ) {
          processor._flushPendingUploads(false);
        }
        const maxTexChunk = this._getMaxDirectWriteTextureChunkBytes(processor);
        if (
          effectiveDepth === 1 &&
          linearOut.byteLength > maxTexChunk &&
          cpuRowPitchBytes > 0 &&
          copyHeight > blockHeight &&
          originY % blockHeight === 0
        ) {
          const maxBlockRows = Math.max(1, Math.floor(maxTexChunk / cpuRowPitchBytes));
          const chunkH = maxBlockRows * blockHeight;
          for (let yOff = 0; yOff < copyHeight; yOff += chunkH) {
            const sliceH = Math.min(chunkH, copyHeight - yOff);
            const sliceBlockRows = Math.ceil(sliceH / blockHeight);
            const byteStart = (yOff / blockHeight) * cpuRowPitchBytes;
            const byteEnd = Math.min(linearOut.byteLength, byteStart + sliceBlockRows * cpuRowPitchBytes);
            if (byteStart >= byteEnd) {
              break;
            }
            processor.device.queue.writeTexture(
              {
                texture,
                mipLevel,
                origin: { x: originX, y: originY + yOff, z: originZ },
                aspect,
              },
              linearOut.subarray(byteStart, byteEnd),
              {
                offset: 0,
                bytesPerRow: cpuRowPitchBytes,
                rowsPerImage: sliceBlockRows,
              },
              {
                width: copyWidth,
                height: sliceH,
                depthOrArrayLayers: 1,
              }
            );
          }
        } else {
          processor.device.queue.writeTexture(
            {
              texture,
              mipLevel,
              origin: { x: originX, y: originY, z: originZ },
              aspect,
            },
            linearOut,
            {
              offset: 0,
              bytesPerRow: cpuRowPitchBytes,
              rowsPerImage: blocksY,
            },
            {
              width: copyWidth,
              height: copyHeight,
              depthOrArrayLayers: effectiveDepth,
            }
          );
        }
        linearOut = null;
        return {
          ok: true,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason,
          bytesDetiled: bytesWritten,
          bytesPerRow: cpuRowPitchBytes,
          rowsPerImage: blocksY,
        };
      } catch (err) {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason,
          error: this._sanitizeGpuErrorDetail(err) || 'queue.writeTexture failed',
        };
      }
    };

    /**
     * #2269: Object-argument wrapper around `writeTiledTextureToGpu`.
     *
     * @param {object} params
     */
    TargetProto.detileTiledTextureUpload = function detileTiledTextureUpload(processor, params) {
      if (!params || typeof params !== 'object') {
        return { ok: false, usedGpu: false, fallback: false, error: 'missing params' };
      }
      const texId = params.textureId !== undefined ? params.textureId : params.texId;
      const tiledBytes =
        params.tiledBytes !== undefined
          ? params.tiledBytes
          : params.data !== undefined
            ? params.data
            : params.bytes;
      const layoutDesc =
        params.layoutDesc && typeof params.layoutDesc === 'object'
          ? params.layoutDesc
          : params.layout && typeof params.layout === 'object'
            ? params.layout
            : params;
      const opts =
        params.options && typeof params.options === 'object' ? params.options : params;
      return processor.writeTiledTextureToGpu(texId, tiledBytes, layoutDesc, opts);
    };

    TargetProto.resolveCopyTextureInfo = function resolveCopyTextureInfo(processor, textureId, extTextureMetaMap = null) {
      const extMeta =
        extTextureMetaMap && typeof extTextureMetaMap.get === 'function'
          ? extTextureMetaMap.get(textureId) || null
          : null;
      const base = processor._resolveClearTextureInfo(textureId, extMeta);
      if (!base) {
        return null;
      }
      let tpMeta = null;
      let bc3dFallback = Boolean(extMeta && extMeta.bcFallback && base.dimension === '3d');
      let promoted1D = Boolean(extMeta && extMeta.promoted1DTo2D);
      let ext = processor.extension;
      while (ext) {
        if (!tpMeta && ext._textureMeta && typeof ext._textureMeta.get === 'function') {
          tpMeta = ext._textureMeta.get(textureId) || null;
        }
        if (
          !bc3dFallback &&
          ext._bc3dFallbackTextures &&
          typeof ext._bc3dFallbackTextures.has === 'function' &&
          ext._bc3dFallbackTextures.has(textureId)
        ) {
          bc3dFallback = true;
        }
        if (
          !bc3dFallback &&
          ext.textureMeta &&
          typeof ext.textureMeta.get === 'function'
        ) {
          const rm = ext.textureMeta.get(textureId);
          if (rm) {
            if (rm.bcFallback && base.dimension === '3d') bc3dFallback = true;
            if (rm.promoted1DTo2D) promoted1D = true;
          }
        }
        ext = ext.next || null;
      }
      const localMeta = processor._textureMeta.get(textureId) || null;
      if (tpMeta && tpMeta.promoted1DTo2D) promoted1D = true;
      if (localMeta && localMeta.promoted1DTo2D) promoted1D = true;
      return {
        ...base,
        promoted1D,
        bc3dFallback,
      };
    };

    TargetProto._getTextureCopyTranscodeApi = function _getTextureCopyTranscodeApi() {
      if (this._textureCopyTranscodeApi) {
        return this._textureCopyTranscodeApi;
      }
      const api = resolveTextureCopyTranscodeApi();
      if (api) {
        this._textureCopyTranscodeApi = api;
      }
      return api;
    };

    TargetProto._deferTranscodeScratchDestroy = function _deferTranscodeScratchDestroy(processor, buffer, byteSize) {
      if (!buffer || typeof buffer.destroy !== 'function') {
        return;
      }
      if (
        processor &&
        Array.isArray(processor._deferredGpuDestroys) &&
        processor._deferredGpuDestroysSet &&
        processor._inFlightDeferredDestroys
      ) {
        if (
          !processor._inFlightDeferredDestroys.has(buffer) &&
          !processor._deferredGpuDestroysSet.has(buffer)
        ) {
          processor._deferredGpuDestroysSet.add(buffer);
          processor._deferredGpuDestroys.push(buffer);
          if (byteSize > 0) {
            if (processor._deferredResourceBytes !== null) {
              processor._deferredResourceBytes.set(buffer, byteSize);
            }
            processor._pendingDeferredDestroyBytes += byteSize;
            processor._queuedDeferredDestroyBytes =
              (typeof processor._queuedDeferredDestroyBytes === 'number'
                ? processor._queuedDeferredDestroyBytes
                : 0) + byteSize;
          }
          if (
            processor._pendingDeferredDestroyBytes > ASYNC_DEFERRED_DESTROY_FLUSH_BYTES &&
            processor._deferredGpuDestroys.length > 0
          ) {
            this._maybeScheduleAsyncDeferredDestroyFlush(processor);
          }
        }
        return;
      }
      try {
        buffer.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device resources.
      }
    };

    TargetProto.encodeCopyTextureOnEncoder = function encodeCopyTextureOnEncoder(encoder, copyParams, processor = null) {
      if (
        copyParams &&
        ((copyParams.srcTexture && copyParams.srcTexture.destroyed === true) ||
          (copyParams.dstTexture && copyParams.dstTexture.destroyed === true))
      ) {
        return;
      }
      const ps = processor && processor._presentState ? processor._presentState : null;
      let liveEncoder = (ps && ps.encoder) || encoder;
      if (ps && ps.lastFinishedEncoder && liveEncoder === ps.lastFinishedEncoder) {
        if (!ps.encoder) {
          return;
        }
        liveEncoder = ps.encoder;
      }
      if (copyParams && copyParams.transcode) {
        const transcodeApi = this._getTextureCopyTranscodeApi();
        if (!transcodeApi || typeof transcodeApi.encodeTextureCopyTranscodeOnEncoder !== 'function') {
          throw new Error('transcode helper unavailable');
        }
        const device = processor && processor.device ? processor.device : copyParams.device || null;
        let scratchPool = copyParams.scratchPool || null;
        if (!scratchPool && processor) {
          if (!processor._transcodeScratchPool && typeof transcodeApi.createTextureCopyTranscodeScratchPool === 'function') {
            processor._transcodeScratchPool = transcodeApi.createTextureCopyTranscodeScratchPool();
          }
          scratchPool = processor._transcodeScratchPool || null;
        }
        const res = transcodeApi.encodeTextureCopyTranscodeOnEncoder(
          liveEncoder,
          device,
          copyParams,
          scratchPool,
          processor
            ? (buf, bytes) => this._deferTranscodeScratchDestroy(processor, buf, bytes)
            : null
        );
        if (processor && processor._textureTwins) {
          const tw = processor._textureTwins;
          if (Number.isInteger(copyParams.dstTextureId) && copyParams.dstTextureId > 0) {
            if (typeof tw.markTextureSubresourceWritten === 'function' && Number.isInteger(copyParams.dstMip)) {
              tw.markTextureSubresourceWritten(copyParams.dstTextureId, copyParams.dstMip, copyParams.dstZ || 0, copyParams.depthOrArrayLayers || 1);
            } else {
              tw.markTextureWritten(copyParams.dstTextureId);
            }
          } else if (copyParams.dstTexture) {
            if (typeof tw.markTextureObjectSubresourceWritten === 'function' && Number.isInteger(copyParams.dstMip)) {
              tw.markTextureObjectSubresourceWritten(copyParams.dstTexture, copyParams.dstMip, copyParams.dstZ || 0, copyParams.depthOrArrayLayers || 1);
            } else {
              tw.markTextureObjectWritten(copyParams.dstTexture);
            }
          }
        }
        return res;
      }
      if (!liveEncoder || typeof liveEncoder.copyTextureToTexture !== 'function') {
        throw new Error('encoder lacks copyTextureToTexture');
      }
      liveEncoder.copyTextureToTexture(
        {
          texture: copyParams.srcTexture,
          mipLevel: copyParams.srcMip,
          origin: { x: copyParams.srcX, y: copyParams.srcY, z: copyParams.srcZ },
          aspect: 'all',
        },
        {
          texture: copyParams.dstTexture,
          mipLevel: copyParams.dstMip,
          origin: { x: copyParams.dstX, y: copyParams.dstY, z: copyParams.dstZ },
          aspect: 'all',
        },
        {
          width: copyParams.width,
          height: copyParams.height,
          depthOrArrayLayers: copyParams.depthOrArrayLayers,
        }
      );
      if (processor && processor._textureTwins) {
        const tw = processor._textureTwins;
        if (Number.isInteger(copyParams.dstTextureId) && copyParams.dstTextureId > 0) {
          if (typeof tw.markTextureSubresourceWritten === 'function' && Number.isInteger(copyParams.dstMip)) {
            tw.markTextureSubresourceWritten(copyParams.dstTextureId, copyParams.dstMip, copyParams.dstZ || 0, copyParams.depthOrArrayLayers || 1);
          } else {
            tw.markTextureWritten(copyParams.dstTextureId);
          }
        } else if (copyParams.dstTexture) {
          if (typeof tw.markTextureObjectSubresourceWritten === 'function' && Number.isInteger(copyParams.dstMip)) {
            tw.markTextureObjectSubresourceWritten(copyParams.dstTexture, copyParams.dstMip, copyParams.dstZ || 0, copyParams.depthOrArrayLayers || 1);
          } else {
            tw.markTextureObjectWritten(copyParams.dstTexture);
          }
        }
      }
    };

    /**
     * CopyTexture (opcode 62, kGpuOpcodeCopyTexture): validate against tracked texture geometry
     * (mirroring native_executor.cpp record_texture_copy / record_texture_transcode_copy) and
     * encode WebGPU copyTextureToTexture (or scratch-buffer copyTextureToBuffer ->
     * copyBufferToTexture when reserved & kCopyTextureTranscode) in stream order, ending any
     * active render/compute pass and flushing pending staged uploads.
     */
    TargetProto.copyTextureFromView = function copyTextureFromView(processor, view, payloadOffset, extTextureMetaMap = null) {
      const dstId = view.getUint32(payloadOffset, true);
      const srcId = view.getUint32(payloadOffset + 4, true);
      const dstMip = view.getUint32(payloadOffset + 8, true);
      const srcMip = view.getUint32(payloadOffset + 12, true);
      const dstX = view.getUint32(payloadOffset + 16, true);
      const dstY = view.getUint32(payloadOffset + 20, true);
      const dstZ = view.getUint32(payloadOffset + 24, true);
      const srcX = view.getUint32(payloadOffset + 28, true);
      const srcY = view.getUint32(payloadOffset + 32, true);
      const srcZ = view.getUint32(payloadOffset + 36, true);
      const width = view.getUint32(payloadOffset + 40, true);
      const height = view.getUint32(payloadOffset + 44, true);
      const depthOrArrayLayers = view.getUint32(payloadOffset + 48, true);
      const reserved = view.getUint32(payloadOffset + 52, true);
      const isTranscode = ((reserved >>> 0) & COPY_TEXTURE_FLAG_TRANSCODE) !== 0;

      const dstInfo = processor._resolveCopyTextureInfo(dstId, extTextureMetaMap);
      const srcInfo = processor._resolveCopyTextureInfo(srcId, extTextureMetaMap);
      if (!dstInfo || !srcInfo) {
        processor._copyTextureStats.missing += 1;
        return {
          status: 'missing',
          error: `CopyTexture: unknown texture ${!dstInfo ? dstId : srcId}`,
        };
      }
      if (
        (srcInfo.texture && srcInfo.texture.destroyed === true) ||
        (dstInfo.texture && dstInfo.texture.destroyed === true)
      ) {
        processor._copyTextureStats.missing += 1;
        return {
          status: 'missing',
          error: `CopyTexture: destroyed texture ${srcInfo.texture && srcInfo.texture.destroyed === true ? srcId : dstId}`,
        };
      }

      let copyParams;
      if (isTranscode) {
        const transcodeApi = this._getTextureCopyTranscodeApi();
        if (!transcodeApi || typeof transcodeApi.planTextureCopyTranscode !== 'function') {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: transcode helper unavailable',
          };
        }
        const maxBufferSize =
          processor.device &&
          processor.device.limits &&
          typeof processor.device.limits.maxBufferSize === 'number'
            ? processor.device.limits.maxBufferSize
            : 0;
        const planned = transcodeApi.planTextureCopyTranscode(
          dstInfo,
          srcInfo,
          {
            dstId,
            srcId,
            dstMip,
            srcMip,
            dstX,
            dstY,
            dstZ,
            srcX,
            srcY,
            srcZ,
            width,
            height,
            depthOrArrayLayers,
            reserved,
          },
          maxBufferSize > 0 ? { maxBufferSize } : null
        );
        if (planned.status === 'noop') {
          processor._copyTextureStats.noop += 1;
          return { status: 'noop' };
        }
        if (planned.status !== 'valid' || !planned.plan) {
          if (planned.status === 'missing') {
            processor._copyTextureStats.missing += 1;
          } else {
            processor._copyTextureStats.invalid += 1;
          }
          return {
            status: planned.status || 'invalid',
            error: planned.error || 'CopyTexture: invalid block reinterpretation',
          };
        }
        const p = planned.plan;
        copyParams = {
          transcode: true,
          srcTexture: srcInfo.texture,
          dstTexture: dstInfo.texture,
          dstTextureId: dstId,
          srcMip,
          dstMip,
          srcX,
          srcY,
          srcZ,
          dstX,
          dstY,
          dstZ,
          width: p.srcWidth,
          height: p.srcHeight,
          dstWidth: p.dstWidth,
          dstHeight: p.dstHeight,
          depthOrArrayLayers: p.depthOrArrayLayers,
          bytesPerRow: p.bytesPerRow,
          rowsPerImage: p.rowsPerImage,
          requiredBytes: p.requiredBytes,
        };
      } else {
        if (
          dstInfo.dimension !== srcInfo.dimension ||
          (dstInfo.dimension !== '2d' && dstInfo.dimension !== '3d') ||
          dstInfo.promoted1D ||
          srcInfo.promoted1D ||
          dstInfo.bc3dFallback ||
          srcInfo.bc3dFallback
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: textures are not both 2D or both 3D',
          };
        }

        const dstBaseFmt = TEXTURE_SRGB_TO_LINEAR[dstInfo.format] || dstInfo.format;
        const srcBaseFmt = TEXTURE_SRGB_TO_LINEAR[srcInfo.format] || srcInfo.format;
        if (!dstBaseFmt || dstBaseFmt !== srcBaseFmt || dstInfo.sampleCount !== srcInfo.sampleCount) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: formats or sample counts are not copy-compatible',
          };
        }

        if (typeof srcInfo.usage === 'number' && srcInfo.usage !== 0 && (srcInfo.usage & TEXTURE_USAGE.COPY_SRC) === 0) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: `CopyTexture: source texture ${srcId} lacks COPY_SRC usage`,
          };
        }
        if (typeof dstInfo.usage === 'number' && dstInfo.usage !== 0 && (dstInfo.usage & TEXTURE_USAGE.COPY_DST) === 0) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: `CopyTexture: destination texture ${dstId} lacks COPY_DST usage`,
          };
        }

        if (srcMip >= srcInfo.mipLevelCount || dstMip >= dstInfo.mipLevelCount) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: mip level out of range',
          };
        }

        if (width === 0 || height === 0 || depthOrArrayLayers === 0) {
          processor._copyTextureStats.noop += 1;
          return { status: 'noop' };
        }

        const isCompressed = (this._textureBlockFormatBytes[dstInfo.format] || 0) > 0;
        const bw = isCompressed ? 4 : 1;
        const bh = isCompressed ? 4 : 1;
        const is3D = dstInfo.dimension === '3d';

        const sw = roundUpToBlock(computeMipDim(srcInfo.width, srcMip), bw);
        const sh = roundUpToBlock(computeMipDim(srcInfo.height, srcMip), bh);
        const dw = roundUpToBlock(computeMipDim(dstInfo.width, dstMip), bw);
        const dh = roundUpToBlock(computeMipDim(dstInfo.height, dstMip), bh);
        const sd = is3D ? computeMipDim(srcInfo.depthOrArrayLayers, srcMip) : srcInfo.depthOrArrayLayers;
        const dd = is3D ? computeMipDim(dstInfo.depthOrArrayLayers, dstMip) : dstInfo.depthOrArrayLayers;

        if (
          srcX + width > sw ||
          srcY + height > sh ||
          srcZ + depthOrArrayLayers > sd ||
          dstX + width > dw ||
          dstY + height > dh ||
          dstZ + depthOrArrayLayers > dd
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: region out of range',
          };
        }

        if (
          (bw > 1 && (srcX % bw !== 0 || dstX % bw !== 0 || width % bw !== 0)) ||
          (bh > 1 && (srcY % bh !== 0 || dstY % bh !== 0 || height % bh !== 0))
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: compressed region is not block aligned',
          };
        }

        const sameTexture =
          srcId === dstId ||
          (srcInfo.texture !== undefined &&
            srcInfo.texture !== null &&
            srcInfo.texture === dstInfo.texture);
        if (sameTexture && srcMip === dstMip) {
          const layersOverlap =
            is3D ||
            (srcZ < dstZ + depthOrArrayLayers && dstZ < srcZ + depthOrArrayLayers);
          if (layersOverlap) {
            processor._copyTextureStats.invalid += 1;
            return {
              status: 'invalid',
              error: 'CopyTexture: overlapping same-texture subresource copy is forbidden by WebGPU',
            };
          }
        }

        const wholeOnly = this._clearTextureDepthStencilFormats.has(dstInfo.format) || dstInfo.sampleCount > 1;
        if (
          wholeOnly &&
          (width !== sw ||
            height !== sh ||
            depthOrArrayLayers !== sd ||
            sw !== dw ||
            sh !== dh ||
            sd !== dd ||
            srcX !== 0 ||
            srcY !== 0 ||
            srcZ !== 0 ||
            dstX !== 0 ||
            dstY !== 0 ||
            dstZ !== 0)
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: depth/stencil or multisampled textures are copied whole',
          };
        }

        copyParams = {
          srcTexture: srcInfo.texture,
          dstTexture: dstInfo.texture,
          dstTextureId: dstId,
          srcMip,
          dstMip,
          srcX,
          srcY,
          srcZ,
          dstX,
          dstY,
          dstZ,
          width,
          height,
          depthOrArrayLayers,
        };
      }

      // #2530: Mark destination texture dirty by CopyTexture, and flush any pending deferred clear
      // on either source or destination so the copy observes exact zeroed state and isn't wiped.
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.noteCopy === 'function'
      ) {
        const needsClearFlush = processor._textureClearTracker.noteCopy(dstId, srcId);
        if (needsClearFlush && typeof processor._flushPendingTextureClearsForIds === 'function') {
          processor._flushPendingTextureClearsForIds(srcId, dstId);
        }
      }

      // Selective flush: only flush _pendingEncoder when srcTexture or dstTexture actually has
      // pending staged uploads or GPU detiles on _pendingEncoder (never flush for unrelated textures;
      // preserves #2553/#2556 detile/write ordering invariants).
      if (processor._pendingEncoder && processor._hasPendingUploadCommands) {
        const srcPending = this.hasPendingEncoderUploadOrDetile(
          processor,
          processor._pendingEncoder,
          copyParams.srcTexture
        );
        const dstPending =
          !srcPending &&
          this.hasPendingEncoderUploadOrDetile(
            processor,
            processor._pendingEncoder,
            copyParams.dstTexture
          );
        if (srcPending || dstPending) {
          processor._flushPendingUploads(false);
        }
      }

      // If pass commands are already queued in this frame, enqueue the copy in stream order so any
      // open render/compute pass finishes before the copy runs on the frame's encoder.
      if (processor._passCommands.length > 0) {
        if (copyParams && copyParams.srcTexture) {
          this._queuedCopyTextures.add(copyParams.srcTexture);
        }
        if (copyParams && copyParams.dstTexture) {
          this._queuedCopyTextures.add(copyParams.dstTexture);
        }
        processor._passCommands.push({
          type: 'copyTexture',
          copyParams,
          _wgpuMeta: { kind: isTranscode ? 'CopyTextureTranscode' : 'CopyTexture' },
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
            if (liveEncoder) {
              processor._encodeCopyTextureOnEncoder(liveEncoder, copyParams);
            }
          },
        });
        processor._copyTextureStats.copied += 1;
        if (isTranscode) {
          processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
        }
        return { status: 'copied', queued: true, transcoded: isTranscode };
      }

      // No prior pass commands in this frame: batch onto _pendingEncoder instead of creating &
      // submitting a standalone CommandEncoder per copy. Track src/dst on _pendingEncoder so any
      // subsequent direct queue.writeTexture touching either texture flushes _pendingEncoder first.
      if (
        !processor.device ||
        typeof processor.device.createCommandEncoder !== 'function' ||
        !processor.device.queue ||
        typeof processor.device.queue.submit !== 'function'
      ) {
        processor._copyTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: 'CopyTexture: device lacks createCommandEncoder or queue.submit',
        };
      }
      try {
        if (typeof processor._ensurePendingEncoder === 'function') {
          const encoder = processor._ensurePendingEncoder();
          if (encoder) {
            processor._encodeCopyTextureOnEncoder(encoder, copyParams);
            processor._hasPendingUploadCommands = true;
            processor._hasPendingBatchedCopyOrClear = true;
            this.recordPendingEncoderCopyOrClearTexture(processor, encoder, copyParams.srcTexture);
            this.recordPendingEncoderCopyOrClearTexture(processor, encoder, copyParams.dstTexture);
            processor._copyTextureStats.copied += 1;
            processor._copyTextureStats.batched = (processor._copyTextureStats.batched || 0) + 1;
            if (isTranscode) {
              processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
            }
            return { status: 'copied', queued: false, batched: true, transcoded: isTranscode };
          }
        }
        const encoder = processor.device.createCommandEncoder();
        processor._encodeCopyTextureOnEncoder(encoder, copyParams);
        processor.device.queue.submit([encoder.finish()]);
        if (isTranscode && Array.isArray(processor._deferredGpuDestroys) && processor._deferredGpuDestroys.length > 0) {
          processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsDeferred);
        }
        processor._copyTextureStats.copied += 1;
        if (isTranscode) {
          processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
        }
        return { status: 'copied', queued: false, transcoded: isTranscode };
      } catch (err) {
        processor._copyTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `CopyTexture: ${String(err && err.message ? err.message : err)}`,
        };
      }
    };

    TargetProto.handleCopyTexture = function handleCopyTexture(processor, view, payloadOffset) {
      const result = processor._copyTextureFromView(view, payloadOffset);
      if ((result.status === 'invalid' || result.status === 'missing') && result.error) {
        processor._recordOpValidationError('CopyTexture', result.error);
      }
    };
  }

  const api = {
    installWgpuResourceDetileCopyOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceDetileCopyOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
