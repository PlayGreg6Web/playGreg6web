'use strict';

// Render-target pool management, transient memory trimming, memory-pressure
// reclamation, deferred GPU resource destruction, and stall-time VRAM reclaim
// extracted from web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceMemoryOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourceMemoryOps(TargetProto, deps) {
    const {
      ASYNC_DEFERRED_DESTROY_FLUSH_BYTES,
      DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES,
      HIGH_LIVE_VRAM_PRESSURE_BYTES,
      HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES,
      STALL_TEXTURE_CHURN_INTERVAL,
      STALL_VRAM_PRESSURE_BYTES,
      auxPoolTrimmer,
      toNonNegativeInt,
    } = deps;

    /**
     * Acquire a transient render-target texture + view from RenderTargetPool.
     *
     * @param {object} desc
     * @param {string} [label]
     */
    TargetProto.acquireRenderTarget = function acquireRenderTarget(processor, desc, label) {
      if (processor._destroyed) {
        throw new Error('WgpuCommandProcessor has been destroyed');
      }
      if (!processor.rtPool) {
        if (processor._rtPoolExplicitlyDisabled) {
          throw new Error('RenderTargetPool is disabled on this WgpuCommandProcessor');
        }
        const RtPoolCtor = this._resolveSubsystemCtor(
          processor._RenderTargetPoolCtor,
          'PlayGta6RenderTargetPool',
          'RenderTargetPool',
          './rt_pool.js'
        );
        if (!RtPoolCtor || !processor.device || typeof processor.device.createTexture !== 'function') {
          throw new Error(
            'RenderTargetPool unavailable; load ./rt_pool.js or inject rtPool'
          );
        }
        processor.rtPool = new RtPoolCtor({
          ...(processor._rtPoolOptions || {}),
          device: processor.device,
        });
        processor._ownsRtPool = true;
      }
      return processor.rtPool.acquire(desc, label);
    };

    /**
     * Release a previously acquired transient render-target back into RenderTargetPool
     * for same-frame aliasing or cross-frame reuse.
     *
     * @param {object | number} entry
     * @returns {boolean}
     */
    TargetProto.releaseRenderTarget = function releaseRenderTarget(processor, entry) {
      if (processor._destroyed || !processor.rtPool || processor.rtPool.isDestroyed) {
        return false;
      }
      return processor.rtPool.release(entry);
    };

    /**
     * W285: Aggressively reclaim idle oversized render targets (e.g. 4K Bink2 targets before
     * Main Menu / In-Game) when `rtPool.reclaimOversizedIdle` is supported.
     *
     * @param {number} [maxIdleFrames=2]
     * @returns {{ reclaimedCount: number, reclaimedBytes: number }}
     */
    TargetProto.reclaimOversizedRenderTargets = function reclaimOversizedRenderTargets(processor, maxIdleFrames = processor._oversizedRtReclaimIdleFrames) {
      if (
        processor._destroyed ||
        !processor.rtPool ||
        processor.rtPool.isDestroyed ||
        typeof processor.rtPool.reclaimOversizedIdle !== 'function'
      ) {
        return { reclaimedCount: 0, reclaimedBytes: 0 };
      }
      try {
        const result = processor.rtPool.reclaimOversizedIdle(maxIdleFrames);
        const reclaimedCount = toNonNegativeInt(result && result.reclaimedCount, 0);
        const reclaimedBytes = toNonNegativeInt(result && result.reclaimedBytes, 0);
        if (reclaimedBytes > 0) {
          processor._reclaimedOversizedBytes += reclaimedBytes;
        }
        return { reclaimedCount, reclaimedBytes };
      } catch (_) {
        return { reclaimedCount: 0, reclaimedBytes: 0 };
      }
    };

    /**
     * W332 / W319 / W285: Soft memory pressure & scene-transition transient memory trim.
     * Safely trims oversized idle staging slabs via `stagingPool.trimForSceneTransition?.()`
     * and reclaims unused / oversized idle render targets via `rtPool.reclaimUnused?.()` or
     * `rtPool.reclaimOversizedIdle?.()`, returning combined and per-subsystem reclaimed stats.
     *
     * @param {number | { maxIdleFrames?: number, stagingOptions?: object }} [options]
     * @returns {{
     *   reclaimedCount: number,
     *   reclaimedBytes: number,
     *   stagingReclaimedSlabs: number,
     *   stagingReclaimedBytes: number,
     *   rtReclaimedCount: number,
     *   rtReclaimedBytes: number,
     * }}
     */
    TargetProto.trimTransientMemory = function trimTransientMemory(processor, options = {}) {
      if (processor._destroyed) {
        return {
          reclaimedCount: 0,
          reclaimedBytes: 0,
          stagingReclaimedSlabs: 0,
          stagingReclaimedBytes: 0,
          rtReclaimedCount: 0,
          rtReclaimedBytes: 0,
        };
      }

      const opts =
        options && typeof options === 'object'
          ? options
          : typeof options === 'number' && Number.isFinite(options) && options >= 0
            ? { maxIdleFrames: Math.floor(options) }
            : {};
      const maxIdleFrames =
        opts.maxIdleFrames !== undefined &&
        typeof opts.maxIdleFrames === 'number' &&
        Number.isFinite(opts.maxIdleFrames) &&
        opts.maxIdleFrames >= 0
          ? Math.floor(opts.maxIdleFrames)
          : processor._oversizedRtReclaimIdleFrames;

      let stagingReclaimedSlabs = 0;
      let stagingReclaimedBytes = 0;
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.trimForSceneTransition === 'function'
      ) {
        try {
          const trimRes =
            opts.stagingOptions && typeof opts.stagingOptions === 'object'
              ? processor.stagingPool.trimForSceneTransition(opts.stagingOptions)
              : processor.stagingPool.trimForSceneTransition();
          stagingReclaimedSlabs = toNonNegativeInt(
            trimRes &&
              (trimRes.reclaimedSlabs !== undefined ? trimRes.reclaimedSlabs : trimRes.reclaimedCount),
            0
          );
          stagingReclaimedBytes = toNonNegativeInt(trimRes && trimRes.reclaimedBytes, 0);
          if (stagingReclaimedBytes > 0) {
            processor._stagingSceneTransitionTrimBytes += stagingReclaimedBytes;
          }
        } catch (_) {
          // Staging pool trim errors must never break scene transitions.
        }
      }

      // #2392: Also reclaim idle staging slabs on WgpuStagingPool (_stagingHelper) and forward
      // optional memory-pressure level to both _stagingHelper and resourceTable.
      if (processor._stagingHelper && !processor._stagingHelper._destroyed) {
        try {
          if (
            typeof opts.level === 'string' &&
            typeof processor._stagingHelper.onMemoryPressure === 'function'
          ) {
            const mpRes = processor._stagingHelper.onMemoryPressure(opts.level, {
              backingPool: null,
              hasPendingGpuDetile: Boolean(processor._hasPendingGpuDetile),
            });
            const hSlabs = toNonNegativeInt(mpRes && mpRes.slabsTrimmed, 0);
            const hBytes = toNonNegativeInt(mpRes && mpRes.bytesReclaimed, 0);
            stagingReclaimedSlabs += hSlabs;
            stagingReclaimedBytes += hBytes;
            if (hBytes > 0) {
              processor._stagingSceneTransitionTrimBytes += hBytes;
            }
          } else if (
            typeof processor._stagingHelper.trimIdleSlabs === 'function' &&
            (processor._stagingHelper.idleBytes > 0 ||
              (processor._stagingHelper._gpuDetileSrcBufferBytes > 0 && !processor._hasPendingGpuDetile) ||
              processor._stagingHelper._clearZeroBufferBytes > 0)
          ) {
            const targetBytes =
              typeof opts.stagingTargetBytes === 'number' && Number.isFinite(opts.stagingTargetBytes)
                ? Math.max(0, Math.floor(opts.stagingTargetBytes))
                : 0;
            const hRes = processor._stagingHelper.trimIdleSlabs(targetBytes, {
              backingPool: null,
              reclaimAuxBuffers: true,
              hasPendingGpuDetile: Boolean(processor._hasPendingGpuDetile),
            });
            const hSlabs = toNonNegativeInt(hRes && hRes.slabsTrimmed, 0);
            const hBytes = toNonNegativeInt(hRes && hRes.bytesReclaimed, 0);
            stagingReclaimedSlabs += hSlabs;
            stagingReclaimedBytes += hBytes;
            if (hBytes > 0) {
              processor._stagingSceneTransitionTrimBytes += hBytes;
            }
          }
        } catch (_) {
          // Staging helper trim errors must never break scene transitions.
        }
      }

      let rtReclaimedCount = 0;
      let rtReclaimedBytes = 0;
      if (processor.rtPool && !processor.rtPool.isDestroyed) {
        if (typeof processor.rtPool.reclaimUnused === 'function') {
          try {
            const rtRes = processor.rtPool.reclaimUnused(maxIdleFrames);
            rtReclaimedCount = toNonNegativeInt(
              rtRes && (rtRes.reclaimedCount !== undefined ? rtRes.reclaimedCount : rtRes.evictedCount),
              0
            );
            rtReclaimedBytes = toNonNegativeInt(
              rtRes && (rtRes.reclaimedBytes !== undefined ? rtRes.reclaimedBytes : rtRes.evictedBytes),
              0
            );
            if (rtReclaimedBytes > 0) {
              processor._reclaimedOversizedBytes += rtReclaimedBytes;
            }
          } catch (_) {
            // RT pool reclaimUnused errors must never break scene transitions.
          }
        } else if (typeof processor.rtPool.reclaimOversizedIdle === 'function') {
          const rtRes = processor.reclaimOversizedRenderTargets(maxIdleFrames);
          rtReclaimedCount = rtRes.reclaimedCount;
          rtReclaimedBytes = rtRes.reclaimedBytes;
        }
      }

      let scratchBytesReleased = 0;
      if (this._fallbackWriteScratch) {
        scratchBytesReleased += this._fallbackWriteScratch.byteLength;
        this._fallbackWriteScratch = null;
      }
      if (processor._directWriteScratch) {
        scratchBytesReleased += processor._directWriteScratch.byteLength;
        processor._directWriteScratch = null;
      }
      if (processor._cachedCmdBuffer && processor._cachedCmdBuffer.byteLength > 4 * 1024 * 1024) {
        scratchBytesReleased += processor._cachedCmdBuffer.byteLength;
        processor._cachedCmdBuffer = null;
        processor._cachedCmdView = null;
      }
      if (
        processor._transcodeScratchPool &&
        typeof processor._transcodeScratchPool.reset === 'function'
      ) {
        try {
          const retireFn = processor._isFrameOrBatchActive()
            ? (buf) => this._deferTranscodeScratchDestroy(processor, buf, buf && buf.size ? buf.size : 0)
            : null;
          processor._transcodeScratchPool.reset(retireFn);
        } catch (_) {
          // Ignore transcode scratch pool trim errors.
        }
      }
      if (processor.resourceTable && !processor.resourceTable._destroyed) {
        if (
          typeof opts.level === 'string' &&
          typeof processor.resourceTable.onMemoryPressure === 'function'
        ) {
          try {
            const rtMp = processor.resourceTable.onMemoryPressure(opts.level);
            scratchBytesReleased += toNonNegativeInt(rtMp && rtMp.scratchBytesReclaimed, 0);
          } catch (_) {
            // Ignore resourceTable pressure errors.
          }
        } else if (typeof processor.resourceTable.trimWriteScratch === 'function') {
          try {
            scratchBytesReleased += toNonNegativeInt(processor.resourceTable.trimWriteScratch(), 0);
          } catch (_) {
            // Ignore scratch trim errors.
          }
        }
      }

      // #1077: Reclaim evicted low-priority (and optionally stale) pipelines on scene transitions.
      if (processor.pipelineCache) {
        try {
          if (typeof processor.pipelineCache.evictLowPriority === 'function') {
            processor.pipelineCache.evictLowPriority();
          }
          if (
            typeof opts.pipelineMaxAgeMs === 'number' &&
            Number.isFinite(opts.pipelineMaxAgeMs) &&
            opts.pipelineMaxAgeMs >= 0 &&
            typeof processor.pipelineCache.evictOlderThan === 'function'
          ) {
            processor.pipelineCache.evictOlderThan(opts.pipelineMaxAgeMs);
          }
        } catch (_) {
          // Pipeline cache trimming must never disrupt scene transitions.
        }
      }

      // #1077: Trim replay shadow buffer copies down to 16 MiB during scene transitions.
      const shadowTrimTargetBytes = 16 * 1024 * 1024;
      if (
        processor.replayShadows &&
        typeof processor.replayShadows.trimToBytes === 'function' &&
        processor._shadowBufferBytes > shadowTrimTargetBytes
      ) {
        processor.replayShadows.trimToBytes(shadowTrimTargetBytes);
      }

      // #2419: Trim untracked auxiliary GPU pools (detileSrc, paddedBuffers, passAliasScratch).
      let auxReclaimedBytes = 0;
      let auxReclaimedCount = 0;
      if (auxPoolTrimmer && typeof auxPoolTrimmer.trimAuxGpuPools === 'function') {
        try {
          const auxRes = auxPoolTrimmer.trimAuxGpuPools(processor, opts);
          auxReclaimedBytes = toNonNegativeInt(auxRes && auxRes.reclaimedBytes, 0);
          auxReclaimedCount = toNonNegativeInt(auxRes && auxRes.reclaimedCount, 0);
        } catch (_) {
          // Aux pool trimming must never disrupt scene transitions.
        }
      }

      let deferredDestroysFlushed = 0;
      if (!processor._isFrameOrBatchActive()) {
        deferredDestroysFlushed += processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsImmediate);
        if (
          processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.flushDeferredDestroys === 'function'
        ) {
          try {
            deferredDestroysFlushed += toNonNegativeInt(processor.resourceTable.flushDeferredDestroys(), 0);
          } catch (_) {
            // Ignore resource table deferred destroy flush errors.
          }
        }
        if (processor.resourceRegistry && typeof processor.resourceRegistry.collect === 'function') {
          try {
            const regRes = processor.resourceRegistry.collect(true);
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
          } catch (_) {
            // Ignore resourceRegistry collect errors during scene transitions.
          }
        }
      } else if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.collectFenceDone === 'function'
      ) {
        try {
          const regRes = processor.resourceRegistry.collectFenceDone();
          deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
        } catch (_) {
          // Ignore resourceRegistry fence-done collect errors.
        }
      }

      const trimSummary = {
        reclaimedCount: rtReclaimedCount + stagingReclaimedSlabs + auxReclaimedCount,
        reclaimedBytes: rtReclaimedBytes + stagingReclaimedBytes + auxReclaimedBytes,
        stagingReclaimedSlabs,
        stagingReclaimedBytes,
        rtReclaimedCount,
        rtReclaimedBytes,
      };
      if (auxReclaimedBytes > 0 || auxReclaimedCount > 0) {
        trimSummary.auxReclaimedBytes = auxReclaimedBytes;
        trimSummary.auxReclaimedCount = auxReclaimedCount;
      }
      return trimSummary;
    };

    /**
     * W285 / W332: Mark an explicit scene transition (e.g. Intro Video -> Main Menu -> In-Game)
     * and immediately trim transient staging slabs & idle oversized render targets.
     *
     * @param {number} [maxIdleFrames=2]
     * @returns {{
     *   reclaimedCount: number,
     *   reclaimedBytes: number,
     *   stagingReclaimedSlabs: number,
     *   stagingReclaimedBytes: number,
     *   rtReclaimedCount: number,
     *   rtReclaimedBytes: number,
     * }}
     */
    TargetProto.notifySceneTransition = function notifySceneTransition(processor, maxIdleFrames = processor._oversizedRtReclaimIdleFrames) {
      processor._pendingSceneTransition = true;
      return processor.trimTransientMemory({ maxIdleFrames });
    };

    /**
     * #2392: Coordinate lossless GPU-process memory pressure across `_stagingHelper`,
     * `resourceTable`, `stagingPool`, `replayShadows`, and deferred GPU destroys.
     *
     * @param {object} processor
     * @param {'normal' | 'low' | 'moderate' | 'high' | 'critical'} level
     * @param {{ maxIdleFrames?: number }} [options]
     */
    TargetProto.onMemoryPressure = function onMemoryPressure(processor, level, options = {}) {
      if (!processor || processor._destroyed) {
        return {
          level: typeof level === 'string' ? level : 'normal',
          slabsTrimmed: 0,
          bytesReclaimed: 0,
          deferredDestroysFlushed: 0,
        };
      }
      const normalized =
        typeof level === 'string' ? level.trim().toLowerCase() : 'normal';
      let slabsTrimmed = 0;
      let bytesReclaimed = 0;
      let deferredDestroysFlushed = 0;

      if (normalized === 'high' || normalized === 'critical') {
        if (this._fallbackWriteScratch) {
          bytesReclaimed += this._fallbackWriteScratch.byteLength;
          this._fallbackWriteScratch = null;
        }
        if (processor._directWriteScratch) {
          bytesReclaimed += processor._directWriteScratch.byteLength;
          processor._directWriteScratch = null;
        }
        if (processor._cachedCmdBuffer && processor._cachedCmdBuffer.byteLength > 4 * 1024 * 1024) {
          bytesReclaimed += processor._cachedCmdBuffer.byteLength;
          processor._cachedCmdBuffer = null;
          processor._cachedCmdView = null;
        }
        if (
          processor._transcodeScratchPool &&
          typeof processor._transcodeScratchPool.reset === 'function'
        ) {
          try {
            const st =
              typeof processor._transcodeScratchPool.getStats === 'function'
                ? processor._transcodeScratchPool.getStats()
                : null;
            const poolBytes = toNonNegativeInt(st && st.totalBytes, 0);
            const activeFrame =
              typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
            const retireFn = activeFrame
              ? (buf) => this._deferTranscodeScratchDestroy(processor, buf, buf && buf.size ? buf.size : 0)
              : null;
            processor._transcodeScratchPool.reset(retireFn);
            bytesReclaimed += poolBytes;
          } catch (_) {
            // Ignore transcode scratch pool pressure errors.
          }
        }
      }

      if (
        processor._stagingHelper &&
        !processor._stagingHelper._destroyed &&
        typeof processor._stagingHelper.onMemoryPressure === 'function'
      ) {
        const res = processor._stagingHelper.onMemoryPressure(normalized, {
          backingPool: processor.stagingPool || null,
          hasPendingGpuDetile: Boolean(processor._hasPendingGpuDetile),
        });
        slabsTrimmed += toNonNegativeInt(res && res.slabsTrimmed, 0);
        bytesReclaimed += toNonNegativeInt(res && res.bytesReclaimed, 0);
      }

      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        (normalized === 'moderate' || normalized === 'high' || normalized === 'critical')
      ) {
        try {
          if (typeof processor.rtPool.onMemoryPressure === 'function') {
            const rtPoolRes = processor.rtPool.onMemoryPressure(normalized);
            const rtBytes = toNonNegativeInt(rtPoolRes && rtPoolRes.reclaimedBytes, 0);
            bytesReclaimed += rtBytes;
            if (rtBytes > 0) {
              processor._reclaimedOversizedBytes += rtBytes;
            }
          } else if (typeof processor.rtPool.reclaimUnused === 'function') {
            const rtPoolRes = processor.rtPool.reclaimUnused(normalized === 'critical' ? 0 : 1);
            const rtBytes = toNonNegativeInt(
              rtPoolRes && (rtPoolRes.reclaimedBytes !== undefined ? rtPoolRes.reclaimedBytes : rtPoolRes.evictedBytes),
              0
            );
            bytesReclaimed += rtBytes;
            if (rtBytes > 0) {
              processor._reclaimedOversizedBytes += rtBytes;
            }
          }
        } catch (_) {
          // Ignore RT pool pressure errors.
        }
      }

      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.onMemoryPressure === 'function'
      ) {
        const rtRes = processor.resourceTable.onMemoryPressure(normalized);
        bytesReclaimed += toNonNegativeInt(rtRes && rtRes.scratchBytesReclaimed, 0);
        deferredDestroysFlushed += toNonNegativeInt(rtRes && rtRes.deferredDestroysFlushed, 0);
      }

      if (
        processor.replayShadows &&
        (normalized === 'moderate' || normalized === 'high' || normalized === 'critical')
      ) {
        if (typeof processor.replayShadows.onMemoryPressure === 'function') {
          const sRes = processor.replayShadows.onMemoryPressure(normalized);
          bytesReclaimed += toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
        } else if (typeof processor.replayShadows.trimToBytes === 'function') {
          const maxTotal =
            typeof processor._shadowBufferTotalMaxBytes === 'number' && processor._shadowBufferTotalMaxBytes > 0
              ? processor._shadowBufferTotalMaxBytes
              : 64 * 1024 * 1024;
          const shadowTarget =
            normalized === 'critical'
              ? 0
              : normalized === 'high'
                ? Math.floor(maxTotal * 0.25)
                : Math.floor(maxTotal * 0.5);
          const sRes = processor.replayShadows.trimToBytes(shadowTarget);
          bytesReclaimed += toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
        }
      }

      if (
        auxPoolTrimmer &&
        typeof auxPoolTrimmer.trimAuxGpuPools === 'function' &&
        (normalized === 'moderate' || normalized === 'high' || normalized === 'critical')
      ) {
        try {
          const auxRes = auxPoolTrimmer.trimAuxGpuPools(processor, { level: normalized });
          bytesReclaimed += toNonNegativeInt(auxRes && auxRes.reclaimedBytes, 0);
        } catch (_) {
          // Ignore aux pool pressure errors.
        }
      }

      const frameActive =
        typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
      if (processor.resourceRegistry) {
        try {
          if (typeof processor.resourceRegistry.onMemoryPressure === 'function') {
            const regRes = processor.resourceRegistry.onMemoryPressure(normalized, {
              force: normalized === 'critical' && !frameActive,
            });
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
            bytesReclaimed += toNonNegativeInt(regRes && regRes.freedBytes, 0);
          } else if (typeof processor.resourceRegistry.collect === 'function') {
            const regRes = processor.resourceRegistry.collect(normalized === 'critical' && !frameActive);
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
            bytesReclaimed += toNonNegativeInt(regRes && regRes.freedBytes, 0);
          }
        } catch (_) {
          // Ignore resourceRegistry pressure errors.
        }
      }

      if (
        (normalized === 'high' || normalized === 'critical') &&
        !frameActive &&
        typeof processor._drainDeferredGpuDestroys === 'function'
      ) {
        deferredDestroysFlushed += toNonNegativeInt(
          processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsImmediate),
          0
        );
      }

      return {
        level: normalized,
        slabsTrimmed,
        bytesReclaimed,
        deferredDestroysFlushed,
      };
    };

    TargetProto.isFrameOrBatchActive = function isFrameOrBatchActive(processor) {
      return Boolean(
        processor._pendingEncoder !== null ||
          (Array.isArray(processor._passCommands) && processor._passCommands.length > 0) ||
          processor._frameBegunForIndex >= 0
      );
    };

    TargetProto.retireOrDestroyGpuResource = function retireOrDestroyGpuResource(processor, resource, byteSize = 0) {
      if (!resource || typeof resource.destroy !== 'function') {
        return;
      }
      const recordedBytes =
        byteSize > 0
          ? byteSize
          : processor._deferredResourceBytes !== null
            ? processor._deferredResourceBytes.get(resource) || 0
            : 0;
      if (recordedBytes > 0 && processor._deferredResourceBytes !== null) {
        processor._deferredResourceBytes.set(resource, recordedBytes);
      }
      if (processor._isFrameOrBatchActive()) {
        if (
          !processor._inFlightDeferredDestroys.has(resource) &&
          !processor._deferredGpuDestroysSet.has(resource)
        ) {
          processor._deferredGpuDestroysSet.add(resource);
          processor._deferredGpuDestroys.push(resource);
          if (recordedBytes > 0) {
            processor._pendingDeferredDestroyBytes += recordedBytes;
            processor._queuedDeferredDestroyBytes =
              (typeof processor._queuedDeferredDestroyBytes === 'number'
                ? processor._queuedDeferredDestroyBytes
                : 0) + recordedBytes;
          }
          // W371 / #1077: Prevent unbounded pre-present deferred-destroy accumulation during
          // long loading bursts where many buffers/textures are overwritten before Present.
          // Under high live VRAM (>= 1 GiB), tighten the high-water byte cap to 64 MiB so
          // churned world-streaming textures are destroyed promptly instead of ballooning peak VRAM.
          // Measure only queued (not already in-flight) deferred-destroy bytes so resources
          // already submitted to a GPU fence do not trigger repeated redundant high-water flushes
          // on every subsequent destroy, and throttle mid-frame flushes (while passCommands are
          // non-empty and drain cannot run yet) to once per effectiveMaxDestroyBytes delta.
          const liveVramBytes =
            (typeof processor._liveTextureBytes === 'number' ? processor._liveTextureBytes : 0) +
            (typeof processor._liveBufferBytes === 'number' ? processor._liveBufferBytes : 0);
          const underHighLiveVram = liveVramBytes >= HIGH_LIVE_VRAM_PRESSURE_BYTES;
          const effectiveMaxDestroyBytes = underHighLiveVram
            ? Math.min(processor._maxDeferredGpuDestroyBytes, HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES)
            : processor._maxDeferredGpuDestroyBytes;
          const queuedDeferredBytes =
            typeof processor._queuedDeferredDestroyBytes === 'number'
              ? processor._queuedDeferredDestroyBytes
              : processor._pendingDeferredDestroyBytes;
          const hasPassCommands =
            Array.isArray(processor._passCommands) && processor._passCommands.length > 0;
          if (
            processor._deferredGpuDestroys.length >= processor._maxDeferredGpuDestroys ||
            queuedDeferredBytes >= effectiveMaxDestroyBytes
          ) {
            if (processor._pendingEncoder !== null && !processor._hasPendingUploadCommands) {
              processor._pendingEncoder = null;
            }
            if (processor._pendingEncoder !== null && processor._hasPendingUploadCommands) {
              const lastMidFrameFlushBytes =
                typeof processor._lastMidFrameDeferredFlushBytes === 'number'
                  ? processor._lastMidFrameDeferredFlushBytes
                  : 0;
              const shouldFlushMidFrame =
                !hasPassCommands ||
                queuedDeferredBytes - lastMidFrameFlushBytes >= effectiveMaxDestroyBytes;
              if (shouldFlushMidFrame) {
                processor._deferredHighWaterFlushes += 1;
                if (hasPassCommands) {
                  processor._lastMidFrameDeferredFlushBytes = queuedDeferredBytes;
                }
                processor._flushPendingUploads(false);
                if (processor._pendingEncoder === null && !hasPassCommands) {
                  processor._drainDeferredGpuDestroys();
                }
              }
            } else if (processor._pendingEncoder === null && !hasPassCommands) {
              processor._deferredHighWaterFlushes += 1;
              processor._drainDeferredGpuDestroys();
            }
            if (underHighLiveVram) {
              if (this._fallbackWriteScratch) {
                this._fallbackWriteScratch = null;
              }
              if (
                processor.replayShadows &&
                typeof processor.replayShadows.trimToBytes === 'function' &&
                processor.replayShadows.totalBytes > 16 * 1024 * 1024
              ) {
                processor.replayShadows.trimToBytes(16 * 1024 * 1024);
              }
            }
          }
          // #2419 / #663: Proactive async queue.onSubmittedWorkDone() flush whenever the deferred
          // destroy backlog exceeds 128 MiB (even while pass commands are still awaiting Present),
          // so freed 3D-world textures/buffers are destroyed immediately once the GPU finishes
          // the submitted batch instead of sitting stranded across slow scene-entry frames.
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
        resource.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device resources.
      }
    };

    TargetProto._maybeScheduleAsyncDeferredDestroyFlush = function _maybeScheduleAsyncDeferredDestroyFlush(processor) {
      if (
        !processor ||
        processor._destroyed ||
        processor._deviceLost ||
        processor._deviceRecovering ||
        !processor.device ||
        processor._asyncDeferredDestroyFlushInFlight === true
      ) {
        return false;
      }
      if (
        !Array.isArray(processor._deferredGpuDestroys) ||
        processor._deferredGpuDestroys.length === 0 ||
        processor._pendingDeferredDestroyBytes <= ASYNC_DEFERRED_DESTROY_FLUSH_BYTES
      ) {
        return false;
      }
      if (
        processor._pendingEncoder !== null &&
        processor._hasPendingUploadCommands &&
        (!Array.isArray(processor._passCommands) || processor._passCommands.length === 0) &&
        typeof processor._flushPendingUploads === 'function'
      ) {
        processor._flushPendingUploads(false);
      }
      if (processor._deferredGpuDestroys.length === 0) {
        return false;
      }

      let workDonePromise = null;
      if (typeof processor._getWorkDoneFence === 'function') {
        workDonePromise = processor._getWorkDoneFence();
      } else {
        let queue = null;
        try {
          queue = processor.device ? processor.device.queue : null;
        } catch (err) {
          if (typeof processor._noteWorkDoneFenceFailure === 'function') {
            processor._noteWorkDoneFenceFailure(err);
          }
          return false;
        }
        if (!queue || typeof queue.onSubmittedWorkDone !== 'function') {
          return false;
        }
        try {
          workDonePromise = queue.onSubmittedWorkDone();
        } catch (err) {
          if (typeof processor._noteWorkDoneFenceFailure === 'function') {
            processor._noteWorkDoneFenceFailure(err);
          }
          return false;
        }
      }
      if (!workDonePromise || typeof workDonePromise.then !== 'function') {
        return false;
      }

      const batch = processor._deferredGpuDestroys;
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;
      for (let i = 0; i < batch.length; i += 1) {
        const res = batch[i];
        if (res) {
          processor._inFlightDeferredDestroys.add(res);
        }
      }

      processor._asyncDeferredDestroyFlushInFlight = true;
      processor._deferredHighWaterFlushes =
        (typeof processor._deferredHighWaterFlushes === 'number'
          ? processor._deferredHighWaterFlushes
          : 0) + 1;
      const deviceGen = processor._deviceGeneration;

      const finalize = () => {
        if (processor._deviceGeneration === deviceGen) {
          processor._asyncDeferredDestroyFlushInFlight = false;
        }
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          if (!processor._inFlightDeferredDestroys.delete(res)) {
            continue;
          }
          processor._decrementDeferredDestroyBytes(res);
          if (res && typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Ignore teardown errors after device loss or duplicate destroy.
            }
          }
          processor._deferredDestroyCount += 1;
        }
        if (
          processor._inFlightDeferredDestroys.size === 0 &&
          processor._deferredGpuDestroys.length === 0
        ) {
          processor._pendingDeferredDestroyBytes = 0;
        }
        if (
          !processor._destroyed &&
          !processor._deviceLost &&
          !processor._deviceRecovering &&
          processor._deviceGeneration === deviceGen &&
          processor._pendingDeferredDestroyBytes > ASYNC_DEFERRED_DESTROY_FLUSH_BYTES &&
          Array.isArray(processor._deferredGpuDestroys) &&
          processor._deferredGpuDestroys.length > 0
        ) {
          this._maybeScheduleAsyncDeferredDestroyFlush(processor);
        }
      };

      Promise.resolve(workDonePromise)
        .then(finalize, finalize)
        .catch(() => {});
      return true;
    };

    TargetProto.decrementDeferredDestroyBytes = function decrementDeferredDestroyBytes(processor, res) {
      if (!res || processor._deferredResourceBytes === null) {
        return;
      }
      const bytes = processor._deferredResourceBytes.get(res) || 0;
      if (bytes > 0) {
        processor._pendingDeferredDestroyBytes = Math.max(0, processor._pendingDeferredDestroyBytes - bytes);
      }
    };

    TargetProto.drainDeferredGpuDestroys = function drainDeferredGpuDestroys(processor, workDoneFence = null, { immediate = false } = {}) {
      if (!Array.isArray(processor._deferredGpuDestroys) || processor._deferredGpuDestroys.length === 0) {
        return 0;
      }
      const batch = processor._deferredGpuDestroys;
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;

      if (immediate) {
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          processor._inFlightDeferredDestroys.delete(res);
          processor._decrementDeferredDestroyBytes(res);
          if (res && typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Destroying objects on a lost or torn-down device is safe to ignore.
            }
          }
          processor._deferredDestroyCount += 1;
        }
        if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
          processor._pendingDeferredDestroyBytes = 0;
        }
        return batch.length;
      }

      let fence = workDoneFence;
      if (!fence || typeof fence.then !== 'function') {
        fence = processor._getWorkDoneFence();
      }
      if (fence && typeof fence.then === 'function') {
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          if (res) {
            processor._inFlightDeferredDestroys.add(res);
          }
        }
        const finalize = () => {
          for (let i = 0; i < batch.length; i += 1) {
            const res = batch[i];
            if (!processor._inFlightDeferredDestroys.delete(res)) {
              continue;
            }
            processor._decrementDeferredDestroyBytes(res);
            if (res && typeof res.destroy === 'function') {
              try {
                res.destroy();
              } catch (_) {
                // Ignore teardown errors after device loss or duplicate destroy.
              }
            }
            processor._deferredDestroyCount += 1;
          }
          if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
            processor._pendingDeferredDestroyBytes = 0;
          }
        };
        Promise.resolve(fence)
          .then(finalize, finalize)
          .catch(() => {});
        return batch.length;
      }

      for (let i = 0; i < batch.length; i += 1) {
        const res = batch[i];
        processor._inFlightDeferredDestroys.delete(res);
        processor._decrementDeferredDestroyBytes(res);
        if (res && typeof res.destroy === 'function') {
          try {
            res.destroy();
          } catch (_) {
            // Ignore teardown errors after device loss or duplicate destroy.
          }
        }
        processor._deferredDestroyCount += 1;
      }
      if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
        processor._pendingDeferredDestroyBytes = 0;
      }
      return batch.length;
    };

    /**
     * Publicly flush deferred GPU destroys (fence-gated by default, or immediate when requested).
     */
    TargetProto.flushDeferredDestroys = function flushDeferredDestroys(processor, options = {}) {
      const immediate = Boolean(options && options.immediate === true);
      let count = 0;
      if (immediate) {
        const before = processor._deferredDestroyCount;
        processor._flushAllDeferredGpuDestroysImmediate();
        count += Math.max(0, processor._deferredDestroyCount - before);
        if (
          processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.flushDeferredDestroys === 'function'
        ) {
          count += toNonNegativeInt(processor.resourceTable.flushDeferredDestroys(), 0);
        }
        return count;
      }
      count += processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsDeferred);
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.endFrame === 'function' &&
        !processor._isFrameOrBatchActive()
      ) {
        processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
      }
      return count;
    };

    TargetProto._hasUnsealedRegistryRetirements = function _hasUnsealedRegistryRetirements(registry) {
      if (!registry || typeof registry !== 'object') {
        return false;
      }
      const pending = registry._pendingRetire;
      if (Array.isArray(pending)) {
        for (let i = 0; i < pending.length; i += 1) {
          const entry = pending[i];
          if (entry && !entry.destroyed && !entry.hasFence) {
            return true;
          }
        }
        return false;
      }
      return typeof registry._pendingRetireBytes === 'number' && registry._pendingRetireBytes > 0;
    };

    /**
     * Lossless stall-time VRAM reclamation (#1077 / #2419 / #663):
     * During long world-loading stretches with high texture churn and no `Present` calls,
     * proactively flush pending GPU uploads, fence-seal unsealed registry retirements via
     * `onSubmittedWorkDone` so `collectFenceDone()` runs automatically when GPU work finishes,
     * drain deferred destroys, reclaim idle pooled render targets, and under >= 1.25 GiB
     * pressure trim replay shadows. Never drops mip levels, downscales, or destroys live textures.
     *
     * @param {object} processor
     * @param {{ force?: boolean, pressureBytes?: number }} [options]
     */
    TargetProto.reclaimStallTimeVram = function reclaimStallTimeVram(processor, options = null) {
      if (!processor || processor._destroyed) {
        return {
          triggered: false,
          underPressure: false,
          directDrained: 0,
          registrySealed: false,
          registryDestroyed: 0,
          rtReclaimedBytes: 0,
          shadowReclaimedBytes: 0,
        };
      }

      const opts = options && typeof options === 'object' ? options : null;
      const liveTexBytes =
        typeof processor._liveTextureBytes === 'number' && processor._liveTextureBytes > 0
          ? processor._liveTextureBytes
          : 0;
      const pendingDirectBytes =
        typeof processor._pendingDeferredDestroyBytes === 'number' &&
        processor._pendingDeferredDestroyBytes > 0
          ? processor._pendingDeferredDestroyBytes
          : 0;
      const pendingRegistryBytes =
        processor.resourceRegistry &&
        typeof processor.resourceRegistry._pendingRetireBytes === 'number' &&
        processor.resourceRegistry._pendingRetireBytes > 0
          ? processor.resourceRegistry._pendingRetireBytes
          : 0;
      const pendingTableBytes =
        processor.resourceTable &&
        typeof processor.resourceTable._pendingDeferredDestroyBytes === 'number' &&
        processor.resourceTable._pendingDeferredDestroyBytes > 0
          ? processor.resourceTable._pendingDeferredDestroyBytes
          : 0;
      const deferredDestroyBytes = pendingDirectBytes + pendingRegistryBytes + pendingTableBytes;
      const pressureThreshold =
        opts && typeof opts.pressureBytes === 'number' && opts.pressureBytes > 0
          ? opts.pressureBytes
          : typeof processor._stallVramPressureBytes === 'number' &&
              processor._stallVramPressureBytes > 0
            ? processor._stallVramPressureBytes
            : STALL_VRAM_PRESSURE_BYTES;
      const underPressure = liveTexBytes + deferredDestroyBytes >= pressureThreshold;

      let registryDestroyed = 0;
      if (
        processor.resourceRegistry &&
        processor.resourceRegistry._hasFenceDonePending &&
        typeof processor.resourceRegistry.collectFenceDone === 'function'
      ) {
        try {
          const doneRes = processor.resourceRegistry.collectFenceDone();
          registryDestroyed += toNonNegativeInt(doneRes && doneRes.destroyedCount, 0);
        } catch (_) {
          // Ignore fence-done sweep errors.
        }
      }

      const inPass = Array.isArray(processor._passCommands) && processor._passCommands.length > 0;
      if (inPass) {
        return {
          triggered: registryDestroyed > 0,
          underPressure,
          directDrained: 0,
          registrySealed: false,
          registryDestroyed,
          rtReclaimedBytes: 0,
          shadowReclaimedBytes: 0,
        };
      }

      if (processor._pendingEncoder !== null && !processor._hasPendingUploadCommands) {
        processor._pendingEncoder = null;
      } else if (
        processor._pendingEncoder !== null &&
        processor._hasPendingUploadCommands &&
        typeof processor._flushPendingUploads === 'function'
      ) {
        processor._flushPendingUploads(false);
      }

      const hasDirectPending =
        Array.isArray(processor._deferredGpuDestroys) && processor._deferredGpuDestroys.length > 0;
      const hasRegistryUnsealed = Boolean(
        processor.resourceRegistry &&
          typeof processor.resourceRegistry.endFrame === 'function' &&
          this._hasUnsealedRegistryRetirements(processor.resourceRegistry)
      );
      const hasTablePending = Boolean(
        processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.endFrame === 'function' &&
          (pendingTableBytes > 0 ||
            (Array.isArray(processor.resourceTable._deferredDestroys) &&
              processor.resourceTable._deferredDestroys.length > 0))
      );

      let fence = null;
      if (
        (hasDirectPending || hasRegistryUnsealed || hasTablePending || Boolean(opts && opts.force)) &&
        typeof processor._getWorkDoneFence === 'function'
      ) {
        fence = processor._getWorkDoneFence();
      }

      let directDrained = 0;
      if (hasDirectPending && typeof processor._drainDeferredGpuDestroys === 'function') {
        directDrained = toNonNegativeInt(
          processor._drainDeferredGpuDestroys(
            fence,
            fence === null ? this._drainDeferredOptsImmediate : this._drainDeferredOptsDeferred
          ),
          0
        );
      }

      let registrySealed = false;
      if (hasRegistryUnsealed) {
        try {
          processor.resourceRegistry.endFrame(fence);
          registrySealed = true;
          if (fence && typeof fence.then === 'function') {
            const sweepFenceDone = () => {
              if (
                !processor._destroyed &&
                processor.resourceRegistry &&
                typeof processor.resourceRegistry.collectFenceDone === 'function'
              ) {
                try {
                  processor.resourceRegistry.collectFenceDone();
                } catch (_) {
                  // Ignore fence-done sweep errors after teardown or device loss.
                }
              }
            };
            if (fence instanceof Promise) {
              fence.then(sweepFenceDone, sweepFenceDone);
            } else {
              Promise.resolve(fence)
                .then(() => Promise.resolve())
                .then(sweepFenceDone, sweepFenceDone);
            }
          }
        } catch (_) {
          // Ignore registry fence-seal errors.
        }
      }

      if (hasTablePending) {
        try {
          processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
        } catch (_) {
          // Ignore resourceTable fence-drain errors.
        }
      }

      let rtReclaimedBytes = 0;
      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.reclaimUnused === 'function'
      ) {
        try {
          const idleFrames = underPressure
            ? 0
            : typeof processor._oversizedRtReclaimIdleFrames === 'number'
              ? processor._oversizedRtReclaimIdleFrames
              : DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES;
          const rtRes = processor.rtPool.reclaimUnused(idleFrames);
          rtReclaimedBytes = toNonNegativeInt(
            rtRes &&
              (rtRes.reclaimedBytes !== undefined ? rtRes.reclaimedBytes : rtRes.evictedBytes),
            0
          );
          if (rtReclaimedBytes > 0) {
            processor._reclaimedOversizedBytes =
              (typeof processor._reclaimedOversizedBytes === 'number'
                ? processor._reclaimedOversizedBytes
                : 0) + rtReclaimedBytes;
          }
        } catch (_) {
          // Ignore RT pool reclaim errors.
        }
      }

      let shadowReclaimedBytes = 0;
      if (underPressure) {
        if (processor._textureReusePool && !processor._textureReusePool._destroyed && typeof processor._textureReusePool.trimToBytes === 'function') {
          try { processor._textureReusePool.trimToBytes(0); } catch (_) {}
        }
        if (this._fallbackWriteScratch) {
          this._fallbackWriteScratch = null;
        }
        if (processor.replayShadows) {
          try {
            if (typeof processor.replayShadows.onMemoryPressure === 'function') {
              const sRes = processor.replayShadows.onMemoryPressure('high');
              shadowReclaimedBytes = toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
            } else if (
              typeof processor.replayShadows.trimToBytes === 'function' &&
              processor.replayShadows.totalBytes > 16 * 1024 * 1024
            ) {
              const sRes = processor.replayShadows.trimToBytes(16 * 1024 * 1024);
              shadowReclaimedBytes = toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
            }
          } catch (_) {
            // Ignore replay shadow trim errors.
          }
        }
      }

      processor._stallVramReclaimPasses =
        (typeof processor._stallVramReclaimPasses === 'number'
          ? processor._stallVramReclaimPasses
          : 0) + 1;
      if (underPressure && (directDrained > 0 || registrySealed || hasTablePending)) {
        processor._deferredHighWaterFlushes =
          (typeof processor._deferredHighWaterFlushes === 'number'
            ? processor._deferredHighWaterFlushes
            : 0) + 1;
      }

      return {
        triggered: true,
        underPressure,
        directDrained,
        registrySealed,
        registryDestroyed,
        rtReclaimedBytes,
        shadowReclaimedBytes,
      };
    };

    /**
     * Zero-alloc hot-path check invoked on texture create/destroy during loading stalls.
     */
    TargetProto.maybeReclaimStallTimeVram = function maybeReclaimStallTimeVram(processor) {
      if (!processor || processor._destroyed) {
        return null;
      }
      const nextOps =
        (typeof processor._stallTextureChurnOps === 'number'
          ? processor._stallTextureChurnOps
          : 0) + 1;
      processor._stallTextureChurnOps = nextOps;

      const liveTexBytes =
        typeof processor._liveTextureBytes === 'number' && processor._liveTextureBytes > 0
          ? processor._liveTextureBytes
          : 0;
      const queuedDirectBytes =
        typeof processor._queuedDeferredDestroyBytes === 'number'
          ? Math.max(0, processor._queuedDeferredDestroyBytes)
          : typeof processor._pendingDeferredDestroyBytes === 'number' &&
              processor._pendingDeferredDestroyBytes > 0
            ? processor._pendingDeferredDestroyBytes
            : 0;
      const pendingRegistryBytes =
        processor.resourceRegistry &&
        typeof processor.resourceRegistry._pendingRetireBytes === 'number' &&
        processor.resourceRegistry._pendingRetireBytes > 0
          ? processor.resourceRegistry._pendingRetireBytes
          : 0;
      const pendingTableBytes =
        processor.resourceTable &&
        typeof processor.resourceTable._pendingDeferredDestroyBytes === 'number' &&
        processor.resourceTable._pendingDeferredDestroyBytes > 0
          ? processor.resourceTable._pendingDeferredDestroyBytes
          : 0;
      const deferredDestroyBytes = queuedDirectBytes + pendingRegistryBytes + pendingTableBytes;

      const pressureThreshold =
        typeof processor._stallVramPressureBytes === 'number' &&
        processor._stallVramPressureBytes > 0
          ? processor._stallVramPressureBytes
          : STALL_VRAM_PRESSURE_BYTES;
      const churnInterval =
        typeof processor._stallTextureChurnInterval === 'number' &&
        processor._stallTextureChurnInterval > 0
          ? processor._stallTextureChurnInterval
          : STALL_TEXTURE_CHURN_INTERVAL;

      const overPressure = liveTexBytes + deferredDestroyBytes >= pressureThreshold;
      const overPressureMinDeferredBytes = Math.min(
        HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES,
        Math.floor(pressureThreshold / 2)
      );
      const urgentOverPressure =
        overPressure && deferredDestroyBytes >= overPressureMinDeferredBytes;
      const hitInterval = nextOps >= churnInterval;
      if (!urgentOverPressure && !hitInterval) {
        return null;
      }

      const hasReclaimableDeferred =
        deferredDestroyBytes > 0 ||
        (Array.isArray(processor._deferredGpuDestroys) &&
          processor._deferredGpuDestroys.length > 0) ||
        Boolean(
          processor.resourceRegistry &&
            (processor.resourceRegistry._hasFenceDonePending ||
              (Array.isArray(processor.resourceRegistry._pendingRetire) &&
                processor.resourceRegistry._pendingRetire.length > 0))
        );

      if (overPressure && !hasReclaimableDeferred && !hitInterval) {
        return null;
      }

      processor._stallTextureChurnOps = 0;

      if (
        !overPressure &&
        !hasReclaimableDeferred &&
        !(processor.rtPool && !processor.rtPool.isDestroyed)
      ) {
        return null;
      }

      return this.reclaimStallTimeVram(processor);
    };

    TargetProto.flushAllDeferredGpuDestroysImmediate = function flushAllDeferredGpuDestroysImmediate(processor, alreadyDestroyed = null) {
      const seen = alreadyDestroyed instanceof Set ? alreadyDestroyed : new Set();
      const pending = Array.isArray(processor._deferredGpuDestroys) ? processor._deferredGpuDestroys : [];
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;
      for (let i = 0; i < pending.length; i += 1) {
        const res = pending[i];
        if (!res) continue;
        processor._inFlightDeferredDestroys.delete(res);
        processor._decrementDeferredDestroyBytes(res);
        if (seen.has(res)) continue;
        seen.add(res);
        if (typeof res.destroy === 'function') {
          try {
            res.destroy();
          } catch (_) {
            // Destroying objects of a lost or torn-down device may throw; safe to ignore.
          }
        }
        processor._deferredDestroyCount += 1;
      }
      if (processor._inFlightDeferredDestroys && processor._inFlightDeferredDestroys.size > 0) {
        const inFlight = Array.from(processor._inFlightDeferredDestroys);
        processor._inFlightDeferredDestroys.clear();
        for (let i = 0; i < inFlight.length; i += 1) {
          const res = inFlight[i];
          if (!res || seen.has(res)) continue;
          seen.add(res);
          processor._decrementDeferredDestroyBytes(res);
          if (typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Destroying objects of a lost or torn-down device may throw; safe to ignore.
            }
          }
          processor._deferredDestroyCount += 1;
        }
      }
      processor._pendingDeferredDestroyBytes = 0;
      processor._asyncDeferredDestroyFlushInFlight = false;
    };
  }

  const api = {
    installWgpuResourceMemoryOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceMemoryOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
