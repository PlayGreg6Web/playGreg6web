'use strict';

// Ranged shader compile queue, slot/graphics/size prioritization, pacing, and
// pump scheduling extracted from web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceShaderQueueOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourceShaderQueueOps(TargetProto, deps) {
    const {
      DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS,
      DEFAULT_HEAVY_SHADER_YIELD_BYTES,
      DEFAULT_HEAVY_SHADER_YIELD_MS,
      DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS,
      DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS,
      DEFAULT_MEGA_SHADER_COMPILE_BYTES,
      DEFAULT_MEGA_SHADER_COOLDOWN_MS,
      DEFAULT_READBACK_DEFER_MAX_MS,
      DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS,
      DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS,
      DEFAULT_STALLED_SHADER_YIELD_MS,
      MAX_OVERSIZED_SHADER_HASHES,
      MAX_SYNC_RANGED_SHADERS_PER_SLICE,
      SHADER_STAGE,
      isNodeNonBrowserRuntimeLocal,
    } = deps;

    const DEFAULT_NON_MEGA_AGING_GRACE_MS = 1000;
    const DEFAULT_NON_MEGA_AGING_BYTES_PER_MS = (16 * 1024) / 1000;
    const DEFAULT_NON_MEGA_STARVATION_AGE_MS = 8000;
    const DEFAULT_GFX_AGING_GRACE_MS = 500;
    const DEFAULT_GFX_AGING_BYTES_PER_MS = (32 * 1024) / 1000;
    const DEFAULT_GFX_STARVATION_AGE_MS = 4000;
    const DEFAULT_DEMAND_HIT_BYTE_CREDIT = 1024;
    const MAX_DEMAND_HIT_BYTE_CREDIT = 64 * 1024;
    const DEFAULT_MEGA_STARVATION_AGE_MS = 4000;
    const DEFAULT_MEGA_STARVATION_NON_MEGA_INTERVAL = 8;
    const DEFAULT_BROWSER_GRAPHICS_QUOTA = 8;

    function isGraphicsJob(job) {
      return Boolean(job && (job.isGraphics !== false || job.hasRenderWaiter === true));
    }

    // #2419: a non-mega compute shader whose pipeline is dispatched (or that has starved) is
    // compiled without the readback / pipeline-capacity defers. Those defers re-arm after every
    // compile, and in game the APC is always full and a readback is almost always pending, so the
    // pump ran one compile per worker task: ~1.4 compute modules/s, 500+ pipelines stuck > 60 s.
    const URGENT_COMPUTE_AGE_MS = 2000;
    const URGENT_COMPUTE_SYNC_PER_SLICE = 4;
    const MAX_DEMAND_CAPACITY_BYPASS_ACTIVE = 2;

    function isUrgentComputeJob(job, nowMs) {
      if (!job || isGraphicsJob(job)) return false;
      const bytes = typeof job.byteLength === 'number' ? job.byteLength : Number.MAX_SAFE_INTEGER;
      if (bytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) return false;
      const age = getJobAgeMs(job, nowMs);
      return age >= DEFAULT_NON_MEGA_STARVATION_AGE_MS || (job.demandPromoted === true && age >= URGENT_COMPUTE_AGE_MS);
    }

    function isDemandCapacityBypassJob(processor, job) {
      if (!job || job.demandPromoted !== true) return false;
      if (processor._slotAwaitedRangedShaders && processor._slotAwaitedRangedShaders.size > 0) return false;
      if (processor._activeRangedShaderCompiles >= MAX_DEMAND_CAPACITY_BYPASS_ACTIVE) return false;
      const bytes = typeof job.byteLength === 'number' ? job.byteLength : Number.MAX_SAFE_INTEGER;
      return bytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
    }

    function pumpStats(processor) {
      if (!processor._rangedPumpStats) {
        processor._rangedPumpStats = {
          readbackYields: 0, capacityYields: 0, urgentBypasses: 0, compiles: 0, urgentCompiles: 0, syncMs: 0, maxSyncMs: 0,
        };
      }
      return processor._rangedPumpStats;
    }

    function getJobAgeMs(job, nowMs) {
      if (!job || typeof job.enqueuedMs !== 'number' || !Number.isFinite(job.enqueuedMs)) {
        return 0;
      }
      const age = nowMs - job.enqueuedMs;
      return age > 0 ? age : 0;
    }

    function getEffectiveNonMegaBytes(job, byteLength, ageMs, agingGraceMs, isGfx) {
      let eff = byteLength;
      if (ageMs >= agingGraceMs) {
        const bytesPerMs = isGfx ? DEFAULT_GFX_AGING_BYTES_PER_MS : DEFAULT_NON_MEGA_AGING_BYTES_PER_MS;
        eff -= Math.floor((ageMs - agingGraceMs) * bytesPerMs);
      }
      if (job && job.demandPromoted === true) {
        const hits =
          typeof job.demandHits === 'number' && job.demandHits > 1 ? job.demandHits - 1 : 0;
        if (hits > 0) {
          const credit = hits * DEFAULT_DEMAND_HIT_BYTE_CREDIT;
          eff -= credit < MAX_DEMAND_HIT_BYTE_CREDIT ? credit : MAX_DEMAND_HIT_BYTE_CREDIT;
        }
      }
      return eff > 0 ? eff : 0;
    }

    function isBetterAgedOrEffBytes(
      candAged,
      bestAged,
      candAge,
      bestAge,
      candEffBytes,
      bestEffBytes,
      candBytes,
      bestBytes,
      candSeq,
      bestSeq
    ) {
      if (candAged !== bestAged) {
        return candAged;
      }
      if (candAged) {
        if (candAge !== bestAge) return candAge > bestAge;
        if (candBytes !== bestBytes) return candBytes < bestBytes;
        return candSeq < bestSeq;
      }
      if (candEffBytes !== bestEffBytes) return candEffBytes < bestEffBytes;
      if (candBytes !== bestBytes) return candBytes < bestBytes;
      return candSeq < bestSeq;
    }

    TargetProto.resolveShaderPayload = function resolveShaderPayload(processor, id, stage, rawCode, trimmed, hashOnlyHex) {
      const stageName = this._stageCodeToName(stage) || 'vertex';
      let code = rawCode;
      let hashHex = null;
      let entryPoint = null;
      let source = 'inline';
      let requestedHash = null;
      let resolvedHash = null;
      let fallbackProfile = null;
      let lookupHashHex = null;

      if (trimmed.length === 0 || hashOnlyHex !== null) {
        lookupHashHex = hashOnlyHex;
        if (!lookupHashHex) {
          const explicitKey = processor._shaderReflectionKeys.get(id);
          const explicitBigInt =
            explicitKey !== undefined ? this._normalizeShaderHashBigInt(explicitKey) : null;
          lookupHashHex =
            explicitBigInt !== null
              ? this._formatShaderHashHex(explicitBigInt)
              : this._fnv1a64Hex(`empty:${stageName}:${id}`);
        }
        requestedHash = lookupHashHex;

        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.resolve === 'function'
        ) {
          let hintProfile = processor._defaultFallbackProfile;
          // W346: Skip lookahead fallback-profile command-buffer scan when the requested hash
          // is already present in the router's WGSL pack (100% of live pack-backed shaders) or
          // indexed in a ranged WGSL pack TOC that defers fallback pipeline compilation.
          const routerPackLoader = processor.shaderFallbackRouter._packLoader;
          const knownCompileFailure =
            typeof processor.shaderFallbackRouter.hasCompileFailure === 'function' &&
            processor.shaderFallbackRouter.hasCompileFailure(lookupHashHex);
          const isPackHit =
            !knownCompileFailure &&
            Boolean(routerPackLoader && this._lookupFromPackCache(routerPackLoader, lookupHashHex));
          const rangedCandidate = processor.wgslPackCache || routerPackLoader || null;
          const isRangedTocHit =
            !isPackHit &&
            !knownCompileFailure &&
            !processor._oversizedShaderHashes.has(lookupHashHex) &&
            Boolean(
              rangedCandidate &&
                typeof rangedCandidate.getWgslAsync === 'function' &&
                this._resolvePackCacheHasKey(rangedCandidate, lookupHashHex).matched
            );
          if (!isPackHit && !(isRangedTocHit && processor._deferRangedFallbackPipelines)) {
            const pendingHints = processor._ensureCommandStreamFallbackProfiles();
            if (pendingHints && pendingHints.has(id)) {
              hintProfile = pendingHints.get(id);
            } else if (processor._explicitFallbackDrawContext) {
              hintProfile = this._selectFallbackShaderProfile(processor._explicitFallbackDrawContext);
            }
          }
          const resolved = this._callFallbackRouterResolve(
            processor.shaderFallbackRouter,
            lookupHashHex,
            stageName,
            hintProfile,
            isRangedTocHit ? { rangedPending: true } : null
          );
          if (resolved && typeof resolved.wgsl === 'string' && resolved.wgsl.length > 0) {
            code = resolved.wgsl;
            source = resolved.source || 'fallback';
            requestedHash = resolved.requestedHash || lookupHashHex;
            resolvedHash = resolved.resolvedHash !== undefined ? resolved.resolvedHash : null;
            hashHex = resolvedHash || this._fnv1a64Hex(code);
            entryPoint = resolved.entryPoint || this._extractWgslEntryPoint(code, stage);
            if (source === 'builtin' && !isRangedTocHit) {
              fallbackProfile = this._normalizeFallbackProfileName(resolved.profile || hintProfile);
              processor._recordFallbackProfileUsage(fallbackProfile);
            }
          }
        } else if (processor.wgslPackCache) {
          const packHit = this._lookupFromPackCache(processor.wgslPackCache, lookupHashHex);
          if (packHit && typeof packHit.wgsl === 'string' && packHit.wgsl.length > 0) {
            code = packHit.wgsl;
            source = 'pack';
            resolvedHash = lookupHashHex;
            hashHex = lookupHashHex;
            entryPoint = packHit.entryPoint || this._extractWgslEntryPoint(code, stage);
          }
        }
      }

      if (hashHex === null) {
        hashHex = this._fnv1a64Hex(code);
      }
      if (entryPoint === null) {
        entryPoint = this._extractWgslEntryPoint(code, stage);
      }
      if (requestedHash === null) {
        requestedHash = hashHex;
      }
      if (resolvedHash === null && source === 'inline') {
        resolvedHash = hashHex;
      }
      return { code, hashHex, entryPoint, source, requestedHash, resolvedHash, fallbackProfile, lookupHashHex };
    };

    TargetProto.recordOversizedShaderHash = function recordOversizedShaderHash(processor, hashHex) {
      if (typeof hashHex !== 'string' || hashHex.length === 0) {
        return;
      }
      if (processor._oversizedShaderHashes.has(hashHex)) {
        return;
      }
      if (processor._oversizedShaderHashes.size >= MAX_OVERSIZED_SHADER_HASHES) {
        const oldest = processor._oversizedShaderHashes.values().next().value;
        if (oldest !== undefined) {
          processor._oversizedShaderHashes.delete(oldest);
        }
      }
      processor._oversizedShaderHashes.add(hashHex);
    };

    TargetProto.clearRangedShaderCompileQueue = function clearRangedShaderCompileQueue(processor) {
      processor._rangedShaderCompileQueueGen += 1;
      if (processor._slotAwaitedRangedShaders) processor._slotAwaitedRangedShaders.clear();
      if (processor._rangedShaderCompilePumpTimer !== null) {
        clearTimeout(processor._rangedShaderCompilePumpTimer);
        processor._rangedShaderCompilePumpTimer = null;
      }
      if (processor._rangedShaderCompileActiveTimers && processor._rangedShaderCompileActiveTimers.size > 0) {
        for (const timerId of processor._rangedShaderCompileActiveTimers) {
          clearTimeout(timerId);
        }
        processor._rangedShaderCompileActiveTimers.clear();
      }
      processor._rangedShaderCompileMicrotaskPending = false;
      processor._rangedShaderCompileYielding = false;
      processor._rangedShaderWaitingForReadbacks = false;
      processor._rangedShaderReadbackYieldStartMs = 0;
      processor._consecutiveGraphicsRangedCompiles = 0;
      processor._consecutiveComputeRangedCompiles = 0;
      processor._nonMegaCompilesSinceLastMega = 0;
      processor._lastMegaRangedDequeueMs = 0;
      processor._rangedShaderMegaInFlight = false;
      processor._rangedShaderWaitingForPipelineIdle = false;
      processor._rangedShaderPipelineYieldStartMs = 0;
      processor._rangedShaderTurnSyncCompiles = 0;
      processor._rangedShaderTurnStartMs = 0;
      processor._lastRangedShaderCompileDurationMs = 0;
      processor._activeRangedShaderCompiles = 0;
      if (Array.isArray(processor._rangedShaderCompileQueue) && processor._rangedShaderCompileQueue.length > 0) {
        const queued = processor._rangedShaderCompileQueue;
        processor._rangedShaderCompileQueue = [];
        for (let i = 0; i < queued.length; i += 1) {
          const job = queued[i];
          if (job && typeof job.resolve === 'function') {
            try {
              job.resolve(null);
            } catch (_) {
              // Ignore teardown resolver errors.
            }
          }
        }
      }
    };

    TargetProto.isAsyncPipelineCacheAtCapacity = function isAsyncPipelineCacheAtCapacity(processor) {
      const cache = processor.asyncPipelineCache;
      if (!cache) {
        return false;
      }
      let inFlight = 0;
      let limit = 0;
      if (typeof cache._inFlight === 'number' && typeof cache.maxConcurrentCompiles === 'number') {
        inFlight = cache._inFlight;
        limit = cache.maxConcurrentCompiles;
      } else if (typeof cache.getStats === 'function') {
        try {
          const st = cache.getStats();
          if (st && typeof st === 'object') {
            inFlight =
              typeof st.activeCompiles === 'number'
                ? st.activeCompiles
                : typeof st.inFlight === 'number'
                  ? st.inFlight
                  : 0;
            limit =
              typeof st.maxConcurrentCompiles === 'number'
                ? st.maxConcurrentCompiles
                : typeof st.maxConcurrent === 'number'
                  ? st.maxConcurrent
                  : 0;
          }
        } catch (_) {
          return false;
        }
      }
      return limit > 0 && inFlight >= limit;
    };

    TargetProto.scheduleRangedShaderCompilePump = function scheduleRangedShaderCompilePump(processor, useMacrotask, delayMs = 0) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering) {
        return;
      }
      if (useMacrotask) {
        if (processor._rangedShaderCompilePumpTimer !== null) {
          return;
        }
        processor._rangedShaderCompileYields += 1;
        const waitMs = typeof delayMs === 'number' && delayMs > 0 ? delayMs : 0;
        processor._rangedShaderCompilePumpTimer = setTimeout(() => {
          processor._rangedShaderCompilePumpTimer = null;
          processor._rangedShaderTurnSyncCompiles = 0;
          processor._rangedShaderTurnStartMs = 0;
          processor._pumpRangedShaderCompileQueue();
        }, waitMs);
        return;
      }
      if (processor._rangedShaderCompileMicrotaskPending || processor._rangedShaderCompilePumpTimer !== null) {
        return;
      }
      processor._rangedShaderCompileMicrotaskPending = true;
      Promise.resolve().then(() => {
        processor._rangedShaderCompileMicrotaskPending = false;
        processor._pumpRangedShaderCompileQueue();
      });
    };

    TargetProto.enqueueRangedShaderCompile = function enqueueRangedShaderCompile(processor, runCompile, meta = null) {
      const stage = meta && meta.stage !== undefined ? meta.stage : null;
      let hasRenderWaiter = Boolean(meta && meta.hasRenderWaiter === true);
      const isGraphicsStage =
        stage === SHADER_STAGE.COMPUTE
          ? false
          : typeof stage === 'string'
            ? stage.trim().toLowerCase() !== 'compute'
            : true;
      const rawBytes =
        meta && typeof meta.byteLength === 'number'
          ? meta.byteLength
          : meta && typeof meta.wgslBytes === 'number'
            ? meta.wgslBytes
            : Number.MAX_SAFE_INTEGER;
      const byteLength = Number.isFinite(rawBytes) && rawBytes >= 0 ? rawBytes : Number.MAX_SAFE_INTEGER;
      const shaderId = meta && meta.shaderId !== undefined ? meta.shaderId : undefined;
      let demandPromoted = Boolean(meta && meta.demandPromoted === true);
      let demandHits =
        meta && typeof meta.demandHits === 'number' && Number.isFinite(meta.demandHits) && meta.demandHits > 0
          ? Math.floor(meta.demandHits)
          : demandPromoted
            ? 1
            : 0;
      if (
        shaderId !== undefined &&
        processor._pendingRangedPipelines &&
        processor._pendingRangedPipelines.size > 0
      ) {
        for (const rec of processor._pendingRangedPipelines.values()) {
          if (rec && Array.isArray(rec.shaderIds) && rec.shaderIds.includes(shaderId)) {
            if (rec.kind === 'render' || rec.kind === 'render2') {
              hasRenderWaiter = true;
            }
            if (rec.promotedDemand === true) {
              demandPromoted = true;
              const recHits = typeof rec.demandHits === 'number' && rec.demandHits > 0 ? rec.demandHits : 1;
              if (recHits > demandHits) {
                demandHits = recHits;
              }
            }
          }
        }
      }
      const isGraphics = isGraphicsStage || hasRenderWaiter;
      const slotAwaited = Boolean(
        shaderId !== undefined &&
          processor._slotAwaitedRangedShaders &&
          processor._slotAwaitedRangedShaders.has(shaderId)
      );
      return new Promise((resolve) => {
        processor._rangedShaderCompileQueue.push({
          runCompile,
          resolve,
          shaderId,
          stage,
          isGraphics,
          hasRenderWaiter,
          byteLength,
          demandPromoted: demandPromoted || slotAwaited,
          demandHits: demandHits > 0 ? demandHits : slotAwaited ? 1 : 0,
          slotAwaited,
          seq: ++processor._rangedShaderCompileSeq,
          enqueuedMs: typeof processor._getNowMs === 'function' ? processor._getNowMs() : Date.now(),
        });
        processor._inSyncRangedEnqueue = true;
        try {
          processor._pumpRangedShaderCompileQueue();
        } finally {
          processor._inSyncRangedEnqueue = false;
        }
      });
    };

    TargetProto._selectNextRangedShaderIndex = function _selectNextRangedShaderIndex(processor) {
      const q = processor && processor._rangedShaderCompileQueue;
      const len = Array.isArray(q) ? q.length : 0;
      if (len === 0) return -1;
      if (len === 1) return 0;

      // Single zero-alloc pass to check whether any non-mega graphics (qGfx) shader is waiting.
      let hasWaitingNonMegaGraphics = false;
      let hasWaitingDemandedNonMegaGraphics = false;
      for (let i = 0; i < len; i += 1) {
        const cand = q[i];
        if (!cand || !isGraphicsJob(cand)) continue;
        const candBytes =
          typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
        if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
        hasWaitingNonMegaGraphics = true;
        if (cand.demandPromoted === true) {
          hasWaitingDemandedNonMegaGraphics = true;
          break;
        }
      }

      // A started pipeline compile holds its AsyncPipelineCache slot until this shader compiles.
      // Never allow a mega-compute (>= 256 KiB, !isGraphics && !hasRenderWaiter) entry to
      // preempt waiting non-mega graphics (qGfx) shaders; graphics and non-mega entries keep boost.
      if (processor._slotAwaitedRangedShaders && processor._slotAwaitedRangedShaders.size > 0) {
        let awaitedIdx = -1;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand || cand.slotAwaited !== true) continue;
          if (hasWaitingNonMegaGraphics && !isGraphicsJob(cand)) {
            const candBytes =
              typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
            if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          }
          if (awaitedIdx === -1 || cand.seq < q[awaitedIdx].seq) {
            awaitedIdx = i;
          }
        }
        if (awaitedIdx !== -1) return awaitedIdx;
      }

      const nowMs = typeof processor._getNowMs === 'function' ? processor._getNowMs() : Date.now();
      const hasCustomAgingThreshold =
        typeof processor._rangedShaderAgingThresholdMs === 'number' &&
        processor._rangedShaderAgingThresholdMs >= 0;
      const nonMegaStarvationAgeMs = hasCustomAgingThreshold
        ? processor._rangedShaderAgingThresholdMs
        : DEFAULT_NON_MEGA_STARVATION_AGE_MS;
      const gfxStarvationAgeMs = hasCustomAgingThreshold
        ? processor._rangedShaderAgingThresholdMs
        : DEFAULT_GFX_STARVATION_AGE_MS;
      const nonMegaAgingGraceMs = Math.min(DEFAULT_NON_MEGA_AGING_GRACE_MS, nonMegaStarvationAgeMs);
      const gfxAgingGraceMs = Math.min(DEFAULT_GFX_AGING_GRACE_MS, gfxStarvationAgeMs);
      const megaStarvationAgeMs =
        typeof processor._megaShaderStarvationAgeMs === 'number' &&
        processor._megaShaderStarvationAgeMs >= 0
          ? processor._megaShaderStarvationAgeMs
          : DEFAULT_MEGA_STARVATION_AGE_MS;
      const megaNonMegaInterval =
        typeof processor._megaShaderNonMegaInterval === 'number' &&
        processor._megaShaderNonMegaInterval > 0
          ? processor._megaShaderNonMegaInterval
          : DEFAULT_MEGA_STARVATION_NON_MEGA_INTERVAL;

      // Graphics-before-Mega guard + bounded qMega (>= 256 KiB) anti-starvation:
      // NEVER promote a qMega shader ahead of non-mega shaders while ANY non-mega qGfx
      // (graphics/render) shader is waiting in the queue. Once zero non-mega graphics shaders
      // remain queued, allow at most 1 mega shader to launch ahead of non-mega compute shaders
      // once past its pipeline-busy defer bound AND either it has waited >= megaStarvationAgeMs
      // since the last mega launch or >= megaNonMegaInterval non-mega shaders have compiled.
      if (
        !hasWaitingNonMegaGraphics &&
        processor._rangedShaderMegaInFlight !== true &&
        (processor._activeRangedShaderCompiles || 0) === 0
      ) {
        let bestMegaIdx = -1;
        let bestMegaDemand = false;
        let bestMegaGraphics = false;
        let bestMegaAge = -1;
        let bestMegaBytes = Number.MAX_SAFE_INTEGER;
        let bestMegaSeq = Number.MAX_SAFE_INTEGER;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand) continue;
          const candBytes =
            typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
          if (candBytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          if (typeof cand.enqueuedMs !== 'number' || !Number.isFinite(cand.enqueuedMs)) continue;
          const candAge = getJobAgeMs(cand, nowMs);
          const candDemand = cand.demandPromoted === true;
          const candGraphics = isGraphicsJob(cand);
          const candSeq = typeof cand.seq === 'number' ? cand.seq : i;
          if (
            bestMegaIdx === -1 ||
            (candDemand !== bestMegaDemand && candDemand) ||
            (candDemand === bestMegaDemand &&
              ((candGraphics !== bestMegaGraphics && candGraphics) ||
                (candGraphics === bestMegaGraphics &&
                  (candAge > bestMegaAge ||
                    (candAge === bestMegaAge &&
                      (candBytes < bestMegaBytes ||
                        (candBytes === bestMegaBytes && candSeq < bestMegaSeq)))))))
          ) {
            bestMegaIdx = i;
            bestMegaDemand = candDemand;
            bestMegaGraphics = candGraphics;
            bestMegaAge = candAge;
            bestMegaBytes = candBytes;
            bestMegaSeq = candSeq;
          }
        }
        if (bestMegaIdx !== -1) {
          const hasAsyncPipeWork = this._hasAsyncPipelineWork(processor);
          const baseMaxYieldMs = processor._maxPipelineCapacityYieldMs;
          const megaDeferBoundMs = hasAsyncPipeWork
            ? baseMaxYieldMs === 0
              ? Infinity
              : Math.max(
                  typeof baseMaxYieldMs === 'number' && baseMaxYieldMs > 0 ? baseMaxYieldMs : 0,
                  DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS
                )
            : 0;
          const nonMegaSinceLastMega = processor._nonMegaCompilesSinceLastMega || 0;
          const lastMegaDequeueMs = processor._lastMegaRangedDequeueMs || 0;
          const sinceLastMegaMs =
            lastMegaDequeueMs > 0 ? Math.max(0, nowMs - lastMegaDequeueMs) : bestMegaAge;
          const megaPastDefer = bestMegaAge >= megaDeferBoundMs;
          const megaIntervalDue = nonMegaSinceLastMega >= megaNonMegaInterval && megaPastDefer;
          const megaAgeDue =
            bestMegaAge >= megaStarvationAgeMs &&
            sinceLastMegaMs >= megaStarvationAgeMs &&
            megaPastDefer;
          if (megaIntervalDue || megaAgeDue) {
            return bestMegaIdx;
          }
        }
      }

      const consecutiveGraphics = processor._consecutiveGraphicsRangedCompiles || 0;
      const consecutiveCompute = processor._consecutiveComputeRangedCompiles || 0;
      const defaultGraphicsQuota = isNodeNonBrowserRuntimeLocal()
        ? DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS
        : Math.max(DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS, DEFAULT_BROWSER_GRAPHICS_QUOTA);
      const graphicsQuota =
        typeof processor._maxConsecutiveGraphicsRangedShaders === 'number' &&
        processor._maxConsecutiveGraphicsRangedShaders > 0
          ? processor._maxConsecutiveGraphicsRangedShaders
          : defaultGraphicsQuota;
      const computeQuota =
        typeof processor._maxConsecutiveComputeRangedShaders === 'number' &&
        processor._maxConsecutiveComputeRangedShaders > 0
          ? processor._maxConsecutiveComputeRangedShaders
          : DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS;
      const graphicsQuotaReached = consecutiveGraphics >= graphicsQuota;
      const computeQuotaReached = consecutiveCompute >= computeQuota;

      if (graphicsQuotaReached) {
        let bestComputeIdx = -1;
        let bestComputeDemand = false;
        let bestComputeAged = false;
        let bestComputeAge = 0;
        let bestComputeEffBytes = Number.MAX_SAFE_INTEGER;
        let bestComputeBytes = Number.MAX_SAFE_INTEGER;
        let bestComputeSeq = Number.MAX_SAFE_INTEGER;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand || isGraphicsJob(cand)) continue;
          const candBytes =
            typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
          // Never promote >= 256 KiB mega compute shaders via the non-mega graphics/compute quota.
          if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          const candDemand = cand.demandPromoted === true;
          // Never let a non-demanded compute shader preempt demanded graphics shaders.
          if (hasWaitingDemandedNonMegaGraphics && !candDemand) continue;
          const candAge = getJobAgeMs(cand, nowMs);
          const candAged = candAge >= nonMegaStarvationAgeMs;
          const candEffBytes = getEffectiveNonMegaBytes(cand, candBytes, candAge, nonMegaAgingGraceMs, false);
          const candSeq = typeof cand.seq === 'number' ? cand.seq : i;
          if (
            bestComputeIdx === -1 ||
            (candDemand && !bestComputeDemand) ||
            (candDemand === bestComputeDemand &&
              isBetterAgedOrEffBytes(
                candAged,
                bestComputeAged,
                candAge,
                bestComputeAge,
                candEffBytes,
                bestComputeEffBytes,
                candBytes,
                bestComputeBytes,
                candSeq,
                bestComputeSeq
              ))
          ) {
            bestComputeIdx = i;
            bestComputeDemand = candDemand;
            bestComputeAged = candAged;
            bestComputeAge = candAge;
            bestComputeEffBytes = candEffBytes;
            bestComputeBytes = candBytes;
            bestComputeSeq = candSeq;
          }
        }
        if (bestComputeIdx !== -1) {
          return bestComputeIdx;
        }
      }

      if (computeQuotaReached) {
        let bestGraphicsIdx = -1;
        let bestGraphicsDemand = false;
        let bestGraphicsAged = false;
        let bestGraphicsAge = 0;
        let bestGraphicsEffBytes = Number.MAX_SAFE_INTEGER;
        let bestGraphicsBytes = Number.MAX_SAFE_INTEGER;
        let bestGraphicsSeq = Number.MAX_SAFE_INTEGER;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand || !isGraphicsJob(cand)) continue;
          const candBytes =
            typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
          if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          const candDemand = cand.demandPromoted === true;
          const candAge = getJobAgeMs(cand, nowMs);
          const candAged = candAge >= gfxStarvationAgeMs;
          const candEffBytes = getEffectiveNonMegaBytes(cand, candBytes, candAge, gfxAgingGraceMs, true);
          const candSeq = typeof cand.seq === 'number' ? cand.seq : i;
          if (
            bestGraphicsIdx === -1 ||
            (candDemand && !bestGraphicsDemand) ||
            (candDemand === bestGraphicsDemand &&
              isBetterAgedOrEffBytes(
                candAged,
                bestGraphicsAged,
                candAge,
                bestGraphicsAge,
                candEffBytes,
                bestGraphicsEffBytes,
                candBytes,
                bestGraphicsBytes,
                candSeq,
                bestGraphicsSeq
              ))
          ) {
            bestGraphicsIdx = i;
            bestGraphicsDemand = candDemand;
            bestGraphicsAged = candAged;
            bestGraphicsAge = candAge;
            bestGraphicsEffBytes = candEffBytes;
            bestGraphicsBytes = candBytes;
            bestGraphicsSeq = candSeq;
          }
        }
        if (bestGraphicsIdx !== -1) {
          return bestGraphicsIdx;
        }
      }

      let bestIdx = 0;
      let best = q[0];
      let bestGraphics = isGraphicsJob(best);
      let bestDemand = Boolean(best && best.demandPromoted === true);
      let bestBytes =
        best && typeof best.byteLength === 'number' ? best.byteLength : Number.MAX_SAFE_INTEGER;
      let bestNonMega = bestBytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
      let bestAge = getJobAgeMs(best, nowMs);
      let bestAged =
        bestNonMega && bestAge >= (bestGraphics ? gfxStarvationAgeMs : nonMegaStarvationAgeMs);
      let bestEffBytes = bestNonMega
        ? getEffectiveNonMegaBytes(
            best,
            bestBytes,
            bestAge,
            bestGraphics ? gfxAgingGraceMs : nonMegaAgingGraceMs,
            bestGraphics
          )
        : bestBytes;
      let bestSeq = best && typeof best.seq === 'number' ? best.seq : 0;

      for (let i = 1; i < len; i += 1) {
        const cand = q[i];
        const candGraphics = isGraphicsJob(cand);
        const candDemand = Boolean(cand && cand.demandPromoted === true);
        const candBytes =
          cand && typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
        const candNonMega = candBytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        const candAge = getJobAgeMs(cand, nowMs);
        const candAged =
          candNonMega && candAge >= (candGraphics ? gfxStarvationAgeMs : nonMegaStarvationAgeMs);
        const candEffBytes = candNonMega
          ? getEffectiveNonMegaBytes(
              cand,
              candBytes,
              candAge,
              candGraphics ? gfxAgingGraceMs : nonMegaAgingGraceMs,
              candGraphics
            )
          : candBytes;
        const candSeq = cand && typeof cand.seq === 'number' ? cand.seq : i;

        let take = false;
        if (candNonMega !== bestNonMega) {
          take = candNonMega;
        } else if (candNonMega) {
          if (candDemand !== bestDemand) {
            take = candDemand;
          } else if (candGraphics !== bestGraphics) {
            take = candGraphics;
          } else if (candAged !== bestAged) {
            take = candAged;
          } else {
            take = isBetterAgedOrEffBytes(
              candAged,
              bestAged,
              candAge,
              bestAge,
              candEffBytes,
              bestEffBytes,
              candBytes,
              bestBytes,
              candSeq,
              bestSeq
            );
          }
        } else {
          // Both mega: prefer demanded, then graphics, then oldest waiting mega, then smaller bytes/seq.
          if (candDemand !== bestDemand) {
            take = candDemand;
          } else if (candGraphics !== bestGraphics) {
            take = candGraphics;
          } else if (candAge !== bestAge) {
            take = candAge > bestAge;
          } else if (candBytes !== bestBytes) {
            take = candBytes < bestBytes;
          } else {
            take = candSeq < bestSeq;
          }
        }
        if (take) {
          bestIdx = i;
          best = cand;
          bestGraphics = candGraphics;
          bestDemand = candDemand;
          bestBytes = candBytes;
          bestNonMega = candNonMega;
          bestAge = candAge;
          bestAged = candAged;
          bestEffBytes = candEffBytes;
          bestSeq = candSeq;
        }
      }
      return bestIdx;
    };

    TargetProto.dequeueNextRangedShaderCompileJob = function dequeueNextRangedShaderCompileJob(processor) {
      const q = processor._rangedShaderCompileQueue;
      const len = q.length;
      if (len === 0) {
        return null;
      }
      const bestIdx = this._selectNextRangedShaderIndex(processor);
      const best = q[bestIdx];
      const last = q.pop();
      if (bestIdx < q.length) {
        q[bestIdx] = last;
      }
      if (best && best.slotAwaited === true && processor._slotAwaitedRangedShaders) {
        processor._slotAwaitedRangedShaders.delete(best.shaderId);
      }
      const bestBytes =
        best && typeof best.byteLength === 'number' && Number.isFinite(best.byteLength)
          ? best.byteLength
          : 0;
      const bestIsMega = bestBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES;
      if (bestIsMega) {
        processor._nonMegaCompilesSinceLastMega = 0;
        processor._lastMegaRangedDequeueMs =
          typeof processor._getNowMs === 'function' ? processor._getNowMs() : Date.now();
      } else if (best) {
        let hasWaitingMega = false;
        for (let i = 0; i < q.length; i += 1) {
          const item = q[i];
          if (
            item &&
            typeof item.byteLength === 'number' &&
            item.byteLength >= DEFAULT_MEGA_SHADER_COMPILE_BYTES &&
            typeof item.enqueuedMs === 'number' &&
            Number.isFinite(item.enqueuedMs)
          ) {
            hasWaitingMega = true;
            break;
          }
        }
        processor._nonMegaCompilesSinceLastMega = hasWaitingMega
          ? (processor._nonMegaCompilesSinceLastMega || 0) + 1
          : 0;
      }
      if (best && !isGraphicsJob(best)) {
        processor._consecutiveGraphicsRangedCompiles = 0;
        let hasWaitingNonMegaGraphics = false;
        for (let i = 0; i < q.length; i += 1) {
          const item = q[i];
          if (
            item &&
            isGraphicsJob(item) &&
            typeof item.byteLength === 'number' &&
            item.byteLength < DEFAULT_MEGA_SHADER_COMPILE_BYTES
          ) {
            hasWaitingNonMegaGraphics = true;
            break;
          }
        }
        processor._consecutiveComputeRangedCompiles = hasWaitingNonMegaGraphics
          ? (processor._consecutiveComputeRangedCompiles || 0) + 1
          : 0;
      } else if (best) {
        processor._consecutiveComputeRangedCompiles = 0;
        let hasWaitingNonMegaCompute = false;
        for (let i = 0; i < q.length; i += 1) {
          const item = q[i];
          if (
            item &&
            !isGraphicsJob(item) &&
            typeof item.byteLength === 'number' &&
            item.byteLength < DEFAULT_MEGA_SHADER_COMPILE_BYTES
          ) {
            hasWaitingNonMegaCompute = true;
            break;
          }
        }
        processor._consecutiveGraphicsRangedCompiles = hasWaitingNonMegaCompute
          ? (processor._consecutiveGraphicsRangedCompiles || 0) + 1
          : 0;
      }
      return best;
    };

    TargetProto.drainRangedShaderCompileQueue = function drainRangedShaderCompileQueue(processor) {
      return processor._pumpRangedShaderCompileQueue();
    };

    function hasInFlightBlockingReadbackMaps(processor) {
      const blocking = processor._inFlightBlockingReadbackMaps;
      if (typeof blocking === 'number') {
        if (blocking > 0) return true;
        if (typeof processor._inFlightNonBlockingReadbackMaps === 'number') {
          return (processor._inFlightReadbackMaps || 0) > processor._inFlightNonBlockingReadbackMaps;
        }
        return false;
      }
      return (processor._inFlightReadbackMaps || 0) > 0;
    }

    function hasPendingBlockingRecordedReadbacks(processor) {
      const list = processor._recordedReadbacks;
      if (!Array.isArray(list) || list.length === 0) return false;
      for (let i = 0, len = list.length; i < len; i += 1) {
        const entry = list[i];
        if (entry && !(entry.req && entry.req.nonBlocking === true)) return true;
      }
      return false;
    }

    TargetProto._hasPendingReadbacksForShaderDefer = function _hasPendingReadbacksForShaderDefer(processor, nextJob) {
      if (
        !processor ||
        !(
          hasInFlightBlockingReadbackMaps(processor) ||
          processor._readbackFlushWanted === true ||
          hasPendingBlockingRecordedReadbacks(processor)
        )
      ) {
        return false;
      }
      // #2419: Do not perpetually stall demand-priority (actively bound/drawn or slot-awaited)
      // non-mega ranged shader compiles while continuous 3D readbacks are in flight. Keep
      // deferring speculative/background and mega (>= 256 KiB) compiles, and bound concurrent
      // active shader compiles during readbacks so Dawn's GPU process still drains mapAsync.
      let job = nextJob;
      if (
        job === undefined &&
        Array.isArray(processor._rangedShaderCompileQueue) &&
        processor._rangedShaderCompileQueue.length > 0
      ) {
        const bestIdx = this._selectNextRangedShaderIndex(processor);
        if (bestIdx >= 0) {
          job = processor._rangedShaderCompileQueue[bestIdx];
        }
      }
      if (job && typeof job === 'object' && !(processor._activeRangedShaderCompiles > 0)) {
        const bytes =
          typeof job.byteLength === 'number' && Number.isFinite(job.byteLength)
            ? job.byteLength
            : 0;
        const isNonMega = bytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        if (job.slotAwaited === true || (job.demandPromoted === true && isNonMega)) {
          return false;
        }
      }
      return true;
    };

    TargetProto._hasAsyncPipelineWork = function _hasAsyncPipelineWork(processor) {
      const cache = processor && processor.asyncPipelineCache;
      if (!cache) return false;
      if (typeof cache._inFlight === 'number' && typeof cache._queue === 'object' && cache._queue) {
        return cache._inFlight > 0 || cache._queue.length > 0;
      }
      return processor._isAsyncPipelineCacheAtCapacity();
    };

    TargetProto.hasPendingGraphicsWork = function hasPendingGraphicsWork(processor) {
      if (!processor) return false;
      const q = processor._rangedShaderCompileQueue;
      if (Array.isArray(q)) {
        for (let i = 0; i < q.length; i += 1) {
          const job = q[i];
          if (!job || !isGraphicsJob(job)) continue;
          const bytes =
            typeof job.byteLength === 'number' ? job.byteLength : Number.MAX_SAFE_INTEGER;
          if (bytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES) return true;
        }
      }
      const pending = processor._pendingRangedPipelines;
      if (pending && pending.size > 0) {
        for (const rec of pending.values()) {
          if (rec && (rec.kind === 'render' || rec.kind === 'render2')) return true;
        }
      }
      return false;
    };

    TargetProto._notifyDeferredMegaComputeReady = function _notifyDeferredMegaComputeReady(processor) {
      const cache = processor && processor.asyncPipelineCache;
      if (
        cache &&
        cache._inFlight === 0 &&
        cache._queuedMegaCount > 0 &&
        typeof cache.notifyExternalReady === 'function' &&
        !this.hasPendingGraphicsWork(processor)
      ) {
        cache.notifyExternalReady();
      }
    };

    TargetProto._nextRangedShaderIsSlotAwaited = function _nextRangedShaderIsSlotAwaited(processor) {
      if (!processor._slotAwaitedRangedShaders || processor._slotAwaitedRangedShaders.size === 0) return false;
      const next = processor._rangedShaderCompileQueue[this._selectNextRangedShaderIndex(processor)];
      return Boolean(next && next.slotAwaited === true);
    };

    /**
     * #2419: a started AsyncPipelineCache job whose queued descriptor had its pack module detached
     * (and LRU-evicted) waits in onStart for the ranged re-fetch while holding a compile slot. That
     * shader used to queue behind every other ranged shader, and the pump yielded to "pipeline
     * capacity" that this very slot made full: ~60 s with no pipeline finishing at world load.
     * Mark it so it is compiled next and never yields to pipeline capacity.
     */
    TargetProto.markRangedShaderAwaitedBySlot = function markRangedShaderAwaitedBySlot(processor, shaderId) {
      if (!processor || !shaderId) return false;
      if (!processor._slotAwaitedRangedShaders) processor._slotAwaitedRangedShaders = new Set();
      processor._slotAwaitedRangedShaders.add(shaderId);
      processor._slotAwaitedRangedShaderBoosts = (processor._slotAwaitedRangedShaderBoosts || 0) + 1;
      let queued = false;
      const q = processor._rangedShaderCompileQueue;
      for (let i = 0; i < q.length; i += 1) {
        const job = q[i];
        if (job && job.shaderId === shaderId) {
          job.slotAwaited = true;
          job.demandPromoted = true;
          queued = true;
        }
      }
      // Never cancel the post-compile yield timer: it is the only reset of
      // `_rangedShaderCompileYielding`, and the pump would stay stopped for good. It picks this
      // shader first when it fires.
      if (
        queued &&
        processor._rangedShaderCompilePumpTimer !== null &&
        processor._rangedShaderCompileYielding !== true
      ) {
        clearTimeout(processor._rangedShaderCompilePumpTimer);
        processor._rangedShaderCompilePumpTimer = null;
        processor._rangedShaderPipelineYieldStartMs = 0;
      }
      if (queued) processor._scheduleRangedShaderCompilePump(false);
      const boosts = processor._slotAwaitedRangedShaderBoosts;
      if ((boosts & (boosts - 1)) === 0 && typeof processor._logDiagnostic === 'function') {
        processor._logDiagnostic(
          'info',
          `[wgpu_worker] ranged shader awaited by a pipeline compile slot jumps the queue: boosts=${boosts} queued=${queued} rangedQueue=${q.length} frame=${processor.frameCount}`
        );
      }
      return true;
    };

    TargetProto._peekNextRangedShaderByteLength = function _peekNextRangedShaderByteLength(processor) {
      const bestIdx = this._selectNextRangedShaderIndex(processor);
      if (bestIdx < 0) return 0;
      const best = processor._rangedShaderCompileQueue[bestIdx];
      return best && typeof best.byteLength === 'number' && Number.isFinite(best.byteLength)
        ? best.byteLength
        : 0;
    };

    TargetProto._resolveMegaShaderCooldownMs = function _resolveMegaShaderCooldownMs(processor) {
      if (
        processor &&
        typeof processor._megaShaderCooldownMs === 'number' &&
        Number.isFinite(processor._megaShaderCooldownMs) &&
        processor._megaShaderCooldownMs >= 0
      ) {
        return Math.floor(processor._megaShaderCooldownMs);
      }
      return isNodeNonBrowserRuntimeLocal() ? 0 : DEFAULT_MEGA_SHADER_COOLDOWN_MS;
    };

    TargetProto._shouldAwaitMegaPackCompilationInfo = function _shouldAwaitMegaPackCompilationInfo(processor, codeBytes) {
      if (!(codeBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES)) return false;
      if (processor && typeof processor._awaitMegaPackShaderCompilationInfo === 'boolean') {
        return processor._awaitMegaPackShaderCompilationInfo;
      }
      return !isNodeNonBrowserRuntimeLocal();
    };

    TargetProto.pumpRangedShaderCompileQueue = function pumpRangedShaderCompileQueue(processor) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
        processor._clearRangedShaderCompileQueue();
        return;
      }
      if (processor._rangedShaderCompileYielding === true) {
        return;
      }
      if (processor._rangedShaderMegaInFlight === true) {
        return;
      }
      const queueGen = processor._rangedShaderCompileQueueGen;
      const maxConc = processor._maxConcurrentShaderCompiles;
      const budgetMs = processor._shaderCompileSliceBudgetMs;
      const maxSyncPerSlice =
        typeof processor._maxSyncRangedShadersPerSlice === 'number' &&
        processor._maxSyncRangedShadersPerSlice >= 0
          ? processor._maxSyncRangedShadersPerSlice
          : MAX_SYNC_RANGED_SHADERS_PER_SLICE;
      const nowStartMs = processor._getNowMs();
      if (
        typeof processor._rangedShaderTurnSyncCompiles !== 'number' ||
        processor._rangedShaderTurnSyncCompiles <= 0
      ) {
        processor._rangedShaderTurnSyncCompiles = 0;
        processor._rangedShaderTurnStartMs = nowStartMs;
      }
      const sliceStartMs =
        typeof processor._rangedShaderTurnStartMs === 'number' && processor._rangedShaderTurnStartMs > 0
          ? processor._rangedShaderTurnStartMs
          : nowStartMs;
      let startedInSlice = 0;
      let bypassedPipelineCapacity = false;
      const stats = pumpStats(processor);

      while (
        processor._rangedShaderCompileQueue.length > 0 &&
        processor._rangedShaderMegaInFlight !== true &&
        (maxConc === 0 || processor._activeRangedShaderCompiles < maxConc)
      ) {
        const nextJob = processor._rangedShaderCompileQueue[this._selectNextRangedShaderIndex(processor)];
        const nextUrgent = isUrgentComputeJob(nextJob, processor._getNowMs());
        // #2419 / #663: Yield ranged shader compiles while GPU readbacks (`mapAsync`) are active so
        // heavy `createShaderModule` calls never starve guest readback fences into 2s timeouts.
        if (!nextUrgent && this._hasPendingReadbacksForShaderDefer(processor, nextJob)) {
          const nowRb = processor._getNowMs();
          if (!processor._rangedShaderReadbackYieldStartMs) {
            processor._rangedShaderReadbackYieldStartMs = nowRb;
          }
          if (nowRb - processor._rangedShaderReadbackYieldStartMs < DEFAULT_READBACK_DEFER_MAX_MS) {
            processor._rangedShaderWaitingForReadbacks = true;
            stats.readbackYields += 1;
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
            processor._scheduleRangedShaderCompilePump(true, DEFAULT_STALLED_SHADER_YIELD_MS);
            return;
          }
          processor._rangedShaderReadbackYieldStartMs = 0;
          processor._rangedShaderWaitingForReadbacks = false;
        } else {
          processor._rangedShaderReadbackYieldStartMs = 0;
          processor._rangedShaderWaitingForReadbacks = false;
        }

        const nextJobBytes =
          nextJob && typeof nextJob.byteLength === 'number' && Number.isFinite(nextJob.byteLength)
            ? nextJob.byteLength
            : 0;
        const nextIsMega = nextJobBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        if (nextIsMega && processor._activeRangedShaderCompiles > 0) {
          return;
        }

        // Wave-5 (#663, #1077, #2419): Yield shader compilation when AsyncPipelineCache is already at
        // capacity so shader compiles and pipeline compiles never pile up on Dawn simultaneously,
        // bounded by `_maxPipelineCapacityYieldMs` (or extended backoff for mega-shaders / stalls)
        // so slow compiles never starve Present or fence readbacks.
        const nextDemandCapacityBypass =
          !nextUrgent && isDemandCapacityBypassJob(processor, nextJob);
        if (
          nextDemandCapacityBypass &&
          processor._inSyncRangedEnqueue === true &&
          processor._isAsyncPipelineCacheAtCapacity()
        ) {
          processor._scheduleRangedShaderCompilePump(false);
          return;
        }
        if (nextUrgent || nextDemandCapacityBypass) stats.urgentBypasses += 1;
        if (
          !nextUrgent &&
          !nextDemandCapacityBypass &&
          !this._nextRangedShaderIsSlotAwaited(processor) &&
          (processor._isAsyncPipelineCacheAtCapacity() ||
            (nextIsMega && this._hasAsyncPipelineWork(processor)))
        ) {
          const nowMs = processor._getNowMs();
          const recentCompileStalled =
            typeof processor._lastRangedShaderCompileDurationMs === 'number' &&
            processor._lastRangedShaderCompileDurationMs >= DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS;
          const baseMaxYieldMs = processor._maxPipelineCapacityYieldMs;
          const effectiveMaxYieldMs =
            baseMaxYieldMs === 0
              ? 0
              : nextIsMega
                ? Math.max(baseMaxYieldMs, DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS)
                : recentCompileStalled
                  ? Math.max(baseMaxYieldMs, DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS)
                  : baseMaxYieldMs;
          const yieldStepMs = nextIsMega
            ? Math.min(64, effectiveMaxYieldMs > 0 ? effectiveMaxYieldMs : 64)
            : recentCompileStalled
              ? Math.min(
                  DEFAULT_STALLED_SHADER_YIELD_MS,
                  effectiveMaxYieldMs > 0 ? effectiveMaxYieldMs : DEFAULT_STALLED_SHADER_YIELD_MS
                )
              : DEFAULT_HEAVY_SHADER_YIELD_MS;
          if (processor._rangedShaderPipelineYieldStartMs === 0) {
            processor._rangedShaderPipelineYieldStartMs = nowMs;
          }
          // #2419: a mega shader's defer is bounded by its own time in the queue. The shared
          // yield clock restarts whenever a smaller shader bypasses capacity, so with a steady
          // trickle of small shaders and a never-idle pipeline cache it never reached the bound:
          // ~180 mega shaders (and their pipelines) stayed queued to the end of the run.
          const yieldElapsedMs =
            nextIsMega && typeof nextJob.enqueuedMs === 'number'
              ? nowMs - nextJob.enqueuedMs
              : nowMs - processor._rangedShaderPipelineYieldStartMs;
          const canStillYield =
            effectiveMaxYieldMs === 0 ||
            yieldElapsedMs < effectiveMaxYieldMs;
          if (canStillYield) {
            stats.capacityYields += 1;
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
            processor._scheduleRangedShaderCompilePump(true, yieldStepMs);
            if (
              !processor._rangedShaderWaitingForPipelineIdle &&
              processor.asyncPipelineCache &&
              typeof processor.asyncPipelineCache.whenIdle === 'function'
            ) {
              processor._rangedShaderWaitingForPipelineIdle = true;
              Promise.resolve(processor.asyncPipelineCache.whenIdle()).then(
                () => {
                  processor._rangedShaderWaitingForPipelineIdle = false;
                  processor._rangedShaderPipelineYieldStartMs = 0;
                  processor._lastRangedShaderCompileDurationMs = 0;
                  if (processor._destroyed || processor._deviceLost || processor._deviceRecovering) {
                    return;
                  }
                  if (processor._rangedShaderCompileQueue.length > 0 && !processor._rangedShaderCompileYielding) {
                    processor._rangedShaderTurnSyncCompiles = 0;
                    processor._rangedShaderTurnStartMs = 0;
                    // Schedule via macrotask instead of pumping synchronously in the microtask so
                    // wgpu_worker drains gpuRing Present/readbacks before any queued mega-shader.
                    processor._scheduleRangedShaderCompilePump(true, DEFAULT_STALLED_SHADER_YIELD_MS);
                  }
                },
                () => {
                  processor._rangedShaderWaitingForPipelineIdle = false;
                  processor._rangedShaderPipelineYieldStartMs = 0;
                  processor._lastRangedShaderCompileDurationMs = 0;
                }
              );
            }
            return;
          }
          // Pipeline capacity yield cap reached: allow forward progress for ONE shader compile,
          // then yield a macrotask before attempting another while pipelines stay saturated.
          processor._rangedShaderPipelineYieldStartMs = 0;
          bypassedPipelineCapacity = true;
        } else {
          processor._rangedShaderPipelineYieldStartMs = 0;
        }

        if (startedInSlice > 0 && budgetMs > 0) {
          const elapsed = processor._getNowMs() - sliceStartMs;
          if (elapsed >= budgetMs) {
            processor._scheduleRangedShaderCompilePump(true);
            return;
          }
        }

        const job = processor._dequeueNextRangedShaderCompileJob();
        if (!job) {
          continue;
        }
        const isHeavyShader =
          typeof job.byteLength === 'number' &&
          Number.isFinite(job.byteLength) &&
          job.byteLength > DEFAULT_HEAVY_SHADER_YIELD_BYTES;
        const isMegaShader =
          typeof job.byteLength === 'number' &&
          Number.isFinite(job.byteLength) &&
          job.byteLength >= DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        startedInSlice += 1;
        processor._activeRangedShaderCompiles += 1;
        if (isMegaShader) {
          processor._rangedShaderMegaInFlight = true;
        }
        if (processor._activeRangedShaderCompiles > processor._peakConcurrentRangedShaderCompiles) {
          processor._peakConcurrentRangedShaderCompiles = processor._activeRangedShaderCompiles;
        }

        const compileStartMs = processor._getNowMs();
        const jobUrgent = isUrgentComputeJob(job, compileStartMs);
        let outcome = null;
        try {
          outcome = job.runCompile();
        } catch (_) {
          outcome = null;
        }
        const compileDurationMs = Math.max(0, processor._getNowMs() - compileStartMs);
        stats.compiles += 1;
        if (jobUrgent) stats.urgentCompiles += 1;
        stats.syncMs += compileDurationMs;
        if (compileDurationMs > stats.maxSyncMs) stats.maxSyncMs = compileDurationMs;

        if (!outcome || typeof outcome !== 'object') {
          // Job was superseded, oversized, or threw before creating a shader module — release slot immediately.
          if (processor._rangedShaderCompileQueueGen === queueGen) {
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
          }
          job.resolve(null);
          continue;
        }

        processor._lastRangedShaderCompileDurationMs = compileDurationMs;
        const isSlowCompile = compileDurationMs >= DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS;

        const compilationPromise =
          outcome.compilationPromise && typeof outcome.compilationPromise.then === 'function'
            ? outcome.compilationPromise
            : null;
        const finalize = typeof outcome.finalize === 'function' ? outcome.finalize : null;

        if (compilationPromise) {
          let settled = false;
          let timeoutId = null;
          const onSettled = (timedOut) => {
            if (settled) {
              return;
            }
            settled = true;
            if (timeoutId !== null) {
              clearTimeout(timeoutId);
              processor._rangedShaderCompileActiveTimers.delete(timeoutId);
              timeoutId = null;
            }
            if (processor._rangedShaderCompileQueueGen !== queueGen) {
              job.resolve(null);
              return;
            }
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
            if (timedOut) {
              processor._rangedShaderCompileTimeouts += 1;
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] ranged shader getCompilationInfo() timed out after ${processor._shaderCompileInfoTimeoutMs}ms (queued=${processor._rangedShaderCompileQueue.length}, frame=${processor.frameCount}); releasing compile slot`
              );
            }
            let result = null;
            if (finalize) {
              try {
                result = finalize();
              } catch (_) {
                result = null;
              }
            }
            job.resolve(result);
            this._notifyDeferredMegaComputeReady(processor);
            if (
              !processor._destroyed &&
              !processor._deviceLost &&
              !processor._deviceRecovering &&
              processor._rangedShaderCompileQueue.length > 0
            ) {
              const elapsedAfter = processor._getNowMs() - sliceStartMs;
              const megaCooldown = isMegaShader ? this._resolveMegaShaderCooldownMs(processor) : 0;
              const needMacrotaskYield =
                isMegaShader ||
                isSlowCompile ||
                isHeavyShader ||
                bypassedPipelineCapacity ||
                (budgetMs > 0 && elapsedAfter >= budgetMs);
              const baseDelay = isSlowCompile
                ? processor._isAsyncPipelineCacheAtCapacity()
                  ? DEFAULT_STALLED_SHADER_YIELD_MS
                  : DEFAULT_HEAVY_SHADER_YIELD_MS
                : isHeavyShader || bypassedPipelineCapacity
                  ? DEFAULT_HEAVY_SHADER_YIELD_MS
                  : 0;
              processor._scheduleRangedShaderCompilePump(
                needMacrotaskYield,
                megaCooldown > baseDelay ? megaCooldown : baseDelay
              );
            }
          };
          if (processor._shaderCompileInfoTimeoutMs > 0) {
            timeoutId = setTimeout(() => {
              onSettled(true);
            }, processor._shaderCompileInfoTimeoutMs);
            processor._rangedShaderCompileActiveTimers.add(timeoutId);
          }
          compilationPromise.then(
            () => onSettled(false),
            () => onSettled(false)
          );
        } else {
          // #2419 / #663: Non-blocking pack shader path: release the compile slot and commit
          // immediately after device.createShaderModule() returns so pending CreateRenderPipeline2
          // calls are unblocked without waiting on Dawn's getCompilationInfo() IPC wire.
          // Cap synchronous compiles per macrotask slice and always yield after any slow (>=8ms)
          // or heavy (>64 KiB) compile so wgpu_worker.onmessage (drain-ring / Present / mapAsync)
          // can never starve and trip the guest render-hang watchdog.
          if (processor._rangedShaderCompileQueueGen === queueGen) {
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
          }
          processor._rangedShaderTurnSyncCompiles += 1;
          let result = null;
          if (finalize) {
            try {
              result = finalize();
            } catch (_) {
              result = null;
            }
          }
          job.resolve(result);
          this._notifyDeferredMegaComputeReady(processor);
          if (
            processor._destroyed ||
            processor._deviceLost ||
            processor._deviceRecovering ||
            processor._rangedShaderCompileQueueGen !== queueGen
          ) {
            return;
          }
          const hasMoreRangedWork =
            processor._rangedShaderCompileQueue.length > 0 ||
            (processor._inFlightRangedShaders && processor._inFlightRangedShaders.size > 0);
          if (hasMoreRangedWork) {
            const elapsedAfter = processor._getNowMs() - sliceStartMs;
            const hitSyncSliceCap =
              maxSyncPerSlice > 0 &&
              processor._rangedShaderTurnSyncCompiles >=
                (jobUrgent && maxSyncPerSlice < URGENT_COMPUTE_SYNC_PER_SLICE ? URGENT_COMPUTE_SYNC_PER_SLICE : maxSyncPerSlice);
            const megaCooldown =
              isMegaShader || compileDurationMs >= 250
                ? this._resolveMegaShaderCooldownMs(processor)
                : 0;
            const needMacrotaskYield =
              isMegaShader ||
              megaCooldown > 0 ||
              isSlowCompile ||
              isHeavyShader ||
              bypassedPipelineCapacity ||
              hitSyncSliceCap ||
              (budgetMs > 0 && elapsedAfter >= budgetMs);
            if (needMacrotaskYield) {
              processor._rangedShaderCompileYields += 1;
              processor._rangedShaderCompileYielding = true;
              const baseDelay = isSlowCompile
                ? processor._isAsyncPipelineCacheAtCapacity()
                  ? DEFAULT_STALLED_SHADER_YIELD_MS
                  : DEFAULT_HEAVY_SHADER_YIELD_MS
                : isHeavyShader || bypassedPipelineCapacity
                  ? DEFAULT_HEAVY_SHADER_YIELD_MS
                  : 0;
              const yieldDelay = megaCooldown > baseDelay ? megaCooldown : baseDelay;
              const timerId = setTimeout(() => {
                processor._rangedShaderCompileActiveTimers.delete(timerId);
                if (processor._rangedShaderCompilePumpTimer === timerId) {
                  processor._rangedShaderCompilePumpTimer = null;
                }
                if (processor._rangedShaderCompileQueueGen !== queueGen) {
                  return;
                }
                processor._rangedShaderCompileYielding = false;
                processor._rangedShaderTurnSyncCompiles = 0;
                processor._rangedShaderTurnStartMs = 0;
                if (
                  !processor._destroyed &&
                  !processor._deviceLost &&
                  !processor._deviceRecovering &&
                  processor._rangedShaderCompileQueue.length > 0
                ) {
                  processor._pumpRangedShaderCompileQueue();
                }
              }, yieldDelay);
              if (processor._rangedShaderCompilePumpTimer !== null) {
                clearTimeout(processor._rangedShaderCompilePumpTimer);
                processor._rangedShaderCompileActiveTimers.delete(processor._rangedShaderCompilePumpTimer);
                processor._rangedShaderCompilePumpTimer = null;
              }
              processor._rangedShaderCompileActiveTimers.add(timerId);
              processor._rangedShaderCompilePumpTimer = timerId;
              return;
            }
          } else {
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
          }
        }
      }
    };
  }

  const api = {
    installWgpuResourceShaderQueueOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceShaderQueueOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
