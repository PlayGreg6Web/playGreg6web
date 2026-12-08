// Lossless auxiliary GPU pool idle trimming, memory-pressure wiring, profile scaling,
// and byte accounting for untracked Dawn GPU-process pools (#2419):
//   1. WgpuStagingPool._gpuDetileSrcBuffer (growth cap >16 MiB + 30-frame idle reclaim)
//   2. RenderStatePacketHandler._paddedBufferCache (32 MiB soft cap + 30-frame idle trim)
//   3. PassAliasResolver scratch buffer & texture pools (low-RAM scaling + pressure/transient trim)
//
// Zero external dependencies; dual classic Web Worker (importScripts +
// globalThis.PlayGta6WgpuAuxPoolTrimmer, idempotent double-load safe) and Node.js CommonJS
// (module.exports) compatible. Strictly lossless: never drops mip levels, downscales, or
// destroys in-use / pending GPU resources.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuAuxPoolTrimmer) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuAuxPoolTrimmer;
    }
    return;
  }

  const DETILE_GROWTH_DOUBLE_CAP_BYTES = 16 * 1024 * 1024;
  const DETILE_LARGE_ALIGN_BYTES = 1 * 1024 * 1024;
  const DEFAULT_DETILE_IDLE_FRAMES = 30;
  const DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES = 32 * 1024 * 1024;
  const LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES = 16 * 1024 * 1024;
  const DEFAULT_PADDED_BUFFER_IDLE_FRAMES = 30;
  const DEFAULT_PASS_ALIAS_BUFFER_BUDGET_BYTES = 256 * 1024 * 1024;
  const DEFAULT_PASS_ALIAS_TEXTURE_BUDGET_BYTES = 128 * 1024 * 1024;
  const LOW_RAM_PASS_ALIAS_BUFFER_BUDGET_BYTES = 64 * 1024 * 1024;
  const LOW_RAM_PASS_ALIAS_TEXTURE_BUDGET_BYTES = 32 * 1024 * 1024;

  const AUX_POOL_NAMES = Object.freeze({ DETILE_SRC: 'detileSrc', PADDED_BUFFERS: 'paddedBuffers', PASS_ALIAS_SCRATCH: 'passAliasScratch', TEXTURE_REUSE: 'textureReusePool' });
  const PRESSURE_TARGET_RATIOS = Object.freeze({ normal: 1.0, low: 1.0, moderate: 0.5, high: 0.25, critical: 0.0 });

  let _cachedFallbackResMod = null;
  function getFallbackResourcesMod() {
    if (_cachedFallbackResMod) return _cachedFallbackResMod;
    const ext =
      (globalScope && globalScope.PlayGta6BindGroupFallbackResources) ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupFallbackResources) ||
      (typeof require === 'function' ? (() => { try { return require('./bind_group_fallback_resources.js'); } catch (_) { return null; } })() : null);
    if (ext) _cachedFallbackResMod = ext;
    return ext || null;
  }

  function nonNegativeInt(value, fallback = 0) {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.floor(value) : fallback;
  }

  function isLowRamProfile(profileName) {
    if (typeof profileName !== 'string' || profileName.length === 0) return false;
    const lower = profileName.trim().toLowerCase();
    return lower === 'low' || lower === 'low-ram' || lower === 'lowram' || lower === '16gb';
  }

  function normalizePressureLevel(level) {
    if (typeof level !== 'string' || level.length === 0) return 'moderate';
    const lower = level.trim().toLowerCase();
    if (lower === 'elevated' || lower === 'fair') return 'moderate';
    if (lower === 'serious') return 'high';
    if (lower === 'none' || lower === 'nominal') return 'normal';
    return Object.prototype.hasOwnProperty.call(PRESSURE_TARGET_RATIOS, lower) ? lower : 'moderate';
  }

  function safeDestroyGpuObj(obj) {
    if (!obj || obj.destroyed === true || typeof obj.destroy !== 'function') return;
    try { obj.destroy(); } catch (_) {}
  }

  function resolveRenderStateExtension(processor) {
    if (!processor || typeof processor !== 'object') return null;
    if (typeof processor._getRenderStateExtension === 'function') {
      try { const ext = processor._getRenderStateExtension(); if (ext) return ext; } catch (_) {}
    }
    return processor.extension && processor.extension._paddedBufferCache instanceof Map ? processor.extension : null;
  }

  function getPaddedBufferBytesFromHandler(handler) {
    if (!handler || typeof handler !== 'object') return 0;
    if (typeof handler._totalPaddedBytes === 'number' && Number.isFinite(handler._totalPaddedBytes)) {
      return Math.max(0, Math.floor(handler._totalPaddedBytes));
    }
    const cache = handler._paddedBufferCache;
    if (!(cache instanceof Map) || cache.size === 0) return 0;
    let total = 0;
    for (const rec of cache.values()) {
      if (rec) total += nonNegativeInt(rec.bytes ?? rec.paddedSize ?? (rec.buffer && rec.buffer.size), 0);
    }
    return total;
  }

  function getPoolLiveBytes(pool) {
    if (!pool) return 0;
    if (pool._stats && typeof pool._stats.liveBytes === 'number') return nonNegativeInt(pool._stats.liveBytes, 0);
    if (typeof pool.getStats === 'function') { const st = pool.getStats(); return nonNegativeInt(st && st.liveBytes, 0); }
    return 0;
  }

  /**
   * Compute next `_gpuDetileSrcBuffer` size: <= 16 MiB uses 2x doubling (capped at 16 MiB);
   * > 16 MiB rounds up to the next 1 MiB instead of doubling huge buffers.
   */
  function computeDetileSrcNextSize(requiredBytes, prevBytes = 0, granularity = 4096, effectiveMaxSize = 0) {
    if (typeof requiredBytes !== 'number' || !Number.isFinite(requiredBytes) || requiredBytes <= 0) return 0;
    if (effectiveMaxSize > 0 && requiredBytes > effectiveMaxSize) return 0;
    const gran = nonNegativeInt(granularity, 4096) || 4096;
    const prev = nonNegativeInt(prevBytes, 0);
    let nextSize;
    if (requiredBytes > DETILE_GROWTH_DOUBLE_CAP_BYTES) {
      nextSize = Math.ceil(requiredBytes / DETILE_LARGE_ALIGN_BYTES) * DETILE_LARGE_ALIGN_BYTES;
    } else {
      const alignedReq = Math.max(gran, Math.ceil(requiredBytes / gran) * gran);
      nextSize = prev > 0 ? Math.max(alignedReq, Math.min(DETILE_GROWTH_DOUBLE_CAP_BYTES, prev * 2)) : alignedReq;
    }
    if (effectiveMaxSize > 0 && nextSize > effectiveMaxSize) {
      nextSize = Math.floor(effectiveMaxSize / 4) * 4;
      if (nextSize < requiredBytes) return 0;
    }
    return nextSize;
  }

  function destroyDetileSrcOnPool(stagingPool) {
    const buf = stagingPool._gpuDetileSrcBuffer;
    const bytes = nonNegativeInt(stagingPool._gpuDetileSrcBufferBytes, 0);
    stagingPool._gpuDetileSrcBuffer = null;
    stagingPool._gpuDetileSrcBufferBytes = 0;
    stagingPool._lastGpuDetileSrcBufferUseFrame = -1;
    safeDestroyGpuObj(buf);
    if (bytes > 0) {
      if (typeof stagingPool._trimCount === 'number') stagingPool._trimCount += 1;
      if (typeof stagingPool._bytesReclaimed === 'number') stagingPool._bytesReclaimed += bytes;
      if (typeof stagingPool._reclaimedBytesTotal === 'number') stagingPool._reclaimedBytesTotal += bytes;
    }
    return bytes;
  }

  function reclaimIdleDetileSrcBuffer(stagingPool, currentFrame, maxIdleFrames = DEFAULT_DETILE_IDLE_FRAMES, hasPendingGpuDetile = false) {
    if (!stagingPool || stagingPool._destroyed || !stagingPool._gpuDetileSrcBuffer || hasPendingGpuDetile === true) return 0;
    const frame = typeof currentFrame === 'number' && Number.isFinite(currentFrame) ? Math.floor(currentFrame) : nonNegativeInt(stagingPool._currentFrame, 0);
    const lastUse = stagingPool._lastGpuDetileSrcBufferUseFrame;
    if (typeof lastUse !== 'number' || lastUse < 0 || frame - lastUse < nonNegativeInt(maxIdleFrames, DEFAULT_DETILE_IDLE_FRAMES)) return 0;
    return destroyDetileSrcOnPool(stagingPool);
  }

  function trimDetileSrcBuffer(stagingPool, targetBytes = 0, hasPendingGpuDetile = false) {
    if (!stagingPool || stagingPool._destroyed || !stagingPool._gpuDetileSrcBuffer || hasPendingGpuDetile === true) return 0;
    if (nonNegativeInt(stagingPool._gpuDetileSrcBufferBytes, 0) <= nonNegativeInt(targetBytes, 0)) return 0;
    return destroyDetileSrcOnPool(stagingPool);
  }

  function trimSingleScratchPool(pool, target, frame, destroyFn) {
    if (!pool || typeof pool.trimIdle !== 'function') return 0;
    const savedBudget = pool.softBudgetBytes;
    const savedMinIdle = pool.pressureMinIdleFrames;
    try {
      pool.softBudgetBytes = target;
      pool.pressureMinIdleFrames = 0;
      return nonNegativeInt(pool.trimIdle(frame, destroyFn), 0);
    } finally {
      pool.softBudgetBytes = savedBudget;
      pool.pressureMinIdleFrames = savedMinIdle;
    }
  }

  /**
   * Trim idle/unused scratch buffers & textures in PassAliasResolver down to `targetBytes`.
   * Never touches in-use entries (indices `[0 .. bucket.used - 1]` remain protected by `trimIdle`).
   */
  function trimPassAliasPools(resolver, targetBytes, pressureLevel = 'moderate') {
    const zero = { reclaimedBytes: 0, bufferReclaimedBytes: 0, textureReclaimedBytes: 0, evictedBuffers: 0, evictedTextures: 0, remainingBytes: 0 };
    if (!resolver || resolver._destroyed) return zero;
    const bufPool = resolver._bufferPool || null;
    const texPool = resolver._texturePool || null;
    const bufBefore = getPoolLiveBytes(bufPool);
    const texBefore = getPoolLiveBytes(texPool);
    const totalBefore = bufBefore + texBefore;
    if (totalBefore === 0) return zero;

    const level = normalizePressureLevel(pressureLevel);
    const totalTarget =
      typeof targetBytes === 'number' && Number.isFinite(targetBytes) && targetBytes >= 0
        ? Math.floor(targetBytes)
        : Math.floor(
            (nonNegativeInt(bufPool && bufPool.softBudgetBytes, DEFAULT_PASS_ALIAS_BUFFER_BUDGET_BYTES) +
              nonNegativeInt(texPool && texPool.softBudgetBytes, DEFAULT_PASS_ALIAS_TEXTURE_BUDGET_BYTES)) *
              PRESSURE_TARGET_RATIOS[level]
          );
    if (totalBefore <= totalTarget && level !== 'critical') {
      return { reclaimedBytes: 0, bufferReclaimedBytes: 0, textureReclaimedBytes: 0, evictedBuffers: 0, evictedTextures: 0, remainingBytes: totalBefore };
    }

    let bufTarget = Math.min(bufBefore, Math.floor((totalTarget * 2) / 3));
    let texTarget = Math.min(texBefore, Math.max(0, totalTarget - bufTarget));
    let leftover = Math.max(0, totalTarget - bufTarget - texTarget);
    if (leftover > 0 && bufBefore > bufTarget) { const add = Math.min(leftover, bufBefore - bufTarget); bufTarget += add; leftover -= add; }
    if (leftover > 0 && texBefore > texTarget) texTarget += Math.min(leftover, texBefore - texTarget);

    const trimFrame = nonNegativeInt(resolver._frameCount, 0);
    const evictedBuffers =
      bufBefore > bufTarget
        ? trimSingleScratchPool(bufPool, bufTarget, trimFrame, typeof resolver._destroyBufferBound === 'function' ? resolver._destroyBufferBound : safeDestroyGpuObj)
        : 0;
    if (evictedBuffers > 0 && resolver._mergeBgCache && typeof resolver._mergeBgCache.clear === 'function') {
      resolver._mergeBgCache.clear();
    }
    const evictedTextures =
      texBefore > texTarget
        ? trimSingleScratchPool(texPool, texTarget, trimFrame, typeof resolver._destroyTextureBound === 'function' ? resolver._destroyTextureBound : safeDestroyGpuObj)
        : 0;

    const bufAfter = getPoolLiveBytes(bufPool);
    const texAfter = getPoolLiveBytes(texPool);
    const bufferReclaimedBytes = Math.max(0, bufBefore - bufAfter);
    const textureReclaimedBytes = Math.max(0, texBefore - texAfter);
    return {
      reclaimedBytes: bufferReclaimedBytes + textureReclaimedBytes,
      bufferReclaimedBytes, textureReclaimedBytes, evictedBuffers, evictedTextures,
      remainingBytes: bufAfter + texAfter,
    };
  }

  function applyPassAliasPoolProfile(resolver, profileName) {
    if (!resolver || resolver._destroyed) return false;
    const lowRam = isLowRamProfile(profileName);
    const bufPool = resolver._bufferPool;
    const texPool = resolver._texturePool;
    if (lowRam) {
      if (bufPool && typeof bufPool.softBudgetBytes === 'number') {
        if (resolver._auxDefaultBufferBudgetBytes === undefined) resolver._auxDefaultBufferBudgetBytes = bufPool.softBudgetBytes;
        bufPool.softBudgetBytes = Math.min(bufPool.softBudgetBytes, LOW_RAM_PASS_ALIAS_BUFFER_BUDGET_BYTES);
      }
      if (texPool && typeof texPool.softBudgetBytes === 'number') {
        if (resolver._auxDefaultTextureBudgetBytes === undefined) resolver._auxDefaultTextureBudgetBytes = texPool.softBudgetBytes;
        texPool.softBudgetBytes = Math.min(texPool.softBudgetBytes, LOW_RAM_PASS_ALIAS_TEXTURE_BUDGET_BYTES);
      }
      return true;
    }
    if (resolver._auxDefaultBufferBudgetBytes !== undefined && bufPool) bufPool.softBudgetBytes = resolver._auxDefaultBufferBudgetBytes;
    if (resolver._auxDefaultTextureBudgetBytes !== undefined && texPool) texPool.softBudgetBytes = resolver._auxDefaultTextureBudgetBytes;
    return false;
  }

  function applyAuxPoolProfile(processor, profileOrName = null) {
    if (!processor || processor._destroyed) return { lowRam: false };
    const profileName =
      typeof profileOrName === 'string' && profileOrName.length > 0
        ? profileOrName
        : (profileOrName && typeof profileOrName.name === 'string' && profileOrName.name) ||
          (typeof processor._memoryProfile === 'string' && processor._memoryProfile) ||
          (typeof processor._perfProfileName === 'string' && processor._perfProfileName) ||
          'default';
    const lowRam = isLowRamProfile(profileName);
    if (processor._passAliasResolver) applyPassAliasPoolProfile(processor._passAliasResolver, profileName);
    if (processor._textureReusePool && !processor._textureReusePool._destroyed && typeof processor._textureReusePool.applyProfile === 'function') {
      processor._textureReusePool.applyProfile(profileName);
    }
    const rsExt = resolveRenderStateExtension(processor);
    const paddedBudget = lowRam ? LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES : DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES;
    if (rsExt && !rsExt._hasExplicitPaddedBufferBudget) rsExt._paddedBufferSoftBudgetBytes = paddedBudget;
    return {
      lowRam,
      passAliasBufferBudgetBytes: lowRam ? LOW_RAM_PASS_ALIAS_BUFFER_BUDGET_BYTES : DEFAULT_PASS_ALIAS_BUFFER_BUDGET_BYTES,
      passAliasTextureBudgetBytes: lowRam ? LOW_RAM_PASS_ALIAS_TEXTURE_BUDGET_BYTES : DEFAULT_PASS_ALIAS_TEXTURE_BUDGET_BYTES,
      paddedBufferSoftBudgetBytes: paddedBudget,
    };
  }

  function getAuxPoolStats(processor) {
    const detileSrcBytes =
      processor && processor._stagingHelper && !processor._stagingHelper._destroyed
        ? nonNegativeInt(processor._stagingHelper._gpuDetileSrcBufferBytes, 0)
        : processor && typeof processor._gpuDetileSrcBufferBytes === 'number'
          ? nonNegativeInt(processor._gpuDetileSrcBufferBytes, 0)
          : 0;
    const rsExt = resolveRenderStateExtension(processor);
    const paddedBufferBytes = rsExt ? getPaddedBufferBytesFromHandler(rsExt) : 0;
    const resolver = processor && processor._passAliasResolver;
    const passAliasBufferBytes = resolver && !resolver._destroyed ? getPoolLiveBytes(resolver._bufferPool) : 0;
    const passAliasTextureBytes = resolver && !resolver._destroyed ? getPoolLiveBytes(resolver._texturePool) : 0;
    const reusePool = processor && processor._textureReusePool && !processor._textureReusePool._destroyed ? processor._textureReusePool : null;
    const reuseStats = reusePool && typeof reusePool.getStats === 'function' ? reusePool.getStats() : null;
    const textureReusePoolBytes = reuseStats ? nonNegativeInt(reuseStats.bytes, 0) : 0;
    const auxPoolBytes = detileSrcBytes + paddedBufferBytes + passAliasBufferBytes + passAliasTextureBytes + textureReusePoolBytes;
    const breakdown = { detileSrcBytes, paddedBufferBytes, passAliasBufferBytes, passAliasTextureBytes };
    if (reusePool !== null) breakdown.textureReusePoolBytes = textureReusePoolBytes;
    return { auxPoolBytes, detileSrcBytes, paddedBufferBytes, passAliasBufferBytes, passAliasTextureBytes, textureReusePoolBytes, textureReusePool: reuseStats, breakdown };
  }

  function trimPaddedBuffersOnHandler(handler, currentFrame, maxIdleFrames, targetBytes) {
    if (!handler || !(handler._paddedBufferCache instanceof Map) || handler._paddedBufferCache.size === 0) {
      return { reclaimedCount: 0, reclaimedBytes: 0, remainingBytes: 0 };
    }
    if (typeof handler.trimIdlePaddedBuffers === 'function') return handler.trimIdlePaddedBuffers(currentFrame, maxIdleFrames, targetBytes);
    const fb = getFallbackResourcesMod();
    if (fb && typeof fb.trimIdlePaddedBuffers === 'function') return fb.trimIdlePaddedBuffers(handler, currentFrame, maxIdleFrames, targetBytes);
    return { reclaimedCount: 0, reclaimedBytes: 0, remainingBytes: getPaddedBufferBytesFromHandler(handler) };
  }

  function trimIdleAuxPoolsOnEndFrame(processor, currentFrame, options = null) {
    if (!processor || processor._destroyed) return 0;
    const opts = options && typeof options === 'object' ? options : null;
    const frame = typeof currentFrame === 'number' && Number.isFinite(currentFrame) ? Math.floor(currentFrame) : Math.max(0, nonNegativeInt(processor.frameCount, 0));
    let reclaimed = 0;
    const staging = processor._stagingHelper;
    if (staging && !staging._destroyed && staging._gpuDetileSrcBuffer) {
      reclaimed += reclaimIdleDetileSrcBuffer(staging, frame, opts ? nonNegativeInt(opts.detileIdleFrames, DEFAULT_DETILE_IDLE_FRAMES) : DEFAULT_DETILE_IDLE_FRAMES, Boolean(processor._hasPendingGpuDetile));
    }
    const rsExt = resolveRenderStateExtension(processor);
    if (rsExt && rsExt._paddedBufferCache instanceof Map && rsExt._paddedBufferCache.size > 0) {
      const pRes = trimPaddedBuffersOnHandler(rsExt, frame, opts ? nonNegativeInt(opts.paddedIdleFrames, DEFAULT_PADDED_BUFFER_IDLE_FRAMES) : DEFAULT_PADDED_BUFFER_IDLE_FRAMES, 0);
      reclaimed += nonNegativeInt(pRes && pRes.reclaimedBytes, 0);
    }
    if (processor._textureReusePool && !processor._textureReusePool._destroyed && typeof processor._textureReusePool.endFrame === 'function') {
      const rRes = processor._textureReusePool.endFrame(frame);
      reclaimed += nonNegativeInt(rRes && rRes.reclaimedBytes, 0);
    }
    return reclaimed;
  }

  function trimAuxGpuPools(processor, options = null) {
    if (!processor || processor._destroyed) {
      return { reclaimedBytes: 0, reclaimedCount: 0, detileSrcReclaimedBytes: 0, paddedBufferReclaimedBytes: 0, passAliasReclaimedBytes: 0, textureReuseReclaimedBytes: 0 };
    }
    const opts = options && typeof options === 'object' ? options : null;
    const level = opts && typeof opts.level === 'string' ? normalizePressureLevel(opts.level) : 'critical';
    const ratio = PRESSURE_TARGET_RATIOS[level];
    const frame = Math.max(0, nonNegativeInt(processor.frameCount, 0));
    let detileSrcReclaimedBytes = 0;
    let paddedBufferReclaimedBytes = 0;
    let passAliasReclaimedBytes = 0;
    let textureReuseReclaimedBytes = 0;
    let reclaimedCount = 0;
    if (processor._stagingHelper && !processor._stagingHelper._destroyed && processor._stagingHelper._gpuDetileSrcBuffer) {
      detileSrcReclaimedBytes = trimDetileSrcBuffer(processor._stagingHelper, opts && typeof opts.detileTargetBytes === 'number' ? nonNegativeInt(opts.detileTargetBytes, 0) : 0, Boolean(processor._hasPendingGpuDetile));
      if (detileSrcReclaimedBytes > 0) reclaimedCount += 1;
    }
    const rsExt = resolveRenderStateExtension(processor);
    if (rsExt && rsExt._paddedBufferCache instanceof Map && rsExt._paddedBufferCache.size > 0) {
      const softBudget = nonNegativeInt(rsExt._paddedBufferSoftBudgetBytes, DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES);
      const paddedTarget = opts && typeof opts.paddedTargetBytes === 'number' ? nonNegativeInt(opts.paddedTargetBytes, 0) : Math.floor(softBudget * ratio);
      const pRes = trimPaddedBuffersOnHandler(rsExt, frame, opts && typeof opts.paddedMaxIdleFrames === 'number' ? nonNegativeInt(opts.paddedMaxIdleFrames, 1) : 1, paddedTarget);
      paddedBufferReclaimedBytes = nonNegativeInt(pRes && pRes.reclaimedBytes, 0);
      reclaimedCount += nonNegativeInt(pRes && pRes.reclaimedCount, 0);
    }
    if (processor._passAliasResolver && !processor._passAliasResolver._destroyed) {
      const aliasTarget = opts && typeof opts.passAliasTargetBytes === 'number' ? nonNegativeInt(opts.passAliasTargetBytes, 0) : opts && typeof opts.level === 'string' ? undefined : 0;
      const aRes = trimPassAliasPools(processor._passAliasResolver, aliasTarget, level);
      passAliasReclaimedBytes = nonNegativeInt(aRes && aRes.reclaimedBytes, 0);
      reclaimedCount += nonNegativeInt(aRes && aRes.evictedBuffers, 0) + nonNegativeInt(aRes && aRes.evictedTextures, 0);
    }
    if (processor._textureReusePool && !processor._textureReusePool._destroyed && typeof processor._textureReusePool.trimToBytes === 'function') {
      const rp = processor._textureReusePool;
      const evBefore = nonNegativeInt(rp._evictions, 0);
      const reuseTarget = opts && typeof opts.textureReuseTargetBytes === 'number' ? nonNegativeInt(opts.textureReuseTargetBytes, 0) : Math.floor(nonNegativeInt(rp._maxPoolBytes, 0) * ratio);
      const frameActive = typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
      textureReuseReclaimedBytes = nonNegativeInt(rp.trimToBytes(reuseTarget, { includePending: !frameActive }), 0);
      reclaimedCount += Math.max(0, nonNegativeInt(rp._evictions, 0) - evBefore);
    }
    return {
      reclaimedBytes: detileSrcReclaimedBytes + paddedBufferReclaimedBytes + passAliasReclaimedBytes + textureReuseReclaimedBytes,
      reclaimedCount, detileSrcReclaimedBytes, paddedBufferReclaimedBytes, passAliasReclaimedBytes, textureReuseReclaimedBytes,
    };
  }

  function registerAuxMemoryPressurePools(processor, mp) {
    if (!processor || !mp || typeof mp.registerPool !== 'function') return false;
    mp.registerPool({
      name: AUX_POOL_NAMES.TEXTURE_REUSE, priority: 70,
      getBytes: () => (processor._textureReusePool && !processor._textureReusePool._destroyed ? nonNegativeInt(processor._textureReusePool.totalBytes, 0) : 0),
      trimToBytes: (targetBytes) => {
        const rp = processor._textureReusePool;
        if (!rp || rp._destroyed || typeof rp.trimToBytes !== 'function') return 0;
        const frameActive = typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
        return nonNegativeInt(rp.trimToBytes(targetBytes, { includePending: !frameActive }), 0);
      },
    });
    mp.registerPool({
      name: AUX_POOL_NAMES.DETILE_SRC, priority: 65,
      getBytes: () => (processor._stagingHelper && !processor._stagingHelper._destroyed ? nonNegativeInt(processor._stagingHelper._gpuDetileSrcBufferBytes, 0) : 0),
      trimToBytes: (targetBytes) => trimDetileSrcBuffer(processor._stagingHelper, targetBytes, Boolean(processor._hasPendingGpuDetile)),
    });
    mp.registerPool({
      name: AUX_POOL_NAMES.PADDED_BUFFERS, priority: 60,
      getBytes: () => getPaddedBufferBytesFromHandler(resolveRenderStateExtension(processor)),
      trimToBytes: (targetBytes) => {
        const rsExt = resolveRenderStateExtension(processor);
        return rsExt ? nonNegativeInt(trimPaddedBuffersOnHandler(rsExt, Math.max(0, nonNegativeInt(processor.frameCount, 0)), 1, targetBytes).reclaimedBytes, 0) : 0;
      },
    });
    mp.registerPool({
      name: AUX_POOL_NAMES.PASS_ALIAS_SCRATCH, priority: 55,
      getBytes: () => { const r = processor._passAliasResolver; return r && !r._destroyed ? getPoolLiveBytes(r._bufferPool) + getPoolLiveBytes(r._texturePool) : 0; },
      trimToBytes: (targetBytes, level) => nonNegativeInt(trimPassAliasPools(processor._passAliasResolver, targetBytes, level || 'moderate').reclaimedBytes, 0),
    });
    return true;
  }

  function unregisterAuxMemoryPressurePools(mp) {
    if (!mp || typeof mp.unregisterPool !== 'function') return;
    mp.unregisterPool(AUX_POOL_NAMES.TEXTURE_REUSE);
    mp.unregisterPool(AUX_POOL_NAMES.DETILE_SRC);
    mp.unregisterPool(AUX_POOL_NAMES.PADDED_BUFFERS);
    mp.unregisterPool(AUX_POOL_NAMES.PASS_ALIAS_SCRATCH);
  }

  const exportedApi = Object.freeze({
    DETILE_GROWTH_DOUBLE_CAP_BYTES, DETILE_LARGE_ALIGN_BYTES, DEFAULT_DETILE_IDLE_FRAMES,
    DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES, LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES, DEFAULT_PADDED_BUFFER_IDLE_FRAMES,
    DEFAULT_PASS_ALIAS_BUFFER_BUDGET_BYTES, DEFAULT_PASS_ALIAS_TEXTURE_BUDGET_BYTES,
    LOW_RAM_PASS_ALIAS_BUFFER_BUDGET_BYTES, LOW_RAM_PASS_ALIAS_TEXTURE_BUDGET_BYTES,
    AUX_POOL_NAMES, isLowRamProfile, computeDetileSrcNextSize, reclaimIdleDetileSrcBuffer, trimDetileSrcBuffer,
    trimPassAliasPools, applyPassAliasPoolProfile, applyAuxPoolProfile, getAuxPoolStats,
    trimIdleAuxPoolsOnEndFrame, trimAuxGpuPools, registerAuxMemoryPressurePools, unregisterAuxMemoryPressurePools,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6WgpuAuxPoolTrimmer = exportedApi;
  else if (globalScope && typeof globalScope === 'object') globalScope.PlayGta6WgpuAuxPoolTrimmer = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
