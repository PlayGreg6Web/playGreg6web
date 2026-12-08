// Lifecycle, performance profile, memory-pressure pool registration, stats collection,
// and teardown helpers for WgpuCommandProcessor.
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuProcessorLifecycle)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuProcessorLifecycle) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuProcessorLifecycle;
    }
    return;
  }

  function resolveSiblingModule(globalKey, scriptRelPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(scriptRelPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
      } catch (_) {
        // Optional sibling module unavailable in isolated worker mock.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(scriptRelPath);
        if (mod) return mod;
      } catch (_) {
        // Optional sibling module unavailable in Node context.
      }
    }
    return null;
  }

  const resolversMod = resolveSiblingModule('PlayGta6WgpuWorkerResolvers', './wgpu_worker_resolvers.js') || {};
  const presentSurfaceMod = resolveSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
  const fallbackShadersMod = resolveSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
  const deviceRecoveryMod = resolveSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
  const bindGroupBudgetMod = resolveSiblingModule('PlayGta6WgpuBindGroupBudget', './wgpu_bind_group_budget.js') || {};
  const replayBgStageMod = resolveSiblingModule('PlayGta6ReplayBindGroupStage', './replay_bind_group_stage.js') || {};
  const shaderModuleLruMod = resolveSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js') || {};
  const textureTwinsMod = resolveSiblingModule('PlayGta6WgpuTextureTwins', './wgpu_texture_twins.js') || {};
  const shaderPackBridgeMod = resolveSiblingModule('PlayGta6WgpuShaderPackBridge', './wgpu_shader_pack_bridge.js') || {};
  const telemetrySnapshotMod = resolveSiblingModule('PlayGta6WgpuTelemetrySnapshot', './wgpu_telemetry_snapshot.js') || {};
  const auxPoolTrimmerMod = resolveSiblingModule('PlayGta6WgpuAuxPoolTrimmer', './wgpu_aux_pool_trimmer.js') || {};

  const { coerceWgpuPerfProfile } = resolversMod;
  const { sanitizeSwapchainFormatToken } = presentSurfaceMod;
  const { DEFAULT_MISSING_SUMMARY_LIMIT = 64 } = fallbackShadersMod;
  const { REPLAY_SHADOW_TOTAL_MAX_BYTES = 16 * 1024 * 1024 } = deviceRecoveryMod;
  const { applyPerfProfileBindGroupBudget, registerBindGroupMemoryPressurePools } = bindGroupBudgetMod;
  const { registerShaderModuleMemoryPressurePool } = shaderModuleLruMod;
  const { destroyTextureTwinsForProcessor } = textureTwinsMod;
  const DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES =
    shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES !== undefined
      ? shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
      : 64 * 1024 * 1024;
  const {
    toNonNegativeInt,
    resolve30FpsTelemetry,
    resolveGpuTimerTelemetry,
    resolveGpuTimeStats,
    resolvePrewarmStats,
    resolveGpuRecorderTelemetry,
    resolveAsyncPipelineCompileTelemetry,
  } = telemetrySnapshotMod;

  function applyPerfProfileToProcessor(proc, profileOrName) {
    const profile = coerceWgpuPerfProfile(profileOrName, proc._perfProfileApi);
    proc._perfProfile = profile;
    proc._perfProfileName = typeof profile.name === 'string' ? profile.name : null;

    const applied = {
      rtPool: false,
      resourceRegistry: false,
      prewarmBridge: false,
      swapchain: false,
    };

    if (
      proc.rtPool &&
      !proc.rtPool._destroyed &&
      typeof proc.rtPool.applyPerfProfile === 'function'
    ) {
      try {
        proc.rtPool.applyPerfProfile(profile);
        applied.rtPool = true;
      } catch (_) {
        // Non-fatal: isolate custom mock rtPool errors.
      }
    }

    if (
      proc.resourceRegistry &&
      !proc.resourceRegistry._destroyed &&
      typeof proc.resourceRegistry.applyPerfProfile === 'function'
    ) {
      try {
        proc.resourceRegistry.applyPerfProfile(profile);
        applied.resourceRegistry = true;
      } catch (_) {
        // Non-fatal: isolate custom mock resourceRegistry errors.
      }
    }

    if (proc.prewarmBridge && typeof proc.prewarmBridge === 'object') {
      try {
        if (typeof proc.prewarmBridge.applyPerfProfile === 'function') {
          proc.prewarmBridge.applyPerfProfile(profile);
          applied.prewarmBridge = true;
        } else if (
          typeof proc.prewarmBridge.setMaxInFlight === 'function' &&
          Number.isInteger(profile.prewarmMaxInFlight) &&
          profile.prewarmMaxInFlight >= 1
        ) {
          proc.prewarmBridge.setMaxInFlight(profile.prewarmMaxInFlight);
          applied.prewarmBridge = true;
        }
      } catch (_) {
        // Non-fatal: isolate custom prewarmBridge errors.
      }
    }

    if (
      !proc._hasExplicitMaxConcurrentShaderCompiles &&
      Number.isInteger(profile.shaderCompileConcurrency) &&
      profile.shaderCompileConcurrency >= 1
    ) {
      proc._maxConcurrentShaderCompiles = profile.shaderCompileConcurrency;
    }

    proc._deviceRecovery.applyReplayLogPerfProfile(proc);
    if (typeof applyPerfProfileBindGroupBudget === 'function') applyPerfProfileBindGroupBudget(proc);
    if (typeof auxPoolTrimmerMod.applyAuxPoolProfile === 'function') {
      auxPoolTrimmerMod.applyAuxPoolProfile(proc, proc._perfProfileName || proc._memoryProfile);
    }

    if (
      proc._displayBounds === null &&
      profile.displayNativeBounds &&
      typeof profile.displayNativeBounds === 'object'
    ) {
      try {
        proc.setDisplayBounds(profile.displayNativeBounds);
        applied.swapchain = Boolean(proc._swapchain);
      } catch (_) {
        // Ignore invalid optional displayNativeBounds on custom profile objects.
      }
    }

    return {
      profile: proc._perfProfileName,
      perfProfile: proc._perfProfile,
      applied,
    };
  }

  function registerMemoryPressurePoolsForProcessor(proc) {
    const mp = proc.memoryPressure;
    if (!mp || typeof mp.registerPool !== 'function') {
      return;
    }
    mp.registerPool({
      name: 'replay-shadows',
      priority: 100,
      getBytes: () => proc._shadowBufferBytes,
      trimToBytes: (targetBytes) => {
        if (proc.replayShadows && typeof proc.replayShadows.trimToBytes === 'function') {
          const res = proc.replayShadows.trimToBytes(targetBytes);
          return res ? res.reclaimedBytes : 0;
        }
        return 0;
      },
    });
    if (typeof registerBindGroupMemoryPressurePools === 'function') {
      registerBindGroupMemoryPressurePools(proc, mp);
    }
    if (typeof registerShaderModuleMemoryPressurePool === 'function') {
      registerShaderModuleMemoryPressurePool(proc, mp);
    }
    if (typeof auxPoolTrimmerMod.applyAuxPoolProfile === 'function') {
      auxPoolTrimmerMod.applyAuxPoolProfile(proc, proc._memoryProfile || proc._perfProfileName);
    }
    if (typeof auxPoolTrimmerMod.registerAuxMemoryPressurePools === 'function') {
      auxPoolTrimmerMod.registerAuxMemoryPressurePools(proc, mp);
    }
    mp.registerPool({
      name: 'staging-pool-idle',
      priority: 50,
      getBytes: () => proc._getTrimmableStagingBytes(),
      trimToBytes: (targetBytes, level) => proc._trimIdleStagingToBytes(targetBytes, level),
    });
  }

  function endFrameAuxPoolTrimForProcessor(proc, completedFrame) {
    if (typeof auxPoolTrimmerMod.trimIdleAuxPoolsOnEndFrame === 'function') {
      return auxPoolTrimmerMod.trimIdleAuxPoolsOnEndFrame(proc, completedFrame);
    }
    return 0;
  }

  function getMemoryPressureStatsForProcessor(proc) {
    if (proc.memoryPressure && typeof proc.memoryPressure.getStats === 'function') {
      return proc.memoryPressure.getStats();
    }
    const shadowBytes = proc._shadowBufferBytes;
    const stagingBytes = proc._getTrimmableStagingBytes();
    return {
      totalBytes: shadowBytes + stagingBytes,
      softLimitBytes: REPLAY_SHADOW_TOTAL_MAX_BYTES,
      hardLimitBytes: 96 * 1024 * 1024,
      level: 'normal',
      trimPasses: 0,
      bytesReclaimed: 0,
      pressureEvents: 0,
      hardLimitEvents: 0,
      losslessOnly: true,
      visualDowngradeAllowed: false,
      poolCount: 0,
      poolBreakdown: {},
    };
  }

  function applyMemoryPressureForProcessor(proc, level, options) {
    if (proc._destroyed || !proc.memoryPressure || typeof proc.memoryPressure.applyPressure !== 'function') {
      return {
        trimmed: false,
        level: 'normal',
        requestedLevel: typeof level === 'string' ? level : 'normal',
        bytesBefore: 0,
        bytesAfter: 0,
        bytesReclaimed: 0,
        targetBytes: 0,
        poolsTrimmed: 0,
      };
    }
    return proc.memoryPressure.applyPressure(level, options);
  }

  function collectProcessorStats(proc) {
    const stagingPool =
      proc.stagingPool && typeof proc.stagingPool.getStats === 'function'
        ? proc.stagingPool.getStats()
        : null;
    const uniformRing =
      proc.uniformRing && typeof proc.uniformRing.getStats === 'function'
        ? proc.uniformRing.getStats()
        : null;
    const passTimerBase =
      proc.passTimer && typeof proc.passTimer.getStats === 'function'
        ? proc.passTimer.getStats()
        : null;
    const lastPassTimings = proc.getLastPassTimings();
    const passTimer = passTimerBase
      ? { ...passTimerBase, lastTimings: lastPassTimings }
      : null;
    const gpuTimer = resolveGpuTimerTelemetry(proc, { passTimer });
    const gpuTime = resolveGpuTimeStats(proc, null);
    const prewarmStats = resolvePrewarmStats(proc, null);
    const gpuRecorder = resolveGpuRecorderTelemetry(proc, null);
    const resourceRegistry =
      proc.resourceRegistry && typeof proc.resourceRegistry.getStats === 'function'
        ? proc.resourceRegistry.getStats()
        : null;
    const rtPool =
      proc.rtPool && typeof proc.rtPool.getStats === 'function'
        ? proc.rtPool.getStats()
        : null;
    const reflectionRegistry =
      proc.reflectionRegistry && typeof proc.reflectionRegistry.getStats === 'function'
        ? proc.reflectionRegistry.getStats()
        : null;
    const shaderFallback = proc.getShaderFallbackStats();
    const missingShaderSummary = proc.getMissingShaderSummary({
      limit: DEFAULT_MISSING_SUMMARY_LIMIT,
    });
    const asyncPipelineStats = proc.getAsyncPipelineStats();
    const asyncPipelineCompileStats = resolveAsyncPipelineCompileTelemetry(proc);
    let pipelineCache = null;
    if (proc.pipelineCache && typeof proc.pipelineCache.getStats === 'function') {
      try {
        pipelineCache = proc.pipelineCache.getStats();
      } catch (_) {
        pipelineCache = null;
      }
    }
    const fallbackSamplersCreated =
      toNonNegativeInt(pipelineCache && pipelineCache.fallbackSamplersCreated, 0) +
      proc._fallbackSamplersCreated;
    const fallbackSamplerBindingsSynthesized =
      toNonNegativeInt(pipelineCache && pipelineCache.fallbackSamplerBindingsSynthesized, 0) +
      proc._fallbackSamplerBindingsSynthesized;
    const wgslPackCache =
      proc.wgslPackCache && typeof proc.wgslPackCache.getStats === 'function'
        ? proc.wgslPackCache.getStats()
        : null;
    const splashBridge =
      proc.splashFrameBridge && typeof proc.splashFrameBridge.getStats === 'function'
        ? proc.splashFrameBridge.getStats()
        : null;
    const activeBinkPresenter =
      proc.binkPresenter ||
      (proc.splashFrameBridge && proc.splashFrameBridge.presenter) ||
      null;
    const binkPresenter =
      activeBinkPresenter && typeof activeBinkPresenter.getStats === 'function'
        ? activeBinkPresenter.getStats()
        : splashBridge && splashBridge.presenterStats
          ? splashBridge.presenterStats
          : null;
    let swapchain = null;
    if (proc._swapchain && typeof proc._swapchain.getStats === 'function') {
      try {
        swapchain = proc._swapchain.getStats();
      } catch (_) {
        swapchain = null;
      }
    }
    if (
      swapchain &&
      typeof swapchain === 'object' &&
      !proc._firstVisibleFrameNotified &&
      (proc._swapchainProbeSupported === true || proc._requireNonBlackFrame)
    ) {
      swapchain = {
        ...swapchain,
        hasVisibleContent: false,
        firstVisiblePresentIndex: null,
        firstVisiblePresentMs: null,
        visiblePresentsTotal: 0,
      };
    }
    const texturePacketsExt = proc._getTexturePacketsExtension();
    let texturePackets = null;
    if (texturePacketsExt && typeof texturePacketsExt.getStats === 'function') {
      try {
        texturePackets = texturePacketsExt.getStats();
      } catch (_) {
        texturePackets = null;
      }
    }
    const swapchainFormat = sanitizeSwapchainFormatToken(
      (proc._swapchainViewFormat && proc._streamSwapchainFormat) ||
        (swapchain && (swapchain.streamFormat || swapchain.format)) ||
        proc._streamSwapchainFormat ||
        proc.format
    );
    const usesBlitFallback = Boolean(
      (swapchain && swapchain.usesBlitFallback === true) ||
        (proc._swapchain && proc._swapchain.usesBlitFallback === true)
    );
    const blitCount = toNonNegativeInt(
      swapchain && swapchain.blitCount !== undefined
        ? swapchain.blitCount
        : proc._swapchain && proc._swapchain.blitCount,
      0
    );
    const bc3dFallbacks = toNonNegativeInt(
      texturePackets && texturePackets.bc3dFallbacks,
      0
    );
    const bc3dFallbackUploadsSkipped = toNonNegativeInt(
      texturePackets && texturePackets.bc3dFallbackUploadsSkipped,
      0
    );
    const wgslPackMode =
      wgslPackCache && typeof wgslPackCache.mode === 'string'
        ? wgslPackCache.mode.trim().toLowerCase()
        : 'buffer';
    const rangedPackActive = wgslPackMode === 'ranged' || wgslPackMode === 'mixed';
    const rangedPackThresholdBytes = toNonNegativeInt(
      proc._activeShaderPackStreamThresholdBytes,
      DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
    );
    const asyncShaderPendingCount = toNonNegativeInt(proc._inFlightRangedShaders.size, 0);

    let ringStats = null;
    if (proc.ring && typeof proc.ring.getStats === 'function') {
      try {
        ringStats = proc.ring.getStats();
      } catch (_) {
        ringStats = null;
      }
    }
    let resourceTable = null;
    if (proc.resourceTable && typeof proc.resourceTable.getStats === 'function') {
      try {
        resourceTable = proc.resourceTable.getStats();
      } catch (_) {
        resourceTable = null;
      }
    }
    let drawExecutorStats = null;
    if (proc.drawExecutor && typeof proc.drawExecutor.getStats === 'function') {
      try {
        drawExecutorStats = proc.drawExecutor.getStats();
      } catch (_) {
        drawExecutorStats = null;
      }
    }
    const gpuMemory = proc.getGpuMemoryStats({ stagingPool, resourceTable });
    const perf30Fps = resolve30FpsTelemetry(proc, {
      swapchain,
      rtPool,
      resourceTable,
      drawExecutor: drawExecutorStats,
      ring: ringStats,
      pipelineCache,
      reclaimedOversizedBytes: proc._reclaimedOversizedBytes,
      zeroAllocDrains: proc._zeroAllocDrains,
    });

    const renderStateExt = proc._getRenderStateExtension();
    const rsTel =
      renderStateExt && renderStateExt.telemetry && typeof renderStateExt.telemetry === 'object'
        ? renderStateExt.telemetry
        : null;
    const redundantStateSkippedBreakdown = {
      pipeline: proc._redundantStateSkippedBreakdown.pipeline,
      bindGroup:
        proc._redundantStateSkippedBreakdown.bindGroup +
        toNonNegativeInt(rsTel && rsTel.elidedBindGroupSets, 0),
      vertexBuffer: proc._redundantStateSkippedBreakdown.vertexBuffer,
      indexBuffer: proc._redundantStateSkippedBreakdown.indexBuffer,
      viewport:
        proc._redundantStateSkippedBreakdown.viewport +
        toNonNegativeInt(rsTel && rsTel.elidedViewportSets, 0),
      scissor:
        proc._redundantStateSkippedBreakdown.scissor +
        toNonNegativeInt(rsTel && rsTel.elidedScissorSets, 0),
      stencilRef:
        proc._redundantStateSkippedBreakdown.stencilRef +
        toNonNegativeInt(rsTel && rsTel.elidedStencilRefSets, 0),
      blendConstant:
        proc._redundantStateSkippedBreakdown.blendConstant +
        toNonNegativeInt(rsTel && rsTel.elidedBlendConstantSets, 0),
    };
    const redundantStateCallsSkipped =
      redundantStateSkippedBreakdown.pipeline +
      redundantStateSkippedBreakdown.bindGroup +
      redundantStateSkippedBreakdown.vertexBuffer +
      redundantStateSkippedBreakdown.indexBuffer +
      redundantStateSkippedBreakdown.viewport +
      redundantStateSkippedBreakdown.scissor +
      redundantStateSkippedBreakdown.stencilRef +
      redundantStateSkippedBreakdown.blendConstant;

    return {
      frameCount: proc.frameCount,
      framesPresented: proc.frameCount,
      presentCount: proc._presentCount,
      splashFramesPresented: proc._splashFramesPresented,
      firstPresent: proc._firstPresentNotified || proc.frameCount > 0,
      firstPresentMs: proc._firstPresentMs,
      firstVisibleFrame: proc._firstVisibleFrameNotified,
      firstVisibleFrameMs: proc._firstVisibleFrameMs,
      blackLoadingMs: proc._blackLoadingMs,
      requireNonBlackFrame: proc._requireNonBlackFrame,
      suppressedBlackFrames: proc._suppressedBlackFrames,
      lastSampledMaxLuma: proc._lastSampledMaxLuma,
      swapchainProbeCount: proc._swapchainProbeCount,
      swapchainProbeInFlight: proc._swapchainProbeInFlight,
      swapchainProbeSupported: proc._swapchainProbeSupported,
      swapchainProbeErrorCount: proc._swapchainProbeErrorCount,
      swapchainProbeTimeoutCount: proc._swapchainProbeTimeoutCount,
      gpuStallWarnCount: proc._gpuStallWarnCount,
      deviceLostCount: proc._deviceLostCount,
      deviceRecoveredCount: proc._deviceRecoveredCount,
      gpuAdapter: proc._gpuAdapter,
      hasSubgroups: proc._hasSubgroups,
      subgroupMinSize: proc._subgroupMinSize,
      subgroupMaxSize: proc._subgroupMaxSize,
      textureViewCacheHits: proc._textureViewCacheHits,
      textureViewCacheMisses: proc._textureViewCacheMisses,
      bindGroupReuseHits: proc._bindGroupReuseHits,
      drainIntoDrains: proc._drainIntoDrains,
      chunkedWriteBufferUploads: proc._chunkedWriteBufferUploads,
      packetCount: proc._packetCount,
      drawCalls: proc._drawCallCount,
      realPackDrawCount: proc._realPackDrawCount,
      fallbackDrawCount: proc._fallbackDrawCount,
      unboundBindGroupCount: proc._unboundBindGroupCount,
      skippedDrawCount: proc._skippedDrawCount,
      computeDispatches: proc._computeDispatchCount,
      bytesProcessed: proc._bytesProcessed,
      destroyed: proc._destroyed,
      resources: {
        buffers: proc.buffers.size,
        textures: proc.textures.size,
        textureViews: proc.textureViews.size,
        samplers: proc.samplers.size,
        bindGroups: proc.bindGroups.size,
        shaderModules: proc.shaderModules.size,
        pipelines: proc.pipelines.size,
        computePipelines: proc.computePipelines.size,
      },
      stagingPool,
      uniformRing,
      passTimer,
      gpuTimer,
      gpuTime,
      ...(prewarmStats !== null ? { prewarmStats } : {}),
      gpuRecorder,
      lastPassTimings,
      resourceRegistry,
      vramBytes: resourceRegistry ? resourceRegistry.totalBytes : gpuMemory.totalLiveGpuBytes,
      gpuMemory,
      liveBufferBytes: gpuMemory.liveBufferBytes,
      liveTextureBytes: gpuMemory.liveTextureBytes,
      stagingPoolBytes: gpuMemory.stagingPoolBytes,
      pendingDeferredDestroys: gpuMemory.pendingDeferredDestroys,
      peakBufferBytes: gpuMemory.peakBufferBytes,
      peakTextureBytes: gpuMemory.peakTextureBytes,
      pendingDeferredDestroyBytes: gpuMemory.pendingDeferredDestroyBytes,
      deferredHighWaterFlushes: gpuMemory.deferredHighWaterFlushes,
      rtPool,
      rtPoolHitRate: rtPool ? rtPool.hitRate : 0,
      reflectionRegistry,
      reflectionShaderCount: reflectionRegistry ? reflectionRegistry.shaderCount : 0,
      shaderFallback,
      missingShaderSummary,
      asyncPipelineStats,
      asyncPipelineCompileStats,
      pipelineCache,
      pipelineCacheStats: perf30Fps.pipelineCacheStats,
      ring: ringStats,
      resourceTable,
      drawExecutor: drawExecutorStats,
      fps30ComplianceRate: perf30Fps.fps30ComplianceRate,
      frameJitterMs: perf30Fps.frameJitterMs,
      longestStallMs: perf30Fps.longestStallMs,
      vramBudgetUtilization: perf30Fps.vramBudgetUtilization,
      bindGroupHitRate: perf30Fps.bindGroupHitRate,
      zeroAllocDrains: perf30Fps.zeroAllocDrains,
      reclaimedOversizedBytes: perf30Fps.reclaimedOversizedBytes,
      fastLookupHits: perf30Fps.pipelineCacheStats.fastLookupHits,
      fastLookupMisses: perf30Fps.pipelineCacheStats.fastLookupMisses,
      fastLookupHitRate: perf30Fps.pipelineCacheStats.fastLookupHitRate,
      negativeCacheHits: perf30Fps.pipelineCacheStats.negativeCacheHits,
      negativeCacheSize: perf30Fps.pipelineCacheStats.negativeCacheSize,
      negativeCacheEvictions: perf30Fps.pipelineCacheStats.negativeCacheEvictions,
      fallbackSamplersCreated,
      fallbackSamplerBindingsSynthesized,
      fallbackProfileCounts: { ...proc._fallbackProfileCounts },
      lastFallbackProfile: proc._lastFallbackProfile,
      validationErrorCount: proc._validationErrorCount,
      validationErrorHistorySize: proc._validationErrors.length,
      validationErrorSuppressedCount: proc._validationErrorSuppressedCount,
      wgslPackCache,
      rangedPackActive,
      rangedPackThresholdBytes,
      asyncShaderPendingCount,
      deferredShaderCount: proc._liveDeferredRangedShaderCount,
      rangedShaderQueuedCount: proc._rangedShaderCompileQueue.length,
      rangedShaderCompileTimeouts: proc._rangedShaderCompileTimeouts,
      rangedShaderFetches: proc._rangedShaderFetches,
      rangedShaderReady: proc._rangedShaderReady,
      rangedShaderErrors: proc._rangedShaderErrors,
      oversizedWgslFallbacks: proc._oversizedWgslFallbacks,
      maxWgslCompileBytes: proc._maxWgslCompileBytes,
      maxGraphicsWgslCompileBytes: proc._maxGraphicsWgslCompileBytes,
      coalescedPresents: proc._coalescedPresents,
      maxConcurrentShaderCompiles: proc._maxConcurrentShaderCompiles,
      activeRangedShaderCompiles: proc._activeRangedShaderCompiles,
      peakConcurrentRangedShaderCompiles: proc._peakConcurrentRangedShaderCompiles,
      rangedShaderCompileYields: proc._rangedShaderCompileYields,
      pendingRangedPipelinesCount: proc._pendingRangedPipelines.size,
      splashBridge,
      binkPresenter,
      swapchain,
      swapchainFormat,
      swapchainViewFormat: proc._swapchainViewFormat,
      toneMapMode: proc._activeToneMapMode,
      applySrgbEncode: proc._activeApplySrgbEncode,
      usesBlitFallback,
      blitCount,
      texturePackets,
      bc3dFallbacks,
      bc3dFallbackUploadsSkipped,
      deferredGpuDestroysPending: proc._deferredGpuDestroys.length,
      deferredGpuDestroysInFlight: proc._inFlightDeferredDestroys.size,
      deferredGpuDestroysCompleted: proc._deferredDestroyCount,
      promoted1DTo2DCount: proc._promoted1DTo2DCount,
      fallbackProfileScanCount: proc._fallbackProfileScanCount,
      resourceReplayEnabled: proc._resourceReplayEnabled,
      shadowBufferReplayEnabled: proc._shadowBufferReplayEnabled,
      replayLogEntries: proc._replayLog.size,
      replayBindGroupEvictions: proc._replayBindGroupEvictions,
      replayLogOverflowCount: proc._replayLogOverflowCount,
      replayShadows:
        proc.replayShadows && typeof proc.replayShadows.getStats === 'function'
          ? proc.replayShadows.getStats()
          : null,
      memoryPressure: proc.getMemoryPressureStats(),
      bindGroupBudget: proc.getBindGroupBudgetStats(),
      shaderModuleLru: proc.getShaderModuleLruStats(),
      textureClearTracker: proc.getTextureClearStats(),
      textureReusePool:
        proc._textureReusePool && typeof proc._textureReusePool.getStats === 'function'
          ? proc._textureReusePool.getStats()
          : null,
      textureTwins: proc.getTextureTwinStats(),
      clearTextureStats: { ...proc._clearTextureStats },
      copyTextureStats: { ...proc._copyTextureStats },
      perfProfile: proc._perfProfileName,
      displayBounds: proc._displayBounds ? { ...proc._displayBounds } : null,
      redundantStateCallsSkipped,
      redundantStateSkippedBreakdown,
      gpuDetilerAvailable: proc._isGpuDetilerAvailable(),
      gpuDetileDispatches: proc._gpuDetileDispatches,
      gpuDetileBytes: proc._gpuDetileBytes,
      gpuDetileFallbackCount: proc._gpuDetileFallbackCount,
      deviceGeneration: proc._deviceGeneration || 0,
      deviceRecoveryGeneration: proc._deviceRecoveryGeneration || 0,
      deviceRecoveryCount: proc._deviceRecoveredCount || 0,
    };
  }

  function destroyProcessorResources(proc) {
    if (proc._destroyed) {
      return;
    }
    proc._destroyed = true;
    if (proc._drainSlicer && typeof proc._drainSlicer.dispose === 'function') {
      proc._drainSlicer.dispose();
    }
    // W338: release swapchain luminance probe staging buffer cleanly on worker destroy.
    proc._destroySwapchainProbeBuffer();
    // W103: settle queued/in-flight pipeline compiles so nothing writes into a torn-down processor.
    proc._resetAsyncPipelineCache(null);
    // W100: intentional teardown — never treat the subsequent `device.lost` as a loss.
    proc._deviceLossListener = null;
    proc._deviceRecovering = false;
    proc._unhookDeviceUncapturedError();
    proc._unhookSwapchainValidation();
    if (
      proc._swapchain &&
      proc._ownsSwapchain &&
      typeof proc._swapchain.destroy === 'function'
    ) {
      proc._swapchain.destroy();
    }
    proc._swapchain = null;
    proc._ownsSwapchain = false;
    proc._validationErrorCallbacks.clear();
    if (proc._firstVisibleFrameListeners) {
      proc._firstVisibleFrameListeners.clear();
    }
    if (proc._deviceRecoveryListeners) {
      proc._deviceRecoveryListeners.clear();
    }
    proc._deviceRecoveryGenSlot = null;
    proc._pendingEncoder = null;
    proc._hasPendingUploadCommands = false;
    proc._hasPendingBatchedCopyOrClear = false;
    proc._clearPassCommands();
    proc._clearPresentPassBindings();
    proc._frameBegunForIndex = -1;
    // W104: drop the replay log and shadow buffer cache.
    proc._replayLog.clear();
    if (replayBgStageMod.clear) replayBgStageMod.clear(proc);
    proc._replayBindGroupKeys.clear();
    proc._replayLogBytes = 0;
    proc._replayAsyncActive = false;
    proc._replayAsyncDeltaKeys.clear();
    proc._replayAsyncDestroyedIds.clear();
    proc._replayAsyncShadowIds.clear();
    proc._clearShadowBuffers();
    if (typeof destroyBindGroupAndClearTrackers === 'function') destroyBindGroupAndClearTrackers(proc);
    if (proc.memoryPressure) {
      try {
        if (proc._ownsMemoryPressure && typeof proc.memoryPressure.destroy === 'function') {
          proc.memoryPressure.destroy();
        } else if (typeof proc.memoryPressure.unregisterPool === 'function') {
          proc.memoryPressure.unregisterPool('replay-shadows');
          proc.memoryPressure.unregisterPool('remapped-bind-groups');
          proc.memoryPressure.unregisterPool('presentx-bind-groups');
          proc.memoryPressure.unregisterPool('replay-bind-groups');
          proc.memoryPressure.unregisterPool('staging-pool-idle');
          if (typeof auxPoolTrimmerMod.unregisterAuxMemoryPressurePools === 'function') {
            auxPoolTrimmerMod.unregisterAuxMemoryPressurePools(proc.memoryPressure);
          }
        } else if (typeof proc.memoryPressure.clear === 'function') {
          proc.memoryPressure.clear();
        }
      } catch (_) {
        // Ignore teardown errors on custom injected memory-pressure controllers.
      }
    }

    // 1. Resource registry destroys all registered active & pending-retirement resources.
    const destroyedByRegistry = new Set();
    if (proc.resourceRegistry && typeof proc.resourceRegistry.destroyAll === 'function') {
      if (typeof proc.resourceRegistry.list === 'function') {
        const activeEntries = proc.resourceRegistry.list();
        for (let i = 0; i < activeEntries.length; i += 1) {
          destroyedByRegistry.add(activeEntries[i].resource);
        }
      }
      proc.resourceRegistry.destroyAll();
    }

    // Destroy any buffers/textures not managed by resourceRegistry.
    for (const buffer of proc.buffers.values()) {
      if (buffer && !destroyedByRegistry.has(buffer) && typeof buffer.destroy === 'function') {
        buffer.destroy();
      }
    }
    for (const texture of proc.textures.values()) {
      if (texture && !destroyedByRegistry.has(texture) && typeof texture.destroy === 'function') {
        texture.destroy();
      }
    }
    if (proc._presentSurface) {
      proc._presentSurface.destroyPendingReadbacks(proc);
    }
    proc._flushAllDeferredGpuDestroysImmediate(destroyedByRegistry);

    if (proc._stagingHelper) {
      proc._stagingHelper.destroy();
    }
    if (proc._transcodeScratchPool && typeof proc._transcodeScratchPool.destroy === 'function') {
      try {
        proc._transcodeScratchPool.destroy();
      } catch (_) {
        // Ignore teardown errors on transcode scratch pool.
      }
      proc._transcodeScratchPool = null;
    }
    if (typeof destroyTextureTwinsForProcessor === 'function') destroyTextureTwinsForProcessor(proc);
    if (proc._textureReusePool && typeof proc._textureReusePool.destroy === 'function') { try { proc._textureReusePool.destroy(); } catch (_) {} proc._textureReusePool = null; }
    if (proc._passAliasResolver && typeof proc._passAliasResolver.destroy === 'function') { try { proc._passAliasResolver.destroy(); } catch (_) {} proc._passAliasResolver = null; }
    proc._hasPendingGpuDetile = false;
    if (proc._gpuDetiler) {
      if (typeof proc._gpuDetiler.destroy === 'function') {
        try {
          proc._gpuDetiler.destroy();
        } catch (_) {
          // Ignore teardown errors on GPU detiler.
        }
      }
      proc._gpuDetiler = null;
      proc._ownsGpuDetiler = false;
    }

    proc.buffers.clear();
    proc._bufferMeta.clear();
    proc.textures.clear();
    proc._textureMeta.clear();
    proc.textureViews.clear();
    proc._textureViewCache = new WeakMap();
    proc._clearBindGroupReuseCache();
    proc._liveBufferBytes = 0;
    proc._liveTextureBytes = 0;
    proc._directWriteScratch = null;
    proc.samplers.clear();
    proc.bindGroups.clear();
    proc._bindGroupKinds.clear();
    proc._bindGroupMeta.clear();
    proc._v2BindGroupLayouts.clear();
    proc._v2PipelineLayouts.clear();
    proc._validationErrorDedup.clear();
    proc.shaderModules.clear();
    if (proc._shaderModuleLru) proc._shaderModuleLru.clear();
    proc._liveDeferredRangedShaderCount = 0;
    proc._cachedBuiltinShaderModules.clear();
    proc._shaderModuleGenerations.clear();
    proc._inFlightRangedShaders.clear();
    proc._clearRangedShaderCompileQueue();
    proc._pendingRangedPipelines.clear();
    if (proc._releasedPipelines) proc._releasedPipelines.clear();
    if (proc._pipelineBudget) proc._pipelineBudget.reset();
    proc.pipelines.clear();
    proc._pipelineMeta.clear();
    if (proc._diagnosticsTracker && typeof proc._diagnosticsTracker.reset === 'function') {
      proc._diagnosticsTracker.reset();
    }
    proc._specializedFallbackPipelines.clear();
    proc._specializedFallbackBindGroups.clear();
    proc._specializedFallbackShaderModules.clear();
    proc._pendingCommandStreamShaderProfiles = null;
    proc._pendingCommandStreamView = null;
    proc._pendingCommandStreamStartOffset = 0;
    proc._pendingCommandStreamEndOffset = 0;
    proc._pendingCommandStreamScanned = true;
    proc._explicitFallbackDrawContext = null;
    proc.computePipelines.clear();
    if (proc._computePipelineMeta) {
      proc._computePipelineMeta.clear();
    }
    proc._pipelineBindGroupLayouts.clear();
    proc._computePipelineBindGroupLayouts.clear();
    proc._pipelineReflectionGroups.clear();
    proc._computePipelineReflectionGroups.clear();
    proc._defaultFallbackSamplers.clear();
    proc._shaderReflectionKeys.clear();

    // 2. Tear down auxiliary subsystems idempotently.
    if (proc.stagingPool && typeof proc.stagingPool.destroy === 'function') {
      proc.stagingPool.destroy();
    }
    if (proc.uniformRing && typeof proc.uniformRing.destroy === 'function') {
      proc.uniformRing.destroy();
    }
    if (proc.passTimer && typeof proc.passTimer.destroy === 'function') {
      proc.passTimer.destroy();
    }
    if (
      proc.prewarmBridge &&
      proc._ownsPrewarmBridge &&
      typeof proc.prewarmBridge.detach === 'function'
    ) {
      try {
        proc.prewarmBridge.detach();
      } catch (_) {
        // Ignore prewarm bridge teardown errors.
      }
    }
    proc.prewarmBridge = null;
    proc._ownsPrewarmBridge = false;
    if (
      proc.gpuRecorder &&
      proc._ownsGpuRecorder &&
      typeof proc.gpuRecorder.stop === 'function'
    ) {
      try {
        proc.gpuRecorder.stop();
      } catch (_) {
        // Ignore recorder stop errors during teardown.
      }
    }
    proc._uniformRingFrameIndex = -1;
    proc._pendingFrameLuminance = null;
    proc._frameStartMs = null;
    if (proc.rtPool && typeof proc.rtPool.destroy === 'function') {
      proc.rtPool.destroy();
    }
    if (
      proc.pipelineCache &&
      proc._ownsPipelineCache &&
      typeof proc.pipelineCache.clear === 'function'
    ) {
      proc.pipelineCache.clear();
    }
    if (
      proc.drawExecutor &&
      proc._ownsDrawExecutor &&
      typeof proc.drawExecutor.destroy === 'function'
    ) {
      try {
        proc.drawExecutor.destroy();
      } catch (_) {
        // Ignore teardown errors on owned drawExecutor.
      }
    }
    if (
      proc.reflectionRegistry &&
      proc._ownsReflectionRegistry &&
      typeof proc.reflectionRegistry.clear === 'function'
    ) {
      proc.reflectionRegistry.clear();
    }
    if (
      proc.wgslPackCache &&
      proc._ownsWgslPackCache &&
      typeof proc.wgslPackCache.clear === 'function'
    ) {
      proc.wgslPackCache.clear();
    }
    proc._wgslPackMetaGen = (proc._wgslPackMetaGen || 0) + 1;
    if (proc._wgslPackMetaApi && typeof proc._wgslPackMetaApi.clearForProcessor === 'function') {
      proc._wgslPackMetaApi.clearForProcessor(proc);
    } else {
      if (proc._wgslPackMeta && typeof proc._wgslPackMeta.clear === 'function') {
        proc._wgslPackMeta.clear();
      }
      proc._wgslPackMeta = null;
      proc._wgslPackMetaApi = null;
    }
    if (proc.splashFrameBridge && typeof proc.splashFrameBridge.destroy === 'function') {
      proc.splashFrameBridge.destroy();
    }
    if (proc.binkPresenter && typeof proc.binkPresenter.destroy === 'function') {
      proc.binkPresenter.destroy();
    }
    if (proc._presentPolicy && typeof proc._presentPolicy.destroy === 'function') {
      proc._presentPolicy.destroy();
      proc._presentPolicy = null;
    }

    proc._lastSplashPresentMs = null;
    proc._pendingTimerReadbacks.clear();
    proc._lastPassTimings = null;
    proc._clearPassCommands();
    proc._passCommandPool.length = 0;
    proc._setBindGroup2MetaPool.length = 0;
    proc._clearPresentPassBindings();
    proc._boundBindGroupSlots.clear();
    proc._boundVertexBufferSlots.clear();
    proc._cachedCmdBuffer = null;
    proc._cachedCmdView = null;
    proc.ring = null;
  }

  const exportedApi = Object.freeze({
    applyPerfProfileToProcessor,
    registerMemoryPressurePoolsForProcessor,
    endFrameAuxPoolTrimForProcessor,
    getMemoryPressureStatsForProcessor,
    applyMemoryPressureForProcessor,
    collectProcessorStats,
    destroyProcessorResources,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuProcessorLifecycle = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
