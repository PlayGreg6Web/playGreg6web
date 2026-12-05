// Read-only GPU telemetry snapshot builder and subsystem stat resolvers for the
// WebGPU worker (30 FPS hot-path, timers, prewarm, recorder, textures, shader pack,
// async pipeline compile, missing shaders, and render-state telemetry).
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuTelemetrySnapshot)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuTelemetrySnapshot) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuTelemetrySnapshot;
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

  const presentSurfaceMod = resolveSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
  const fallbackShadersMod = resolveSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
  const deviceRecoveryMod = resolveSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
  const diagnosticsSummaryMod = resolveSiblingModule('PlayGta6WgpuDiagnosticsSummary', './wgpu_diagnostics_summary.js') || {};
  const shaderPackBridgeMod = resolveSiblingModule('PlayGta6WgpuShaderPackBridge', './wgpu_shader_pack_bridge.js') || {};
  const compileConcurrencyGateMod = resolveSiblingModule('PlayGta6CompileConcurrencyGate', './compile_concurrency_gate.js') || null;

  const { resolveSwapchainTelemetry } = presentSurfaceMod;
  const {
    DEFAULT_MISSING_SUMMARY_LIMIT = 64,
    sanitizeMissingShaderRecord,
    sanitizeMissingShaderSummary,
    resolveFallbackSamplerTelemetry,
  } = fallbackShadersMod;
  const {
    sanitizeGpuAdapterField,
    sanitizeGpuAdapterInfo,
    sanitizeSubgroupSize,
    resolveDeviceLossTelemetry,
  } = deviceRecoveryMod;
  const extractFullRenderStateStats = diagnosticsSummaryMod.extractFullRenderStateStats || null;
  const buildShaderModuleLruSummary = diagnosticsSummaryMod.buildShaderModuleLruSummary || null;
  const DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES =
    shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES !== undefined
      ? shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
      : 64 * 1024 * 1024;

  const DEFAULT_TELEMETRY_INTERVAL_MS = 250;
  const DEFAULT_TELEMETRY_MISSING_LIMIT = 64;
  function toNonNegativeInt(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function toNonNegativeFinite(value) {
    if (value === undefined || value === null || value === '') {
      return null;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return null;
    }
    return n;
  }

  function toClampedUnitRate(value) {
    if (value === undefined || value === null || value === '') {
      return 0;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n <= 0) {
      return 0;
    }
    return n >= 1 ? 1 : n;
  }

  function readOptionalStatsObject(source) {
    if (!source || typeof source !== 'object') {
      return null;
    }
    try {
      if (typeof source.getStats === 'function') {
        const s = source.getStats();
        if (s && typeof s === 'object') {
          return s;
        }
      }
    } catch (_) {
      // Ignore throwing mock getStats() implementations.
    }
    return source;
  }

  /**
   * W295: Extract and sanitize 30 FPS hot-path telemetry across WgpuSwapchain (W286),
   * RenderTargetPool (W285), ResourceTable (W267), GpuRingBuffer (W284), and
   * WebGpuPipelineCache (W281/W268) with zero host paths or raw buffers.
   */
  function resolve30FpsTelemetry(processor, stats) {
    const proc = processor && typeof processor === 'object' ? processor : null;
    const st = stats && typeof stats === 'object' ? stats : null;

    const swapObj =
      (proc && (proc.swapchain || proc._swapchain)) ||
      (st && (st.swapchain || st.swapchainStats)) ||
      null;
    const swapStats = readOptionalStatsObject(swapObj);

    const rtPoolObj = (proc && proc.rtPool) || (st && st.rtPool) || null;
    const rtPoolStats = readOptionalStatsObject(rtPoolObj);

    const resourceTableObj =
      (proc && (proc.resourceTable || proc._resourceTable)) ||
      (st && st.resourceTable) ||
      null;
    const resourceTableStats = readOptionalStatsObject(resourceTableObj);

    const drawExecObj = (proc && proc.drawExecutor) || (st && st.drawExecutor) || null;
    const drawExecStats = readOptionalStatsObject(drawExecObj);

    const ringObj = (proc && proc.ring) || (st && st.ring) || null;
    const ringStats = readOptionalStatsObject(ringObj);

    const pipeCacheObj = (proc && proc.pipelineCache) || (st && st.pipelineCache) || null;
    const pipeCacheStats = readOptionalStatsObject(pipeCacheObj);

    const fps30ComplianceRate = toClampedUnitRate(
      swapStats && swapStats.fps30ComplianceRate !== undefined
        ? swapStats.fps30ComplianceRate
        : swapObj && swapObj.fps30ComplianceRate !== undefined
          ? swapObj.fps30ComplianceRate
          : st && st.fps30ComplianceRate
    );
    const frameJitterRaw = toNonNegativeFinite(
      swapStats && swapStats.frameJitterMs !== undefined
        ? swapStats.frameJitterMs
        : swapObj && swapObj.frameJitterMs !== undefined
          ? swapObj.frameJitterMs
          : st && st.frameJitterMs
    );
    const frameJitterMs = frameJitterRaw !== null ? frameJitterRaw : 0;
    const longestStallRaw = toNonNegativeFinite(
      swapStats && swapStats.longestStallMs !== undefined
        ? swapStats.longestStallMs
        : swapObj && swapObj.longestStallMs !== undefined
          ? swapObj.longestStallMs
          : st && st.longestStallMs
    );
    const longestStallMs = longestStallRaw !== null ? longestStallRaw : 0;

    let rawVramUtil =
      rtPoolStats && rtPoolStats.vramBudgetUtilization !== undefined
        ? rtPoolStats.vramBudgetUtilization
        : st && st.vramBudgetUtilization;
    if (
      (rawVramUtil === undefined || rawVramUtil === null) &&
      rtPoolStats &&
      typeof rtPoolStats.totalBytes === 'number' &&
      typeof rtPoolStats.maxPoolBytes === 'number' &&
      rtPoolStats.maxPoolBytes > 0
    ) {
      rawVramUtil = rtPoolStats.totalBytes / rtPoolStats.maxPoolBytes;
    }
    const vramBudgetUtilization = toClampedUnitRate(rawVramUtil);

    const rtReclaimed = toNonNegativeInt(rtPoolStats && rtPoolStats.reclaimedOversizedBytes, 0);
    const localReclaimed = toNonNegativeInt(
      proc && proc._reclaimedOversizedBytes !== undefined
        ? proc._reclaimedOversizedBytes
        : st && st.reclaimedOversizedBytes,
      0
    );
    const reclaimedOversizedBytes = Math.max(rtReclaimed, localReclaimed);

    let rawBgHitRate =
      resourceTableStats && resourceTableStats.bindGroupHitRate !== undefined
        ? resourceTableStats.bindGroupHitRate
        : st && st.bindGroupHitRate !== undefined
          ? st.bindGroupHitRate
          : drawExecStats && drawExecStats.bindGroupHitRate;
    if (
      (rawBgHitRate === undefined || rawBgHitRate === null) &&
      resourceTableStats &&
      typeof resourceTableStats.bindGroupHits === 'number' &&
      typeof resourceTableStats.bindGroupMisses === 'number'
    ) {
      const totalBg = resourceTableStats.bindGroupHits + resourceTableStats.bindGroupMisses;
      rawBgHitRate = totalBg > 0 ? resourceTableStats.bindGroupHits / totalBg : 0;
    }
    const bindGroupHitRate = toClampedUnitRate(rawBgHitRate);

    const ringZeroAlloc = toNonNegativeInt(
      ringStats && ringStats.zeroAllocDrains !== undefined
        ? ringStats.zeroAllocDrains
        : ringObj && ringObj.zeroAllocDrains,
      0
    );
    const localZeroAlloc = toNonNegativeInt(
      proc && proc._zeroAllocDrains !== undefined
        ? proc._zeroAllocDrains
        : st && st.zeroAllocDrains,
      0
    );
    const zeroAllocDrains = Math.max(ringZeroAlloc, localZeroAlloc);

    const fastLookupHits = toNonNegativeInt(
      pipeCacheStats && pipeCacheStats.fastLookupHits !== undefined
        ? pipeCacheStats.fastLookupHits
        : st && st.fastLookupHits,
      0
    );
    const fastLookupMisses = toNonNegativeInt(
      pipeCacheStats && pipeCacheStats.fastLookupMisses !== undefined
        ? pipeCacheStats.fastLookupMisses
        : st && st.fastLookupMisses,
      0
    );
    const fastLookupHitRate = toClampedUnitRate(
      pipeCacheStats && pipeCacheStats.fastLookupHitRate !== undefined
        ? pipeCacheStats.fastLookupHitRate
        : st && st.fastLookupHitRate !== undefined
          ? st.fastLookupHitRate
          : fastLookupHits + fastLookupMisses > 0
            ? fastLookupHits / (fastLookupHits + fastLookupMisses)
            : 0
    );
    const negativeCacheHits = toNonNegativeInt(
      pipeCacheStats && pipeCacheStats.negativeCacheHits !== undefined
        ? pipeCacheStats.negativeCacheHits
        : pipeCacheStats && pipeCacheStats.quarantineHits !== undefined
          ? pipeCacheStats.quarantineHits
          : pipeCacheStats && pipeCacheStats.negativeHits !== undefined
            ? pipeCacheStats.negativeHits
            : st && st.negativeCacheHits,
      0
    );
    const negativeCacheSize = toNonNegativeInt(
      pipeCacheStats && pipeCacheStats.negativeCacheSize !== undefined
        ? pipeCacheStats.negativeCacheSize
        : pipeCacheStats && pipeCacheStats.quarantinedKeys !== undefined
          ? pipeCacheStats.quarantinedKeys
          : st && st.negativeCacheSize,
      0
    );
    const negativeCacheEvictions = toNonNegativeInt(
      pipeCacheStats && pipeCacheStats.negativeCacheEvictions !== undefined
        ? pipeCacheStats.negativeCacheEvictions
        : st && st.negativeCacheEvictions,
      0
    );

    return {
      fps30ComplianceRate,
      frameJitterMs,
      longestStallMs,
      vramBudgetUtilization,
      bindGroupHitRate,
      zeroAllocDrains,
      reclaimedOversizedBytes,
      pipelineCacheStats: {
        fastLookupHits,
        fastLookupMisses,
        fastLookupHitRate,
        negativeCacheHits,
        negativeCacheSize,
        negativeCacheEvictions,
      },
    };
  }

  /**
   * W332 / W324: Extract and sanitize GpuPassTimer 30 FPS per-pass histogram summary
   * (zero host paths, bounded pass labels, finite non-negative numbers).
   */
  function resolveGpuTimerTelemetry(processor, stats) {
    const proc = processor && typeof processor === 'object' ? processor : null;
    const st = stats && typeof stats === 'object' ? stats : null;
    const timerObj = (proc && (proc.passTimer || proc.gpuTimer)) || null;
    const rawFromObj = timerObj ? readOptionalStatsObject(timerObj) : null;
    const rawFromStats =
      (st && st.gpuTimer && typeof st.gpuTimer === 'object' ? st.gpuTimer : null) ||
      (st && st.passTimer && typeof st.passTimer === 'object' ? st.passTimer : null);
    const raw = rawFromObj || rawFromStats;
    if (!raw || typeof raw !== 'object') {
      return null;
    }

    let rawPassStats = raw.passStats && typeof raw.passStats === 'object' ? raw.passStats : null;
    if (!rawPassStats && timerObj && typeof timerObj.getPassStats === 'function') {
      try {
        const ps = timerObj.getPassStats();
        if (ps && typeof ps === 'object') {
          rawPassStats = ps;
        }
      } catch (_) {
        rawPassStats = null;
      }
    }

    const passStats = {};
    if (rawPassStats) {
      const keys = Object.keys(rawPassStats);
      for (let i = 0; i < keys.length; i += 1) {
        const cleanLabel = sanitizeGpuAdapterField(keys[i]) || `pass_${i}`;
        const entry = rawPassStats[keys[i]];
        if (!entry || typeof entry !== 'object') {
          continue;
        }
        passStats[cleanLabel] = {
          count: toNonNegativeInt(entry.count, 0),
          lastMs: toNonNegativeFinite(entry.lastMs) ?? 0,
          avgMs: toNonNegativeFinite(entry.avgMs) ?? 0,
          p50Ms: toNonNegativeFinite(entry.p50Ms) ?? 0,
          p95Ms: toNonNegativeFinite(entry.p95Ms) ?? 0,
          maxMs: toNonNegativeFinite(entry.maxMs) ?? 0,
          passesOverBudget: toNonNegativeInt(entry.passesOverBudget, 0),
        };
      }
    }

    const passBudgetMs = toNonNegativeFinite(raw.passBudgetMs);
    return {
      supported: Boolean(raw.supported),
      resolvedFrames: toNonNegativeInt(raw.resolvedFrames, 0),
      skippedFrames: toNonNegativeInt(raw.skippedFrames, 0),
      droppedPasses: toNonNegativeInt(raw.droppedPasses, 0),
      droppedQueryFrames: toNonNegativeInt(raw.droppedQueryFrames, 0),
      lastFrameGpuMs: toNonNegativeFinite(raw.lastFrameGpuMs) ?? 0,
      p50PassMs: toNonNegativeFinite(raw.p50PassMs) ?? 0,
      p95PassMs: toNonNegativeFinite(raw.p95PassMs) ?? 0,
      maxPassMs: toNonNegativeFinite(raw.maxPassMs) ?? 0,
      passBudgetMs: passBudgetMs !== null && passBudgetMs > 0 ? passBudgetMs : 33.333,
      passesOverBudget: toNonNegativeInt(raw.passesOverBudget, 0),
      querySlotRecycles: toNonNegativeInt(raw.querySlotRecycles, 0),
      querySlotWraps: toNonNegativeInt(raw.querySlotWraps, 0),
      passStats,
    };
  }

  /**
   * #1608 / #2116: Extract per-pass GPU time table stats from `GpuPassTimer.getGpuTimeStats()`.
   */
  function resolveGpuTimeStats(processor, stats) {
    const proc = processor && typeof processor === 'object' ? processor : null;
    const timerObj = (proc && (proc.passTimer || proc.gpuTimer)) || null;
    if (timerObj && typeof timerObj.getGpuTimeStats === 'function') {
      try {
        const snap = timerObj.getGpuTimeStats();
        if (snap && typeof snap === 'object') {
          return snap;
        }
      } catch (_) {
        // Ignore custom mock getGpuTimeStats errors.
      }
    }
    if (stats && stats.gpuTime && typeof stats.gpuTime === 'object') {
      return stats.gpuTime;
    }
    return null;
  }

  /**
   * #1613 / #2116: Extract worker-side prewarm bridge stats when attached.
   */
  function resolvePrewarmStats(processor, stats, prewarmBridge = null) {
    const bridge =
      (prewarmBridge && typeof prewarmBridge === 'object' ? prewarmBridge : null) ||
      (processor && processor.prewarmBridge && typeof processor.prewarmBridge === 'object'
        ? processor.prewarmBridge
        : null);
    if (bridge && typeof bridge.getStats === 'function') {
      try {
        const st = bridge.getStats();
        if (st && typeof st === 'object') {
          return st;
        }
      } catch (_) {
        // Ignore custom mock prewarmBridge.getStats errors.
      }
    }
    if (stats && stats.prewarmStats && typeof stats.prewarmStats === 'object') {
      return stats.prewarmStats;
    }
    return null;
  }

  /**
   * W332 / W325: Extract and sanitize GpuFrameRecorder 30 FPS spike auto-capture state
   * (zero raw command buffers, zero host paths).
   */
  function resolveGpuRecorderTelemetry(processor, stats) {
    const proc = processor && typeof processor === 'object' ? processor : null;
    const st = stats && typeof stats === 'object' ? stats : null;
    const recorderObj = (proc && (proc.gpuRecorder || proc.recorder)) || null;
    const rawFromObj = recorderObj ? readOptionalStatsObject(recorderObj) : null;
    const rawFromStats =
      st && st.gpuRecorder && typeof st.gpuRecorder === 'object' ? st.gpuRecorder : null;
    const raw = rawFromObj || rawFromStats;
    if (!raw || typeof raw !== 'object') {
      return null;
    }

    let spikeTriggerEnabled = Boolean(raw.spikeTriggerEnabled === true);
    if (
      raw.spikeTriggerEnabled === undefined &&
      recorderObj &&
      typeof recorderObj.isSpikeTriggerEnabled === 'function'
    ) {
      try {
        spikeTriggerEnabled = Boolean(recorderObj.isSpikeTriggerEnabled());
      } catch (_) {
        spikeTriggerEnabled = false;
      }
    }

    const spikeBudgetMs = toNonNegativeFinite(raw.spikeBudgetMs);
    return {
      recording: Boolean(raw.recording === true),
      frameCount: toNonNegativeInt(raw.frameCount, 0),
      recordedBytes: toNonNegativeInt(
        raw.recordedBytes !== undefined ? raw.recordedBytes : raw.totalBytes,
        0
      ),
      peakRecordedBytes: toNonNegativeInt(raw.peakRecordedBytes, 0),
      recordedPackets: toNonNegativeInt(
        raw.recordedPackets !== undefined ? raw.recordedPackets : raw.totalPackets,
        0
      ),
      spikeTriggerEnabled,
      spikeBudgetMs: spikeBudgetMs !== null && spikeBudgetMs > 0 ? spikeBudgetMs : 33.333,
      spikeMaxSnapshots: toNonNegativeInt(raw.spikeMaxSnapshots, 0),
      spikeSnapshotsCaptured: toNonNegativeInt(raw.spikeSnapshotsCaptured, 0),
      lastSpikeFrameMs: toNonNegativeFinite(raw.lastSpikeFrameMs) ?? 0,
      bypassedPackets: toNonNegativeInt(raw.bypassedPackets, 0),
    };
  }

  /**
   * Build a sanitized `{ type: 'gpu-telemetry', frameStats, fallbackStats, missingShaders, timestamp, renderStateStats? }`
   * payload matching `GpuBootPanelController.update(...)` (zero host paths, zero raw bytes).
   *
   * @param {WgpuCommandProcessor | object | null | undefined} processor
   * @param {{ limit?: number, missingShaderLimit?: number, timestamp?: number, now?: () => number }} [options]
   */
  function buildGpuTelemetrySnapshot(processor, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const rawLimit =
      opts.limit !== undefined
        ? opts.limit
        : opts.missingShaderLimit !== undefined
          ? opts.missingShaderLimit
          : DEFAULT_TELEMETRY_MISSING_LIMIT;
    const limit =
      Number.isInteger(rawLimit) && rawLimit >= 0 ? rawLimit : DEFAULT_TELEMETRY_MISSING_LIMIT;

    let stats = null;
    if (processor && typeof processor.getStats === 'function') {
      try {
        stats = processor.getStats();
      } catch (_) {
        stats = null;
      }
    }

    let rawFallback = null;
    if (processor && typeof processor.getShaderFallbackStats === 'function') {
      try {
        rawFallback = processor.getShaderFallbackStats();
      } catch (_) {
        rawFallback = null;
      }
    } else if (stats && stats.shaderFallback && typeof stats.shaderFallback === 'object') {
      rawFallback = stats.shaderFallback;
    }

    let rawMissing = [];
    if (processor && typeof processor.getMissingShaders === 'function') {
      try {
        const list = processor.getMissingShaders({ limit });
        if (Array.isArray(list)) {
          rawMissing = list;
        }
      } catch (_) {
        rawMissing = [];
      }
    }

    const missingShaders = [];
    for (let i = 0; i < rawMissing.length && missingShaders.length < limit; i += 1) {
      const clean = sanitizeMissingShaderRecord(rawMissing[i]);
      if (clean) {
        missingShaders.push(clean);
      }
    }

    const framesPresented = toNonNegativeInt(
      stats && stats.frameCount !== undefined
        ? stats.frameCount
        : stats && stats.framesPresented !== undefined
          ? stats.framesPresented
          : processor && processor.frameCount,
      0
    );
    const droppedFrames = toNonNegativeInt(
      stats && stats.droppedFrames !== undefined
        ? stats.droppedFrames
        : stats && stats.splashBridge && stats.splashBridge.droppedFrames,
      0
    );
    const drawCalls = toNonNegativeInt(stats && stats.drawCalls, 0);
    const realPackDrawCount = toNonNegativeInt(
      stats && stats.realPackDrawCount !== undefined
        ? stats.realPackDrawCount
        : processor && processor.realPackDrawCount,
      0
    );
    const fallbackDrawCount = toNonNegativeInt(
      stats && stats.fallbackDrawCount !== undefined
        ? stats.fallbackDrawCount
        : processor && processor.fallbackDrawCount,
      0
    );
    const computeDispatches = toNonNegativeInt(stats && stats.computeDispatches, 0);
    const packetsProcessed = toNonNegativeInt(
      stats && stats.packetCount !== undefined
        ? stats.packetCount
        : stats && stats.packetsProcessed,
      0
    );
    const coalescedPresents = toNonNegativeInt(
      stats && stats.coalescedPresents !== undefined
        ? stats.coalescedPresents
        : processor && processor._coalescedPresents,
      0
    );
    const oversizedWgslFallbacks = toNonNegativeInt(
      stats && stats.oversizedWgslFallbacks !== undefined
        ? stats.oversizedWgslFallbacks
        : processor && processor._oversizedWgslFallbacks,
      0
    );

    const packHits = toNonNegativeInt(rawFallback && rawFallback.packHits, 0);
    const fallbackHits = toNonNegativeInt(rawFallback && rawFallback.fallbackHits, 0);
    const builtinHits = toNonNegativeInt(rawFallback && rawFallback.builtinHits, 0);
    const sumHits = packHits + fallbackHits + builtinHits;
    const totalLookups =
      rawFallback && rawFallback.totalLookups !== undefined && rawFallback.totalLookups !== null
        ? toNonNegativeInt(rawFallback.totalLookups, sumHits)
        : rawFallback && rawFallback.totalResolves !== undefined && rawFallback.totalResolves !== null
          ? toNonNegativeInt(rawFallback.totalResolves, sumHits)
          : sumHits;
    const uniqueMissing =
      rawFallback && rawFallback.uniqueMissing !== undefined && rawFallback.uniqueMissing !== null
        ? toNonNegativeInt(rawFallback.uniqueMissing, missingShaders.length)
        : rawFallback && rawFallback.missingCount !== undefined && rawFallback.missingCount !== null
          ? toNonNegativeInt(rawFallback.missingCount, missingShaders.length)
          : missingShaders.length;
    const overflowMissingCount = toNonNegativeInt(rawFallback && rawFallback.overflowMissingCount, 0);

    let hitRatePct;
    if (
      rawFallback &&
      rawFallback.hitRatePct !== undefined &&
      rawFallback.hitRatePct !== null &&
      Number.isFinite(Number(rawFallback.hitRatePct))
    ) {
      const clamped = Math.min(100, Math.max(0, Number(rawFallback.hitRatePct)));
      hitRatePct = Math.round(clamped * 100) / 100;
    } else {
      hitRatePct = totalLookups > 0 ? Math.round((packHits / totalLookups) * 10000) / 100 : 0;
    }

    const renderStateTelemetry = resolveRenderStateTelemetry(processor, stats);
    const renderStateStats = {
      computeDispatchCount: toNonNegativeInt(
        renderStateTelemetry && renderStateTelemetry.computeDispatchCount,
        0
      ),
      computePipelineCount: toNonNegativeInt(
        renderStateTelemetry && renderStateTelemetry.computePipelineCount,
        0
      ),
      autoLayoutFallbacks: toNonNegativeInt(
        renderStateTelemetry && renderStateTelemetry.autoLayoutFallbacks,
        0
      ),
      bindGroupKindMismatches: toNonNegativeInt(
        renderStateTelemetry && renderStateTelemetry.bindGroupKindMismatches,
        0
      ),
    };
    const renderStateDiagnostics = renderStateTelemetry && typeof extractFullRenderStateStats === 'function' ? extractFullRenderStateStats(renderStateTelemetry) : null;
    if (renderStateDiagnostics && renderStateTelemetry && typeof renderStateTelemetry.sampleTypeHintsCount === 'number') { renderStateDiagnostics.sampleTypeHintsCount = toNonNegativeInt(renderStateTelemetry.sampleTypeHintsCount, 0); if (Array.isArray(renderStateTelemetry.sampleTypeHints) && renderStateTelemetry.sampleTypeHints.length > 0) renderStateDiagnostics.sampleTypeHints = renderStateTelemetry.sampleTypeHints; }
    const pipelineDiagnostics =
      processor &&
      processor._diagnosticsTracker &&
      typeof processor._diagnosticsTracker.buildSummary === 'function'
        ? processor._diagnosticsTracker.buildSummary({ processor, renderStateTelemetry, stats })
        : null;

    let timestamp;
    if (typeof opts.timestamp === 'number' && Number.isFinite(opts.timestamp)) {
      timestamp = opts.timestamp;
    } else if (typeof opts.now === 'function') {
      const t = opts.now();
      timestamp = typeof t === 'number' && Number.isFinite(t) ? t : Date.now();
    } else {
      timestamp = Date.now();
    }

    const snapshot = {
      type: 'gpu-telemetry',
      frameStats: {
        framesPresented,
        droppedFrames,
        drawCalls,
        realPackDrawCount,
        fallbackDrawCount,
        computeDispatches,
        packetsProcessed,
      },
      fallbackStats: {
        totalLookups,
        totalResolves: totalLookups,
        packHits,
        fallbackHits,
        builtinHits,
        hitRatePct,
        uniqueMissing,
        missingCount: uniqueMissing,
        overflowMissingCount,
      },
      missingShaders,
      timestamp,
    };
    // W99: live render_state_packets.js compute/auto-layout counters (0 when not installed).
    // Omitted for a null processor so the empty snapshot shape stays unchanged.
    if (processor && typeof processor === 'object') {
      const summaryLimit =
        opts.limit !== undefined || opts.missingShaderLimit !== undefined
          ? limit
          : DEFAULT_MISSING_SUMMARY_LIMIT;
      snapshot.renderStateStats = renderStateStats;
      if (renderStateDiagnostics !== null) {
        snapshot.renderStateDiagnostics = renderStateDiagnostics;
      }
      if (pipelineDiagnostics !== null) {
        snapshot.pipelineDiagnostics = pipelineDiagnostics;
        if (pipelineDiagnostics.frame_breakdown) {
          snapshot.frame_breakdown = pipelineDiagnostics.frame_breakdown;
        }
        if (pipelineDiagnostics.pass_cmd_ms) {
          snapshot.pass_cmd_ms = pipelineDiagnostics.pass_cmd_ms;
        }
        if (pipelineDiagnostics.memory_timeline) {
          snapshot.memory_timeline = pipelineDiagnostics.memory_timeline;
        }
        if (pipelineDiagnostics.shader_quarantine) {
          snapshot.shader_quarantine = pipelineDiagnostics.shader_quarantine;
        }
        if (pipelineDiagnostics.layoutOverLimit) snapshot.layoutOverLimit = pipelineDiagnostics.layoutOverLimit;
        if (pipelineDiagnostics.shaderModuleLru) snapshot.shaderModuleLru = pipelineDiagnostics.shaderModuleLru;
      } else if (typeof buildShaderModuleLruSummary === 'function') {
        const lruSummary = buildShaderModuleLruSummary(processor);
        if (lruSummary !== null) snapshot.shaderModuleLru = lruSummary;
      }
      // W100: WebGPU device-loss / recovery counters (zeros when the processor lacks them).
      snapshot.deviceStats = resolveDeviceLossTelemetry(processor, stats);
      // W103: async pipeline compile queue counters (null when async compilation is disabled).
      snapshot.asyncPipelineStats = resolveAsyncPipelineTelemetry(processor);
      // W168: async pipeline priority & compile-latency telemetry (null when disabled).
      snapshot.asyncPipelineCompileStats = resolveAsyncPipelineCompileTelemetry(processor);
      // #2419 opt-in computeNoSkip counters (wgpu_pass_stream_ops.js _resolveComputePipelineNow).
      if (processor._computeNoSkipStats) snapshot.computeNoSkip = { ...processor._computeNoSkipStats };
      // #2419 compute pipeline census and structural layout dedupe (pipeline_layout_dedupe.js).
      if (processor._computePipelineCensus) {
        snapshot.computeCensus = globalThis.PlayGta6PipelineLayoutDedupe?.snapshot(processor) ?? null;
      }
      // W179: bounded, sanitized categorized missing-shader summary (null when unavailable).
      snapshot.missingShaderSummary = resolveMissingShaderSummaryTelemetry(
        processor,
        stats,
        summaryLimit
      );
      // W167: fallback sampler synthesis telemetry counters.
      snapshot.fallbackSamplerStats = resolveFallbackSamplerTelemetry(processor, stats);
      // W121: swapchain format/blit (W112), 3D-BC texture fallback (W108), and WGSL pack mode (W109).
      snapshot.swapchainStats = resolveSwapchainTelemetry(processor, stats);
      snapshot.textureStats = resolveTextureTelemetry(processor, stats);
      snapshot.shaderPackStats = resolveShaderPackTelemetry(processor, stats);
      snapshot.oversizedWgslFallbacks = oversizedWgslFallbacks;
      snapshot.coalescedPresents = coalescedPresents;
      snapshot.redundantStateCallsSkipped = toNonNegativeInt(
        stats && stats.redundantStateCallsSkipped !== undefined
          ? stats.redundantStateCallsSkipped
          : processor && processor._redundantStateCallsSkipped,
        0
      );
      // W257: first-visible-frame readiness & sanitized GPU adapter metadata.
      snapshot.firstVisibleFrame = Boolean(stats && stats.firstVisibleFrame === true);
      snapshot.firstVisibleFrameMs =
        stats &&
        typeof stats.firstVisibleFrameMs === 'number' &&
        Number.isFinite(stats.firstVisibleFrameMs)
          ? stats.firstVisibleFrameMs
          : null;
      snapshot.blackLoadingMs =
        stats &&
        typeof stats.blackLoadingMs === 'number' &&
        Number.isFinite(stats.blackLoadingMs)
          ? stats.blackLoadingMs
          : null;
      snapshot.gpuAdapter =
        stats && stats.gpuAdapter && typeof stats.gpuAdapter === 'object'
          ? sanitizeGpuAdapterInfo(stats.gpuAdapter)
          : null;
      snapshot.hasSubgroups = Boolean(
        stats && typeof stats.hasSubgroups === 'boolean'
          ? stats.hasSubgroups
          : processor && processor._hasSubgroups === true
      );
      snapshot.subgroupMinSize = sanitizeSubgroupSize(
        stats && stats.subgroupMinSize !== undefined
          ? stats.subgroupMinSize
          : processor && processor._subgroupMinSize
      );
      snapshot.subgroupMaxSize = sanitizeSubgroupSize(
        stats && stats.subgroupMaxSize !== undefined
          ? stats.subgroupMaxSize
          : processor && processor._subgroupMaxSize
      );
      snapshot.textureViewCacheHits = toNonNegativeInt(
        stats && stats.textureViewCacheHits !== undefined
          ? stats.textureViewCacheHits
          : processor && processor._textureViewCacheHits,
        0
      );
      snapshot.textureViewCacheMisses = toNonNegativeInt(
        stats && stats.textureViewCacheMisses !== undefined
          ? stats.textureViewCacheMisses
          : processor && processor._textureViewCacheMisses,
        0
      );
      snapshot.bindGroupReuseHits = toNonNegativeInt(
        stats && stats.bindGroupReuseHits !== undefined
          ? stats.bindGroupReuseHits
          : processor && processor._bindGroupReuseHits,
        0
      );
      // #2269: Sanitized cross-GPU compute texture detiler telemetry.
      snapshot.gpuDetilerAvailable = Boolean(
        stats && typeof stats.gpuDetilerAvailable === 'boolean'
          ? stats.gpuDetilerAvailable
          : typeof processor._isGpuDetilerAvailable === 'function'
            ? processor._isGpuDetilerAvailable()
            : false
      );
      snapshot.gpuDetileDispatches = toNonNegativeInt(
        stats && stats.gpuDetileDispatches !== undefined
          ? stats.gpuDetileDispatches
          : processor && processor._gpuDetileDispatches,
        0
      );
      snapshot.gpuDetileBytes = toNonNegativeInt(
        stats && stats.gpuDetileBytes !== undefined
          ? stats.gpuDetileBytes
          : processor && processor._gpuDetileBytes,
        0
      );
      snapshot.gpuDetileFallbackCount = toNonNegativeInt(
        stats && stats.gpuDetileFallbackCount !== undefined
          ? stats.gpuDetileFallbackCount
          : processor && processor._gpuDetileFallbackCount,
        0
      );
      // W350: Surface swapchain luminance probe diagnostics directly in gpu-telemetry.
      snapshot.swapchainProbeCount = toNonNegativeInt(
        stats && stats.swapchainProbeCount !== undefined
          ? stats.swapchainProbeCount
          : processor && processor.swapchainProbeCount,
        0
      );
      snapshot.swapchainProbeInFlight = Boolean(
        stats && stats.swapchainProbeInFlight !== undefined
          ? stats.swapchainProbeInFlight
          : processor && processor.swapchainProbeInFlight
      );
      const rawProbeSupported =
        stats && stats.swapchainProbeSupported !== undefined
          ? stats.swapchainProbeSupported
          : processor && processor.swapchainProbeSupported !== undefined
            ? processor.swapchainProbeSupported
            : null;
      snapshot.swapchainProbeSupported =
        typeof rawProbeSupported === 'boolean' ? rawProbeSupported : null;
      snapshot.swapchainProbeErrorCount = toNonNegativeInt(
        stats && stats.swapchainProbeErrorCount !== undefined
          ? stats.swapchainProbeErrorCount
          : processor && processor.swapchainProbeErrorCount,
        0
      );
      snapshot.swapchainProbeTimeoutCount = toNonNegativeInt(
        stats && stats.swapchainProbeTimeoutCount !== undefined
          ? stats.swapchainProbeTimeoutCount
          : processor && processor.swapchainProbeTimeoutCount,
        0
      );
      snapshot.gpuStallWarnCount = toNonNegativeInt(
        stats && stats.gpuStallWarnCount !== undefined
          ? stats.gpuStallWarnCount
          : processor && processor.gpuStallWarnCount,
        0
      );
      const rawLastMaxLuma =
        stats && stats.lastSampledMaxLuma !== undefined
          ? stats.lastSampledMaxLuma
          : processor && processor.lastSampledMaxLuma;
      snapshot.lastSampledMaxLuma =
        typeof rawLastMaxLuma === 'number' && Number.isFinite(rawLastMaxLuma)
          ? Math.max(0, Math.min(255, Math.floor(rawLastMaxLuma)))
          : 0;
      snapshot.suppressedBlackFrames = toNonNegativeInt(
        stats && stats.suppressedBlackFrames !== undefined
          ? stats.suppressedBlackFrames
          : processor && processor.suppressedBlackFrames,
        0
      );
      // W295: Sanitized 30 FPS hot-path telemetry (W286/W285/W284/W281/W268/W267).
      const perf30Fps = resolve30FpsTelemetry(processor, stats);
      snapshot.fps30ComplianceRate = perf30Fps.fps30ComplianceRate;
      snapshot.frameJitterMs = perf30Fps.frameJitterMs;
      snapshot.longestStallMs = perf30Fps.longestStallMs;
      snapshot.vramBudgetUtilization = perf30Fps.vramBudgetUtilization;
      snapshot.bindGroupHitRate = perf30Fps.bindGroupHitRate;
      snapshot.zeroAllocDrains = perf30Fps.zeroAllocDrains;
      snapshot.reclaimedOversizedBytes = perf30Fps.reclaimedOversizedBytes;
      snapshot.pipelineCacheStats = perf30Fps.pipelineCacheStats;
      // W332: Surface W324 GpuPassTimer 30 FPS histogram & W325 GpuFrameRecorder spike state when active.
      const gpuTimer = resolveGpuTimerTelemetry(processor, stats);
      if (gpuTimer !== null) {
        snapshot.gpuTimer = gpuTimer;
      }
      const gpuTime = resolveGpuTimeStats(processor, stats);
      if (gpuTime !== null) {
        snapshot.gpuTime = gpuTime;
      }
      const prewarmStats = resolvePrewarmStats(processor, stats);
      if (prewarmStats !== null) {
        snapshot.prewarmStats = prewarmStats;
      }
      const gpuRecorder = resolveGpuRecorderTelemetry(processor, stats);
      if (gpuRecorder !== null) {
        snapshot.gpuRecorder = gpuRecorder;
      }
      if (stats && stats.gpuMemory && typeof stats.gpuMemory === 'object') {
        snapshot.gpuMemory = { ...stats.gpuMemory };
      } else if (typeof processor.getGpuMemoryStats === 'function') {
        try {
          snapshot.gpuMemory = processor.getGpuMemoryStats();
        } catch (_) {
          // Ignore memory telemetry errors.
        }
      }
      const cgStats = compileConcurrencyGateMod && typeof compileConcurrencyGateMod.extractSanitizedCompileGateStats === 'function'
        ? compileConcurrencyGateMod.extractSanitizedCompileGateStats(processor, stats)
        : null;
      if (cgStats !== null) snapshot.compileGateStats = cgStats;
    }
    return snapshot;
  }

  /**
   * W121: sanitized W108 3D-BC texture fallback counters from `TexturePackets.getStats()`.
   *
   * @returns {{ bc3dFallbacks: number, bc3dFallbackUploadsSkipped: number }}
   */
  function resolveTextureTelemetry(processor, stats) {
    let raw = null;
    const readSource = (source) => {
      if (!source || typeof source !== 'object') {
        return null;
      }
      try {
        if (typeof source.getStats === 'function') {
          const s = source.getStats();
          if (
            s &&
            typeof s === 'object' &&
            (s.bc3dFallbacks !== undefined || s.bc3dFallbackUploadsSkipped !== undefined)
          ) {
            return s;
          }
        }
        if (
          source.stats &&
          typeof source.stats === 'object' &&
          (source.stats.bc3dFallbacks !== undefined ||
            source.stats.bc3dFallbackUploadsSkipped !== undefined)
        ) {
          return source.stats;
        }
        if (
          source.bc3dFallbacks !== undefined ||
          source.bc3dFallbackUploadsSkipped !== undefined
        ) {
          return source;
        }
      } catch (_) {
        return null;
      }
      return null;
    };

    if (stats && typeof stats === 'object') {
      raw = readSource(stats.textureStats) || readSource(stats.texturePackets);
    }
    if (!raw && processor && typeof processor === 'object') {
      const candidates = [processor.texturePackets, processor._texturePackets];
      if (typeof processor._getTexturePacketsExtension === 'function') {
        try {
          candidates.push(processor._getTexturePacketsExtension());
        } catch (_) {
          // ignore
        }
      } else if (processor.extension && typeof processor.extension === 'object') {
        let ext = processor.extension;
        while (ext) {
          candidates.push(ext);
          ext = ext.next || null;
        }
      }
      for (let i = 0; i < candidates.length; i += 1) {
        const found = readSource(candidates[i]);
        if (found) {
          raw = found;
          break;
        }
      }
    }
    if (!raw && stats && typeof stats === 'object') {
      raw = readSource(stats);
    }

    return {
      bc3dFallbacks: toNonNegativeInt(raw && raw.bc3dFallbacks, 0),
      bc3dFallbackUploadsSkipped: toNonNegativeInt(raw && raw.bc3dFallbackUploadsSkipped, 0),
    };
  }

  /**
   * W121 / W136 / W159: sanitized W109 WGSL pack mode, auto-threshold & ranged-fetch counters, or null when unavailable.
   *
   * @returns {{ mode: 'buffer' | 'ranged' | 'mixed', packCount: number, shaderCount: number, rangeFetches: number, cachedWgslBytes: number, rangedPackActive: boolean, rangedPackThresholdBytes: number, asyncShaderPendingCount: number, rangedShaderFetches: number, rangedShaderReady: number, rangedShaderErrors: number } | null}
   */
  function resolveShaderPackTelemetry(processor, stats) {
    let raw = null;
    try {
      if (
        processor &&
        processor.wgslPackCache &&
        typeof processor.wgslPackCache.getStats === 'function'
      ) {
        raw = processor.wgslPackCache.getStats();
      } else if (stats && stats.wgslPackCache && typeof stats.wgslPackCache === 'object') {
        raw = stats.wgslPackCache;
      }
    } catch (_) {
      raw = null;
    }
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const rawMode = typeof raw.mode === 'string' ? raw.mode.trim().toLowerCase() : 'buffer';
    const mode =
      rawMode === 'ranged' || rawMode === 'mixed' || rawMode === 'buffer' ? rawMode : 'buffer';
    const rangedPackActive = mode === 'ranged' || mode === 'mixed';
    const rangedPackThresholdBytes = toNonNegativeInt(
      processor && processor._activeShaderPackStreamThresholdBytes !== undefined
        ? processor._activeShaderPackStreamThresholdBytes
        : processor && processor._shaderPackStreamThresholdBytes !== undefined
          ? processor._shaderPackStreamThresholdBytes
          : stats && stats.rangedPackThresholdBytes !== undefined
            ? stats.rangedPackThresholdBytes
            : raw.rangedPackThresholdBytes,
      DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
    );
    const asyncShaderPendingCount = toNonNegativeInt(
      processor &&
        processor._inFlightRangedShaders &&
        typeof processor._inFlightRangedShaders.size === 'number'
        ? processor._inFlightRangedShaders.size
        : stats && stats.asyncShaderPendingCount !== undefined
          ? stats.asyncShaderPendingCount
          : raw.asyncShaderPendingCount,
      0
    );
    return {
      mode,
      packCount: toNonNegativeInt(raw.packCount, 0),
      shaderCount: toNonNegativeInt(raw.shaderCount, 0),
      rangeFetches: toNonNegativeInt(raw.rangeFetches, 0),
      cachedWgslBytes: toNonNegativeInt(raw.cachedWgslBytes, 0),
      rangedPackActive,
      rangedPackThresholdBytes,
      asyncShaderPendingCount,
      deferredShaderCount: toNonNegativeInt(
        processor && processor._liveDeferredRangedShaderCount !== undefined
          ? processor._liveDeferredRangedShaderCount
          : stats && stats.deferredShaderCount !== undefined
            ? stats.deferredShaderCount
            : raw.deferredShaderCount,
        0
      ),
      rangedShaderQueuedCount: toNonNegativeInt(
        processor && Array.isArray(processor._rangedShaderCompileQueue)
          ? processor._rangedShaderCompileQueue.length
          : stats && stats.rangedShaderQueuedCount !== undefined
            ? stats.rangedShaderQueuedCount
            : raw.rangedShaderQueuedCount,
        0
      ),
      rangedShaderCompileTimeouts: toNonNegativeInt(
        processor && processor._rangedShaderCompileTimeouts !== undefined
          ? processor._rangedShaderCompileTimeouts
          : stats && stats.rangedShaderCompileTimeouts !== undefined
            ? stats.rangedShaderCompileTimeouts
            : raw.rangedShaderCompileTimeouts,
        0
      ),
      rangedShaderFetches: toNonNegativeInt(
        processor && processor._rangedShaderFetches !== undefined
          ? processor._rangedShaderFetches
          : stats && stats.rangedShaderFetches !== undefined
            ? stats.rangedShaderFetches
            : raw.rangedShaderFetches,
        0
      ),
      rangedShaderReady: toNonNegativeInt(
        processor && processor._rangedShaderReady !== undefined
          ? processor._rangedShaderReady
          : stats && stats.rangedShaderReady !== undefined
            ? stats.rangedShaderReady
            : raw.rangedShaderReady,
        0
      ),
      rangedShaderErrors: toNonNegativeInt(
        processor && processor._rangedShaderErrors !== undefined
          ? processor._rangedShaderErrors
          : stats && stats.rangedShaderErrors !== undefined
            ? stats.rangedShaderErrors
            : raw.rangedShaderErrors,
        0
      ),
      oversizedWgslFallbacks: toNonNegativeInt(
        processor && processor._oversizedWgslFallbacks !== undefined
          ? processor._oversizedWgslFallbacks
          : stats && stats.oversizedWgslFallbacks !== undefined
            ? stats.oversizedWgslFallbacks
            : raw.oversizedWgslFallbacks,
        0
      ),
    };
  }

  const ASYNC_PIPELINE_TELEMETRY_KEYS = Object.freeze([
    'generation',
    'maxConcurrent',
    'queued',
    'inFlight',
    'peakQueueDepth',
    'compiled',
    'failed',
    'dedupeHits',
    'syncFallbacks',
    'autoLayoutRetries',
    'discardedStale',
    'pendingAsyncPipelineSkips',
  ]);

  /**
   * W103: sanitized AsyncPipelineCache counters, or null when the processor has no async cache.
   *
   * @returns {object | null}
   */
  function resolveAsyncPipelineTelemetry(processor) {
    let raw = null;
    try {
      if (typeof processor.getAsyncPipelineStats === 'function') {
        raw = processor.getAsyncPipelineStats();
      } else if (
        processor.asyncPipelineCache &&
        typeof processor.asyncPipelineCache.getStats === 'function'
      ) {
        raw = processor.asyncPipelineCache.getStats();
      }
    } catch (_) {
      raw = null;
    }
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const out = {};
    for (let i = 0; i < ASYNC_PIPELINE_TELEMETRY_KEYS.length; i += 1) {
      const key = ASYNC_PIPELINE_TELEMETRY_KEYS[i];
      out[key] = toNonNegativeInt(raw[key], 0);
    }
    return out;
  }

  /**
   * W168: sanitized AsyncPipelineCache priority-queue and compile-latency telemetry,
   * or null when async pipeline compilation is disabled/unavailable.
   */
  function resolveAsyncPipelineCompileTelemetry(processor) {
    if (!processor || typeof processor !== 'object') {
      return null;
    }
    let raw = null;
    const cache = processor.asyncPipelineCache || null;
    try {
      if (typeof processor.getAsyncPipelineStats === 'function') {
        raw = processor.getAsyncPipelineStats();
      } else if (cache && typeof cache.getStats === 'function') {
        raw = cache.getStats();
      }
    } catch (_) {
      raw = null;
    }
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const avgMs = toNonNegativeFinite(
      raw.avgCompileMs !== undefined ? raw.avgCompileMs : raw.avgAsyncCompileMs
    );
    const maxMs = toNonNegativeFinite(raw.maxCompileMs);
    return {
      prioritizeGraphics:
        typeof raw.prioritizeGraphics === 'boolean'
          ? raw.prioritizeGraphics
          : cache && typeof cache.prioritizeGraphics === 'boolean'
            ? cache.prioritizeGraphics
            : true,
      maxConcurrentCompiles: toNonNegativeInt(
        raw.maxConcurrentCompiles !== undefined
          ? raw.maxConcurrentCompiles
          : cache && cache.maxConcurrentCompiles !== undefined
            ? cache.maxConcurrentCompiles
            : raw.maxConcurrent,
        0
      ),
      activeCompiles: toNonNegativeInt(
        raw.activeCompiles !== undefined
          ? raw.activeCompiles
          : raw.inFlightCompiles !== undefined
            ? raw.inFlightCompiles
            : raw.inFlight,
        0
      ),
      peakConcurrentCompiles: toNonNegativeInt(
        raw.peakConcurrentCompiles !== undefined
          ? raw.peakConcurrentCompiles
          : raw.peakInFlightCompiles,
        0
      ),
      queuedCompiles: toNonNegativeInt(
        raw.queuedCompiles !== undefined ? raw.queuedCompiles : raw.queued,
        0
      ),
      failedAsyncCompiles: toNonNegativeInt(
        raw.failedAsyncCompiles !== undefined ? raw.failedAsyncCompiles : raw.failed,
        0
      ),
      avgCompileMs: avgMs !== null ? avgMs : 0,
      maxCompileMs: maxMs !== null ? maxMs : 0,
      priorityPromotions: toNonNegativeInt(raw.priorityPromotions, 0),
    };
  }

  /**
   * W179: sanitized, bounded categorized missing-shader summary from processor or stats.
   */
  function resolveMissingShaderSummaryTelemetry(processor, stats, limit = DEFAULT_MISSING_SUMMARY_LIMIT) {
    let raw = null;
    try {
      if (processor && typeof processor.getMissingShaderSummary === 'function') {
        raw = processor.getMissingShaderSummary({ limit });
      } else if (
        processor &&
        processor.shaderFallbackRouter &&
        typeof processor.shaderFallbackRouter.getMissingShaderSummary === 'function'
      ) {
        raw = processor.shaderFallbackRouter.getMissingShaderSummary({ limit });
      } else if (stats && stats.missingShaderSummary && typeof stats.missingShaderSummary === 'object') {
        raw = stats.missingShaderSummary;
      }
    } catch (_) {
      raw = null;
    }
    return sanitizeMissingShaderSummary(raw, limit);
  }

  const RENDER_STATE_TELEMETRY_KEYS = Object.freeze([
    'computeDispatchCount',
    'computePipelineCount',
    'autoLayoutFallbacks',
    'bindGroupKindMismatches',
  ]);

  function hasRenderStateTelemetryKeys(obj) {
    if (!obj || typeof obj !== 'object') {
      return false;
    }
    for (let i = 0; i < RENDER_STATE_TELEMETRY_KEYS.length; i += 1) {
      if (obj[RENDER_STATE_TELEMETRY_KEYS[i]] !== undefined) {
        return true;
      }
    }
    return false;
  }

  function readRenderStateTelemetry(source) {
    if (!source || typeof source !== 'object') {
      return null;
    }
    try {
      if (typeof source.getTelemetry === 'function') {
        const t = source.getTelemetry();
        if (hasRenderStateTelemetryKeys(t)) return t;
      }
      if (hasRenderStateTelemetryKeys(source.telemetry)) {
        return source.telemetry;
      }
      if (typeof source.getStats === 'function') {
        const s = source.getStats();
        if (hasRenderStateTelemetryKeys(s)) return s;
      }
    } catch (_) {
      return null;
    }
    return hasRenderStateTelemetryKeys(source) ? source : null;
  }

  /**
   * Locate the live render_state_packets.js telemetry (compute dispatch / compute pipeline /
   * auto-layout fallback counters) attached to a processor, or null when absent.
   *
   * @param {object | null | undefined} processor
   * @param {object | null} stats
   * @returns {object | null}
   */
  function resolveRenderStateTelemetry(processor, stats) {
    if (stats && typeof stats === 'object') {
      const fromStats = readRenderStateTelemetry(stats.renderState);
      if (fromStats) return fromStats;
    }
    if (processor && typeof processor === 'object') {
      const candidates = [processor.renderStateProcessor, processor._renderStatePackets];
      if (typeof processor._getRenderStateExtension === 'function') {
        try {
          candidates.push(processor._getRenderStateExtension());
        } catch (_) {
          // ignore
        }
      }
      for (let i = 0; i < candidates.length; i += 1) {
        const t = readRenderStateTelemetry(candidates[i]);
        if (t) return t;
      }
    }
    return hasRenderStateTelemetryKeys(stats) ? stats : null;
  }

  function buildGpuStatsReply(processor, stats, prewarmBridge, gpuAdapter, requestId) {
    const reply = {
      type: 'gpu-stats',
      stats,
      framesPresented: stats ? toNonNegativeInt(stats.framesPresented, 0) : 0,
      presentCount: stats ? toNonNegativeInt(stats.presentCount, 0) : 0,
      drawCalls: stats ? toNonNegativeInt(stats.drawCalls, 0) : 0,
      realPackDrawCount: stats ? toNonNegativeInt(stats.realPackDrawCount, 0) : 0,
      fallbackDrawCount: stats ? toNonNegativeInt(stats.fallbackDrawCount, 0) : 0,
      validationErrorCount: stats ? toNonNegativeInt(stats.validationErrorCount, 0) : 0,
      rangedPackActive: Boolean(stats && stats.rangedPackActive === true),
      rangedPackThresholdBytes: stats
        ? toNonNegativeInt(
            stats.rangedPackThresholdBytes,
            DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
          )
        : DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
      asyncShaderPendingCount: stats
        ? toNonNegativeInt(stats.asyncShaderPendingCount, 0)
        : 0,
      oversizedWgslFallbacks: stats
        ? toNonNegativeInt(stats.oversizedWgslFallbacks, 0)
        : 0,
      coalescedPresents: stats ? toNonNegativeInt(stats.coalescedPresents, 0) : 0,
      deviceLostCount: stats ? toNonNegativeInt(stats.deviceLostCount, 0) : 0,
      deviceRecoveredCount: stats ? toNonNegativeInt(stats.deviceRecoveredCount, 0) : 0,
      deviceStats: processor ? resolveDeviceLossTelemetry(processor, stats) : null,
      shaderPackStats: processor ? resolveShaderPackTelemetry(processor, stats) : null,
      swapchainProbeTimeoutCount: stats
        ? toNonNegativeInt(stats.swapchainProbeTimeoutCount, 0)
        : 0,
      gpuStallWarnCount: stats ? toNonNegativeInt(stats.gpuStallWarnCount, 0) : 0,
      missingShaderSummary:
        stats && stats.missingShaderSummary ? stats.missingShaderSummary : null,
      asyncPipelineStats:
        stats && stats.asyncPipelineStats ? stats.asyncPipelineStats : null,
      asyncPipelineCompileStats:
        stats && stats.asyncPipelineCompileStats ? stats.asyncPipelineCompileStats : null,
      fallbackSamplersCreated: stats
        ? toNonNegativeInt(stats.fallbackSamplersCreated, 0)
        : 0,
      fallbackSamplerBindingsSynthesized: stats
        ? toNonNegativeInt(stats.fallbackSamplerBindingsSynthesized, 0)
        : 0,
      firstVisibleFrame: Boolean(stats && stats.firstVisibleFrame === true),
      firstVisibleFrameMs:
        stats &&
        typeof stats.firstVisibleFrameMs === 'number' &&
        Number.isFinite(stats.firstVisibleFrameMs)
          ? stats.firstVisibleFrameMs
          : null,
      blackLoadingMs:
        stats &&
        typeof stats.blackLoadingMs === 'number' &&
        Number.isFinite(stats.blackLoadingMs)
          ? stats.blackLoadingMs
          : null,
      swapchainProbeCount: stats ? toNonNegativeInt(stats.swapchainProbeCount, 0) : 0,
      swapchainProbeInFlight: Boolean(stats && stats.swapchainProbeInFlight === true),
      swapchainProbeSupported:
        stats && typeof stats.swapchainProbeSupported === 'boolean'
          ? stats.swapchainProbeSupported
          : null,
      swapchainProbeErrorCount: stats
        ? toNonNegativeInt(stats.swapchainProbeErrorCount, 0)
        : 0,
      lastSampledMaxLuma:
        stats &&
        typeof stats.lastSampledMaxLuma === 'number' &&
        Number.isFinite(stats.lastSampledMaxLuma)
          ? Math.max(0, Math.min(255, Math.floor(stats.lastSampledMaxLuma)))
          : 0,
      suppressedBlackFrames: stats ? toNonNegativeInt(stats.suppressedBlackFrames, 0) : 0,
      gpuAdapter: (stats && stats.gpuAdapter) || gpuAdapter,
      chunkedWriteBufferUploads: stats
        ? toNonNegativeInt(stats.chunkedWriteBufferUploads, 0)
        : 0,
      gpuMemory:
        stats && stats.gpuMemory && typeof stats.gpuMemory === 'object'
          ? { ...stats.gpuMemory }
          : null,
      liveBufferBytes: stats ? toNonNegativeInt(stats.liveBufferBytes, 0) : 0,
      liveTextureBytes: stats ? toNonNegativeInt(stats.liveTextureBytes, 0) : 0,
      peakBufferBytes: stats ? toNonNegativeInt(stats.peakBufferBytes, 0) : 0,
      peakTextureBytes: stats ? toNonNegativeInt(stats.peakTextureBytes, 0) : 0,
      stagingPoolBytes: stats ? toNonNegativeInt(stats.stagingPoolBytes, 0) : 0,
      pendingDeferredDestroys: stats ? toNonNegativeInt(stats.pendingDeferredDestroys, 0) : 0,
      pendingDeferredDestroyBytes: stats
        ? toNonNegativeInt(stats.pendingDeferredDestroyBytes, 0)
        : 0,
      deferredHighWaterFlushes: stats
        ? toNonNegativeInt(stats.deferredHighWaterFlushes, 0)
        : 0,
      gpuTimer: resolveGpuTimerTelemetry(processor, stats),
      gpuTime: resolveGpuTimeStats(processor, stats),
      ...(resolvePrewarmStats(processor, stats, prewarmBridge) !== null
        ? { prewarmStats: resolvePrewarmStats(processor, stats, prewarmBridge) }
        : {}),
      gpuRecorder: resolveGpuRecorderTelemetry(processor, stats),
      gpuDetilerAvailable: Boolean(stats && stats.gpuDetilerAvailable === true),
      gpuDetileDispatches: stats ? toNonNegativeInt(stats.gpuDetileDispatches, 0) : 0,
      gpuDetileBytes: stats ? toNonNegativeInt(stats.gpuDetileBytes, 0) : 0,
      gpuDetileFallbackCount: stats
        ? toNonNegativeInt(stats.gpuDetileFallbackCount, 0)
        : 0,
      ...resolve30FpsTelemetry(processor, stats),
    };
    if (requestId !== undefined) {
      reply.id = requestId;
    }
    return reply;
  }

  const exportedApi = Object.freeze({
    DEFAULT_TELEMETRY_INTERVAL_MS,
    DEFAULT_TELEMETRY_MISSING_LIMIT,
    toNonNegativeInt,
    toNonNegativeFinite,
    toClampedUnitRate,
    readOptionalStatsObject,
    resolve30FpsTelemetry,
    resolveGpuTimerTelemetry,
    resolveGpuTimeStats,
    resolvePrewarmStats,
    resolveGpuRecorderTelemetry,
    buildGpuTelemetrySnapshot,
    resolveTextureTelemetry,
    resolveShaderPackTelemetry,
    resolveAsyncPipelineTelemetry,
    resolveAsyncPipelineCompileTelemetry,
    resolveMissingShaderSummaryTelemetry,
    resolveRenderStateTelemetry,
    buildGpuStatsReply,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuTelemetrySnapshot = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
