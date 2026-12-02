// Diagnostics snapshots, boot telemetry aggregation, CrashReporter live sync,
// JS heap memory sampling, and global diagnostic hook attachment extracted
// from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import { SESSION_MODE, SESSION_STATE } from '../runtime/session_controller.js';
import { DEFAULT_FRAME_BUDGET_MS, DEFAULT_TARGET_FPS } from '../telemetry/perf_monitor.js';
import {
  BYTES_PER_MIB,
  CANONICAL_SESSION_PHASES,
  CANONICAL_SESSION_PHASE_SET,
  normalizeAudioOutputState,
  normalizeDominantBottleneck,
  sanitizeDiagnosticText,
  sanitizeInputScriptPreset,
  sanitizeNonNegativeFiniteNumber,
  sanitizeUnitInterval,
  toNonNegativeInt,
  toSafeNonNegativeInt,
} from './config_and_urls.js';

function extractPerfMemory(perf) {
  if (!perf || typeof perf !== 'object') {
    return null;
  }
  try {
    const mem = perf.memory;
    if (mem && typeof mem === 'object') {
      const used = sanitizeNonNegativeFiniteNumber(mem.usedJSHeapSize);
      const total = sanitizeNonNegativeFiniteNumber(mem.totalJSHeapSize);
      const limit = sanitizeNonNegativeFiniteNumber(mem.jsHeapSizeLimit);
      if (used !== null || total !== null || limit !== null) {
        return { usedJSHeapSize: used, totalJSHeapSize: total, jsHeapSizeLimit: limit };
      }
    }
  } catch {
    // Ignore restricted performance.memory getters.
  }
  return null;
}

function sanitizeStageDurationsMap(rawDurations) {
  const stageDurations = {};
  if (rawDurations && typeof rawDurations === 'object') {
    for (const rawKey in rawDurations) {
      if (!Object.prototype.hasOwnProperty.call(rawDurations, rawKey)) {
        continue;
      }
      const key = sanitizeDiagnosticText(rawKey, 64);
      const val = sanitizeNonNegativeFiniteNumber(rawDurations[rawKey]);
      if (key && val !== null) {
        stageDurations[key] = val;
      }
    }
  }
  return Object.freeze(stageDurations);
}

/**
 * Creates the diagnostics snapshots, boot telemetry, CrashReporter sync, and
 * global diagnostic hook controller for a `bootstrapPlayGta6App` instance.
 */
export function createDiagnosticsSnapshotsController({
  options,
  windowObj,
  perfMonitor,
  crashReporter,
  inputBridge,
  audioEngine,
  bootTracer,
  splashOverlay,
  pgimPreloader,
  resolvedHoldUntilVisible,
  resolvedSplashFadeOutMs,
  resolveSanitizedPreferredShaderPackUrl,
  state,
  actions,
}) {
  function readTracerSummarySafe() {
    if (bootTracer && typeof bootTracer.getSummary === 'function') {
      try {
        const summary = bootTracer.getSummary();
        if (summary && typeof summary === 'object') {
          return summary;
        }
      } catch {
        // Ignore tracer errors.
      }
    }
    return null;
  }

  function readPerfSnapshotSafe() {
    if (perfMonitor && typeof perfMonitor.getSnapshot === 'function') {
      try {
        const snap = perfMonitor.getSnapshot();
        if (snap && typeof snap === 'object') {
          return snap;
        }
      } catch {
        // Ignore PerfMonitor snapshot errors.
      }
    }
    return null;
  }

  function readRawPerformanceMemory() {
    return (
      extractPerfMemory(options.performanceObj) ||
      extractPerfMemory(windowObj && typeof windowObj === 'object' ? windowObj.performance : null) ||
      extractPerfMemory(typeof performance !== 'undefined' ? performance : null)
    );
  }

  function sampleJsHeapMemory() {
    const raw = readRawPerformanceMemory();
    if (!raw) {
      return null;
    }
    const jsHeapUsedBytes =
      raw.usedJSHeapSize !== null ? Math.floor(raw.usedJSHeapSize) : null;
    const jsHeapTotalBytes =
      raw.totalJSHeapSize !== null ? Math.floor(raw.totalJSHeapSize) : null;
    const jsHeapUsedMb =
      raw.usedJSHeapSize !== null
        ? Math.round((raw.usedJSHeapSize / BYTES_PER_MIB) * 100) / 100
        : null;
    const jsHeapTotalMb =
      raw.totalJSHeapSize !== null
        ? Math.round((raw.totalJSHeapSize / BYTES_PER_MIB) * 100) / 100
        : null;
    if (jsHeapUsedMb === null && jsHeapTotalMb === null) {
      return null;
    }
    return { jsHeapUsedMb, jsHeapTotalMb, jsHeapUsedBytes, jsHeapTotalBytes };
  }

  function resolveCurrentJsHeapUsedBytes() {
    const raw = readRawPerformanceMemory();
    if (raw && raw.usedJSHeapSize !== null && raw.usedJSHeapSize > 0) {
      return Math.floor(raw.usedJSHeapSize);
    }
    const perfTel = state.perfTelemetry;
    if (perfTel && typeof perfTel === 'object') {
      if (
        typeof perfTel.jsHeapUsedBytes === 'number' &&
        Number.isFinite(perfTel.jsHeapUsedBytes) &&
        perfTel.jsHeapUsedBytes > 0
      ) {
        return Math.floor(perfTel.jsHeapUsedBytes);
      }
      if (
        typeof perfTel.jsHeapUsedMb === 'number' &&
        Number.isFinite(perfTel.jsHeapUsedMb) &&
        perfTel.jsHeapUsedMb > 0
      ) {
        return Math.round(perfTel.jsHeapUsedMb * BYTES_PER_MIB);
      }
    }
    return 0;
  }

  function sampleNeedsHeapBytes(sample) {
    return Boolean(
      sample &&
        typeof sample === 'object' &&
        !(
          typeof sample.jsHeapUsedBytes === 'number' &&
          Number.isFinite(sample.jsHeapUsedBytes) &&
          sample.jsHeapUsedBytes > 0
        )
    );
  }

  function enrichMemoryTimelineForSnapshot(rawTimeline) {
    if (!rawTimeline || typeof rawTimeline !== 'object' || Array.isArray(rawTimeline)) {
      return null;
    }
    let needsEnrichment =
      sampleNeedsHeapBytes(rawTimeline.latest) || sampleNeedsHeapBytes(rawTimeline.peak);
    if (!needsEnrichment && Array.isArray(rawTimeline.samples)) {
      for (let i = 0; i < rawTimeline.samples.length; i += 1) {
        if (sampleNeedsHeapBytes(rawTimeline.samples[i])) {
          needsEnrichment = true;
          break;
        }
      }
    }
    if (!needsEnrichment && Array.isArray(rawTimeline.taggedSamples)) {
      for (let i = 0; i < rawTimeline.taggedSamples.length; i += 1) {
        if (sampleNeedsHeapBytes(rawTimeline.taggedSamples[i])) {
          needsEnrichment = true;
          break;
        }
      }
    }
    if (!needsEnrichment) {
      return rawTimeline;
    }
    const heapBytes = resolveCurrentJsHeapUsedBytes();
    if (heapBytes <= 0) {
      return rawTimeline;
    }
    const nextSamples = Array.isArray(rawTimeline.samples)
      ? rawTimeline.samples.map((s) =>
          sampleNeedsHeapBytes(s) ? { ...s, jsHeapUsedBytes: heapBytes } : s
        )
      : rawTimeline.samples;
    const nextLatest = sampleNeedsHeapBytes(rawTimeline.latest)
      ? { ...rawTimeline.latest, jsHeapUsedBytes: heapBytes }
      : rawTimeline.latest;
    const nextPeak = sampleNeedsHeapBytes(rawTimeline.peak)
      ? { ...rawTimeline.peak, jsHeapUsedBytes: heapBytes }
      : rawTimeline.peak;
    const out = {
      ...rawTimeline,
      samples: nextSamples,
      latest: nextLatest,
      peak: nextPeak,
    };
    if (Array.isArray(rawTimeline.taggedSamples)) {
      out.taggedSamples = rawTimeline.taggedSamples.map((s) =>
        sampleNeedsHeapBytes(s) ? { ...s, jsHeapUsedBytes: heapBytes } : s
      );
    }
    return out;
  }

  function resolveSwapchainProbeSnapshot(gpuTelemetry) {
    return Object.freeze({
      count: toSafeNonNegativeInt(gpuTelemetry.swapchainProbeCount, 0),
      inFlight: Boolean(gpuTelemetry.swapchainProbeInFlight),
      supported:
        typeof gpuTelemetry.swapchainProbeSupported === 'boolean'
          ? gpuTelemetry.swapchainProbeSupported
          : null,
      errorCount: toSafeNonNegativeInt(gpuTelemetry.swapchainProbeErrorCount, 0),
      timeoutCount: toSafeNonNegativeInt(gpuTelemetry.swapchainProbeTimeoutCount, 0),
      lastSampledMaxLuma: Math.max(
        0,
        Math.min(255, toSafeNonNegativeInt(gpuTelemetry.lastSampledMaxLuma, 0))
      ),
      suppressedBlackFrames: toSafeNonNegativeInt(gpuTelemetry.suppressedBlackFrames, 0),
    });
  }

  function resolvePipelineDiagnosticsBundle() {
    const gpuTelemetry = state.gpuTelemetry;
    const rawPd =
      state.latestPanelPipelineDiagnostics &&
      typeof state.latestPanelPipelineDiagnostics === 'object'
        ? state.latestPanelPipelineDiagnostics
        : null;
    const rawLol =
      (rawPd && (rawPd.layoutOverLimit ?? rawPd.layout_over_limit)) ??
      gpuTelemetry.layoutOverLimit ??
      null;
    const rawLru =
      (rawPd && (rawPd.shaderModuleLru ?? rawPd.shader_module_lru)) ??
      gpuTelemetry.shaderModuleLru ??
      null;
    const rawTimeline =
      (rawPd && rawPd.memory_timeline) ?? gpuTelemetry.memory_timeline ?? null;
    const enrichedTimeline = rawTimeline ? enrichMemoryTimelineForSnapshot(rawTimeline) : null;

    let pipelineDiagnostics = rawPd;
    if (rawPd && enrichedTimeline !== null && rawPd.memory_timeline !== enrichedTimeline) {
      pipelineDiagnostics = { ...rawPd, memory_timeline: enrichedTimeline };
    }
    return {
      pipelineDiagnostics,
      layoutOverLimit: rawLol && typeof rawLol === 'object' ? rawLol : null,
      shaderModuleLru: rawLru && typeof rawLru === 'object' ? rawLru : null,
      memory_timeline: enrichedTimeline,
    };
  }

  function resolveCurrentBootMode() {
    const session = state.session;
    if (session && typeof session.getBootMode === 'function') {
      try {
        const explicit = session.getBootMode();
        if (typeof explicit === 'string' && explicit.trim().length > 0) {
          return sanitizeDiagnosticText(explicit.trim(), 64);
        }
      } catch {
        // Fall through to mode inference.
      }
    }
    const sessionMode =
      session && typeof session.getMode === 'function' ? session.getMode() : SESSION_MODE.NONE;
    if (sessionMode === SESSION_MODE.WASM) {
      return 'wasm-guest';
    }
    if (sessionMode === SESSION_MODE.SMOKE) {
      return 'smoke-demo';
    }
    const bootOrchestrator = state.bootOrchestrator;
    if (bootOrchestrator && typeof bootOrchestrator.getState === 'function') {
      try {
        const bState = bootOrchestrator.getState();
        if (bState && typeof bState.bootMode === 'string' && bState.bootMode !== 'pending') {
          return sanitizeDiagnosticText(bState.bootMode, 64);
        }
      } catch {
        // Ignore orchestrator state errors.
      }
    }
    return 'idle';
  }

  function resolveCurrentMilestone(preReadSummary) {
    const summary = preReadSummary !== undefined ? preReadSummary : readTracerSummarySafe();
    if (summary && typeof summary.stage === 'string' && summary.stage.length > 0) {
      return sanitizeDiagnosticText(summary.stage, 64);
    }
    return 'NOT_STARTED';
  }

  function resolveSideModuleCount() {
    if (
      typeof state.latestDiscoveredBootAssets.sideModuleCount === 'number' &&
      Number.isFinite(state.latestDiscoveredBootAssets.sideModuleCount) &&
      state.latestDiscoveredBootAssets.sideModuleCount >= 0
    ) {
      return Math.floor(state.latestDiscoveredBootAssets.sideModuleCount);
    }
    if (Array.isArray(state.latestDiscoveredBootAssets.sideModuleUrls)) {
      return state.latestDiscoveredBootAssets.sideModuleUrls.length;
    }
    return 0;
  }

  function resolveFramesPresented(preReadPerfSnap) {
    let frames = state.wgpuFramesPresented;
    if (state.activeSmokeRunner && Number.isFinite(state.activeSmokeRunner.frameIndex)) {
      frames = Math.max(frames, Math.max(0, Math.floor(state.activeSmokeRunner.frameIndex)));
    }
    if (preReadPerfSnap !== undefined) {
      const total = preReadPerfSnap && preReadPerfSnap.frames && preReadPerfSnap.frames.totalFrames;
      if (typeof total === 'number' && Number.isFinite(total) && total > 0) {
        frames = Math.max(frames, Math.floor(total));
      }
    } else if (perfMonitor && typeof perfMonitor.getTotalFrames === 'function') {
      try {
        const total = perfMonitor.getTotalFrames();
        if (typeof total === 'number' && Number.isFinite(total) && total > 0) {
          frames = Math.max(frames, Math.floor(total));
        }
      } catch {
        // Ignore PerfMonitor errors.
      }
    } else if (perfMonitor && typeof perfMonitor.getSnapshot === 'function') {
      const snap = readPerfSnapshotSafe();
      const total = snap && snap.frames && snap.frames.totalFrames;
      if (typeof total === 'number' && Number.isFinite(total) && total > 0) {
        frames = Math.max(frames, Math.floor(total));
      }
    }
    return frames;
  }

  function resolveSessionStateText() {
    let sessionState = SESSION_STATE.IDLE;
    if (state.session && typeof state.session.getState === 'function') {
      try {
        const rawState = state.session.getState();
        if (typeof rawState === 'string' && rawState.length > 0) {
          sessionState = sanitizeDiagnosticText(rawState, 64);
        }
      } catch {
        sessionState = SESSION_STATE.ERROR;
      }
    }
    return sessionState;
  }

  function resolveDiagnosticInputScript() {
    if (state.activeInputScript) {
      return sanitizeInputScriptPreset(state.activeInputScript);
    }
    if (inputBridge && typeof inputBridge.getScriptState === 'function') {
      try {
        const scriptState = inputBridge.getScriptState();
        if (scriptState && scriptState.active && typeof scriptState.preset === 'string') {
          const sanitized = sanitizeInputScriptPreset(scriptState.preset);
          if (sanitized) {
            return sanitized;
          }
        }
      } catch {
        // Ignore inputBridge state errors.
      }
    }
    return state.configuredInputScript
      ? sanitizeInputScriptPreset(state.configuredInputScript)
      : null;
  }

  function resolveTracerVisibleTiming(preReadSummary) {
    let gpuAdapter = state.gpuTelemetry.gpuAdapter;
    let firstVisibleFrameMs = state.gpuTelemetry.firstVisibleFrameMs;
    let blackLoadingMs = state.gpuTelemetry.blackLoadingMs;
    if (gpuAdapter === null || firstVisibleFrameMs === null || blackLoadingMs === null) {
      const summary = preReadSummary !== undefined ? preReadSummary : readTracerSummarySafe();
      if (summary) {
        if (
          gpuAdapter === null &&
          typeof summary.gpuAdapter === 'string' &&
          summary.gpuAdapter
        ) {
          gpuAdapter = summary.gpuAdapter;
        }
        if (
          firstVisibleFrameMs === null &&
          typeof summary.firstVisibleFrameMs === 'number' &&
          Number.isFinite(summary.firstVisibleFrameMs)
        ) {
          firstVisibleFrameMs = summary.firstVisibleFrameMs;
        }
        if (
          blackLoadingMs === null &&
          typeof summary.blackLoadingMs === 'number' &&
          Number.isFinite(summary.blackLoadingMs)
        ) {
          blackLoadingMs = summary.blackLoadingMs;
        }
      }
    }
    return { gpuAdapter, firstVisibleFrameMs, blackLoadingMs };
  }

  function resolveFastBootTimings() {
    actions.syncFastBootMilestonesFromTracer();
    return {
      bootToStartScreenMs: state.fastBootMilestones.START_SCREEN,
      bootToIntroVideoMs: state.fastBootMilestones.INTRO_VIDEO,
      bootToMainMenuMs: state.fastBootMilestones.MAIN_MENU,
      bootToInGameMs: state.fastBootMilestones.IN_GAME,
    };
  }

  function resolvePerfTelemetrySnapshot(preReadPerfSnap) {
    const perfTelemetry = state.perfTelemetry;
    let fps30ComplianceRate = perfTelemetry.fps30ComplianceRate;
    let dominantBottleneck = perfTelemetry.dominantBottleneck;
    let targetFps = DEFAULT_TARGET_FPS;
    let budgetMs = DEFAULT_FRAME_BUDGET_MS;

    const snap = preReadPerfSnap !== undefined ? preReadPerfSnap : readPerfSnapshotSafe();
    if (snap) {
      if (
        typeof snap.targetFps === 'number' &&
        Number.isFinite(snap.targetFps) &&
        snap.targetFps > 0
      ) {
        targetFps = snap.targetFps;
      }
      if (
        typeof snap.budgetMs === 'number' &&
        Number.isFinite(snap.budgetMs) &&
        snap.budgetMs > 0
      ) {
        budgetMs = snap.budgetMs;
      }
      const within = sanitizeNonNegativeFiniteNumber(snap.framesWithin30FpsBudget) ?? 0;
      const over = sanitizeNonNegativeFiniteNumber(snap.framesOver30FpsBudget) ?? 0;
      if (within + over > 0) {
        if (fps30ComplianceRate === null) {
          fps30ComplianceRate = sanitizeUnitInterval(snap.fps30ComplianceRate);
        }
        if (dominantBottleneck === null) {
          dominantBottleneck = normalizeDominantBottleneck(snap.dominantBottleneck);
        }
      }
    }

    let jsHeapUsedMb = perfTelemetry.jsHeapUsedMb;
    let jsHeapTotalMb = perfTelemetry.jsHeapTotalMb;
    if (jsHeapUsedMb === null || jsHeapTotalMb === null) {
      const sampled = sampleJsHeapMemory();
      if (sampled) {
        if (jsHeapUsedMb === null && sampled.jsHeapUsedMb !== null) {
          jsHeapUsedMb = sampled.jsHeapUsedMb;
        }
        if (jsHeapTotalMb === null && sampled.jsHeapTotalMb !== null) {
          jsHeapTotalMb = sampled.jsHeapTotalMb;
        }
      }
    }

    return Object.freeze({
      targetFps,
      budgetMs,
      fps30ComplianceRate,
      dominantBottleneck,
      frameJitterMs: perfTelemetry.frameJitterMs,
      jsHeapUsedMb,
      jsHeapTotalMb,
      vramBudgetUtilization: perfTelemetry.vramBudgetUtilization,
      bindGroupHitRate: perfTelemetry.bindGroupHitRate,
      mailboxLanes: perfTelemetry.mailboxLanes,
    });
  }

  function resolveAudioRingSnapshot() {
    const audioRingTelemetry = state.audioRingTelemetry;
    let attached = Boolean(audioRingTelemetry.audioRingAttached);
    let attempts = toSafeNonNegativeInt(audioRingTelemetry.audioRingAttachAttempts, 0);
    let lastReason = audioRingTelemetry.audioRingLastReason;
    const audioRingController = actions.getAudioRingController();
    if (audioRingController && typeof audioRingController.getTelemetry === 'function') {
      try {
        const ctrlTel = audioRingController.getTelemetry();
        if (ctrlTel && typeof ctrlTel === 'object') {
          if (ctrlTel.audioRingAttached === true) {
            attached = true;
          }
          const explicitAttempts = toNonNegativeInt(ctrlTel.audioRingAttachAttempts, null);
          if (explicitAttempts !== null) {
            attempts = Math.max(attempts, explicitAttempts);
          } else {
            const retries = toNonNegativeInt(ctrlTel.audioRingRetryCount, null);
            if (retries !== null) {
              const inferred =
                ctrlTel.audioRingAttached === true || ctrlTel.audioRingLastReason !== null
                  ? retries + 1
                  : retries;
              attempts = Math.max(attempts, inferred);
            }
          }
          if (lastReason === null && typeof ctrlTel.audioRingLastReason === 'string') {
            lastReason = sanitizeDiagnosticText(ctrlTel.audioRingLastReason, 64) || null;
          }
        }
      } catch {
        // Ignore audioRingController telemetry errors.
      }
    }
    return Object.freeze({
      audioRingAttached: attached,
      audioRingAttachAttempts: attempts,
      audioRingLastReason: lastReason,
    });
  }

  function getPhaseTelemetry() {
    const session = state.session;
    let raw = null;
    if (session && typeof session.getPhaseTelemetry === 'function') {
      try {
        raw = session.getPhaseTelemetry();
      } catch {
        raw = null;
      }
    }
    let sessionStats = null;
    if (!raw && session && typeof session.getStats === 'function') {
      try {
        sessionStats = session.getStats();
      } catch {
        sessionStats = null;
      }
    }
    let rawDurations =
      (raw && raw.phaseDurationsMs && typeof raw.phaseDurationsMs === 'object'
        ? raw.phaseDurationsMs
        : null) ||
      (sessionStats &&
      sessionStats.phaseDurationsMs &&
      typeof sessionStats.phaseDurationsMs === 'object'
        ? sessionStats.phaseDurationsMs
        : null);
    if (!rawDurations && session && typeof session.getPhaseDurations === 'function') {
      try {
        rawDurations = session.getPhaseDurations();
      } catch {
        rawDurations = null;
      }
    }

    const sanitizedDurations = {};
    for (let i = 0; i < CANONICAL_SESSION_PHASES.length; i += 1) {
      const phaseKey = CANONICAL_SESSION_PHASES[i];
      const val = rawDurations ? sanitizeNonNegativeFiniteNumber(rawDurations[phaseKey]) : null;
      sanitizedDurations[phaseKey] = val !== null ? val : 0;
    }

    let currentPhase = null;
    const rawCurrentPhase =
      (raw && typeof raw.currentPhase === 'string' ? raw.currentPhase : null) ??
      (sessionStats && typeof sessionStats.currentPhase === 'string'
        ? sessionStats.currentPhase
        : null) ??
      (session && typeof session.getCurrentPhase === 'function'
        ? (() => {
            try {
              return session.getCurrentPhase();
            } catch {
              return null;
            }
          })()
        : null);
    if (typeof rawCurrentPhase === 'string' && rawCurrentPhase.length > 0) {
      if (CANONICAL_SESSION_PHASE_SET.has(rawCurrentPhase)) {
        currentPhase = rawCurrentPhase;
      } else {
        const trimmed = rawCurrentPhase.trim();
        if (trimmed.length > 0) {
          currentPhase = sanitizeDiagnosticText(trimmed, 64) || null;
        }
      }
    }

    const phaseTransitionCount = toSafeNonNegativeInt(
      (raw && raw.phaseTransitionCount) ?? (sessionStats && sessionStats.phaseTransitionCount),
      0
    );
    const reclaimRuns = toSafeNonNegativeInt(
      (raw && raw.reclaimRuns) ??
        (sessionStats && sessionStats.reclaimRuns) ??
        state.fallbackReclaimRuns,
      0
    );
    const reclaimFailures = toSafeNonNegativeInt(
      (raw && raw.reclaimFailures) ??
        (sessionStats && sessionStats.reclaimFailures) ??
        state.fallbackReclaimFailures,
      0
    );
    const rawLastReason =
      (raw && raw.lastReclaimReason) ??
      (sessionStats && sessionStats.lastReclaimReason) ??
      state.fallbackLastReclaimReason;
    const lastReclaimReason =
      typeof rawLastReason === 'string' && rawLastReason.trim().length > 0
        ? sanitizeDiagnosticText(rawLastReason.trim(), 128)
        : null;
    const lastReclaimAtMs = sanitizeNonNegativeFiniteNumber(
      (raw && raw.lastReclaimAtMs) ??
        (sessionStats && sessionStats.lastReclaimAtMs) ??
        state.fallbackLastReclaimAtMs
    );

    return Object.freeze({
      currentPhase,
      phaseDurationsMs: Object.freeze(sanitizedDurations),
      phaseTransitionCount,
      reclaimRuns,
      reclaimFailures,
      lastReclaimReason,
      lastReclaimAtMs,
    });
  }

  function resolvePreloadTelemetrySnapshot() {
    const bootOrchestrator = state.bootOrchestrator;
    let orchStats = null;
    if (bootOrchestrator) {
      try {
        if (typeof bootOrchestrator.getStats === 'function') {
          orchStats = bootOrchestrator.getStats();
        } else if (typeof bootOrchestrator.getTimingStats === 'function') {
          orchStats = bootOrchestrator.getTimingStats();
        } else if (typeof bootOrchestrator.getPreloadStats === 'function') {
          orchStats = { preloadStats: bootOrchestrator.getPreloadStats() };
        }
      } catch {
        orchStats = null;
      }
    }
    let preloaderStats = null;
    if (pgimPreloader && typeof pgimPreloader.getStats === 'function') {
      try {
        preloaderStats = pgimPreloader.getStats();
      } catch {
        preloaderStats = null;
      }
    }
    if (!orchStats && !preloaderStats) {
      return null;
    }
    const pStats =
      orchStats && orchStats.preloadStats && typeof orchStats.preloadStats === 'object'
        ? orchStats.preloadStats
        : {};
    const stageDurations = sanitizeStageDurationsMap(orchStats && orchStats.stageDurationsMs);
    return Object.freeze({
      parallelPreload:
        orchStats && typeof orchStats.parallelPreload === 'boolean'
          ? orchStats.parallelPreload
          : orchStats && typeof orchStats.parallelPreloadEnabled === 'boolean'
            ? orchStats.parallelPreloadEnabled
            : Boolean(pStats.parallelEnabled),
      preloadConcurrency: toSafeNonNegativeInt(
        (orchStats && orchStats.preloadConcurrency) ?? pStats.concurrencyLimit,
        0
      ),
      serialEstimateMs:
        sanitizeNonNegativeFiniteNumber(
          (orchStats && orchStats.serialEstimateMs) ?? pStats.serialEstimateMs
        ) ?? 0,
      parallelWallMs:
        sanitizeNonNegativeFiniteNumber(
          (orchStats && orchStats.parallelWallMs) ?? pStats.parallelWallMs
        ) ?? 0,
      overlapSavedMs:
        sanitizeNonNegativeFiniteNumber(
          (orchStats && orchStats.overlapSavedMs) ??
            (orchStats && orchStats.parallelPreloadSavedMs) ??
            pStats.overlapSavedMs
        ) ?? 0,
      parallelStagesCount: toSafeNonNegativeInt(
        (orchStats && orchStats.parallelStagesCount) ?? pStats.parallelStagesCount,
        0
      ),
      totalBootMs: sanitizeNonNegativeFiniteNumber(orchStats && orchStats.totalBootMs) ?? 0,
      stageDurationsMs: stageDurations,
      opfsHits: toSafeNonNegativeInt(preloaderStats && preloaderStats.opfsHits, 0),
      opfsMisses: toSafeNonNegativeInt(preloaderStats && preloaderStats.opfsMisses, 0),
      opfsWrites: toSafeNonNegativeInt(preloaderStats && preloaderStats.opfsWrites, 0),
      opfsInvalidations: toSafeNonNegativeInt(preloaderStats && preloaderStats.opfsInvalidations, 0),
      bytesFromOpfs: toSafeNonNegativeInt(preloaderStats && preloaderStats.bytesFromOpfs, 0),
      bytesFromNetwork: toSafeNonNegativeInt(preloaderStats && preloaderStats.bytesFromNetwork, 0),
      bytesLoaded: toSafeNonNegativeInt(preloaderStats && preloaderStats.bytesLoaded, 0),
      totalBytes: toSafeNonNegativeInt(preloaderStats && preloaderStats.totalBytes, 0),
      throughputMBps:
        sanitizeNonNegativeFiniteNumber(preloaderStats && preloaderStats.throughputMBps) ?? 0,
    });
  }

  function resolveSplashTelemetrySnapshot() {
    if (!splashOverlay || typeof splashOverlay !== 'object') {
      return null;
    }
    let raw = null;
    try {
      if (typeof splashOverlay.getStats === 'function') {
        raw = splashOverlay.getStats();
      } else if (typeof splashOverlay.getState === 'function') {
        raw = splashOverlay.getState();
      }
    } catch {
      raw = null;
    }
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const stageDurations = sanitizeStageDurationsMap(raw.stageDurationsMs);
    return Object.freeze({
      phase:
        typeof raw.phase === 'string' && raw.phase.length > 0
          ? sanitizeDiagnosticText(raw.phase, 64)
          : null,
      stage:
        typeof raw.stage === 'string' && raw.stage.length > 0
          ? sanitizeDiagnosticText(raw.stage, 64)
          : null,
      progressPct: toSafeNonNegativeInt(raw.progressPct, 0),
      fadeOutMs:
        sanitizeNonNegativeFiniteNumber(raw.fadeOutMs) ?? resolvedSplashFadeOutMs,
      fadeOutCompleted: Boolean(raw.fadeOutCompleted),
      visible: Boolean(raw.visible),
      dismissed: Boolean(raw.dismissed),
      totalSplashMs: sanitizeNonNegativeFiniteNumber(raw.totalSplashMs) ?? 0,
      stageDurationsMs: stageDurations,
    });
  }

  function buildCrashReporterGpuTelemetryPayload(precomputed = null) {
    const gpuTelemetry = state.gpuTelemetry;
    const perfSnap =
      precomputed && precomputed.perfSnap !== undefined
        ? precomputed.perfSnap
        : readPerfSnapshotSafe();
    const framesPresented =
      precomputed && precomputed.framesPresented !== undefined
        ? precomputed.framesPresented
        : resolveFramesPresented(perfSnap);
    const effectivePresentCount = Math.max(gpuTelemetry.presentCount, framesPresented);
    const { gpuAdapter, firstVisibleFrameMs, blackLoadingMs } =
      precomputed && precomputed.visibleTiming !== undefined
        ? precomputed.visibleTiming
        : resolveTracerVisibleTiming(precomputed ? precomputed.tracerSummary : undefined);

    const latestPanelFrameStats = state.latestPanelFrameStats;
    const totalDrawCalls =
      (latestPanelFrameStats && toNonNegativeInt(latestPanelFrameStats.drawCalls, null)) ??
      (perfSnap && perfSnap.gpu ? toNonNegativeInt(perfSnap.gpu.totalDrawCalls, null) : null) ??
      gpuTelemetry.realPackDrawCount + gpuTelemetry.fallbackDrawCount;
    const totalPackets =
      (latestPanelFrameStats &&
        toNonNegativeInt(
          latestPanelFrameStats.packetsProcessed ?? latestPanelFrameStats.packetCount,
          null
        )) ??
      (perfSnap && perfSnap.gpu ? toNonNegativeInt(perfSnap.gpu.totalGpuPackets, null) : null);
    const totalComputeDispatches =
      (latestPanelFrameStats && toNonNegativeInt(latestPanelFrameStats.computeDispatches, null)) ??
      (perfSnap && perfSnap.gpu
        ? toNonNegativeInt(perfSnap.gpu.totalComputeDispatches, null)
        : null);

    const swapchainProbeSnap = resolveSwapchainProbeSnapshot(gpuTelemetry);
    const {
      pipelineDiagnostics: resolvedPipelineDiag,
      layoutOverLimit: resolvedLayoutOverLimit,
      shaderModuleLru: resolvedShaderModuleLru,
      memory_timeline: resolvedMemoryTimeline,
    } = resolvePipelineDiagnosticsBundle();

    const payload = {
      backend: 'webgpu',
      framesPresented: effectivePresentCount,
      presentCount: effectivePresentCount,
      splashFramesPresented: state.splashFramesPresented,
      realPackDrawCount: toSafeNonNegativeInt(gpuTelemetry.realPackDrawCount, 0),
      fallbackDrawCount: toSafeNonNegativeInt(gpuTelemetry.fallbackDrawCount, 0),
      drawCalls: toSafeNonNegativeInt(totalDrawCalls, 0),
      unboundBindGroupCount: toSafeNonNegativeInt(gpuTelemetry.unboundBindGroupCount, 0),
      skippedDrawCount: toSafeNonNegativeInt(gpuTelemetry.skippedDrawCount, 0),
      validationErrorCount: toSafeNonNegativeInt(state.validationErrorCount, 0),
      lastValidationErrorCode: gpuTelemetry.lastValidationErrorCode,
      lastValidationErrorMessage: gpuTelemetry.lastValidationErrorMessage,
      gpuAdapter,
      hasVisibleContent: Boolean(gpuTelemetry.hasVisibleContent),
      firstVisibleFrameMs,
      blackLoadingMs,
      swapchainProbeCount: swapchainProbeSnap.count,
      swapchainProbeInFlight: swapchainProbeSnap.inFlight,
      swapchainProbeSupported: swapchainProbeSnap.supported,
      swapchainProbeErrorCount: swapchainProbeSnap.errorCount,
      swapchainProbeTimeoutCount: swapchainProbeSnap.timeoutCount,
      lastSampledMaxLuma: swapchainProbeSnap.lastSampledMaxLuma,
      suppressedBlackFrames: swapchainProbeSnap.suppressedBlackFrames,
      swapchain_probe: swapchainProbeSnap,
      coalescedPresents: toSafeNonNegativeInt(gpuTelemetry.coalescedPresents, 0),
      oversizedWgslFallbacks: toSafeNonNegativeInt(gpuTelemetry.oversizedWgslFallbacks, 0),
      deviceLostCount: toSafeNonNegativeInt(gpuTelemetry.deviceLostCount, 0),
      deviceRecoveredCount: toSafeNonNegativeInt(gpuTelemetry.deviceRecoveredCount, 0),
      gpuStallWarnCount: toSafeNonNegativeInt(gpuTelemetry.gpuStallWarnCount, 0),
      rangedPackActive:
        typeof gpuTelemetry.rangedPackActive === 'boolean' ? gpuTelemetry.rangedPackActive : null,
      rangedShaderReady: toSafeNonNegativeInt(gpuTelemetry.rangedShaderReady, 0),
      rangedShaderFetches: toSafeNonNegativeInt(gpuTelemetry.rangedShaderFetches, 0),
      rangedShaderErrors: toSafeNonNegativeInt(gpuTelemetry.rangedShaderErrors, 0),
      asyncShaderPendingCount: toSafeNonNegativeInt(gpuTelemetry.asyncShaderPendingCount, 0),
      hasSubgroups:
        typeof gpuTelemetry.hasSubgroups === 'boolean' ? gpuTelemetry.hasSubgroups : null,
    };
    if (gpuTelemetry.subgroupMinSize !== null && gpuTelemetry.subgroupMinSize !== undefined) {
      payload.subgroupMinSize = gpuTelemetry.subgroupMinSize;
    }
    if (gpuTelemetry.subgroupMaxSize !== null && gpuTelemetry.subgroupMaxSize !== undefined) {
      payload.subgroupMaxSize = gpuTelemetry.subgroupMaxSize;
    }
    if (gpuTelemetry.gpuMemory && typeof gpuTelemetry.gpuMemory === 'object') {
      payload.gpuMemory = Object.isFrozen(gpuTelemetry.gpuMemory)
        ? gpuTelemetry.gpuMemory
        : Object.freeze({ ...gpuTelemetry.gpuMemory });
    }

    if (totalPackets !== null) {
      payload.packetsProcessed = totalPackets;
      payload.packetCount = totalPackets;
    }
    if (totalComputeDispatches !== null) {
      payload.computeDispatches = totalComputeDispatches;
    }
    if (perfSnap && perfSnap.frames && perfSnap.frames.totalFrames > 0) {
      if (typeof perfSnap.frames.fps === 'number' && Number.isFinite(perfSnap.frames.fps)) {
        payload.fps = perfSnap.frames.fps;
        payload.presentFpsAvg = perfSnap.frames.fps;
      }
      if (
        typeof perfSnap.frames.onePercentLowFps === 'number' &&
        Number.isFinite(perfSnap.frames.onePercentLowFps)
      ) {
        payload.onePercentLowFps = perfSnap.frames.onePercentLowFps;
      }
      if (
        typeof perfSnap.frames.p95FrameTimeMs === 'number' &&
        Number.isFinite(perfSnap.frames.p95FrameTimeMs)
      ) {
        payload.p95FrameMs = perfSnap.frames.p95FrameTimeMs;
      }
      if (
        typeof perfSnap.frames.p99FrameTimeMs === 'number' &&
        Number.isFinite(perfSnap.frames.p99FrameTimeMs)
      ) {
        payload.p99FrameMs = perfSnap.frames.p99FrameTimeMs;
      }
      if (
        typeof perfSnap.frames.maxFrameTimeMs === 'number' &&
        Number.isFinite(perfSnap.frames.maxFrameTimeMs)
      ) {
        payload.maxFrameMs = perfSnap.frames.maxFrameTimeMs;
      }
    }
    if (latestPanelFrameStats && typeof latestPanelFrameStats === 'object') {
      payload.frameStats = {
        ...latestPanelFrameStats,
        framesPresented: Math.max(
          effectivePresentCount,
          toSafeNonNegativeInt(latestPanelFrameStats.framesPresented, 0)
        ),
      };
    } else if (effectivePresentCount > 0) {
      payload.frameStats = {
        framesPresented: effectivePresentCount,
        droppedFrames: 0,
        drawCalls: toSafeNonNegativeInt(totalDrawCalls, 0),
        realPackDrawCount: toSafeNonNegativeInt(gpuTelemetry.realPackDrawCount, 0),
        fallbackDrawCount: toSafeNonNegativeInt(gpuTelemetry.fallbackDrawCount, 0),
      };
    }
    if (state.latestPanelFallbackStats && typeof state.latestPanelFallbackStats === 'object') {
      payload.fallbackStats = state.latestPanelFallbackStats;
    }
    if (Array.isArray(state.latestPanelMissingShaders)) {
      payload.missingShaders = state.latestPanelMissingShaders;
    }
    if (state.latestPanelRenderStateStats && typeof state.latestPanelRenderStateStats === 'object') {
      payload.renderStateStats = state.latestPanelRenderStateStats;
    }
    if (resolvedPipelineDiag) {
      payload.pipelineDiagnostics = resolvedPipelineDiag;
    }
    if (resolvedLayoutOverLimit) {
      payload.layoutOverLimit = resolvedLayoutOverLimit;
    }
    if (resolvedShaderModuleLru) {
      payload.shaderModuleLru = resolvedShaderModuleLru;
    }
    if (resolvedMemoryTimeline) {
      payload.memory_timeline = resolvedMemoryTimeline;
    }
    return payload;
  }

  function syncCrashReporterDiagnostics() {
    if (state.destroyed || !crashReporter || typeof crashReporter !== 'object') {
      return;
    }
    const gpuTelemetry = state.gpuTelemetry;
    const tracerSummary = readTracerSummarySafe();
    const perfSnap = readPerfSnapshotSafe();
    const visibleTiming = resolveTracerVisibleTiming(tracerSummary);
    const { gpuAdapter, firstVisibleFrameMs, blackLoadingMs } = visibleTiming;
    if (gpuAdapter !== null && typeof crashReporter.setGpuAdapter === 'function') {
      try {
        crashReporter.setGpuAdapter(gpuAdapter);
      } catch {
        // Telemetry errors must never disrupt boot or export.
      }
    }

    const currentBootMode = resolveCurrentBootMode();
    if (tracerSummary && typeof crashReporter.setBootSnapshot === 'function') {
      try {
        if (
          tracerSummary.milestonesReached > 0 ||
          tracerSummary.trapCount > 0 ||
          tracerSummary.gpuAdapter !== null ||
          tracerSummary.firstVisibleFrameMs !== null ||
          firstVisibleFrameMs !== null ||
          currentBootMode !== 'idle'
        ) {
          const bootSnapPayload = {
            ...tracerSummary,
            bootMode: currentBootMode,
          };
          if (gpuAdapter !== null && !tracerSummary.gpuAdapter) {
            bootSnapPayload.gpuAdapter = gpuAdapter;
          }
          if (firstVisibleFrameMs !== null && tracerSummary.firstVisibleFrameMs === null) {
            bootSnapPayload.firstVisibleFrameMs = firstVisibleFrameMs;
          }
          if (blackLoadingMs !== null && tracerSummary.blackLoadingMs === null) {
            bootSnapPayload.blackLoadingMs = blackLoadingMs;
          }
          crashReporter.setBootSnapshot(bootSnapPayload);
        }
      } catch {
        // Ignore BootTracer summary errors.
      }
    }

    const framesPresented = resolveFramesPresented(perfSnap);
    const effectivePresentCount = Math.max(gpuTelemetry.presentCount, framesPresented);
    const hasLiveGpuActivity =
      effectivePresentCount > 0 ||
      gpuAdapter !== null ||
      gpuTelemetry.hasVisibleContent ||
      firstVisibleFrameMs !== null ||
      blackLoadingMs !== null ||
      state.validationErrorCount > 0 ||
      gpuTelemetry.swapchainProbeCount > 0 ||
      gpuTelemetry.gpuMemory !== null ||
      gpuTelemetry.layoutOverLimit != null ||
      gpuTelemetry.shaderModuleLru != null ||
      gpuTelemetry.memory_timeline != null ||
      state.latestPanelFrameStats !== undefined ||
      state.latestPanelFallbackStats !== undefined ||
      state.latestPanelMissingShaders !== undefined ||
      state.latestPanelRenderStateStats !== undefined ||
      state.latestPanelPipelineDiagnostics !== undefined;
    if (hasLiveGpuActivity && typeof crashReporter.setGpuTelemetry === 'function') {
      try {
        crashReporter.setGpuTelemetry(
          buildCrashReporterGpuTelemetryPayload({
            tracerSummary,
            perfSnap,
            framesPresented,
            visibleTiming,
          })
        );
      } catch {
        // Ignore CrashReporter GPU telemetry errors.
      }
    }

    if (perfSnap && typeof crashReporter.setFrameBudget === 'function') {
      try {
        if (
          (perfSnap.frames && perfSnap.frames.totalFrames > 0) ||
          state.perfTelemetry.fps30ComplianceRate !== null
        ) {
          crashReporter.setFrameBudget(perfSnap);
        }
      } catch {
        // Ignore PerfMonitor snapshot errors.
      }
    }

    if (typeof crashReporter.setBootPhase === 'function') {
      try {
        const phaseTel = getPhaseTelemetry();
        if (phaseTel && phaseTel.currentPhase) {
          crashReporter.setBootPhase(phaseTel.currentPhase);
        }
      } catch {
        // Ignore session phase errors.
      }
    }

    if (
      (state.audioTelemetry.hasReceivedStats ||
        state.audioRingTelemetry.audioRingAttached ||
        state.audioRingTelemetry.audioRingAttachAttempts > 0) &&
      typeof crashReporter.setAudioTelemetry === 'function'
    ) {
      try {
        crashReporter.setAudioTelemetry({
          outputState: state.audioTelemetry.hasReceivedStats
            ? state.audioTelemetry.outputState
            : normalizeAudioOutputState(audioEngine && audioEngine.state),
          guestRingAttached: Boolean(state.audioRingTelemetry.audioRingAttached),
          guestFramesDrained: toSafeNonNegativeInt(state.audioTelemetry.framesDrained, 0),
          guestUnderruns: toSafeNonNegativeInt(state.audioTelemetry.underruns, 0),
          guestOverruns: toSafeNonNegativeInt(state.audioTelemetry.overruns, 0),
        });
      } catch {
        // Ignore audio telemetry sync errors.
      }
    }

    if (state.latestIoWorkerStats && typeof crashReporter.setIoWorkerStats === 'function') {
      try {
        crashReporter.setIoWorkerStats(state.latestIoWorkerStats);
      } catch {
        // Ignore IO worker stats sync errors.
      }
    }

    if (
      state.latestRuntimeDiagnostics &&
      typeof crashReporter.setRuntimeDiagnostics === 'function'
    ) {
      try {
        crashReporter.setRuntimeDiagnostics(state.latestRuntimeDiagnostics);
      } catch {
        // Ignore runtime diagnostics sync errors.
      }
    }
  }

  function getDiagnosticsSnapshot() {
    const gpuTelemetry = state.gpuTelemetry;
    const sessionState = resolveSessionStateText();
    const recentLen = state.recentValidationErrors.length;
    const recentArr = new Array(recentLen);
    for (let i = 0; i < recentLen; i += 1) {
      const entry = state.recentValidationErrors[i];
      recentArr[i] =
        entry && typeof entry === 'object' && Object.isFrozen(entry)
          ? entry
          : Object.freeze({ ...entry });
    }
    const recentCopy = Object.freeze(recentArr);
    const tracerSummary = readTracerSummarySafe();
    const perfSnap = readPerfSnapshotSafe();
    const { gpuAdapter, firstVisibleFrameMs, blackLoadingMs } =
      resolveTracerVisibleTiming(tracerSummary);
    const {
      bootToStartScreenMs,
      bootToIntroVideoMs,
      bootToMainMenuMs,
      bootToInGameMs,
    } = resolveFastBootTimings();
    const perf = resolvePerfTelemetrySnapshot(perfSnap);
    const audioRing = resolveAudioRingSnapshot();
    const phaseTelemetry = getPhaseTelemetry();
    const preloadTelemetry = resolvePreloadTelemetrySnapshot();
    const splashTelemetry = resolveSplashTelemetrySnapshot();
    const loadingAssets = actions.isSplashOverlayHolding();
    const gpuMemorySnap = gpuTelemetry.gpuMemory
      ? Object.isFrozen(gpuTelemetry.gpuMemory)
        ? gpuTelemetry.gpuMemory
        : Object.freeze({ ...gpuTelemetry.gpuMemory })
      : null;
    const swapchainProbeSnap = resolveSwapchainProbeSnapshot(gpuTelemetry);
    const {
      pipelineDiagnostics: resolvedPipelineDiag,
      layoutOverLimit: resolvedLayoutOverLimit,
      shaderModuleLru: resolvedShaderModuleLru,
      memory_timeline: resolvedMemoryTimeline,
    } = resolvePipelineDiagnosticsBundle();
    return Object.freeze({
      bootMode: resolveCurrentBootMode(),
      sessionState,
      sessionPhase: phaseTelemetry.currentPhase,
      phaseDurationsMs: phaseTelemetry.phaseDurationsMs,
      phaseTelemetry,
      reclaimRuns: phaseTelemetry.reclaimRuns,
      reclaimFailures: phaseTelemetry.reclaimFailures,
      milestone: resolveCurrentMilestone(tracerSummary),
      sideModuleCount: resolveSideModuleCount(),
      validationErrorCount: state.validationErrorCount,
      recentValidationErrors: recentCopy,
      framesPresented: resolveFramesPresented(perfSnap),
      splashFramesPresented: state.splashFramesPresented,
      gpuAdapter,
      hasVisibleContent: Boolean(gpuTelemetry.hasVisibleContent),
      firstVisibleFrameMs,
      blackLoadingMs,
      swapchainProbeCount: swapchainProbeSnap.count,
      swapchainProbeInFlight: swapchainProbeSnap.inFlight,
      swapchainProbeSupported: swapchainProbeSnap.supported,
      swapchainProbeErrorCount: swapchainProbeSnap.errorCount,
      swapchainProbeTimeoutCount: swapchainProbeSnap.timeoutCount,
      lastSampledMaxLuma: swapchainProbeSnap.lastSampledMaxLuma,
      suppressedBlackFrames: swapchainProbeSnap.suppressedBlackFrames,
      swapchain_probe: swapchainProbeSnap,
      coalescedPresents: toSafeNonNegativeInt(gpuTelemetry.coalescedPresents, 0),
      oversizedWgslFallbacks: toSafeNonNegativeInt(gpuTelemetry.oversizedWgslFallbacks, 0),
      deviceLostCount: toSafeNonNegativeInt(gpuTelemetry.deviceLostCount, 0),
      deviceRecoveredCount: toSafeNonNegativeInt(gpuTelemetry.deviceRecoveredCount, 0),
      gpuStallWarnCount: toSafeNonNegativeInt(gpuTelemetry.gpuStallWarnCount, 0),
      rangedPackActive:
        typeof gpuTelemetry.rangedPackActive === 'boolean' ? gpuTelemetry.rangedPackActive : null,
      hasSubgroups:
        typeof gpuTelemetry.hasSubgroups === 'boolean' ? gpuTelemetry.hasSubgroups : null,
      subgroupMinSize: gpuTelemetry.subgroupMinSize,
      subgroupMaxSize: gpuTelemetry.subgroupMaxSize,
      gpuMemory: gpuMemorySnap,
      renderStateStats:
        state.latestPanelRenderStateStats && typeof state.latestPanelRenderStateStats === 'object'
          ? state.latestPanelRenderStateStats
          : null,
      pipelineDiagnostics: resolvedPipelineDiag,
      layoutOverLimit: resolvedLayoutOverLimit,
      shaderModuleLru: resolvedShaderModuleLru,
      memory_timeline: resolvedMemoryTimeline,
      bootToStartScreenMs,
      bootToIntroVideoMs,
      bootToMainMenuMs,
      bootToInGameMs,
      audioRingAttached: audioRing.audioRingAttached,
      audioRingAttachAttempts: audioRing.audioRingAttachAttempts,
      fps30ComplianceRate: perf.fps30ComplianceRate,
      dominantBottleneck: perf.dominantBottleneck,
      frameJitterMs: perf.frameJitterMs,
      jsHeapUsedMb: perf.jsHeapUsedMb,
      jsHeapTotalMb: perf.jsHeapTotalMb,
      vramBudgetUtilization: perf.vramBudgetUtilization,
      bindGroupHitRate: perf.bindGroupHitRate,
      mailboxLanes: perf.mailboxLanes,
      mailboxAttached: state.latestIoWorkerStats
        ? Boolean(state.latestIoWorkerStats.mailboxAttached)
        : null,
      ioWorkerStats: state.latestIoWorkerStats,
      runtimeDiagnostics: state.latestRuntimeDiagnostics,
      fastBootPlan: state.latestFastBootPlan,
      preloadTelemetry,
      splashTelemetry,
      loadingAssets,
      holdUntilVisible: Boolean(resolvedHoldUntilVisible),
      dumpPipelines: Boolean(state.activeDumpConfig && state.activeDumpConfig.dumpPipelines),
      allowDumpWrites: Boolean(state.activeDumpConfig && state.activeDumpConfig.allowDumpWrites),
      inputScript: resolveDiagnosticInputScript(),
      destroyed: state.destroyed,
    });
  }

  function getBootTelemetry() {
    const gpuTelemetry = state.gpuTelemetry;
    const audioTelemetry = state.audioTelemetry;
    const loaderTelemetry = state.loaderTelemetry;
    const sessionState = resolveSessionStateText();
    const tracerSummary = readTracerSummarySafe();
    const perfSnap = readPerfSnapshotSafe();
    const effectivePresentCount = Math.max(
      gpuTelemetry.presentCount,
      resolveFramesPresented(perfSnap)
    );
    const effectiveAudioOutputState = audioTelemetry.hasReceivedStats
      ? audioTelemetry.outputState
      : normalizeAudioOutputState(audioEngine && audioEngine.state);
    const { gpuAdapter, firstVisibleFrameMs, blackLoadingMs } =
      resolveTracerVisibleTiming(tracerSummary);
    const {
      bootToStartScreenMs,
      bootToIntroVideoMs,
      bootToMainMenuMs,
      bootToInGameMs,
    } = resolveFastBootTimings();
    const perf = resolvePerfTelemetrySnapshot(perfSnap);
    const audioRing = resolveAudioRingSnapshot();
    const phaseTelemetry = getPhaseTelemetry();
    const preloadTelemetry = resolvePreloadTelemetrySnapshot();
    const splashTelemetry = resolveSplashTelemetrySnapshot();
    const loadingAssets = actions.isSplashOverlayHolding();
    const gpuMemorySnap = gpuTelemetry.gpuMemory
      ? Object.isFrozen(gpuTelemetry.gpuMemory)
        ? gpuTelemetry.gpuMemory
        : Object.freeze({ ...gpuTelemetry.gpuMemory })
      : null;
    const swapchainProbeSnap = resolveSwapchainProbeSnapshot(gpuTelemetry);
    const {
      pipelineDiagnostics: resolvedPipelineDiag,
      layoutOverLimit: resolvedLayoutOverLimit,
      shaderModuleLru: resolvedShaderModuleLru,
      memory_timeline: resolvedMemoryTimeline,
    } = resolvePipelineDiagnosticsBundle();

    const gpu = Object.freeze({
      realPackDrawCount: toSafeNonNegativeInt(gpuTelemetry.realPackDrawCount, 0),
      fallbackDrawCount: toSafeNonNegativeInt(gpuTelemetry.fallbackDrawCount, 0),
      presentCount: toSafeNonNegativeInt(effectivePresentCount, 0),
      unboundBindGroupCount: toSafeNonNegativeInt(gpuTelemetry.unboundBindGroupCount, 0),
      skippedDrawCount: toSafeNonNegativeInt(gpuTelemetry.skippedDrawCount, 0),
      validationErrorCount: toSafeNonNegativeInt(state.validationErrorCount, 0),
      lastValidationErrorCode: gpuTelemetry.lastValidationErrorCode,
      lastValidationErrorMessage: gpuTelemetry.lastValidationErrorMessage,
      gpuAdapter,
      hasVisibleContent: Boolean(gpuTelemetry.hasVisibleContent),
      firstVisibleFrameMs,
      blackLoadingMs,
      loadingAssets,
      swapchainProbeCount: swapchainProbeSnap.count,
      swapchainProbeInFlight: swapchainProbeSnap.inFlight,
      swapchainProbeSupported: swapchainProbeSnap.supported,
      swapchainProbeErrorCount: swapchainProbeSnap.errorCount,
      swapchainProbeTimeoutCount: swapchainProbeSnap.timeoutCount,
      lastSampledMaxLuma: swapchainProbeSnap.lastSampledMaxLuma,
      suppressedBlackFrames: swapchainProbeSnap.suppressedBlackFrames,
      swapchain_probe: swapchainProbeSnap,
      coalescedPresents: toSafeNonNegativeInt(gpuTelemetry.coalescedPresents, 0),
      oversizedWgslFallbacks: toSafeNonNegativeInt(gpuTelemetry.oversizedWgslFallbacks, 0),
      deviceLostCount: toSafeNonNegativeInt(gpuTelemetry.deviceLostCount, 0),
      deviceRecoveredCount: toSafeNonNegativeInt(gpuTelemetry.deviceRecoveredCount, 0),
      gpuStallWarnCount: toSafeNonNegativeInt(gpuTelemetry.gpuStallWarnCount, 0),
      rangedPackActive:
        typeof gpuTelemetry.rangedPackActive === 'boolean' ? gpuTelemetry.rangedPackActive : null,
      hasSubgroups:
        typeof gpuTelemetry.hasSubgroups === 'boolean' ? gpuTelemetry.hasSubgroups : null,
      subgroupMinSize: gpuTelemetry.subgroupMinSize,
      subgroupMaxSize: gpuTelemetry.subgroupMaxSize,
      gpuMemory: gpuMemorySnap,
      renderStateStats:
        state.latestPanelRenderStateStats && typeof state.latestPanelRenderStateStats === 'object'
          ? state.latestPanelRenderStateStats
          : null,
      pipelineDiagnostics: resolvedPipelineDiag,
      layoutOverLimit: resolvedLayoutOverLimit,
      shaderModuleLru: resolvedShaderModuleLru,
      memory_timeline: resolvedMemoryTimeline,
    });

    const audio = Object.freeze({
      outputState: effectiveAudioOutputState,
      framesDrained: toSafeNonNegativeInt(audioTelemetry.framesDrained, 0),
      underruns: toSafeNonNegativeInt(audioTelemetry.underruns, 0),
      overruns: toSafeNonNegativeInt(audioTelemetry.overruns, 0),
    });

    const loader = Object.freeze({
      indirectDispatch: loaderTelemetry.indirectDispatch,
      pthreadSpawnedCount: toSafeNonNegativeInt(loaderTelemetry.pthreadSpawnedCount, 0),
      pthreadActiveCount: toSafeNonNegativeInt(loaderTelemetry.pthreadActiveCount, 0),
      pthreadPeakCount: toSafeNonNegativeInt(loaderTelemetry.pthreadPeakCount, 0),
      pthreadLoadQueueDepth: toSafeNonNegativeInt(loaderTelemetry.pthreadLoadQueueDepth, 0),
      sideModuleCount: toSafeNonNegativeInt(resolveSideModuleCount(), 0),
      preferredShaderPackUrl: resolveSanitizedPreferredShaderPackUrl(),
    });

    const fastBootMilestonesSnap = Object.freeze({
      START_SCREEN: bootToStartScreenMs,
      INTRO_VIDEO: bootToIntroVideoMs,
      MAIN_MENU: bootToMainMenuMs,
      IN_GAME: bootToInGameMs,
    });

    const storage = Object.freeze({
      fastBootPlan: state.latestFastBootPlan,
      quotaEviction: state.latestQuotaEviction,
    });

    return Object.freeze({
      bootMode: resolveCurrentBootMode(),
      sessionState,
      sessionPhase: phaseTelemetry.currentPhase,
      phaseDurationsMs: phaseTelemetry.phaseDurationsMs,
      phaseTelemetry,
      reclaimRuns: phaseTelemetry.reclaimRuns,
      reclaimFailures: phaseTelemetry.reclaimFailures,
      milestone: resolveCurrentMilestone(tracerSummary),
      destroyed: Boolean(state.destroyed),
      dumpPipelines: Boolean(state.activeDumpConfig && state.activeDumpConfig.dumpPipelines),
      allowDumpWrites: Boolean(state.activeDumpConfig && state.activeDumpConfig.allowDumpWrites),
      inputScript: resolveDiagnosticInputScript(),
      holdUntilVisible: Boolean(resolvedHoldUntilVisible),
      gpuAdapter: gpu.gpuAdapter,
      hasVisibleContent: gpu.hasVisibleContent,
      firstVisibleFrameMs: gpu.firstVisibleFrameMs,
      blackLoadingMs: gpu.blackLoadingMs,
      swapchainProbeCount: gpu.swapchainProbeCount,
      swapchainProbeInFlight: gpu.swapchainProbeInFlight,
      swapchainProbeSupported: gpu.swapchainProbeSupported,
      swapchainProbeErrorCount: gpu.swapchainProbeErrorCount,
      swapchainProbeTimeoutCount: gpu.swapchainProbeTimeoutCount,
      lastSampledMaxLuma: gpu.lastSampledMaxLuma,
      suppressedBlackFrames: gpu.suppressedBlackFrames,
      swapchain_probe: gpu.swapchain_probe,
      coalescedPresents: gpu.coalescedPresents,
      oversizedWgslFallbacks: gpu.oversizedWgslFallbacks,
      deviceLostCount: gpu.deviceLostCount,
      deviceRecoveredCount: gpu.deviceRecoveredCount,
      gpuStallWarnCount: gpu.gpuStallWarnCount,
      rangedPackActive: gpu.rangedPackActive,
      hasSubgroups: gpu.hasSubgroups,
      subgroupMinSize: gpu.subgroupMinSize,
      subgroupMaxSize: gpu.subgroupMaxSize,
      gpuMemory: gpu.gpuMemory,
      layoutOverLimit: gpu.layoutOverLimit,
      shaderModuleLru: gpu.shaderModuleLru,
      memory_timeline: gpu.memory_timeline,
      bootToStartScreenMs,
      bootToIntroVideoMs,
      bootToMainMenuMs,
      bootToInGameMs,
      fastBootMilestones: fastBootMilestonesSnap,
      audioRingAttached: audioRing.audioRingAttached,
      audioRingAttachAttempts: audioRing.audioRingAttachAttempts,
      fps30ComplianceRate: perf.fps30ComplianceRate,
      dominantBottleneck: perf.dominantBottleneck,
      frameJitterMs: perf.frameJitterMs,
      jsHeapUsedMb: perf.jsHeapUsedMb,
      jsHeapTotalMb: perf.jsHeapTotalMb,
      vramBudgetUtilization: perf.vramBudgetUtilization,
      bindGroupHitRate: perf.bindGroupHitRate,
      mailboxLanes: perf.mailboxLanes,
      mailboxAttached: state.latestIoWorkerStats
        ? Boolean(state.latestIoWorkerStats.mailboxAttached)
        : null,
      ioWorkerStats: state.latestIoWorkerStats,
      runtimeDiagnostics: state.latestRuntimeDiagnostics,
      fastBootPlan: state.latestFastBootPlan,
      quotaEviction: state.latestQuotaEviction,
      preloadTelemetry,
      splashTelemetry,
      loadingAssets: gpu.loadingAssets,
      realPackDrawCount: gpu.realPackDrawCount,
      fallbackDrawCount: gpu.fallbackDrawCount,
      presentCount: gpu.presentCount,
      unboundBindGroupCount: gpu.unboundBindGroupCount,
      skippedDrawCount: gpu.skippedDrawCount,
      validationErrorCount: gpu.validationErrorCount,
      lastValidationErrorCode: gpu.lastValidationErrorCode,
      lastValidationErrorMessage: gpu.lastValidationErrorMessage,
      outputState: audio.outputState,
      framesDrained: audio.framesDrained,
      underruns: audio.underruns,
      overruns: audio.overruns,
      indirectDispatch: loader.indirectDispatch,
      pthreadSpawnedCount: loader.pthreadSpawnedCount,
      pthreadActiveCount: loader.pthreadActiveCount,
      pthreadPeakCount: loader.pthreadPeakCount,
      pthreadLoadQueueDepth: loader.pthreadLoadQueueDepth,
      sideModuleCount: loader.sideModuleCount,
      preferredShaderPackUrl: loader.preferredShaderPackUrl,
      gpu,
      audio,
      loader,
      perf,
      storage,
    });
  }

  const globalScope =
    options.globalScope !== undefined ? options.globalScope : windowObj;
  const diagnosticHook = Object.freeze({
    getDiagnosticsSnapshot,
  });
  const bootStateGetter = () => getBootTelemetry();
  const telemetryHook = Object.freeze(
    Object.assign(
      function getPlayGta6BootTelemetry() {
        return getBootTelemetry();
      },
      {
        getBootTelemetry,
        getSnapshot: getBootTelemetry,
      }
    )
  );
  const runtimeGlobalThis =
    typeof globalThis !== 'undefined' && globalThis && typeof globalThis === 'object'
      ? globalThis
      : null;
  let attachedGlobalHook = false;
  let attachedBootStateHook = false;
  let attachedGlobalScopeTelemetryHook = false;
  let attachedGlobalThisTelemetryHook = false;

  function attachGlobalDiagnosticHooks() {
    if (options.attachGlobalHook === false) {
      return;
    }
    if (globalScope && typeof globalScope === 'object') {
      try {
        globalScope.__playgta6 = diagnosticHook;
        attachedGlobalHook = true;
      } catch {
        // Ignore frozen or non-extensible global objects.
      }
      try {
        Object.defineProperty(globalScope, '__playgta6BootState', {
          configurable: true,
          enumerable: true,
          get: bootStateGetter,
        });
        attachedBootStateHook = true;
      } catch {
        // Ignore frozen or non-extensible global objects.
      }
      if (globalScope !== runtimeGlobalThis) {
        try {
          globalScope.__playgta6Telemetry = telemetryHook;
          attachedGlobalScopeTelemetryHook = true;
        } catch {
          // Ignore frozen or non-extensible global objects.
        }
      }
    }
    if (runtimeGlobalThis) {
      try {
        runtimeGlobalThis.__playgta6Telemetry = telemetryHook;
        attachedGlobalThisTelemetryHook = true;
      } catch {
        // Ignore frozen or non-extensible globalThis objects.
      }
    }
  }

  function detachGlobalDiagnosticHooks() {
    if (attachedGlobalHook && globalScope && typeof globalScope === 'object') {
      attachedGlobalHook = false;
      try {
        if (globalScope.__playgta6 === diagnosticHook) {
          delete globalScope.__playgta6;
        }
      } catch {
        // Ignore non-configurable global properties.
      }
    }

    if (attachedBootStateHook && globalScope && typeof globalScope === 'object') {
      attachedBootStateHook = false;
      try {
        const desc = Object.getOwnPropertyDescriptor(globalScope, '__playgta6BootState');
        if (desc && desc.get === bootStateGetter) {
          delete globalScope.__playgta6BootState;
        }
      } catch {
        // Ignore non-configurable global properties.
      }
    }

    if (attachedGlobalScopeTelemetryHook && globalScope && typeof globalScope === 'object') {
      attachedGlobalScopeTelemetryHook = false;
      try {
        if (globalScope.__playgta6Telemetry === telemetryHook) {
          delete globalScope.__playgta6Telemetry;
        }
      } catch {
        // Ignore non-configurable global properties.
      }
    }

    if (attachedGlobalThisTelemetryHook && runtimeGlobalThis) {
      attachedGlobalThisTelemetryHook = false;
      try {
        if (runtimeGlobalThis.__playgta6Telemetry === telemetryHook) {
          delete runtimeGlobalThis.__playgta6Telemetry;
        }
      } catch {
        // Ignore non-configurable globalThis properties.
      }
    }
  }

  return {
    readRawPerformanceMemory,
    sampleJsHeapMemory,
    buildCrashReporterGpuTelemetryPayload,
    syncCrashReporterDiagnostics,
    resolveCurrentBootMode,
    resolveCurrentMilestone,
    resolveSideModuleCount,
    resolveFramesPresented,
    resolveSessionStateText,
    resolveDiagnosticInputScript,
    resolveTracerVisibleTiming,
    resolveFastBootTimings,
    resolvePerfTelemetrySnapshot,
    resolveAudioRingSnapshot,
    getPhaseTelemetry,
    resolvePreloadTelemetrySnapshot,
    resolveSplashTelemetrySnapshot,
    getDiagnosticsSnapshot,
    getBootTelemetry,
    attachGlobalDiagnosticHooks,
    detachGlobalDiagnosticHooks,
  };
}
