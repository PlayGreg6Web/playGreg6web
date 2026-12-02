// GPU telemetry, validation-error deduplication, WebGPU adapter tracking,
// visible-frame signaling, GpuBootPanel updates, and BootTracer panel hooking
// extracted from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import {
  BYTES_PER_MIB,
  DEFAULT_MAX_VALIDATION_ERRORS,
  MAX_SYNTHETIC_FRAME_DELTA_STEPS,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  PANEL_PERF_TELEMETRY_KEYS,
  classifyGpuValidationErrorType,
  collectPlainSources,
  extractSanitizedGpuAdapter,
  invokeFirstHook,
  isEventTargetLike,
  pickFirstBooleanField,
  pickFirstDefinedField,
  sanitizeDiagnosticText,
  sanitizePositiveInt,
  sanitizeValidationErrorCode,
  toNonNegativeInt,
  toSafeNonNegativeInt,
} from './config_and_urls.js';

const MAX_VALIDATION_EVENT_DEDUPE_KEYS = 64;
const MAX_MEMORY_TIMELINE_HEAP_CACHE = 256;
const MAX_GPU_MEMORY_KEYS = 64;

const GPU_MEM_FLAT_KEYS = Object.freeze([
  'liveBufferBytes',
  'liveTextureBytes',
  'peakBufferBytes',
  'peakTextureBytes',
  'stagingPoolBytes',
  'totalLiveGpuBytes',
  'pendingDeferredDestroys',
  'pendingDeferredDestroyBytes',
  'deferredHighWaterFlushes',
]);

const DRAW_CALLS_FIELD_KEYS = Object.freeze(['drawCalls', 'totalDrawCalls', 'draws']);
const REAL_PACK_PERF_KEYS = Object.freeze([
  'realPackDrawCount',
  'real_pack_draw_count',
  'realPackDraws',
]);
const REAL_PACK_ALL_KEYS = Object.freeze([
  'realPackDrawCount',
  'real_pack_draw_count',
  'realPackDraws',
  'packDrawCount',
  'packDraws',
]);
const FALLBACK_DRAW_KEYS = Object.freeze(['fallbackDrawCount', 'fallbackDraws']);
const PACKETS_FIELD_KEYS = Object.freeze([
  'packetsProcessed',
  'packetCount',
  'totalGpuPackets',
  'gpuPackets',
  'packets',
]);
const COMPUTE_FIELD_KEYS = Object.freeze(['computeDispatches', 'totalComputeDispatches']);
const FRAMES_PRESENTED_PERF_KEYS = Object.freeze([
  'framesPresented',
  'presentCount',
  'frameCount',
  'frame',
]);
const PRESENT_COUNT_KEYS = Object.freeze([
  'presentCount',
  'presents',
  'framesPresented',
  'frameCount',
]);
const UNBOUND_BG_KEYS = Object.freeze([
  'unboundBindGroupCount',
  'unboundBindGroups',
  'missingBindGroupCount',
]);
const SKIPPED_DRAW_KEYS = Object.freeze(['skippedDrawCount', 'skippedDraws']);
const VALIDATION_COUNT_KEYS = Object.freeze(['validationErrorCount', 'validationErrors']);
const VALIDATION_CODE_KEYS = Object.freeze(['lastValidationErrorCode', 'validationErrorCode']);
const VALIDATION_MSG_KEYS = Object.freeze(['lastValidationErrorMessage', 'validationErrorMessage']);
const PROBE_COUNT_KEYS = Object.freeze(['swapchainProbeCount', 'swapchain_probe_count']);
const PROBE_IN_FLIGHT_KEYS = Object.freeze(['swapchainProbeInFlight', 'swapchain_probe_in_flight']);
const PROBE_SUPPORTED_KEYS = Object.freeze(['swapchainProbeSupported', 'swapchain_probe_supported']);
const PROBE_ERROR_COUNT_KEYS = Object.freeze([
  'swapchainProbeErrorCount',
  'swapchain_probe_error_count',
]);
const MAX_LUMA_KEYS = Object.freeze([
  'lastSampledMaxLuma',
  'last_sampled_max_luma',
  'maxLuma',
  'max_luma',
]);
const SUPPRESSED_BLACK_KEYS = Object.freeze(['suppressedBlackFrames', 'suppressed_black_frames']);
const PROBE_TIMEOUT_COUNT_KEYS = Object.freeze([
  'swapchainProbeTimeoutCount',
  'swapchain_probe_timeout_count',
]);
const COALESCED_PRESENTS_KEYS = Object.freeze(['coalescedPresents', 'coalesced_presents']);
const OVERSIZED_WGSL_KEYS = Object.freeze(['oversizedWgslFallbacks', 'oversized_wgsl_fallbacks']);
const DEVICE_LOST_KEYS = Object.freeze(['deviceLostCount', 'device_lost_count']);
const DEVICE_RECOVERED_KEYS = Object.freeze(['deviceRecoveredCount', 'device_recovered_count']);
const GPU_STALL_WARN_KEYS = Object.freeze(['gpuStallWarnCount', 'gpu_stall_warn_count']);
const RANGED_PACK_ACTIVE_KEYS = Object.freeze(['rangedPackActive', 'ranged_pack_active']);
const RANGED_SHADER_READY_KEYS = Object.freeze(['rangedShaderReady', 'ranged_shader_ready']);
const RANGED_SHADER_FETCHES_KEYS = Object.freeze(['rangedShaderFetches', 'ranged_shader_fetches']);
const RANGED_SHADER_ERRORS_KEYS = Object.freeze(['rangedShaderErrors', 'ranged_shader_errors']);
const ASYNC_SHADER_PENDING_KEYS = Object.freeze([
  'asyncShaderPendingCount',
  'async_shader_pending_count',
]);
const HAS_SUBGROUPS_KEYS = Object.freeze(['hasSubgroups', 'has_subgroups']);
const SUBGROUP_MIN_KEYS = Object.freeze(['subgroupMinSize', 'subgroup_min_size']);
const SUBGROUP_MAX_KEYS = Object.freeze(['subgroupMaxSize', 'subgroup_max_size']);
const GPU_ADAPTER_KEYS = Object.freeze([
  'gpuAdapter',
  'gpu_adapter',
  'adapterLabel',
  'adapter_label',
  'adapterInfo',
  'adapter_info',
  'adapter',
]);
const EXPLICIT_VISIBLE_KEYS = Object.freeze([
  'firstVisibleFrame',
  'first_visible_frame',
  'hasVisibleContent',
  'has_visible_content',
]);
const VISIBLE_PRESENTS_KEYS = Object.freeze(['visiblePresentsTotal', 'visible_presents_total']);
const BLACK_LOADING_MS_KEYS = Object.freeze(['blackLoadingMs', 'black_loading_ms']);
const FIRST_VISIBLE_MS_KEYS = Object.freeze(['firstVisibleFrameMs', 'first_visible_frame_ms']);

const SESSION_VALIDATION_HOOKS = Object.freeze([
  'onGpuValidationError',
  'recordGpuValidationError',
  'handleGpuValidationError',
  'handleWorkerMessage',
]);
const HUD_VALIDATION_HOOKS = Object.freeze([
  'onGpuValidationError',
  'recordGpuValidationError',
  'handleGpuValidationError',
  'reportValidationError',
]);
const PANEL_VALIDATION_HOOKS = Object.freeze([
  'onGpuValidationError',
  'recordGpuValidationError',
  'handleGpuValidationError',
]);
const HUD_ADAPTER_HOOKS = Object.freeze([
  'setGpuAdapter',
  'updateGpuAdapter',
  'recordGpuAdapter',
  'onGpuAdapter',
]);
const PANEL_ADAPTER_HOOKS = Object.freeze([
  'setGpuAdapter',
  'updateGpuAdapter',
  'recordGpuAdapter',
]);
const SESSION_SPLASH_HOOKS = Object.freeze([
  'onSplashFramePresented',
  'recordSplashFramePresented',
  'handleSplashFramePresented',
  'handleWorkerMessage',
]);
const HUD_SPLASH_HOOKS = Object.freeze([
  'onSplashFramePresented',
  'recordSplashFramePresented',
  'handleSplashFramePresented',
]);
const PANEL_SPLASH_HOOKS = Object.freeze([
  'onSplashFramePresented',
  'handleSplashFramePresented',
]);
const SESSION_GPU_STATS_HOOKS = Object.freeze([
  'updateGpuStats',
  'setGpuStats',
  'onGpuStats',
  'recordGpuStats',
]);
const HUD_GPU_STATS_HOOKS = Object.freeze([
  'updateGpuStats',
  'setGpuStats',
  'onGpuStats',
  'recordGpuStats',
  'updateStats',
]);
const PANEL_GPU_STATS_HOOKS = Object.freeze(['updateGpuStats', 'setGpuStats', 'onGpuStats']);

function isPlainCandidate(val) {
  return Boolean(val && typeof val === 'object' && !Array.isArray(val));
}

function pushUniquePlainSource(out, candidate) {
  if (candidate && typeof candidate === 'object' && !Array.isArray(candidate) && !out.includes(candidate)) {
    out.push(candidate);
  }
}

function collectGpuStatsSources(data) {
  if (!isPlainCandidate(data)) {
    return [];
  }
  const out = [data];
  pushUniquePlainSource(out, data.stats);
  pushUniquePlainSource(out, data.gpuStats);
  pushUniquePlainSource(out, data.drawStats);
  pushUniquePlainSource(out, data.frameStats);
  pushUniquePlainSource(out, data.swapchainStats);
  pushUniquePlainSource(out, data.swapchain);
  pushUniquePlainSource(out, data.deviceStats);
  if (data.stats && typeof data.stats === 'object') {
    pushUniquePlainSource(out, data.stats.deviceStats);
    pushUniquePlainSource(out, data.stats.shaderPackStats);
  }
  pushUniquePlainSource(out, data.shaderPackStats);
  pushUniquePlainSource(out, data.shaderStreaming);
  return out;
}

/**
 * Creates the GPU telemetry, validation error, visible-frame, and GpuBootPanel
 * controller for a `bootstrapPlayGta6App` instance.
 */
export function createGpuTelemetryController({
  options,
  hud,
  perfMonitor,
  crashReporter,
  sessionCrashAdapter,
  inputBridge,
  bootTracer,
  splashOverlay,
  gpuBootPanel,
  resolvedHoldUntilVisible,
  now,
  epochNow,
  resolveHudTargets,
  state,
  actions,
}) {
  let latestPanelBootSummary = null;
  const latestPanelPerfFields = Object.create(null);
  const bootTracerCleanupFns = [];

  const maxValidationErrors =
    Number.isInteger(options.maxValidationErrors) && options.maxValidationErrors >= 1
      ? options.maxValidationErrors
      : DEFAULT_MAX_VALIDATION_ERRORS;
  let validationErrorSeq = 0;
  const recentValidationEventKeys = new Set();
  const memoryTimelineHeapBySampleKey = new Map();

  let wasmPerfLastFrames = 0;
  let wasmPerfLastDrawCalls = 0;
  let wasmPerfLastPackets = 0;
  let wasmPerfLastComputeDispatches = 0;
  let wasmPerfLastFrameNowMs = null;
  const flatSourceScratch = [null];

  function resolveMainThreadJsHeapUsedBytes() {
    if (actions && typeof actions.sampleJsHeapMemory === 'function') {
      try {
        const sampled = actions.sampleJsHeapMemory();
        if (sampled && typeof sampled === 'object') {
          if (
            typeof sampled.jsHeapUsedBytes === 'number' &&
            Number.isFinite(sampled.jsHeapUsedBytes) &&
            sampled.jsHeapUsedBytes > 0
          ) {
            return Math.floor(sampled.jsHeapUsedBytes);
          }
          if (
            typeof sampled.jsHeapUsedMb === 'number' &&
            Number.isFinite(sampled.jsHeapUsedMb) &&
            sampled.jsHeapUsedMb > 0
          ) {
            return Math.round(sampled.jsHeapUsedMb * BYTES_PER_MIB);
          }
        }
      } catch {
        // Ignore performance.memory sampling errors in restricted environments.
      }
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
    try {
      if (
        typeof performance !== 'undefined' &&
        performance &&
        performance.memory &&
        typeof performance.memory.usedJSHeapSize === 'number' &&
        Number.isFinite(performance.memory.usedJSHeapSize) &&
        performance.memory.usedJSHeapSize > 0
      ) {
        return Math.floor(performance.memory.usedJSHeapSize);
      }
    } catch {
      // Non-Chromium / restricted performance.memory getter.
    }
    return 0;
  }

  function sampleNeedsJsHeapEnrichment(sample) {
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

  function resolveSampleJsHeapBytes(sample, currentHeapBytes) {
    if (!sample || typeof sample !== 'object') {
      return 0;
    }
    if (
      typeof sample.jsHeapUsedBytes === 'number' &&
      Number.isFinite(sample.jsHeapUsedBytes) &&
      sample.jsHeapUsedBytes > 0
    ) {
      return Math.floor(sample.jsHeapUsedBytes);
    }
    const key = `${toSafeNonNegativeInt(sample.frame, 0)}:${toSafeNonNegativeInt(sample.tMs, 0)}`;
    const cached = memoryTimelineHeapBySampleKey.get(key);
    if (cached !== undefined && cached > 0) {
      return cached;
    }
    if (currentHeapBytes > 0) {
      if (memoryTimelineHeapBySampleKey.size >= MAX_MEMORY_TIMELINE_HEAP_CACHE) {
        const oldest = memoryTimelineHeapBySampleKey.keys().next().value;
        if (oldest !== undefined) {
          memoryTimelineHeapBySampleKey.delete(oldest);
        }
      }
      memoryTimelineHeapBySampleKey.set(key, currentHeapBytes);
      return currentHeapBytes;
    }
    return 0;
  }

  function enrichMemoryTimelineWithJsHeap(rawTimeline) {
    if (!isPlainCandidate(rawTimeline)) {
      return rawTimeline;
    }
    let needsEnrichment =
      sampleNeedsJsHeapEnrichment(rawTimeline.latest) ||
      sampleNeedsJsHeapEnrichment(rawTimeline.peak);
    if (!needsEnrichment && Array.isArray(rawTimeline.samples)) {
      for (let i = 0; i < rawTimeline.samples.length; i += 1) {
        if (sampleNeedsJsHeapEnrichment(rawTimeline.samples[i])) {
          needsEnrichment = true;
          break;
        }
      }
    }
    if (!needsEnrichment && Array.isArray(rawTimeline.taggedSamples)) {
      for (let i = 0; i < rawTimeline.taggedSamples.length; i += 1) {
        if (sampleNeedsJsHeapEnrichment(rawTimeline.taggedSamples[i])) {
          needsEnrichment = true;
          break;
        }
      }
    }
    if (!needsEnrichment) {
      return rawTimeline;
    }

    const currentHeapBytes = resolveMainThreadJsHeapUsedBytes();
    if (currentHeapBytes <= 0 && memoryTimelineHeapBySampleKey.size === 0) {
      return rawTimeline;
    }

    let changed = false;
    let nextSamples = rawTimeline.samples;
    if (Array.isArray(rawTimeline.samples)) {
      const len = rawTimeline.samples.length;
      let copied = null;
      for (let i = 0; i < len; i += 1) {
        const s = rawTimeline.samples[i];
        if (sampleNeedsJsHeapEnrichment(s)) {
          const heapBytes = resolveSampleJsHeapBytes(s, currentHeapBytes);
          if (heapBytes > 0) {
            if (copied === null) {
              copied = rawTimeline.samples.slice();
            }
            copied[i] = { ...s, jsHeapUsedBytes: heapBytes };
            changed = true;
          }
        }
      }
      if (copied !== null) {
        nextSamples = copied;
      }
    }

    let nextTagged = rawTimeline.taggedSamples;
    if (Array.isArray(rawTimeline.taggedSamples)) {
      const len = rawTimeline.taggedSamples.length;
      let copied = null;
      for (let i = 0; i < len; i += 1) {
        const s = rawTimeline.taggedSamples[i];
        if (sampleNeedsJsHeapEnrichment(s)) {
          const heapBytes = resolveSampleJsHeapBytes(s, currentHeapBytes);
          if (heapBytes > 0) {
            if (copied === null) {
              copied = rawTimeline.taggedSamples.slice();
            }
            copied[i] = { ...s, jsHeapUsedBytes: heapBytes };
            changed = true;
          }
        }
      }
      if (copied !== null) {
        nextTagged = copied;
      }
    }

    let nextLatest = rawTimeline.latest;
    if (sampleNeedsJsHeapEnrichment(rawTimeline.latest)) {
      const heapBytes = resolveSampleJsHeapBytes(rawTimeline.latest, currentHeapBytes);
      if (heapBytes > 0) {
        nextLatest = { ...rawTimeline.latest, jsHeapUsedBytes: heapBytes };
        changed = true;
      }
    }

    let nextPeak = rawTimeline.peak;
    if (sampleNeedsJsHeapEnrichment(rawTimeline.peak)) {
      const heapBytes = resolveSampleJsHeapBytes(rawTimeline.peak, currentHeapBytes);
      if (heapBytes > 0) {
        nextPeak = { ...rawTimeline.peak, jsHeapUsedBytes: heapBytes };
        changed = true;
      }
    }
    if (nextPeak && typeof nextPeak === 'object' && Array.isArray(nextSamples)) {
      let bestPeak = nextPeak;
      const peakVram = toSafeNonNegativeInt(bestPeak.vramBytes, 0);
      let bestVram = peakVram;
      let bestHeap = toSafeNonNegativeInt(bestPeak.jsHeapUsedBytes, 0);
      for (let i = 0; i < nextSamples.length; i += 1) {
        const s = nextSamples[i];
        if (!s || typeof s !== 'object') continue;
        const sVram = toSafeNonNegativeInt(s.vramBytes, 0);
        const sHeap = toSafeNonNegativeInt(s.jsHeapUsedBytes, 0);
        if (sVram > bestVram || (sVram === bestVram && sHeap > bestHeap)) {
          bestPeak = s;
          bestVram = sVram;
          bestHeap = sHeap;
        }
      }
      if (bestPeak !== nextPeak) {
        nextPeak = { ...bestPeak };
        changed = true;
      }
    }

    if (!changed) {
      return rawTimeline;
    }

    const out = {
      ...rawTimeline,
      samples: nextSamples,
      latest: nextLatest,
      peak: nextPeak,
    };
    if (nextTagged !== undefined) {
      out.taggedSamples = nextTagged;
    }
    return out;
  }

  function safeUpdateGpuBootPanel(patch = {}) {
    if (state.destroyed) {
      return;
    }
    if (patch.bootSummary !== undefined) {
      latestPanelBootSummary = patch.bootSummary;
    }
    if (patch.frameStats !== undefined) {
      state.latestPanelFrameStats = patch.frameStats;
    }
    if (patch.fallbackStats !== undefined) {
      state.latestPanelFallbackStats = patch.fallbackStats;
    }
    if (patch.missingShaders !== undefined) {
      state.latestPanelMissingShaders = patch.missingShaders;
    }
    for (let i = 0; i < PANEL_PERF_TELEMETRY_KEYS.length; i += 1) {
      const key = PANEL_PERF_TELEMETRY_KEYS[i];
      if (patch[key] !== undefined) {
        latestPanelPerfFields[key] = patch[key];
      } else if (state.perfTelemetry[key] !== null) {
        latestPanelPerfFields[key] = state.perfTelemetry[key];
      }
    }

    if (!gpuBootPanel || typeof gpuBootPanel.update !== 'function') {
      return;
    }

    const payload = {};
    if (latestPanelBootSummary !== null && latestPanelBootSummary !== undefined) {
      payload.bootSummary = latestPanelBootSummary;
    } else if (bootTracer && typeof bootTracer.getSummary === 'function') {
      try {
        payload.bootSummary = bootTracer.getSummary();
      } catch {
        // Ignore tracer summary errors.
      }
    }
    if (state.latestPanelFrameStats !== undefined) {
      payload.frameStats = state.latestPanelFrameStats;
    }
    if (state.latestPanelFallbackStats !== undefined) {
      payload.fallbackStats = state.latestPanelFallbackStats;
    }
    if (state.latestPanelMissingShaders !== undefined) {
      payload.missingShaders = state.latestPanelMissingShaders;
    }
    for (let i = 0; i < PANEL_PERF_TELEMETRY_KEYS.length; i += 1) {
      const key = PANEL_PERF_TELEMETRY_KEYS[i];
      if (latestPanelPerfFields[key] !== undefined && latestPanelPerfFields[key] !== null) {
        payload[key] = latestPanelPerfFields[key];
      }
    }

    try {
      gpuBootPanel.update(payload);
    } catch {
      // Diagnostics panel errors must never interrupt boot or runtime.
    }
  }

  function resetWasmPerfTracking() {
    wasmPerfLastFrames = 0;
    wasmPerfLastDrawCalls = 0;
    wasmPerfLastPackets = 0;
    wasmPerfLastComputeDispatches = 0;
    wasmPerfLastFrameNowMs = null;
    flatSourceScratch[0] = null;
    memoryTimelineHeapBySampleKey.clear();
    state.wgpuFramesPresented = 0;
    state.gpuTelemetry.presentCount = 0;
    state.gpuTelemetry.gpuMemory = null;
    state.gpuTelemetry.layoutOverLimit = null;
    state.gpuTelemetry.shaderModuleLru = null;
    state.gpuTelemetry.memory_timeline = null;
    if (perfMonitor && typeof perfMonitor.reset === 'function') {
      try {
        perfMonitor.reset();
      } catch {
        // PerfMonitor reset errors must never block worker startup.
      }
    }
  }

  function recordRealWasmPerfUpdate(
    sourceData,
    { framesPresented = null, detailedFrameRecorded = false, precollectedSources = null } = {}
  ) {
    if (state.destroyed || !perfMonitor) {
      return false;
    }
    let sources;
    let usedFlatScratch = false;
    if (Array.isArray(precollectedSources)) {
      sources = precollectedSources;
    } else if (isPlainCandidate(sourceData)) {
      if (
        !isPlainCandidate(sourceData.frameStats) &&
        !isPlainCandidate(sourceData.stats) &&
        !isPlainCandidate(sourceData.gpuStats) &&
        !isPlainCandidate(sourceData.drawStats) &&
        !isPlainCandidate(sourceData.renderStateStats) &&
        !isPlainCandidate(sourceData.swapchainStats) &&
        !isPlainCandidate(sourceData.swapchain)
      ) {
        flatSourceScratch[0] = sourceData;
        sources = flatSourceScratch;
        usedFlatScratch = true;
      } else {
        sources = collectPlainSources([
          sourceData,
          sourceData.frameStats,
          sourceData.stats,
          sourceData.gpuStats,
          sourceData.drawStats,
          sourceData.renderStateStats,
          sourceData.swapchainStats,
          sourceData.swapchain,
        ]);
      }
    } else {
      sources = [];
    }

    const nowMs = now();

    // 1. Record monotonic GPU batch deltas before committing frames so drawCallsPerFrame stays accurate.
    const drawCallsField = pickFirstDefinedField(sources, DRAW_CALLS_FIELD_KEYS);
    let cumulativeDrawCalls = drawCallsField.found
      ? toNonNegativeInt(drawCallsField.value, null)
      : null;
    if (cumulativeDrawCalls === null) {
      const realPackField = pickFirstDefinedField(sources, REAL_PACK_PERF_KEYS);
      const fallbackField = pickFirstDefinedField(sources, FALLBACK_DRAW_KEYS);
      if (realPackField.found || fallbackField.found) {
        cumulativeDrawCalls =
          (realPackField.found ? toSafeNonNegativeInt(realPackField.value, 0) : 0) +
          (fallbackField.found ? toSafeNonNegativeInt(fallbackField.value, 0) : 0);
      }
    }

    const packetsField = pickFirstDefinedField(sources, PACKETS_FIELD_KEYS);
    const cumulativePackets = packetsField.found
      ? toNonNegativeInt(packetsField.value, null)
      : null;

    const computeField = pickFirstDefinedField(sources, COMPUTE_FIELD_KEYS);
    const cumulativeCompute = computeField.found
      ? toNonNegativeInt(computeField.value, null)
      : null;

    let deltaDraws = 0;
    if (cumulativeDrawCalls !== null && cumulativeDrawCalls > wasmPerfLastDrawCalls) {
      deltaDraws = cumulativeDrawCalls - wasmPerfLastDrawCalls;
      wasmPerfLastDrawCalls = cumulativeDrawCalls;
    }
    let deltaPackets = 0;
    if (cumulativePackets !== null && cumulativePackets > wasmPerfLastPackets) {
      deltaPackets = cumulativePackets - wasmPerfLastPackets;
      wasmPerfLastPackets = cumulativePackets;
    }
    let deltaCompute = 0;
    if (cumulativeCompute !== null && cumulativeCompute > wasmPerfLastComputeDispatches) {
      deltaCompute = cumulativeCompute - wasmPerfLastComputeDispatches;
      wasmPerfLastComputeDispatches = cumulativeCompute;
    }

    // 2. Resolve presented frame count before invoking perfMonitor callbacks (clearing flat scratch first).
    let resolvedFrames = toNonNegativeInt(framesPresented, null);
    if (resolvedFrames === null && sources.length > 0) {
      const framesField = pickFirstDefinedField(sources, FRAMES_PRESENTED_PERF_KEYS);
      if (framesField.found) {
        resolvedFrames = toNonNegativeInt(framesField.value, null);
      }
    }
    if (usedFlatScratch) {
      flatSourceScratch[0] = null;
    }

    let recorded = false;
    if (
      (deltaDraws > 0 || deltaPackets > 0 || deltaCompute > 0) &&
      typeof perfMonitor.recordGpuBatch === 'function'
    ) {
      try {
        perfMonitor.recordGpuBatch({
          packets: deltaPackets,
          drawCalls: deltaDraws,
          computeDispatches: deltaCompute,
          timestampMs: nowMs,
        });
        recorded = true;
      } catch {
        // PerfMonitor errors must never interrupt worker telemetry.
      }
    }

    if (resolvedFrames !== null && resolvedFrames > wasmPerfLastFrames) {
      const deltaFrames = resolvedFrames - wasmPerfLastFrames;
      wasmPerfLastFrames = resolvedFrames;
      if (!detailedFrameRecorded && typeof perfMonitor.recordFrame === 'function') {
        try {
          const steps = Math.min(deltaFrames, MAX_SYNTHETIC_FRAME_DELTA_STEPS);
          if (steps === 1) {
            perfMonitor.recordFrame(nowMs);
          } else if (
            wasmPerfLastFrameNowMs !== null &&
            Number.isFinite(nowMs) &&
            nowMs > wasmPerfLastFrameNowMs
          ) {
            const perFrameMs = (nowMs - wasmPerfLastFrameNowMs) / deltaFrames;
            if (typeof perfMonitor.recordFrameTimeMs === 'function') {
              for (let i = 0; i < steps; i += 1) {
                perfMonitor.recordFrameTimeMs(perFrameMs);
              }
            } else {
              for (let i = 1; i <= steps; i += 1) {
                perfMonitor.recordFrame(wasmPerfLastFrameNowMs + perFrameMs * i);
              }
            }
          } else {
            for (let i = 0; i < steps; i += 1) {
              perfMonitor.recordFrame(nowMs);
            }
          }
          recorded = true;
        } catch {
          // PerfMonitor errors must never interrupt worker telemetry.
        }
      }
      if (Number.isFinite(nowMs)) {
        wasmPerfLastFrameNowMs = nowMs;
      }
    }

    return recorded;
  }

  function recordValidationError(rawData, opts = {}) {
    if (state.destroyed) {
      return null;
    }
    const data = rawData && typeof rawData === 'object' ? rawData : { message: rawData };
    const inner =
      (data.record && typeof data.record === 'object' ? data.record : null) ||
      (data.error && typeof data.error === 'object' ? data.error : null);

    const rawType =
      data.errorType ??
      data.kind ??
      (inner && (inner.errorType ?? inner.type ?? inner.name)) ??
      (typeof data.name === 'string' ? data.name : null);
    const errorType = classifyGpuValidationErrorType(rawType, 'validation');

    const rawMessage =
      data.message !== undefined && data.message !== null
        ? data.message
        : inner && inner.message !== undefined && inner.message !== null
          ? inner.message
          : typeof data.error === 'string'
            ? data.error
            : '';
    const message = sanitizeDiagnosticText(rawMessage, MAX_VALIDATION_ERROR_MESSAGE_LENGTH);

    const rawCode =
      data.code ??
      data.errorCode ??
      (inner && (inner.code ?? inner.errorCode)) ??
      null;
    const errorCode = sanitizeValidationErrorCode(rawCode, errorType);

    const rawSeq = data.workerSeq ?? data.seq ?? (inner ? inner.workerSeq ?? inner.seq : null);
    const parsedSeq = toNonNegativeInt(rawSeq, null);
    const rawTs = data.timestampMs ?? data.timestamp ?? (inner ? inner.timestampMs : null);
    const hasExplicitTs = typeof rawTs === 'number' && Number.isFinite(rawTs);
    const timestampMs = hasExplicitTs ? rawTs : epochNow();

    const rawSource =
      opts.source ?? data.source ?? (inner ? inner.source : null) ?? 'wgpu_worker';
    const source = sanitizeDiagnosticText(rawSource, 64) || 'wgpu_worker';

    // Deduplicate identical worker+loader / dual-channel validation error deliveries.
    const dedupeKey =
      parsedSeq !== null && parsedSeq > 0
        ? `seq:${source}:${parsedSeq}:${hasExplicitTs ? timestampMs : ''}:${errorType}:${message}`
        : hasExplicitTs && message.length > 0
          ? `msg:${source}:${timestampMs}:${errorType}:${message}`
          : null;
    if (dedupeKey !== null && recentValidationEventKeys.has(dedupeKey)) {
      return state.recentValidationErrors.length > 0
        ? state.recentValidationErrors[state.recentValidationErrors.length - 1]
        : null;
    }
    if (dedupeKey !== null) {
      recentValidationEventKeys.add(dedupeKey);
      if (recentValidationEventKeys.size > MAX_VALIDATION_EVENT_DEDUPE_KEYS) {
        const oldest = recentValidationEventKeys.values().next().value;
        if (oldest !== undefined) {
          recentValidationEventKeys.delete(oldest);
        }
      }
    }

    validationErrorSeq =
      parsedSeq !== null && parsedSeq > validationErrorSeq ? parsedSeq : validationErrorSeq + 1;
    const rawTotalCount = data.totalCount ?? (inner ? inner.totalCount : null);
    const parsedTotalCount = toNonNegativeInt(rawTotalCount, null);
    state.validationErrorCount =
      parsedTotalCount !== null
        ? Math.max(state.validationErrorCount, parsedTotalCount)
        : state.validationErrorCount + 1;
    state.gpuTelemetry.lastValidationErrorCode = errorCode;
    state.gpuTelemetry.lastValidationErrorMessage = message || null;

    const recordObj = {
      seq: validationErrorSeq,
      errorType,
      message,
      timestampMs,
      source,
    };
    if (parsedSeq !== null && parsedSeq > 0) {
      recordObj.workerSeq = parsedSeq;
    }
    const record = Object.freeze(recordObj);

    state.recentValidationErrors.push(record);
    while (state.recentValidationErrors.length > maxValidationErrors) {
      state.recentValidationErrors.shift();
    }

    const eventObj = {
      type: 'gpu-validation-error',
      seq: record.seq,
      errorType: record.errorType,
      message: record.message,
      timestampMs: record.timestampMs,
      source: record.source,
      validationErrorCount: state.validationErrorCount,
    };
    if (record.workerSeq !== undefined) {
      eventObj.workerSeq = record.workerSeq;
    }
    const eventPayload = Object.freeze(eventObj);

    const session = state.session;
    let sessionHandledViaRecordMethod = false;
    if (session) {
      for (let i = 0; i < SESSION_VALIDATION_HOOKS.length; i += 1) {
        const name = SESSION_VALIDATION_HOOKS[i];
        const fn = session[name];
        if (typeof fn === 'function') {
          if (name === 'recordGpuValidationError') {
            sessionHandledViaRecordMethod = true;
          }
          try {
            fn.call(session, eventPayload);
          } catch {
            // Optional observer hooks must never disrupt bootstrap or runtime execution.
          }
          break;
        }
      }
    }

    const sessionRecordedCrash = Boolean(
      sessionHandledViaRecordMethod &&
        session &&
        (session._crashReporter === crashReporter || session._crashReporter === sessionCrashAdapter)
    );
    if (opts.skipCrashReporter !== true && !sessionRecordedCrash) {
      const errorName =
        errorType === 'out-of-memory'
          ? 'GPUOutOfMemoryError'
          : errorType === 'internal'
            ? 'GPUInternalError'
            : 'GPUValidationError';
      crashReporter.recordError(
        'webgpu_validation',
        { name: errorName, message },
        { source, errorType, seq: record.seq, timestampMs }
      );
    }

    const sessionNotifiedHud = Boolean(
      sessionHandledViaRecordMethod &&
        session &&
        hud &&
        session._hud === hud &&
        (typeof hud.recordValidationError === 'function' ||
          typeof hud.onValidationError === 'function' ||
          typeof hud.updateGpuValidation === 'function')
    );

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      if (sessionNotifiedHud && target === hud) {
        continue;
      }
      const handled = invokeFirstHook(target, HUD_VALIDATION_HOOKS, eventPayload);
      if (
        !handled &&
        target === hud &&
        opts.skipHudLog !== true &&
        typeof target.appendLog === 'function'
      ) {
        try {
          target.appendLog(
            `[WebGPU ${record.errorType}] ${record.message || 'Validation error'}`,
            'error'
          );
        } catch {
          // Ignore HUD errors.
        }
      }
    }

    if (gpuBootPanel) {
      invokeFirstHook(gpuBootPanel, PANEL_VALIDATION_HOOKS, eventPayload);
    }

    return record;
  }

  function handleGpuValidationErrorMessage(data) {
    if (!data || typeof data !== 'object' || data.type !== 'gpu-validation-error') {
      return false;
    }
    recordValidationError(data, { source: data.source || 'wgpu_worker' });
    return true;
  }

  function isSplashOverlayHolding() {
    if (!splashOverlay || typeof splashOverlay !== 'object') {
      return false;
    }
    if (typeof splashOverlay.getState === 'function') {
      try {
        const overlayState = splashOverlay.getState();
        if (overlayState && typeof overlayState === 'object') {
          return Boolean(overlayState.holdingForVisibleFrame);
        }
      } catch {
        // Ignore overlay state errors.
      }
    }
    return Boolean(
      resolvedHoldUntilVisible && state.firstPresentNotified && !state.firstVisibleFrameNotified
    );
  }

  function recordGpuAdapter(rawAdapter) {
    if (state.destroyed) {
      return null;
    }
    const sanitized = extractSanitizedGpuAdapter(rawAdapter);
    if (!sanitized) {
      return null;
    }
    const changed = state.gpuTelemetry.gpuAdapter !== sanitized;
    state.gpuTelemetry.gpuAdapter = sanitized;

    if (changed) {
      if (crashReporter && typeof crashReporter.setGpuAdapter === 'function') {
        try {
          crashReporter.setGpuAdapter(sanitized);
        } catch {
          // Telemetry errors must never disrupt boot.
        }
      }
      if (bootTracer && typeof bootTracer.recordGpuAdapter === 'function') {
        try {
          bootTracer.recordGpuAdapter(sanitized);
        } catch {
          // Telemetry errors must never disrupt boot.
        }
      }

      const hudTargets = resolveHudTargets();
      for (let i = 0; i < hudTargets.length; i += 1) {
        const target = hudTargets[i];
        const handled = invokeFirstHook(target, HUD_ADAPTER_HOOKS, sanitized);
        if (!handled && target === hud && typeof target.updateMetrics === 'function') {
          try {
            target.updateMetrics({ gpuAdapter: sanitized });
          } catch {
            // Ignore HUD metrics errors.
          }
        }
      }

      if (gpuBootPanel) {
        invokeFirstHook(gpuBootPanel, PANEL_ADAPTER_HOOKS, sanitized);
        safeUpdateGpuBootPanel();
      }
    }

    return sanitized;
  }

  function ingestGpuAdapterFromPayload(data, precollectedSources = null) {
    if (!data || typeof data !== 'object') {
      return null;
    }
    let sources;
    if (Array.isArray(precollectedSources)) {
      sources = precollectedSources;
    } else {
      sources = collectPlainSources([
        data,
        data.stats,
        data.gpuStats,
        data.drawStats,
        data.frameStats,
        data.swapchainStats,
        data.swapchain,
        data.metrics,
      ]);
    }
    let adapterField = pickFirstDefinedField(sources, GPU_ADAPTER_KEYS);
    if ((!adapterField.found || adapterField.value === null) && Array.isArray(precollectedSources) && isPlainCandidate(data.metrics)) {
      flatSourceScratch[0] = data.metrics;
      adapterField = pickFirstDefinedField(flatSourceScratch, GPU_ADAPTER_KEYS);
      flatSourceScratch[0] = null;
    }
    if (!adapterField.found || adapterField.value === null) {
      return null;
    }
    return recordGpuAdapter(adapterField.value);
  }

  function detectVisibleFrameSignal(data, precollectedSources = null) {
    const sources = Array.isArray(precollectedSources)
      ? precollectedSources
      : collectPlainSources([
          data,
          data && data.stats,
          data && data.gpuStats,
          data && data.drawStats,
          data && data.frameStats,
          data && data.swapchainStats,
          data && data.swapchain,
        ]);
    // W349: check explicit boolean non-black pixel probe flags first (ignoring null/non-boolean
    // placeholders). When the worker explicitly reports `firstVisibleFrame === false` (or
    // `hasVisibleContent === false`), NEVER fall back to firing FIRST_VISIBLE_FRAME on
    // `realPackDrawCount > 0` or `hasNonClearDraw`.
    const explicitVisible = pickFirstBooleanField(sources, EXPLICIT_VISIBLE_KEYS);
    if (explicitVisible.found) {
      if (explicitVisible.value === false) {
        state.sawExplicitVisibleFrameGate = true;
        return {
          hasExplicitFlag: true,
          isVisible: false,
        };
      }
      return {
        hasExplicitFlag: true,
        isVisible: true,
      };
    }
    const visiblePresents = pickFirstDefinedField(sources, VISIBLE_PRESENTS_KEYS);
    if (visiblePresents.found) {
      const visibleCount = toSafeNonNegativeInt(visiblePresents.value, null);
      if (visibleCount !== null) {
        if (visibleCount > 0) {
          return {
            hasExplicitFlag: true,
            isVisible: true,
          };
        }
        state.sawExplicitVisibleFrameGate = true;
        return {
          hasExplicitFlag: true,
          isVisible: false,
        };
      }
    }
    // W349: once the worker has signaled active non-black pixel probing (`firstVisibleFrame: false`),
    // do not let subsequent partial telemetry payloads (without an explicit boolean flag) fall back
    // to `realPackDrawCount > 0` before an explicit `first-visible-frame` / `firstVisibleFrame: true`.
    if (state.sawExplicitVisibleFrameGate) {
      return {
        hasExplicitFlag: true,
        isVisible: false,
      };
    }
    const realPackField = pickFirstDefinedField(sources, REAL_PACK_ALL_KEYS);
    if (realPackField.found && toSafeNonNegativeInt(realPackField.value, 0) > 0) {
      return {
        hasExplicitFlag: false,
        isVisible: true,
      };
    }
    return {
      hasExplicitFlag: false,
      isVisible: false,
    };
  }

  function updateSplashLoadingAssetsProgress(extra = {}) {
    if (
      state.destroyed ||
      !splashOverlay ||
      typeof splashOverlay.setLoadingAssetsProgress !== 'function'
    ) {
      return false;
    }
    if (!isSplashOverlayHolding()) {
      return false;
    }
    const effectivePresentCount = Math.max(
      state.gpuTelemetry.presentCount,
      actions.resolveFramesPresented()
    );
    const payload = {
      presents:
        typeof extra.presents === 'number' && Number.isFinite(extra.presents) && extra.presents >= 0
          ? Math.floor(extra.presents)
          : effectivePresentCount,
      realPackDraws:
        typeof extra.realPackDraws === 'number' &&
        Number.isFinite(extra.realPackDraws) &&
        extra.realPackDraws >= 0
          ? Math.floor(extra.realPackDraws)
          : state.gpuTelemetry.realPackDrawCount,
    };
    if (typeof extra.message === 'string' && extra.message.trim().length > 0) {
      payload.message = extra.message.trim();
    }
    try {
      splashOverlay.setLoadingAssetsProgress(payload);
      return true;
    } catch {
      // Overlay errors must never interrupt telemetry.
      return false;
    }
  }

  function syncVisibleFrameFromTelemetry(
    data,
    { source = 'gpu-stats', deferObserverForward = true, precollectedSources = null } = {}
  ) {
    if (state.destroyed) {
      return false;
    }
    const sources = Array.isArray(precollectedSources)
      ? precollectedSources
      : collectPlainSources([
          data,
          data && data.stats,
          data && data.gpuStats,
          data && data.drawStats,
          data && data.frameStats,
          data && data.swapchainStats,
          data && data.swapchain,
        ]);
    const signal = detectVisibleFrameSignal(data, sources);
    if (signal.isVisible) {
      const effectivePresentCount = Math.max(
        state.gpuTelemetry.presentCount,
        actions.resolveFramesPresented()
      );
      const blackField = pickFirstDefinedField(sources, BLACK_LOADING_MS_KEYS);
      const visibleMsField = pickFirstDefinedField(sources, FIRST_VISIBLE_MS_KEYS);
      const visiblePayload = {
        source,
        presents: effectivePresentCount,
        realPackDraws: state.gpuTelemetry.realPackDrawCount,
        _deferObserverForward: deferObserverForward,
      };
      if (
        blackField.found &&
        typeof blackField.value === 'number' &&
        Number.isFinite(blackField.value) &&
        blackField.value >= 0
      ) {
        visiblePayload.blackLoadingMs = blackField.value;
      }
      if (
        visibleMsField.found &&
        typeof visibleMsField.value === 'number' &&
        Number.isFinite(visibleMsField.value) &&
        visibleMsField.value >= 0
      ) {
        visiblePayload.firstVisibleFrameMs = visibleMsField.value;
      }
      actions.notifyFirstVisibleFrame(visiblePayload);
      return true;
    }
    if (isSplashOverlayHolding()) {
      state.gpuTelemetry.loadingAssets = true;
      updateSplashLoadingAssetsProgress();
    }
    return false;
  }

  function handleSplashFramePresentedMessage(data) {
    if (!data || typeof data !== 'object' || data.type !== 'splash-frame-presented') {
      return false;
    }
    if (state.destroyed) {
      return false;
    }

    ingestGpuAdapterFromPayload(data);

    const ok = data.ok !== false;
    const frameIndex =
      Number.isInteger(data.frameIndex) && data.frameIndex >= 0 ? data.frameIndex : null;
    const reportedFrames = toNonNegativeInt(data.framesPresented, null);
    const firstPresent = Boolean(data.firstPresent);
    const error = data.error ? sanitizeDiagnosticText(data.error) : null;
    const reason = data.reason ? sanitizeDiagnosticText(data.reason, 128) : null;
    const rawTs = data.timestampMs ?? data.timestamp;
    const timestampMs =
      typeof rawTs === 'number' && Number.isFinite(rawTs) ? rawTs : epochNow();

    flatSourceScratch[0] = data;
    const realPackField = pickFirstDefinedField(flatSourceScratch, REAL_PACK_PERF_KEYS);
    flatSourceScratch[0] = null;
    if (realPackField.found) {
      state.gpuTelemetry.realPackDrawCount = Math.max(
        state.gpuTelemetry.realPackDrawCount,
        toSafeNonNegativeInt(realPackField.value, 0)
      );
    }

    if (reportedFrames !== null) {
      state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames);
    } else if (ok) {
      state.wgpuFramesPresented += 1;
    }
    if (ok) {
      state.splashFramesPresented += 1;
    }
    const effectiveFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames ?? 0);
    state.gpuTelemetry.presentCount = Math.max(
      state.gpuTelemetry.presentCount,
      effectiveFramesPresented
    );
    if (ok) {
      recordRealWasmPerfUpdate(data, { framesPresented: effectiveFramesPresented });
    }

    if (ok && (firstPresent || effectiveFramesPresented >= 1)) {
      actions.notifyFirstPresent({
        source: 'splash-frame-presented',
        frameIndex,
        framesPresented: effectiveFramesPresented,
      });
    } else if (!ok && error) {
      crashReporter.recordLog('warn', 'wgpu_worker', `splash-frame-presented failed: ${error}`);
    }

    if (ok) {
      syncVisibleFrameFromTelemetry(data, {
        source: 'splash-frame-presented',
        deferObserverForward: true,
      });
    }

    if (ok && gpuBootPanel) {
      safeUpdateGpuBootPanel({
        frameStats: {
          ...(state.latestPanelFrameStats && typeof state.latestPanelFrameStats === 'object'
            ? state.latestPanelFrameStats
            : {}),
          framesPresented: effectiveFramesPresented,
          droppedFrames:
            state.latestPanelFrameStats && Number.isFinite(state.latestPanelFrameStats.droppedFrames)
              ? state.latestPanelFrameStats.droppedFrames
              : 0,
        },
      });
    }

    const loadingAssets = isSplashOverlayHolding();
    const splashEventObj = {
      type: 'splash-frame-presented',
      ok,
      frameIndex,
      framesPresented: effectiveFramesPresented,
      splashFramesPresented: state.splashFramesPresented,
      firstPresent,
      loadingAssets,
      timestampMs,
    };
    if (state.gpuTelemetry.gpuAdapter !== null) {
      splashEventObj.gpuAdapter = state.gpuTelemetry.gpuAdapter;
    }
    if (state.gpuTelemetry.firstVisibleFrameMs !== null) {
      splashEventObj.firstVisibleFrameMs = state.gpuTelemetry.firstVisibleFrameMs;
    }
    if (state.gpuTelemetry.blackLoadingMs !== null) {
      splashEventObj.blackLoadingMs = state.gpuTelemetry.blackLoadingMs;
    }
    if (error) {
      splashEventObj.error = error;
    }
    if (reason) {
      splashEventObj.reason = reason;
    }
    const eventPayload = Object.freeze(splashEventObj);

    if (state.session) {
      invokeFirstHook(state.session, SESSION_SPLASH_HOOKS, eventPayload);
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      invokeFirstHook(hudTargets[i], HUD_SPLASH_HOOKS, eventPayload);
    }

    if (gpuBootPanel) {
      invokeFirstHook(gpuBootPanel, PANEL_SPLASH_HOOKS, eventPayload);
    }

    return true;
  }

  function buildGpuStatsPayload() {
    const gpuTelemetry = state.gpuTelemetry;
    const effectivePresentCount = Math.max(
      gpuTelemetry.presentCount,
      actions.resolveFramesPresented()
    );
    const loadingAssets = isSplashOverlayHolding();
    const payload = {
      type: 'gpu-stats',
      realPackDrawCount: gpuTelemetry.realPackDrawCount,
      fallbackDrawCount: gpuTelemetry.fallbackDrawCount,
      presentCount: effectivePresentCount,
      unboundBindGroupCount: gpuTelemetry.unboundBindGroupCount,
      skippedDrawCount: gpuTelemetry.skippedDrawCount,
      validationErrorCount: state.validationErrorCount,
      lastValidationErrorCode: gpuTelemetry.lastValidationErrorCode,
      lastValidationErrorMessage: gpuTelemetry.lastValidationErrorMessage,
      hasVisibleContent: gpuTelemetry.hasVisibleContent,
      loadingAssets,
      swapchainProbeCount: gpuTelemetry.swapchainProbeCount,
      swapchainProbeInFlight: gpuTelemetry.swapchainProbeInFlight,
      swapchainProbeSupported: gpuTelemetry.swapchainProbeSupported,
      swapchainProbeErrorCount: gpuTelemetry.swapchainProbeErrorCount,
      swapchainProbeTimeoutCount: gpuTelemetry.swapchainProbeTimeoutCount,
      lastSampledMaxLuma: gpuTelemetry.lastSampledMaxLuma,
      suppressedBlackFrames: gpuTelemetry.suppressedBlackFrames,
      coalescedPresents: gpuTelemetry.coalescedPresents,
      oversizedWgslFallbacks: gpuTelemetry.oversizedWgslFallbacks,
      deviceLostCount: gpuTelemetry.deviceLostCount,
      deviceRecoveredCount: gpuTelemetry.deviceRecoveredCount,
      gpuStallWarnCount: gpuTelemetry.gpuStallWarnCount,
      rangedPackActive: gpuTelemetry.rangedPackActive,
      rangedShaderReady: gpuTelemetry.rangedShaderReady,
      rangedShaderFetches: gpuTelemetry.rangedShaderFetches,
      rangedShaderErrors: gpuTelemetry.rangedShaderErrors,
      asyncShaderPendingCount: gpuTelemetry.asyncShaderPendingCount,
      hasSubgroups: gpuTelemetry.hasSubgroups,
      subgroupMinSize: gpuTelemetry.subgroupMinSize,
      subgroupMaxSize: gpuTelemetry.subgroupMaxSize,
    };
    if (gpuTelemetry.gpuAdapter !== null) {
      payload.gpuAdapter = gpuTelemetry.gpuAdapter;
    }
    if (gpuTelemetry.firstVisibleFrameMs !== null) {
      payload.firstVisibleFrameMs = gpuTelemetry.firstVisibleFrameMs;
    }
    if (gpuTelemetry.blackLoadingMs !== null) {
      payload.blackLoadingMs = gpuTelemetry.blackLoadingMs;
    }
    if (gpuTelemetry.gpuMemory !== null) {
      payload.gpuMemory = Object.isFrozen(gpuTelemetry.gpuMemory)
        ? gpuTelemetry.gpuMemory
        : Object.freeze({ ...gpuTelemetry.gpuMemory });
    }
    return Object.freeze(payload);
  }

  function forwardGpuStatsToObservers(gpuStatsPayload, { allowHudMetricsFallback = true } = {}) {
    if (state.destroyed) {
      return;
    }
    const perfTelemetry = state.perfTelemetry;
    if (state.session) {
      invokeFirstHook(state.session, SESSION_GPU_STATS_HOOKS, gpuStatsPayload);
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      const handled = invokeFirstHook(target, HUD_GPU_STATS_HOOKS, gpuStatsPayload);
      if (
        !handled &&
        allowHudMetricsFallback &&
        target === hud &&
        typeof target.updateMetrics === 'function'
      ) {
        try {
          const metricsUpdate = {
            gpuStats: gpuStatsPayload,
            realPackDrawCount: gpuStatsPayload.realPackDrawCount,
            fallbackDrawCount: gpuStatsPayload.fallbackDrawCount,
            presentCount: gpuStatsPayload.presentCount,
            unboundBindGroupCount: gpuStatsPayload.unboundBindGroupCount,
            skippedDrawCount: gpuStatsPayload.skippedDrawCount,
            validationErrorCount: gpuStatsPayload.validationErrorCount,
          };
          if (gpuStatsPayload.gpuAdapter !== undefined) {
            metricsUpdate.gpuAdapter = gpuStatsPayload.gpuAdapter;
          }
          if (gpuStatsPayload.firstVisibleFrameMs !== undefined) {
            metricsUpdate.firstVisibleFrameMs = gpuStatsPayload.firstVisibleFrameMs;
          }
          if (gpuStatsPayload.blackLoadingMs !== undefined) {
            metricsUpdate.blackLoadingMs = gpuStatsPayload.blackLoadingMs;
          }
          if (perfTelemetry.fps30ComplianceRate !== null) {
            metricsUpdate.fps30ComplianceRate = perfTelemetry.fps30ComplianceRate;
          }
          if (perfTelemetry.dominantBottleneck !== null) {
            metricsUpdate.dominantBottleneck = perfTelemetry.dominantBottleneck;
          }
          if (perfTelemetry.frameJitterMs !== null) {
            metricsUpdate.frameJitterMs = perfTelemetry.frameJitterMs;
          }
          if (perfTelemetry.jsHeapUsedMb !== null) {
            metricsUpdate.jsHeapUsedMb = perfTelemetry.jsHeapUsedMb;
          }
          if (perfTelemetry.vramBudgetUtilization !== null) {
            metricsUpdate.vramBudgetUtilization = perfTelemetry.vramBudgetUtilization;
          }
          if (perfTelemetry.bindGroupHitRate !== null) {
            metricsUpdate.bindGroupHitRate = perfTelemetry.bindGroupHitRate;
          }
          if (perfTelemetry.mailboxLanes !== null) {
            metricsUpdate.mailboxLanes = perfTelemetry.mailboxLanes;
          }
          target.updateMetrics(metricsUpdate);
        } catch {
          // Ignore HUD metrics errors.
        }
      }
    }

    if (gpuBootPanel) {
      invokeFirstHook(gpuBootPanel, PANEL_GPU_STATS_HOOKS, gpuStatsPayload);
    }
  }

  function applyGpuStatsFields(data, precollectedSources = null) {
    const gpuTelemetry = state.gpuTelemetry;
    const sources = Array.isArray(precollectedSources)
      ? precollectedSources
      : collectGpuStatsSources(data);
    let matchedW83Field = false;

    const adapterLabel = ingestGpuAdapterFromPayload(data, sources);
    if (adapterLabel !== null) {
      matchedW83Field = true;
    }

    const realPackField = pickFirstDefinedField(sources, REAL_PACK_ALL_KEYS);
    if (realPackField.found) {
      gpuTelemetry.realPackDrawCount = toSafeNonNegativeInt(realPackField.value, 0);
      matchedW83Field = true;
    }

    const fallbackField = pickFirstDefinedField(sources, FALLBACK_DRAW_KEYS);
    if (fallbackField.found) {
      gpuTelemetry.fallbackDrawCount = toSafeNonNegativeInt(fallbackField.value, 0);
      matchedW83Field = true;
    }

    const presentField = pickFirstDefinedField(sources, PRESENT_COUNT_KEYS);
    if (presentField.found) {
      const parsedPresent = toSafeNonNegativeInt(presentField.value, 0);
      gpuTelemetry.presentCount = parsedPresent;
      if (parsedPresent > 0) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, parsedPresent);
      }
      matchedW83Field = true;
    }

    const unboundField = pickFirstDefinedField(sources, UNBOUND_BG_KEYS);
    if (unboundField.found) {
      gpuTelemetry.unboundBindGroupCount = toSafeNonNegativeInt(unboundField.value, 0);
      matchedW83Field = true;
    }

    const skippedField = pickFirstDefinedField(sources, SKIPPED_DRAW_KEYS);
    if (skippedField.found) {
      gpuTelemetry.skippedDrawCount = toSafeNonNegativeInt(skippedField.value, 0);
      matchedW83Field = true;
    }

    const validationCountField = pickFirstDefinedField(sources, VALIDATION_COUNT_KEYS);
    if (validationCountField.found) {
      const parsedCount = toSafeNonNegativeInt(validationCountField.value, 0);
      state.validationErrorCount = Math.max(state.validationErrorCount, parsedCount);
      matchedW83Field = true;
    }

    const validationCodeField = pickFirstDefinedField(sources, VALIDATION_CODE_KEYS);
    if (validationCodeField.found && validationCodeField.value !== null) {
      gpuTelemetry.lastValidationErrorCode = sanitizeValidationErrorCode(
        validationCodeField.value,
        'validation'
      );
      matchedW83Field = true;
    }

    const validationMsgField = pickFirstDefinedField(sources, VALIDATION_MSG_KEYS);
    if (validationMsgField.found && validationMsgField.value !== null) {
      const sanitizedMsg = sanitizeDiagnosticText(
        validationMsgField.value,
        MAX_VALIDATION_ERROR_MESSAGE_LENGTH
      );
      gpuTelemetry.lastValidationErrorMessage = sanitizedMsg || null;
      matchedW83Field = true;
    }

    const probeCountField = pickFirstDefinedField(sources, PROBE_COUNT_KEYS);
    if (probeCountField.found && probeCountField.value !== null) {
      gpuTelemetry.swapchainProbeCount = toSafeNonNegativeInt(probeCountField.value, 0);
      matchedW83Field = true;
    }

    const probeInFlightField = pickFirstDefinedField(sources, PROBE_IN_FLIGHT_KEYS);
    if (probeInFlightField.found && typeof probeInFlightField.value === 'boolean') {
      gpuTelemetry.swapchainProbeInFlight = probeInFlightField.value;
      matchedW83Field = true;
    }

    const probeSupportedField = pickFirstDefinedField(sources, PROBE_SUPPORTED_KEYS);
    if (probeSupportedField.found) {
      if (typeof probeSupportedField.value === 'boolean') {
        gpuTelemetry.swapchainProbeSupported = probeSupportedField.value;
        matchedW83Field = true;
      } else if (probeSupportedField.value === null) {
        gpuTelemetry.swapchainProbeSupported = null;
      }
      if (inputBridge && typeof inputBridge.setSwapchainProbeSupported === 'function') {
        try {
          inputBridge.setSwapchainProbeSupported(gpuTelemetry.swapchainProbeSupported);
        } catch {
          // Non-fatal input bridge probe sync failure.
        }
      }
    }

    const probeErrorCountField = pickFirstDefinedField(sources, PROBE_ERROR_COUNT_KEYS);
    if (probeErrorCountField.found && probeErrorCountField.value !== null) {
      gpuTelemetry.swapchainProbeErrorCount = toSafeNonNegativeInt(probeErrorCountField.value, 0);
      matchedW83Field = true;
    }

    const maxLumaField = pickFirstDefinedField(sources, MAX_LUMA_KEYS);
    if (
      maxLumaField.found &&
      typeof maxLumaField.value === 'number' &&
      Number.isFinite(maxLumaField.value) &&
      maxLumaField.value >= 0
    ) {
      gpuTelemetry.lastSampledMaxLuma = Math.min(255, Math.floor(maxLumaField.value));
      matchedW83Field = true;
    }

    const suppressedBlackField = pickFirstDefinedField(sources, SUPPRESSED_BLACK_KEYS);
    if (suppressedBlackField.found && suppressedBlackField.value !== null) {
      gpuTelemetry.suppressedBlackFrames = toSafeNonNegativeInt(suppressedBlackField.value, 0);
      matchedW83Field = true;
    }

    const probeTimeoutCountField = pickFirstDefinedField(sources, PROBE_TIMEOUT_COUNT_KEYS);
    if (probeTimeoutCountField.found && probeTimeoutCountField.value !== null) {
      gpuTelemetry.swapchainProbeTimeoutCount = toSafeNonNegativeInt(
        probeTimeoutCountField.value,
        0
      );
      matchedW83Field = true;
    }

    const coalescedPresentsField = pickFirstDefinedField(sources, COALESCED_PRESENTS_KEYS);
    if (coalescedPresentsField.found && coalescedPresentsField.value !== null) {
      gpuTelemetry.coalescedPresents = toSafeNonNegativeInt(coalescedPresentsField.value, 0);
      matchedW83Field = true;
    }

    const oversizedWgslField = pickFirstDefinedField(sources, OVERSIZED_WGSL_KEYS);
    if (oversizedWgslField.found && oversizedWgslField.value !== null) {
      gpuTelemetry.oversizedWgslFallbacks = toSafeNonNegativeInt(oversizedWgslField.value, 0);
      matchedW83Field = true;
    }

    const deviceLostField = pickFirstDefinedField(sources, DEVICE_LOST_KEYS);
    if (deviceLostField.found && deviceLostField.value !== null) {
      gpuTelemetry.deviceLostCount = toSafeNonNegativeInt(deviceLostField.value, 0);
      matchedW83Field = true;
    }

    const deviceRecoveredField = pickFirstDefinedField(sources, DEVICE_RECOVERED_KEYS);
    if (deviceRecoveredField.found && deviceRecoveredField.value !== null) {
      gpuTelemetry.deviceRecoveredCount = toSafeNonNegativeInt(deviceRecoveredField.value, 0);
      matchedW83Field = true;
    }

    const gpuStallWarnField = pickFirstDefinedField(sources, GPU_STALL_WARN_KEYS);
    if (gpuStallWarnField.found && gpuStallWarnField.value !== null) {
      gpuTelemetry.gpuStallWarnCount = toSafeNonNegativeInt(gpuStallWarnField.value, 0);
      matchedW83Field = true;
    }

    const rangedPackActiveField = pickFirstDefinedField(sources, RANGED_PACK_ACTIVE_KEYS);
    if (rangedPackActiveField.found && typeof rangedPackActiveField.value === 'boolean') {
      gpuTelemetry.rangedPackActive = rangedPackActiveField.value;
      matchedW83Field = true;
    }

    const rangedShaderReadyField = pickFirstDefinedField(sources, RANGED_SHADER_READY_KEYS);
    if (rangedShaderReadyField.found && rangedShaderReadyField.value !== null) {
      gpuTelemetry.rangedShaderReady = toSafeNonNegativeInt(rangedShaderReadyField.value, 0);
      matchedW83Field = true;
    }

    const rangedShaderFetchesField = pickFirstDefinedField(sources, RANGED_SHADER_FETCHES_KEYS);
    if (rangedShaderFetchesField.found && rangedShaderFetchesField.value !== null) {
      gpuTelemetry.rangedShaderFetches = toSafeNonNegativeInt(rangedShaderFetchesField.value, 0);
      matchedW83Field = true;
    }

    const rangedShaderErrorsField = pickFirstDefinedField(sources, RANGED_SHADER_ERRORS_KEYS);
    if (rangedShaderErrorsField.found && rangedShaderErrorsField.value !== null) {
      gpuTelemetry.rangedShaderErrors = toSafeNonNegativeInt(rangedShaderErrorsField.value, 0);
      matchedW83Field = true;
    }

    const asyncShaderPendingField = pickFirstDefinedField(sources, ASYNC_SHADER_PENDING_KEYS);
    if (asyncShaderPendingField.found && asyncShaderPendingField.value !== null) {
      gpuTelemetry.asyncShaderPendingCount = toSafeNonNegativeInt(
        asyncShaderPendingField.value,
        0
      );
      matchedW83Field = true;
    }

    const hasSubgroupsField = pickFirstDefinedField(sources, HAS_SUBGROUPS_KEYS);
    if (hasSubgroupsField.found && typeof hasSubgroupsField.value === 'boolean') {
      gpuTelemetry.hasSubgroups = hasSubgroupsField.value;
      matchedW83Field = true;
    } else {
      for (let i = 0; i < sources.length; i += 1) {
        const feats = sources[i] && sources[i].features;
        if (Array.isArray(feats)) {
          gpuTelemetry.hasSubgroups = feats.includes('subgroups');
          matchedW83Field = true;
          break;
        }
      }
    }

    const subgroupMinSizeField = pickFirstDefinedField(sources, SUBGROUP_MIN_KEYS);
    if (subgroupMinSizeField.found) {
      const parsedMin = sanitizePositiveInt(subgroupMinSizeField.value);
      if (parsedMin !== null) {
        gpuTelemetry.subgroupMinSize = parsedMin;
        matchedW83Field = true;
      } else if (subgroupMinSizeField.value === null && gpuTelemetry.subgroupMinSize === null) {
        matchedW83Field = true;
      }
    }

    const subgroupMaxSizeField = pickFirstDefinedField(sources, SUBGROUP_MAX_KEYS);
    if (subgroupMaxSizeField.found) {
      const parsedMax = sanitizePositiveInt(subgroupMaxSizeField.value);
      if (parsedMax !== null) {
        gpuTelemetry.subgroupMaxSize = parsedMax;
        matchedW83Field = true;
      } else if (subgroupMaxSizeField.value === null && gpuTelemetry.subgroupMaxSize === null) {
        matchedW83Field = true;
      }
    }

    // #1077: ingest structured WebGPU VRAM counters (`gpuMemory`) from wgpu_worker / loader.
    let rawGpuMemoryObj = null;
    for (let i = 0; i < sources.length; i += 1) {
      const candidate = sources[i] && sources[i].gpuMemory;
      if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
        rawGpuMemoryObj = candidate;
        break;
      }
    }
    let extractedGpuMem = null;
    if (rawGpuMemoryObj) {
      let memKeyCount = 0;
      for (const key in rawGpuMemoryObj) {
        if (!Object.prototype.hasOwnProperty.call(rawGpuMemoryObj, key)) {
          continue;
        }
        if (memKeyCount >= MAX_GPU_MEMORY_KEYS) {
          break;
        }
        const val = rawGpuMemoryObj[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          if (extractedGpuMem === null) extractedGpuMem = {};
          extractedGpuMem[key] = val;
          memKeyCount += 1;
        }
      }
    }
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src) continue;
      for (let j = 0; j < GPU_MEM_FLAT_KEYS.length; j += 1) {
        const key = GPU_MEM_FLAT_KEYS[j];
        if (extractedGpuMem !== null && extractedGpuMem[key] !== undefined) continue;
        const val = src[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          if (extractedGpuMem === null) extractedGpuMem = {};
          extractedGpuMem[key] = val;
        }
      }
    }
    if (extractedGpuMem !== null) {
      const prev =
        gpuTelemetry.gpuMemory && typeof gpuTelemetry.gpuMemory === 'object'
          ? gpuTelemetry.gpuMemory
          : null;
      const merged = prev ? { ...prev, ...extractedGpuMem } : extractedGpuMem;
      if (prev && typeof prev.peakBufferBytes === 'number' && typeof merged.peakBufferBytes === 'number') {
        merged.peakBufferBytes = Math.max(prev.peakBufferBytes, merged.peakBufferBytes);
      }
      if (typeof merged.liveBufferBytes === 'number') {
        merged.peakBufferBytes = Math.max(
          typeof merged.peakBufferBytes === 'number' ? merged.peakBufferBytes : 0,
          merged.liveBufferBytes
        );
      }
      if (prev && typeof prev.peakTextureBytes === 'number' && typeof merged.peakTextureBytes === 'number') {
        merged.peakTextureBytes = Math.max(prev.peakTextureBytes, merged.peakTextureBytes);
      }
      if (typeof merged.liveTextureBytes === 'number') {
        merged.peakTextureBytes = Math.max(
          typeof merged.peakTextureBytes === 'number' ? merged.peakTextureBytes : 0,
          merged.liveTextureBytes
        );
      }
      if (
        prev &&
        typeof prev.deferredHighWaterFlushes === 'number' &&
        typeof merged.deferredHighWaterFlushes === 'number'
      ) {
        merged.deferredHighWaterFlushes = Math.max(
          prev.deferredHighWaterFlushes,
          merged.deferredHighWaterFlushes
        );
      }
      if (
        merged.totalLiveGpuBytes === undefined &&
        (merged.liveBufferBytes !== undefined ||
          merged.liveTextureBytes !== undefined ||
          merged.stagingPoolBytes !== undefined)
      ) {
        merged.totalLiveGpuBytes =
          (merged.liveBufferBytes || 0) +
          (merged.liveTextureBytes || 0) +
          (merged.stagingPoolBytes || 0);
      }
      gpuTelemetry.gpuMemory = Object.freeze(merged);
      matchedW83Field = true;
    }

    return matchedW83Field;
  }

  function ingestPipelineAndRenderDiagnostics(data, patch = null) {
    let updated = false;
    const rsDiag =
      data.renderStateDiagnostics && typeof data.renderStateDiagnostics === 'object'
        ? data.renderStateDiagnostics
        : data.renderStateStats && typeof data.renderStateStats === 'object'
          ? data.renderStateStats
          : null;
    if (rsDiag) {
      state.latestPanelRenderStateStats = rsDiag;
      if (patch) patch.renderStateStats = rsDiag;
      updated = true;
    }

    const rawPd = isPlainCandidate(data.pipelineDiagnostics) ? data.pipelineDiagnostics : null;
    const rawLol =
      (rawPd && (rawPd.layoutOverLimit ?? rawPd.layout_over_limit)) ??
      data.layoutOverLimit ??
      data.layout_over_limit ??
      null;
    const rawLru =
      (rawPd && (rawPd.shaderModuleLru ?? rawPd.shader_module_lru)) ??
      data.shaderModuleLru ??
      data.shader_module_lru ??
      null;
    const rawTimeline =
      (rawPd && rawPd.memory_timeline) ??
      data.memory_timeline ??
      null;
    const enrichedTimeline = rawTimeline ? enrichMemoryTimelineWithJsHeap(rawTimeline) : null;

    if (rawLol && typeof rawLol === 'object') {
      state.gpuTelemetry.layoutOverLimit = rawLol;
      updated = true;
    }
    if (rawLru && typeof rawLru === 'object') {
      state.gpuTelemetry.shaderModuleLru = rawLru;
      updated = true;
    }
    if (enrichedTimeline && typeof enrichedTimeline === 'object') {
      state.gpuTelemetry.memory_timeline = enrichedTimeline;
      updated = true;
    }

    if (rawPd) {
      let nextPd = rawPd;
      const needTimelineReplace =
        enrichedTimeline !== null && rawPd.memory_timeline !== enrichedTimeline;
      const needLolAttach = rawLol && !rawPd.layoutOverLimit;
      const needLruAttach = rawLru && !rawPd.shaderModuleLru;
      const needFrameBreakdown =
        isPlainCandidate(data.frame_breakdown) && !rawPd.frame_breakdown;
      const needPassCmd = isPlainCandidate(data.pass_cmd_ms) && !rawPd.pass_cmd_ms;
      const needQuarantine =
        isPlainCandidate(data.shader_quarantine) && !rawPd.shader_quarantine;
      if (
        needTimelineReplace ||
        needLolAttach ||
        needLruAttach ||
        needFrameBreakdown ||
        needPassCmd ||
        needQuarantine
      ) {
        nextPd = { ...rawPd };
        if (needTimelineReplace) nextPd.memory_timeline = enrichedTimeline;
        if (needLolAttach) nextPd.layoutOverLimit = rawLol;
        if (needLruAttach) nextPd.shaderModuleLru = rawLru;
        if (needFrameBreakdown) nextPd.frame_breakdown = data.frame_breakdown;
        if (needPassCmd) nextPd.pass_cmd_ms = data.pass_cmd_ms;
        if (needQuarantine) nextPd.shader_quarantine = data.shader_quarantine;
      }
      state.latestPanelPipelineDiagnostics = nextPd;
      if (patch) patch.pipelineDiagnostics = nextPd;
      updated = true;
    } else if (
      rawLol ||
      rawLru ||
      enrichedTimeline ||
      isPlainCandidate(data.frame_breakdown) ||
      isPlainCandidate(data.pass_cmd_ms) ||
      isPlainCandidate(data.shader_quarantine)
    ) {
      const prevPd = isPlainCandidate(state.latestPanelPipelineDiagnostics)
        ? state.latestPanelPipelineDiagnostics
        : {};
      const nextPd = { ...prevPd };
      if (rawLol) nextPd.layoutOverLimit = rawLol;
      if (rawLru) nextPd.shaderModuleLru = rawLru;
      if (enrichedTimeline) nextPd.memory_timeline = enrichedTimeline;
      if (isPlainCandidate(data.frame_breakdown)) nextPd.frame_breakdown = data.frame_breakdown;
      if (isPlainCandidate(data.pass_cmd_ms)) nextPd.pass_cmd_ms = data.pass_cmd_ms;
      if (isPlainCandidate(data.shader_quarantine)) {
        nextPd.shader_quarantine = data.shader_quarantine;
      }
      state.latestPanelPipelineDiagnostics = nextPd;
      if (patch) patch.pipelineDiagnostics = nextPd;
      updated = true;
    }

    if (
      isPlainCandidate(data.runtimeDiagnostics) &&
      actions &&
      typeof actions.ingestIoWorkerTelemetry === 'function'
    ) {
      actions.ingestIoWorkerTelemetry(data);
      updated = true;
    }
    return updated;
  }

  function handleGpuStatsMessage(data) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const sources = collectGpuStatsSources(data);
    applyGpuStatsFields(data, sources);
    const perfRes = actions.ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: false });
    ingestPipelineAndRenderDiagnostics(data, null);
    recordRealWasmPerfUpdate(data, {
      framesPresented: state.gpuTelemetry.presentCount > 0 ? state.gpuTelemetry.presentCount : null,
      detailedFrameRecorded: Boolean(perfRes && perfRes.recordedDetailedFrame),
      precollectedSources: sources,
    });
    syncVisibleFrameFromTelemetry(data, {
      source: 'gpu-stats',
      deferObserverForward: true,
      precollectedSources: sources,
    });
    const gpuStatsPayload = buildGpuStatsPayload();
    forwardGpuStatsToObservers(gpuStatsPayload, { allowHudMetricsFallback: true });
    if (gpuStatsPayload.presentCount > 0 || perfRes.panelFieldUpdated) {
      const panelPatch = { ...perfRes.panelPatch };
      if (gpuStatsPayload.presentCount > 0) {
        panelPatch.frameStats = {
          ...(state.latestPanelFrameStats && typeof state.latestPanelFrameStats === 'object'
            ? state.latestPanelFrameStats
            : {}),
          framesPresented: gpuStatsPayload.presentCount,
          droppedFrames:
            state.latestPanelFrameStats && Number.isFinite(state.latestPanelFrameStats.droppedFrames)
              ? state.latestPanelFrameStats.droppedFrames
              : 0,
        };
      }
      safeUpdateGpuBootPanel(panelPatch);
    }
    return true;
  }

  function handleGpuTelemetryMessage(data) {
    if (!data || typeof data !== 'object' || data.type !== 'gpu-telemetry' || state.destroyed) {
      return false;
    }
    const patch = {};
    if (data.bootSummary !== undefined) {
      patch.bootSummary = data.bootSummary;
    }
    if (data.frameStats !== undefined) {
      patch.frameStats = data.frameStats;
      const reportedFrames = toNonNegativeInt(
        data.frameStats && data.frameStats.framesPresented,
        null
      );
      if (reportedFrames !== null) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames);
        state.gpuTelemetry.presentCount = Math.max(state.gpuTelemetry.presentCount, reportedFrames);
      }
    }
    if (data.fallbackStats !== undefined) {
      patch.fallbackStats = data.fallbackStats;
    }
    if (data.missingShaders !== undefined) {
      patch.missingShaders = data.missingShaders;
    }
    if (data.shaderPackStats !== undefined) {
      patch.shaderPackStats = data.shaderPackStats;
    }
    if (data.shaderStreaming !== undefined) {
      patch.shaderStreaming = data.shaderStreaming;
    }
    if (typeof data.rangedPackActive === 'boolean') {
      patch.rangedPackActive = data.rangedPackActive;
    }
    if (data.deviceStats !== undefined) {
      patch.deviceStats = data.deviceStats;
    }
    const sources = collectGpuStatsSources(data);
    const hadDrawOrBindFields = applyGpuStatsFields(data, sources);
    const perfRes = actions.ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: false });
    ingestPipelineAndRenderDiagnostics(data, patch);
    recordRealWasmPerfUpdate(data, {
      framesPresented: state.wgpuFramesPresented > 0 ? state.wgpuFramesPresented : null,
      detailedFrameRecorded: Boolean(perfRes && perfRes.recordedDetailedFrame),
      precollectedSources: sources,
    });
    Object.assign(patch, perfRes.panelPatch);
    if (data.fastBootMilestone !== undefined) {
      actions.recordFastBootMilestone(data.fastBootMilestone, { source: 'gpu-telemetry' });
    }
    const triggeredVisible = syncVisibleFrameFromTelemetry(data, {
      source: 'gpu-telemetry',
      deferObserverForward: true,
      precollectedSources: sources,
    });
    safeUpdateGpuBootPanel(patch);
    if (hadDrawOrBindFields || triggeredVisible) {
      forwardGpuStatsToObservers(buildGpuStatsPayload(), { allowHudMetricsFallback: false });
    }
    return true;
  }

  function hookBootTracerForPanel() {
    if (!bootTracer || typeof bootTracer !== 'object' || !gpuBootPanel) {
      return;
    }
    let hookDepth = 0;
    let pendingEmit = false;

    const emitFromTracer = (explicitSummary) => {
      if (state.destroyed) {
        return;
      }
      let summary = explicitSummary;
      if (summary === undefined && typeof bootTracer.getSummary === 'function') {
        try {
          summary = bootTracer.getSummary();
        } catch {
          summary = undefined;
        }
      }
      if (summary !== undefined) {
        safeUpdateGpuBootPanel({ bootSummary: summary });
      }
    };

    const wrapMethod = (methodName, shouldEmitOnResult) => {
      if (typeof bootTracer[methodName] !== 'function') {
        return;
      }
      const hasOwn = Object.prototype.hasOwnProperty.call(bootTracer, methodName);
      const original = bootTracer[methodName];
      const wrapped = function (...args) {
        hookDepth += 1;
        try {
          const result = original.apply(this, args);
          if (shouldEmitOnResult(result)) {
            pendingEmit = true;
          }
          return result;
        } finally {
          hookDepth -= 1;
          if (hookDepth === 0 && pendingEmit) {
            pendingEmit = false;
            emitFromTracer();
          }
        }
      };
      try {
        bootTracer[methodName] = wrapped;
        bootTracerCleanupFns.push(() => {
          if (bootTracer[methodName] === wrapped) {
            if (hasOwn) {
              bootTracer[methodName] = original;
            } else {
              delete bootTracer[methodName];
            }
          }
        });
      } catch {
        // Ignore frozen or non-writable tracer mocks.
      }
    };

    wrapMethod('markMilestone', () => true);
    wrapMethod('recordFirstVisibleFrame', () => true);
    wrapMethod('recordStartScreen', () => true);
    wrapMethod('recordIntroVideo', () => true);
    wrapMethod('recordMainMenu', () => true);
    wrapMethod('recordInGame', () => true);
    wrapMethod('recordGpuAdapter', () => true);
    wrapMethod('recordTrap', () => true);
    wrapMethod('reset', () => true);
    wrapMethod('ingestLogLine', (res) => Boolean(res));
    wrapMethod('ingestLog', (res) => Boolean(res));

    if (isEventTargetLike(bootTracer)) {
      const onTracerEvent = (ev) => {
        const detail =
          ev && typeof ev === 'object' ? ev.detail || ev.summary || ev.bootSummary : undefined;
        const summary =
          detail &&
          typeof detail === 'object' &&
          ('stage' in detail || 'milestonesReached' in detail)
            ? detail
            : undefined;
        emitFromTracer(summary);
      };
      bootTracer.addEventListener('milestone', onTracerEvent);
      bootTracer.addEventListener('update', onTracerEvent);
      bootTracer.addEventListener('summary', onTracerEvent);
      bootTracerCleanupFns.push(() => {
        bootTracer.removeEventListener('milestone', onTracerEvent);
        bootTracer.removeEventListener('update', onTracerEvent);
        bootTracer.removeEventListener('summary', onTracerEvent);
      });
    }
  }

  function cleanupBootTracerHooks() {
    while (bootTracerCleanupFns.length > 0) {
      const cleanup = bootTracerCleanupFns.pop();
      try {
        cleanup();
      } catch {
        // Ignore teardown errors.
      }
    }
    recentValidationEventKeys.clear();
    memoryTimelineHeapBySampleKey.clear();
    latestPanelBootSummary = null;
    flatSourceScratch[0] = null;
    for (let i = 0; i < PANEL_PERF_TELEMETRY_KEYS.length; i += 1) {
      delete latestPanelPerfFields[PANEL_PERF_TELEMETRY_KEYS[i]];
    }
  }

  return {
    safeUpdateGpuBootPanel,
    resetWasmPerfTracking,
    recordRealWasmPerfUpdate,
    recordValidationError,
    handleGpuValidationErrorMessage,
    isSplashOverlayHolding,
    recordGpuAdapter,
    ingestGpuAdapterFromPayload,
    detectVisibleFrameSignal,
    updateSplashLoadingAssetsProgress,
    syncVisibleFrameFromTelemetry,
    handleSplashFramePresentedMessage,
    buildGpuStatsPayload,
    forwardGpuStatsToObservers,
    applyGpuStatsFields,
    handleGpuStatsMessage,
    handleGpuTelemetryMessage,
    hookBootTracerForPanel,
    cleanupBootTracerHooks,
    destroy: cleanupBootTracerHooks,
  };
}
