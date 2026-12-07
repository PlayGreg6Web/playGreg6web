// Worker telemetry message router, perf/IO/audio/loader telemetry ingestion,
// fast-boot milestone tracking, and boot log ingestion extracted from
// web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import { PERF_PHASES } from '../telemetry/perf_monitor.js';
import { THREAD_STATE_TABLE_MESSAGE_TYPE, startThreadStatePoller } from '../telemetry/thread_state_poller.js';
import {
  AUDIO_RING_ATTACHED_LOG_RE,
  AUDIO_RING_ATTEMPTS_LOG_RE,
  AUDIO_RING_MESSAGE_TYPES,
  AUDIO_RING_RETRIES_LOG_RE,
  BYTES_PER_MIB,
  FAST_BOOT_MESSAGE_TYPE_TO_MILESTONE,
  FAST_BOOT_MILESTONE_TO_SESSION_PHASE,
  FAST_BOOT_TRACER_METHODS,
  FIRST_VISIBLE_FRAME_LOG_RE,
  GUEST_RELAUNCH_MESSAGE_TYPE,
  HIDDEN_HUD_FRAME_METRICS_THROTTLE_MS,
  IO_TELEMETRY_MESSAGE_TYPES,
  JS_HEAP_SAMPLE_THROTTLE_MS,
  LOADER_TELEMETRY_MESSAGE_TYPES,
  MEMORY_PRESSURE_MESSAGE_TYPES,
  PERF_TELEMETRY_MESSAGE_TYPES,
  SESSION_PHASE_MESSAGE_TYPES,
  VISIBLE_FRAME_LOG_FAILURE_RE,
  detectFastBootMilestonesFromLog,
  extractGpuAdapterFromLogLine,
  invokeFirstHook,
  normalizeAudioOutputState,
  normalizeDominantBottleneck,
  normalizeFastBootMilestone,
  normalizeIndirectDispatch,
  parseBooleanQueryFlag,
  pickFirstDefinedField,
  sanitizeDiagnosticText,
  sanitizeNonNegativeFiniteNumber,
  sanitizePositiveInt,
  sanitizeTelemetryUrl,
  sanitizeUnitInterval,
  shouldRelaunchGuest,
  toNonNegativeInt,
  toSafeNonNegativeInt,
} from './config_and_urls.js';

const FRAME_MS_KEYS = Object.freeze(['frameMs', 'frameTimeMs', 'frame_ms']);
const IO_WAIT_MS_KEYS = Object.freeze(['ioWaitMs', 'io_wait_ms']);
const SHADER_COMPILE_MS_KEYS = Object.freeze(['shaderCompileMs', 'shader_compile_ms']);
const GPU_MS_KEYS = Object.freeze(['gpuMs', 'gpu_ms', 'gpuTimeMs']);
const CPU_MS_KEYS = Object.freeze(['cpuMs', 'cpu_ms', 'cpuTimeMs']);
const COMPLIANCE_KEYS = Object.freeze([
  'fps30ComplianceRate',
  'fps30_compliance_rate',
  'complianceRate30Fps',
  'compliance_rate_30fps',
  'fps30Compliance',
  'fps30_compliance',
]);
const BOTTLENECK_KEYS = Object.freeze([
  'dominantBottleneck',
  'dominant_bottleneck',
  'bottleneck',
]);
const JITTER_KEYS = Object.freeze(['frameJitterMs', 'frame_jitter_ms', 'jitterMs']);
const VRAM_UTIL_KEYS = Object.freeze([
  'vramBudgetUtilization',
  'vram_budget_utilization',
  'vramUtilization',
  'vram_utilization',
]);
const VRAM_USED_KEYS = Object.freeze(['vramUsedBytes', 'vram_used_bytes']);
const VRAM_BUDGET_KEYS = Object.freeze(['vramBudgetBytes', 'vram_budget_bytes']);
const BG_HIT_RATE_KEYS = Object.freeze([
  'bindGroupHitRate',
  'bind_group_hit_rate',
  'bindGroupCacheHitRate',
  'bind_group_cache_hit_rate',
]);
const BG_HITS_KEYS = Object.freeze(['bindGroupCacheHits']);
const BG_MISSES_KEYS = Object.freeze(['bindGroupCacheMisses']);
const HEAP_USED_MB_KEYS = Object.freeze([
  'jsHeapUsedMb',
  'js_heap_used_mb',
  'heapUsedMb',
  'heap_used_mb',
]);
const HEAP_TOTAL_MB_KEYS = Object.freeze([
  'jsHeapTotalMb',
  'js_heap_total_mb',
  'heapTotalMb',
  'heap_total_mb',
]);
const HEAP_USED_BYTES_KEYS = Object.freeze([
  'usedJSHeapSize',
  'jsHeapUsedBytes',
  'js_heap_used_bytes',
]);
const HEAP_TOTAL_BYTES_KEYS = Object.freeze([
  'totalJSHeapSize',
  'jsHeapTotalBytes',
  'js_heap_total_bytes',
]);
const MAILBOX_LANES_KEYS = Object.freeze([
  'mailboxLanes',
  'mailbox_lanes',
  'ioMailboxLanes',
  'io_mailbox_lanes',
  'httpfsMailboxLanes',
  'httpfs_mailbox_lanes',
]);
const MAILBOX_LANES_WITH_ALIAS_KEYS = Object.freeze([...MAILBOX_LANES_KEYS, 'lanes']);
const LANES_ONLY_KEYS = Object.freeze(['lanes']);
const AUDIO_RING_ATTACHED_KEYS = Object.freeze([
  'audioRingAttached',
  'audio_ring_attached',
  'guestRingAttached',
  'guest_ring_attached',
  'pcmRingAttached',
  'pcm_ring_attached',
  'ringAttached',
]);
const AUDIO_RING_ATTACHED_WITH_GENERIC_KEYS = Object.freeze([
  ...AUDIO_RING_ATTACHED_KEYS,
  'attached',
]);
const AUDIO_RING_REASON_KEYS = Object.freeze([
  'audioRingLastReason',
  'audio_ring_last_reason',
  'statusReason',
]);
const AUDIO_RING_ATTEMPTS_KEYS = Object.freeze([
  'audioRingAttachAttempts',
  'audio_ring_attach_attempts',
  'attachAttempts',
  'attach_attempts',
]);
const AUDIO_RING_RETRY_KEYS = Object.freeze(['audioRingRetryCount', 'audio_ring_retry_count']);
const AUDIO_OUTPUT_STATE_KEYS = Object.freeze([
  'outputState',
  'state',
  'audioState',
  'contextState',
]);
const AUDIO_FRAMES_DRAINED_KEYS = Object.freeze([
  'framesDrained',
  'drainedFrames',
  'totalPulledFrames',
  'pulledFrames',
]);
const AUDIO_GUEST_FRAMES_DRAINED_KEYS = Object.freeze([
  'guestFramesDrained',
  'guest_frames_drained',
]);
const AUDIO_UNDERRUNS_KEYS = Object.freeze(['underruns', 'underrunCount']);
const AUDIO_OVERRUNS_KEYS = Object.freeze([
  'overruns',
  'overrunCount',
  'overflows',
  'overflowCount',
]);
const SESSION_AUDIO_HOOKS = Object.freeze([
  'updateAudioStats',
  'setAudioStats',
  'onAudioStats',
  'recordAudioStats',
]);
const HUD_AUDIO_HOOKS = Object.freeze([
  'updateAudioStats',
  'setAudioStats',
  'onAudioStats',
  'recordAudioStats',
  'updateStats',
]);
const INDIRECT_DISPATCH_KEYS = Object.freeze([
  'indirectDispatch',
  'indirect_dispatch',
  'dispatchMode',
  'indirectDispatchMode',
]);
const PTHREAD_SPAWNED_KEYS = Object.freeze([
  'pthreadSpawnedCount',
  'pthreadSpawned',
  'spawnedCount',
  'spawned',
  'totalSpawned',
]);
const PTHREAD_ACTIVE_KEYS = Object.freeze([
  'pthreadActiveCount',
  'pthreadActive',
  'activeCount',
  'active',
  'liveCount',
]);
const PTHREAD_PEAK_KEYS = Object.freeze([
  'pthreadPeakCount',
  'pthreadPeak',
  'peakCount',
  'peak',
  'maxActiveCount',
]);
const PTHREAD_QUEUE_DEPTH_KEYS = Object.freeze([
  'pthreadLoadQueueDepth',
  'loadQueueDepth',
  'pthreadQueueDepth',
  'queueDepth',
  'pendingLoadCount',
]);
const PREFERRED_SHADER_PACK_KEYS = Object.freeze(['preferredShaderPackUrl']);
const SESSION_LOADER_HOOKS = Object.freeze([
  'updateLoaderStats',
  'updatePthreadStats',
  'setPthreadStats',
  'onPthreadStats',
]);
const HUD_LOADER_HOOKS = Object.freeze([
  'updateLoaderStats',
  'updatePthreadStats',
  'setPthreadStats',
  'onPthreadStats',
  'updateRuntimeStats',
  'updateBootTelemetry',
  'updateStats',
]);
const REAL_PACK_DRAW_KEYS = Object.freeze([
  'realPackDrawCount',
  'real_pack_draw_count',
  'realPackDraws',
]);
const FAST_BOOT_SUMMARY_FIELDS = Object.freeze([
  ['START_SCREEN', 'bootToStartScreenMs'],
  ['INTRO_VIDEO', 'bootToIntroVideoMs'],
  ['MAIN_MENU', 'bootToMainMenuMs'],
  ['IN_GAME', 'bootToInGameMs'],
]);
const PERF_SUBSOURCE_PROPS = Object.freeze([
  'stats',
  'perfStats',
  'perf',
  'pacingStats',
  'pacing',
  'frameBudget',
  'budget',
  'frameStats',
  'frames',
  'gpuStats',
  'gpu',
  'drawStats',
  'swapchainStats',
  'swapchain',
  'memoryStats',
  'memory',
  'vramStats',
  'vram',
  'resourceTableStats',
  'resourceTable',
  'bindGroupStats',
  'renderStateStats',
  'ioStats',
  'io',
  'httpfsStats',
  'mailboxStats',
  'mailbox',
  'metrics',
  'frameBreakdown',
  'timing',
  'frameTiming',
]);
const IO_ONLY_SUBSOURCE_PROPS = Object.freeze([
  'ioStats',
  'httpfsStats',
  'mailboxStats',
  'mailbox',
]);
const AUDIO_RING_SUBSOURCE_PROPS = Object.freeze([
  'stats',
  'audioStats',
  'audio',
  'audioRing',
  'audioRingTelemetry',
  'metrics',
]);
const AUDIO_STATS_SUBSOURCE_PROPS = Object.freeze(['stats', 'audioStats', 'audio']);
const LOADER_SUBSOURCE_PROPS = Object.freeze([
  'metrics',
  'stats',
  'pthread',
  'pthreads',
  'pthreadStats',
  'manifest',
  'programManifest',
  'bootManifest',
  'status',
  'serverStatus',
]);
const INDIRECT_DISPATCH_LABEL_RE = /\bindirect[_ -]?dispatch\s*[:=]\s*(shard|table)\b/i;
const SHARD_DISPATCH_LABEL_RE = /\bshard[_ -]?dispatch\b/i;
const EMPTY_PANEL_PATCH = Object.freeze({});
const EMPTY_PERF_RESULT = Object.freeze({
  updated: false,
  panelFieldUpdated: false,
  panelPatch: EMPTY_PANEL_PATCH,
  recordedDetailedFrame: false,
});

function fillPlainSources(data, propNames, out, includeRoot = true) {
  out.length = 0;
  if (includeRoot && data && typeof data === 'object' && !Array.isArray(data)) {
    out.push(data);
  }
  for (let i = 0; i < propNames.length; i += 1) {
    const item = data[propNames[i]];
    if (item && typeof item === 'object' && !Array.isArray(item)) {
      out.push(item);
    }
  }
  return out;
}

/**
 * Checks whether an unlabeled `type: 'stats'` payload matches audio stats shape.
 */
export function looksLikeAudioStatsPayload(data) {
  const src = data && typeof data.stats === 'object' && data.stats ? data.stats : data;
  if (!src || typeof src !== 'object') {
    return false;
  }
  return (
    'outputState' in src ||
    'framesDrained' in src ||
    'drainedFrames' in src ||
    'underruns' in src ||
    'overruns' in src ||
    'overflows' in src
  );
}

/**
 * Creates the worker message router, perf/IO/audio/loader telemetry ingestion,
 * fast-boot milestone tracker, and boot log ingestion controller.
 */
export function createWorkerTelemetryRouter({
  windowObj,
  hud,
  perfMonitor,
  bootTracer,
  splashOverlay,
  gpuBootPanel,
  now,
  bootStartedAtMs,
  isHudHidden,
  resolveHudTargets,
  resolveSanitizedPreferredShaderPackUrl,
  state,
  actions,
}) {
  let lastJsHeapSampleAtMs = -Infinity;
  let jsHeapNotifiedToHud = false;
  let lastFramePresentedForwardAtMs = -Infinity;
  let lastFramePresentedForwardedDraws = -1;
  let lastFramePresentedForwardedErrors = -1;
  let lastFramePresentedForwardedVisible = false;
  const perfSourcesScratch = [];
  const ioOnlySourcesScratch = [];
  const audioRingSourcesScratch = [];
  const audioStatsSourcesScratch = [];
  const loaderSourcesScratch = [];
  const singleSourceScratch = [null];

  function pickRealPackDrawsFromSingle(data) {
    singleSourceScratch[0] = data;
    const field = pickFirstDefinedField(singleSourceScratch, REAL_PACK_DRAW_KEYS);
    singleSourceScratch[0] = null;
    return field;
  }

  function ingestPerfAndIoTelemetry(
    data,
    { notifyHud = true, updatePanel = true, allowLanesAlias = false } = {}
  ) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return EMPTY_PERF_RESULT;
    }

    const perfTelemetry = state.perfTelemetry;
    const sources = fillPlainSources(data, PERF_SUBSOURCE_PROPS, perfSourcesScratch, true);

    let updated = false;
    let frameBudgetUpdated = false;
    let memoryUpdated = false;
    let mailboxUpdated = false;
    let panelFieldUpdated = false;
    let panelPatch = null;
    function setPanelField(key, val) {
      if (panelPatch === null) {
        panelPatch = {};
      }
      panelPatch[key] = val;
      panelFieldUpdated = true;
    }

    // 1. Feed detailed per-stage frame timing into PerfMonitor.recordDetailedFrame() (W287).
    const frameMsField = pickFirstDefinedField(sources, FRAME_MS_KEYS);
    const ioWaitMsField = pickFirstDefinedField(sources, IO_WAIT_MS_KEYS);
    const shaderCompileMsField = pickFirstDefinedField(sources, SHADER_COMPILE_MS_KEYS);
    const gpuMsField = pickFirstDefinedField(sources, GPU_MS_KEYS);
    const cpuMsField = pickFirstDefinedField(sources, CPU_MS_KEYS);

    const parsedFrameMs = frameMsField.found
      ? sanitizeNonNegativeFiniteNumber(frameMsField.value)
      : null;
    const parsedIoWaitMs = ioWaitMsField.found
      ? sanitizeNonNegativeFiniteNumber(ioWaitMsField.value)
      : null;
    const parsedShaderCompileMs = shaderCompileMsField.found
      ? sanitizeNonNegativeFiniteNumber(shaderCompileMsField.value)
      : null;
    const parsedGpuMs = gpuMsField.found ? sanitizeNonNegativeFiniteNumber(gpuMsField.value) : null;
    const parsedCpuMs = cpuMsField.found ? sanitizeNonNegativeFiniteNumber(cpuMsField.value) : null;

    let perfSnap = null;
    let recordedDetailedFrame = false;
    const hasDetailedFrameTiming =
      parsedFrameMs !== null ||
      parsedIoWaitMs !== null ||
      parsedShaderCompileMs !== null ||
      parsedGpuMs !== null ||
      parsedCpuMs !== null;

    if (
      hasDetailedFrameTiming &&
      perfMonitor &&
      typeof perfMonitor.recordDetailedFrame === 'function'
    ) {
      try {
        const sample = {};
        if (parsedFrameMs !== null) sample.frameMs = parsedFrameMs;
        if (parsedIoWaitMs !== null) sample.ioWaitMs = parsedIoWaitMs;
        if (parsedShaderCompileMs !== null) sample.shaderCompileMs = parsedShaderCompileMs;
        if (parsedGpuMs !== null) sample.gpuMs = parsedGpuMs;
        if (parsedCpuMs !== null) sample.cpuMs = parsedCpuMs;
        perfMonitor.recordDetailedFrame(sample);
        recordedDetailedFrame = true;
        if (typeof perfMonitor.getSnapshot === 'function') {
          perfSnap = perfMonitor.getSnapshot();
        }
      } catch {
        // PerfMonitor errors must never interrupt worker telemetry.
      }
    }

    // 2. 30 FPS compliance rate & dominant bottleneck (explicit or derived from PerfMonitor).
    const complianceField = pickFirstDefinedField(sources, COMPLIANCE_KEYS);
    if (complianceField.found) {
      const rate = sanitizeUnitInterval(complianceField.value);
      if (rate !== null) {
        perfTelemetry.fps30ComplianceRate = rate;
        setPanelField('fps30ComplianceRate', rate);
        frameBudgetUpdated = true;
        updated = true;
      }
    } else if (perfSnap && typeof perfSnap.fps30ComplianceRate === 'number') {
      const rate = sanitizeUnitInterval(perfSnap.fps30ComplianceRate);
      if (rate !== null) {
        perfTelemetry.fps30ComplianceRate = rate;
        setPanelField('fps30ComplianceRate', rate);
        frameBudgetUpdated = true;
        updated = true;
      }
    }

    const bottleneckField = pickFirstDefinedField(sources, BOTTLENECK_KEYS);
    if (bottleneckField.found) {
      const bottleneck = normalizeDominantBottleneck(bottleneckField.value);
      if (bottleneck !== null) {
        perfTelemetry.dominantBottleneck = bottleneck;
        frameBudgetUpdated = true;
        updated = true;
      }
    } else if (perfSnap && typeof perfSnap.dominantBottleneck === 'string') {
      const bottleneck = normalizeDominantBottleneck(perfSnap.dominantBottleneck);
      if (bottleneck !== null) {
        perfTelemetry.dominantBottleneck = bottleneck;
        frameBudgetUpdated = true;
        updated = true;
      }
    }

    // 3. Frame jitter (ms).
    const jitterField = pickFirstDefinedField(sources, JITTER_KEYS);
    if (jitterField.found) {
      const jitter = sanitizeNonNegativeFiniteNumber(jitterField.value);
      if (jitter !== null) {
        perfTelemetry.frameJitterMs = jitter;
        setPanelField('frameJitterMs', jitter);
        updated = true;
      }
    }

    // 4. VRAM budget utilization ([0, 1]).
    const vramField = pickFirstDefinedField(sources, VRAM_UTIL_KEYS);
    if (vramField.found) {
      const util = sanitizeUnitInterval(vramField.value);
      if (util !== null) {
        perfTelemetry.vramBudgetUtilization = util;
        setPanelField('vramBudgetUtilization', util);
        updated = true;
      }
    } else {
      const vramUsedField = pickFirstDefinedField(sources, VRAM_USED_KEYS);
      const vramBudgetField = pickFirstDefinedField(sources, VRAM_BUDGET_KEYS);
      if (vramUsedField.found && vramBudgetField.found) {
        const used = sanitizeNonNegativeFiniteNumber(vramUsedField.value);
        const budget = sanitizeNonNegativeFiniteNumber(vramBudgetField.value);
        if (used !== null && budget !== null && budget > 0) {
          const util = sanitizeUnitInterval(used / budget);
          if (util !== null) {
            perfTelemetry.vramBudgetUtilization = util;
            setPanelField('vramBudgetUtilization', util);
            updated = true;
          }
        }
      }
    }

    // 5. Bind-group cache hit rate ([0, 1]).
    const bgHitField = pickFirstDefinedField(sources, BG_HIT_RATE_KEYS);
    if (bgHitField.found) {
      const hitRate = sanitizeUnitInterval(bgHitField.value);
      if (hitRate !== null) {
        perfTelemetry.bindGroupHitRate = hitRate;
        setPanelField('bindGroupHitRate', hitRate);
        updated = true;
      }
    } else {
      const bgHitsField = pickFirstDefinedField(sources, BG_HITS_KEYS);
      const bgMissesField = pickFirstDefinedField(sources, BG_MISSES_KEYS);
      if (bgHitsField.found && bgMissesField.found) {
        const hits = sanitizeNonNegativeFiniteNumber(bgHitsField.value);
        const misses = sanitizeNonNegativeFiniteNumber(bgMissesField.value);
        if (hits !== null && misses !== null && hits + misses > 0) {
          const hitRate = sanitizeUnitInterval(hits / (hits + misses));
          if (hitRate !== null) {
            perfTelemetry.bindGroupHitRate = hitRate;
            setPanelField('bindGroupHitRate', hitRate);
            updated = true;
          }
        }
      }
    }

    // 6. JS heap memory stats (explicit payload or performance.memory fallback).
    const heapUsedMbField = pickFirstDefinedField(sources, HEAP_USED_MB_KEYS);
    const heapTotalMbField = pickFirstDefinedField(sources, HEAP_TOTAL_MB_KEYS);
    const heapUsedBytesField = pickFirstDefinedField(sources, HEAP_USED_BYTES_KEYS);
    const heapTotalBytesField = pickFirstDefinedField(sources, HEAP_TOTAL_BYTES_KEYS);

    let sawExplicitMemory = false;
    if (heapUsedMbField.found) {
      sawExplicitMemory = true;
      const usedMb = sanitizeNonNegativeFiniteNumber(heapUsedMbField.value);
      if (usedMb !== null) {
        perfTelemetry.jsHeapUsedMb = usedMb;
        if (usedMb > 0) {
          perfTelemetry.jsHeapUsedBytes = Math.round(usedMb * BYTES_PER_MIB);
        }
        setPanelField('jsHeapUsedMb', usedMb);
        memoryUpdated = true;
        updated = true;
      }
    } else if (heapUsedBytesField.found) {
      const usedBytes = sanitizeNonNegativeFiniteNumber(heapUsedBytesField.value);
      // Treat 0-byte worker reports as missing performance.memory so main-thread sampling still runs.
      if (usedBytes !== null && usedBytes > 0) {
        sawExplicitMemory = true;
        const usedMb = Math.round((usedBytes / BYTES_PER_MIB) * 100) / 100;
        perfTelemetry.jsHeapUsedBytes = Math.floor(usedBytes);
        perfTelemetry.jsHeapUsedMb = usedMb;
        setPanelField('jsHeapUsedMb', usedMb);
        memoryUpdated = true;
        updated = true;
      }
    }

    if (heapTotalMbField.found) {
      sawExplicitMemory = true;
      const totalMb = sanitizeNonNegativeFiniteNumber(heapTotalMbField.value);
      if (totalMb !== null) {
        perfTelemetry.jsHeapTotalMb = totalMb;
        memoryUpdated = true;
        updated = true;
      }
    } else if (heapTotalBytesField.found) {
      const totalBytes = sanitizeNonNegativeFiniteNumber(heapTotalBytesField.value);
      if (totalBytes !== null && totalBytes > 0) {
        sawExplicitMemory = true;
        perfTelemetry.jsHeapTotalMb = Math.round((totalBytes / BYTES_PER_MIB) * 100) / 100;
        memoryUpdated = true;
        updated = true;
      }
    }

    if (!sawExplicitMemory) {
      const sampleNowMs = now();
      const needsFirstHudNotify = notifyHud && !jsHeapNotifiedToHud;
      const shouldSampleHeap =
        perfTelemetry.jsHeapUsedMb === null ||
        needsFirstHudNotify ||
        sampleNowMs - lastJsHeapSampleAtMs >= JS_HEAP_SAMPLE_THROTTLE_MS ||
        sampleNowMs < lastJsHeapSampleAtMs;
      if (shouldSampleHeap) {
        lastJsHeapSampleAtMs = sampleNowMs;
        const sampledMem = actions.sampleJsHeapMemory();
        if (sampledMem) {
          if (
            typeof sampledMem.jsHeapUsedBytes === 'number' &&
            Number.isFinite(sampledMem.jsHeapUsedBytes) &&
            sampledMem.jsHeapUsedBytes > 0
          ) {
            perfTelemetry.jsHeapUsedBytes = Math.floor(sampledMem.jsHeapUsedBytes);
          } else if (
            typeof sampledMem.jsHeapUsedMb === 'number' &&
            Number.isFinite(sampledMem.jsHeapUsedMb) &&
            sampledMem.jsHeapUsedMb > 0
          ) {
            perfTelemetry.jsHeapUsedBytes = Math.round(sampledMem.jsHeapUsedMb * BYTES_PER_MIB);
          }
          if (
            sampledMem.jsHeapUsedMb !== null &&
            (sampledMem.jsHeapUsedMb !== perfTelemetry.jsHeapUsedMb || needsFirstHudNotify)
          ) {
            perfTelemetry.jsHeapUsedMb = sampledMem.jsHeapUsedMb;
            setPanelField('jsHeapUsedMb', sampledMem.jsHeapUsedMb);
            memoryUpdated = true;
            updated = true;
          }
          if (
            sampledMem.jsHeapTotalMb !== null &&
            (sampledMem.jsHeapTotalMb !== perfTelemetry.jsHeapTotalMb || needsFirstHudNotify)
          ) {
            perfTelemetry.jsHeapTotalMb = sampledMem.jsHeapTotalMb;
            memoryUpdated = true;
            updated = true;
          }
          if (notifyHud && memoryUpdated) {
            jsHeapNotifiedToHud = true;
          }
        }
      }
    }

    // 7. HTTPFS I/O mailbox lane count (W260/W294).
    const mailboxKeys = allowLanesAlias ? MAILBOX_LANES_WITH_ALIAS_KEYS : MAILBOX_LANES_KEYS;
    let mailboxField = pickFirstDefinedField(sources, mailboxKeys);
    if (!mailboxField.found && !allowLanesAlias) {
      const ioOnlySources = fillPlainSources(data, IO_ONLY_SUBSOURCE_PROPS, ioOnlySourcesScratch, false);
      if (ioOnlySources.length > 0) {
        mailboxField = pickFirstDefinedField(ioOnlySources, LANES_ONLY_KEYS);
      }
      ioOnlySourcesScratch.length = 0;
    }
    perfSourcesScratch.length = 0;

    if (mailboxField.found) {
      const lanes = sanitizePositiveInt(mailboxField.value);
      if (lanes !== null) {
        perfTelemetry.mailboxLanes = lanes;
        setPanelField('mailboxLanes', lanes);
        mailboxUpdated = true;
        updated = true;
      }
    }

    // 8. Forward cleanly to HudController (W289) with defensive feature checks.
    if (updated && notifyHud) {
      const hudTargets = resolveHudTargets();
      if (hudTargets.length > 0) {
        const frameBudgetPayload = frameBudgetUpdated ? {} : null;
        if (frameBudgetPayload) {
          if (perfTelemetry.fps30ComplianceRate !== null) {
            frameBudgetPayload.fps30ComplianceRate = perfTelemetry.fps30ComplianceRate;
          }
          if (perfTelemetry.dominantBottleneck !== null) {
            frameBudgetPayload.dominantBottleneck = perfTelemetry.dominantBottleneck;
          }
        }

        const memoryPayload = memoryUpdated ? {} : null;
        if (memoryPayload) {
          if (perfTelemetry.jsHeapUsedMb !== null) {
            memoryPayload.jsHeapUsedMb = perfTelemetry.jsHeapUsedMb;
          }
          if (perfTelemetry.jsHeapTotalMb !== null) {
            memoryPayload.jsHeapTotalMb = perfTelemetry.jsHeapTotalMb;
          }
        }

        const perfPayload = {};
        if (perfTelemetry.fps30ComplianceRate !== null) {
          perfPayload.fps30ComplianceRate = perfTelemetry.fps30ComplianceRate;
        }
        if (perfTelemetry.dominantBottleneck !== null) {
          perfPayload.dominantBottleneck = perfTelemetry.dominantBottleneck;
        }
        if (perfTelemetry.frameJitterMs !== null) {
          perfPayload.frameJitterMs = perfTelemetry.frameJitterMs;
        }
        if (perfTelemetry.jsHeapUsedMb !== null) {
          perfPayload.jsHeapUsedMb = perfTelemetry.jsHeapUsedMb;
        }
        if (perfTelemetry.jsHeapTotalMb !== null) {
          perfPayload.jsHeapTotalMb = perfTelemetry.jsHeapTotalMb;
        }
        if (perfTelemetry.vramBudgetUtilization !== null) {
          perfPayload.vramBudgetUtilization = perfTelemetry.vramBudgetUtilization;
        }
        if (perfTelemetry.bindGroupHitRate !== null) {
          perfPayload.bindGroupHitRate = perfTelemetry.bindGroupHitRate;
        }
        if (perfTelemetry.mailboxLanes !== null) {
          perfPayload.mailboxLanes = perfTelemetry.mailboxLanes;
        }
        if (perfSnap && perfSnap.frames && typeof perfSnap.frames === 'object') {
          if (
            typeof perfSnap.frames.fps === 'number' &&
            Number.isFinite(perfSnap.frames.fps) &&
            perfSnap.frames.fps > 0
          ) {
            perfPayload.fps = perfSnap.frames.fps;
          }
          if (
            typeof perfSnap.frames.onePercentLowFps === 'number' &&
            Number.isFinite(perfSnap.frames.onePercentLowFps) &&
            perfSnap.frames.onePercentLowFps > 0
          ) {
            perfPayload.onePercentLowFps = perfSnap.frames.onePercentLowFps;
          }
          if (
            typeof perfSnap.frames.p99FrameMs === 'number' &&
            Number.isFinite(perfSnap.frames.p99FrameMs) &&
            perfSnap.frames.p99FrameMs > 0
          ) {
            perfPayload.p99FrameMs = perfSnap.frames.p99FrameMs;
          }
        }

        for (let i = 0; i < hudTargets.length; i += 1) {
          const target = hudTargets[i];
          if (!target || typeof target !== 'object') {
            continue;
          }
          if (frameBudgetUpdated && typeof target.setFrameBudgetStats === 'function') {
            try {
              target.setFrameBudgetStats(frameBudgetPayload);
            } catch {
              // Optional HUD hooks must never interrupt telemetry.
            }
          }
          if (memoryUpdated && typeof target.setMemoryStats === 'function') {
            try {
              target.setMemoryStats(memoryPayload);
            } catch {
              // Optional HUD hooks must never interrupt telemetry.
            }
          }
          if (
            mailboxUpdated &&
            perfTelemetry.mailboxLanes !== null &&
            typeof target.setIoMailboxLanes === 'function'
          ) {
            try {
              target.setIoMailboxLanes(perfTelemetry.mailboxLanes);
            } catch {
              // Optional HUD hooks must never interrupt telemetry.
            }
          }
          if (typeof target.updatePerfStats === 'function') {
            try {
              target.updatePerfStats(perfPayload);
            } catch {
              // Optional HUD hooks must never interrupt telemetry.
            }
          }
        }
      }
    }

    // 9. Forward cleanly to GpuBootPanel (W292) when requested.
    if (updatePanel && panelFieldUpdated && gpuBootPanel && panelPatch !== null) {
      actions.safeUpdateGpuBootPanel(panelPatch);
    }

    if (!updated && !recordedDetailedFrame) {
      return EMPTY_PERF_RESULT;
    }
    return {
      updated,
      panelFieldUpdated,
      panelPatch: panelPatch || EMPTY_PANEL_PATCH,
      recordedDetailedFrame,
    };
  }

  function ingestAudioRingTelemetry(data, { allowGenericAttached = false } = {}) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const audioRingTelemetry = state.audioRingTelemetry;
    const sources = fillPlainSources(
      data,
      AUDIO_RING_SUBSOURCE_PROPS,
      audioRingSourcesScratch,
      true
    );
    let updated = false;

    const attachedKeys = allowGenericAttached
      ? AUDIO_RING_ATTACHED_WITH_GENERIC_KEYS
      : AUDIO_RING_ATTACHED_KEYS;
    const attachedField = pickFirstDefinedField(sources, attachedKeys);
    let sawAttached = null;
    if (attachedField.found) {
      if (typeof attachedField.value === 'boolean') {
        sawAttached = attachedField.value;
      } else if (typeof attachedField.value === 'string') {
        sawAttached = parseBooleanQueryFlag(attachedField.value);
      }
      if (sawAttached !== null) {
        audioRingTelemetry.audioRingAttached = sawAttached;
        updated = true;
      }
    }

    const reasonField = pickFirstDefinedField(sources, AUDIO_RING_REASON_KEYS);
    let sawReason = null;
    if (reasonField.found && typeof reasonField.value === 'string') {
      const cleanReason = sanitizeDiagnosticText(reasonField.value, 64);
      if (cleanReason) {
        sawReason = cleanReason;
        audioRingTelemetry.audioRingLastReason = cleanReason;
        updated = true;
      }
    }

    const attemptsField = pickFirstDefinedField(sources, AUDIO_RING_ATTEMPTS_KEYS);
    const retryField = pickFirstDefinedField(sources, AUDIO_RING_RETRY_KEYS);
    audioRingSourcesScratch.length = 0;

    if (attemptsField.found) {
      const parsedAttempts = toNonNegativeInt(attemptsField.value, null);
      if (parsedAttempts !== null) {
        audioRingTelemetry.audioRingAttachAttempts = Math.max(
          audioRingTelemetry.audioRingAttachAttempts,
          parsedAttempts
        );
        updated = true;
      }
    } else if (retryField.found) {
      const parsedRetries = toNonNegativeInt(retryField.value, null);
      if (parsedRetries !== null) {
        const minAttempts =
          sawAttached === true || sawReason !== null || parsedRetries > 0
            ? parsedRetries + (sawAttached === true || sawReason !== null ? 1 : 0)
            : 0;
        audioRingTelemetry.audioRingAttachAttempts = Math.max(
          audioRingTelemetry.audioRingAttachAttempts,
          minAttempts
        );
        updated = true;
      }
    } else if (sawAttached === true && audioRingTelemetry.audioRingAttachAttempts === 0) {
      audioRingTelemetry.audioRingAttachAttempts = 1;
    }

    return updated;
  }

  function handleAudioStatsMessage(data) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const audioTelemetry = state.audioTelemetry;
    const sources = fillPlainSources(
      data,
      AUDIO_STATS_SUBSOURCE_PROPS,
      audioStatsSourcesScratch,
      true
    );
    audioTelemetry.hasReceivedStats = true;
    ingestAudioRingTelemetry(data, { allowGenericAttached: false });

    const outputStateField = pickFirstDefinedField(sources, AUDIO_OUTPUT_STATE_KEYS);
    if (outputStateField.found) {
      audioTelemetry.outputState = normalizeAudioOutputState(outputStateField.value);
    }

    const framesDrainedField = pickFirstDefinedField(sources, AUDIO_FRAMES_DRAINED_KEYS);
    let nextFramesDrained = framesDrainedField.found
      ? toSafeNonNegativeInt(framesDrainedField.value, 0)
      : null;
    if (audioTelemetry.outputState === 'running' || audioTelemetry.outputState === 'active') {
      const guestFramesField = pickFirstDefinedField(sources, AUDIO_GUEST_FRAMES_DRAINED_KEYS);
      if (guestFramesField.found) {
        const guestDrained = toSafeNonNegativeInt(guestFramesField.value, 0);
        if (guestDrained > 0 || nextFramesDrained === null) {
          nextFramesDrained = guestDrained;
        }
      }
    }
    if (nextFramesDrained !== null) {
      audioTelemetry.framesDrained = nextFramesDrained;
    }

    const underrunsField = pickFirstDefinedField(sources, AUDIO_UNDERRUNS_KEYS);
    if (underrunsField.found) {
      audioTelemetry.underruns = toSafeNonNegativeInt(underrunsField.value, 0);
    }

    const overrunsField = pickFirstDefinedField(sources, AUDIO_OVERRUNS_KEYS);
    audioStatsSourcesScratch.length = 0;
    if (overrunsField.found) {
      audioTelemetry.overruns = toSafeNonNegativeInt(overrunsField.value, 0);
    }

    const audioStatsPayload = Object.freeze({
      type: 'audio-stats',
      outputState: audioTelemetry.outputState,
      framesDrained: audioTelemetry.framesDrained,
      underruns: audioTelemetry.underruns,
      overruns: audioTelemetry.overruns,
    });

    if (state.session) {
      invokeFirstHook(state.session, SESSION_AUDIO_HOOKS, audioStatsPayload);
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      const handled = invokeFirstHook(target, HUD_AUDIO_HOOKS, audioStatsPayload);
      if (!handled && target === hud && typeof target.updateMetrics === 'function') {
        try {
          target.updateMetrics({
            audioStats: audioStatsPayload,
            audioOutputState: audioStatsPayload.outputState,
            framesDrained: audioStatsPayload.framesDrained,
            audioUnderruns: audioStatsPayload.underruns,
            audioOverruns: audioStatsPayload.overruns,
          });
        } catch {
          // Ignore HUD metrics errors.
        }
      }
    }

    return true;
  }

  function normalizeRuntimeDiagnosticsPayload(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return null;
    }
    const next = Object.assign({}, raw);
    const bridgeStats =
      next.bridge_stats && typeof next.bridge_stats === 'object' && !Array.isArray(next.bridge_stats)
        ? next.bridge_stats
        : next.bridgeStats && typeof next.bridgeStats === 'object' && !Array.isArray(next.bridgeStats)
          ? next.bridgeStats
          : null;
    if (bridgeStats && !next.bridge_stats) {
      next.bridge_stats = bridgeStats;
    }
    if (!next.texture_budget && next.textureBudget && typeof next.textureBudget === 'object') {
      next.texture_budget = next.textureBudget;
    }
    if (!next.binding_fallbacks && next.bindingFallbacks && typeof next.bindingFallbacks === 'object') {
      next.binding_fallbacks = next.bindingFallbacks;
    }
    if (!next.gpu_drop_table && next.gpuDropTable && typeof next.gpuDropTable === 'object') {
      next.gpu_drop_table = next.gpuDropTable;
    }
    if (!next.ro_pack) {
      const rp =
        (next.roPack && typeof next.roPack === 'object' ? next.roPack : null) ||
        (bridgeStats && bridgeStats.ro_pack && typeof bridgeStats.ro_pack === 'object'
          ? bridgeStats.ro_pack
          : null);
      if (rp) next.ro_pack = rp;
    }
    if (!next.st_spill) {
      const ss =
        (next.stSpill && typeof next.stSpill === 'object' ? next.stSpill : null) ||
        (bridgeStats && bridgeStats.st_spill && typeof bridgeStats.st_spill === 'object'
          ? bridgeStats.st_spill
          : null);
      if (ss) next.st_spill = ss;
    }
    if (next.rect_list === undefined || next.rect_list === null) {
      if (next.rectList !== undefined && next.rectList !== null) {
        next.rect_list = next.rectList;
      } else if (
        bridgeStats &&
        bridgeStats.rect_list_expanded &&
        typeof bridgeStats.rect_list_expanded === 'object'
      ) {
        const rl = Object.assign({}, bridgeStats.rect_list_expanded);
        if (
          rl.pipelines === undefined &&
          typeof rl.pipeline_states === 'number' &&
          Number.isFinite(rl.pipeline_states)
        ) {
          rl.pipelines = rl.pipeline_states;
        }
        next.rect_list = Object.freeze(rl);
      }
    } else if (
      next.rect_list &&
      typeof next.rect_list === 'object' &&
      !Array.isArray(next.rect_list) &&
      next.rect_list.pipelines === undefined &&
      typeof next.rect_list.pipeline_states === 'number' &&
      Number.isFinite(next.rect_list.pipeline_states)
    ) {
      next.rect_list = Object.freeze(
        Object.assign({}, next.rect_list, { pipelines: next.rect_list.pipeline_states })
      );
    }
    if (!next.layout_over_limit && next.layoutOverLimit !== undefined && next.layoutOverLimit !== null) {
      next.layout_over_limit = next.layoutOverLimit;
    }
    if (!next.shader_module_lru && next.shaderModuleLru && typeof next.shaderModuleLru === 'object') {
      next.shader_module_lru = next.shaderModuleLru;
    }
    if (!next.swapchain_probe && next.swapchainProbe && typeof next.swapchainProbe === 'object') {
      next.swapchain_probe = next.swapchainProbe;
    }
    if (next.dstorage && typeof next.dstorage === 'object' && !Array.isArray(next.dstorage)) {
      const ds = next.dstorage;
      const needReq = ds.bcpack_requests === undefined && ds.bcpackRequests !== undefined;
      const needDec = ds.bcpack_decoded === undefined && ds.bcpackDecoded !== undefined;
      if (needReq || needDec) {
        const normalizedDs = Object.assign({}, ds);
        if (needReq) normalizedDs.bcpack_requests = ds.bcpackRequests;
        if (needDec) normalizedDs.bcpack_decoded = ds.bcpackDecoded;
        next.dstorage = Object.freeze(normalizedDs);
      }
    }
    return Object.freeze(next);
  }

  function ingestIoWorkerTelemetry(data) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    let updated = false;
    const rawIo =
      (data.ioWorkerStats && typeof data.ioWorkerStats === 'object' ? data.ioWorkerStats : null) ||
      (data.ioStats && typeof data.ioStats === 'object' ? data.ioStats : null) ||
      (typeof data.type === 'string' &&
      IO_TELEMETRY_MESSAGE_TYPES.has(data.type) &&
      data.stats &&
      typeof data.stats === 'object'
        ? data.stats
        : null);
    if (rawIo || typeof data.mailboxAttached === 'boolean') {
      const prev =
        state.latestIoWorkerStats && typeof state.latestIoWorkerStats === 'object'
          ? state.latestIoWorkerStats
          : {};
      const next = Object.assign({}, prev, rawIo || {});
      if (typeof data.mailboxAttached === 'boolean') {
        next.mailboxAttached = data.mailboxAttached;
      } else if (typeof next.mailboxAttached !== 'boolean') {
        next.mailboxAttached = false;
      }
      if (
        typeof data.mailboxLanes === 'number' &&
        Number.isFinite(data.mailboxLanes) &&
        data.mailboxLanes >= 0
      ) {
        next.mailboxLanes = Math.floor(data.mailboxLanes);
      }
      state.latestIoWorkerStats = Object.freeze(next);
      updated = true;
    }
    const rawRtDiag =
      data.runtimeDiagnostics && typeof data.runtimeDiagnostics === 'object'
        ? data.runtimeDiagnostics
        : data.type === 'runtime-diagnostics'
          ? data
          : null;
    if (rawRtDiag) {
      const normalized = normalizeRuntimeDiagnosticsPayload(rawRtDiag);
      if (normalized) {
        state.latestRuntimeDiagnostics = normalized;
        updated = true;
      }
    }
    return updated;
  }

  function ingestLoaderTelemetry(data, { notify = true, parseLabel = true } = {}) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const loaderTelemetry = state.loaderTelemetry;
    const sources = fillPlainSources(data, LOADER_SUBSOURCE_PROPS, loaderSourcesScratch, true);
    let updated = false;

    const dispatchField = pickFirstDefinedField(sources, INDIRECT_DISPATCH_KEYS);
    if (dispatchField.found) {
      loaderTelemetry.indirectDispatch = normalizeIndirectDispatch(dispatchField.value);
      updated = true;
    } else if (
      parseLabel &&
      typeof data.label === 'string' &&
      loaderTelemetry.indirectDispatch === 'unknown'
    ) {
      const m = INDIRECT_DISPATCH_LABEL_RE.exec(data.label);
      if (m) {
        loaderTelemetry.indirectDispatch = normalizeIndirectDispatch(m[1]);
        updated = true;
      } else if (SHARD_DISPATCH_LABEL_RE.test(data.label)) {
        loaderTelemetry.indirectDispatch = 'shard';
        updated = true;
      }
    }

    const spawnedField = pickFirstDefinedField(sources, PTHREAD_SPAWNED_KEYS);
    if (spawnedField.found) {
      loaderTelemetry.pthreadSpawnedCount = toSafeNonNegativeInt(spawnedField.value, 0);
      updated = true;
    }

    const activeField = pickFirstDefinedField(sources, PTHREAD_ACTIVE_KEYS);
    if (activeField.found) {
      loaderTelemetry.pthreadActiveCount = toSafeNonNegativeInt(activeField.value, 0);
      updated = true;
    }

    const peakField = pickFirstDefinedField(sources, PTHREAD_PEAK_KEYS);
    if (peakField.found) {
      loaderTelemetry.pthreadPeakCount = toSafeNonNegativeInt(peakField.value, 0);
      if (loaderTelemetry.pthreadActiveCount > loaderTelemetry.pthreadPeakCount) {
        loaderTelemetry.pthreadPeakCount = loaderTelemetry.pthreadActiveCount;
      }
      updated = true;
    } else if (activeField.found) {
      loaderTelemetry.pthreadPeakCount = Math.max(
        loaderTelemetry.pthreadPeakCount,
        loaderTelemetry.pthreadActiveCount
      );
    }

    const queueDepthField = pickFirstDefinedField(sources, PTHREAD_QUEUE_DEPTH_KEYS);
    if (queueDepthField.found) {
      loaderTelemetry.pthreadLoadQueueDepth = toSafeNonNegativeInt(queueDepthField.value, 0);
      updated = true;
    }

    const preferredPackField = pickFirstDefinedField(sources, PREFERRED_SHADER_PACK_KEYS);
    loaderSourcesScratch.length = 0;
    if (preferredPackField.found) {
      const cleanUrl = sanitizeTelemetryUrl(preferredPackField.value);
      if (cleanUrl) {
        loaderTelemetry.preferredShaderPackUrl = cleanUrl;
        updated = true;
      }
    }

    if (updated && notify) {
      const loaderStatsPayload = Object.freeze({
        type: 'loader-stats',
        indirectDispatch: loaderTelemetry.indirectDispatch,
        pthreadSpawnedCount: loaderTelemetry.pthreadSpawnedCount,
        pthreadActiveCount: loaderTelemetry.pthreadActiveCount,
        pthreadPeakCount: loaderTelemetry.pthreadPeakCount,
        pthreadLoadQueueDepth: loaderTelemetry.pthreadLoadQueueDepth,
        preferredShaderPackUrl: resolveSanitizedPreferredShaderPackUrl(),
      });

      if (state.session) {
        invokeFirstHook(state.session, SESSION_LOADER_HOOKS, loaderStatsPayload);
      }

      const hudTargets = resolveHudTargets();
      for (let i = 0; i < hudTargets.length; i += 1) {
        invokeFirstHook(hudTargets[i], HUD_LOADER_HOOKS, loaderStatsPayload);
      }
    }

    const perfRes = ingestPerfAndIoTelemetry(data, { notifyHud: notify, updatePanel: notify });
    if (perfRes.updated) {
      updated = true;
    }
    if (ingestAudioRingTelemetry(data, { allowGenericAttached: false })) {
      updated = true;
    }
    if (ingestIoWorkerTelemetry(data)) {
      updated = true;
    }

    return updated;
  }

  function syncPerfPhaseForFastBootMilestone(milestone) {
    if (!perfMonitor || typeof perfMonitor.setPhase !== 'function') {
      return;
    }
    let nextPhase = null;
    if (milestone === 'START_SCREEN' || milestone === 'MAIN_MENU') {
      nextPhase = PERF_PHASES.MENU;
    } else if (milestone === 'IN_GAME') {
      nextPhase = PERF_PHASES.GAMEPLAY;
    }
    if (!nextPhase) {
      return;
    }
    try {
      perfMonitor.setPhase(nextPhase);
    } catch {
      // Telemetry phase updates must never disrupt boot.
    }
  }

  function syncFastBootMilestonesFromTracer() {
    if (!bootTracer || typeof bootTracer.getSummary !== 'function') {
      return;
    }
    try {
      const summary = bootTracer.getSummary();
      if (!summary || typeof summary !== 'object') {
        return;
      }
      for (let i = 0; i < FAST_BOOT_SUMMARY_FIELDS.length; i += 1) {
        const entry = FAST_BOOT_SUMMARY_FIELDS[i];
        const name = entry[0];
        const ms = summary[entry[1]];
        if (typeof ms === 'number' && Number.isFinite(ms) && ms >= 0) {
          const wasUnset = state.fastBootMilestones[name] === null;
          state.fastBootMilestones[name] = ms;
          if (wasUnset) {
            syncPerfPhaseForFastBootMilestone(name);
          }
        }
      }
    } catch {
      // Ignore tracer summary errors.
    }
  }

  function recordFastBootMilestone(rawMilestone, meta = {}) {
    if (state.destroyed) {
      return { ok: false, destroyed: true };
    }
    const milestone = normalizeFastBootMilestone(rawMilestone);
    if (!milestone) {
      return null;
    }
    const safeMeta = meta && typeof meta === 'object' && !Array.isArray(meta) ? meta : {};
    const overwrite = safeMeta.overwrite === true;
    if (state.fastBootMilestones[milestone] !== null && !overwrite) {
      return Object.freeze({
        ok: true,
        milestone,
        elapsedMs: state.fastBootMilestones[milestone],
        alreadyRecorded: true,
      });
    }

    const explicitElapsedMs = sanitizeNonNegativeFiniteNumber(safeMeta.elapsedMs);
    const tracerOpts = {};
    if (explicitElapsedMs !== null) {
      tracerOpts.elapsedMs = explicitElapsedMs;
    }
    if (overwrite) {
      tracerOpts.overwrite = true;
    }
    if (typeof safeMeta.source === 'string' && safeMeta.source.trim().length > 0) {
      tracerOpts.source = sanitizeDiagnosticText(safeMeta.source, 64);
    }
    if (safeMeta.detail !== undefined) {
      tracerOpts.detail = safeMeta.detail;
    }

    let recordedMs = null;
    const methodName = FAST_BOOT_TRACER_METHODS[milestone];
    if (bootTracer && methodName && typeof bootTracer[methodName] === 'function') {
      try {
        const rec = bootTracer[methodName](tracerOpts);
        if (rec && typeof rec === 'object') {
          const candidate =
            rec.elapsedMs ??
            rec.bootToStartScreenMs ??
            rec.bootToIntroVideoMs ??
            rec.bootToMainMenuMs ??
            rec.bootToInGameMs;
          recordedMs = sanitizeNonNegativeFiniteNumber(candidate);
        }
      } catch {
        // Tracer errors must never interrupt boot.
      }
    } else if (bootTracer && typeof bootTracer.markMilestone === 'function') {
      try {
        const rec = bootTracer.markMilestone(milestone, safeMeta);
        if (rec && typeof rec === 'object') {
          recordedMs = sanitizeNonNegativeFiniteNumber(rec.elapsedMs);
        }
      } catch {
        // Ignore stub tracers without fast-boot milestones.
      }
    }

    if (recordedMs === null) {
      syncFastBootMilestonesFromTracer();
      recordedMs = state.fastBootMilestones[milestone];
    }
    if (recordedMs === null) {
      if (explicitElapsedMs !== null) {
        recordedMs = explicitElapsedMs;
      } else {
        const fallbackElapsed = now() - bootStartedAtMs;
        recordedMs =
          Number.isFinite(fallbackElapsed) && fallbackElapsed >= 0 ? fallbackElapsed : 0;
      }
    }

    state.fastBootMilestones[milestone] = recordedMs;
    syncPerfPhaseForFastBootMilestone(milestone);
    const mappedSessionPhase = FAST_BOOT_MILESTONE_TO_SESSION_PHASE[milestone];
    if (mappedSessionPhase && state.session && typeof state.session.recordPhase === 'function') {
      try {
        state.session.recordPhase(mappedSessionPhase);
      } catch {
        // Session phase transitions must never disrupt fast-boot milestone recording.
      }
    }
    actions.notifyAudioRingGuestMilestone(milestone.toLowerCase());

    return Object.freeze({
      ok: true,
      milestone,
      elapsedMs: recordedMs,
      alreadyRecorded: false,
    });
  }

  function ingestAudioRingLogLine(text) {
    if (
      typeof text !== 'string' ||
      text.length === 0 ||
      (text.indexOf('=') === -1 && text.indexOf(':') === -1)
    ) {
      return false;
    }
    const match = AUDIO_RING_ATTACHED_LOG_RE.exec(text);
    if (!match) {
      return false;
    }
    const parsedFlag = parseBooleanQueryFlag(match[1]);
    if (parsedFlag === null) {
      return false;
    }
    const audioRingTelemetry = state.audioRingTelemetry;
    audioRingTelemetry.audioRingAttached = parsedFlag;
    const attemptsMatch = AUDIO_RING_ATTEMPTS_LOG_RE.exec(text);
    const retriesMatch = AUDIO_RING_RETRIES_LOG_RE.exec(text);
    if (attemptsMatch) {
      const parsedAttempts = toNonNegativeInt(attemptsMatch[1], null);
      if (parsedAttempts !== null) {
        audioRingTelemetry.audioRingAttachAttempts = Math.max(
          audioRingTelemetry.audioRingAttachAttempts,
          parsedAttempts
        );
      }
    } else if (retriesMatch) {
      const parsedRetries = toNonNegativeInt(retriesMatch[1], null);
      if (parsedRetries !== null) {
        audioRingTelemetry.audioRingAttachAttempts = Math.max(
          audioRingTelemetry.audioRingAttachAttempts,
          parsedRetries + 1
        );
      }
    } else if (parsedFlag && audioRingTelemetry.audioRingAttachAttempts === 0) {
      audioRingTelemetry.audioRingAttachAttempts = 1;
    }
    if (parsedFlag) {
      audioRingTelemetry.audioRingLastReason = 'ok';
    }
    return true;
  }

  function recordDetectedFastBootMilestones(detectedFastBootMilestones) {
    syncFastBootMilestonesFromTracer();
    for (let i = 0; i < detectedFastBootMilestones.length; i += 1) {
      const milestone = detectedFastBootMilestones[i];
      if (state.fastBootMilestones[milestone] === null) {
        recordFastBootMilestone(milestone, { source: 'boot_log' });
      }
    }
  }

  function feedBootLog(line) {
    if (state.destroyed) {
      return;
    }
    const text = typeof line === 'string' ? line : '';
    if (text) {
      ingestAudioRingLogLine(text);
    }
    const extractedAdapter = text ? extractGpuAdapterFromLogLine(text) : null;
    if (extractedAdapter) {
      actions.recordGpuAdapter(extractedAdapter);
    }
    const logIndicatesVisibleFrame =
      text.length >= 19 &&
      FIRST_VISIBLE_FRAME_LOG_RE.test(text) &&
      !VISIBLE_FRAME_LOG_FAILURE_RE.test(text);
    const detectedFastBootMilestones = text ? detectFastBootMilestonesFromLog(text) : [];

    const bootOrchestrator = state.bootOrchestrator;
    if (bootOrchestrator && typeof bootOrchestrator.feedRuntimeLog === 'function') {
      try {
        bootOrchestrator.feedRuntimeLog(line);
        if (logIndicatesVisibleFrame) {
          actions.notifyFirstVisibleFrame({ source: 'boot_log' });
        }
        recordDetectedFastBootMilestones(detectedFastBootMilestones);
        return;
      } catch {
        // Fall back to direct tracer update.
      }
    }
    if (
      bootTracer &&
      (typeof bootTracer.ingestLogLine === 'function' || typeof bootTracer.ingestLog === 'function')
    ) {
      try {
        if (typeof bootTracer.ingestLogLine === 'function') {
          bootTracer.ingestLogLine(line);
        } else {
          bootTracer.ingestLog(line);
        }
        const summary = bootTracer.getSummary();
        if (splashOverlay && typeof splashOverlay.updateBootState === 'function') {
          splashOverlay.updateBootState(summary);
        }
        if (summary && summary.readyForSplash) {
          actions.notifyFirstPresent({ source: 'boot_log' });
        }
        if (
          logIndicatesVisibleFrame ||
          (summary &&
            typeof summary.firstVisibleFrameMs === 'number' &&
            Number.isFinite(summary.firstVisibleFrameMs))
        ) {
          actions.notifyFirstVisibleFrame({ source: 'boot_log' });
        }
        recordDetectedFastBootMilestones(detectedFastBootMilestones);
      } catch {
        // Tracer errors must never interrupt runtime logs.
      }
    } else {
      if (logIndicatesVisibleFrame) {
        actions.notifyFirstVisibleFrame({ source: 'boot_log' });
      }
      recordDetectedFastBootMilestones(detectedFastBootMilestones);
    }
  }

  /**
   * Loader phase marks (`loader_marks.js`, epoch ms from the coordinator worker) re-based onto this
   * page's `performance.now()` timeline and exposed as `window.__playgta6LoaderMarks` for the browser
   * boot runner's probe.
   */
  function ingestLoaderMarks(data) {
    if (!Array.isArray(data.marks) || !windowObj || typeof windowObj !== 'object') {
      return true;
    }
    const perf = windowObj.performance;
    const origin = perf && Number.isFinite(perf.timeOrigin) ? perf.timeOrigin : 0;
    const events = [];
    for (let i = 0; i < data.marks.length && events.length < 256; i += 1) {
      const m = data.marks[i];
      if (!m || typeof m !== 'object' || typeof m.n !== 'string' || !Number.isFinite(m.t)) {
        continue;
      }
      const e = { n: m.n.slice(0, 48), t_ms: Math.round((m.t - origin) * 10) / 10 };
      for (const key of Object.keys(m)) {
        if (key === 'n' || key === 't') continue;
        const v = m[key];
        if (typeof v === 'number' ? Number.isFinite(v) : typeof v === 'boolean' || typeof v === 'string') {
          e[key] = typeof v === 'string' ? v.slice(0, 64) : v;
        }
      }
      events.push(e);
    }
    try {
      windowObj.__playgta6LoaderMarks = { schema: 1, events };
    } catch {
      // A frozen window global must not break worker message routing.
    }
    return true;
  }

  function handleWorkerMessage(data) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    if (data.type === 'loader-marks') {
      return ingestLoaderMarks(data);
    }
    if (data.type === 'runtime-diagnostics') {
      return ingestIoWorkerTelemetry(data);
    }
    if (data.type === THREAD_STATE_TABLE_MESSAGE_TYPE) {
      startThreadStatePoller(data);
      return true;
    }
    if (data.type === GUEST_RELAUNCH_MESSAGE_TYPE) {
      // XLaunchNewGame of the running title: reload the page, i.e. boot again with the same URL.
      if (shouldRelaunchGuest(windowObj)) {
        feedBootLog('The title relaunched itself (XLaunchNewGame); restarting the boot.');
        try {
          windowObj.location.reload();
        } catch {
          // A page without a reloadable location keeps the stopped boot.
        }
      } else {
        feedBootLog('ERROR: the title kept relaunching itself; not restarting again.');
      }
      return true;
    }
    if (data.type === 'gpu-telemetry') {
      return actions.handleGpuTelemetryMessage(data);
    }
    if (data.type === 'gpu-stats') {
      return actions.handleGpuStatsMessage(data);
    }
    if (typeof data.type === 'string' && PERF_TELEMETRY_MESSAGE_TYPES.has(data.type)) {
      ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: true });
      return true;
    }
    if (typeof data.type === 'string' && IO_TELEMETRY_MESSAGE_TYPES.has(data.type)) {
      ingestIoWorkerTelemetry(data);
      ingestPerfAndIoTelemetry(data, {
        notifyHud: true,
        updatePanel: true,
        allowLanesAlias: true,
      });
      return true;
    }
    if (
      typeof data.type === 'string' &&
      Object.prototype.hasOwnProperty.call(FAST_BOOT_MESSAGE_TYPE_TO_MILESTONE, data.type)
    ) {
      recordFastBootMilestone(FAST_BOOT_MESSAGE_TYPE_TO_MILESTONE[data.type], {
        ...data,
        source: data.source || data.type,
      });
      return true;
    }
    if (
      data.type === 'boot-milestone' ||
      data.type === 'fast-boot-milestone' ||
      data.type === 'milestone'
    ) {
      const targetMilestone = normalizeFastBootMilestone(
        data.milestone ?? data.stage ?? data.name
      );
      if (targetMilestone) {
        recordFastBootMilestone(targetMilestone, {
          ...data,
          source: data.source || data.type,
        });
        return true;
      }
    }
    if (data.type === 'stats') {
      if (
        looksLikeAudioStatsPayload(data) &&
        !('realPackDrawCount' in data) &&
        !('fallbackDrawCount' in data) &&
        !('presentCount' in data) &&
        !(
          data.stats &&
          typeof data.stats === 'object' &&
          ('realPackDrawCount' in data.stats ||
            'fallbackDrawCount' in data.stats ||
            'presentCount' in data.stats)
        )
      ) {
        return handleAudioStatsMessage(data);
      }
      return actions.handleGpuStatsMessage(data);
    }
    if (data.type === 'audio-stats' || data.type === 'audio-telemetry') {
      return handleAudioStatsMessage(data);
    }
    if (typeof data.type === 'string' && AUDIO_RING_MESSAGE_TYPES.has(data.type)) {
      const updated = ingestAudioRingTelemetry(data, { allowGenericAttached: true });
      if (data.type === 'audio-ring-attempt' && !updated) {
        state.audioRingTelemetry.audioRingAttachAttempts += 1;
      }
      if (
        data.type === 'audio-ring-attached' &&
        data.attached !== false &&
        data.audioRingAttached !== false
      ) {
        state.audioRingTelemetry.audioRingAttached = true;
        state.audioRingTelemetry.audioRingAttachAttempts = Math.max(
          state.audioRingTelemetry.audioRingAttachAttempts,
          1
        );
      }
      return true;
    }
    if (typeof data.type === 'string' && SESSION_PHASE_MESSAGE_TYPES.has(data.type)) {
      if (state.session && typeof state.session.recordPhase === 'function') {
        try {
          state.session.recordPhase(data.phase, data.timestampMs);
        } catch {
          // Session phase transitions must never throw out of worker message handling.
        }
      }
      return true;
    }
    if (typeof data.type === 'string' && MEMORY_PRESSURE_MESSAGE_TYPES.has(data.type)) {
      const pressureReason =
        typeof data.reason === 'string' && data.reason.trim().length > 0
          ? data.reason.trim()
          : data.type;
      Promise.resolve(actions.reclaimSoftMemory(pressureReason)).catch(() => {
        // Soft memory reclaim rejections must never surface as unhandled rejections.
      });
      return true;
    }
    if (data.type === 'gpu-validation-error') {
      return actions.handleGpuValidationErrorMessage(data);
    }
    if (data.type === 'splash-frame-presented') {
      return actions.handleSplashFramePresentedMessage(data);
    }
    if (data.type === 'frame-presented') {
      actions.ingestGpuAdapterFromPayload(data);
      const perfRes = ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: false });
      const reportedFrames = toNonNegativeInt(
        data.presentCount ?? data.framesPresented ?? data.frame ?? data.frameCount,
        null
      );
      if (reportedFrames !== null) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames);
        state.gpuTelemetry.presentCount = Math.max(
          state.gpuTelemetry.presentCount,
          reportedFrames
        );
      } else {
        state.wgpuFramesPresented += 1;
        state.gpuTelemetry.presentCount = Math.max(
          state.gpuTelemetry.presentCount,
          state.wgpuFramesPresented
        );
      }
      actions.recordRealWasmPerfUpdate(data, {
        framesPresented: state.wgpuFramesPresented,
        detailedFrameRecorded: Boolean(perfRes && perfRes.recordedDetailedFrame),
      });
      const realPackField = pickRealPackDrawsFromSingle(data);
      if (realPackField.found) {
        state.gpuTelemetry.realPackDrawCount = Math.max(
          state.gpuTelemetry.realPackDrawCount,
          toSafeNonNegativeInt(realPackField.value, 0)
        );
      }
      actions.syncVisibleFrameFromTelemetry(data, {
        source: 'frame-presented',
        deferObserverForward: true,
      });
      const frameFwdNowMs = now();
      const currentVisible = Boolean(state.gpuTelemetry.hasVisibleContent);
      const shouldForwardFrameObservers =
        state.wgpuFramesPresented <= 1 ||
        !isHudHidden() ||
        state.gpuTelemetry.realPackDrawCount !== lastFramePresentedForwardedDraws ||
        state.validationErrorCount !== lastFramePresentedForwardedErrors ||
        currentVisible !== lastFramePresentedForwardedVisible ||
        frameFwdNowMs - lastFramePresentedForwardAtMs >= HIDDEN_HUD_FRAME_METRICS_THROTTLE_MS ||
        frameFwdNowMs < lastFramePresentedForwardAtMs;
      if (shouldForwardFrameObservers) {
        lastFramePresentedForwardAtMs = frameFwdNowMs;
        lastFramePresentedForwardedDraws = state.gpuTelemetry.realPackDrawCount;
        lastFramePresentedForwardedErrors = state.validationErrorCount;
        lastFramePresentedForwardedVisible = currentVisible;
        actions.forwardGpuStatsToObservers(actions.buildGpuStatsPayload(), {
          allowHudMetricsFallback: false,
        });
      }
      if (gpuBootPanel && perfRes.panelFieldUpdated) {
        actions.safeUpdateGpuBootPanel(perfRes.panelPatch);
      }
      return true;
    }
    if (data.type === 'first-present') {
      actions.ingestGpuAdapterFromPayload(data);
      const reportedFrames = toNonNegativeInt(data.framesPresented ?? data.presentCount, null);
      if (reportedFrames !== null) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames);
      } else {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, 1);
      }
      state.gpuTelemetry.presentCount = Math.max(
        state.gpuTelemetry.presentCount,
        state.wgpuFramesPresented
      );
      actions.recordRealWasmPerfUpdate(data, { framesPresented: state.wgpuFramesPresented });
      const realPackField = pickRealPackDrawsFromSingle(data);
      if (realPackField.found) {
        state.gpuTelemetry.realPackDrawCount = Math.max(
          state.gpuTelemetry.realPackDrawCount,
          toSafeNonNegativeInt(realPackField.value, 0)
        );
      }
      actions.notifyFirstPresent({
        source: sanitizeDiagnosticText(data.source || 'wgpu_worker', 64) || 'wgpu_worker',
        frameIndex:
          Number.isInteger(data.frameIndex) && data.frameIndex >= 0 ? data.frameIndex : 0,
        framesPresented: state.wgpuFramesPresented,
      });
      actions.syncVisibleFrameFromTelemetry(data, {
        source: 'first-present',
        deferObserverForward: false,
      });
      return true;
    }
    if (data.type === 'first-visible-frame' || data.type === 'visible-frame') {
      actions.ingestGpuAdapterFromPayload(data);
      const reportedFrames = toNonNegativeInt(data.framesPresented ?? data.presentCount, null);
      if (reportedFrames !== null) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, reportedFrames);
        state.gpuTelemetry.presentCount = Math.max(
          state.gpuTelemetry.presentCount,
          reportedFrames
        );
      }
      actions.recordRealWasmPerfUpdate(data, {
        framesPresented: state.wgpuFramesPresented > 0 ? state.wgpuFramesPresented : null,
      });
      const realPackField = pickRealPackDrawsFromSingle(data);
      if (realPackField.found) {
        state.gpuTelemetry.realPackDrawCount = Math.max(
          state.gpuTelemetry.realPackDrawCount,
          toSafeNonNegativeInt(realPackField.value, 0)
        );
      }
      if (
        data.firstVisibleFrame === false ||
        data.first_visible_frame === false ||
        data.hasVisibleContent === false ||
        data.has_visible_content === false
      ) {
        state.sawExplicitVisibleFrameGate = true;
        return true;
      }
      const rawBlackLoadingMs =
        data.blackLoadingMs !== undefined ? data.blackLoadingMs : data.black_loading_ms;
      const rawFirstVisibleFrameMs =
        data.firstVisibleFrameMs !== undefined
          ? data.firstVisibleFrameMs
          : data.first_visible_frame_ms;
      const rawMaxLuma =
        data.maxLuma !== undefined
          ? data.maxLuma
          : data.max_luma !== undefined
            ? data.max_luma
            : data.lastSampledMaxLuma;
      const rawSuppressedBlackFrames =
        data.suppressedBlackFrames !== undefined
          ? data.suppressedBlackFrames
          : data.suppressed_black_frames;
      const rawProbeErrorCount =
        data.swapchainProbeErrorCount !== undefined
          ? data.swapchainProbeErrorCount
          : data.swapchain_probe_error_count;
      if (typeof rawMaxLuma === 'number' && Number.isFinite(rawMaxLuma) && rawMaxLuma >= 0) {
        state.gpuTelemetry.lastSampledMaxLuma = Math.min(255, Math.floor(rawMaxLuma));
      }
      if (
        typeof rawSuppressedBlackFrames === 'number' &&
        Number.isFinite(rawSuppressedBlackFrames) &&
        rawSuppressedBlackFrames >= 0
      ) {
        state.gpuTelemetry.suppressedBlackFrames = Math.floor(rawSuppressedBlackFrames);
      }
      if (
        typeof rawProbeErrorCount === 'number' &&
        Number.isFinite(rawProbeErrorCount) &&
        rawProbeErrorCount >= 0
      ) {
        state.gpuTelemetry.swapchainProbeErrorCount = Math.floor(rawProbeErrorCount);
      }
      actions.notifyFirstVisibleFrame({
        source: sanitizeDiagnosticText(data.source || data.type, 64) || data.type,
        ...(typeof data.elapsedMs === 'number' &&
        Number.isFinite(data.elapsedMs) &&
        data.elapsedMs >= 0
          ? { elapsedMs: data.elapsedMs }
          : {}),
        ...(typeof rawFirstVisibleFrameMs === 'number' &&
        Number.isFinite(rawFirstVisibleFrameMs) &&
        rawFirstVisibleFrameMs >= 0
          ? { firstVisibleFrameMs: rawFirstVisibleFrameMs }
          : {}),
        ...(typeof rawBlackLoadingMs === 'number' &&
        Number.isFinite(rawBlackLoadingMs) &&
        rawBlackLoadingMs >= 0
          ? { blackLoadingMs: rawBlackLoadingMs }
          : {}),
        ...(typeof rawMaxLuma === 'number' && Number.isFinite(rawMaxLuma) && rawMaxLuma >= 0
          ? { maxLuma: Math.min(255, Math.floor(rawMaxLuma)) }
          : {}),
        ...(typeof rawSuppressedBlackFrames === 'number' &&
        Number.isFinite(rawSuppressedBlackFrames) &&
        rawSuppressedBlackFrames >= 0
          ? { suppressedBlackFrames: Math.floor(rawSuppressedBlackFrames) }
          : {}),
        ...(typeof data.fadeOutMs === 'number' && Number.isFinite(data.fadeOutMs)
          ? { fadeOutMs: data.fadeOutMs }
          : {}),
        ...(typeof data.fadeDurationMs === 'number' && Number.isFinite(data.fadeDurationMs)
          ? { fadeDurationMs: data.fadeDurationMs }
          : {}),
        ...(typeof data.fadeMs === 'number' && Number.isFinite(data.fadeMs)
          ? { fadeMs: data.fadeMs }
          : {}),
      });
      return true;
    }
    if (data.type === 'ready' || data.type === 'wgpu-ready') {
      actions.ingestGpuAdapterFromPayload(data);
      return data.label === undefined && data.error === undefined && data.metrics === undefined;
    }
    if (
      data.type === 'gpu-adapter' ||
      data.type === 'webgpu-adapter' ||
      data.type === 'adapter-info'
    ) {
      actions.ingestGpuAdapterFromPayload(data);
      return true;
    }
    if (data.type === 'log' || data.type === 'worker-log') {
      const text =
        typeof data.message === 'string'
          ? data.message
          : typeof data.line === 'string'
            ? data.line
            : typeof data.text === 'string'
              ? data.text
              : typeof data.label === 'string'
                ? data.label
                : null;
      if (text) {
        feedBootLog(text);
      }
      return true;
    }
    if (typeof data.type === 'string' && LOADER_TELEMETRY_MESSAGE_TYPES.has(data.type)) {
      ingestLoaderTelemetry(data, { notify: true, parseLabel: true });
      if (data.fastBootMilestone !== undefined) {
        recordFastBootMilestone(data.fastBootMilestone, { source: data.type });
      }
      return true;
    }
    if (data.type === undefined && data.label === undefined && data.error === undefined) {
      let handledBare = false;
      if (ingestAudioRingTelemetry(data, { allowGenericAttached: false })) {
        handledBare = true;
      }
      if (ingestLoaderTelemetry(data, { notify: true, parseLabel: false })) {
        handledBare = true;
      }
      if (handledBare) {
        return true;
      }
    }
    return false;
  }

  function reset() {
    lastJsHeapSampleAtMs = -Infinity;
    jsHeapNotifiedToHud = false;
    lastFramePresentedForwardAtMs = -Infinity;
    lastFramePresentedForwardedDraws = -1;
    lastFramePresentedForwardedErrors = -1;
    lastFramePresentedForwardedVisible = false;
    perfSourcesScratch.length = 0;
    ioOnlySourcesScratch.length = 0;
    audioRingSourcesScratch.length = 0;
    audioStatsSourcesScratch.length = 0;
    loaderSourcesScratch.length = 0;
    singleSourceScratch[0] = null;
  }

  return {
    ingestPerfAndIoTelemetry,
    ingestAudioRingTelemetry,
    handleAudioStatsMessage,
    ingestLoaderTelemetry,
    ingestIoWorkerTelemetry,
    looksLikeAudioStatsPayload,
    handleWorkerMessage,
    syncPerfPhaseForFastBootMilestone,
    syncFastBootMilestonesFromTracer,
    recordFastBootMilestone,
    ingestAudioRingLogLine,
    feedBootLog,
    reset,
    destroy: reset,
  };
}
