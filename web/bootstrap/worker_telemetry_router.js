// Worker telemetry message router, perf/IO/audio/loader telemetry ingestion,
// fast-boot milestone tracking, and boot log ingestion extracted from
// web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import { PERF_PHASES } from '../telemetry/perf_monitor.js';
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
  collectPlainSources,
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

  function ingestPerfAndIoTelemetry(
    data,
    { notifyHud = true, updatePanel = true, allowLanesAlias = false } = {}
  ) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return { updated: false, panelFieldUpdated: false, panelPatch: {} };
    }

    const perfTelemetry = state.perfTelemetry;
    const sources = collectPlainSources([
      data,
      data.stats,
      data.perfStats,
      data.perf,
      data.pacingStats,
      data.pacing,
      data.frameBudget,
      data.budget,
      data.frameStats,
      data.frames,
      data.gpuStats,
      data.gpu,
      data.drawStats,
      data.swapchainStats,
      data.swapchain,
      data.memoryStats,
      data.memory,
      data.vramStats,
      data.vram,
      data.resourceTableStats,
      data.resourceTable,
      data.bindGroupStats,
      data.renderStateStats,
      data.ioStats,
      data.io,
      data.httpfsStats,
      data.mailboxStats,
      data.mailbox,
      data.metrics,
      data.frameBreakdown,
      data.timing,
      data.frameTiming,
    ]);

    let updated = false;
    let frameBudgetUpdated = false;
    let memoryUpdated = false;
    let mailboxUpdated = false;
    let panelFieldUpdated = false;
    const panelPatch = {};

    // 1. Feed detailed per-stage frame timing into PerfMonitor.recordDetailedFrame() (W287).
    const frameMsField = pickFirstDefinedField(sources, ['frameMs', 'frameTimeMs', 'frame_ms']);
    const ioWaitMsField = pickFirstDefinedField(sources, ['ioWaitMs', 'io_wait_ms']);
    const shaderCompileMsField = pickFirstDefinedField(sources, [
      'shaderCompileMs',
      'shader_compile_ms',
    ]);
    const gpuMsField = pickFirstDefinedField(sources, ['gpuMs', 'gpu_ms', 'gpuTimeMs']);
    const cpuMsField = pickFirstDefinedField(sources, ['cpuMs', 'cpu_ms', 'cpuTimeMs']);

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
    const complianceField = pickFirstDefinedField(sources, [
      'fps30ComplianceRate',
      'fps30_compliance_rate',
      'complianceRate30Fps',
      'compliance_rate_30fps',
      'fps30Compliance',
      'fps30_compliance',
    ]);
    if (complianceField.found) {
      const rate = sanitizeUnitInterval(complianceField.value);
      if (rate !== null) {
        perfTelemetry.fps30ComplianceRate = rate;
        panelPatch.fps30ComplianceRate = rate;
        frameBudgetUpdated = true;
        panelFieldUpdated = true;
        updated = true;
      }
    } else if (perfSnap && typeof perfSnap.fps30ComplianceRate === 'number') {
      const rate = sanitizeUnitInterval(perfSnap.fps30ComplianceRate);
      if (rate !== null) {
        perfTelemetry.fps30ComplianceRate = rate;
        panelPatch.fps30ComplianceRate = rate;
        frameBudgetUpdated = true;
        panelFieldUpdated = true;
        updated = true;
      }
    }

    const bottleneckField = pickFirstDefinedField(sources, [
      'dominantBottleneck',
      'dominant_bottleneck',
      'bottleneck',
    ]);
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
    const jitterField = pickFirstDefinedField(sources, [
      'frameJitterMs',
      'frame_jitter_ms',
      'jitterMs',
    ]);
    if (jitterField.found) {
      const jitter = sanitizeNonNegativeFiniteNumber(jitterField.value);
      if (jitter !== null) {
        perfTelemetry.frameJitterMs = jitter;
        panelPatch.frameJitterMs = jitter;
        panelFieldUpdated = true;
        updated = true;
      }
    }

    // 4. VRAM budget utilization ([0, 1]).
    const vramField = pickFirstDefinedField(sources, [
      'vramBudgetUtilization',
      'vram_budget_utilization',
      'vramUtilization',
      'vram_utilization',
    ]);
    if (vramField.found) {
      const util = sanitizeUnitInterval(vramField.value);
      if (util !== null) {
        perfTelemetry.vramBudgetUtilization = util;
        panelPatch.vramBudgetUtilization = util;
        panelFieldUpdated = true;
        updated = true;
      }
    } else {
      const vramUsedField = pickFirstDefinedField(sources, ['vramUsedBytes', 'vram_used_bytes']);
      const vramBudgetField = pickFirstDefinedField(sources, [
        'vramBudgetBytes',
        'vram_budget_bytes',
      ]);
      if (vramUsedField.found && vramBudgetField.found) {
        const used = sanitizeNonNegativeFiniteNumber(vramUsedField.value);
        const budget = sanitizeNonNegativeFiniteNumber(vramBudgetField.value);
        if (used !== null && budget !== null && budget > 0) {
          const util = sanitizeUnitInterval(used / budget);
          if (util !== null) {
            perfTelemetry.vramBudgetUtilization = util;
            panelPatch.vramBudgetUtilization = util;
            panelFieldUpdated = true;
            updated = true;
          }
        }
      }
    }

    // 5. Bind-group cache hit rate ([0, 1]).
    const bgHitField = pickFirstDefinedField(sources, [
      'bindGroupHitRate',
      'bind_group_hit_rate',
      'bindGroupCacheHitRate',
      'bind_group_cache_hit_rate',
    ]);
    if (bgHitField.found) {
      const hitRate = sanitizeUnitInterval(bgHitField.value);
      if (hitRate !== null) {
        perfTelemetry.bindGroupHitRate = hitRate;
        panelPatch.bindGroupHitRate = hitRate;
        panelFieldUpdated = true;
        updated = true;
      }
    } else {
      const bgHitsField = pickFirstDefinedField(sources, ['bindGroupCacheHits']);
      const bgMissesField = pickFirstDefinedField(sources, ['bindGroupCacheMisses']);
      if (bgHitsField.found && bgMissesField.found) {
        const hits = sanitizeNonNegativeFiniteNumber(bgHitsField.value);
        const misses = sanitizeNonNegativeFiniteNumber(bgMissesField.value);
        if (hits !== null && misses !== null && hits + misses > 0) {
          const hitRate = sanitizeUnitInterval(hits / (hits + misses));
          if (hitRate !== null) {
            perfTelemetry.bindGroupHitRate = hitRate;
            panelPatch.bindGroupHitRate = hitRate;
            panelFieldUpdated = true;
            updated = true;
          }
        }
      }
    }

    // 6. JS heap memory stats (explicit payload or performance.memory fallback).
    const heapUsedMbField = pickFirstDefinedField(sources, [
      'jsHeapUsedMb',
      'js_heap_used_mb',
      'heapUsedMb',
      'heap_used_mb',
    ]);
    const heapTotalMbField = pickFirstDefinedField(sources, [
      'jsHeapTotalMb',
      'js_heap_total_mb',
      'heapTotalMb',
      'heap_total_mb',
    ]);
    const heapUsedBytesField = pickFirstDefinedField(sources, [
      'usedJSHeapSize',
      'jsHeapUsedBytes',
      'js_heap_used_bytes',
    ]);
    const heapTotalBytesField = pickFirstDefinedField(sources, [
      'totalJSHeapSize',
      'jsHeapTotalBytes',
      'js_heap_total_bytes',
    ]);

    let sawExplicitMemory = false;
    if (heapUsedMbField.found) {
      sawExplicitMemory = true;
      const usedMb = sanitizeNonNegativeFiniteNumber(heapUsedMbField.value);
      if (usedMb !== null) {
        perfTelemetry.jsHeapUsedMb = usedMb;
        panelPatch.jsHeapUsedMb = usedMb;
        memoryUpdated = true;
        panelFieldUpdated = true;
        updated = true;
      }
    } else if (heapUsedBytesField.found) {
      sawExplicitMemory = true;
      const usedBytes = sanitizeNonNegativeFiniteNumber(heapUsedBytesField.value);
      if (usedBytes !== null) {
        const usedMb = Math.round((usedBytes / BYTES_PER_MIB) * 100) / 100;
        perfTelemetry.jsHeapUsedMb = usedMb;
        panelPatch.jsHeapUsedMb = usedMb;
        memoryUpdated = true;
        panelFieldUpdated = true;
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
      sawExplicitMemory = true;
      const totalBytes = sanitizeNonNegativeFiniteNumber(heapTotalBytesField.value);
      if (totalBytes !== null) {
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
            sampledMem.jsHeapUsedMb !== null &&
            (sampledMem.jsHeapUsedMb !== perfTelemetry.jsHeapUsedMb || needsFirstHudNotify)
          ) {
            perfTelemetry.jsHeapUsedMb = sampledMem.jsHeapUsedMb;
            panelPatch.jsHeapUsedMb = sampledMem.jsHeapUsedMb;
            memoryUpdated = true;
            panelFieldUpdated = true;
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
    const mailboxKeys = allowLanesAlias
      ? [
          'mailboxLanes',
          'mailbox_lanes',
          'ioMailboxLanes',
          'io_mailbox_lanes',
          'httpfsMailboxLanes',
          'httpfs_mailbox_lanes',
          'lanes',
        ]
      : [
          'mailboxLanes',
          'mailbox_lanes',
          'ioMailboxLanes',
          'io_mailbox_lanes',
          'httpfsMailboxLanes',
          'httpfs_mailbox_lanes',
        ];
    let mailboxField = pickFirstDefinedField(sources, mailboxKeys);
    if (!mailboxField.found && !allowLanesAlias) {
      const ioOnlySources = collectPlainSources([
        data.ioStats,
        data.httpfsStats,
        data.mailboxStats,
        data.mailbox,
      ]);
      if (ioOnlySources.length > 0) {
        mailboxField = pickFirstDefinedField(ioOnlySources, ['lanes']);
      }
    }
    if (mailboxField.found) {
      const lanes = sanitizePositiveInt(mailboxField.value);
      if (lanes !== null) {
        perfTelemetry.mailboxLanes = lanes;
        panelPatch.mailboxLanes = lanes;
        mailboxUpdated = true;
        panelFieldUpdated = true;
        updated = true;
      }
    }

    // 8. Forward cleanly to HudController (W289) with defensive feature checks.
    if (updated && notifyHud) {
      const hudTargets = resolveHudTargets();
      const frameBudgetPayload = {};
      if (perfTelemetry.fps30ComplianceRate !== null) {
        frameBudgetPayload.fps30ComplianceRate = perfTelemetry.fps30ComplianceRate;
      }
      if (perfTelemetry.dominantBottleneck !== null) {
        frameBudgetPayload.dominantBottleneck = perfTelemetry.dominantBottleneck;
      }

      const memoryPayload = {};
      if (perfTelemetry.jsHeapUsedMb !== null) {
        memoryPayload.jsHeapUsedMb = perfTelemetry.jsHeapUsedMb;
      }
      if (perfTelemetry.jsHeapTotalMb !== null) {
        memoryPayload.jsHeapTotalMb = perfTelemetry.jsHeapTotalMb;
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

    // 9. Forward cleanly to GpuBootPanel (W292) when requested.
    if (updatePanel && panelFieldUpdated && gpuBootPanel) {
      actions.safeUpdateGpuBootPanel(panelPatch);
    }

    return { updated, panelFieldUpdated, panelPatch, recordedDetailedFrame };
  }

  function ingestAudioRingTelemetry(data, { allowGenericAttached = false } = {}) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const audioRingTelemetry = state.audioRingTelemetry;
    const sources = collectPlainSources([
      data,
      data.stats,
      data.audioStats,
      data.audio,
      data.audioRing,
      data.audioRingTelemetry,
      data.metrics,
    ]);
    let updated = false;

    const attachedKeys = allowGenericAttached
      ? [
          'audioRingAttached',
          'audio_ring_attached',
          'guestRingAttached',
          'guest_ring_attached',
          'pcmRingAttached',
          'pcm_ring_attached',
          'ringAttached',
          'attached',
        ]
      : [
          'audioRingAttached',
          'audio_ring_attached',
          'guestRingAttached',
          'guest_ring_attached',
          'pcmRingAttached',
          'pcm_ring_attached',
          'ringAttached',
        ];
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

    const reasonField = pickFirstDefinedField(sources, [
      'audioRingLastReason',
      'audio_ring_last_reason',
      'statusReason',
    ]);
    let sawReason = null;
    if (reasonField.found && typeof reasonField.value === 'string') {
      const cleanReason = sanitizeDiagnosticText(reasonField.value, 64);
      if (cleanReason) {
        sawReason = cleanReason;
        audioRingTelemetry.audioRingLastReason = cleanReason;
        updated = true;
      }
    }

    const attemptsField = pickFirstDefinedField(sources, [
      'audioRingAttachAttempts',
      'audio_ring_attach_attempts',
      'attachAttempts',
      'attach_attempts',
    ]);
    const retryField = pickFirstDefinedField(sources, [
      'audioRingRetryCount',
      'audio_ring_retry_count',
    ]);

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
    const sources = collectPlainSources([data, data.stats, data.audioStats, data.audio]);
    audioTelemetry.hasReceivedStats = true;
    ingestAudioRingTelemetry(data, { allowGenericAttached: false });

    const outputStateField = pickFirstDefinedField(sources, [
      'outputState',
      'state',
      'audioState',
      'contextState',
    ]);
    if (outputStateField.found) {
      audioTelemetry.outputState = normalizeAudioOutputState(outputStateField.value);
    }

    const framesDrainedField = pickFirstDefinedField(sources, [
      'framesDrained',
      'drainedFrames',
      'totalPulledFrames',
      'pulledFrames',
    ]);
    if (framesDrainedField.found) {
      audioTelemetry.framesDrained = toSafeNonNegativeInt(framesDrainedField.value, 0);
    }

    const underrunsField = pickFirstDefinedField(sources, ['underruns', 'underrunCount']);
    if (underrunsField.found) {
      audioTelemetry.underruns = toSafeNonNegativeInt(underrunsField.value, 0);
    }

    const overrunsField = pickFirstDefinedField(sources, [
      'overruns',
      'overrunCount',
      'overflows',
      'overflowCount',
    ]);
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
      invokeFirstHook(
        state.session,
        ['updateAudioStats', 'setAudioStats', 'onAudioStats', 'recordAudioStats'],
        audioStatsPayload
      );
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      const handled = invokeFirstHook(
        target,
        ['updateAudioStats', 'setAudioStats', 'onAudioStats', 'recordAudioStats', 'updateStats'],
        audioStatsPayload
      );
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

  function ingestIoWorkerTelemetry(data) {
    if (!data || typeof data !== 'object') {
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
    if (data.runtimeDiagnostics && typeof data.runtimeDiagnostics === 'object') {
      state.latestRuntimeDiagnostics = Object.freeze(Object.assign({}, data.runtimeDiagnostics));
      updated = true;
    }
    return updated;
  }

  function ingestLoaderTelemetry(data, { notify = true, parseLabel = true } = {}) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    const loaderTelemetry = state.loaderTelemetry;
    const sources = collectPlainSources([
      data,
      data.metrics,
      data.stats,
      data.pthread,
      data.pthreads,
      data.pthreadStats,
      data.manifest,
      data.programManifest,
      data.bootManifest,
      data.status,
      data.serverStatus,
    ]);
    let updated = false;

    const dispatchField = pickFirstDefinedField(sources, [
      'indirectDispatch',
      'indirect_dispatch',
      'dispatchMode',
      'indirectDispatchMode',
    ]);
    if (dispatchField.found) {
      loaderTelemetry.indirectDispatch = normalizeIndirectDispatch(dispatchField.value);
      updated = true;
    } else if (
      parseLabel &&
      typeof data.label === 'string' &&
      loaderTelemetry.indirectDispatch === 'unknown'
    ) {
      const m = /\bindirect[_ -]?dispatch\s*[:=]\s*(shard|table)\b/i.exec(data.label);
      if (m) {
        loaderTelemetry.indirectDispatch = normalizeIndirectDispatch(m[1]);
        updated = true;
      } else if (/\bshard[_ -]?dispatch\b/i.test(data.label)) {
        loaderTelemetry.indirectDispatch = 'shard';
        updated = true;
      }
    }

    const spawnedField = pickFirstDefinedField(sources, [
      'pthreadSpawnedCount',
      'pthreadSpawned',
      'spawnedCount',
      'spawned',
      'totalSpawned',
    ]);
    if (spawnedField.found) {
      loaderTelemetry.pthreadSpawnedCount = toSafeNonNegativeInt(spawnedField.value, 0);
      updated = true;
    }

    const activeField = pickFirstDefinedField(sources, [
      'pthreadActiveCount',
      'pthreadActive',
      'activeCount',
      'active',
      'liveCount',
    ]);
    if (activeField.found) {
      loaderTelemetry.pthreadActiveCount = toSafeNonNegativeInt(activeField.value, 0);
      updated = true;
    }

    const peakField = pickFirstDefinedField(sources, [
      'pthreadPeakCount',
      'pthreadPeak',
      'peakCount',
      'peak',
      'maxActiveCount',
    ]);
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

    const queueDepthField = pickFirstDefinedField(sources, [
      'pthreadLoadQueueDepth',
      'loadQueueDepth',
      'pthreadQueueDepth',
      'queueDepth',
      'pendingLoadCount',
    ]);
    if (queueDepthField.found) {
      loaderTelemetry.pthreadLoadQueueDepth = toSafeNonNegativeInt(queueDepthField.value, 0);
      updated = true;
    }

    const preferredPackField = pickFirstDefinedField(sources, ['preferredShaderPackUrl']);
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
        invokeFirstHook(
          state.session,
          ['updateLoaderStats', 'updatePthreadStats', 'setPthreadStats', 'onPthreadStats'],
          loaderStatsPayload
        );
      }

      const hudTargets = resolveHudTargets();
      for (let i = 0; i < hudTargets.length; i += 1) {
        invokeFirstHook(
          hudTargets[i],
          [
            'updateLoaderStats',
            'updatePthreadStats',
            'setPthreadStats',
            'onPthreadStats',
            'updateRuntimeStats',
            'updateBootTelemetry',
            'updateStats',
          ],
          loaderStatsPayload
        );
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
      const pairs = [
        ['START_SCREEN', summary.bootToStartScreenMs],
        ['INTRO_VIDEO', summary.bootToIntroVideoMs],
        ['MAIN_MENU', summary.bootToMainMenuMs],
        ['IN_GAME', summary.bootToInGameMs],
      ];
      for (let i = 0; i < pairs.length; i += 1) {
        const [name, ms] = pairs[i];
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
    if (typeof text !== 'string' || text.length === 0) {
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
      Boolean(text) &&
      FIRST_VISIBLE_FRAME_LOG_RE.test(text) &&
      !VISIBLE_FRAME_LOG_FAILURE_RE.test(text);
    const detectedFastBootMilestones = text ? detectFastBootMilestonesFromLog(text) : [];

    const recordDetectedFastBootMilestones = () => {
      syncFastBootMilestonesFromTracer();
      for (let i = 0; i < detectedFastBootMilestones.length; i += 1) {
        const milestone = detectedFastBootMilestones[i];
        if (state.fastBootMilestones[milestone] === null) {
          recordFastBootMilestone(milestone, { source: 'boot_log' });
        }
      }
    };

    const bootOrchestrator = state.bootOrchestrator;
    if (bootOrchestrator && typeof bootOrchestrator.feedRuntimeLog === 'function') {
      try {
        bootOrchestrator.feedRuntimeLog(line);
        if (logIndicatesVisibleFrame) {
          actions.notifyFirstVisibleFrame({ source: 'boot_log' });
        }
        recordDetectedFastBootMilestones();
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
        recordDetectedFastBootMilestones();
      } catch {
        // Tracer errors must never interrupt runtime logs.
      }
    } else {
      if (logIndicatesVisibleFrame) {
        actions.notifyFirstVisibleFrame({ source: 'boot_log' });
      }
      recordDetectedFastBootMilestones();
    }
  }

  function handleWorkerMessage(data) {
    if (!data || typeof data !== 'object') {
      return false;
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
      const realPackField = pickFirstDefinedField([data], [
        'realPackDrawCount',
        'real_pack_draw_count',
        'realPackDraws',
      ]);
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
      const realPackField = pickFirstDefinedField([data], [
        'realPackDrawCount',
        'real_pack_draw_count',
        'realPackDraws',
      ]);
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
      const realPackField = pickFirstDefinedField([data], [
        'realPackDrawCount',
        'real_pack_draw_count',
        'realPackDraws',
      ]);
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
  };
}
