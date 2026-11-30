// GPU telemetry, validation-error deduplication, WebGPU adapter tracking,
// visible-frame signaling, GpuBootPanel updates, and BootTracer panel hooking
// extracted from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import {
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

  let wasmPerfLastFrames = 0;
  let wasmPerfLastDrawCalls = 0;
  let wasmPerfLastPackets = 0;
  let wasmPerfLastComputeDispatches = 0;
  let wasmPerfLastFrameNowMs = null;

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
    state.wgpuFramesPresented = 0;
    state.gpuTelemetry.presentCount = 0;
    state.gpuTelemetry.gpuMemory = null;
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
    { framesPresented = null, detailedFrameRecorded = false } = {}
  ) {
    if (state.destroyed || !perfMonitor) {
      return false;
    }
    const sources =
      sourceData && typeof sourceData === 'object'
        ? collectPlainSources([
            sourceData,
            sourceData.frameStats,
            sourceData.stats,
            sourceData.gpuStats,
            sourceData.drawStats,
            sourceData.renderStateStats,
            sourceData.swapchainStats,
            sourceData.swapchain,
          ])
        : [];

    const nowMs = now();

    // 1. Record monotonic GPU batch deltas before committing frames so drawCallsPerFrame stays accurate.
    const drawCallsField = pickFirstDefinedField(sources, [
      'drawCalls',
      'totalDrawCalls',
      'draws',
    ]);
    let cumulativeDrawCalls = drawCallsField.found
      ? toNonNegativeInt(drawCallsField.value, null)
      : null;
    if (cumulativeDrawCalls === null) {
      const realPackField = pickFirstDefinedField(sources, [
        'realPackDrawCount',
        'real_pack_draw_count',
        'realPackDraws',
      ]);
      const fallbackField = pickFirstDefinedField(sources, [
        'fallbackDrawCount',
        'fallbackDraws',
      ]);
      if (realPackField.found || fallbackField.found) {
        cumulativeDrawCalls =
          (realPackField.found ? toSafeNonNegativeInt(realPackField.value, 0) : 0) +
          (fallbackField.found ? toSafeNonNegativeInt(fallbackField.value, 0) : 0);
      }
    }

    const packetsField = pickFirstDefinedField(sources, [
      'packetsProcessed',
      'packetCount',
      'totalGpuPackets',
      'gpuPackets',
      'packets',
    ]);
    const cumulativePackets = packetsField.found
      ? toNonNegativeInt(packetsField.value, null)
      : null;

    const computeField = pickFirstDefinedField(sources, [
      'computeDispatches',
      'totalComputeDispatches',
    ]);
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

    // 2. Record monotonic presented frame deltas (skipping if recordDetailedFrame already logged this frame).
    let resolvedFrames = toNonNegativeInt(framesPresented, null);
    if (resolvedFrames === null && sources.length > 0) {
      const framesField = pickFirstDefinedField(sources, [
        'framesPresented',
        'presentCount',
        'frameCount',
        'frame',
      ]);
      if (framesField.found) {
        resolvedFrames = toNonNegativeInt(framesField.value, null);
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

    const record = Object.freeze({
      seq: validationErrorSeq,
      ...(parsedSeq !== null && parsedSeq > 0 ? { workerSeq: parsedSeq } : {}),
      errorType,
      message,
      timestampMs,
      source,
    });

    state.recentValidationErrors.push(record);
    while (state.recentValidationErrors.length > maxValidationErrors) {
      state.recentValidationErrors.shift();
    }

    const eventPayload = Object.freeze({
      type: 'gpu-validation-error',
      seq: record.seq,
      ...(record.workerSeq !== undefined ? { workerSeq: record.workerSeq } : {}),
      errorType: record.errorType,
      message: record.message,
      timestampMs: record.timestampMs,
      source: record.source,
      validationErrorCount: state.validationErrorCount,
    });

    const session = state.session;
    let sessionHandledViaRecordMethod = false;
    if (session) {
      const sessionMethodNames = [
        'onGpuValidationError',
        'recordGpuValidationError',
        'handleGpuValidationError',
        'handleWorkerMessage',
      ];
      for (let i = 0; i < sessionMethodNames.length; i += 1) {
        const name = sessionMethodNames[i];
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
      const handled = invokeFirstHook(
        target,
        [
          'onGpuValidationError',
          'recordGpuValidationError',
          'handleGpuValidationError',
          'reportValidationError',
        ],
        eventPayload
      );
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
      invokeFirstHook(
        gpuBootPanel,
        ['onGpuValidationError', 'recordGpuValidationError', 'handleGpuValidationError'],
        eventPayload
      );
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
        const handled = invokeFirstHook(
          target,
          ['setGpuAdapter', 'updateGpuAdapter', 'recordGpuAdapter', 'onGpuAdapter'],
          sanitized
        );
        if (!handled && target === hud && typeof target.updateMetrics === 'function') {
          try {
            target.updateMetrics({ gpuAdapter: sanitized });
          } catch {
            // Ignore HUD metrics errors.
          }
        }
      }

      if (gpuBootPanel) {
        invokeFirstHook(
          gpuBootPanel,
          ['setGpuAdapter', 'updateGpuAdapter', 'recordGpuAdapter'],
          sanitized
        );
        safeUpdateGpuBootPanel();
      }
    }

    return sanitized;
  }

  function ingestGpuAdapterFromPayload(data) {
    if (!data || typeof data !== 'object') {
      return null;
    }
    const sources = collectPlainSources([
      data,
      data.stats,
      data.gpuStats,
      data.drawStats,
      data.frameStats,
      data.swapchainStats,
      data.swapchain,
      data.metrics,
    ]);
    const adapterField = pickFirstDefinedField(sources, [
      'gpuAdapter',
      'gpu_adapter',
      'adapterLabel',
      'adapter_label',
      'adapterInfo',
      'adapter_info',
      'adapter',
    ]);
    if (!adapterField.found || adapterField.value === null) {
      return null;
    }
    return recordGpuAdapter(adapterField.value);
  }

  function detectVisibleFrameSignal(data) {
    const sources = collectPlainSources([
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
    const explicitVisible = pickFirstBooleanField(sources, [
      'firstVisibleFrame',
      'first_visible_frame',
      'hasVisibleContent',
      'has_visible_content',
    ]);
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
    const visiblePresents = pickFirstDefinedField(sources, [
      'visiblePresentsTotal',
      'visible_presents_total',
    ]);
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
    const realPackField = pickFirstDefinedField(sources, [
      'realPackDrawCount',
      'real_pack_draw_count',
      'realPackDraws',
      'packDrawCount',
      'packDraws',
    ]);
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
    { source = 'gpu-stats', deferObserverForward = true } = {}
  ) {
    if (state.destroyed) {
      return false;
    }
    const signal = detectVisibleFrameSignal(data);
    if (signal.isVisible) {
      const effectivePresentCount = Math.max(
        state.gpuTelemetry.presentCount,
        actions.resolveFramesPresented()
      );
      const sources = collectPlainSources([
        data,
        data && data.stats,
        data && data.gpuStats,
        data && data.frameStats,
        data && data.swapchainStats,
        data && data.swapchain,
      ]);
      const blackField = pickFirstDefinedField(sources, ['blackLoadingMs', 'black_loading_ms']);
      const visibleMsField = pickFirstDefinedField(sources, [
        'firstVisibleFrameMs',
        'first_visible_frame_ms',
      ]);
      actions.notifyFirstVisibleFrame({
        source,
        presents: effectivePresentCount,
        realPackDraws: state.gpuTelemetry.realPackDrawCount,
        ...(blackField.found &&
        typeof blackField.value === 'number' &&
        Number.isFinite(blackField.value) &&
        blackField.value >= 0
          ? { blackLoadingMs: blackField.value }
          : {}),
        ...(visibleMsField.found &&
        typeof visibleMsField.value === 'number' &&
        Number.isFinite(visibleMsField.value) &&
        visibleMsField.value >= 0
          ? { firstVisibleFrameMs: visibleMsField.value }
          : {}),
        _deferObserverForward: deferObserverForward,
      });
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
    const eventPayload = Object.freeze({
      type: 'splash-frame-presented',
      ok,
      frameIndex,
      framesPresented: effectiveFramesPresented,
      splashFramesPresented: state.splashFramesPresented,
      firstPresent,
      loadingAssets,
      ...(state.gpuTelemetry.gpuAdapter !== null
        ? { gpuAdapter: state.gpuTelemetry.gpuAdapter }
        : {}),
      ...(state.gpuTelemetry.firstVisibleFrameMs !== null
        ? { firstVisibleFrameMs: state.gpuTelemetry.firstVisibleFrameMs }
        : {}),
      ...(state.gpuTelemetry.blackLoadingMs !== null
        ? { blackLoadingMs: state.gpuTelemetry.blackLoadingMs }
        : {}),
      ...(error ? { error } : {}),
      ...(reason ? { reason } : {}),
      timestampMs,
    });

    if (state.session) {
      invokeFirstHook(
        state.session,
        [
          'onSplashFramePresented',
          'recordSplashFramePresented',
          'handleSplashFramePresented',
          'handleWorkerMessage',
        ],
        eventPayload
      );
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      invokeFirstHook(
        hudTargets[i],
        [
          'onSplashFramePresented',
          'recordSplashFramePresented',
          'handleSplashFramePresented',
        ],
        eventPayload
      );
    }

    if (gpuBootPanel) {
      invokeFirstHook(
        gpuBootPanel,
        ['onSplashFramePresented', 'handleSplashFramePresented'],
        eventPayload
      );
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
      payload.gpuMemory = Object.freeze({ ...gpuTelemetry.gpuMemory });
    }
    return Object.freeze(payload);
  }

  function forwardGpuStatsToObservers(gpuStatsPayload, { allowHudMetricsFallback = true } = {}) {
    if (state.destroyed) {
      return;
    }
    const perfTelemetry = state.perfTelemetry;
    if (state.session) {
      invokeFirstHook(
        state.session,
        ['updateGpuStats', 'setGpuStats', 'onGpuStats', 'recordGpuStats'],
        gpuStatsPayload
      );
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      const handled = invokeFirstHook(
        target,
        ['updateGpuStats', 'setGpuStats', 'onGpuStats', 'recordGpuStats', 'updateStats'],
        gpuStatsPayload
      );
      if (
        !handled &&
        allowHudMetricsFallback &&
        target === hud &&
        typeof target.updateMetrics === 'function'
      ) {
        try {
          target.updateMetrics({
            gpuStats: gpuStatsPayload,
            realPackDrawCount: gpuStatsPayload.realPackDrawCount,
            fallbackDrawCount: gpuStatsPayload.fallbackDrawCount,
            presentCount: gpuStatsPayload.presentCount,
            unboundBindGroupCount: gpuStatsPayload.unboundBindGroupCount,
            skippedDrawCount: gpuStatsPayload.skippedDrawCount,
            validationErrorCount: gpuStatsPayload.validationErrorCount,
            ...(gpuStatsPayload.gpuAdapter !== undefined
              ? { gpuAdapter: gpuStatsPayload.gpuAdapter }
              : {}),
            ...(gpuStatsPayload.firstVisibleFrameMs !== undefined
              ? { firstVisibleFrameMs: gpuStatsPayload.firstVisibleFrameMs }
              : {}),
            ...(gpuStatsPayload.blackLoadingMs !== undefined
              ? { blackLoadingMs: gpuStatsPayload.blackLoadingMs }
              : {}),
            ...(perfTelemetry.fps30ComplianceRate !== null
              ? { fps30ComplianceRate: perfTelemetry.fps30ComplianceRate }
              : {}),
            ...(perfTelemetry.dominantBottleneck !== null
              ? { dominantBottleneck: perfTelemetry.dominantBottleneck }
              : {}),
            ...(perfTelemetry.frameJitterMs !== null
              ? { frameJitterMs: perfTelemetry.frameJitterMs }
              : {}),
            ...(perfTelemetry.jsHeapUsedMb !== null
              ? { jsHeapUsedMb: perfTelemetry.jsHeapUsedMb }
              : {}),
            ...(perfTelemetry.vramBudgetUtilization !== null
              ? { vramBudgetUtilization: perfTelemetry.vramBudgetUtilization }
              : {}),
            ...(perfTelemetry.bindGroupHitRate !== null
              ? { bindGroupHitRate: perfTelemetry.bindGroupHitRate }
              : {}),
            ...(perfTelemetry.mailboxLanes !== null
              ? { mailboxLanes: perfTelemetry.mailboxLanes }
              : {}),
          });
        } catch {
          // Ignore HUD metrics errors.
        }
      }
    }

    if (gpuBootPanel) {
      invokeFirstHook(
        gpuBootPanel,
        ['updateGpuStats', 'setGpuStats', 'onGpuStats'],
        gpuStatsPayload
      );
    }
  }

  function applyGpuStatsFields(data) {
    const gpuTelemetry = state.gpuTelemetry;
    const sources = collectPlainSources([
      data,
      data.stats,
      data.gpuStats,
      data.drawStats,
      data.frameStats,
      data.swapchainStats,
      data.swapchain,
      data.deviceStats,
      data.stats && data.stats.deviceStats,
      data.shaderPackStats,
      data.stats && data.stats.shaderPackStats,
      data.shaderStreaming,
    ]);
    let matchedW83Field = false;

    const adapterLabel = ingestGpuAdapterFromPayload(data);
    if (adapterLabel !== null) {
      matchedW83Field = true;
    }

    const realPackField = pickFirstDefinedField(sources, [
      'realPackDrawCount',
      'real_pack_draw_count',
      'realPackDraws',
      'packDrawCount',
      'packDraws',
    ]);
    if (realPackField.found) {
      gpuTelemetry.realPackDrawCount = toSafeNonNegativeInt(realPackField.value, 0);
      matchedW83Field = true;
    }

    const fallbackField = pickFirstDefinedField(sources, [
      'fallbackDrawCount',
      'fallbackDraws',
    ]);
    if (fallbackField.found) {
      gpuTelemetry.fallbackDrawCount = toSafeNonNegativeInt(fallbackField.value, 0);
      matchedW83Field = true;
    }

    const presentField = pickFirstDefinedField(sources, [
      'presentCount',
      'presents',
      'framesPresented',
      'frameCount',
    ]);
    if (presentField.found) {
      const parsedPresent = toSafeNonNegativeInt(presentField.value, 0);
      gpuTelemetry.presentCount = parsedPresent;
      if (parsedPresent > 0) {
        state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, parsedPresent);
      }
      matchedW83Field = true;
    }

    const unboundField = pickFirstDefinedField(sources, [
      'unboundBindGroupCount',
      'unboundBindGroups',
      'missingBindGroupCount',
    ]);
    if (unboundField.found) {
      gpuTelemetry.unboundBindGroupCount = toSafeNonNegativeInt(unboundField.value, 0);
      matchedW83Field = true;
    }

    const skippedField = pickFirstDefinedField(sources, ['skippedDrawCount', 'skippedDraws']);
    if (skippedField.found) {
      gpuTelemetry.skippedDrawCount = toSafeNonNegativeInt(skippedField.value, 0);
      matchedW83Field = true;
    }

    const validationCountField = pickFirstDefinedField(sources, [
      'validationErrorCount',
      'validationErrors',
    ]);
    if (validationCountField.found) {
      const parsedCount = toSafeNonNegativeInt(validationCountField.value, 0);
      state.validationErrorCount = Math.max(state.validationErrorCount, parsedCount);
      matchedW83Field = true;
    }

    const validationCodeField = pickFirstDefinedField(sources, [
      'lastValidationErrorCode',
      'validationErrorCode',
    ]);
    if (validationCodeField.found && validationCodeField.value !== null) {
      gpuTelemetry.lastValidationErrorCode = sanitizeValidationErrorCode(
        validationCodeField.value,
        'validation'
      );
      matchedW83Field = true;
    }

    const validationMsgField = pickFirstDefinedField(sources, [
      'lastValidationErrorMessage',
      'validationErrorMessage',
    ]);
    if (validationMsgField.found && validationMsgField.value !== null) {
      const sanitizedMsg = sanitizeDiagnosticText(
        validationMsgField.value,
        MAX_VALIDATION_ERROR_MESSAGE_LENGTH
      );
      gpuTelemetry.lastValidationErrorMessage = sanitizedMsg || null;
      matchedW83Field = true;
    }

    const probeCountField = pickFirstDefinedField(sources, [
      'swapchainProbeCount',
      'swapchain_probe_count',
    ]);
    if (probeCountField.found && probeCountField.value !== null) {
      gpuTelemetry.swapchainProbeCount = toSafeNonNegativeInt(probeCountField.value, 0);
      matchedW83Field = true;
    }

    const probeInFlightField = pickFirstDefinedField(sources, [
      'swapchainProbeInFlight',
      'swapchain_probe_in_flight',
    ]);
    if (probeInFlightField.found && typeof probeInFlightField.value === 'boolean') {
      gpuTelemetry.swapchainProbeInFlight = probeInFlightField.value;
      matchedW83Field = true;
    }

    const probeSupportedField = pickFirstDefinedField(sources, [
      'swapchainProbeSupported',
      'swapchain_probe_supported',
    ]);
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

    const probeErrorCountField = pickFirstDefinedField(sources, [
      'swapchainProbeErrorCount',
      'swapchain_probe_error_count',
    ]);
    if (probeErrorCountField.found && probeErrorCountField.value !== null) {
      gpuTelemetry.swapchainProbeErrorCount = toSafeNonNegativeInt(probeErrorCountField.value, 0);
      matchedW83Field = true;
    }

    const maxLumaField = pickFirstDefinedField(sources, [
      'lastSampledMaxLuma',
      'last_sampled_max_luma',
      'maxLuma',
      'max_luma',
    ]);
    if (
      maxLumaField.found &&
      typeof maxLumaField.value === 'number' &&
      Number.isFinite(maxLumaField.value) &&
      maxLumaField.value >= 0
    ) {
      gpuTelemetry.lastSampledMaxLuma = Math.min(255, Math.floor(maxLumaField.value));
      matchedW83Field = true;
    }

    const suppressedBlackField = pickFirstDefinedField(sources, [
      'suppressedBlackFrames',
      'suppressed_black_frames',
    ]);
    if (suppressedBlackField.found && suppressedBlackField.value !== null) {
      gpuTelemetry.suppressedBlackFrames = toSafeNonNegativeInt(suppressedBlackField.value, 0);
      matchedW83Field = true;
    }

    const probeTimeoutCountField = pickFirstDefinedField(sources, [
      'swapchainProbeTimeoutCount',
      'swapchain_probe_timeout_count',
    ]);
    if (probeTimeoutCountField.found && probeTimeoutCountField.value !== null) {
      gpuTelemetry.swapchainProbeTimeoutCount = toSafeNonNegativeInt(
        probeTimeoutCountField.value,
        0
      );
      matchedW83Field = true;
    }

    const coalescedPresentsField = pickFirstDefinedField(sources, [
      'coalescedPresents',
      'coalesced_presents',
    ]);
    if (coalescedPresentsField.found && coalescedPresentsField.value !== null) {
      gpuTelemetry.coalescedPresents = toSafeNonNegativeInt(coalescedPresentsField.value, 0);
      matchedW83Field = true;
    }

    const oversizedWgslField = pickFirstDefinedField(sources, [
      'oversizedWgslFallbacks',
      'oversized_wgsl_fallbacks',
    ]);
    if (oversizedWgslField.found && oversizedWgslField.value !== null) {
      gpuTelemetry.oversizedWgslFallbacks = toSafeNonNegativeInt(oversizedWgslField.value, 0);
      matchedW83Field = true;
    }

    const deviceLostField = pickFirstDefinedField(sources, [
      'deviceLostCount',
      'device_lost_count',
    ]);
    if (deviceLostField.found && deviceLostField.value !== null) {
      gpuTelemetry.deviceLostCount = toSafeNonNegativeInt(deviceLostField.value, 0);
      matchedW83Field = true;
    }

    const deviceRecoveredField = pickFirstDefinedField(sources, [
      'deviceRecoveredCount',
      'device_recovered_count',
    ]);
    if (deviceRecoveredField.found && deviceRecoveredField.value !== null) {
      gpuTelemetry.deviceRecoveredCount = toSafeNonNegativeInt(deviceRecoveredField.value, 0);
      matchedW83Field = true;
    }

    const gpuStallWarnField = pickFirstDefinedField(sources, [
      'gpuStallWarnCount',
      'gpu_stall_warn_count',
    ]);
    if (gpuStallWarnField.found && gpuStallWarnField.value !== null) {
      gpuTelemetry.gpuStallWarnCount = toSafeNonNegativeInt(gpuStallWarnField.value, 0);
      matchedW83Field = true;
    }

    const rangedPackActiveField = pickFirstDefinedField(sources, [
      'rangedPackActive',
      'ranged_pack_active',
    ]);
    if (rangedPackActiveField.found && typeof rangedPackActiveField.value === 'boolean') {
      gpuTelemetry.rangedPackActive = rangedPackActiveField.value;
      matchedW83Field = true;
    }

    const rangedShaderReadyField = pickFirstDefinedField(sources, [
      'rangedShaderReady',
      'ranged_shader_ready',
    ]);
    if (rangedShaderReadyField.found && rangedShaderReadyField.value !== null) {
      gpuTelemetry.rangedShaderReady = toSafeNonNegativeInt(rangedShaderReadyField.value, 0);
      matchedW83Field = true;
    }

    const rangedShaderFetchesField = pickFirstDefinedField(sources, [
      'rangedShaderFetches',
      'ranged_shader_fetches',
    ]);
    if (rangedShaderFetchesField.found && rangedShaderFetchesField.value !== null) {
      gpuTelemetry.rangedShaderFetches = toSafeNonNegativeInt(rangedShaderFetchesField.value, 0);
      matchedW83Field = true;
    }

    const rangedShaderErrorsField = pickFirstDefinedField(sources, [
      'rangedShaderErrors',
      'ranged_shader_errors',
    ]);
    if (rangedShaderErrorsField.found && rangedShaderErrorsField.value !== null) {
      gpuTelemetry.rangedShaderErrors = toSafeNonNegativeInt(rangedShaderErrorsField.value, 0);
      matchedW83Field = true;
    }

    const asyncShaderPendingField = pickFirstDefinedField(sources, [
      'asyncShaderPendingCount',
      'async_shader_pending_count',
    ]);
    if (asyncShaderPendingField.found && asyncShaderPendingField.value !== null) {
      gpuTelemetry.asyncShaderPendingCount = toSafeNonNegativeInt(
        asyncShaderPendingField.value,
        0
      );
      matchedW83Field = true;
    }

    const hasSubgroupsField = pickFirstDefinedField(sources, [
      'hasSubgroups',
      'has_subgroups',
    ]);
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

    const subgroupMinSizeField = pickFirstDefinedField(sources, [
      'subgroupMinSize',
      'subgroup_min_size',
    ]);
    if (subgroupMinSizeField.found) {
      const parsedMin = sanitizePositiveInt(subgroupMinSizeField.value);
      if (parsedMin !== null) {
        gpuTelemetry.subgroupMinSize = parsedMin;
        matchedW83Field = true;
      } else if (subgroupMinSizeField.value === null && gpuTelemetry.subgroupMinSize === null) {
        matchedW83Field = true;
      }
    }

    const subgroupMaxSizeField = pickFirstDefinedField(sources, [
      'subgroupMaxSize',
      'subgroup_max_size',
    ]);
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
    const rawGpuMemoryObj = (() => {
      for (let i = 0; i < sources.length; i += 1) {
        const candidate = sources[i] && sources[i].gpuMemory;
        if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
          return candidate;
        }
      }
      return null;
    })();
    const extractedGpuMem = {};
    let sawGpuMemField = false;
    if (rawGpuMemoryObj) {
      for (const key of Object.keys(rawGpuMemoryObj)) {
        const val = rawGpuMemoryObj[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          extractedGpuMem[key] = val;
          sawGpuMemField = true;
        }
      }
    }
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src) continue;
      for (let j = 0; j < GPU_MEM_FLAT_KEYS.length; j += 1) {
        const key = GPU_MEM_FLAT_KEYS[j];
        if (extractedGpuMem[key] !== undefined) continue;
        const val = src[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          extractedGpuMem[key] = val;
          sawGpuMemField = true;
        }
      }
    }
    if (sawGpuMemField) {
      const prev =
        gpuTelemetry.gpuMemory && typeof gpuTelemetry.gpuMemory === 'object'
          ? gpuTelemetry.gpuMemory
          : {};
      const merged = { ...prev, ...extractedGpuMem };
      if (typeof prev.peakBufferBytes === 'number' && typeof merged.peakBufferBytes === 'number') {
        merged.peakBufferBytes = Math.max(prev.peakBufferBytes, merged.peakBufferBytes);
      }
      if (typeof merged.liveBufferBytes === 'number') {
        merged.peakBufferBytes = Math.max(
          typeof merged.peakBufferBytes === 'number' ? merged.peakBufferBytes : 0,
          merged.liveBufferBytes
        );
      }
      if (typeof prev.peakTextureBytes === 'number' && typeof merged.peakTextureBytes === 'number') {
        merged.peakTextureBytes = Math.max(prev.peakTextureBytes, merged.peakTextureBytes);
      }
      if (typeof merged.liveTextureBytes === 'number') {
        merged.peakTextureBytes = Math.max(
          typeof merged.peakTextureBytes === 'number' ? merged.peakTextureBytes : 0,
          merged.liveTextureBytes
        );
      }
      if (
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
      gpuTelemetry.gpuMemory = merged;
      matchedW83Field = true;
    }

    return matchedW83Field;
  }

  function handleGpuStatsMessage(data) {
    if (!data || typeof data !== 'object' || state.destroyed) {
      return false;
    }
    applyGpuStatsFields(data);
    const perfRes = actions.ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: false });
    recordRealWasmPerfUpdate(data, {
      framesPresented: state.gpuTelemetry.presentCount > 0 ? state.gpuTelemetry.presentCount : null,
      detailedFrameRecorded: Boolean(perfRes && perfRes.recordedDetailedFrame),
    });
    syncVisibleFrameFromTelemetry(data, { source: 'gpu-stats', deferObserverForward: true });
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
    if (!data || typeof data !== 'object' || data.type !== 'gpu-telemetry') {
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
    const rsDiag =
      data.renderStateDiagnostics && typeof data.renderStateDiagnostics === 'object'
        ? data.renderStateDiagnostics
        : data.renderStateStats && typeof data.renderStateStats === 'object'
          ? data.renderStateStats
          : null;
    if (rsDiag) {
      state.latestPanelRenderStateStats = rsDiag;
      patch.renderStateStats = rsDiag;
    }
    if (data.pipelineDiagnostics && typeof data.pipelineDiagnostics === 'object') {
      state.latestPanelPipelineDiagnostics = data.pipelineDiagnostics;
      patch.pipelineDiagnostics = data.pipelineDiagnostics;
    }
    const hadDrawOrBindFields = applyGpuStatsFields(data);
    const perfRes = actions.ingestPerfAndIoTelemetry(data, { notifyHud: true, updatePanel: false });
    recordRealWasmPerfUpdate(data, {
      framesPresented: state.wgpuFramesPresented > 0 ? state.wgpuFramesPresented : null,
      detailedFrameRecorded: Boolean(perfRes && perfRes.recordedDetailedFrame),
    });
    Object.assign(patch, perfRes.panelPatch);
    if (data.fastBootMilestone !== undefined) {
      actions.recordFastBootMilestone(data.fastBootMilestone, { source: 'gpu-telemetry' });
    }
    const triggeredVisible = syncVisibleFrameFromTelemetry(data, {
      source: 'gpu-telemetry',
      deferObserverForward: true,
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
  };
}
