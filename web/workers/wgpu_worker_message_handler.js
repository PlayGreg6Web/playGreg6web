// WebGPU worker message router, command batch queue, ring attachment, and event
// forwarding for createWgpuWorkerHandler.
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuWorkerMessageHandler)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuWorkerMessageHandler) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuWorkerMessageHandler;
    }
    return;
  }

  function resolveSiblingModule(globalKey, scriptRelPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) return globalThis[globalKey];
    if (typeof importScripts === 'function') {
      try {
        importScripts(scriptRelPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) return globalThis[globalKey];
      } catch (_) {}
    }
    if (typeof require === 'function') {
      try {
        const mod = require(scriptRelPath);
        if (mod) return mod;
      } catch (_) {}
    }
    return null;
  }

  const resolversMod = resolveSiblingModule('PlayGta6WgpuWorkerResolvers', './wgpu_worker_resolvers.js') || {};
  const presentSurfaceMod = resolveSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
  const fallbackShadersMod = resolveSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
  const deviceRecoveryMod = resolveSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
  const passDispatchMod = resolveSiblingModule('PlayGta6WgpuPassDispatch', './wgpu_pass_dispatch.js') || {};
  const shaderPackBridgeMod = resolveSiblingModule('PlayGta6WgpuShaderPackBridge', './wgpu_shader_pack_bridge.js') || {};
  const telemetrySnapshotMod = resolveSiblingModule('PlayGta6WgpuTelemetrySnapshot', './wgpu_telemetry_snapshot.js') || {};
  const workerInitMod = resolveSiblingModule('PlayGta6WgpuWorkerInit', './wgpu_worker_init.js') || {};
  const ringDrainWakerMod = resolveSiblingModule('PlayGta6RingDrainWaker', './ring_drain_waker.js') || {}; // #2419
  const ringDrainSlicerMod = resolveSiblingModule('PlayGta6RingDrainSlicer', './ring_drain_slicer.js') || {}; // #2419
  const pipelineWarmListMod = resolveSiblingModule('PlayGta6PipelineWarmList', './pipeline_warm_list.js') || null;
  const DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES =
    shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES !== undefined
      ? shaderPackBridgeMod.DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
      : 64 * 1024 * 1024;

  const {
    isPlainArrayBuffer,
    RECYCLE_CMD_BUFFER_MIN_BYTES = 256 * 1024,
    RECYCLE_CMD_BUFFER_MAX_BYTES = 32 * 1024 * 1024,
    coerceWgpuPerfProfile,
    resolveGpuRingBuffer,
  } = resolversMod;
  const {
    normalizeWgpuDisplayBounds,
    configureCanvasContextWithViewFormats,
  } = presentSurfaceMod;
  const { ensureRtBvhPreludeLoaded } = fallbackShadersMod;
  const {
    normalizeValidationErrorType,
    sanitizeValidationErrorMessage,
    sanitizeGpuAdapterInfo,
  } = deviceRecoveryMod;
  const {
    DRAIN_RING_REUSE_OPTS,
    DRAIN_RING_REUSE_COALESCE_OPTS,
    DRAIN_RING_REUSE_NO_COALESCE_OPTS,
  } = passDispatchMod;
  const {
    DEFAULT_TELEMETRY_INTERVAL_MS = 250,
    DEFAULT_TELEMETRY_MISSING_LIMIT = 64,
    toNonNegativeInt,
    buildGpuTelemetrySnapshot,
    buildGpuStatsReply,
  } = telemetrySnapshotMod;
  const DEFAULT_RING_TELEMETRY_INTERVAL_MS = 1000;

  function createWgpuWorkerHandler(options = {}) {
    const postMessage = typeof options.postMessage === 'function' ? options.postMessage : () => {};
    const injectedRingCtor = typeof options.GpuRingBuffer === 'function' ? options.GpuRingBuffer : null;
    const hasExplicitTelemetryInterval =
      typeof options.telemetryIntervalMs === 'number' &&
      Number.isFinite(options.telemetryIntervalMs) &&
      options.telemetryIntervalMs >= 0;
    const telemetryIntervalMs = hasExplicitTelemetryInterval ? options.telemetryIntervalMs : DEFAULT_TELEMETRY_INTERVAL_MS;
    const ringTelemetryIntervalMs = hasExplicitTelemetryInterval ? options.telemetryIntervalMs : DEFAULT_RING_TELEMETRY_INTERVAL_MS;
    const telemetryMissingLimit =
      Number.isInteger(options.telemetryMissingLimit) && options.telemetryMissingLimit >= 0
        ? options.telemetryMissingLimit
        : DEFAULT_TELEMETRY_MISSING_LIMIT;
    const telemetryNow = typeof options.now === 'function' ? options.now : () => Date.now();
    const onFirstPresent =
      typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
    const onFirstVisibleFrame =
      typeof options.onFirstVisibleFrame === 'function' ? options.onFirstVisibleFrame : null;
    const onValidationError =
      typeof options.onValidationError === 'function' ? options.onValidationError : null;

    const initialProcessor = options.processor || null;
    const state = {
      canvas: options.canvas || null,
      processor: initialProcessor,
      pendingGuestMemory: null,
      swapchain: options.swapchain || (initialProcessor && initialProcessor.swapchain) || null,
      attachedRing: initialProcessor && initialProcessor.ring ? initialProcessor.ring : null,
      currentGpuAdapter:
        options.gpuAdapter && typeof options.gpuAdapter === 'object'
          ? Object.freeze(sanitizeGpuAdapterInfo(options.gpuAdapter))
          : initialProcessor && initialProcessor.gpuAdapter && typeof initialProcessor.gpuAdapter === 'object'
            ? Object.freeze(sanitizeGpuAdapterInfo(initialProcessor.gpuAdapter))
            : null,
      preloadedInDefaultInit: false,
      prewarmBridge: null,
      ownsPrewarmBridge: false,
      boundPrewarmProcessor: null,
      prewarmMsgRequestType: 'prewarm-task',
      pendingPrewarmMessages: [],
      pendingPerfProfile: options.perfProfile !== undefined ? options.perfProfile : null,
      pendingDisplayBounds: options.displayBounds !== undefined ? options.displayBounds : null,
    };

    let lastTelemetryEmitMs = -Infinity;
    let firstPresentNotified = false;
    let firstVisibleFrameNotified = false;
    let unbindValidationListener = null;
    let unbindFirstVisibleFrameListener = null;
    const pipelineWarm =
      pipelineWarmListMod && pipelineWarmListMod.createWorkerAttacher(options, () => state.processor);

    function resolveWgpuCommandProcessor() {
      if (typeof options.WgpuCommandProcessor === 'function') {
        return options.WgpuCommandProcessor;
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6Wgpu &&
        typeof globalThis.PlayGta6Wgpu.WgpuCommandProcessor === 'function'
      ) {
        return globalThis.PlayGta6Wgpu.WgpuCommandProcessor;
      }
      if (typeof require === 'function') {
        try {
          const mod = require('./wgpu_worker.js');
          if (mod && typeof mod.WgpuCommandProcessor === 'function') {
            return mod.WgpuCommandProcessor;
          }
        } catch (_) {
          // Ignore circular require fallback error.
        }
      }
      throw new Error('WgpuCommandProcessor unavailable');
    }

    function emitValidationError(record, totalCount) {
      const cleanRecord = {
        seq: record.seq,
        type: record.type,
        message: record.message,
        timestampMs: record.timestampMs,
      };
      const count = toNonNegativeInt(totalCount, cleanRecord.seq);
      postMessage({
        type: 'gpu-validation-error',
        error: cleanRecord,
        totalCount: count,
      });
      if (onValidationError) {
        try {
          onValidationError({ ...cleanRecord }, count);
        } catch (_) {
          // Non-fatal validation error callback failure.
        }
      }
    }

    function getActiveGpuAdapter() {
      if (state.processor && state.processor._gpuAdapter && typeof state.processor._gpuAdapter === 'object') {
        return state.processor._gpuAdapter;
      }
      if (state.currentGpuAdapter && typeof state.currentGpuAdapter === 'object') {
        return state.currentGpuAdapter;
      }
      return null;
    }

    function emitFirstVisibleFrame(info = {}) {
      if (firstVisibleFrameNotified) {
        return false;
      }
      firstVisibleFrameNotified = true;
      const payload = {
        type: 'first-visible-frame',
        firstVisibleFrame: true,
        firstVisibleFrameMs:
          typeof info.firstVisibleFrameMs === 'number' && Number.isFinite(info.firstVisibleFrameMs)
            ? info.firstVisibleFrameMs
            : telemetryNow(),
        firstPresentMs:
          typeof info.firstPresentMs === 'number' && Number.isFinite(info.firstPresentMs)
            ? info.firstPresentMs
            : null,
        blackLoadingMs:
          typeof info.blackLoadingMs === 'number' && Number.isFinite(info.blackLoadingMs)
            ? Math.max(0, info.blackLoadingMs)
            : 0,
        presentCount: toNonNegativeInt(info.presentCount, 0),
        realPackDrawsThisFrame: toNonNegativeInt(info.realPackDrawsThisFrame, 0),
        fallbackDrawsThisFrame: toNonNegativeInt(info.fallbackDrawsThisFrame, 0),
        drawsThisFrame: toNonNegativeInt(info.drawsThisFrame, 0),
        gpuAdapter:
          info.gpuAdapter && typeof info.gpuAdapter === 'object'
            ? sanitizeGpuAdapterInfo(info.gpuAdapter)
            : getActiveGpuAdapter(),
      };
      if (typeof info.source === 'string' && info.source.length > 0) {
        payload.source = info.source;
      }
      if (typeof info.maxLuma === 'number' && Number.isFinite(info.maxLuma)) {
        payload.maxLuma = Math.max(0, Math.min(255, Math.floor(info.maxLuma)));
      }
      if (
        typeof info.suppressedBlackFrames === 'number' &&
        Number.isFinite(info.suppressedBlackFrames)
      ) {
        payload.suppressedBlackFrames = toNonNegativeInt(info.suppressedBlackFrames, 0);
      }
      if (
        typeof info.swapchainProbeErrorCount === 'number' &&
        Number.isFinite(info.swapchainProbeErrorCount)
      ) {
        payload.swapchainProbeErrorCount = toNonNegativeInt(info.swapchainProbeErrorCount, 0);
      }
      postMessage(payload);
      if (onFirstVisibleFrame) {
        try {
          onFirstVisibleFrame(payload);
        } catch (_) {
          // Non-fatal telemetry callback error.
        }
      }
      return true;
    }

    function bindProcessorFirstVisibleFrame(targetProcessor) {
      if (unbindFirstVisibleFrameListener) {
        try {
          unbindFirstVisibleFrameListener();
        } catch (_) {
          // Ignore cleanup errors on prior processor.
        }
        unbindFirstVisibleFrameListener = null;
      }
      if (!targetProcessor) {
        return;
      }
      if (
        state.currentGpuAdapter &&
        !targetProcessor._gpuAdapter &&
        typeof targetProcessor.setGpuAdapter === 'function'
      ) {
        targetProcessor.setGpuAdapter(state.currentGpuAdapter);
      } else if (
        !state.currentGpuAdapter &&
        targetProcessor._gpuAdapter &&
        typeof targetProcessor._gpuAdapter === 'object'
      ) {
        state.currentGpuAdapter = Object.freeze(sanitizeGpuAdapterInfo(targetProcessor._gpuAdapter));
      }
      if (typeof targetProcessor.addFirstVisibleFrameListener === 'function') {
        unbindFirstVisibleFrameListener = targetProcessor.addFirstVisibleFrameListener((info) => {
          emitFirstVisibleFrame(info);
        });
      }
    }

    function bindProcessorValidationErrors(targetProcessor) {
      if (unbindValidationListener) {
        try {
          unbindValidationListener();
        } catch (_) {
          // Ignore cleanup errors on prior processor/device.
        }
        unbindValidationListener = null;
      }
      bindProcessorDeviceLoss(targetProcessor);
      bindProcessorFirstVisibleFrame(targetProcessor);
      if (!targetProcessor) {
        return;
      }
      if (
        state.swapchain &&
        !targetProcessor.swapchain &&
        typeof targetProcessor.attachSwapchain === 'function'
      ) {
        targetProcessor.attachSwapchain(state.swapchain);
      }
      if (typeof targetProcessor.addValidationErrorListener === 'function') {
        unbindValidationListener = targetProcessor.addValidationErrorListener(
          (record, totalCount) => {
            emitValidationError(record, totalCount);
          }
        );
        return;
      }
      const dev = targetProcessor.device;
      if (dev && typeof dev.addEventListener === 'function') {
        let localSeq = 0;
        const fallbackHandler = (event) => {
          const rawError =
            event && typeof event === 'object' && 'error' in event ? event.error : event;
          const type = normalizeValidationErrorType(rawError, event);
          const rawMsg =
            rawError && typeof rawError === 'object' && typeof rawError.message === 'string'
              ? rawError.message
              : event && typeof event === 'object' && typeof event.message === 'string'
                ? event.message
                : typeof rawError === 'string'
                  ? rawError
                  : rawError !== null && rawError !== undefined
                    ? String(rawError)
                    : '';
          const message = sanitizeValidationErrorMessage(rawMsg);
          const tsVal = telemetryNow();
          const timestampMs =
            typeof tsVal === 'number' && Number.isFinite(tsVal) ? tsVal : Date.now();
          localSeq += 1;
          emitValidationError({ seq: localSeq, type, message, timestampMs }, localSeq);
        };
        dev.addEventListener('uncapturederror', fallbackHandler);
        unbindValidationListener = () => {
          if (typeof dev.removeEventListener === 'function') {
            try {
              dev.removeEventListener('uncapturederror', fallbackHandler);
            } catch (_) {
              // Ignore removal failures.
            }
          }
        };
      }
    }

    function notifyHandlerFirstPresent(info) {
      if (firstPresentNotified) {
        return false;
      }
      firstPresentNotified = true;
      if (onFirstPresent) {
        try {
          onFirstPresent(info);
        } catch (_) {
          // Non-fatal telemetry callback error.
        }
      }
      return true;
    }

    function emitTelemetry(overrideOptions = {}) {
      const ts = telemetryNow();
      const snap = buildGpuTelemetrySnapshot(state.processor, {
        limit:
          overrideOptions.limit !== undefined ? overrideOptions.limit : telemetryMissingLimit,
        timestamp: ts,
      });
      if (overrideOptions.id !== undefined) {
        snap.id = overrideOptions.id;
      }
      postMessage(snap);
      return snap;
    }

    function maybeEmitFrameTelemetry(prevFrameCount, nextFrameCount, intervalMs = telemetryIntervalMs) {
      if (nextFrameCount <= prevFrameCount) {
        return false;
      }
      const nowMs = telemetryNow();
      const reachedFirstFrame = prevFrameCount === 0 && nextFrameCount >= 1;
      const isFrameOne = nextFrameCount === 1;
      const throttleElapsed =
        lastTelemetryEmitMs === -Infinity || nowMs - lastTelemetryEmitMs >= intervalMs;

      if (reachedFirstFrame || isFrameOne || throttleElapsed) {
        lastTelemetryEmitMs = nowMs;
        emitTelemetry();
        return true;
      }
      return false;
    }

    const initHelpers = workerInitMod.createWgpuWorkerInitHelpers({
      state,
      options,
      postMessage,
      injectedRingCtor,
      telemetryNow,
      pipelineWarm,
      resolveWgpuCommandProcessor,
      bindProcessorValidationErrors,
      bindProcessorFirstVisibleFrame,
      notifyHandlerFirstPresent,
      emitTelemetry,
    });
    const {
      detachWorkerPrewarmBridge,
      pumpWorkerPrewarmBridge,
      bindProcessorPrewarmBridge,
      preloadBootShaderAssets,
      bindProcessorDeviceLoss,
      defaultInitGpu,
    } = initHelpers;

    if (state.processor) {
      bindProcessorValidationErrors(state.processor);
      bindProcessorPrewarmBridge(state.processor);
    }

    const initGpu = typeof options.initGpu === 'function' ? options.initGpu : defaultInitGpu;

    function attachRingFromMessage(msg) {
      const ringSource = msg.ring || msg.ringSab;
      if (!ringSource) {
        throw new Error('attachRing requires ringSab or ring');
      }
      const RingCtor =
        ringSource &&
        (typeof ringSource.drainInto === 'function' ||
          typeof ringSource.drainBatchZeroAlloc === 'function' ||
          typeof ringSource.drainTo === 'function')
          ? null
          : resolveGpuRingBuffer(msg.GpuRingBuffer || injectedRingCtor);
      state.attachedRing = RingCtor
        ? new RingCtor(ringSource, { byteOffset: msg.byteOffset || 0 })
        : ringSource;
      if (state.processor) {
        state.processor.attachRing(state.attachedRing);
      }
      postMessage({
        ringAttached: true,
        capacityBytes: state.attachedRing.capacityBytes,
      });
      return state.attachedRing;
    }

    // W363: Reusable options scratch + shared resolved promise for hot synchronous handleMessage paths
    // (avoids per-message Uint8Array, options, and Promise/async-frame allocations).
    const cmdBufferExecOpts = { reuseResult: true, byteLength: 0 };
    const cmdBufferExecCoalesceOpts = { reuseResult: true, byteLength: 0, coalescePresents: true };
    const splashPresentOptsScratch = {
      nowMs: undefined,
      respectPacing: undefined,
      chromaOrder: undefined,
      loadOp: undefined,
      colorRange: undefined,
      targetWidth: undefined,
      targetHeight: undefined,
    };
    const RESOLVED_VOID_PROMISE = Promise.resolve();
    // Wave-4 (#663): Worker-side pending command-batch queue for coalescing back-to-back Presents
    // arriving while async init or a shader-compile stall is active.
    let initInFlight = false;
    const pendingCommandBatches = [];

    function extractRawBatchBuffer(payload) {
      if (!payload || typeof payload !== 'object') {
        return null;
      }
      if (payload.cmdBuffer) {
        return payload.cmdBuffer;
      }
      if (payload.type === 'submit' || payload.type === 'executeBatch') {
        return payload.buffer || payload.commands || payload.data || null;
      }
      return null;
    }

    function flushPendingCommandBatches() {
      if (!state.processor || pendingCommandBatches.length === 0) {
        return { frameCount: state.processor ? toNonNegativeInt(state.processor.frameCount, 0) : 0, presents: 0, coalescedPresents: 0 };
      }
      const queued = pendingCommandBatches.splice(0, pendingCommandBatches.length);
      if (
        state.pendingGuestMemory &&
        state.processor._guestMemory !== state.pendingGuestMemory &&
        typeof state.processor.attachGuestMemory === 'function'
      ) {
        state.processor.attachGuestMemory(state.pendingGuestMemory);
      }
      const prevFrames = toNonNegativeInt(state.processor.frameCount, 0);
      const recyclable = [];
      for (let i = 0; i < queued.length; i += 1) {
        const p = queued[i];
        if (
          p &&
          (p.frameLuminance !== undefined || p.luminance !== undefined) &&
          typeof state.processor.setFrameLuminanceMeta === 'function'
        ) {
          state.processor.setFrameLuminanceMeta(
            p.frameLuminance !== undefined ? p.frameLuminance : p.luminance
          );
        }
        const rawBuf = extractRawBatchBuffer(p);
        if (
          p &&
          p.recycleBuffer === true &&
          p.cmdBuffer === rawBuf &&
          isPlainArrayBuffer(rawBuf) &&
          rawBuf.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
          rawBuf.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
        ) {
          recyclable.push(rawBuf);
        }
      }
      let result;
      try {
        if (typeof state.processor.executeCommandBatches === 'function') {
          result = state.processor.executeCommandBatches(queued);
        } else {
          let presents = 0;
          for (let i = 0; i < queued.length; i += 1) {
            const rawBuf = extractRawBatchBuffer(queued[i]);
            if (rawBuf) {
              const r = state.processor.executeCommandBuffer(rawBuf, DRAIN_RING_REUSE_OPTS);
              presents += r && typeof r.presents === 'number' ? r.presents : 0;
            }
          }
          result = { frameCount: toNonNegativeInt(state.processor.frameCount, prevFrames), presents, coalescedPresents: 0 };
        }
      } finally {
        for (let i = 0; i < recyclable.length; i += 1) {
          const rawBuf = recyclable[i];
          if (state.processor._cachedCmdBuffer === rawBuf) {
            state.processor._cachedCmdBuffer = null;
            state.processor._cachedCmdView = null;
          }
          try {
            postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: rawBuf }, [rawBuf]);
          } catch (_) {
            // Ignore transfer errors if the buffer was detached or the channel closed.
          }
        }
      }
      if (result && result.presents > 0) {
        if (prevFrames === 0 && result.frameCount >= 1) {
          notifyHandlerFirstPresent({
            type: 'first-present',
            firstPresent: true,
            source: 'command-buffer',
            frameIndex: 0,
            framesPresented: result.frameCount,
            timestamp: telemetryNow(),
            gpuAdapter: getActiveGpuAdapter(),
          });
        }
        postMessage({ frame: result.frameCount });
        maybeEmitFrameTelemetry(prevFrames, result.frameCount, ringTelemetryIntervalMs);
        pumpWorkerPrewarmBridge();
      }
      return result;
    }

    async function handleAsyncInitWithCanvas(payload) {
      initInFlight = true;
      try {
        state.preloadedInDefaultInit = false;
        await ensureRtBvhPreludeLoaded();
        const created = await initGpu(
          payload.canvas,
          payload.width || 1280,
          payload.height || 720,
          payload
        );
        if (created && created !== state.processor) {
          state.processor = created;
          state.swapchain = created.swapchain || state.swapchain;
          lastTelemetryEmitMs = -Infinity;
          firstPresentNotified = false;
          firstVisibleFrameNotified = false;
          bindProcessorValidationErrors(state.processor);
          bindProcessorPrewarmBridge(state.processor, payload);
        } else if (state.processor) {
          bindProcessorPrewarmBridge(state.processor, payload);
        }
        if (
          state.processor &&
          state.pendingGuestMemory &&
          state.processor._guestMemory !== state.pendingGuestMemory &&
          typeof state.processor.attachGuestMemory === 'function'
        ) {
          state.processor.attachGuestMemory(state.pendingGuestMemory);
        }
        if (
          state.processor &&
          payload.displayBounds !== undefined &&
          typeof state.processor.setDisplayBounds === 'function'
        ) {
          state.pendingDisplayBounds = payload.displayBounds;
          state.processor.setDisplayBounds(payload.displayBounds);
        } else if (
          state.processor &&
          state.pendingDisplayBounds !== null &&
          state.processor._displayBounds === null &&
          typeof state.processor.setDisplayBounds === 'function'
        ) {
          state.processor.setDisplayBounds(state.pendingDisplayBounds);
        }
        if (
          state.processor &&
          payload.perfProfile !== undefined &&
          payload.perfProfile !== null &&
          typeof state.processor.applyPerfProfile === 'function'
        ) {
          state.pendingPerfProfile = payload.perfProfile;
          state.processor.applyPerfProfile(payload.perfProfile);
        } else if (
          state.processor &&
          state.pendingPerfProfile !== null &&
          state.processor._perfProfile === null &&
          typeof state.processor.applyPerfProfile === 'function'
        ) {
          state.processor.applyPerfProfile(state.pendingPerfProfile);
        }
        if (
          state.processor &&
          payload.enableResourceReplay !== undefined &&
          typeof state.processor.setEnableResourceReplay === 'function'
        ) {
          state.processor.setEnableResourceReplay(payload.enableResourceReplay !== false);
        }
        if (
          state.processor &&
          payload.enableShadowBufferReplay !== undefined &&
          typeof state.processor.setEnableShadowBufferReplay === 'function'
        ) {
          state.processor.setEnableShadowBufferReplay(payload.enableShadowBufferReplay !== false);
        }
        if (payload.ringSab || payload.ring) {
          attachRingFromMessage(payload);
        } else if (state.attachedRing && state.processor) {
          state.processor.attachRing(state.attachedRing);
        }
        if (!state.preloadedInDefaultInit && state.processor) {
          await preloadBootShaderAssets(state.processor, payload);
        }
      } catch (err) {
        postMessage({ error: String(err) });
      } finally {
        initInFlight = false;
        if (state.processor && pendingCommandBatches.length > 0) {
          flushPendingCommandBatches();
        } else if (!state.processor && pendingCommandBatches.length > 0) {
          const abandoned = pendingCommandBatches.splice(0, pendingCommandBatches.length);
          for (let i = 0; i < abandoned.length; i += 1) {
            const p = abandoned[i];
            const rawBuf = extractRawBatchBuffer(p);
            if (
              p &&
              p.recycleBuffer === true &&
              p.cmdBuffer === rawBuf &&
              isPlainArrayBuffer(rawBuf) &&
              rawBuf.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
              rawBuf.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
            ) {
              try {
                postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: rawBuf }, [rawBuf]);
              } catch (_) {
                // Ignore transfer errors if the buffer was detached or the channel closed.
              }
            }
          }
        }
      }
    }

    async function handleAsyncInitExisting(payload) {
      try {
        await ensureRtBvhPreludeLoaded();
        if (payload.displayBounds !== undefined && typeof state.processor.setDisplayBounds === 'function') {
          state.pendingDisplayBounds = payload.displayBounds;
          state.processor.setDisplayBounds(payload.displayBounds);
        }
        if (
          payload.perfProfile !== undefined &&
          payload.perfProfile !== null &&
          typeof state.processor.applyPerfProfile === 'function'
        ) {
          state.pendingPerfProfile = payload.perfProfile;
          state.processor.applyPerfProfile(payload.perfProfile);
        }
        if (
          payload.enableResourceReplay !== undefined &&
          typeof state.processor.setEnableResourceReplay === 'function'
        ) {
          state.processor.setEnableResourceReplay(payload.enableResourceReplay !== false);
        }
        if (
          payload.enableShadowBufferReplay !== undefined &&
          typeof state.processor.setEnableShadowBufferReplay === 'function'
        ) {
          state.processor.setEnableShadowBufferReplay(payload.enableShadowBufferReplay !== false);
        }
        await preloadBootShaderAssets(state.processor, payload);
      } catch (err) {
        postMessage({ error: String(err) });
      }
    }

    async function handleAsyncLoadShaderPack(payload) {
      try {
        await ensureRtBvhPreludeLoaded();
        const packUrl =
          typeof payload.loadShaderPack === 'string'
            ? payload.loadShaderPack
            : typeof payload.shaderPackUrl === 'string'
              ? payload.shaderPackUrl
              : typeof payload.url === 'string'
                ? payload.url
                : null;
        const loadSummary = packUrl
          ? await preloadBootShaderAssets(state.processor, {
              ...payload,
              shaderPackUrl: packUrl,
            })
          : { shaderPackLoaded: false, shaderPackShaders: 0 };
        const packStats =
          state.processor.wgslPackCache && typeof state.processor.wgslPackCache.getStats === 'function'
            ? state.processor.wgslPackCache.getStats()
            : null;
        const packMode = packStats && typeof packStats.mode === 'string' ? packStats.mode : 'buffer';
        postMessage({
          id: payload.id,
          shaderPackLoaded: loadSummary.shaderPackLoaded,
          shaderCount: loadSummary.shaderPackShaders,
          mode: packMode,
          rangedPackActive: packMode === 'ranged' || packMode === 'mixed',
          rangedPackThresholdBytes:
            state.processor && state.processor._activeShaderPackStreamThresholdBytes !== undefined
              ? toNonNegativeInt(
                  state.processor._activeShaderPackStreamThresholdBytes,
                  DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
                )
              : DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
        });
      } catch (err) {
        postMessage({ error: String(err) });
      }
    }

    const drainRingAgain = () => handleMessage({ type: 'drain-ring' }); // #2419 sliced drain continuation
    function handleMessage(msg) {
      const payload = msg || {};
      try {
        if (state.processor) (ringDrainSlicerMod.settleBeforeMessage ? ringDrainSlicerMod.settleBeforeMessage(state.processor, payload, drainRingAgain) : state.processor._drainSlicer && state.processor._drainSlicer.settleBefore(payload, drainRingAgain));
        if (payload.init && payload.canvas) {
          return handleAsyncInitWithCanvas(payload);
        } else if (payload.init && state.processor) {
          return handleAsyncInitExisting(payload);
        } else if (payload.resize && state.canvas) {
          const nextW = Math.max(1, payload.width | 0);
          const nextH = Math.max(1, payload.height | 0);
          if (payload.displayBounds !== undefined) {
            state.pendingDisplayBounds = payload.displayBounds;
            if (state.processor && typeof state.processor.setDisplayBounds === 'function') {
              state.processor.setDisplayBounds(payload.displayBounds);
            } else {
              const boundSwap = (state.processor && state.processor.swapchain) || state.swapchain;
              if (boundSwap && !boundSwap.isDestroyed && typeof boundSwap.setDisplayBounds === 'function') {
                boundSwap.setDisplayBounds(payload.displayBounds);
              }
            }
          }
          const activeSwapchain = (state.processor && state.processor.swapchain) || state.swapchain;
          if (
            activeSwapchain &&
            !activeSwapchain.isDestroyed &&
            typeof activeSwapchain.resize === 'function'
          ) {
            activeSwapchain.resize(nextW, nextH, payload.devicePixelRatio || 1);
          } else {
            const dimChanged = state.canvas.width !== nextW || state.canvas.height !== nextH;
            state.canvas.width = nextW;
            state.canvas.height = nextH;
            if (
              dimChanged &&
              state.processor &&
              !state.processor.firstVisibleFrame &&
              state.processor._swapchainProbeSupported !== false &&
              state.processor.ctx &&
              state.processor.device
            ) {
              const resizeCfg = {
                device: state.processor.device,
                format: state.processor.format,
                alphaMode: state.processor._alphaMode || 'opaque',
              };
              if (state.processor._swapchainViewFormat) {
                resizeCfg.viewFormats = [state.processor._swapchainViewFormat];
              }
              try {
                configureCanvasContextWithViewFormats(state.processor.ctx, resizeCfg);
              } catch (_) {
                // Ignore best-effort raw canvas reconfigure errors.
              }
            }
          }
          if (state.processor && typeof state.processor.onResize === 'function') {
            state.processor.onResize(nextW, nextH);
          }
        } else if (payload.attachRing) {
          attachRingFromMessage(payload);
        } else if (payload.loadReflectionManifest && state.processor) {
          state.processor.loadReflectionManifest(payload.loadReflectionManifest);
          const stats = state.processor.getStats();
          postMessage({
            id: payload.id,
            reflectionLoaded: true,
            shaderCount: stats.reflectionShaderCount,
          });
        } else if (
          (payload.loadShaderPack ||
            payload.type === 'load-shader-pack' ||
            payload.type === 'loadShaderPack') &&
          state.processor
        ) {
          return handleAsyncLoadShaderPack(payload);
        } else if (payload.type === state.prewarmMsgRequestType || payload.type === 'prewarm-task') {
          if (initInFlight && !state.prewarmBridge) {
            state.pendingPrewarmMessages.push(payload);
          } else if (state.prewarmBridge && typeof state.prewarmBridge.handleMessage === 'function') {
            state.prewarmBridge.handleMessage(payload);
          } else if (payload.task && typeof payload.task === 'object') {
            postMessage({
              type: 'prewarm-task-result',
              id: Number(payload.task.id) >>> 0,
              ok: false,
              buildNs: 0,
              error: 'prewarm bridge unavailable',
            });
          }
        } else if (payload.type === 'request-gpu-telemetry') {
          emitTelemetry({
            id: payload.id,
            limit: payload.limit,
          });
        } else if (payload.missingShaders && state.processor) {
          const missingOpts =
            payload.limit !== undefined ? { limit: payload.limit } : undefined;
          postMessage({
            id: payload.id,
            missingShaders:
              typeof state.processor.getMissingShaders === 'function'
                ? state.processor.getMissingShaders(missingOpts)
                : [],
            shaderFallbackStats:
              typeof state.processor.getShaderFallbackStats === 'function'
                ? state.processor.getShaderFallbackStats()
                : null,
            missingShaderSummary:
              typeof state.processor.getMissingShaderSummary === 'function'
                ? state.processor.getMissingShaderSummary(missingOpts)
                : null,
          });
        } else if (
          payload.stats ||
          payload.type === 'gpu-stats' ||
          payload.type === 'request-gpu-stats'
        ) {
          const stats =
            state.processor && typeof state.processor.getStats === 'function' ? state.processor.getStats() : null;
          if (payload.type === 'gpu-stats' || payload.type === 'request-gpu-stats') {
            postMessage(
              buildGpuStatsReply(
                state.processor,
                stats,
                state.prewarmBridge,
                getActiveGpuAdapter(),
                payload.id
              )
            );
          } else {
            postMessage({
              id: payload.id,
              stats,
              gpuAdapter: (stats && stats.gpuAdapter) || getActiveGpuAdapter(),
            });
          }
        } else if (
          (payload.type === 'set-state.swapchain-tonemap' || payload.setSwapchainToneMapOptions) &&
          state.processor &&
          typeof state.processor.setSwapchainToneMapOptions === 'function'
        ) {
          const toneMapOpts =
            payload.setSwapchainToneMapOptions &&
            typeof payload.setSwapchainToneMapOptions === 'object'
              ? payload.setSwapchainToneMapOptions
              : payload;
          const result = state.processor.setSwapchainToneMapOptions(toneMapOpts);
          postMessage({
            id: payload.id,
            type: 'state.swapchain-tonemap-updated',
            ...result,
          });
        } else if ((payload.type === 'scene-transition' || payload.sceneTransition) && state.processor) {
          const reclaimed =
            typeof state.processor.notifySceneTransition === 'function'
              ? state.processor.notifySceneTransition(payload.maxIdleFrames)
              : typeof state.processor.trimTransientMemory === 'function'
                ? state.processor.trimTransientMemory(payload)
                : {
                    reclaimedCount: 0,
                    reclaimedBytes: 0,
                    stagingReclaimedSlabs: 0,
                    stagingReclaimedBytes: 0,
                    rtReclaimedCount: 0,
                    rtReclaimedBytes: 0,
                  };
          if (payload.id !== undefined || payload.type === 'scene-transition') {
            const reply = {
              type: 'scene-transition',
              reclaimedCount: toNonNegativeInt(reclaimed && reclaimed.reclaimedCount, 0),
              reclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.reclaimedBytes, 0),
              stagingReclaimedSlabs: toNonNegativeInt(
                reclaimed && reclaimed.stagingReclaimedSlabs,
                0
              ),
              stagingReclaimedBytes: toNonNegativeInt(
                reclaimed && reclaimed.stagingReclaimedBytes,
                0
              ),
              rtReclaimedCount: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedCount, 0),
              rtReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedBytes, 0),
            };
            if (payload.id !== undefined) {
              reply.id = payload.id;
            }
            postMessage(reply);
          }
        } else if (
          (payload.type === 'trim-transient-memory' ||
            payload.type === 'memory-pressure' ||
            payload.trimTransientMemory) &&
          state.processor
        ) {
          const reclaimed =
            typeof state.processor.trimTransientMemory === 'function'
              ? state.processor.trimTransientMemory(payload)
              : typeof state.processor.notifySceneTransition === 'function'
                ? state.processor.notifySceneTransition(payload.maxIdleFrames)
                : {
                    reclaimedCount: 0,
                    reclaimedBytes: 0,
                    stagingReclaimedSlabs: 0,
                    stagingReclaimedBytes: 0,
                    rtReclaimedCount: 0,
                    rtReclaimedBytes: 0,
                  };
          let pressureResult = null;
          if (
            typeof payload.level === 'string' &&
            typeof state.processor.applyMemoryPressure === 'function'
          ) {
            try {
              pressureResult = state.processor.applyMemoryPressure(payload.level, payload);
            } catch (_) {
              // Invalid pressure level never crashes the worker message loop.
            }
          }
          const reply = {
            type: payload.type || 'trim-transient-memory',
            reclaimedCount: toNonNegativeInt(reclaimed && reclaimed.reclaimedCount, 0),
            reclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.reclaimedBytes, 0),
            stagingReclaimedSlabs: toNonNegativeInt(reclaimed && reclaimed.stagingReclaimedSlabs, 0),
            stagingReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.stagingReclaimedBytes, 0),
            rtReclaimedCount: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedCount, 0),
            rtReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedBytes, 0),
          };
          if (pressureResult !== null) {
            reply.pressureResult = pressureResult;
            reply.memoryPressure =
              typeof state.processor.getMemoryPressureStats === 'function'
                ? state.processor.getMemoryPressureStats()
                : null;
          }
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        } else if (payload.type === 'present-splash-frame' || payload.type === 'bink-frame') {
          const framePayload =
            payload.frame && typeof payload.frame === 'object' ? payload.frame : payload;
          const requestedFrameIndex =
            framePayload && Number.isInteger(framePayload.frameIndex)
              ? framePayload.frameIndex
              : Number.isInteger(payload.frameIndex)
                ? payload.frameIndex
                : null;

          if (
            !state.processor ||
            !state.processor.device ||
            !state.processor.ctx ||
            typeof state.processor.presentSplashFrame !== 'function'
          ) {
            const errMsg = !state.processor
              ? 'WebGPU processor/device is not initialized yet'
              : !state.processor.device
                ? 'WebGPU device is not ready yet'
                : !state.processor.ctx
                  ? 'WebGPU canvas context is not ready yet'
                  : 'WgpuCommandProcessor does not support presentSplashFrame';
            const errorReply = {
              type: 'splash-frame-presented',
              frameIndex: requestedFrameIndex,
              framesPresented: state.processor ? toNonNegativeInt(state.processor.frameCount, 0) : 0,
              ok: false,
              error: errMsg,
            };
            if (payload.id !== undefined) {
              errorReply.id = payload.id;
            }
            postMessage(errorReply);
            return RESOLVED_VOID_PROMISE;
          }

          if (state.processor.isDeviceRecovering === true) {
            // W100: drop splash/Bink frames cleanly while the lost device is being re-acquired.
            const recoveringReply = {
              type: 'splash-frame-presented',
              frameIndex: requestedFrameIndex,
              framesPresented: toNonNegativeInt(state.processor.frameCount, 0),
              ok: false,
              reason: 'device-recovering',
              error: 'WebGPU device recovery in progress',
            };
            if (payload.id !== undefined) {
              recoveringReply.id = payload.id;
            }
            postMessage(recoveringReply);
            return RESOLVED_VOID_PROMISE;
          }

          const prevFrames = toNonNegativeInt(state.processor.frameCount, 0);
          splashPresentOptsScratch.nowMs = payload.nowMs;
          splashPresentOptsScratch.respectPacing = payload.respectPacing;
          splashPresentOptsScratch.chromaOrder =
            framePayload.chromaOrder !== undefined ? framePayload.chromaOrder : payload.chromaOrder;
          splashPresentOptsScratch.loadOp =
            framePayload.loadOp !== undefined ? framePayload.loadOp : payload.loadOp;
          splashPresentOptsScratch.colorRange =
            framePayload.colorRange !== undefined ? framePayload.colorRange : payload.colorRange;
          splashPresentOptsScratch.targetWidth =
            payload.targetWidth !== undefined
              ? payload.targetWidth
              : state.canvas && Number.isInteger(state.canvas.width) && state.canvas.width > 0
                ? state.canvas.width
                : undefined;
          splashPresentOptsScratch.targetHeight =
            payload.targetHeight !== undefined
              ? payload.targetHeight
              : state.canvas && Number.isInteger(state.canvas.height) && state.canvas.height > 0
                ? state.canvas.height
                : undefined;

          const result = state.processor.presentSplashFrame(framePayload, splashPresentOptsScratch);
          const framesPresented = toNonNegativeInt(
            result && result.framesPresented !== undefined
              ? result.framesPresented
              : state.processor.frameCount,
            prevFrames
          );
          const reply = {
            type: 'splash-frame-presented',
            frameIndex:
              result && result.frameIndex !== undefined ? result.frameIndex : requestedFrameIndex,
            framesPresented,
            ok: Boolean(result && result.ok),
          };
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          if (result && result.firstPresent) {
            reply.firstPresent = true;
          }
          if (result && !result.ok) {
            if (result.error) {
              reply.error = result.error;
            }
            if (result.reason) {
              reply.reason = result.reason;
            }
          }
          postMessage(reply);

          if (result && result.ok && result.presented) {
            if (result.firstPresent || (prevFrames === 0 && framesPresented >= 1)) {
              const firstPresentInfo = {
                type: 'first-present',
                firstPresent: true,
                source: result.source || 'splash',
                frameIndex: reply.frameIndex,
                framesPresented,
                width: result.width,
                height: result.height,
                timestamp: telemetryNow(),
                gpuAdapter: getActiveGpuAdapter(),
              };
              if (notifyHandlerFirstPresent(firstPresentInfo)) {
                postMessage(firstPresentInfo);
              }
            }
            maybeEmitFrameTelemetry(prevFrames, framesPresented);
            pumpWorkerPrewarmBridge();
          }
        } else if (payload.type === 'apply-perf-profile' || payload.applyPerfProfile !== undefined) {
          const rawProfile =
            payload.applyPerfProfile !== undefined &&
            payload.applyPerfProfile !== true
              ? payload.applyPerfProfile
              : payload.perfProfile !== undefined
                ? payload.perfProfile
                : payload.profile !== undefined
                  ? payload.profile
                  : payload.preset !== undefined
                    ? payload.preset
                    : payload;
          const coerced = coerceWgpuPerfProfile(rawProfile, options.perfProfileApi);
          state.pendingPerfProfile = coerced;
          let result = null;
          if (state.processor && typeof state.processor.applyPerfProfile === 'function') {
            result = state.processor.applyPerfProfile(coerced);
          } else if (state.prewarmBridge && typeof state.prewarmBridge === 'object') {
            if (typeof state.prewarmBridge.applyPerfProfile === 'function') {
              state.prewarmBridge.applyPerfProfile(coerced);
            } else if (
              typeof state.prewarmBridge.setMaxInFlight === 'function' &&
              Number.isInteger(coerced.prewarmMaxInFlight) &&
              coerced.prewarmMaxInFlight >= 1
            ) {
              state.prewarmBridge.setMaxInFlight(coerced.prewarmMaxInFlight);
            }
          }
          const reply = {
            type: 'perf-profile-applied',
            ok: true,
            profile: (result && result.profile) || coerced.name || null,
            perfProfile: coerced,
          };
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        } else if (payload.type === 'set-display-bounds' || payload.setDisplayBounds !== undefined) {
          let rawBounds = null;
          if (payload.displayBounds !== undefined) {
            rawBounds = payload.displayBounds;
          } else if (
            payload.setDisplayBounds !== undefined &&
            payload.setDisplayBounds !== true
          ) {
            rawBounds = payload.setDisplayBounds;
          } else if (
            payload.screenWidth !== undefined ||
            payload.screenHeight !== undefined ||
            payload.maxDisplayWidth !== undefined ||
            payload.maxDisplayHeight !== undefined
          ) {
            rawBounds = {
              screenWidth: payload.screenWidth,
              screenHeight: payload.screenHeight,
              devicePixelRatio: payload.devicePixelRatio ?? payload.dpr,
              maxDisplayWidth: payload.maxDisplayWidth,
              maxDisplayHeight: payload.maxDisplayHeight,
              maxTextureDimension2D: payload.maxTextureDimension2D,
            };
          }
          const normalizedBounds =
            rawBounds === null ? null : normalizeWgpuDisplayBounds(rawBounds);
          state.pendingDisplayBounds = normalizedBounds;
          let reconfigured = false;
          if (state.processor && typeof state.processor.setDisplayBounds === 'function') {
            const res = state.processor.setDisplayBounds(normalizedBounds);
            reconfigured = Boolean(res && res.reconfigured);
          } else {
            const activeSwapchain = (state.processor && state.processor.swapchain) || state.swapchain;
            if (
              activeSwapchain &&
              !activeSwapchain.isDestroyed &&
              typeof activeSwapchain.setDisplayBounds === 'function'
            ) {
              reconfigured = Boolean(activeSwapchain.setDisplayBounds(normalizedBounds));
            }
          }
          const reply = {
            type: 'display-bounds-updated',
            ok: true,
            displayBounds: normalizedBounds ? { ...normalizedBounds } : null,
            reconfigured,
          };
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        } else if (payload.type === 'attach-guest-memory') {
          state.pendingGuestMemory = payload.buffer || null;
          if (state.processor && typeof state.processor.attachGuestMemory === 'function') {
            state.processor.attachGuestMemory(state.pendingGuestMemory);
          }
        } else if (payload.type === 'write-tiled-texture' && state.processor) {
          const result =
            typeof state.processor.detileTiledTextureUpload === 'function'
              ? state.processor.detileTiledTextureUpload(payload)
              : typeof state.processor.writeTiledTextureToGpu === 'function'
                ? state.processor.writeTiledTextureToGpu(
                    payload.textureId !== undefined ? payload.textureId : payload.texId,
                    payload.tiledBytes !== undefined ? payload.tiledBytes : payload.data,
                    payload.layoutDesc || payload.layout || payload,
                    payload.options || payload
                  )
                : {
                    ok: false,
                    usedGpu: false,
                    fallback: false,
                    error: 'writeTiledTextureToGpu unavailable',
                  };
          const reply = {
            type: 'tiled-texture-written',
            ok: Boolean(result && result.ok),
            usedGpu: Boolean(result && result.usedGpu),
            fallback: Boolean(result && result.fallback),
            bytesDetiled: toNonNegativeInt(result && result.bytesDetiled, 0),
          };
          if (result && result.reason) {
            reply.reason = String(result.reason);
          }
          if (result && result.error) {
            reply.error = String(result.error);
          }
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        } else if (payload.destroy && state.processor) {
          if (unbindValidationListener) {
            try {
              unbindValidationListener();
            } catch (_) {
              // Ignore cleanup errors.
            }
            unbindValidationListener = null;
          }
          if (unbindFirstVisibleFrameListener) {
            try {
              unbindFirstVisibleFrameListener();
            } catch (_) {
              // Ignore cleanup errors.
            }
            unbindFirstVisibleFrameListener = null;
          }
          // W100: intentional host destroy must never trigger device-loss recovery.
          bindProcessorDeviceLoss(null);
          detachWorkerPrewarmBridge();
          state.pendingPrewarmMessages.length = 0;
          if (typeof state.processor.destroy === 'function') {
            state.processor.destroy();
          }
          state.swapchain = null;
          postMessage({ id: payload.id, destroyed: true });
        } else if ((payload.drainRing || payload.type === 'drain-ring') && state.processor) {
          if (
            state.pendingGuestMemory &&
            state.processor._guestMemory !== state.pendingGuestMemory &&
            typeof state.processor.attachGuestMemory === 'function'
          ) {
            state.processor.attachGuestMemory(state.pendingGuestMemory);
          }
          const prevFrames = toNonNegativeInt(state.processor.frameCount, 0);
          const result = state.processor.drainRing(DRAIN_RING_REUSE_OPTS);
          if (result.presents > 0) {
            if (prevFrames === 0 && result.frameCount >= 1) {
              notifyHandlerFirstPresent({
                type: 'first-present',
                firstPresent: true,
                source: 'command-buffer',
                frameIndex: 0,
                framesPresented: result.frameCount,
                timestamp: telemetryNow(),
                gpuAdapter: getActiveGpuAdapter(),
              });
            }
            postMessage({ frame: result.frameCount });
            maybeEmitFrameTelemetry(prevFrames, result.frameCount, ringTelemetryIntervalMs);
            pumpWorkerPrewarmBridge();
          }
          if (state.processor._drainSlicer) state.processor._drainSlicer.afterDrain(result, drainRingAgain);
          if (ringDrainWakerMod.armFor) ringDrainWakerMod.armFor(state.processor, drainRingAgain); // #2419 wake on ring writes, not only on relayed drain-ring
        } else if (
          payload.type === 'execute-batch-queue' &&
          Array.isArray(payload.batches) &&
          state.processor
        ) {
          for (let i = 0; i < payload.batches.length; i += 1) {
            pendingCommandBatches.push(payload.batches[i]);
          }
          flushPendingCommandBatches();
        } else if (
          initInFlight &&
          !state.processor &&
          extractRawBatchBuffer(payload) !== null
        ) {
          pendingCommandBatches.push(payload);
        } else if (
          !state.processor &&
          !initInFlight &&
          payload.recycleBuffer === true &&
          isPlainArrayBuffer(payload.cmdBuffer) &&
          payload.cmdBuffer.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
          payload.cmdBuffer.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
        ) {
          try {
            postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: payload.cmdBuffer }, [
              payload.cmdBuffer,
            ]);
          } catch (_) {
            // Ignore transfer errors if the buffer was detached or the channel closed.
          }
        } else if (
          state.processor &&
          (payload.cmdBuffer ||
            ((payload.type === 'submit' || payload.type === 'executeBatch') &&
              (payload.buffer || payload.commands || payload.data)))
        ) {
          const rawBatchBuffer =
            payload.cmdBuffer || payload.buffer || payload.commands || payload.data;
          const isRawArrayBuffer = isPlainArrayBuffer(rawBatchBuffer);
          const isRawSharedBuffer =
            typeof SharedArrayBuffer !== 'undefined' &&
            rawBatchBuffer &&
            typeof rawBatchBuffer === 'object' &&
            (rawBatchBuffer instanceof SharedArrayBuffer ||
              Object.prototype.toString.call(rawBatchBuffer) === '[object SharedArrayBuffer]');
          const hasValidByteLength =
            typeof payload.byteLength === 'number' &&
            Number.isInteger(payload.byteLength) &&
            payload.byteLength >= 0 &&
            rawBatchBuffer &&
            typeof rawBatchBuffer.byteLength === 'number' &&
            payload.byteLength <= rawBatchBuffer.byteLength;
          const WgpuProcCtor =
            typeof options.WgpuCommandProcessor === 'function'
              ? options.WgpuCommandProcessor
              : typeof globalThis !== 'undefined' && globalThis.PlayGta6Wgpu
                ? globalThis.PlayGta6Wgpu.WgpuCommandProcessor
                : null;
          const canPassDirectByteLength =
            hasValidByteLength &&
            (isRawArrayBuffer || isRawSharedBuffer) &&
            Boolean(WgpuProcCtor && WgpuProcCtor.prototype && state.processor.executeCommandBuffer === WgpuProcCtor.prototype.executeCommandBuffer);
          const batchInput =
            hasValidByteLength && (isRawArrayBuffer || isRawSharedBuffer) && !canPassDirectByteLength
              ? new Uint8Array(rawBatchBuffer, 0, payload.byteLength)
              : rawBatchBuffer;
          const shouldRecycle =
            payload.recycleBuffer === true &&
            payload.cmdBuffer === rawBatchBuffer &&
            isRawArrayBuffer &&
            rawBatchBuffer.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
            rawBatchBuffer.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES;
          if (
            (payload.frameLuminance !== undefined || payload.luminance !== undefined) &&
            typeof state.processor.setFrameLuminanceMeta === 'function'
          ) {
            state.processor.setFrameLuminanceMeta(
              payload.frameLuminance !== undefined ? payload.frameLuminance : payload.luminance
            );
          }
          if (
            state.pendingGuestMemory &&
            state.processor._guestMemory !== state.pendingGuestMemory &&
            typeof state.processor.attachGuestMemory === 'function'
          ) {
            state.processor.attachGuestMemory(state.pendingGuestMemory);
          }
          const hasExplicitCoalesce =
            typeof payload.coalescePresents === 'boolean' ||
            typeof payload.coalescePresent === 'boolean';
          const explicitCoalescePresents =
            typeof payload.coalescePresents === 'boolean'
              ? payload.coalescePresents
              : payload.coalescePresent === true;
          const prevFrames = toNonNegativeInt(state.processor.frameCount, 0);
          let result;
          try {
            if (canPassDirectByteLength) {
              if (hasExplicitCoalesce) {
                cmdBufferExecCoalesceOpts.byteLength = payload.byteLength;
                cmdBufferExecCoalesceOpts.coalescePresents = explicitCoalescePresents;
                result = state.processor.executeCommandBuffer(batchInput, cmdBufferExecCoalesceOpts);
              } else {
                cmdBufferExecOpts.byteLength = payload.byteLength;
                result = state.processor.executeCommandBuffer(batchInput, cmdBufferExecOpts);
              }
            } else if (hasExplicitCoalesce) {
              result = state.processor.executeCommandBuffer(
                batchInput,
                explicitCoalescePresents
                  ? DRAIN_RING_REUSE_COALESCE_OPTS
                  : DRAIN_RING_REUSE_NO_COALESCE_OPTS
              );
            } else {
              result = state.processor.executeCommandBuffer(batchInput, DRAIN_RING_REUSE_OPTS);
            }
          } finally {
            if (shouldRecycle) {
              if (state.processor._cachedCmdBuffer === rawBatchBuffer) {
                state.processor._cachedCmdBuffer = null;
                state.processor._cachedCmdView = null;
              }
              try {
                postMessage(
                  { type: 'recycle-cmd-buffer', cmdBuffer: rawBatchBuffer },
                  [rawBatchBuffer]
                );
              } catch (_) {
                // Ignore transfer errors if the buffer was detached or the channel closed.
              }
            } else if (
              isRawArrayBuffer &&
              rawBatchBuffer.byteLength > 4 * 1024 * 1024 &&
              state.processor._cachedCmdBuffer === rawBatchBuffer
            ) {
              state.processor._cachedCmdBuffer = null;
              state.processor._cachedCmdView = null;
            }
          }
          if (result.presents > 0) {
            if (prevFrames === 0 && result.frameCount >= 1) {
              notifyHandlerFirstPresent({
                type: 'first-present',
                firstPresent: true,
                source: 'command-buffer',
                frameIndex: 0,
                framesPresented: result.frameCount,
                timestamp: telemetryNow(),
                gpuAdapter: getActiveGpuAdapter(),
              });
            }
            postMessage({ frame: result.frameCount });
            maybeEmitFrameTelemetry(prevFrames, result.frameCount);
            pumpWorkerPrewarmBridge();
          }
        }
      } catch (err) {
        postMessage({ error: String(err) });
      }
      return RESOLVED_VOID_PROMISE;
    }

    return {
      handleMessage,
      enqueueCommandBatch(batchPayload) {
        if (extractRawBatchBuffer(batchPayload) !== null || batchPayload instanceof ArrayBuffer || ArrayBuffer.isView(batchPayload)) {
          pendingCommandBatches.push(batchPayload);
        }
        return pendingCommandBatches.length;
      },
      flushCommandQueue: flushPendingCommandBatches,
      get pendingCommandBatchCount() {
        return pendingCommandBatches.length;
      },
      get processor() {
        return state.processor;
      },
      get prewarmBridge() {
        return state.prewarmBridge;
      },
      get swapchain() { return (state.processor && state.processor.swapchain) || state.swapchain; },
      get ring() { return state.attachedRing; },
      get deviceGeneration() { return (state.processor && state.processor.deviceGeneration) || 0; },
      get deviceRecoveryGeneration() { return (state.processor && state.processor.deviceRecoveryGeneration) || 0; },
      get deviceRecoveryCount() { return (state.processor && state.processor.deviceRecoveryCount) || 0; },
    };
  }

  const exportedApi = Object.freeze({
    createWgpuWorkerHandler,
    DEFAULT_RING_TELEMETRY_INTERVAL_MS,
    RECYCLE_CMD_BUFFER_MIN_BYTES,
    RECYCLE_CMD_BUFFER_MAX_BYTES,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuWorkerMessageHandler = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
