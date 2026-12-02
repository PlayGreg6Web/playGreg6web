// Runtime launchers (Wasm64 loader worker + WebGPU G5 smoke demo fallback),
// SplashOverlay adapter, and PlayGta6AppHandle lifecycle handle extracted from
// web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import { SESSION_MODE } from '../runtime/session_controller.js';
import { SmokeDemoRunner } from '../demo/run_smoke_demo.js';
import {
  DEFAULT_CANVAS_FORMAT,
  FRAME_PRESENTED_HUD_THROTTLE_MS,
  HIDDEN_HUD_FRAME_METRICS_THROTTLE_MS,
  isEventTargetLike,
  isPositiveFinite,
  parseWebGpuFramePresentedLabel,
  shouldLogWebGpuPresentedFrame,
} from './config_and_urls.js';
import {
  buildWorkerPerfInitPayloads,
  displayBoundsKey,
  resolveDisplayBounds,
  toCloneablePerfProfile,
} from './display_and_perf.js';

function computePhaseProgressRatio(progress) {
  if (!progress || typeof progress !== 'object') {
    return null;
  }
  if (typeof progress.pct === 'number' && Number.isFinite(progress.pct)) {
    return Math.min(1, Math.max(0, progress.pct / 100));
  }
  if (typeof progress.progressPct === 'number' && Number.isFinite(progress.progressPct)) {
    return Math.min(1, Math.max(0, progress.progressPct / 100));
  }
  const loaded = Number(progress.loadedBytes);
  const total = Number(progress.totalBytes);
  if (Number.isFinite(loaded) && Number.isFinite(total) && total > 0) {
    return Math.min(1, Math.max(0, loaded / total));
  }
  return null;
}

const PRIMARY_PRELOAD_PROGRESS_ASSETS = new Set(['pgim', 'bundle', 'shaderpack', 'wasm']);

function isPrimaryPreloadProgress(progress) {
  if (!progress || typeof progress !== 'object') {
    return false;
  }
  if (typeof progress.phase === 'string' && progress.phase.trim().toLowerCase() === 'skipped') {
    return false;
  }
  if (typeof progress.asset !== 'string' || progress.asset.trim().length === 0) {
    return true;
  }
  return PRIMARY_PRELOAD_PROGRESS_ASSETS.has(progress.asset.trim().toLowerCase());
}

export function createSplashOverlayAdapter(splashOverlay) {
  if (!splashOverlay || typeof splashOverlay !== 'object') {
    return null;
  }
  const hasBootState = typeof splashOverlay.updateBootState === 'function';
  if (!hasBootState) {
    return splashOverlay;
  }
  return {
    init(payload = {}) {
      if (typeof splashOverlay.show === 'function') {
        splashOverlay.show();
      }
      if (payload.splashImage && typeof splashOverlay.setSplashImageUrl === 'function') {
        splashOverlay.setSplashImageUrl(payload.splashImage);
      }
      if (payload.tracer) {
        splashOverlay.updateBootState(payload.tracer);
      }
    },
    show(opts) {
      if (typeof splashOverlay.show === 'function') {
        splashOverlay.show(opts);
      }
    },
    setSplashImage(url) {
      if (typeof splashOverlay.setSplashImageUrl === 'function') {
        splashOverlay.setSplashImageUrl(url);
      } else if (typeof splashOverlay.setSplashImage === 'function') {
        splashOverlay.setSplashImage(url);
      }
    },
    update(payload = {}) {
      const base =
        payload.tracer && typeof payload.tracer === 'object' ? { ...payload.tracer } : {};
      const hasStage =
        typeof base.stage === 'string' && base.stage.length > 0 && base.stage !== 'NOT_STARTED';
      if (payload.progress && typeof payload.progress === 'object') {
        base.streamingProgress = payload.progress;
        if (isPrimaryPreloadProgress(payload.progress)) {
          const ratio = computePhaseProgressRatio(payload.progress);
          if (ratio !== null && base.phaseProgress === undefined) {
            base.phaseProgress = ratio;
          }
        }
      }
      if (payload.phase === 'DISCOVERING') {
        if (!hasStage) {
          base.stage = 'PGIM_LOAD';
          if (base.phaseProgress === undefined) {
            base.phaseProgress = 0.05;
          }
        }
        if (!base.statusText) {
          base.statusText = 'Discovering local boot assets...';
        }
      } else if (payload.phase === 'PRELOADING') {
        if (!hasStage) {
          base.stage = 'PGIM_LOAD';
        }
        if (!base.statusText) {
          base.statusText = 'Streaming guest image & shaders...';
        }
      } else if (payload.phase === 'LAUNCHING_RUNTIME') {
        if (!hasStage || base.stage === 'PGIM_LOAD') {
          base.stage = 'WASM_INIT';
        }
        if (!base.statusText) {
          base.statusText = 'Launching Wasm64 runtime...';
        }
      } else if (payload.phase === 'FALLBACK_SMOKE_DEMO') {
        if (!hasStage || base.stage === 'PGIM_LOAD') {
          base.stage = 'D3D12_INIT';
        }
        if (!base.statusText) {
          base.statusText = 'Starting WebGPU smoke demo...';
        }
      }
      splashOverlay.updateBootState(base);
    },
    updateProgress(progress) {
      const patch = { streamingProgress: progress };
      if (isPrimaryPreloadProgress(progress)) {
        const ratio = computePhaseProgressRatio(progress);
        if (ratio !== null) {
          patch.stage = 'PGIM_LOAD';
          patch.phaseProgress = ratio;
        }
      }
      splashOverlay.updateBootState(patch);
    },
    updateTracer(tracer) {
      splashOverlay.updateBootState(tracer);
    },
    dismiss(meta) {
      if (typeof splashOverlay.onFirstPresent === 'function') {
        splashOverlay.onFirstPresent(meta);
      } else if (typeof splashOverlay.dismiss === 'function') {
        splashOverlay.dismiss(meta);
      }
    },
    setLoadingAssetsProgress(progress) {
      if (typeof splashOverlay.setLoadingAssetsProgress === 'function') {
        splashOverlay.setLoadingAssetsProgress(progress);
      }
    },
    notifyFirstVisibleFrame(meta) {
      if (typeof splashOverlay.notifyFirstVisibleFrame === 'function') {
        splashOverlay.notifyFirstVisibleFrame(meta);
      } else if (typeof splashOverlay.dismiss === 'function') {
        splashOverlay.dismiss(meta);
      }
    },
    hide(hideOpts) {
      // Allow smooth dismiss fade or visible-frame hold to remain active until finished.
      const overlayState =
        typeof splashOverlay.getState === 'function' ? splashOverlay.getState() : null;
      if (overlayState && (overlayState.fading || overlayState.holdingForVisibleFrame)) {
        return;
      }
      if (typeof splashOverlay.hide === 'function') {
        if (hideOpts !== undefined) {
          splashOverlay.hide(hideOpts);
        } else {
          splashOverlay.hide();
        }
      }
    },
    destroy() {
      if (typeof splashOverlay.destroy === 'function') {
        splashOverlay.destroy();
      }
    },
  };
}

/**
 * Unified lifecycle handle returned by `bootstrapPlayGta6App(options)`.
 */
export class PlayGta6AppHandle {
  constructor(components) {
    this.session = components.session;
    this.perfMonitor = components.perfMonitor;
    this.crashReporter = components.crashReporter;
    this.inputProfiles = components.inputProfiles;
    this.inputBridge = components.inputBridge;
    this.audioEngine = components.audioEngine;
    this.storageManager = components.storageManager;
    this.bootTracer = components.bootTracer || null;
    this.splashOverlay = components.splashOverlay || null;
    this.gpuBootPanel = components.gpuBootPanel || null;
    this.pgimPreloader = components.pgimPreloader || null;
    this.bootOrchestrator = components.bootOrchestrator || null;
    this.bootUrlOptions = components.bootUrlOptions || null;

    this._perfProfileFallback = components.perfProfile || null;
    this._displayBoundsFallback = components.displayBounds || null;
    this._getPerfProfile = components.getPerfProfile || (() => this._perfProfileFallback);
    this._getDisplayBounds = components.getDisplayBounds || (() => this._displayBoundsFallback);
    this._setPerfProfile = components.setPerfProfile || (() => this._perfProfileFallback);
    this._setDisplayBounds = components.setDisplayBounds || (() => this._displayBoundsFallback);
    this._getSmokeRunner = components.getSmokeRunner;
    this._getWasmWorker = components.getWasmWorker;
    this._getDiagnosticsSnapshot = components.getDiagnosticsSnapshot || (() => null);
    this._getBootTelemetry = components.getBootTelemetry || (() => null);
    this._getFastBootPlan = components.getFastBootPlan || (() => null);
    this._getPhaseTelemetry = components.getPhaseTelemetry || (() => null);
    this._reclaimSoftMemory = components.reclaimSoftMemory || (async () => ({ ok: false }));
    this._registerReclaimHook = components.registerReclaimHook || (() => () => {});
    this._attachAudioRing = components.attachAudioRing || (() => null);
    this._unlockAudio =
      components.unlockAudio || (async () => ({ ok: false, state: 'idle', unlocked: false }));
    this._getAudioStatus = components.getAudioStatus || (() => null);
    this._requestPointerLock =
      components.requestPointerLock || (async () => ({ ok: false, locked: false }));
    this._exitPointerLock = components.exitPointerLock || (() => ({ ok: false, locked: false }));
    this._togglePointerLock =
      components.togglePointerLock || (async () => ({ ok: false, locked: false }));
    this._isPointerLocked = components.isPointerLocked || (() => false);
    this._notifyFirstPresent = components.notifyFirstPresent || (() => ({ ok: true }));
    this._notifyFirstVisibleFrame = components.notifyFirstVisibleFrame || (() => ({ ok: true }));
    this._recordFastBootMilestone = components.recordFastBootMilestone || (() => null);
    this._start = components.start;
    this._stop = components.stop;
    this._resize = components.resize;
    this._destroy = components.destroy;
    this._isDestroyed = components.isDestroyed;
  }

  get destroyed() {
    return this._isDestroyed();
  }

  get perfProfile() {
    return this._getPerfProfile();
  }

  get displayBounds() {
    return this._getDisplayBounds();
  }

  getSmokeRunner() {
    return this._getSmokeRunner();
  }

  getPerfProfile() {
    return this._getPerfProfile();
  }

  getDisplayBounds() {
    return this._getDisplayBounds();
  }

  setPerfProfile(profileOrName) {
    const next = this._setPerfProfile(profileOrName);
    this._perfProfileFallback = next;
    return next;
  }

  setDisplayBounds(boundsOrWidth, screenHeight, dpr) {
    const next = this._setDisplayBounds(boundsOrWidth, screenHeight, dpr);
    this._displayBoundsFallback = next;
    return next;
  }

  getWasmWorker() {
    return this._getWasmWorker();
  }

  getDiagnosticsSnapshot() {
    return this._getDiagnosticsSnapshot();
  }

  getBootTelemetry() {
    return this._getBootTelemetry();
  }

  getFastBootPlan() {
    return this._getFastBootPlan();
  }

  getPhaseTelemetry() {
    return this._getPhaseTelemetry();
  }

  reclaimSoftMemory(reason) {
    return this._reclaimSoftMemory(reason);
  }

  registerReclaimHook(hook) {
    return this._registerReclaimHook(hook);
  }

  attachAudioRing(mod, opts) {
    return this._attachAudioRing(mod, opts);
  }

  unlockAudio(opts) {
    return this._unlockAudio(opts);
  }

  getAudioStatus() {
    return this._getAudioStatus();
  }

  requestPointerLock(opts) {
    return this._requestPointerLock(opts);
  }

  exitPointerLock() {
    return this._exitPointerLock();
  }

  togglePointerLock(opts) {
    return this._togglePointerLock(opts);
  }

  isPointerLocked() {
    return this._isPointerLocked();
  }

  notifyFirstPresent(meta) {
    return this._notifyFirstPresent(meta);
  }

  notifyFirstVisibleFrame(meta) {
    return this._notifyFirstVisibleFrame(meta);
  }

  recordFastBootMilestone(milestone, meta) {
    return this._recordFastBootMilestone(milestone, meta);
  }

  start(opts) {
    return this._start(opts);
  }

  stop() {
    return this._stop();
  }

  resize(width, height, dpr) {
    return this._resize(width, height, dpr);
  }

  destroy() {
    return this._destroy();
  }
}

/**
 * Creates the Wasm64 loader worker and WebGPU G5 smoke-demo launchers.
 */
export function createRuntimeLaunchers({
  options,
  windowObj,
  navigatorObj,
  hud,
  perfMonitor,
  crashReporter,
  inputBridge,
  audioEngine,
  webgpuAdapterFactory,
  createWasmWorker,
  loaderUrl,
  dataBase,
  externalIoWorker,
  externalGpuWorker,
  smokeDemoOptions,
  maxDevicePixelRatio,
  swapchainOptions,
  resolvedRaf,
  resolvedCancelRaf,
  now,
  isHudHidden,
  recordDiscoveredBootAssets,
  resolveBootForwardFields,
  state,
  actions,
}) {
  let wasmLaunchGen = 0;
  let smokeLaunchGen = 0;
  const effectiveMaxDevicePixelRatio = isPositiveFinite(maxDevicePixelRatio)
    ? Math.max(1, maxDevicePixelRatio)
    : 2;

  async function terminateWorkerSafely(targetWorker) {
    if (!targetWorker || typeof targetWorker !== 'object') {
      return;
    }
    try {
      if (typeof targetWorker.terminate === 'function') {
        targetWorker.terminate();
      } else if (typeof targetWorker.stop === 'function') {
        await targetWorker.stop();
      } else if (typeof targetWorker.destroy === 'function') {
        await targetWorker.destroy();
      }
    } catch {
      // Ignore worker teardown errors during cleanup/cancellation.
    }
  }

  function notifyCanvasReplaced(nextCanvas, prevCanvas) {
    if (!state || typeof state !== 'object' || !Array.isArray(state._onCanvasReplaced)) {
      return;
    }
    const hooks = state._onCanvasReplaced.slice();
    for (let i = 0; i < hooks.length; i += 1) {
      if (typeof hooks[i] === 'function') {
        try {
          hooks[i](nextCanvas, prevCanvas);
        } catch {
          // Canvas rebind hooks must never disrupt runtime restart.
        }
      }
    }
  }

  // 6a. Wasm64 runtime launcher (spawns web/loader.js worker or injected createWasmWorker).
  async function startWasmRuntime(launchContext) {
    if (state.destroyed) {
      throw new Error('Cannot start Wasm64 runtime on a destroyed PlayGta6AppHandle');
    }

    const launchGen = ++wasmLaunchGen;

    // Tear down any prior active Wasm worker cleanly so rapid/overlapping restarts never leak.
    if (state.activeWasmHandle && typeof state.activeWasmHandle.stop === 'function') {
      const prevHandle = state.activeWasmHandle;
      state.activeWasmHandle = null;
      if (state.activeWasmWorker === prevHandle.worker) {
        state.activeWasmWorker = null;
      }
      try {
        await prevHandle.stop();
      } catch {
        // Ignore teardown errors from superseded handle.
      }
      if (state.destroyed) {
        throw new Error('PlayGta6AppHandle was destroyed while restarting Wasm64 worker');
      }
      if (launchGen !== wasmLaunchGen) {
        throw new Error('Wasm64 runtime launch superseded by a newer start or stop');
      }
    }

    actions.resetWasmPerfTracking();

    // Re-measure live layout dimensions right before launching the GPU worker so late
    // CSS layout / async preload resizes never lock in a stale initial backing store.
    if (
      isPositiveFinite(state.canvas && state.canvas.clientWidth) &&
      isPositiveFinite(state.canvas && state.canvas.clientHeight)
    ) {
      state.viewportWidth = state.canvas.clientWidth;
      state.viewportHeight = state.canvas.clientHeight;
      if (isPositiveFinite(windowObj && windowObj.devicePixelRatio)) {
        state.viewportDpr = Math.max(
          1,
          Math.min(windowObj.devicePixelRatio, effectiveMaxDevicePixelRatio)
        );
      }
    }

    const pixelWidth = Math.max(1, Math.round(state.viewportWidth * state.viewportDpr));
    const pixelHeight = Math.max(1, Math.round(state.viewportHeight * state.viewportDpr));
    if (launchContext && launchContext.serverStatus) {
      recordDiscoveredBootAssets(launchContext.serverStatus);
    }
    const liveBoundsBeforeLaunch = resolveDisplayBounds({
      windowObj,
      screenObj: options.screenObj,
      maxTextureDimension2D: options.maxTextureDimension2D,
      displayBounds: options.displayBounds,
      perfProfileApi: options.perfProfileApi,
    });
    if (liveBoundsBeforeLaunch) {
      state.activeDisplayBounds = liveBoundsBeforeLaunch;
      state.activePerfProfile = toCloneablePerfProfile(
        state.activePerfProfile,
        state.activeDisplayBounds
      );
    }
    state.lastSentDisplayBoundsKey = displayBoundsKey(state.activeDisplayBounds);
    const bootForwardFields = resolveBootForwardFields(launchContext);
    const workerPerfInitPayloads = buildWorkerPerfInitPayloads(
      state.activePerfProfile,
      state.activeDisplayBounds,
      {
        ...(bootForwardFields.wgslSubgroupsPackUrl
          ? { wgslSubgroupsPackUrl: bootForwardFields.wgslSubgroupsPackUrl }
          : {}),
        ...(typeof bootForwardFields.preferSubgroups === 'boolean'
          ? { preferSubgroups: bootForwardFields.preferSubgroups }
          : {}),
      }
    );

    let worker;
    if (createWasmWorker) {
      worker = await createWasmWorker({
        url: loaderUrl,
        canvas: state.canvas,
        width: pixelWidth,
        height: pixelHeight,
        cssWidth: state.viewportWidth,
        cssHeight: state.viewportHeight,
        dpr: state.viewportDpr,
        inputSab: inputBridge.sab,
        audioSab: audioEngine.sab,
        dataBase,
        ...bootForwardFields,
        launchContext,
      });
    } else {
      const WorkerCtor =
        (windowObj && typeof windowObj.Worker === 'function' && windowObj.Worker) ||
        (typeof Worker === 'function' ? Worker : null);
      if (!WorkerCtor) {
        throw new Error('Web Worker API is unavailable; cannot start Wasm64 loader worker');
      }
      worker = new WorkerCtor(loaderUrl);
    }

    if (!worker || typeof worker !== 'object') {
      throw new Error('Wasm64 worker factory did not return a valid Worker instance');
    }

    if (state.destroyed) {
      await terminateWorkerSafely(worker);
      throw new Error('PlayGta6AppHandle was destroyed while starting Wasm64 worker');
    }

    if (launchGen !== wasmLaunchGen) {
      await terminateWorkerSafely(worker);
      throw new Error('Wasm64 runtime launch superseded by a newer start or stop');
    }

    let stopped = false;
    let stopPromise = null;
    const perfUpdateOpts = { framesPresented: 0, detailedFrameRecorded: false };

    const isStaleOrStopped = () => stopped || state.destroyed || launchGen !== wasmLaunchGen;

    const onWorkerError = (ev) => {
      if (isStaleOrStopped()) {
        return;
      }
      const errObj =
        ev && ev.error !== undefined && ev.error !== null
          ? ev.error
          : ev instanceof Error
            ? ev
            : new Error(
                ev && typeof ev.message === 'string' && ev.message.length > 0
                  ? ev.message
                  : 'Wasm64 loader worker error'
              );
      crashReporter.recordError('worker_error', errObj, {
        source: 'wasmWorker',
        filename: ev && typeof ev.filename === 'string' ? ev.filename : undefined,
      });
      if (hud && typeof hud.setStatus === 'function') {
        try {
          hud.setStatus('Worker error', 'error');
        } catch {
          // Ignore HUD errors.
        }
      }
      if (hud && typeof hud.appendLog === 'function') {
        try {
          hud.appendLog(`loader worker error: ${errObj.message || errObj}`, 'error');
        } catch {
          // Ignore HUD errors.
        }
      }
    };

    const onMessageError = (ev) => {
      if (isStaleOrStopped()) {
        return;
      }
      crashReporter.recordError(
        'worker_error',
        new Error('Wasm64 loader worker message deserialization error'),
        { source: 'wasmWorker', eventType: ev?.type || 'messageerror' }
      );
    };

    const onWorkerMessage = (ev) => {
      if (isStaleOrStopped()) {
        return;
      }
      const data = ev && typeof ev === 'object' && ev.data !== undefined ? ev.data : ev;
      actions.handleWorkerMessage(data);
    };

    let usedAddEventListener = false;
    let prevOnError = null;
    let attachedWorkerMessageListener = false;
    let usedOnMessageProp = false;
    let prevOnMessage = null;
    let progressChannel = null;

    const detachWorkerListenersAndChannel = () => {
      if (usedAddEventListener) {
        usedAddEventListener = false;
        try {
          worker.removeEventListener('error', onWorkerError);
        } catch {
          // Ignore listener removal errors.
        }
        try {
          worker.removeEventListener('messageerror', onMessageError);
        } catch {
          // Ignore listener removal errors.
        }
      } else if (worker.onerror === onWorkerError) {
        try {
          worker.onerror = prevOnError;
        } catch {
          // Ignore onerror restore errors.
        }
      }

      if (attachedWorkerMessageListener) {
        attachedWorkerMessageListener = false;
        if (typeof worker.removeEventListener === 'function') {
          try {
            worker.removeEventListener('message', onWorkerMessage);
          } catch {
            // Ignore listener removal errors.
          }
        }
      } else if (usedOnMessageProp) {
        usedOnMessageProp = false;
        if (worker.onmessage === onWorkerMessage) {
          try {
            worker.onmessage = prevOnMessage;
          } catch {
            // Ignore onmessage restore errors.
          }
        }
      }

      if (progressChannel) {
        const ch = progressChannel;
        progressChannel = null;
        try {
          ch.onmessage = null;
        } catch {
          // Ignore channel handler clear errors.
        }
        try {
          ch.onmessageerror = null;
        } catch {
          // Ignore channel handler clear errors.
        }
        try {
          if (typeof ch.close === 'function') {
            ch.close();
          }
        } catch {
          // Ignore channel close errors.
        }
      }
    };

    try {
      if (isEventTargetLike(worker)) {
        usedAddEventListener = true;
        worker.addEventListener('error', onWorkerError);
        worker.addEventListener('messageerror', onMessageError);
      } else {
        prevOnError = worker.onerror ?? null;
        worker.onerror = onWorkerError;
      }

      if (typeof worker.addEventListener === 'function') {
        try {
          worker.addEventListener('message', onWorkerMessage);
          attachedWorkerMessageListener = true;
        } catch {
          attachedWorkerMessageListener = false;
        }
      } else if ('onmessage' in worker) {
        try {
          prevOnMessage = worker.onmessage ?? null;
          worker.onmessage = onWorkerMessage;
          usedOnMessageProp = true;
        } catch {
          usedOnMessageProp = false;
        }
      }

      let lastLoggedFrameNumber = 0;
      let lastLoggedFrameAtMs = -Infinity;
      let lastHudFrameMetricsAtMs = -Infinity;
      const BroadcastChannelCtor =
        windowObj && typeof windowObj.BroadcastChannel === 'function'
          ? windowObj.BroadcastChannel
          : null;
      if (BroadcastChannelCtor) {
        try {
          progressChannel = new BroadcastChannelCtor('game-progress');
          progressChannel.onmessage = (ev) => {
            if (isStaleOrStopped()) return;
            const data = ev && ev.data && typeof ev.data === 'object' ? ev.data : null;
            if (!data) return;

            // W366 fast-path: pure per-frame progress labels (`WebGPU frame #N presented`)
            // arrive at 30-60 Hz; bypass 32-source loader/perf scanning and performance.memory
            // sampling when no extra telemetry keys are attached.
            let fastPresentedFrameNum = null;
            if (
              data.type === undefined &&
              data.error === undefined &&
              data.metrics === undefined &&
              typeof data.label === 'string'
            ) {
              const parsedNum = parseWebGpuFramePresentedLabel(data.label);
              if (parsedNum !== null) {
                let hasExtraKeys = false;
                for (const key in data) {
                  if (
                    key !== 'label' &&
                    key !== 'framesPresented' &&
                    key !== 'presentCount' &&
                    key !== 'frame' &&
                    key !== 'frameCount' &&
                    key !== 'timestampMs' &&
                    key !== 'drawCalls' &&
                    key !== 'packetsProcessed' &&
                    key !== 'packetCount' &&
                    key !== 'computeDispatches'
                  ) {
                    hasExtraKeys = true;
                    break;
                  }
                }
                if (!hasExtraKeys) {
                  fastPresentedFrameNum = parsedNum;
                }
              }
            }

            if (fastPresentedFrameNum === null) {
              if (actions.handleWorkerMessage(data)) {
                return;
              }
              actions.ingestGpuAdapterFromPayload(data);
              actions.ingestLoaderTelemetry(data, { notify: true, parseLabel: true });
              if (data.metrics && hud && typeof hud.updateMetrics === 'function') {
                try {
                  hud.updateMetrics(data.metrics);
                } catch {
                  // Ignore HUD errors.
                }
              }
            }
            if (data.error) {
              // Skip duplicate worker_error crash/HUD logging when loader.js already
              // forwards the structured `gpu-validation-error` message over postMessage.
              if (data.gpuValidationForwarded === true) {
                return;
              }
              crashReporter.recordError('worker_error', String(data.error), {
                source: 'loader',
              });
              actions.feedBootLog(`ERROR: ${data.error}`);
              if (hud && typeof hud.appendLog === 'function') {
                try {
                  hud.appendLog(`ERROR: ${data.error}`, 'error');
                } catch {
                  // Ignore HUD errors.
                }
              }
            } else if (data.label) {
              const labelStr = String(data.label);
              const presentedFrameNum =
                fastPresentedFrameNum !== null
                  ? fastPresentedFrameNum
                  : parseWebGpuFramePresentedLabel(labelStr);
              if (presentedFrameNum !== null) {
                const frameNowMs = now();
                state.wgpuFramesPresented = Math.max(state.wgpuFramesPresented, presentedFrameNum);
                state.gpuTelemetry.presentCount = Math.max(
                  state.gpuTelemetry.presentCount,
                  presentedFrameNum
                );
                perfUpdateOpts.framesPresented = presentedFrameNum;
                actions.recordRealWasmPerfUpdate(data, perfUpdateOpts);
                if (!state.firstPresentNotified && presentedFrameNum >= 1) {
                  actions.notifyFirstPresent({
                    source: 'wgpu_worker',
                    frameIndex: 0,
                    framesPresented: presentedFrameNum,
                  });
                }
                if (actions.isSplashOverlayHolding()) {
                  actions.updateSplashLoadingAssetsProgress();
                }
                const hudFrameThrottleMs = isHudHidden()
                  ? HIDDEN_HUD_FRAME_METRICS_THROTTLE_MS
                  : FRAME_PRESENTED_HUD_THROTTLE_MS;
                if (
                  hud &&
                  typeof hud.updateMetrics === 'function' &&
                  (presentedFrameNum === 1 ||
                    frameNowMs - lastHudFrameMetricsAtMs >= hudFrameThrottleMs)
                ) {
                  lastHudFrameMetricsAtMs = frameNowMs;
                  try {
                    const snap =
                      perfMonitor && typeof perfMonitor.getSnapshot === 'function'
                        ? perfMonitor.getSnapshot()
                        : null;
                    const metricsPatch = {
                      framesPresented: state.wgpuFramesPresented,
                      totalFrames: state.wgpuFramesPresented,
                    };
                    if (
                      snap &&
                      snap.frames &&
                      typeof snap.frames.fps === 'number' &&
                      Number.isFinite(snap.frames.fps) &&
                      snap.frames.fps > 0
                    ) {
                      metricsPatch.fps = snap.frames.fps;
                    }
                    hud.updateMetrics(metricsPatch);
                  } catch {
                    // Ignore HUD metrics errors.
                  }
                }
                if (
                  shouldLogWebGpuPresentedFrame(presentedFrameNum, {
                    lastLoggedFrame: lastLoggedFrameNumber,
                    lastLoggedAtMs: lastLoggedFrameAtMs,
                    nowMs: frameNowMs,
                  })
                ) {
                  lastLoggedFrameNumber = presentedFrameNum;
                  lastLoggedFrameAtMs = frameNowMs;
                  crashReporter.recordLog('info', 'loader', labelStr);
                  actions.feedBootLog(labelStr);
                  if (hud && typeof hud.appendLog === 'function') {
                    try {
                      hud.appendLog(labelStr, 'info');
                    } catch {
                      // Ignore HUD errors.
                    }
                  }
                }
                return;
              }
              crashReporter.recordLog('info', 'loader', labelStr);
              actions.feedBootLog(labelStr);
              if (hud && typeof hud.appendLog === 'function') {
                try {
                  hud.appendLog(labelStr, labelStr.includes('ready') ? 'ok' : 'info');
                } catch {
                  // Ignore HUD errors.
                }
              }
            }
          };
        } catch {
          progressChannel = null;
        }
      }

      if (typeof worker.postMessage === 'function') {
        let transferCanvas = state.canvas;
        let transferList = null;
        if (state.canvas && typeof state.canvas.transferControlToOffscreen === 'function') {
          if (!state.canvasTransferredToOffscreen) {
            const offscreen = state.canvas.transferControlToOffscreen();
            state.canvasTransferredToOffscreen = true;
            state.transferredOffscreenCanvas = offscreen;
            transferCanvas = offscreen;
            transferList = [offscreen];
          } else if (
            state.canvas.parentNode &&
            typeof state.canvas.cloneNode === 'function' &&
            typeof state.canvas.parentNode.replaceChild === 'function'
          ) {
            const prevCanvas = state.canvas;
            const freshCanvas = prevCanvas.cloneNode(false);
            prevCanvas.parentNode.replaceChild(freshCanvas, prevCanvas);
            state.canvas = freshCanvas;
            notifyCanvasReplaced(freshCanvas, prevCanvas);
            const offscreen = state.canvas.transferControlToOffscreen();
            state.transferredOffscreenCanvas = offscreen;
            transferCanvas = offscreen;
            transferList = [offscreen];
          } else if (state.transferredOffscreenCanvas) {
            transferCanvas = state.transferredOffscreenCanvas;
          }
        }

        const pendingHandoff = state.pendingPgimHandoff;
        state.pendingPgimHandoff = null;
        const preloadedPgimEntries = [];
        if (Array.isArray(pendingHandoff)) {
          const seenBuffers = new Set();
          for (let i = 0; i < pendingHandoff.length; i += 1) {
            const item = pendingHandoff[i];
            const buf = item && typeof item === 'object' ? item.buffer : null;
            if (
              item &&
              typeof item.url === 'string' &&
              item.url.length > 0 &&
              item.versionVerified === true &&
              buf instanceof ArrayBuffer &&
              !buf.detached &&
              buf.byteLength > 0 &&
              !seenBuffers.has(buf)
            ) {
              seenBuffers.add(buf);
              preloadedPgimEntries.push({
                url: item.url,
                buffer: buf,
                size: buf.byteLength,
                etag: item.etag ?? null,
                lastModified: item.lastModified ?? null,
                versionVerified: true,
                validatorStrength: item.validatorStrength ?? null,
                versionProvenance: item.versionProvenance ?? null,
                createdAtMs: item.createdAtMs ?? null,
              });
              if (!transferList) {
                transferList = [];
              }
              transferList.push(buf);
            }
            if (item && typeof item === 'object') {
              item.buffer = null;
            }
          }
        }

        const initPayload = {
          canvas: transferCanvas,
          width: pixelWidth,
          height: pixelHeight,
          devicePixelRatio: 1,
          ...(swapchainOptions ? { swapchainOptions } : {}),
          inputSab: inputBridge.sab,
          audioSab: audioEngine.sab,
          dataBase,
          ...bootForwardFields,
          ...(preloadedPgimEntries.length > 0 ? { preloadedPgimEntries } : {}),
        };
        try {
          if (transferList && transferList.length > 0) {
            worker.postMessage(initPayload, transferList);
          } else {
            worker.postMessage(initPayload);
          }
        } catch (err) {
          for (let i = 0; i < preloadedPgimEntries.length; i += 1) {
            preloadedPgimEntries[i].buffer = null;
          }
          throw err;
        }
      }
    } catch (initErr) {
      stopped = true;
      detachWorkerListenersAndChannel();
      try {
        if (typeof worker.terminate === 'function') {
          worker.terminate();
        } else if (typeof worker.stop === 'function') {
          await worker.stop();
        } else if (typeof worker.destroy === 'function') {
          await worker.destroy();
        }
      } catch {
        // Preserve original init error.
      }
      throw initErr;
    }

    if (
      externalIoWorker &&
      typeof externalIoWorker.postMessage === 'function' &&
      state.activePerfProfile
    ) {
      try {
        externalIoWorker.postMessage({
          type: 'apply-perf-profile',
          perfProfile: workerPerfInitPayloads.ioWorker.perfProfile,
        });
      } catch {
        // Non-fatal external ioWorker perf profile forwarding error.
      }
    }
    if (externalGpuWorker && typeof externalGpuWorker.postMessage === 'function') {
      try {
        if (state.activePerfProfile) {
          externalGpuWorker.postMessage({
            type: 'apply-perf-profile',
            perfProfile: workerPerfInitPayloads.gpuWorker.perfProfile,
          });
        }
        if (state.activeDisplayBounds) {
          externalGpuWorker.postMessage({
            type: 'set-display-bounds',
            displayBounds: workerPerfInitPayloads.gpuWorker.displayBounds,
          });
        }
      } catch {
        // Non-fatal external gpuWorker perf profile / display bounds forwarding error.
      }
    }

    let lastSentPixelWidth = pixelWidth;
    let lastSentPixelHeight = pixelHeight;

    const wasmHandle = {
      mode: SESSION_MODE.WASM,
      worker,
      resize(nextWidth, nextHeight, nextDpr = state.viewportDpr) {
        if (isStaleOrStopped()) {
          return false;
        }
        if (!isPositiveFinite(nextWidth) || !isPositiveFinite(nextHeight)) {
          return false;
        }
        const safeDpr = isPositiveFinite(nextDpr) ? Math.max(1, nextDpr) : 1;
        const pw = Math.max(1, Math.round(nextWidth * safeDpr));
        const ph = Math.max(1, Math.round(nextHeight * safeDpr));
        if (pw === lastSentPixelWidth && ph === lastSentPixelHeight) {
          return false;
        }
        if (typeof worker.postMessage === 'function') {
          try {
            worker.postMessage({ resize: true, width: pw, height: ph });
            lastSentPixelWidth = pw;
            lastSentPixelHeight = ph;
            return true;
          } catch {
            return false;
          }
        }
        return false;
      },
      stop() {
        if (stopPromise) {
          return stopPromise;
        }
        if (stopped) {
          return Promise.resolve();
        }
        stopped = true;
        if (launchGen === wasmLaunchGen) {
          wasmLaunchGen += 1;
        }
        detachWorkerListenersAndChannel();
        if (state.activeWasmHandle === wasmHandle) {
          state.activeWasmHandle = null;
        }
        if (state.activeWasmWorker === worker) {
          state.activeWasmWorker = null;
        }

        stopPromise = (async () => {
          try {
            await terminateWorkerSafely(worker);
          } finally {
            if (state.activeWasmHandle === wasmHandle) {
              state.activeWasmHandle = null;
            }
            if (state.activeWasmWorker === worker) {
              state.activeWasmWorker = null;
            }
          }
        })();
        return stopPromise;
      },
      destroy() {
        return this.stop();
      },
    };

    state.activeWasmHandle = wasmHandle;
    state.activeWasmWorker = worker;
    if (typeof state._onWasmWorkerReady === 'function') {
      try {
        state._onWasmWorkerReady();
      } catch {
        // Non-fatal audio autoplay/state sync error.
      }
    }
    return wasmHandle;
  }

  // 6b. WebGPU G5 smoke demo launcher (used when dist/runtime.wasm is absent or preferSmoke: true).
  async function startSmokeDemo(launchContext) {
    if (state.destroyed) {
      throw new Error('Cannot start SmokeDemoRunner on a destroyed PlayGta6AppHandle');
    }
    const launchGen = ++smokeLaunchGen;

    if (state.activeSmokeRunner) {
      const prevRunner = state.activeSmokeRunner;
      state.activeSmokeRunner = null;
      try {
        if (!prevRunner.destroyed && typeof prevRunner.destroy === 'function') {
          prevRunner.destroy();
        }
      } catch {
        // Ignore teardown errors from superseded smoke runner.
      }
    }

    if (launchContext && launchContext.serverStatus) {
      recordDiscoveredBootAssets(launchContext.serverStatus);
    }
    if (!state.canvas || typeof state.canvas !== 'object') {
      throw new Error('Cannot start SmokeDemoRunner: canvas is not configured');
    }

    let adapter = null;
    let device = null;

    if (webgpuAdapterFactory) {
      const factoryResult = await webgpuAdapterFactory({
        navigatorObj,
        canvas: state.canvas,
        launchContext,
      });
      if (factoryResult && typeof factoryResult.requestDevice === 'function') {
        adapter = factoryResult;
        device = await adapter.requestDevice(smokeDemoOptions.deviceOptions);
      } else if (
        factoryResult &&
        factoryResult.device &&
        typeof factoryResult.device === 'object'
      ) {
        adapter = factoryResult.adapter || null;
        device = factoryResult.device;
      } else {
        throw new Error('WebGPU adapter factory did not return a valid GPUAdapter');
      }
    } else {
      const gpu = navigatorObj && navigatorObj.gpu;
      if (!gpu || typeof gpu.requestAdapter !== 'function') {
        throw new Error('WebGPU navigator.gpu.requestAdapter is unavailable');
      }
      adapter = await gpu.requestAdapter(smokeDemoOptions.adapterOptions);
      if (!adapter || typeof adapter.requestDevice !== 'function') {
        throw new Error('Failed to acquire WebGPU GPUAdapter');
      }
      device = await adapter.requestDevice(smokeDemoOptions.deviceOptions);
    }

    if (!device || typeof device !== 'object') {
      throw new Error('Failed to acquire WebGPU GPUDevice');
    }

    if (adapter && typeof adapter === 'object' && adapter.info) {
      actions.recordGpuAdapter(adapter.info);
    }

    if (state.destroyed || launchGen !== smokeLaunchGen) {
      if (typeof device.destroy === 'function') {
        try {
          device.destroy();
        } catch {
          // Ignore.
        }
      }
      throw new Error(
        state.destroyed
          ? 'PlayGta6AppHandle was destroyed while acquiring WebGPU device'
          : 'SmokeDemoRunner launch superseded by a newer start or stop'
      );
    }

    const gpu = navigatorObj && navigatorObj.gpu;
    const format =
      typeof smokeDemoOptions.format === 'string' && smokeDemoOptions.format.length > 0
        ? smokeDemoOptions.format
        : gpu && typeof gpu.getPreferredCanvasFormat === 'function'
          ? gpu.getPreferredCanvasFormat()
          : DEFAULT_CANVAS_FORMAT;

    let deviceStopped = false;
    const isSmokeStale = () => deviceStopped || state.destroyed || launchGen !== smokeLaunchGen;
    const onUncapturedError = (ev) => {
      if (isSmokeStale()) return;
      const errObj = ev && ev.error ? ev.error : ev;
      const sessionRecordsCrash =
        Boolean(state.session) && typeof state.session.recordGpuValidationError === 'function';
      if (!sessionRecordsCrash) {
        crashReporter.recordError('webgpu_validation', errObj, { source: 'smokeDemo' });
      }
      actions.recordValidationError(
        { error: errObj, source: 'smokeDemo' },
        { source: 'smokeDemo', skipCrashReporter: true, skipHudLog: true }
      );
    };

    const hasDeviceEvents = isEventTargetLike(device);
    if (hasDeviceEvents) {
      device.addEventListener('uncapturederror', onUncapturedError);
    }

    if (device.lost && typeof device.lost.then === 'function') {
      device.lost
        .then((info) => {
          if (isSmokeStale()) return;
          if (info && info.reason === 'destroyed') return;
          crashReporter.recordError('webgpu_device_lost', info || 'WebGPU device lost', {
            source: 'smokeDemo',
          });
        })
        .catch(() => {
          // Never allow device.lost rejections to surface as unhandled rejections.
        });
    }

    const cleanupDeviceListeners = () => {
      if (deviceStopped) {
        return;
      }
      deviceStopped = true;
      if (hasDeviceEvents) {
        try {
          device.removeEventListener('uncapturederror', onUncapturedError);
        } catch {
          // Ignore listener removal errors.
        }
      }
    };

    let runner = null;
    try {
      runner = new SmokeDemoRunner({
        ...smokeDemoOptions,
        device,
        canvas: state.canvas,
        format,
        width: state.viewportWidth,
        height: state.viewportHeight,
        devicePixelRatio: state.viewportDpr,
        inputSab: inputBridge.sab,
        perfMonitor,
        hud,
        ...(resolvedRaf ? { raf: resolvedRaf } : {}),
        ...(resolvedCancelRaf ? { cancelRaf: resolvedCancelRaf } : {}),
        now: smokeDemoOptions.now || now,
      });

      state.activeSmokeRunner = runner;
      if (smokeDemoOptions.autoStartLoop !== false) {
        runner.start();
      } else {
        runner.init();
      }
      actions.notifyFirstPresent({ source: 'smoke_demo' });
      if (actions.isSplashOverlayHolding()) {
        actions.notifyFirstVisibleFrame({ source: 'smoke_demo' });
      }
    } catch (smokeInitErr) {
      cleanupDeviceListeners();
      if (runner) {
        try {
          if (!runner.destroyed) {
            runner.destroy();
          }
        } catch {
          // Preserve original init error.
        }
        if (state.activeSmokeRunner === runner) {
          state.activeSmokeRunner = null;
        }
      }
      throw smokeInitErr;
    }

    let smokeStopped = false;
    return {
      mode: SESSION_MODE.SMOKE,
      runner,
      adapter,
      device,
      stop() {
        if (smokeStopped) {
          return;
        }
        smokeStopped = true;
        if (launchGen === smokeLaunchGen) {
          smokeLaunchGen += 1;
        }
        cleanupDeviceListeners();
        if (!runner.destroyed) {
          runner.destroy();
        }
        if (state.activeSmokeRunner === runner) {
          state.activeSmokeRunner = null;
        }
      },
      destroy() {
        this.stop();
      },
    };
  }

  return {
    startWasmRuntime,
    startSmokeDemo,
  };
}
