// Guest audio-ring attachment/retry controller, Web Audio first-gesture &
// gamepad unlock, pointer lock UX helpers, and visibility/pagehide/unload
// lifecycle extracted from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import { SESSION_STATE } from '../runtime/session_controller.js';
import { sanitizeString } from '../telemetry/crash_report.js';
import {
  DEFAULT_AUDIO_RING_MAX_RETRIES,
  DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS,
  isEventTargetLike,
  normalizeAudioOutputState,
  sanitizeDiagnosticText,
  sanitizePositiveInt,
  toNonNegativeInt,
  toSafeNonNegativeInt,
} from './config_and_urls.js';

const AUDIO_GESTURE_EVENTS = Object.freeze([
  'pointerdown',
  'keydown',
  'click',
  'touchstart',
  'gamepadconnected',
]);
const GAMEPAD_AUDIO_UNLOCK_POLL_MS = 120;
const GAMEPAD_AXIS_ACTIVITY_THRESHOLD = 0.25;
const NO_EXPORT_AUDIO_RING_RESULT = Object.freeze({ hasExport: false, ptr: null });

export function resolveAudioRingPtrFromModule(mod) {
  if (!mod || typeof mod !== 'object') {
    return NO_EXPORT_AUDIO_RING_RESULT;
  }
  const fn =
    typeof mod._playgta6_audio_ring === 'function'
      ? mod._playgta6_audio_ring
      : typeof mod.playgta6_audio_ring === 'function'
        ? mod.playgta6_audio_ring
        : mod.asm && typeof mod.asm._playgta6_audio_ring === 'function'
          ? mod.asm._playgta6_audio_ring
          : mod.asm && typeof mod.asm.playgta6_audio_ring === 'function'
            ? mod.asm.playgta6_audio_ring
            : mod.wasmExports && typeof mod.wasmExports._playgta6_audio_ring === 'function'
              ? mod.wasmExports._playgta6_audio_ring
              : mod.wasmExports && typeof mod.wasmExports.playgta6_audio_ring === 'function'
                ? mod.wasmExports.playgta6_audio_ring
                : null;
  if (!fn) {
    return NO_EXPORT_AUDIO_RING_RESULT;
  }
  try {
    return { hasExport: true, ptr: fn.call(mod) };
  } catch {
    return { hasExport: true, ptr: null };
  }
}

/**
 * Manages lazy `_playgta6_audio_ring()` attachment/retry and external worker
 * message listener bindings.
 */
export function createAudioRingManager({
  options,
  windowObj,
  globalObj,
  state,
  actions,
}) {
  const externalWorkerCleanups = [];
  const externalAudioWorker = options.audioWorker || null;
  let externalAudioWorkerReady =
    externalAudioWorker !== null ? options.audioWorkerReady !== false : false;
  const audioRingRetryConfig =
    options.audioRingRetry && typeof options.audioRingRetry === 'object'
      ? options.audioRingRetry
      : {};
  const resolvedSetTimeout =
    options.setTimeout ||
    audioRingRetryConfig.setTimeoutFn ||
    (windowObj && typeof windowObj.setTimeout === 'function'
      ? windowObj.setTimeout.bind(windowObj)
      : typeof setTimeout === 'function'
        ? (fn, ms) => setTimeout(fn, ms)
        : null);
  const resolvedClearTimeout =
    options.clearTimeout ||
    audioRingRetryConfig.clearTimeoutFn ||
    (windowObj && typeof windowObj.clearTimeout === 'function'
      ? windowObj.clearTimeout.bind(windowObj)
      : typeof clearTimeout === 'function'
        ? (id) => clearTimeout(id)
        : null);
  const scheduleAudioRingRetryFn =
    options.scheduleAudioRingRetry === null
      ? null
      : typeof options.scheduleAudioRingRetry === 'function'
        ? options.scheduleAudioRingRetry
        : (globalObj.PlayGta6Loader &&
            typeof globalObj.PlayGta6Loader.scheduleAudioRingRetry === 'function' &&
            globalObj.PlayGta6Loader.scheduleAudioRingRetry) ||
          (typeof globalThis !== 'undefined' &&
            globalThis.PlayGta6Loader &&
            typeof globalThis.PlayGta6Loader.scheduleAudioRingRetry === 'function' &&
            globalThis.PlayGta6Loader.scheduleAudioRingRetry) ||
          null;
  const attachRuntimeAudioRingFn =
    options.attachRuntimeAudioRing === null
      ? null
      : typeof options.attachRuntimeAudioRing === 'function'
        ? options.attachRuntimeAudioRing
        : (globalObj.PlayGta6Loader &&
            typeof globalObj.PlayGta6Loader.attachRuntimeAudioRing === 'function' &&
            globalObj.PlayGta6Loader.attachRuntimeAudioRing) ||
          (typeof globalThis !== 'undefined' &&
            globalThis.PlayGta6Loader &&
            typeof globalThis.PlayGta6Loader.attachRuntimeAudioRing === 'function' &&
            globalThis.PlayGta6Loader.attachRuntimeAudioRing) ||
          null;

  let boundAudioRingModule =
    options.wasmModule && typeof options.wasmModule === 'object' ? options.wasmModule : null;
  let audioRingController =
    options.audioRingController && typeof options.audioRingController === 'object'
      ? options.audioRingController
      : null;
  let ownsAudioRingController = false;

  function resolveExternalWasmModule(modOverride) {
    if (modOverride && typeof modOverride === 'object') {
      boundAudioRingModule = modOverride;
      return modOverride;
    }
    if (typeof options.getWasmModule === 'function') {
      try {
        const dynamicMod = options.getWasmModule();
        if (dynamicMod && typeof dynamicMod === 'object') {
          boundAudioRingModule = dynamicMod;
          return dynamicMod;
        }
      } catch {
        // Ignore dynamic module getter errors.
      }
    }
    return boundAudioRingModule;
  }

  function createFallbackAudioRingController() {
    const retryIntervalMs =
      sanitizePositiveInt(
        options.audioRingRetryIntervalMs !== undefined
          ? options.audioRingRetryIntervalMs
          : audioRingRetryConfig.retryIntervalMs
      ) ?? DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS;
    const maxRetries =
      toNonNegativeInt(
        options.audioRingMaxRetries !== undefined
          ? options.audioRingMaxRetries
          : audioRingRetryConfig.maxRetries,
        null
      ) ?? DEFAULT_AUDIO_RING_MAX_RETRIES;
    const autoRetry =
      options.audioRingAutoRetry !== false && audioRingRetryConfig.autoRetry !== false;
    const retryOnNoExport =
      options.audioRingRetryOnNoExport === true || audioRingRetryConfig.retryOnNoExport === true;

    let timerId = null;
    let retries = 0;
    let attempts = 0;
    let attached = false;
    let lastReason = null;
    let ctrlDestroyed = false;

    const clearTimer = () => {
      if (timerId !== null) {
        const id = timerId;
        timerId = null;
        if (typeof resolvedClearTimeout === 'function') {
          try {
            resolvedClearTimeout(id);
          } catch {
            // Ignore timer clear errors.
          }
        }
      }
    };

    const scheduleNext = () => {
      if (
        ctrlDestroyed ||
        state.destroyed ||
        attached ||
        !autoRetry ||
        timerId !== null ||
        retries >= maxRetries ||
        typeof resolvedSetTimeout !== 'function'
      ) {
        return false;
      }
      timerId = resolvedSetTimeout(() => {
        timerId = null;
        if (ctrlDestroyed || state.destroyed || attached) {
          return;
        }
        retries += 1;
        attempt(null, null);
      }, retryIntervalMs);
      return true;
    };

    const attempt = (modOverride, attachOpts) => {
      const audioRingTelemetry = state.audioRingTelemetry;
      if (ctrlDestroyed || state.destroyed) {
        return { attached: false, reason: 'destroyed' };
      }
      if (attached) {
        return { attached: true, alreadyAttached: true, reason: 'ok' };
      }
      attempts += 1;
      audioRingTelemetry.audioRingAttachAttempts = Math.max(
        audioRingTelemetry.audioRingAttachAttempts + 1,
        attempts
      );
      const targetMod = resolveExternalWasmModule(modOverride);
      if (!targetMod) {
        lastReason = 'no_export';
        audioRingTelemetry.audioRingLastReason = lastReason;
        if (typeof options.getWasmModule === 'function' || retryOnNoExport) {
          scheduleNext();
        }
        return { attached: false, reason: lastReason };
      }
      if (
        !externalAudioWorker ||
        typeof externalAudioWorker.postMessage !== 'function' ||
        !externalAudioWorkerReady
      ) {
        lastReason = 'worker_not_ready';
        audioRingTelemetry.audioRingLastReason = lastReason;
        scheduleNext();
        return { attached: false, reason: lastReason };
      }
      if (attachRuntimeAudioRingFn) {
        try {
          const res = attachRuntimeAudioRingFn(targetMod, externalAudioWorker, {
            ...(options.audioRingMemory !== undefined ? { memory: options.audioRingMemory } : {}),
            ...(options.audioRingPointerSize !== undefined
              ? { pointerSize: options.audioRingPointerSize }
              : {}),
            ...(typeof options.audioRingAutoPump === 'boolean'
              ? { autoPump: options.audioRingAutoPump }
              : {}),
            ...(attachOpts && typeof attachOpts === 'object' ? attachOpts : {}),
          });
          if (res && res.attached) {
            attached = true;
            lastReason = 'ok';
            clearTimer();
            audioRingTelemetry.audioRingAttached = true;
            audioRingTelemetry.audioRingLastReason = 'ok';
            return res;
          }
          lastReason = sanitizeDiagnosticText(
            (res && (res.statusReason || res.reason)) || 'null_ptr',
            64
          );
          audioRingTelemetry.audioRingLastReason = lastReason;
          if (lastReason !== 'no_export' || retryOnNoExport) {
            scheduleNext();
          }
          return res || { attached: false, reason: lastReason };
        } catch {
          lastReason = 'invalid_struct';
          audioRingTelemetry.audioRingLastReason = lastReason;
          scheduleNext();
          return { attached: false, reason: lastReason };
        }
      }
      const probed = resolveAudioRingPtrFromModule(targetMod);
      if (!probed.hasExport) {
        lastReason = 'no_export';
        audioRingTelemetry.audioRingLastReason = lastReason;
        if (retryOnNoExport) {
          scheduleNext();
        }
        return { attached: false, reason: lastReason };
      }
      if (
        probed.ptr === null ||
        probed.ptr === undefined ||
        probed.ptr === 0 ||
        probed.ptr === 0n
      ) {
        lastReason = 'null_ptr';
        audioRingTelemetry.audioRingLastReason = lastReason;
        scheduleNext();
        return { attached: false, reason: lastReason };
      }
      try {
        externalAudioWorker.postMessage({
          type: 'attach-guest-pcm-ring',
          attachGuestPcmRing: true,
          audioRingPtr: probed.ptr,
          ...(options.audioRingMemory !== undefined ? { buffer: options.audioRingMemory } : {}),
        });
        attached = true;
        lastReason = 'ok';
        clearTimer();
        audioRingTelemetry.audioRingAttached = true;
        audioRingTelemetry.audioRingLastReason = 'ok';
        return { attached: true, reason: 'ok', audioRingPtr: probed.ptr };
      } catch {
        lastReason = 'worker_not_ready';
        audioRingTelemetry.audioRingLastReason = lastReason;
        scheduleNext();
        return { attached: false, reason: lastReason };
      }
    };

    return {
      attach: (modOverride, attachOpts) => attempt(modOverride, attachOpts),
      probeNow: () => attempt(null, null),
      onAudioWorkerReady() {
        externalAudioWorkerReady = true;
        if (!attached) {
          return attempt(null, null);
        }
        return { attached: true, alreadyAttached: true, reason: 'ok' };
      },
      notifyGuestMilestone() {
        if (!attached) {
          return attempt(null, null);
        }
        return { attached: true, alreadyAttached: true, reason: 'ok' };
      },
      getTelemetry() {
        return {
          audioRingAttached: attached,
          audioRingAttachAttempts: attempts,
          audioRingRetryCount: retries,
          audioRingLastReason: lastReason,
          audioRingRetryPending: timerId !== null,
          audioRingRetryExhausted: !attached && retries >= maxRetries,
          audioRingMaxRetries: maxRetries,
          audioRingRetryIntervalMs: retryIntervalMs,
          destroyed: ctrlDestroyed,
        };
      },
      stop: clearTimer,
      reset() {
        clearTimer();
        attached = false;
        retries = 0;
        lastReason = null;
      },
      destroy() {
        ctrlDestroyed = true;
        clearTimer();
      },
    };
  }

  function ensureAudioRingController(modOverride = null, attachOpts = undefined) {
    if (state.destroyed) {
      return { controller: null, probedOnCreate: false };
    }
    if (modOverride && typeof modOverride === 'object') {
      boundAudioRingModule = modOverride;
    }
    if (audioRingController) {
      return { controller: audioRingController, probedOnCreate: false };
    }
    if (!externalAudioWorker) {
      return { controller: null, probedOnCreate: false };
    }
    const hasModuleSource = Boolean(
      boundAudioRingModule || typeof options.getWasmModule === 'function'
    );
    if (!hasModuleSource) {
      return { controller: null, probedOnCreate: false };
    }
    if (scheduleAudioRingRetryFn) {
      const audioRingTelemetry = state.audioRingTelemetry;
      const retryIntervalMs =
        sanitizePositiveInt(
          options.audioRingRetryIntervalMs !== undefined
            ? options.audioRingRetryIntervalMs
            : audioRingRetryConfig.retryIntervalMs
        ) ?? DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS;
      const maxRetries =
        toNonNegativeInt(
          options.audioRingMaxRetries !== undefined
            ? options.audioRingMaxRetries
            : audioRingRetryConfig.maxRetries,
          null
        ) ?? DEFAULT_AUDIO_RING_MAX_RETRIES;
      const autoRetry =
        options.audioRingAutoRetry !== false && audioRingRetryConfig.autoRetry !== false;
      const retryOnNoExport =
        options.audioRingRetryOnNoExport === true || audioRingRetryConfig.retryOnNoExport === true;
      audioRingController = scheduleAudioRingRetryFn({
        module: boundAudioRingModule,
        getModule: () => resolveExternalWasmModule(null),
        audioWorker: externalAudioWorker,
        isAudioWorkerReady: () => externalAudioWorkerReady,
        ...(options.audioRingMemory !== undefined ? { memory: options.audioRingMemory } : {}),
        ...(options.audioRingPointerSize !== undefined
          ? { pointerSize: options.audioRingPointerSize }
          : {}),
        ...(typeof options.audioRingAutoPump === 'boolean'
          ? { autoPump: options.audioRingAutoPump }
          : {}),
        ...(attachOpts && typeof attachOpts === 'object' ? { attachOptions: attachOpts } : {}),
        retryIntervalMs,
        maxRetries,
        autoRetry,
        retryOnNoExport,
        ...(typeof resolvedSetTimeout === 'function' ? { setTimeoutFn: resolvedSetTimeout } : {}),
        ...(typeof resolvedClearTimeout === 'function'
          ? { clearTimeoutFn: resolvedClearTimeout }
          : {}),
        onAttempt(res, telemetry) {
          audioRingTelemetry.audioRingAttachAttempts += 1;
          if (res && res.attached) {
            audioRingTelemetry.audioRingAttached = true;
          } else if (telemetry && typeof telemetry.audioRingAttached === 'boolean') {
            audioRingTelemetry.audioRingAttached = telemetry.audioRingAttached;
          }
          const reason =
            (res && (res.statusReason || res.reason)) ||
            (telemetry && telemetry.audioRingLastReason) ||
            null;
          if (typeof reason === 'string' && reason.length > 0) {
            audioRingTelemetry.audioRingLastReason = sanitizeDiagnosticText(reason, 64);
          }
        },
        onAttached(res, telemetry) {
          audioRingTelemetry.audioRingAttached = true;
          audioRingTelemetry.audioRingLastReason = 'ok';
          const retryCount =
            telemetry && typeof telemetry.audioRingRetryCount === 'number'
              ? toSafeNonNegativeInt(telemetry.audioRingRetryCount, 0)
              : 0;
          audioRingTelemetry.audioRingAttachAttempts = Math.max(
            audioRingTelemetry.audioRingAttachAttempts,
            retryCount + 1
          );
        },
      });
      ownsAudioRingController = true;
      return { controller: audioRingController, probedOnCreate: true };
    }
    audioRingController = createFallbackAudioRingController();
    ownsAudioRingController = true;
    return { controller: audioRingController, probedOnCreate: false };
  }

  function attachAudioRing(modOverride = null, attachOpts = undefined) {
    if (state.destroyed) {
      return { attached: false, destroyed: true };
    }
    const { controller: ctrl, probedOnCreate } = ensureAudioRingController(modOverride, attachOpts);
    if (!ctrl) {
      return null;
    }
    if (probedOnCreate) {
      return typeof ctrl.getTelemetry === 'function'
        ? ctrl.getTelemetry()
        : { attached: state.audioRingTelemetry.audioRingAttached };
    }
    try {
      if (typeof ctrl.attach === 'function') {
        return ctrl.attach(modOverride, attachOpts);
      }
      if (typeof ctrl.probeNow === 'function') {
        return ctrl.probeNow();
      }
    } catch {
      // Audio-ring attachment probes must never throw into callers.
    }
    return null;
  }

  function notifyAudioRingGuestMilestone(milestoneName) {
    if (state.destroyed || state.audioRingTelemetry.audioRingAttached) {
      return;
    }
    const ctrl = audioRingController || ensureAudioRingController(null).controller;
    if (!ctrl) {
      return;
    }
    try {
      if (typeof ctrl.notifyGuestMilestone === 'function') {
        ctrl.notifyGuestMilestone(milestoneName);
      } else if (typeof ctrl.probeNow === 'function') {
        ctrl.probeNow();
      }
    } catch {
      // Milestone audio-ring retry triggers must never disrupt boot.
    }
  }

  function detachExternalWorkerListeners() {
    while (externalWorkerCleanups.length > 0) {
      const cleanup = externalWorkerCleanups.pop();
      try {
        cleanup();
      } catch {
        // Ignore external worker teardown errors.
      }
    }
  }

  function attachExternalWorkerListeners() {
    if (state.destroyed) {
      return;
    }
    detachExternalWorkerListeners();
    for (const workerCandidate of [options.gpuWorker, options.audioWorker, options.ioWorker]) {
      if (isEventTargetLike(workerCandidate)) {
        const isAudioCandidate = workerCandidate === externalAudioWorker;
        const onExternalWorkerMessage = (ev) => {
          if (state.destroyed) {
            return;
          }
          const data = ev && typeof ev === 'object' && ev.data !== undefined ? ev.data : ev;
          if (isAudioCandidate && data && typeof data === 'object') {
            if (data.ready === true) {
              externalAudioWorkerReady = true;
              const ensured = audioRingController
                ? { controller: audioRingController, probedOnCreate: false }
                : ensureAudioRingController(null);
              const ctrl = ensured.controller;
              if (ctrl && !ensured.probedOnCreate) {
                try {
                  if (typeof ctrl.onAudioWorkerReady === 'function') {
                    ctrl.onAudioWorkerReady(externalAudioWorker);
                  } else if (typeof ctrl.probeNow === 'function') {
                    ctrl.probeNow();
                  }
                } catch {
                  // Non-fatal audio worker ready probe failure.
                }
              }
            }
            if (
              data.guestRingAttached !== undefined ||
              data.audioRingAttached !== undefined ||
              data.attached !== undefined
            ) {
              actions.ingestAudioRingTelemetry(data, { allowGenericAttached: true });
            }
          }
          actions.handleWorkerMessage(data);
        };
        try {
          workerCandidate.addEventListener('message', onExternalWorkerMessage);
          externalWorkerCleanups.push(() => {
            workerCandidate.removeEventListener('message', onExternalWorkerMessage);
          });
        } catch {
          // Ignore worker mocks that do not support message listeners.
        }
      }
    }
  }

  function shouldAutoAttachOnStart() {
    return Boolean(
      (externalAudioWorker &&
        (boundAudioRingModule || typeof options.getWasmModule === 'function')) ||
        audioRingController
    );
  }

  function stop() {
    if (audioRingController && typeof audioRingController.stop === 'function') {
      try {
        audioRingController.stop();
      } catch {
        // Ignore audio ring retry stop errors.
      }
    }
  }

  function destroy() {
    if (audioRingController) {
      const ctrl = audioRingController;
      const ownsCtrl = ownsAudioRingController;
      audioRingController = null;
      ownsAudioRingController = false;
      try {
        if (ownsCtrl && typeof ctrl.destroy === 'function') {
          ctrl.destroy();
        } else if (typeof ctrl.stop === 'function') {
          ctrl.stop();
        }
      } catch {
        // Ignore audio ring retry controller teardown errors.
      }
    }
    boundAudioRingModule = null;
    detachExternalWorkerListeners();
  }

  return {
    attachAudioRing,
    notifyAudioRingGuestMilestone,
    attachExternalWorkerListeners,
    shouldAutoAttachOnStart,
    getController: () => audioRingController,
    stop,
    destroy,
  };
}

/**
 * Manages first-user-gesture Web Audio unlock (click/key/gamepad),
 * visibilitychange/focus/pageshow audio recovery, pagehide/beforeunload
 * userdata flushing, and Pointer Lock UX helpers.
 */
export function createAudioAndLifecycleController({
  options,
  windowObj,
  documentObj,
  navigatorObj,
  hud,
  inputBridge,
  audioEngine,
  hasExplicitAudioEngine,
  hasWebAudioSupport,
  resolvedSetInterval,
  resolvedClearInterval,
  state,
}) {
  function notifyRuntimeAudioContextState(outputState) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return;
    }
    const loaderWorker =
      state.activeWasmHandle &&
      state.activeWasmHandle.worker &&
      typeof state.activeWasmHandle.worker.postMessage === 'function'
        ? state.activeWasmHandle.worker
        : null;
    if (!loaderWorker) {
      return;
    }
    try {
      const payload = {
        type: 'audio-context-state',
        setOutputState: true,
        outputState,
        unlockedOnGesture: Boolean(audioEngine.unlockedOnGesture),
      };
      if (
        typeof audioEngine.sampleRate === 'number' &&
        Number.isFinite(audioEngine.sampleRate) &&
        audioEngine.sampleRate > 0
      ) {
        payload.sampleRate = audioEngine.sampleRate;
      }
      if (audioEngine.sab) {
        payload.ringSab = audioEngine.sab;
      }
      loaderWorker.postMessage(payload);
    } catch {
      // Non-fatal audio-context-state forwarding error.
    }
  }

  const audioGestureTarget =
    options.audioGestureTarget !== undefined
      ? options.audioGestureTarget
      : isEventTargetLike(windowObj)
        ? windowObj
        : isEventTargetLike(documentObj)
          ? documentObj
          : null;
  let audioGestureUnlockAttempted = false;
  let audioGestureUnlockInFlight = false;
  let audioGestureRetriesRemaining = 5;
  let audioGestureCleanup = null;
  let audioVisibilityRecoveries = 0;
  let audioVisibilityInFlight = false;
  let gamepadUnlockTimerId = null;
  let visibilityLifecycleCleanup = null;
  let pointerLockUiCleanup = null;

  function isAudioCurrentlyRunning() {
    return Boolean(
      audioEngine && typeof audioEngine === 'object' && audioEngine.state === 'running'
    );
  }

  function isAudioNeedsUnlock() {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return false;
    }
    const st = audioEngine.state;
    return st === 'idle' || st === 'suspended' || st === 'interrupted';
  }

  function readConnectedGamepads() {
    if (!navigatorObj || typeof navigatorObj.getGamepads !== 'function') {
      return [];
    }
    try {
      const raw = navigatorObj.getGamepads();
      if (!raw || typeof raw.length !== 'number') {
        return [];
      }
      const pads = [];
      for (let i = 0; i < raw.length; i += 1) {
        const pad = raw[i];
        if (pad && pad.connected !== false) {
          pads.push(pad);
        }
      }
      return pads;
    } catch {
      return [];
    }
  }

  /**
   * Single-pass, zero-allocation gamepad poll returning:
   * - 0: no connected gamepads
   * - 1: at least one connected gamepad, no active button/axis input
   * - 2: connected gamepad with active button or axis input
   */
  function scanConnectedGamepadActivity() {
    if (!navigatorObj || typeof navigatorObj.getGamepads !== 'function') {
      return 0;
    }
    let raw;
    try {
      raw = navigatorObj.getGamepads();
    } catch {
      return 0;
    }
    if (!raw || typeof raw.length !== 'number') {
      return 0;
    }
    let connected = false;
    for (let p = 0; p < raw.length; p += 1) {
      const pad = raw[p];
      if (!pad || pad.connected === false) {
        continue;
      }
      connected = true;
      const buttons = pad.buttons;
      if (buttons && typeof buttons.length === 'number') {
        for (let b = 0; b < buttons.length; b += 1) {
          const btn = buttons[b];
          if (typeof btn === 'number') {
            if (btn > 0.5) return 2;
          } else if (
            btn &&
            (btn.pressed === true || (typeof btn.value === 'number' && btn.value > 0.5))
          ) {
            return 2;
          }
        }
      }
      const axes = pad.axes;
      if (axes && typeof axes.length === 'number') {
        for (let a = 0; a < axes.length; a += 1) {
          const val = axes[a];
          if (
            typeof val === 'number' &&
            Number.isFinite(val) &&
            Math.abs(val) > GAMEPAD_AXIS_ACTIVITY_THRESHOLD
          ) {
            return 2;
          }
        }
      }
    }
    return connected ? 1 : 0;
  }

  function stopGamepadAudioUnlockPoll() {
    if (gamepadUnlockTimerId === null) {
      return;
    }
    const timerId = gamepadUnlockTimerId;
    gamepadUnlockTimerId = null;
    try {
      const clearFn =
        resolvedClearInterval || (typeof clearInterval === 'function' ? clearInterval : null);
      if (clearFn) {
        clearFn(timerId);
      }
    } catch {
      // Ignore timer teardown errors.
    }
  }

  function startGamepadAudioUnlockPoll() {
    if (
      state.destroyed ||
      options.enableGamepadAudioUnlock === false ||
      gamepadUnlockTimerId !== null ||
      !isAudioNeedsUnlock() ||
      scanConnectedGamepadActivity() === 0
    ) {
      return;
    }
    const setFn = resolvedSetInterval || (typeof setInterval === 'function' ? setInterval : null);
    if (!setFn) {
      return;
    }
    try {
      gamepadUnlockTimerId = setFn(() => {
        if (state.destroyed || !isAudioNeedsUnlock()) {
          stopGamepadAudioUnlockPoll();
          return;
        }
        const activity = scanConnectedGamepadActivity();
        if (activity === 0) {
          stopGamepadAudioUnlockPoll();
          return;
        }
        if (activity === 2) {
          audioGestureUnlockAttempted = false;
          void unlockAudio({ source: 'gamepad' });
        }
      }, GAMEPAD_AUDIO_UNLOCK_POLL_MS);
    } catch {
      gamepadUnlockTimerId = null;
    }
  }

  function detachAudioGestureUnlock() {
    if (!audioGestureCleanup) {
      return;
    }
    const cleanup = audioGestureCleanup;
    audioGestureCleanup = null;
    try {
      cleanup();
    } catch {
      // Ignore audio gesture listener removal errors.
    }
  }

  function armAudioGestureUnlock() {
    if (
      state.destroyed ||
      audioGestureUnlockAttempted ||
      !isEventTargetLike(audioGestureTarget) ||
      !audioEngine
    ) {
      return;
    }
    detachAudioGestureUnlock();
    const registered = [];
    for (let i = 0; i < AUDIO_GESTURE_EVENTS.length; i += 1) {
      const evt = AUDIO_GESTURE_EVENTS[i];
      try {
        audioGestureTarget.addEventListener(evt, invokeAudioGestureUnlock, {
          passive: true,
          once: true,
        });
        registered.push([audioGestureTarget, evt]);
      } catch {
        // Ignore listener registration errors in restricted hosts.
      }
    }
    if (audioGestureTarget !== windowObj && isEventTargetLike(windowObj)) {
      try {
        windowObj.addEventListener('gamepadconnected', invokeAudioGestureUnlock, {
          passive: true,
          once: true,
        });
        registered.push([windowObj, 'gamepadconnected']);
      } catch {
        // Ignore listener registration errors in restricted hosts.
      }
    }
    if (registered.length > 0) {
      audioGestureCleanup = () => {
        for (let i = 0; i < registered.length; i += 1) {
          const [target, evt] = registered[i];
          try {
            target.removeEventListener(evt, invokeAudioGestureUnlock);
          } catch {
            // Ignore listener removal errors.
          }
        }
      };
    }
  }

  function runAudioUnlockAttempt(opts = {}) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return Promise.resolve({
        ok: false,
        state: 'closed',
        unlocked: false,
        unlockedOnGesture: false,
        reason: state.destroyed ? 'destroyed' : 'no-audio-engine',
      });
    }
    if (audioGestureUnlockInFlight) {
      return Promise.resolve({
        ok: isAudioCurrentlyRunning(),
        state: normalizeAudioOutputState(audioEngine.state),
        unlocked: isAudioCurrentlyRunning(),
        unlockedOnGesture: Boolean(audioEngine.unlockedOnGesture),
        reason: 'in-flight',
      });
    }

    audioGestureUnlockInFlight = true;
    detachAudioGestureUnlock();

    const source = typeof opts.source === 'string' ? opts.source : 'gesture';
    const isRecovery = source === 'visibilitychange' || source === 'focus' || source === 'pageshow';

    const finalize = (failedExplicitly) => {
      audioGestureUnlockInFlight = false;
      if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
        audioGestureUnlockAttempted = true;
        stopGamepadAudioUnlockPoll();
        return {
          ok: false,
          state: 'closed',
          unlocked: false,
          unlockedOnGesture: false,
          reason: 'destroyed',
        };
      }
      const rawState = audioEngine.state;
      const stillSuspended = Boolean(
        (audioEngine.context || rawState === 'suspended' || rawState === 'interrupted') &&
          (rawState === 'suspended' || rawState === 'interrupted')
      );
      if (failedExplicitly || stillSuspended) {
        if (audioGestureRetriesRemaining > 0) {
          audioGestureRetriesRemaining -= 1;
          audioGestureUnlockAttempted = false;
          armAudioGestureUnlock();
        } else {
          audioGestureUnlockAttempted = true;
        }
        if (scanConnectedGamepadActivity() > 0) {
          startGamepadAudioUnlockPoll();
        }
        return {
          ok: false,
          state: normalizeAudioOutputState(rawState),
          unlocked: false,
          unlockedOnGesture: Boolean(audioEngine.unlockedOnGesture),
          reason: failedExplicitly ? 'resume-rejected' : 'still-suspended',
        };
      }

      audioGestureUnlockAttempted = true;
      stopGamepadAudioUnlockPoll();
      if (rawState === 'running') {
        notifyRuntimeAudioContextState('active');
      }
      return {
        ok: true,
        state: normalizeAudioOutputState(rawState),
        unlocked: true,
        unlockedOnGesture: Boolean(audioEngine.unlockedOnGesture || rawState === 'running'),
        sampleRate:
          typeof audioEngine.sampleRate === 'number' && Number.isFinite(audioEngine.sampleRate)
            ? audioEngine.sampleRate
            : null,
        reason: null,
      };
    };

    const invokeMethod = () => {
      if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
        return Promise.resolve(finalize(false));
      }
      try {
        let result;
        if (isRecovery && typeof audioEngine.recoverFromInterruption === 'function') {
          result = audioEngine.recoverFromInterruption({ armGestureFallback: false });
        } else if (typeof audioEngine.unlockOnUserGesture === 'function') {
          result = audioEngine.unlockOnUserGesture();
        } else if (typeof audioEngine.unlockOnGesture === 'function') {
          result = audioEngine.unlockOnGesture();
        } else if (typeof audioEngine.resume === 'function') {
          result = audioEngine.resume();
        }
        if (result && typeof result.then === 'function') {
          return result.then(
            (val) => {
              const failed =
                val === false ||
                (val && typeof val === 'object' && (val.ok === false || val.unlocked === false));
              return finalize(Boolean(failed));
            },
            () => finalize(true)
          );
        }
        const failed =
          result === false ||
          (result &&
            typeof result === 'object' &&
            (result.ok === false || result.unlocked === false));
        return Promise.resolve(finalize(Boolean(failed)));
      } catch {
        // Audio unlock errors must never interrupt input or rendering.
        return Promise.resolve(finalize(true));
      }
    };

    const needsLazyStart =
      !isRecovery &&
      !hasExplicitAudioEngine &&
      hasWebAudioSupport &&
      !audioEngine.context &&
      audioEngine.state === 'idle' &&
      typeof audioEngine.start === 'function';

    if (needsLazyStart) {
      try {
        return Promise.resolve(audioEngine.start())
          .then((startRes) => {
            if (startRes && typeof startRes === 'object' && startRes.ok === false) {
              return finalize(true);
            }
            return invokeMethod();
          })
          .catch(() => finalize(true));
      } catch {
        return Promise.resolve(finalize(true));
      }
    }

    return invokeMethod();
  }

  function invokeAudioGestureUnlock(ev) {
    if (
      state.destroyed ||
      audioGestureUnlockAttempted ||
      audioGestureUnlockInFlight ||
      !audioEngine ||
      typeof audioEngine !== 'object'
    ) {
      return;
    }
    const source = ev && typeof ev.type === 'string' ? ev.type : 'gesture';
    void runAudioUnlockAttempt({ source });
  }

  function unlockAudio(opts = {}) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return Promise.resolve({
        ok: false,
        state: 'closed',
        unlocked: false,
        unlockedOnGesture: false,
        reason: state.destroyed ? 'destroyed' : 'no-audio-engine',
      });
    }
    if (audioEngine.state === 'running') {
      audioGestureUnlockAttempted = true;
      detachAudioGestureUnlock();
      stopGamepadAudioUnlockPoll();
      notifyRuntimeAudioContextState('active');
      return Promise.resolve({
        ok: true,
        state: 'running',
        unlocked: true,
        alreadyRunning: true,
        unlockedOnGesture: Boolean(audioEngine.unlockedOnGesture || true),
        sampleRate:
          typeof audioEngine.sampleRate === 'number' && Number.isFinite(audioEngine.sampleRate)
            ? audioEngine.sampleRate
            : null,
        reason: null,
      });
    }
    audioGestureUnlockAttempted = false;
    audioGestureRetriesRemaining = Math.max(audioGestureRetriesRemaining, 5);
    return runAudioUnlockAttempt({
      source: opts && typeof opts.source === 'string' ? opts.source : 'manual',
    });
  }

  function getAudioStatus() {
    const rawState =
      audioEngine && typeof audioEngine === 'object' ? (audioEngine.state ?? 'idle') : 'closed';
    const visState =
      documentObj && typeof documentObj.visibilityState === 'string'
        ? documentObj.visibilityState
        : documentObj && documentObj.hidden === true
          ? 'hidden'
          : 'visible';
    return {
      state: normalizeAudioOutputState(rawState),
      rawState: typeof rawState === 'string' ? rawState : 'unknown',
      unlocked: Boolean(
        audioEngine && (audioEngine.unlockedOnGesture || audioEngine.state === 'running')
      ),
      unlockedOnGesture: Boolean(audioEngine && audioEngine.unlockedOnGesture),
      gestureArmed: Boolean(audioGestureCleanup),
      gamepadPollActive: gamepadUnlockTimerId !== null,
      sampleRate:
        audioEngine &&
        typeof audioEngine.sampleRate === 'number' &&
        Number.isFinite(audioEngine.sampleRate)
          ? audioEngine.sampleRate
          : null,
      muted: Boolean(audioEngine && audioEngine.muted),
      volume:
        audioEngine && typeof audioEngine.volume === 'number' && Number.isFinite(audioEngine.volume)
          ? audioEngine.volume
          : 1.0,
      visibilityRecoveries: audioVisibilityRecoveries,
      visibilityState: visState,
    };
  }

  function isPointerLocked() {
    if (state.canvas && documentObj && 'pointerLockElement' in documentObj) {
      return documentObj.pointerLockElement === state.canvas;
    }
    if (inputBridge && typeof inputBridge.isPointerLocked === 'function') {
      try {
        return Boolean(inputBridge.isPointerLocked());
      } catch {
        return false;
      }
    }
    return false;
  }

  function exitPointerLock() {
    if (state.destroyed) {
      return { ok: false, locked: false, reason: 'destroyed' };
    }
    if (!isPointerLocked()) {
      return { ok: true, locked: false, alreadyUnlocked: true, reason: null };
    }
    if (!documentObj || typeof documentObj.exitPointerLock !== 'function') {
      return { ok: false, locked: isPointerLocked(), reason: 'unsupported' };
    }
    try {
      documentObj.exitPointerLock();
      const stillLocked = isPointerLocked();
      if (hud && typeof hud.updateMetrics === 'function') {
        try {
          hud.updateMetrics({ pointerLock: stillLocked });
        } catch {
          // Ignore HUD update errors.
        }
      }
      return { ok: true, locked: stillLocked, reason: null };
    } catch (err) {
      const msg = sanitizeString(err && err.message ? err.message : String(err));
      return { ok: false, locked: isPointerLocked(), reason: 'exit-failed', error: msg };
    }
  }

  function requestPointerLock(opts = {}) {
    if (state.destroyed) {
      return Promise.resolve({ ok: false, locked: false, requested: false, reason: 'destroyed' });
    }
    // Same user gesture seamlessly unlocks Web Audio if suspended/idle.
    if (opts.unlockAudio !== false && isAudioNeedsUnlock() && !audioGestureUnlockInFlight) {
      audioGestureUnlockAttempted = false;
      void runAudioUnlockAttempt({ source: 'pointer-lock' });
    }
    if (isPointerLocked()) {
      return Promise.resolve({
        ok: true,
        locked: true,
        requested: false,
        alreadyLocked: true,
        reason: null,
      });
    }
    if (!state.canvas || typeof state.canvas.requestPointerLock !== 'function') {
      return Promise.resolve({ ok: false, locked: false, requested: false, reason: 'unsupported' });
    }
    let result;
    try {
      result =
        opts && opts.unadjustedMovement !== undefined
          ? state.canvas.requestPointerLock({
              unadjustedMovement: Boolean(opts.unadjustedMovement),
            })
          : state.canvas.requestPointerLock();
    } catch (err) {
      const msg = sanitizeString(err && err.message ? err.message : String(err));
      if (hud && typeof hud.appendLog === 'function') {
        try {
          hud.appendLog(`Pointer lock request failed: ${msg}`, 'warn');
        } catch {
          // Ignore HUD errors.
        }
      }
      return Promise.resolve({
        ok: false,
        locked: isPointerLocked(),
        requested: false,
        reason: 'request-failed',
        error: msg,
      });
    }

    if (result && typeof result.then === 'function') {
      return result.then(
        () => {
          if (state.destroyed) {
            return { ok: false, locked: false, requested: false, reason: 'destroyed' };
          }
          const lockedNow = isPointerLocked();
          if (hud && typeof hud.updateMetrics === 'function') {
            try {
              hud.updateMetrics({ pointerLock: lockedNow });
            } catch {
              // Ignore HUD errors.
            }
          }
          return { ok: true, locked: lockedNow, requested: true, reason: null };
        },
        (err) => {
          if (state.destroyed) {
            return { ok: false, locked: false, requested: false, reason: 'destroyed' };
          }
          const msg = sanitizeString(err && err.message ? err.message : String(err));
          if (hud && typeof hud.appendLog === 'function') {
            try {
              hud.appendLog(`Pointer lock request rejected: ${msg}`, 'warn');
            } catch {
              // Ignore HUD errors.
            }
          }
          return {
            ok: false,
            locked: isPointerLocked(),
            requested: false,
            reason: 'request-rejected',
            error: msg,
          };
        }
      );
    }

    const lockedNow = isPointerLocked();
    if (hud && typeof hud.updateMetrics === 'function') {
      try {
        hud.updateMetrics({ pointerLock: lockedNow });
      } catch {
        // Ignore HUD errors.
      }
    }
    return Promise.resolve({ ok: true, locked: lockedNow, requested: true, reason: null });
  }

  function togglePointerLock(opts = {}) {
    if (isPointerLocked()) {
      return Promise.resolve(exitPointerLock());
    }
    return requestPointerLock(opts);
  }

  function isPageHidden() {
    if (!documentObj || typeof documentObj !== 'object') {
      return false;
    }
    if (typeof documentObj.visibilityState === 'string') {
      return documentObj.visibilityState === 'hidden';
    }
    return documentObj.hidden === true;
  }

  function recoverAudioOnVisibility(triggerSource) {
    if (
      state.destroyed ||
      !audioEngine ||
      typeof audioEngine !== 'object' ||
      audioVisibilityInFlight
    ) {
      return;
    }
    if (isPageHidden()) {
      return;
    }
    const rawState = audioEngine.state;
    if (rawState === 'running') {
      notifyRuntimeAudioContextState('active');
      return;
    }
    const hasRecoverableContext = Boolean(
      audioEngine.context || rawState === 'suspended' || rawState === 'interrupted'
    );
    if (!hasRecoverableContext || (rawState !== 'suspended' && rawState !== 'interrupted')) {
      return;
    }

    audioVisibilityInFlight = true;
    audioGestureUnlockAttempted = false;
    audioGestureRetriesRemaining = Math.max(audioGestureRetriesRemaining, 5);
    runAudioUnlockAttempt({ source: triggerSource })
      .then((res) => {
        audioVisibilityInFlight = false;
        if (state.destroyed) {
          return;
        }
        if (res && res.ok) {
          audioVisibilityRecoveries += 1;
          notifyRuntimeAudioContextState('active');
        } else {
          notifyRuntimeAudioContextState('suspended');
          armAudioGestureUnlock();
        }
      })
      .catch(() => {
        audioVisibilityInFlight = false;
        if (!state.destroyed) {
          armAudioGestureUnlock();
        }
      });
  }

  function postFlushUserdataToLoader(reason) {
    const loaderWorker =
      state.activeWasmHandle &&
      state.activeWasmHandle.worker &&
      typeof state.activeWasmHandle.worker.postMessage === 'function'
        ? state.activeWasmHandle.worker
        : null;
    if (!loaderWorker) {
      return false;
    }
    try {
      loaderWorker.postMessage({ type: 'flush-userdata', reason });
      return true;
    } catch {
      return false;
    }
  }

  function handleVisibilityChange() {
    if (state.destroyed) {
      return;
    }
    if (isPageHidden()) {
      postFlushUserdataToLoader('visibilitychange');
      if (isPointerLocked()) {
        exitPointerLock();
      }
      return;
    }
    recoverAudioOnVisibility('visibilitychange');
  }

  function handlePageHideOrUnload(ev) {
    if (state.destroyed) {
      return;
    }
    const reason = ev && typeof ev.type === 'string' ? ev.type : 'pagehide';
    postFlushUserdataToLoader(reason);
  }

  function handleWindowFocusOrShow(ev) {
    if (state.destroyed || isPageHidden()) {
      return;
    }
    const src = ev && typeof ev.type === 'string' ? ev.type : 'focus';
    recoverAudioOnVisibility(src);
  }

  function attachVisibilityAndPointerLockLifecycle() {
    if (state.destroyed) {
      return;
    }
    detachVisibilityAndPointerLockLifecycle();
    const cleanups = [];
    if (isEventTargetLike(documentObj)) {
      try {
        documentObj.addEventListener('visibilitychange', handleVisibilityChange);
        cleanups.push(() => {
          documentObj.removeEventListener('visibilitychange', handleVisibilityChange);
        });
      } catch {
        // Ignore listener registration errors.
      }
      const onPointerLockError = () => {
        if (state.destroyed) return;
        if (hud && typeof hud.updateMetrics === 'function') {
          try {
            hud.updateMetrics({ pointerLock: isPointerLocked() });
          } catch {
            // Ignore HUD update errors.
          }
        }
      };
      try {
        documentObj.addEventListener('pointerlockerror', onPointerLockError);
        cleanups.push(() => {
          documentObj.removeEventListener('pointerlockerror', onPointerLockError);
        });
      } catch {
        // Ignore listener registration errors.
      }
    }
    if (isEventTargetLike(windowObj)) {
      try {
        windowObj.addEventListener('focus', handleWindowFocusOrShow);
        cleanups.push(() => {
          windowObj.removeEventListener('focus', handleWindowFocusOrShow);
        });
      } catch {
        // Ignore listener registration errors.
      }
      try {
        windowObj.addEventListener('pageshow', handleWindowFocusOrShow);
        cleanups.push(() => {
          windowObj.removeEventListener('pageshow', handleWindowFocusOrShow);
        });
      } catch {
        // Ignore listener registration errors.
      }
      try {
        windowObj.addEventListener('pagehide', handlePageHideOrUnload);
        cleanups.push(() => {
          windowObj.removeEventListener('pagehide', handlePageHideOrUnload);
        });
      } catch {
        // Ignore listener registration errors.
      }
      try {
        windowObj.addEventListener('beforeunload', handlePageHideOrUnload);
        cleanups.push(() => {
          windowObj.removeEventListener('beforeunload', handlePageHideOrUnload);
        });
      } catch {
        // Ignore listener registration errors.
      }
    }
    if (isEventTargetLike(state.canvas)) {
      const boundCanvas = state.canvas;
      const onCanvasClick = () => {
        if (state.destroyed) return;
        // Clicking the viewport unlocks audio on the same user gesture even if
        // the event does not bubble to window/document in embedded hosts.
        if (isAudioNeedsUnlock() && !audioGestureUnlockInFlight) {
          invokeAudioGestureUnlock({ type: 'click' });
        }
        // InputBridge already handles canvas click -> requestPointerLock when active;
        // only fall back here if InputBridge is disposed while session is running.
        if (
          options.autoPointerLockOnCanvasClick !== false &&
          inputBridge &&
          inputBridge.disposed &&
          !isPointerLocked() &&
          state.session &&
          (state.session.getState() === SESSION_STATE.RUNNING_WASM ||
            state.session.getState() === SESSION_STATE.RUNNING_SMOKE)
        ) {
          void requestPointerLock({ unlockAudio: false });
        }
      };
      try {
        boundCanvas.addEventListener('click', onCanvasClick, { passive: true });
        cleanups.push(() => {
          boundCanvas.removeEventListener('click', onCanvasClick);
        });
      } catch {
        // Ignore listener registration errors.
      }
    }

    if (cleanups.length > 0) {
      visibilityLifecycleCleanup = () => {
        for (let i = 0; i < cleanups.length; i += 1) {
          try {
            cleanups[i]();
          } catch {
            // Ignore cleanup errors.
          }
        }
      };
    }
  }

  function detachVisibilityAndPointerLockLifecycle() {
    if (visibilityLifecycleCleanup) {
      const fn = visibilityLifecycleCleanup;
      visibilityLifecycleCleanup = null;
      fn();
    }
    if (pointerLockUiCleanup) {
      const fn = pointerLockUiCleanup;
      pointerLockUiCleanup = null;
      fn();
    }
  }

  function destroy() {
    audioGestureUnlockAttempted = true;
    audioGestureUnlockInFlight = false;
    audioVisibilityInFlight = false;
    detachAudioGestureUnlock();
    stopGamepadAudioUnlockPoll();
    detachVisibilityAndPointerLockLifecycle();
  }

  return {
    notifyRuntimeAudioContextState,
    isAudioNeedsUnlock,
    readConnectedGamepads,
    startGamepadAudioUnlockPoll,
    stopGamepadAudioUnlockPoll,
    armAudioGestureUnlock,
    detachAudioGestureUnlock,
    unlockAudio,
    getAudioStatus,
    isPointerLocked,
    exitPointerLock,
    requestPointerLock,
    togglePointerLock,
    attachVisibilityAndPointerLockLifecycle,
    detachVisibilityAndPointerLockLifecycle,
    destroy,
  };
}
