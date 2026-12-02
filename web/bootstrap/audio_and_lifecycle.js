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

export const DEFAULT_AUDIO_SAMPLE_RATE = 48000;
export const DEFAULT_AUDIO_CHANNELS = 2;
export const AUDIO_RING_HEADER_INT32_COUNT = 8;
export const AUDIO_RING_HEADER_BYTES = AUDIO_RING_HEADER_INT32_COUNT * Int32Array.BYTES_PER_ELEMENT;
export const DEFAULT_AUDIO_WORKLET_MAX_START_RETRIES = 3;
export const DEFAULT_AUDIO_WORKLET_RETRY_DELAY_MS = 150;
const MAX_AUDIO_RING_CHANNELS = 8;

/**
 * Validates that a SharedArrayBuffer conforms to the lossless 48 kHz float32
 * audio ring layout (8x Int32 atomic header + interleaved Float32 PCM frames).
 */
export function validateAudioRingSab(sab) {
  if (typeof SharedArrayBuffer === 'undefined' || !(sab instanceof SharedArrayBuffer)) {
    return { valid: false, reason: 'not-sab', capacityFrames: 0, channels: 0 };
  }
  if (sab.byteLength < AUDIO_RING_HEADER_BYTES) {
    return { valid: false, reason: 'too-small', capacityFrames: 0, channels: 0 };
  }
  try {
    const hdr = new Int32Array(sab, 0, AUDIO_RING_HEADER_INT32_COUNT);
    const capacityFrames = Atomics.load(hdr, 2);
    const channels = Atomics.load(hdr, 3);
    if (capacityFrames < 0 || channels < 0 || channels > MAX_AUDIO_RING_CHANNELS) {
      return { valid: false, reason: 'invalid-header', capacityFrames, channels };
    }
    if (capacityFrames > 0) {
      const effectiveChannels = channels > 0 ? channels : DEFAULT_AUDIO_CHANNELS;
      const requiredBytes =
        AUDIO_RING_HEADER_BYTES +
        capacityFrames * effectiveChannels * Float32Array.BYTES_PER_ELEMENT;
      if (sab.byteLength < requiredBytes) {
        return {
          valid: false,
          reason: 'truncated-buffer',
          capacityFrames,
          channels: effectiveChannels,
        };
      }
      return { valid: true, reason: null, capacityFrames, channels: effectiveChannels };
    }
    const availableSampleBytes = sab.byteLength - AUDIO_RING_HEADER_BYTES;
    const minFrameBytes = DEFAULT_AUDIO_CHANNELS * Float32Array.BYTES_PER_ELEMENT;
    if (availableSampleBytes < minFrameBytes) {
      return { valid: false, reason: 'zero-capacity', capacityFrames: 0, channels };
    }
    return { valid: true, reason: null, capacityFrames: 0, channels: channels || DEFAULT_AUDIO_CHANNELS };
  } catch {
    return { valid: false, reason: 'read-error', capacityFrames: 0, channels: 0 };
  }
}

function safeReadAudioState(audioEngine) {
  if (!audioEngine || typeof audioEngine !== 'object') {
    return 'closed';
  }
  try {
    const st = audioEngine.state;
    return typeof st === 'string' && st.length > 0 ? st : 'idle';
  } catch {
    return 'unknown';
  }
}

function safeReadAudioContext(audioEngine) {
  if (!audioEngine || typeof audioEngine !== 'object') {
    return null;
  }
  try {
    return audioEngine.context || null;
  } catch {
    return null;
  }
}

function safeReadAudioSampleRate(audioEngine) {
  if (!audioEngine || typeof audioEngine !== 'object') {
    return null;
  }
  try {
    const rate = audioEngine.sampleRate;
    return typeof rate === 'number' && Number.isFinite(rate) && rate > 0 ? rate : null;
  } catch {
    return null;
  }
}

function safeReadAudioProp(audioEngine, prop, fallback) {
  if (!audioEngine || typeof audioEngine !== 'object') {
    return fallback;
  }
  try {
    return audioEngine[prop];
  } catch {
    return fallback;
  }
}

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
    const seenWorkers = new Set();
    for (const workerCandidate of [options.gpuWorker, options.audioWorker, options.ioWorker]) {
      if (isEventTargetLike(workerCandidate) && !seenWorkers.has(workerCandidate)) {
        seenWorkers.add(workerCandidate);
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
  let hasNotifiedActiveForCurrentWorker = false;
  let suppressInitialSuspendedNotify = false;

  function notifyRuntimeAudioContextState(outputState) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return;
    }
    if (
      outputState === 'suspended' &&
      suppressInitialSuspendedNotify &&
      !hasNotifiedActiveForCurrentWorker
    ) {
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
        unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
      };
      const sampleRate = safeReadAudioSampleRate(audioEngine);
      if (sampleRate !== null) {
        payload.sampleRate = sampleRate;
      }
      const sab = safeReadAudioProp(audioEngine, 'sab', null);
      if (sab) {
        const isNativeSab =
          typeof SharedArrayBuffer !== 'undefined' && sab instanceof SharedArrayBuffer;
        if (!isNativeSab || validateAudioRingSab(sab).valid) {
          payload.ringSab = sab;
        }
      }
      loaderWorker.postMessage(payload);
      if (outputState === 'active') {
        hasNotifiedActiveForCurrentWorker = true;
      }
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
  const maxWorkletStartRetries =
    toNonNegativeInt(
      options.audioWorkletMaxRetries !== undefined
        ? options.audioWorkletMaxRetries
        : options.maxWorkletStartRetries,
      null
    ) ?? DEFAULT_AUDIO_WORKLET_MAX_START_RETRIES;
  const workletRetryDelayMs =
    toNonNegativeInt(
      options.audioWorkletRetryDelayMs !== undefined
        ? options.audioWorkletRetryDelayMs
        : options.workletStartRetryDelayMs,
      null
    ) ?? DEFAULT_AUDIO_WORKLET_RETRY_DELAY_MS;
  const resolvedSetTimeout =
    options.setTimeout ||
    (windowObj && typeof windowObj.setTimeout === 'function'
      ? windowObj.setTimeout.bind(windowObj)
      : typeof setTimeout === 'function'
        ? (fn, ms) => setTimeout(fn, ms)
        : null);
  const resolvedClearTimeout =
    options.clearTimeout ||
    (windowObj && typeof windowObj.clearTimeout === 'function'
      ? windowObj.clearTimeout.bind(windowObj)
      : typeof clearTimeout === 'function'
        ? (id) => clearTimeout(id)
        : null);

  let audioGestureUnlockAttempted = false;
  let audioGestureUnlockInFlight = false;
  let audioUnlockInFlightPromise = null;
  let audioStartInFlightPromise = null;
  let workletStartAttempts = 0;
  let workletStartFailures = 0;
  let audioGestureRetriesRemaining = 5;
  let audioGestureCleanup = null;
  let audioVisibilityRecoveries = 0;
  let audioVisibilityInFlight = false;
  let gamepadUnlockTimerId = null;
  let visibilityLifecycleCleanup = null;
  let canvasClickCleanup = null;
  let pointerLockUiCleanup = null;
  const pendingRetryTimers = new Set();

  function clearPendingRetryTimers() {
    if (pendingRetryTimers.size === 0) {
      return;
    }
    const entries = Array.from(pendingRetryTimers);
    pendingRetryTimers.clear();
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (entry.timerId !== null && typeof resolvedClearTimeout === 'function') {
        try {
          resolvedClearTimeout(entry.timerId);
        } catch {
          // Ignore timer clear errors.
        }
      }
      entry.resolve(false);
    }
  }

  function waitRetryDelay(delayMs) {
    if (state.destroyed) {
      return Promise.resolve(false);
    }
    if (!delayMs || delayMs <= 0 || typeof resolvedSetTimeout !== 'function') {
      return Promise.resolve(true);
    }
    return new Promise((resolve) => {
      const entry = { timerId: null, resolve };
      pendingRetryTimers.add(entry);
      try {
        entry.timerId = resolvedSetTimeout(() => {
          pendingRetryTimers.delete(entry);
          entry.timerId = null;
          resolve(!state.destroyed);
        }, delayMs);
      } catch {
        pendingRetryTimers.delete(entry);
        resolve(false);
      }
    });
  }

  function isAudioCurrentlyRunning() {
    return safeReadAudioState(audioEngine) === 'running';
  }

  function canRetryWorkletStart() {
    if (
      state.destroyed ||
      !audioEngine ||
      typeof audioEngine !== 'object' ||
      typeof audioEngine.start !== 'function'
    ) {
      return false;
    }
    const rawState = safeReadAudioState(audioEngine);
    if (rawState === 'unsupported' || rawState === 'closed' || rawState === 'running') {
      return false;
    }
    if (safeReadAudioContext(audioEngine)) {
      return false;
    }
    return workletStartFailures <= maxWorkletStartRetries;
  }

  function isAudioNeedsUnlock() {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return false;
    }
    const st = safeReadAudioState(audioEngine);
    if (st === 'idle' || st === 'suspended' || st === 'interrupted') {
      return true;
    }
    return Boolean(
      st === 'error' &&
        !hasExplicitAudioEngine &&
        hasWebAudioSupport &&
        canRetryWorkletStart()
    );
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

  function startAudioEngineBounded(startOpts = {}) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return Promise.resolve({ ok: false, reason: 'destroyed' });
    }
    if (safeReadAudioContext(audioEngine) || safeReadAudioState(audioEngine) === 'running') {
      return Promise.resolve({ ok: true, alreadyStarted: true, reason: null });
    }
    if (audioStartInFlightPromise) {
      return audioStartInFlightPromise;
    }
    if (!canRetryWorkletStart()) {
      const st = safeReadAudioState(audioEngine);
      return Promise.resolve({
        ok: false,
        reason: st === 'unsupported' ? 'unsupported' : 'worklet-retries-exhausted',
      });
    }

    const allowInlineRetry = startOpts.retryOnFailure !== false;
    const retryDelay =
      startOpts.retryDelayMs !== undefined
        ? toNonNegativeInt(startOpts.retryDelayMs, workletRetryDelayMs)
        : workletRetryDelayMs;

    const promise = (async () => {
      while (!state.destroyed && canRetryWorkletStart()) {
        workletStartAttempts += 1;
        let startRes = null;
        let threw = false;
        try {
          startRes = await audioEngine.start();
        } catch {
          threw = true;
        }
        if (state.destroyed) {
          return { ok: false, reason: 'destroyed' };
        }
        const stAfter = safeReadAudioState(audioEngine);
        const succeeded =
          !threw &&
          !(startRes && typeof startRes === 'object' && startRes.ok === false) &&
          stAfter !== 'error' &&
          stAfter !== 'unsupported' &&
          stAfter !== 'closed';
        if (succeeded) {
          workletStartFailures = 0;
          return { ok: true, state: stAfter, reason: null };
        }
        workletStartFailures += 1;
        if (stAfter === 'unsupported') {
          return { ok: false, state: 'unsupported', reason: 'unsupported' };
        }
        if (!allowInlineRetry || !canRetryWorkletStart()) {
          return {
            ok: false,
            state: normalizeAudioOutputState(stAfter),
            reason:
              workletStartFailures > maxWorkletStartRetries
                ? 'worklet-retries-exhausted'
                : 'worklet-start-failed',
          };
        }
        const waited = await waitRetryDelay(retryDelay);
        if (!waited || state.destroyed) {
          return { ok: false, reason: 'destroyed' };
        }
      }
      return {
        ok: false,
        state: normalizeAudioOutputState(safeReadAudioState(audioEngine)),
        reason: state.destroyed ? 'destroyed' : 'worklet-retries-exhausted',
      };
    })();

    const tracked = promise.finally(() => {
      if (audioStartInFlightPromise === tracked) {
        audioStartInFlightPromise = null;
      }
    });
    audioStartInFlightPromise = tracked;
    return tracked;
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
    if (audioUnlockInFlightPromise) {
      return audioUnlockInFlightPromise;
    }

    audioGestureUnlockInFlight = true;
    const source = typeof opts.source === 'string' ? opts.source : 'gesture';
    const isAutoplay = source === 'autoplay';
    const isRecovery = source === 'visibilitychange' || source === 'focus' || source === 'pageshow';
    const consumeGestureRetry = opts.consumeGestureRetry !== false && !isAutoplay;

    if (!isAutoplay) {
      detachAudioGestureUnlock();
    }

    const finalize = (failedExplicitly, explicitReason = null) => {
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
      const rawState = safeReadAudioState(audioEngine);
      const hasContext = Boolean(safeReadAudioContext(audioEngine));
      const stillSuspended = Boolean(
        (hasContext || rawState === 'suspended' || rawState === 'interrupted') &&
          (rawState === 'suspended' || rawState === 'interrupted')
      );
      if (failedExplicitly || stillSuspended || rawState === 'error' || rawState === 'unsupported') {
        if (rawState === 'unsupported') {
          audioGestureUnlockAttempted = true;
          detachAudioGestureUnlock();
          stopGamepadAudioUnlockPoll();
        } else if (consumeGestureRetry) {
          if (audioGestureRetriesRemaining > 0) {
            audioGestureRetriesRemaining -= 1;
            audioGestureUnlockAttempted = false;
            armAudioGestureUnlock();
          } else {
            audioGestureUnlockAttempted = true;
          }
        } else {
          audioGestureUnlockAttempted = false;
          armAudioGestureUnlock();
        }
        if (rawState !== 'unsupported' && scanConnectedGamepadActivity() > 0 && !isPageHidden()) {
          startGamepadAudioUnlockPoll();
        }
        return {
          ok: false,
          state: normalizeAudioOutputState(rawState),
          unlocked: false,
          unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
          reason:
            explicitReason ||
            (rawState === 'unsupported'
              ? 'unsupported'
              : failedExplicitly
                ? 'resume-rejected'
                : 'still-suspended'),
        };
      }

      audioGestureUnlockAttempted = true;
      detachAudioGestureUnlock();
      stopGamepadAudioUnlockPoll();
      if (rawState === 'running') {
        notifyRuntimeAudioContextState('active');
      }
      const sampleRate = safeReadAudioSampleRate(audioEngine);
      const unlockedOnGesture = Boolean(
        safeReadAudioProp(audioEngine, 'unlockedOnGesture', false) ||
          (!isAutoplay && rawState === 'running')
      );
      return {
        ok: true,
        state: normalizeAudioOutputState(rawState),
        unlocked: true,
        unlockedOnGesture,
        sampleRate,
        reason: null,
      };
    };

    const invokeMethod = () => {
      if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
        return Promise.resolve(finalize(false));
      }
      if (isAutoplay && opts.allowResume !== true) {
        const rawState = safeReadAudioState(audioEngine);
        if (rawState === 'running') {
          return Promise.resolve(finalize(false));
        }
        return Promise.resolve(finalize(false, 'autoplay-suspended'));
      }
      try {
        let result;
        if (isAutoplay) {
          if (safeReadAudioState(audioEngine) === 'running') {
            return Promise.resolve(finalize(false));
          }
          if (typeof audioEngine.resume === 'function') {
            result = audioEngine.resume();
          } else if (typeof audioEngine.unlockOnUserGesture === 'function') {
            result = audioEngine.unlockOnUserGesture();
          }
        } else if (isRecovery && typeof audioEngine.recoverFromInterruption === 'function') {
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

    const rawState = safeReadAudioState(audioEngine);
    const needsLazyStart =
      !isRecovery &&
      !hasExplicitAudioEngine &&
      hasWebAudioSupport &&
      !safeReadAudioContext(audioEngine) &&
      (rawState === 'idle' || (rawState === 'error' && canRetryWorkletStart())) &&
      typeof audioEngine.start === 'function';

    let attemptPromise;
    if (needsLazyStart || audioStartInFlightPromise) {
      attemptPromise = startAudioEngineBounded({
        retryOnFailure: opts.retryWorkletStart !== false,
        retryDelayMs: opts.workletRetryDelayMs,
      })
        .then((startRes) => {
          if (!startRes || !startRes.ok) {
            return finalize(true, (startRes && startRes.reason) || 'worklet-start-failed');
          }
          return invokeMethod();
        })
        .catch(() => finalize(true, 'worklet-start-failed'));
    } else {
      attemptPromise = invokeMethod();
    }

    const tracked = attemptPromise.finally(() => {
      if (audioUnlockInFlightPromise === tracked) {
        audioUnlockInFlightPromise = null;
      }
      audioGestureUnlockInFlight = false;
    });
    audioUnlockInFlightPromise = tracked;
    return tracked;
  }

  function attemptAutoplayResume(opts = {}) {
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return Promise.resolve({
        ok: false,
        state: 'closed',
        unlocked: false,
        unlockedOnGesture: false,
        reason: state.destroyed ? 'destroyed' : 'no-audio-engine',
      });
    }
    const rawState = safeReadAudioState(audioEngine);
    if (rawState === 'running') {
      audioGestureUnlockAttempted = true;
      detachAudioGestureUnlock();
      stopGamepadAudioUnlockPoll();
      notifyRuntimeAudioContextState('active');
      return Promise.resolve({
        ok: true,
        state: 'running',
        unlocked: true,
        alreadyRunning: true,
        unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
        sampleRate: safeReadAudioSampleRate(audioEngine),
        reason: null,
      });
    }
    if (options.autoResumeAudio === false && opts.force !== true) {
      return Promise.resolve({
        ok: false,
        state: normalizeAudioOutputState(rawState),
        unlocked: false,
        unlockedOnGesture: false,
        reason: 'autoplay-disabled',
      });
    }
    const hasUserActivation = Boolean(
      navigatorObj &&
        typeof navigatorObj === 'object' &&
        navigatorObj.userActivation &&
        navigatorObj.userActivation.hasBeenActive === true
    );
    const allowResume = Boolean(
      opts.allowResume === true || options.autoResumeAudio === true || hasUserActivation
    );
    if (!hasWebAudioSupport && !allowResume && rawState === 'idle') {
      return Promise.resolve({
        ok: false,
        state: 'idle',
        unlocked: false,
        unlockedOnGesture: false,
        reason: 'webaudio-unavailable',
      });
    }
    if (allowResume) {
      return runAudioUnlockAttempt({
        source: 'autoplay',
        allowResume: true,
        consumeGestureRetry: false,
        retryWorkletStart: opts.retryWorkletStart !== false,
        workletRetryDelayMs: opts.workletRetryDelayMs,
      });
    }
    // Pre-start AudioContext + AudioWorklet without blocking concurrent user-gesture unlocks.
    // Under Chrome --autoplay-policy=no-user-gesture-required, AudioContext starts in 'running'
    // immediately and forwards 'active' to loader/audio_worker with zero gesture delay.
    suppressInitialSuspendedNotify = true;
    return startAudioEngineBounded({
      retryOnFailure: opts.retryWorkletStart !== false,
      retryDelayMs: opts.workletRetryDelayMs,
    })
      .finally(() => {
        suppressInitialSuspendedNotify = false;
      })
      .then((startRes) => {
        if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
          return {
            ok: false,
            state: 'closed',
            unlocked: false,
            unlockedOnGesture: false,
            reason: 'destroyed',
          };
        }
        const postState = safeReadAudioState(audioEngine);
        if (postState === 'running') {
          audioGestureUnlockAttempted = true;
          detachAudioGestureUnlock();
          stopGamepadAudioUnlockPoll();
          notifyRuntimeAudioContextState('active');
          return {
            ok: true,
            state: 'running',
            unlocked: true,
            unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
            sampleRate: safeReadAudioSampleRate(audioEngine),
            reason: null,
          };
        }
        if (postState === 'unsupported') {
          audioGestureUnlockAttempted = true;
          detachAudioGestureUnlock();
          stopGamepadAudioUnlockPoll();
          return {
            ok: false,
            state: 'unsupported',
            unlocked: false,
            unlockedOnGesture: false,
            reason: 'unsupported',
          };
        }
        if (!audioGestureUnlockInFlight && !audioGestureUnlockAttempted) {
          armAudioGestureUnlock();
          if (scanConnectedGamepadActivity() > 0 && !isPageHidden()) {
            startGamepadAudioUnlockPoll();
          }
        }
        return {
          ok: false,
          state: normalizeAudioOutputState(postState),
          unlocked: false,
          unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
          reason:
            startRes && !startRes.ok && startRes.reason
              ? startRes.reason
              : 'autoplay-suspended',
        };
      })
      .catch(() => ({
        ok: false,
        state: normalizeAudioOutputState(safeReadAudioState(audioEngine)),
        unlocked: false,
        unlockedOnGesture: false,
        reason: 'worklet-start-failed',
      }));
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
    if (audioUnlockInFlightPromise) {
      return audioUnlockInFlightPromise;
    }
    if (safeReadAudioState(audioEngine) === 'running') {
      audioGestureUnlockAttempted = true;
      detachAudioGestureUnlock();
      stopGamepadAudioUnlockPoll();
      notifyRuntimeAudioContextState('active');
      return Promise.resolve({
        ok: true,
        state: 'running',
        unlocked: true,
        alreadyRunning: true,
        unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false) || true),
        sampleRate: safeReadAudioSampleRate(audioEngine),
        reason: null,
      });
    }
    audioGestureUnlockAttempted = false;
    audioGestureRetriesRemaining = Math.max(audioGestureRetriesRemaining, 5);
    return runAudioUnlockAttempt({
      source: opts && typeof opts.source === 'string' ? opts.source : 'manual',
      retryWorkletStart: opts && opts.retryWorkletStart !== false,
      workletRetryDelayMs: opts ? opts.workletRetryDelayMs : undefined,
    });
  }

  function getAudioStatus() {
    const rawState = safeReadAudioState(audioEngine);
    const visState =
      documentObj && typeof documentObj.visibilityState === 'string'
        ? documentObj.visibilityState
        : documentObj && documentObj.hidden === true
          ? 'hidden'
          : 'visible';
    const sab = safeReadAudioProp(audioEngine, 'sab', null);
    const ringValidation =
      typeof SharedArrayBuffer !== 'undefined' && sab instanceof SharedArrayBuffer
        ? validateAudioRingSab(sab)
        : null;
    const rawVolume = safeReadAudioProp(audioEngine, 'volume', 1.0);
    return {
      state: normalizeAudioOutputState(rawState),
      rawState: typeof rawState === 'string' ? rawState : 'unknown',
      unlocked: Boolean(
        audioEngine &&
          (safeReadAudioProp(audioEngine, 'unlockedOnGesture', false) || rawState === 'running')
      ),
      unlockedOnGesture: Boolean(safeReadAudioProp(audioEngine, 'unlockedOnGesture', false)),
      gestureArmed: Boolean(audioGestureCleanup),
      gamepadPollActive: gamepadUnlockTimerId !== null,
      sampleRate: safeReadAudioSampleRate(audioEngine),
      muted: Boolean(safeReadAudioProp(audioEngine, 'muted', false)),
      volume:
        typeof rawVolume === 'number' && Number.isFinite(rawVolume) ? rawVolume : 1.0,
      visibilityRecoveries: audioVisibilityRecoveries,
      visibilityState: visState,
      workletStartAttempts,
      workletStartFailures,
      workletStartExhausted: workletStartFailures > maxWorkletStartRetries,
      ringValid: ringValidation ? ringValidation.valid : null,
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
    const rawState = safeReadAudioState(audioEngine);
    if (rawState === 'running') {
      notifyRuntimeAudioContextState('active');
      return;
    }
    const hasRecoverableContext = Boolean(
      safeReadAudioContext(audioEngine) || rawState === 'suspended' || rawState === 'interrupted'
    );
    if (!hasRecoverableContext || (rawState !== 'suspended' && rawState !== 'interrupted')) {
      if (isAudioNeedsUnlock() && scanConnectedGamepadActivity() > 0) {
        startGamepadAudioUnlockPoll();
      }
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
          if (scanConnectedGamepadActivity() > 0 && !isPageHidden()) {
            startGamepadAudioUnlockPoll();
          }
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
      stopGamepadAudioUnlockPoll();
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
    // Flush userdata without permanently closing AudioContext so bfcache pageshow restores audio.
    postFlushUserdataToLoader(reason);
    stopGamepadAudioUnlockPoll();
  }

  function handleWindowFocusOrShow(ev) {
    if (state.destroyed || isPageHidden()) {
      return;
    }
    const src = ev && typeof ev.type === 'string' ? ev.type : 'focus';
    recoverAudioOnVisibility(src);
  }

  function detachCanvasClickListener() {
    if (!canvasClickCleanup) {
      return;
    }
    const fn = canvasClickCleanup;
    canvasClickCleanup = null;
    try {
      fn();
    } catch {
      // Ignore canvas click cleanup errors.
    }
  }

  function attachCanvasClickListener(targetCanvas) {
    detachCanvasClickListener();
    if (state.destroyed || !isEventTargetLike(targetCanvas)) {
      return;
    }
    const boundCanvas = targetCanvas;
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
      canvasClickCleanup = () => {
        boundCanvas.removeEventListener('click', onCanvasClick);
      };
    } catch {
      // Ignore listener registration errors.
    }
  }

  function rebindCanvas(nextCanvas) {
    if (state.destroyed || !visibilityLifecycleCleanup) {
      return;
    }
    attachCanvasClickListener(nextCanvas || state.canvas);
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
    attachCanvasClickListener(state.canvas);

    if (cleanups.length > 0 || canvasClickCleanup) {
      visibilityLifecycleCleanup = () => {
        detachCanvasClickListener();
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
    detachCanvasClickListener();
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

  function onWasmWorkerReady() {
    hasNotifiedActiveForCurrentWorker = false;
    if (state.destroyed || !audioEngine || typeof audioEngine !== 'object') {
      return;
    }
    const rawState = safeReadAudioState(audioEngine);
    if (rawState === 'running') {
      notifyRuntimeAudioContextState('active');
      return;
    }
    if (
      options.autoResumeAudio !== false &&
      hasWebAudioSupport &&
      !hasExplicitAudioEngine &&
      (rawState === 'idle' || (rawState === 'error' && canRetryWorkletStart()))
    ) {
      void attemptAutoplayResume();
    }
  }

  // Register internal non-enumerable hooks on shared bootstrap state so
  // runtime_launchers.js can sync autoplay/active state and rebind cloned canvases.
  if (state && typeof state === 'object') {
    try {
      Object.defineProperty(state, '_onWasmWorkerReady', {
        value: onWasmWorkerReady,
        configurable: true,
        writable: true,
        enumerable: false,
      });
      const existingCanvasHooks = Array.isArray(state._onCanvasReplaced)
        ? state._onCanvasReplaced
        : [];
      existingCanvasHooks.push(rebindCanvas);
      Object.defineProperty(state, '_onCanvasReplaced', {
        value: existingCanvasHooks,
        configurable: true,
        writable: true,
        enumerable: false,
      });
    } catch {
      // Ignore frozen or non-extensible state objects in tests.
    }
  }

  function destroy() {
    audioGestureUnlockAttempted = true;
    audioGestureUnlockInFlight = false;
    audioUnlockInFlightPromise = null;
    audioStartInFlightPromise = null;
    audioVisibilityInFlight = false;
    clearPendingRetryTimers();
    detachAudioGestureUnlock();
    stopGamepadAudioUnlockPoll();
    detachVisibilityAndPointerLockLifecycle();
    if (state && typeof state === 'object') {
      try {
        if (state._onWasmWorkerReady === onWasmWorkerReady) {
          delete state._onWasmWorkerReady;
        }
        if (Array.isArray(state._onCanvasReplaced)) {
          const idx = state._onCanvasReplaced.indexOf(rebindCanvas);
          if (idx !== -1) {
            state._onCanvasReplaced.splice(idx, 1);
          }
        }
      } catch {
        // Ignore frozen state objects.
      }
    }
  }

  return {
    notifyRuntimeAudioContextState,
    isAudioNeedsUnlock,
    readConnectedGamepads,
    startGamepadAudioUnlockPoll,
    stopGamepadAudioUnlockPoll,
    armAudioGestureUnlock,
    detachAudioGestureUnlock,
    attemptAutoplayResume,
    unlockAudio,
    getAudioStatus,
    rebindCanvas,
    isPointerLocked,
    exitPointerLock,
    requestPointerLock,
    togglePointerLock,
    attachVisibilityAndPointerLockLifecycle,
    detachVisibilityAndPointerLockLifecycle,
    destroy,
  };
}
