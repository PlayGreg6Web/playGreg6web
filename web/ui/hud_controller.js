// Interactive browser HUD diagnostics & controls controller for playgta6web.
// Binds HUD actions (OPFS cache clear, userdata save backup/restore, GPU .pg6trace
// recording/export, sanitized crash report export, input profile switching, and
// smoke demo / runtime session controls) cleanly to BrowserStorageManager,
// GpuFrameRecorder / SmokeDemoRunner, CrashReporter, InputProfileManager,
// PerfMonitor, and RuntimeSessionController.
// Zero external dependencies; ES module compatible with Browser and Node.js.

import { formatBytes, SNAPSHOT_FORMAT } from '../storage/storage_manager.js';
import { SESSION_STATE } from '../runtime/session_controller.js';
import { ViewportUxController } from './viewport_ux.js';
import {
  AUDIO_OUTPUT_STATE,
  BOOT_MODE,
  DEFAULT_FILENAMES,
  DEFAULT_MAX_VALIDATION_ERRORS,
  DEFAULT_MIN_RENDER_INTERVAL_MS,
  DEFAULT_TOGGLE_KEY,
  DOMINANT_BOTTLENECK,
  FRAME_BUDGET_TELEMETRY_FIELD_KEYS,
  HIDDEN_HUD_MIN_RENDER_INTERVAL_MS,
  HUD_ACTIONS,
  INDIRECT_DISPATCH_MODE,
  IO_TELEMETRY_FIELD_KEYS,
  MAX_GPU_ADAPTER_LABEL_LENGTH,
  MAX_SIDE_MODULE_NAMES,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  MEMORY_TELEMETRY_FIELD_KEYS,
  PLAYABILITY_STATE,
  POST_INIT_BOOT_STAGES,
  SUPPORTED_BUTTON_BINDINGS,
  SUPPORTED_DISPLAY_ELEMENTS,
} from './hud_constants.js';
import {
  buildCrashReportExtraPayload,
  formatAudioDrainedDurationSec,
  formatAudioFrameCount,
  formatAudioRingSummary,
  formatAudioStatus,
  formatBlackLoadingMs,
  formatConciseHudStatus,
  formatDiagnosticsSnapshot,
  formatDiagnosticsSummary,
  formatElapsedSeconds,
  formatFirstVisibleFrameMs,
  formatFpsDisplay,
  formatFrameBudgetStatus,
  formatGpuAdapter,
  formatGuestAudioStatus,
  formatHudSnapshot,
  formatIoMailboxLanes,
  formatLoadingStatus,
  formatMemoryStats,
  formatOnePercentLowFps,
  formatOpfsWarmBootStatus,
  formatP99FrameMs,
  formatPerfMetricsSummary,
  formatSideModuleProgressSnapshot,
  formatZeroCopyUploads,
  hasAnyDefinedKey,
  isPlainObject,
  normalizeSwapchainColorMode,
  pickFirstDefined,
  safeGet,
  safeJsonStringify,
  sanitizeForJson,
  sanitizeFps30ComplianceRate,
  sanitizeGpuAdapterLabel,
  sanitizeMailboxLanes,
  sanitizePercentage,
  sanitizeScriptedInputPreset,
  sanitizeSideModuleName,
  sanitizeValidationErrorMessage,
  toErrorMessage,
  toNonNegativeFiniteNumber,
  toNonNegativeInt,
  toUint8Array,
} from './hud_formatters.js';
import {
  applyAudioTelemetryState,
  applyBootStageState,
  applyFrameBudgetTelemetryState,
  applyGpuTelemetryState,
  applyIoTelemetryState,
  applyMemoryTelemetryState,
  applyOpfsTelemetryState,
  applyPthreadTelemetryState,
  applySideModuleProgressState,
  applySplashFramePresentedState,
  applyStructuredTelemetryState,
  buildBootStatusSnapshot,
  buildTelemetrySnapshot,
  buildValidationSummary,
  createInitialAudioTelemetry,
  createInitialBootMilestoneTimings,
  createInitialFrameBudgetTelemetry,
  createInitialGpuTelemetry,
  createInitialIoTelemetry,
  createInitialMemoryTelemetry,
  createInitialOpfsTelemetry,
  createInitialPthreadTelemetry,
  deduplicateValidationErrors,
  extractBootMilestoneFromText,
  normalizeAudioOutputState,
  normalizeBootMilestone,
  normalizeBootMode,
  normalizeDominantBottleneck,
  normalizeIndirectDispatchMode,
  normalizeValidationErrorRecord,
  parseSideModuleProgressLabel,
  patchExternalHudMetrics,
  recordLiveFramesState,
} from './hud_playability.js';

export {
  AUDIO_OUTPUT_STATE,
  BOOT_MODE,
  DEFAULT_FILENAMES,
  DEFAULT_MAX_VALIDATION_ERRORS,
  DEFAULT_MIN_RENDER_INTERVAL_MS,
  DEFAULT_TOGGLE_KEY,
  DOMINANT_BOTTLENECK,
  HIDDEN_HUD_MIN_RENDER_INTERVAL_MS,
  HUD_ACTIONS,
  INDIRECT_DISPATCH_MODE,
  MAX_GPU_ADAPTER_LABEL_LENGTH,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  PLAYABILITY_STATE,
  formatAudioDrainedDurationSec,
  formatAudioFrameCount,
  formatAudioRingSummary,
  formatAudioStatus,
  formatBlackLoadingMs,
  formatDiagnosticsSummary,
  formatFirstVisibleFrameMs,
  formatFpsDisplay,
  formatFrameBudgetStatus,
  formatGpuAdapter,
  formatGuestAudioStatus,
  formatIoMailboxLanes,
  formatLoadingStatus,
  formatMemoryStats,
  formatOnePercentLowFps,
  formatOpfsWarmBootStatus,
  formatP99FrameMs,
  formatPerfMetricsSummary,
  formatZeroCopyUploads,
  normalizeAudioOutputState,
  normalizeBootMode,
  normalizeDominantBottleneck,
  normalizeIndirectDispatchMode,
  normalizeSwapchainColorMode,
  parseSideModuleProgressLabel,
  safeJsonStringify,
  sanitizeForJson,
  sanitizeFps30ComplianceRate,
  sanitizeGpuAdapterLabel,
  sanitizeMailboxLanes,
  sanitizePercentage,
  sanitizeScriptedInputPreset,
  sanitizeValidationErrorMessage,
};

function createBrowserDownloadBlob() {
  if (
    typeof document === 'undefined' ||
    !document ||
    typeof document.createElement !== 'function' ||
    typeof Blob !== 'function' ||
    typeof URL === 'undefined' ||
    !URL ||
    typeof URL.createObjectURL !== 'function'
  ) {
    return null;
  }

  return function defaultBrowserDownloadBlob(filename, data, mimeType = 'application/octet-stream') {
    const blob = new Blob([data], { type: mimeType });
    const url = URL.createObjectURL(blob);
    try {
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      anchor.style.display = 'none';
      if (document.body && typeof document.body.appendChild === 'function') {
        document.body.appendChild(anchor);
      }
      anchor.click();
      if (anchor.parentNode && typeof anchor.parentNode.removeChild === 'function') {
        anchor.parentNode.removeChild(anchor);
      }
    } finally {
      if (typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(url);
      }
    }
  };
}

function createBrowserCopyToClipboard() {
  if (
    typeof navigator !== 'undefined' &&
    navigator &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    return (text) => navigator.clipboard.writeText(String(text));
  }
  return null;
}

function validateEventTarget(el, label) {
  if (
    !el ||
    typeof el !== 'object' ||
    typeof el.addEventListener !== 'function' ||
    typeof el.removeEventListener !== 'function'
  ) {
    throw new TypeError(
      `bindButtons("${label}") requires an EventTarget with addEventListener/removeEventListener`
    );
  }
}

const DOM_CACHE_UNSET = Symbol('domCacheUnset');

function getDomElementCache(cache, el, stats = null) {
  const resolved = cache || (stats && stats._cache) || null;
  if (!resolved || !el || typeof el !== 'object') return null;
  let entry = resolved.get(el);
  if (!entry) {
    entry = {
      text: DOM_CACHE_UNSET,
      title: DOM_CACHE_UNSET,
      hidden: DOM_CACHE_UNSET,
      styleWidth: DOM_CACHE_UNSET,
      styleProps: null,
      attrs: null,
      dataset: null,
      classes: null,
    };
    resolved.set(el, entry);
  }
  return entry;
}

/**
 * Dirty-checked DOM text write helper. Skips writing `el.textContent` when the
 * element already holds the exact target string, preventing unnecessary browser
 * style/layout invalidation churn. When a per-controller WeakMap `cache` is
 * supplied, repeated identical writes also skip reading live `el.textContent`
 * across the V8<->Blink bridge. Optionally updates `{ domWrites, domWritesElided }`.
 *
 * @param {object|null|undefined} el
 * @param {unknown} text
 * @param {{ domWrites: number, domWritesElided: number }|null} [stats=null]
 * @param {WeakMap<object, object>|null} [cache=null]
 * @returns {boolean} `true` if a DOM write occurred, `false` if elided or unavailable.
 */
export function setTextIfChanged(el, text, stats = null, cache = null) {
  if (!el || typeof el !== 'object') return false;
  const next = String(text ?? '');
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.text === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  if (!entry || entry.text === DOM_CACHE_UNSET) {
    let hasCurrent = false;
    let current;
    try {
      current = el.textContent;
      hasCurrent = typeof current === 'string';
    } catch {
      hasCurrent = false;
    }
    if (hasCurrent && current === next) {
      if (entry) entry.text = next;
      if (stats) stats.domWritesElided += 1;
      return false;
    }
  }
  try {
    el.textContent = next;
    if (entry) entry.text = next;
    if (stats) stats.domWrites += 1;
    return true;
  } catch {
    // Ignore read-only mock properties.
    return false;
  }
}

function safeSetText(el, text, stats = null, cache = null) {
  return setTextIfChanged(el, text, stats, cache);
}

function safeSetTitle(el, title, stats = null, cache = null) {
  if (!el || typeof el !== 'object') return false;
  const next = String(title ?? '');
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.title === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  if (!entry || entry.title === DOM_CACHE_UNSET) {
    let hasCurrent = false;
    let current;
    try {
      current = el.title;
      hasCurrent = typeof current === 'string';
    } catch {
      hasCurrent = false;
    }
    if (hasCurrent && current === next) {
      if (entry) entry.title = next;
      if (stats) stats.domWritesElided += 1;
      return false;
    }
  }
  try {
    el.title = next;
    if (entry) entry.title = next;
    if (stats) stats.domWrites += 1;
    return true;
  } catch {
    // Ignore read-only mock properties.
    return false;
  }
}

function safeSetHidden(el, hidden, stats = null, cache = null) {
  if (!el || typeof el !== 'object') return false;
  const next = Boolean(hidden);
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.hidden === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  if (!entry || entry.hidden === DOM_CACHE_UNSET) {
    let hasCurrent = false;
    let current;
    try {
      current = el.hidden;
      hasCurrent = typeof current === 'boolean';
    } catch {
      hasCurrent = false;
    }
    if (hasCurrent && current === next) {
      if (entry) entry.hidden = next;
      if (stats) stats.domWritesElided += 1;
      return false;
    }
  }
  try {
    el.hidden = next;
    if (entry) entry.hidden = next;
    if (stats) stats.domWrites += 1;
    return true;
  } catch {
    // Ignore read-only mock properties.
    return false;
  }
}

function hasDatasetKey(el, key, cache = null) {
  if (!el || typeof el !== 'object') return false;
  if (cache) {
    const entry = cache.get(el);
    if (entry && entry.dataset && key in entry.dataset) {
      return entry.dataset[key] !== '';
    }
  }
  try {
    return Boolean(
      el.dataset &&
        typeof el.dataset === 'object' &&
        Object.prototype.hasOwnProperty.call(el.dataset, key) &&
        el.dataset[key] !== undefined
    );
  } catch {
    return false;
  }
}

function safeSetDataset(el, key, value, stats = null, cache = null) {
  if (!el || typeof el !== 'object') return false;
  const isClear = value === '' || value === null || value === undefined;
  const next = isClear ? '' : String(value);
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.dataset && entry.dataset[key] === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  try {
    if (el.dataset && typeof el.dataset === 'object') {
      if (isClear) {
        if (
          !Object.prototype.hasOwnProperty.call(el.dataset, key) ||
          el.dataset[key] === undefined
        ) {
          if (entry) {
            if (!entry.dataset) entry.dataset = Object.create(null);
            entry.dataset[key] = '';
          }
          if (stats) stats.domWritesElided += 1;
          return false;
        }
        delete el.dataset[key];
        if (entry) {
          if (!entry.dataset) entry.dataset = Object.create(null);
          entry.dataset[key] = '';
        }
        if (stats) stats.domWrites += 1;
        return true;
      }
      if ((!entry || !entry.dataset || !(key in entry.dataset)) && el.dataset[key] === next) {
        if (entry) {
          if (!entry.dataset) entry.dataset = Object.create(null);
          entry.dataset[key] = next;
        }
        if (stats) stats.domWritesElided += 1;
        return false;
      }
      el.dataset[key] = next;
      if (entry) {
        if (!entry.dataset) entry.dataset = Object.create(null);
        entry.dataset[key] = next;
      }
      if (stats) stats.domWrites += 1;
      return true;
    }
  } catch {
    // Ignore DOM dataset update errors on lightweight mocks.
  }
  return false;
}

function safeSetAttribute(el, name, value, stats = null, cache = null) {
  if (!el || typeof el !== 'object' || typeof el.setAttribute !== 'function') return false;
  const next = String(value);
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.attrs && entry.attrs[name] === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  if ((!entry || !entry.attrs || !(name in entry.attrs)) && typeof el.getAttribute === 'function') {
    try {
      const current = el.getAttribute(name);
      if (current === next) {
        if (entry) {
          if (!entry.attrs) entry.attrs = Object.create(null);
          entry.attrs[name] = next;
        }
        if (stats) stats.domWritesElided += 1;
        return false;
      }
    } catch {
      // Ignore getAttribute errors and attempt write below.
    }
  }
  try {
    el.setAttribute(name, next);
    if (entry) {
      if (!entry.attrs) entry.attrs = Object.create(null);
      entry.attrs[name] = next;
    }
    if (stats) stats.domWrites += 1;
    return true;
  } catch {
    // Ignore DOM attribute update errors on lightweight mocks.
    return false;
  }
}

function safeSetStyleWidth(el, width, stats = null, cache = null) {
  if (!el || typeof el !== 'object') return false;
  const next = String(width);
  const entry = getDomElementCache(cache, el, stats);
  if (entry && entry.styleWidth === next) {
    if (stats) stats.domWritesElided += 1;
    return false;
  }
  try {
    if (el.style && typeof el.style === 'object') {
      if ((!entry || entry.styleWidth === DOM_CACHE_UNSET) && el.style.width === next) {
        if (entry) entry.styleWidth = next;
        if (stats) stats.domWritesElided += 1;
        return false;
      }
      el.style.width = next;
      if (entry) entry.styleWidth = next;
      if (stats) stats.domWrites += 1;
      return true;
    }
  } catch {
    // Ignore DOM style update errors on lightweight mocks.
  }
  return false;
}

function isEditableEventTarget(target) {
  if (!target || typeof target !== 'object') {
    return false;
  }
  const tagName = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
  if (tagName === 'INPUT' || tagName === 'TEXTAREA' || tagName === 'SELECT') {
    return true;
  }
  if (target.isContentEditable === true) {
    return true;
  }
  if (typeof target.getAttribute === 'function') {
    try {
      const ce = target.getAttribute('contenteditable');
      if (ce !== null && ce !== undefined && String(ce).toLowerCase() !== 'false') {
        return true;
      }
    } catch {
      // Ignore mock getAttribute errors.
    }
  }
  if (typeof target.contentEditable === 'string') {
    const ce = target.contentEditable.toLowerCase();
    if (ce === 'true' || ce === 'plaintext-only') {
      return true;
    }
  }
  return false;
}

export class HudController {
  /**
   * @param {object} [options]
   * @param {object|null} [options.hud=null]
   * @param {object|null} [options.app=null]
   * @param {object|null} [options.sessionController=null]
   * @param {object|null} [options.smokeDemoRunner=null]
   * @param {object|null} [options.storageManager=null]
   * @param {object|null} [options.gpuRecorder=null]
   * @param {object|null} [options.gpuBootPanel=null]
   * @param {object|null} [options.crashReporter=null]
   * @param {object|null} [options.inputProfiles=null]
   * @param {object|null} [options.perfMonitor=null]
   * @param {((filename: string, data: string|Uint8Array, mimeType: string) => any)|null} [options.downloadBlob=null]
   * @param {((text: string) => any)|null} [options.copyToClipboard=null]
   * @param {() => number} [options.now]
   */
  constructor(options = {}) {
    if (options !== undefined && (options === null || typeof options !== 'object')) {
      throw new TypeError('HudController options must be an object');
    }

    const {
      hud = null,
      app = null,
      sessionController = null,
      smokeDemoRunner = null,
      storageManager = null,
      gpuRecorder = null,
      gpuBootPanel = null,
      crashReporter = null,
      inputProfiles = null,
      perfMonitor = null,
      downloadBlob = undefined,
      copyToClipboard = undefined,
      now = () => Date.now(),
      bootMode = null,
      displayElements = null,
      elements = null,
      hudRootEl = null,
      rootEl = null,
      hudRoot = null,
      scriptedInputBadge = null,
      scriptedInputBadgeEl = null,
      scriptedInputStatusEl = null,
      staleBuildBadge = null,
      staleBuildBadgeEl = null,
      visible = true,
      collapsed = false,
      skipHiddenDomWrites = false,
      viewport = null,
      viewportCanvas = null,
      viewportOptions = null,
      scriptedInputPreset = null,
      staleBuildWarning = null,
      gpuAdapter = null,
      frameBudget = null,
      memory = null,
      mailboxLanes = undefined,
      opfsTelemetry = null,
      preloadTelemetry = null,
      enableToggleShortcut = false,
      toggleShortcutTarget = undefined,
      keyTarget = undefined,
      toggleShortcutKey = undefined,
      toggleKey = undefined,
      maxValidationErrors = DEFAULT_MAX_VALIDATION_ERRORS,
      maxValidationMessageLength = MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
      minRenderIntervalMs = DEFAULT_MIN_RENDER_INTERVAL_MS,
    } = options;

    if (downloadBlob !== undefined && downloadBlob !== null && typeof downloadBlob !== 'function') {
      throw new TypeError('downloadBlob must be a function or null');
    }
    if (
      copyToClipboard !== undefined &&
      copyToClipboard !== null &&
      typeof copyToClipboard !== 'function'
    ) {
      throw new TypeError('copyToClipboard must be a function or null');
    }
    if (typeof now !== 'function') {
      throw new TypeError('now must be a function returning epoch milliseconds');
    }

    this._hud = hud || null;
    this._app = app || null;
    this._sessionController = sessionController || null;
    this._smokeDemoRunner = smokeDemoRunner || null;
    this._storageManager = storageManager || null;
    this._gpuRecorder = gpuRecorder || null;
    this._gpuBootPanel = gpuBootPanel || (app && app.gpuBootPanel) || null;
    this._crashReporter = crashReporter || null;
    this._inputProfiles = inputProfiles || null;
    this._perfMonitor = perfMonitor || null;
    this._downloadBlob =
      downloadBlob === undefined ? createBrowserDownloadBlob() : downloadBlob;
    this._copyToClipboard =
      copyToClipboard === undefined ? createBrowserCopyToClipboard() : copyToClipboard;
    this._now = now;
    this._hasCustomNow =
      options !== undefined &&
      options !== null &&
      Object.prototype.hasOwnProperty.call(options, 'now') &&
      options.now !== undefined;

    this._lastAction = null;
    this._boundListeners = [];
    this._boundElements = {};
    this._displayElements = {};
    this._hudRootEl =
      (hudRootEl && typeof hudRootEl === 'object' ? hudRootEl : null) ||
      (rootEl && typeof rootEl === 'object' ? rootEl : null) ||
      (hudRoot && typeof hudRoot === 'object' ? hudRoot : null) ||
      null;
    this._scriptedInputBadgeEl =
      (scriptedInputBadge && typeof scriptedInputBadge === 'object' ? scriptedInputBadge : null) ||
      (scriptedInputBadgeEl && typeof scriptedInputBadgeEl === 'object'
        ? scriptedInputBadgeEl
        : null) ||
      (scriptedInputStatusEl && typeof scriptedInputStatusEl === 'object'
        ? scriptedInputStatusEl
        : null) ||
      null;
    this._staleBuildBadgeEl =
      (staleBuildBadge && typeof staleBuildBadge === 'object' ? staleBuildBadge : null) ||
      (staleBuildBadgeEl && typeof staleBuildBadgeEl === 'object' ? staleBuildBadgeEl : null) ||
      null;
    this._staleBuildWarning = null;
    this._staleBuildWarnings = Object.freeze({
      wasmStaleWarning: null,
      shaderPackStaleWarning: null,
    });
    this._visible = visible !== undefined ? Boolean(visible) : true;
    this._collapsed = Boolean(collapsed);
    this._skipHiddenDomWrites = Boolean(skipHiddenDomWrites);
    this._viewportUx = null;
    this._scriptedInputPreset = sanitizeScriptedInputPreset(scriptedInputPreset);
    this._toggleKeyBinding = null;
    this._exportingMissingShaders = false;
    this._destroyed = false;

    this._explicitBootMode =
      typeof bootMode === 'string' && bootMode.trim().length > 0
        ? normalizeBootMode(bootMode)
        : null;

    this._sideModuleCount = 0;
    this._sideModuleTotalKnown = false;
    this._loadedSideModuleCount = 0;
    this._loadedSideModuleNames = [];
    this._currentSideModule = null;
    this._runtimeInitialized = false;
    this._inOwnHudLog = false;
    this._inOwnHudMetrics = false;
    this._inOwnHudStatus = false;
    this._inOwnUpdateGpuBootTelemetry = false;
    this._hudLogHook = null;
    this._hudMetricsHook = null;
    this._hudStatusHook = null;

    this._liveFramesPresented = 0;
    this._liveFps = 0;
    this._fpsSamples = [];
    this._bootStage = null;
    this._bootStageIndex = -1;
    this._bootProgressPct = 0;
    this._bootReadyForSplash = false;
    this._bootElapsedMs = null;
    this._bootMilestoneTimings = createInitialBootMilestoneTimings();
    this._lastPushedBootStage = null;
    this._lastPushedProgressPct = -1;
    this._lastSeenAppFrames = 0;
    this._baselineAppValidationErrorCount = 0;
    this._inSetVisible = false;
    this._ignoredStaleAppStage = null;
    this._lastExternalHudStatus = null;
    this._lastConciseHudStatus = null;

    const resolvedMaxErrors =
      typeof maxValidationErrors === 'number' &&
      Number.isFinite(maxValidationErrors) &&
      maxValidationErrors >= 1
        ? Math.min(256, Math.floor(maxValidationErrors))
        : DEFAULT_MAX_VALIDATION_ERRORS;
    const resolvedMaxMsgLen =
      typeof maxValidationMessageLength === 'number' &&
      Number.isFinite(maxValidationMessageLength) &&
      maxValidationMessageLength >= 16
        ? Math.min(2048, Math.floor(maxValidationMessageLength))
        : MAX_VALIDATION_ERROR_MESSAGE_LENGTH;

    this._maxValidationErrors = resolvedMaxErrors;
    this._maxValidationMessageLength = resolvedMaxMsgLen;
    this._validationErrors = [];
    this._validationErrorCount = 0;
    this._validationErrorSeq = 0;

    this._gpuTelemetry = createInitialGpuTelemetry();
    this._lastRawGpuAdapter = undefined;
    this._audioTelemetry = createInitialAudioTelemetry();
    this._pthreadTelemetry = createInitialPthreadTelemetry();
    this._frameBudgetTelemetry = createInitialFrameBudgetTelemetry();
    this._memoryTelemetry = createInitialMemoryTelemetry();
    this._ioTelemetry = createInitialIoTelemetry();
    this._opfsTelemetry = createInitialOpfsTelemetry();
    this._explicitOpfsHitRatePct = null;
    this._hasGpuTelemetry = false;
    this._hasAudioTelemetry = false;
    this._hasGuestAudioTelemetry = false;
    this._hasPthreadTelemetry = false;
    this._hasFrameBudgetTelemetry = false;
    this._hasMemoryTelemetry = false;
    this._hasIoTelemetry = false;
    this._hasOpfsTelemetry = false;
    this._mountedDiagnosticsSection = null;

    const initialGpuAdapter = sanitizeGpuAdapterLabel(gpuAdapter);
    this._lastRawGpuAdapter = typeof gpuAdapter === 'string' ? gpuAdapter : undefined;
    if (initialGpuAdapter !== null) {
      this._gpuTelemetry.gpuAdapter = initialGpuAdapter;
      this._hasGpuTelemetry = true;
    }
    if (isPlainObject(frameBudget)) {
      this._applyFrameBudgetTelemetry(frameBudget);
    }
    if (isPlainObject(memory)) {
      this._applyMemoryTelemetry(memory);
    }
    if (mailboxLanes !== undefined) {
      const initialLanes = sanitizeMailboxLanes(mailboxLanes);
      if (initialLanes !== null) {
        this._ioTelemetry.mailboxLanes = initialLanes;
        this._hasIoTelemetry = true;
      }
    }
    if (isPlainObject(opfsTelemetry)) {
      this._applyOpfsTelemetry(opfsTelemetry);
    } else if (isPlainObject(preloadTelemetry)) {
      this._applyOpfsTelemetry(preloadTelemetry);
    }

    const resolvedMinRenderIntervalMs =
      typeof minRenderIntervalMs === 'number' &&
      Number.isFinite(minRenderIntervalMs) &&
      minRenderIntervalMs > 0
        ? minRenderIntervalMs
        : 0;
    this._minRenderIntervalMs = resolvedMinRenderIntervalMs;
    this._lastRenderTimestampMs = null;
    this._renderDirty = false;
    this._hiddenRenderDeferred = false;
    this._collapsedRenderDeferred = false;
    this._diagnosticsRenderDeferred = false;
    this._renderCount = 0;
    this._throttledRenders = 0;
    this._domWriteCache = new WeakMap();
    this._diagTargetCache = null;
    this._diagDisclosureToggleBinding = null;
    this._domWriteStats = {
      domWrites: 0,
      domWritesElided: 0,
    };
    Object.defineProperty(this._domWriteStats, '_cache', {
      value: this._domWriteCache,
      writable: true,
      enumerable: false,
      configurable: true,
    });

    const initialDisplayEls = isPlainObject(displayElements)
      ? displayElements
      : isPlainObject(elements)
        ? elements
        : null;
    if (initialDisplayEls) {
      this.bindDisplayElements(initialDisplayEls);
    } else {
      this._renderVisibility();
      if (this._scriptedInputBadgeEl) {
        this._renderScriptedInputBadge();
      }
      if (this._staleBuildBadgeEl) {
        this._renderStaleBuildBadge();
      }
    }
    if (staleBuildWarning !== null && staleBuildWarning !== undefined) {
      this.setStaleBuildStatus(staleBuildWarning);
    }
    if (enableToggleShortcut === true) {
      const resolvedShortcutTarget =
        toggleShortcutTarget !== undefined ? toggleShortcutTarget : keyTarget;
      const resolvedShortcutKey =
        toggleShortcutKey !== undefined ? toggleShortcutKey : toggleKey;
      this.bindToggleKey(resolvedShortcutTarget, resolvedShortcutKey);
    }
    this._attachHudLogObserver();
    this._attachHudMetricsObserver();
    this._attachHudStatusObserver();

    const initialViewportCanvas =
      (viewportCanvas && typeof viewportCanvas === 'object' ? viewportCanvas : null) ||
      (viewport && typeof viewport === 'object' ? viewport : null);
    if (initialViewportCanvas) {
      this.bindViewport(initialViewportCanvas, isPlainObject(viewportOptions) ? viewportOptions : {});
    }
  }

  get isExportingMissingShaders() {
    return this._exportingMissingShaders;
  }

  get domWrites() {
    return this._domWriteStats.domWrites;
  }

  get domWritesElided() {
    return this._domWriteStats.domWritesElided;
  }

  get minRenderIntervalMs() {
    return this._minRenderIntervalMs;
  }

  // --- Internal Helpers ---

  _getGpuBootPanel() {
    if (this._gpuBootPanel) {
      return this._gpuBootPanel;
    }
    if (this._app && this._app.gpuBootPanel) {
      return this._app.gpuBootPanel;
    }
    return null;
  }

  _attachHudLogObserver() {
    const hud = this._hud;
    if (!hud || typeof hud !== 'object' || typeof hud.appendLog !== 'function') {
      return;
    }
    const hasOwn = Object.prototype.hasOwnProperty.call(hud, 'appendLog');
    const desc = hasOwn ? Object.getOwnPropertyDescriptor(hud, 'appendLog') : null;
    if (desc && !desc.writable && !desc.configurable) {
      return;
    }
    if (desc && desc.get && !desc.set) {
      return;
    }
    if (!hasOwn && !Object.isExtensible(hud)) {
      return;
    }

    const original = hud.appendLog;
    const self = this;
    const wrapped = function hudControllerAppendLogObserver(message, level) {
      if (!self._destroyed && !self._inOwnHudLog) {
        try {
          self.ingestProgressLog(message, { updateHudStatus: false });
        } catch {
          // Progress log parsing must never disrupt HUD logging.
        }
      }
      return original.apply(this, arguments);
    };

    try {
      hud.appendLog = wrapped;
      this._hudLogHook = { hud, original, wrapped, hasOwn };
    } catch {
      // Ignore frozen or non-writable HUD objects.
      this._hudLogHook = null;
    }
  }

  _detachHudLogObserver() {
    const hook = this._hudLogHook;
    this._hudLogHook = null;
    if (!hook || !hook.hud) {
      return;
    }
    try {
      if (hook.hud.appendLog === hook.wrapped) {
        if (hook.hasOwn) {
          hook.hud.appendLog = hook.original;
        } else {
          delete hook.hud.appendLog;
        }
      }
    } catch {
      // Ignore teardown errors on frozen/detached HUD objects.
    }
  }

  _attachHudMetricsObserver() {
    const hud = this._hud;
    if (!hud || typeof hud !== 'object' || typeof hud.updateMetrics !== 'function') {
      return;
    }
    const hasOwn = Object.prototype.hasOwnProperty.call(hud, 'updateMetrics');
    const desc = hasOwn ? Object.getOwnPropertyDescriptor(hud, 'updateMetrics') : null;
    if (desc && !desc.writable && !desc.configurable) {
      return;
    }
    if (desc && desc.get && !desc.set) {
      return;
    }
    if (!hasOwn && !Object.isExtensible(hud)) {
      return;
    }

    const original = hud.updateMetrics;
    const self = this;
    const wrapped = function hudControllerUpdateMetricsObserver(metrics) {
      if (self._destroyed || self._inOwnHudMetrics) {
        return original.apply(this, arguments);
      }
      let forwarded = metrics;
      try {
        forwarded = self._interceptExternalHudMetrics(metrics);
      } catch {
        forwarded = metrics;
      }
      const prev = self._inOwnHudMetrics;
      self._inOwnHudMetrics = true;
      try {
        return original.call(this, forwarded);
      } finally {
        self._inOwnHudMetrics = prev;
      }
    };

    try {
      hud.updateMetrics = wrapped;
      this._hudMetricsHook = { hud, original, wrapped, hasOwn };
    } catch {
      this._hudMetricsHook = null;
    }
  }

  _detachHudMetricsObserver() {
    const hook = this._hudMetricsHook;
    this._hudMetricsHook = null;
    if (!hook || !hook.hud) {
      return;
    }
    try {
      if (hook.hud.updateMetrics === hook.wrapped) {
        if (hook.hasOwn) {
          hook.hud.updateMetrics = hook.original;
        } else {
          delete hook.hud.updateMetrics;
        }
      }
    } catch {
      // Ignore teardown errors on frozen/detached HUD objects.
    }
  }

  _attachHudStatusObserver() {
    const hud = this._hud;
    if (!hud || typeof hud !== 'object' || typeof hud.setStatus !== 'function') {
      return;
    }
    const hasOwn = Object.prototype.hasOwnProperty.call(hud, 'setStatus');
    const desc = hasOwn ? Object.getOwnPropertyDescriptor(hud, 'setStatus') : null;
    if (desc && !desc.writable && !desc.configurable) {
      return;
    }
    if (desc && desc.get && !desc.set) {
      return;
    }
    if (!hasOwn && !Object.isExtensible(hud)) {
      return;
    }

    const original = hud.setStatus;
    const self = this;
    const wrapped = function hudControllerSetStatusObserver(text, level) {
      const result = original.apply(this, arguments);
      if (!self._destroyed && !self._inOwnHudStatus) {
        try {
          self._observeExternalHudStatus(text, level);
        } catch {
          // Status observation must never disrupt HUD status updates.
        }
      }
      return result;
    };

    try {
      hud.setStatus = wrapped;
      this._hudStatusHook = { hud, original, wrapped, hasOwn };
    } catch {
      this._hudStatusHook = null;
    }
  }

  _detachHudStatusObserver() {
    const hook = this._hudStatusHook;
    this._hudStatusHook = null;
    if (!hook || !hook.hud) {
      return;
    }
    try {
      if (hook.hud.setStatus === hook.wrapped) {
        if (hook.hasOwn) {
          hook.hud.setStatus = hook.original;
        } else {
          delete hook.hud.setStatus;
        }
      }
    } catch {
      // Ignore teardown errors on frozen/detached HUD objects.
    }
  }

  _pushHudMetrics(payload) {
    if (
      this._destroyed ||
      this._inOwnHudMetrics ||
      !payload ||
      typeof payload !== 'object' ||
      !this._hud
    ) {
      return;
    }
    const fn =
      this._hudMetricsHook && typeof this._hudMetricsHook.original === 'function'
        ? this._hudMetricsHook.original
        : typeof this._hud.updateMetrics === 'function'
          ? this._hud.updateMetrics
          : null;
    if (!fn) {
      return;
    }
    const prev = this._inOwnHudMetrics;
    this._inOwnHudMetrics = true;
    try {
      fn.call(this._hud, payload);
    } catch {
      // Never allow HUD metric push errors to break controller methods.
    } finally {
      this._inOwnHudMetrics = prev;
    }
  }

  _setHudStatus(text, level = 'info') {
    if (this._destroyed || this._inOwnHudStatus || !this._hud) {
      return;
    }
    const fn =
      this._hudStatusHook && typeof this._hudStatusHook.original === 'function'
        ? this._hudStatusHook.original
        : typeof this._hud.setStatus === 'function'
          ? this._hud.setStatus
          : null;
    if (!fn) {
      return;
    }
    const prev = this._inOwnHudStatus;
    this._inOwnHudStatus = true;
    try {
      fn.call(this._hud, String(text ?? ''), level);
    } catch {
      // Never allow HUD status update errors to break controller methods.
    } finally {
      this._inOwnHudStatus = prev;
    }
  }

  _hudLog(message, level = 'info') {
    if (this._hud && typeof this._hud.appendLog === 'function') {
      const prev = this._inOwnHudLog;
      this._inOwnHudLog = true;
      try {
        this._hud.appendLog(String(message ?? ''), level);
      } catch {
        // Never allow HUD logging errors to break action execution.
      } finally {
        this._inOwnHudLog = prev;
      }
    }
  }

  _finishAction(action, ok, summary, extras = {}, logLevel = ok ? 'ok' : 'error') {
    const error = ok ? undefined : extras.error || summary;
    const timestampMs = this._now();

    this._lastAction = {
      ok: Boolean(ok),
      action,
      summary,
      error: ok ? null : error,
      timestampMs,
    };

    this._hudLog(summary, logLevel);

    const result = {
      ok: Boolean(ok),
      action,
      summary,
      ...extras,
    };
    if (!ok) {
      result.error = error;
    }
    return result;
  }

  async _triggerDownload(filename, data, mimeType) {
    if (typeof this._downloadBlob !== 'function') {
      return false;
    }
    await this._downloadBlob(filename, data, mimeType);
    return true;
  }

  async _triggerClipboardCopy(text) {
    if (typeof this._copyToClipboard !== 'function') {
      return false;
    }
    await this._copyToClipboard(text);
    return true;
  }

  _isRecording() {
    try {
      if (this._gpuRecorder && typeof this._gpuRecorder.isRecording === 'function') {
        return Boolean(this._gpuRecorder.isRecording());
      }
      if (
        this._smokeDemoRunner &&
        this._smokeDemoRunner.recorder &&
        typeof this._smokeDemoRunner.recorder.isRecording === 'function'
      ) {
        return Boolean(this._smokeDemoRunner.recorder.isRecording());
      }
    } catch {
      return false;
    }
    return false;
  }

  _getSessionState() {
    try {
      if (this._sessionController && typeof this._sessionController.getState === 'function') {
        return String(this._sessionController.getState());
      }
      if (this._smokeDemoRunner) {
        return this._smokeDemoRunner.running ? SESSION_STATE.RUNNING_SMOKE : SESSION_STATE.IDLE;
      }
    } catch {
      return SESSION_STATE.ERROR;
    }
    return SESSION_STATE.IDLE;
  }

  _getSessionMode() {
    try {
      if (this._sessionController && typeof this._sessionController.getMode === 'function') {
        return String(this._sessionController.getMode());
      }
      if (this._smokeDemoRunner && this._smokeDemoRunner.running) {
        return 'smoke';
      }
    } catch {
      return 'none';
    }
    return 'none';
  }

  _getActiveProfileId() {
    try {
      if (this._inputProfiles && typeof this._inputProfiles.getActiveProfile === 'function') {
        const active = this._inputProfiles.getActiveProfile();
        return active && typeof active.id === 'string' ? active.id : null;
      }
    } catch {
      return null;
    }
    return null;
  }

  _syncBoundControlState() {
    const domStats = this._domWriteStats;
    const domCache = this._domWriteCache;
    const recordBtn = this._boundElements.recordTraceBtn;
    if (recordBtn) {
      const recording = this._isRecording();
      safeSetDataset(recordBtn, 'recording', recording ? 'true' : 'false', domStats, domCache);
      safeSetAttribute(recordBtn, 'aria-pressed', recording ? 'true' : 'false', domStats, domCache);
    }

    const profileSelect = this._boundElements.profileSelect;
    if (profileSelect) {
      const activeId = this._getActiveProfileId();
      if (activeId !== null) {
        try {
          if (profileSelect.value !== activeId) {
            profileSelect.value = activeId;
            domStats.domWrites += 1;
          } else {
            domStats.domWritesElided += 1;
          }
        } catch {
          // Ignore read-only mock properties.
        }
      }
    }
  }

  // --- Interactive Actions ---

  /**
   * Clears the OPFS range cache via `storageManager.clearOpfsCache()` and logs
   * removed entry count + freed bytes to the HUD.
   */
  async clearOpfsCache() {
    const action = HUD_ACTIONS.CLEAR_OPFS_CACHE;
    if (!this._storageManager || typeof this._storageManager.clearOpfsCache !== 'function') {
      return this._finishAction(
        action,
        false,
        'Storage manager unavailable; cannot clear OPFS cache.',
        { error: 'Storage manager is not configured' },
        'warn'
      );
    }

    try {
      const result = await this._storageManager.clearOpfsCache();
      if (!result || !result.supported) {
        return this._finishAction(
          action,
          false,
          'OPFS cache is unavailable in this browser.',
          { error: 'OPFS cache is unsupported', result: result ?? null },
          'warn'
        );
      }

      const removedCount = Number.isFinite(result.removedCount) ? result.removedCount : 0;
      const freedBytes = Number.isFinite(result.freedBytes) ? result.freedBytes : 0;
      const freedFormatted = formatBytes(freedBytes);
      const summary = `Cleared OPFS cache: removed ${removedCount} file${removedCount === 1 ? '' : 's'}, freed ${freedFormatted} (${freedBytes} B).`;

      return this._finishAction(
        action,
        true,
        summary,
        { removedCount, freedBytes, freedFormatted, result },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to clear OPFS cache');
      return this._finishAction(action, false, `Failed to clear OPFS cache: ${error}`, { error });
    }
  }

  /**
   * Exports `/userdata/` saves via `storageManager.exportUserdataSnapshot()`, triggers a
   * JSON download (`playgta6-userdata-backup.json`) if `downloadBlob` is available,
   * and returns the serialized snapshot JSON.
   */
  async exportSaves() {
    const action = HUD_ACTIONS.EXPORT_SAVES;
    if (!this._storageManager || typeof this._storageManager.exportUserdataSnapshot !== 'function') {
      return this._finishAction(
        action,
        false,
        'Storage manager unavailable; cannot export saves.',
        { error: 'Storage manager is not configured' },
        'warn'
      );
    }

    try {
      const snapshot = await this._storageManager.exportUserdataSnapshot();
      if (!snapshot || !snapshot.supported) {
        return this._finishAction(
          action,
          false,
          'IndexedDB userdata storage is unavailable; cannot export saves.',
          { error: 'IndexedDB userdata storage is unsupported', snapshot: snapshot ?? null },
          'warn'
        );
      }

      const json = safeJsonStringify(snapshot, 2);
      const filename = DEFAULT_FILENAMES.USERDATA_BACKUP;
      const downloaded = await this._triggerDownload(filename, json, 'application/json');

      const fileCount = Number.isFinite(snapshot.fileCount) ? snapshot.fileCount : 0;
      const totalBytes = Number.isFinite(snapshot.totalBytes) ? snapshot.totalBytes : 0;
      const summary = `Exported ${fileCount} save file${fileCount === 1 ? '' : 's'} (${formatBytes(totalBytes)}) to ${filename}.`;

      return this._finishAction(
        action,
        true,
        summary,
        { filename, json, snapshot, fileCount, totalBytes, downloaded },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to export saves');
      return this._finishAction(action, false, `Failed to export saves: ${error}`, { error });
    }
  }

  /**
   * Parses and validates a userdata backup JSON string (or snapshot object) and restores
   * it via `storageManager.importUserdataSnapshot(parsed, { overwrite })`.
   *
   * @param {string|object} jsonStr
   * @param {{ overwrite?: boolean }} [options]
   */
  async importSaves(jsonStr, options = {}) {
    const action = HUD_ACTIONS.IMPORT_SAVES;
    const overwrite = options && typeof options === 'object' && options.overwrite !== undefined
      ? Boolean(options.overwrite)
      : true;

    if (!this._storageManager || typeof this._storageManager.importUserdataSnapshot !== 'function') {
      return this._finishAction(
        action,
        false,
        'Storage manager unavailable; cannot import saves.',
        { error: 'Storage manager is not configured' },
        'warn'
      );
    }

    try {
      let parsed;
      if (typeof jsonStr === 'string') {
        if (jsonStr.trim().length === 0) {
          throw new SyntaxError('Save backup JSON string is empty');
        }
        parsed = JSON.parse(jsonStr);
      } else if (isPlainObject(jsonStr)) {
        parsed = jsonStr;
      } else {
        throw new TypeError('Save backup must be a JSON string or snapshot object');
      }

      if (!isPlainObject(parsed)) {
        throw new TypeError('Save backup JSON root must be an object');
      }
      if (parsed.format !== undefined && parsed.format !== SNAPSHOT_FORMAT) {
        throw new Error(`Unsupported save backup format: ${String(parsed.format)}`);
      }
      if (!Array.isArray(parsed.files)) {
        throw new TypeError('Save backup JSON must include a files array');
      }

      const result = await this._storageManager.importUserdataSnapshot(parsed, { overwrite });
      if (!result || !result.supported) {
        return this._finishAction(
          action,
          false,
          'IndexedDB userdata storage is unavailable; cannot import saves.',
          { error: 'IndexedDB userdata storage is unsupported', result: result ?? null },
          'warn'
        );
      }

      const importedCount = Number.isFinite(result.importedCount) ? result.importedCount : 0;
      const skippedCount = Number.isFinite(result.skippedCount) ? result.skippedCount : 0;
      const importedBytes = Number.isFinite(result.importedBytes) ? result.importedBytes : 0;
      const summary = `Imported ${importedCount} save file${importedCount === 1 ? '' : 's'} (${formatBytes(importedBytes)}, skipped ${skippedCount}).`;

      return this._finishAction(
        action,
        true,
        summary,
        { importedCount, skippedCount, importedBytes, overwrite, result },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to import saves');
      return this._finishAction(action, false, `Failed to import saves: ${error}`, { error });
    }
  }

  /**
   * Toggles GPU frame recording on `gpuRecorder` or `smokeDemoRunner`.
   */
  async toggleGpuRecording() {
    const action = HUD_ACTIONS.TOGGLE_GPU_RECORDING;
    const hasGpuRecorder =
      this._gpuRecorder &&
      typeof this._gpuRecorder.start === 'function' &&
      typeof this._gpuRecorder.stop === 'function';
    const hasSmokeRunner =
      this._smokeDemoRunner &&
      typeof this._smokeDemoRunner.startRecording === 'function' &&
      typeof this._smokeDemoRunner.stopRecording === 'function';

    if (!hasGpuRecorder && !hasSmokeRunner) {
      return this._finishAction(
        action,
        false,
        'No GPU frame recorder or smoke demo runner configured.',
        { error: 'GPU recorder is not configured', isRecording: false },
        'warn'
      );
    }

    try {
      const wasRecording = this._isRecording();
      let metadata = null;

      if (hasGpuRecorder) {
        if (wasRecording) {
          this._gpuRecorder.stop();
        } else {
          this._gpuRecorder.start();
        }
        if (typeof this._gpuRecorder.exportMetadata === 'function') {
          metadata = this._gpuRecorder.exportMetadata();
        }
      } else {
        if (wasRecording) {
          this._smokeDemoRunner.stopRecording();
        } else {
          this._smokeDemoRunner.startRecording();
        }
        if (typeof this._smokeDemoRunner.exportTraceMetadata === 'function') {
          metadata = this._smokeDemoRunner.exportTraceMetadata();
        }
      }

      const isRecording = this._isRecording();
      this._syncBoundControlState();

      const frameCount = metadata && Number.isFinite(metadata.frameCount) ? metadata.frameCount : 0;
      const summary = isRecording
        ? 'GPU trace recording started.'
        : `GPU trace recording stopped (${frameCount} frame${frameCount === 1 ? '' : 's'} buffered).`;

      return this._finishAction(
        action,
        true,
        summary,
        { isRecording, metadata },
        isRecording ? 'info' : 'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to toggle GPU recording');
      return this._finishAction(action, false, `Failed to toggle GPU recording: ${error}`, {
        error,
        isRecording: this._isRecording(),
      });
    }
  }

  /**
   * Exports buffered GPU frames as a `.pg6trace` `Uint8Array` via
   * `downloadBlob('playgta6-capture.pg6trace', bytes, 'application/octet-stream')`.
   *
   * @param {{ frameStart?: number, frameCount?: number }} [options]
   */
  async exportGpuTrace(options) {
    const action = HUD_ACTIONS.EXPORT_GPU_TRACE;
    const hasGpuRecorder =
      this._gpuRecorder && typeof this._gpuRecorder.exportTraceBytes === 'function';
    const hasSmokeRunner =
      this._smokeDemoRunner && typeof this._smokeDemoRunner.exportTraceBytes === 'function';

    if (!hasGpuRecorder && !hasSmokeRunner) {
      return this._finishAction(
        action,
        false,
        'No GPU frame recorder or smoke demo runner configured.',
        { error: 'GPU recorder is not configured' },
        'warn'
      );
    }

    try {
      let rawBytes;
      let metadata = null;

      if (hasGpuRecorder) {
        rawBytes = this._gpuRecorder.exportTraceBytes(options);
        if (typeof this._gpuRecorder.exportMetadata === 'function') {
          metadata = this._gpuRecorder.exportMetadata();
        }
      } else {
        rawBytes = this._smokeDemoRunner.exportTraceBytes(options);
        if (typeof this._smokeDemoRunner.exportTraceMetadata === 'function') {
          metadata = this._smokeDemoRunner.exportTraceMetadata();
        }
      }

      const bytes = toUint8Array(rawBytes);
      if (bytes.byteLength === 0) {
        return this._finishAction(
          action,
          false,
          'No recorded GPU frames available to export.',
          {
            error: 'No recorded GPU frames available',
            bytes,
            byteLength: 0,
            frameCount: 0,
            metadata,
            downloaded: false,
          },
          'warn'
        );
      }

      const filename = DEFAULT_FILENAMES.GPU_TRACE;
      const downloaded = await this._triggerDownload(filename, bytes, 'application/octet-stream');
      const frameCount = metadata && Number.isFinite(metadata.frameCount) ? metadata.frameCount : null;
      const frameDetail = frameCount !== null ? ` (${frameCount} frame${frameCount === 1 ? '' : 's'})` : '';
      const summary = `Exported GPU trace${frameDetail} (${formatBytes(bytes.byteLength)}) to ${filename}.`;

      return this._finishAction(
        action,
        true,
        summary,
        {
          filename,
          bytes,
          byteLength: bytes.byteLength,
          frameCount,
          metadata,
          downloaded,
        },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to export GPU trace');
      return this._finishAction(action, false, `Failed to export GPU trace: ${error}`, { error });
    }
  }

  /**
   * Builds a sanitized diagnostic report via `crashReporter.toJson({ perfSnapshot, storageSummary, serverStatus })`
   * and triggers a JSON download (`playgta6-diagnostic-report.json`).
   *
   * @param {{ perfSnapshot?: object, storageSummary?: object, serverStatus?: object, extra?: unknown, copyToClipboard?: boolean }} [options]
   */
  async exportCrashReport(options = {}) {
    const action = HUD_ACTIONS.EXPORT_CRASH_REPORT;
    if (!this._crashReporter || typeof this._crashReporter.toJson !== 'function') {
      return this._finishAction(
        action,
        false,
        'Crash reporter unavailable; cannot export diagnostic report.',
        { error: 'Crash reporter is not configured' },
        'warn'
      );
    }

    try {
      const opts = isPlainObject(options) ? options : {};

      let sessionDiagnostics = null;
      if (
        this._sessionController &&
        typeof this._sessionController.getDiagnostics === 'function'
      ) {
        try {
          sessionDiagnostics = this._sessionController.getDiagnostics();
        } catch {
          sessionDiagnostics = null;
        }
      }

      let perfSnapshot = opts.perfSnapshot;
      if (perfSnapshot === undefined) {
        if (this._perfMonitor && typeof this._perfMonitor.getSnapshot === 'function') {
          try {
            perfSnapshot = this._perfMonitor.getSnapshot();
          } catch {
            perfSnapshot = null;
          }
        } else if (sessionDiagnostics && sessionDiagnostics.perfSnapshot !== undefined) {
          perfSnapshot = sessionDiagnostics.perfSnapshot;
        }
      }

      let storageSummary = opts.storageSummary;
      if (storageSummary === undefined) {
        if (this._storageManager && typeof this._storageManager.getSummary === 'function') {
          try {
            storageSummary = await this._storageManager.getSummary();
          } catch {
            storageSummary = sessionDiagnostics ? sessionDiagnostics.storageSummary : null;
          }
        } else if (sessionDiagnostics && sessionDiagnostics.storageSummary !== undefined) {
          storageSummary = sessionDiagnostics.storageSummary;
        }
      }

      let serverStatus = opts.serverStatus;
      if (serverStatus === undefined && sessionDiagnostics && sessionDiagnostics.serverStatus !== undefined) {
        serverStatus = sessionDiagnostics.serverStatus;
      }

      const telemetrySnap = this.getTelemetry();
      const panel = this._getGpuBootPanel();
      let panelState = null;
      if (panel && typeof panel.getState === 'function') {
        try {
          panelState = panel.getState();
        } catch {
          panelState = null;
        }
      }
      const reportInput = {
        perfSnapshot,
        storageSummary,
        serverStatus,
        extra: buildCrashReportExtraPayload({
          telemetrySnap,
          panelState,
          validationErrorCount: this._validationErrorCount,
          deduplicatedErrors: this.getDeduplicatedValidationErrors(),
          callerExtra: opts.extra,
        }),
      };

      let json;
      try {
        json = this._crashReporter.toJson(reportInput);
      } catch (serializeErr) {
        const msg = toErrorMessage(serializeErr, '');
        if (
          serializeErr instanceof TypeError &&
          /bigint|circular|converting circular/i.test(msg)
        ) {
          json = this._crashReporter.toJson(sanitizeForJson(reportInput));
        } else {
          throw serializeErr;
        }
      }
      const filename = DEFAULT_FILENAMES.CRASH_REPORT;
      const downloaded = await this._triggerDownload(filename, json, 'application/json');
      const copied = opts.copyToClipboard === true
        ? await this._triggerClipboardCopy(json)
        : false;
      const byteLength = new TextEncoder().encode(json).byteLength;
      const summary = `Exported sanitized diagnostic report (${formatBytes(byteLength)}) to ${filename}.`;

      return this._finishAction(
        action,
        true,
        summary,
        { filename, json, byteLength, downloaded, copied },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to export diagnostic report');
      return this._finishAction(
        action,
        false,
        `Failed to export diagnostic report: ${error}`,
        { error }
      );
    }
  }

  /**
   * Exports the sanitized missing-shader shopping list JSON via
   * `gpuBootPanel.exportMissingShadersJson()` and triggers a JSON download
   * (`playgta6-missing-shaders.json`) when `downloadBlob` is available.
   *
   * @param {{ copyToClipboard?: boolean }} [options]
   */
  async exportMissingShaders(options = {}) {
    const action = HUD_ACTIONS.EXPORT_MISSING_SHADERS;
    const panel = this._getGpuBootPanel();
    if (!panel || typeof panel.exportMissingShadersJson !== 'function') {
      return this._finishAction(
        action,
        false,
        'GPU boot panel unavailable; cannot export missing shaders.',
        { error: 'GPU boot panel is not configured' },
        'warn'
      );
    }

    try {
      const opts = isPlainObject(options) ? options : {};
      let json;
      this._exportingMissingShaders = true;
      try {
        json = panel.exportMissingShadersJson();
      } finally {
        this._exportingMissingShaders = false;
      }

      if (typeof json !== 'string' || json.length === 0) {
        throw new TypeError('GPU boot panel did not return a missing-shader JSON string');
      }

      let missingShaderCount = null;
      try {
        const parsed = JSON.parse(json);
        if (parsed && typeof parsed === 'object') {
          if (Number.isFinite(parsed.missingShaderCount)) {
            missingShaderCount = parsed.missingShaderCount;
          } else if (Array.isArray(parsed.missingShaders)) {
            missingShaderCount = parsed.missingShaders.length;
          }
        }
      } catch {
        // Leave missingShaderCount null if a custom mock returned non-JSON text.
      }

      const filename = DEFAULT_FILENAMES.MISSING_SHADERS;
      const downloaded = await this._triggerDownload(filename, json, 'application/json');
      const copied =
        opts.copyToClipboard === true ? await this._triggerClipboardCopy(json) : false;
      const byteLength = new TextEncoder().encode(json).byteLength;
      const countDetail =
        missingShaderCount !== null
          ? `${missingShaderCount} missing shader${missingShaderCount === 1 ? '' : 's'}, `
          : '';
      const summary = `Exported missing-shader report (${countDetail}${formatBytes(byteLength)}) to ${filename}.`;

      return this._finishAction(
        action,
        true,
        summary,
        { filename, json, byteLength, missingShaderCount, downloaded, copied },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to export missing shaders');
      return this._finishAction(action, false, `Failed to export missing shaders: ${error}`, {
        error,
      });
    }
  }

  /**
   * Forwards GPU/boot diagnostics telemetry (`bootSummary`, `missingShaders`,
   * `fallbackStats`, `frameStats`) to `gpuBootPanel.update(payload)` when present,
   * and ingests optional `bootMode`, `firstPresentSource`, split-module progress,
   * and WebGPU validation error telemetry into HudController diagnostics state.
   * Safe no-op returning `null` when `gpuBootPanel` is absent or destroyed.
   *
   * @param {{
   *   bootSummary?: object|null,
   *   missingShaders?: Array|null,
   *   fallbackStats?: object|null,
   *   frameStats?: object|null,
   *   bootMode?: string|null,
   *   firstPresentSource?: string|null,
   *   sideModuleCount?: number|null,
   *   loadedSideModules?: number|null,
   *   sideModuleProgress?: object|null,
   *   validationError?: object|string|null,
   *   validationErrors?: Array|null,
   *   validationErrorCount?: number|null,
   * }|null|undefined} payload
   * @returns {object|null}
   */
  updateGpuBootTelemetry(payload, options = {}) {
    if (this._destroyed || this._inOwnUpdateGpuBootTelemetry) {
      return null;
    }

    const opts = isPlainObject(options) ? options : {};
    const prevReentry = this._inOwnUpdateGpuBootTelemetry;
    this._inOwnUpdateGpuBootTelemetry = true;
    try {
      if (payload && typeof payload === 'object') {
        this._ingestBootTelemetryPayload(payload, opts);
      }

      const panel = this._getGpuBootPanel();
      if (!panel || typeof panel.update !== 'function') {
        return null;
      }
      if (!payload || typeof payload !== 'object') {
        try {
          return typeof panel.getState === 'function' ? panel.getState() : null;
        } catch {
          return null;
        }
      }
      try {
        const state = panel.update(payload);
        return state !== undefined ? state : null;
      } catch {
        return null;
      }
    } finally {
      this._inOwnUpdateGpuBootTelemetry = prevReentry;
    }
  }

  _ingestBootTelemetryPayload(payload, opts = {}) {
    const force = Boolean(opts && opts.force === true);
    let changed = false;
    let liveMetricsDirty = false;
    let bootStageChanged = false;

    const summary =
      payload.bootSummary && typeof payload.bootSummary === 'object' ? payload.bootSummary : null;
    if (summary && this._applyBootStage(summary)) {
      bootStageChanged = true;
      changed = true;
    } else if (payload.milestone !== undefined || payload.stage !== undefined) {
      if (
        this._applyBootStage({
          stage: payload.milestone ?? payload.stage,
          progressPct: payload.progressPct,
          readyForSplash: payload.readyForSplash,
          elapsedMs: payload.elapsedMs,
        })
      ) {
        bootStageChanged = true;
        changed = true;
      }
    }

    const rawFirstPresentSource =
      payload.firstPresentSource !== undefined
        ? payload.firstPresentSource
        : summary && summary.firstPresentSource !== undefined
          ? summary.firstPresentSource
          : null;
    const rawBootMode =
      payload.bootMode !== undefined
        ? payload.bootMode
        : summary && summary.bootMode !== undefined
          ? summary.bootMode
          : null;

    if (rawFirstPresentSource !== null || rawBootMode !== null) {
      const sourceMode =
        rawFirstPresentSource !== null ? normalizeBootMode(rawFirstPresentSource) : null;
      const requestedMode = rawBootMode !== null ? normalizeBootMode(rawBootMode) : null;
      // Smoke frames must never be mislabeled as real Wasm64 frames.
      if (sourceMode === BOOT_MODE.SMOKE || requestedMode === BOOT_MODE.SMOKE) {
        this._explicitBootMode = BOOT_MODE.SMOKE;
        changed = true;
      } else if (sourceMode === BOOT_MODE.REAL_WASM64 || requestedMode === BOOT_MODE.REAL_WASM64) {
        if (!this._isActiveSmokeSession()) {
          this._explicitBootMode = BOOT_MODE.REAL_WASM64;
          changed = true;
        }
      } else if (rawBootMode !== null && requestedMode === BOOT_MODE.IDLE) {
        this._explicitBootMode = BOOT_MODE.IDLE;
        changed = true;
      }
    }

    const rawSideProgress =
      payload.sideModuleProgress && typeof payload.sideModuleProgress === 'object'
        ? payload.sideModuleProgress
        : null;
    const hasSideFields =
      rawSideProgress !== null ||
      payload.sideModuleCount !== undefined ||
      payload.side_module_count !== undefined ||
      payload.loadedSideModules !== undefined ||
      payload.loadedSideModuleCount !== undefined ||
      Array.isArray(payload.sideModules) ||
      (summary &&
        (summary.sideModuleCount !== undefined ||
          summary.side_module_count !== undefined ||
          summary.loadedSideModules !== undefined ||
          Array.isArray(summary.sideModules)));

    if (hasSideFields) {
      const progressInput = rawSideProgress || {
        sideModuleCount:
          payload.sideModuleCount ??
          payload.side_module_count ??
          (summary ? summary.sideModuleCount ?? summary.side_module_count : undefined),
        loadedCount:
          payload.loadedSideModules ??
          payload.loadedSideModuleCount ??
          (summary ? summary.loadedSideModules ?? summary.loadedCount : undefined),
        sideModules: payload.sideModules ?? (summary ? summary.sideModules : undefined),
        loadedModules: payload.loadedSideModuleNames ?? (summary ? summary.loadedModules : undefined),
      };
      this.setSideModuleProgress(progressInput, { updateHudStatus: false, force });
      changed = false; // setSideModuleProgress already rendered.
    } else if (
      summary &&
      typeof summary.stage === 'string' &&
      POST_INIT_BOOT_STAGES.has(summary.stage.trim().toUpperCase()) &&
      !this._isActiveSmokeSession() &&
      this.getBootMode() !== BOOT_MODE.SMOKE
    ) {
      this._runtimeInitialized = true;
      if (this._sideModuleCount > 0 && this._loadedSideModuleCount < this._sideModuleCount) {
        this._loadedSideModuleCount = this._sideModuleCount;
        changed = true;
      }
    }

    if (Array.isArray(payload.validationErrors)) {
      this.setValidationErrors(payload.validationErrors, {
        totalCount: payload.validationErrorCount,
        force,
      });
      changed = false;
    } else if (payload.validationError !== undefined && payload.validationError !== null) {
      this.recordValidationError(payload.validationError, { force });
      changed = false;
    }

    if (this._applyStructuredTelemetryPayload(payload, { includeFrameStatsPresent: true })) {
      changed = true;
      liveMetricsDirty = true;
    }

    if (changed) {
      this._renderBootDiagnostics({ updateHudStatus: false, force });
    }
    if (liveMetricsDirty || bootStageChanged) {
      this._syncLiveHudReadouts({
        includeFrames: liveMetricsDirty || this._liveFramesPresented > 0,
        includeBootSummary: bootStageChanged,
        updateHudStatus: false,
      });
    }
  }

  _safeNowMs() {
    try {
      const val = this._now();
      return typeof val === 'number' && Number.isFinite(val) ? val : Date.now();
    } catch {
      return Date.now();
    }
  }

  _recordLiveFrames(frameCount, opts = {}) {
    return recordLiveFramesState(this, frameCount, opts);
  }

  _applyBootStage(input, opts = {}) {
    return applyBootStageState(this, input, opts);
  }

  _buildBootSummaryPayload(force = false) {
    if (!this._bootStage) {
      return null;
    }
    if (
      !force &&
      this._bootStage === this._lastPushedBootStage &&
      this._bootProgressPct === this._lastPushedProgressPct
    ) {
      return null;
    }
    this._lastPushedBootStage = this._bootStage;
    this._lastPushedProgressPct = this._bootProgressPct;
    const summary = {
      stage: this._bootStage,
      progressPct: this._bootProgressPct,
      readyForSplash: this._bootReadyForSplash,
    };
    if (this._bootElapsedMs !== null) {
      summary.elapsedMs = this._bootElapsedMs;
    }
    return summary;
  }

  _captureAppFramesBaseline() {
    let appFrames = 0;
    let appStage = null;
    let appValErrors = 0;
    const app = this._app;
    if (!app || typeof app !== 'object') {
      this._lastSeenAppFrames = 0;
      this._ignoredStaleAppStage = null;
      return;
    }
    try {
      if (app.bootTracer && typeof app.bootTracer.reset === 'function') {
        app.bootTracer.reset();
      }
    } catch {
      // Ignore optional bootTracer reset errors.
    }
    try {
      if (typeof app.getBootTelemetry === 'function') {
        const bt = app.getBootTelemetry();
        const p = toNonNegativeInt(bt && (bt.presentCount ?? bt.gpu?.presentCount), 0);
        if (p > appFrames) appFrames = p;
        const m = normalizeBootMilestone(bt && bt.milestone);
        if (m) appStage = m;
        const ve = toNonNegativeInt(bt && (bt.gpu?.validationErrorCount ?? bt.validationErrorCount), 0);
        if (ve > appValErrors) appValErrors = ve;
      }
    } catch {
      // Ignore optional app telemetry errors.
    }
    try {
      if (typeof app.getDiagnosticsSnapshot === 'function') {
        const snap = app.getDiagnosticsSnapshot();
        const f = toNonNegativeInt(snap && snap.framesPresented, 0);
        if (f > appFrames) appFrames = f;
        if (!appStage) {
          const m = normalizeBootMilestone(snap && snap.milestone);
          if (m) appStage = m;
        }
      }
    } catch {
      // Ignore optional diagnostics snapshot errors.
    }
    this._lastSeenAppFrames = appFrames;
    this._baselineAppValidationErrorCount = appValErrors;
    this._ignoredStaleAppStage = appStage;
  }

  _syncFromAppSources() {
    const app = this._app;
    if (!app || typeof app !== 'object') {
      return { bootStageChanged: false, telemetryChanged: false };
    }
    let bootStageChanged = false;
    let telemetryChanged = false;

    try {
      if (app.bootTracer && typeof app.bootTracer.getSummary === 'function') {
        const summary = app.bootTracer.getSummary();
        if (summary && typeof summary === 'object') {
          const tracerStage = normalizeBootMilestone(summary.stage);
          if (!tracerStage) {
            this._ignoredStaleAppStage = null;
          } else if (tracerStage !== this._ignoredStaleAppStage) {
            this._ignoredStaleAppStage = null;
            if (this._applyBootStage(summary)) {
              bootStageChanged = true;
            }
          }
        }
      }
    } catch {
      // Ignore optional bootTracer errors.
    }

    let appFrames = null;
    let appGpu = null;
    let appMilestone = null;

    try {
      if (typeof app.getBootTelemetry === 'function') {
        const bt = app.getBootTelemetry();
        if (bt && typeof bt === 'object') {
          if (bt.milestone) {
            appMilestone = bt.milestone;
          }
          const present = toNonNegativeInt(bt.presentCount ?? bt.gpu?.presentCount, null);
          if (present !== null) {
            appFrames = present;
          }
          appGpu = bt.gpu && typeof bt.gpu === 'object' ? bt.gpu : bt;
        }
      }
    } catch {
      // Ignore optional getBootTelemetry errors.
    }

    try {
      if (typeof app.getDiagnosticsSnapshot === 'function') {
        const snap = app.getDiagnosticsSnapshot();
        if (snap && typeof snap === 'object') {
          if (!appMilestone && snap.milestone) {
            appMilestone = snap.milestone;
          }
          const f = toNonNegativeInt(snap.framesPresented, null);
          if (f !== null && (appFrames === null || f > appFrames)) {
            appFrames = f;
          }
        }
      }
    } catch {
      // Ignore optional getDiagnosticsSnapshot errors.
    }

    const normalizedAppMilestone = normalizeBootMilestone(appMilestone);
    if (!normalizedAppMilestone) {
      this._ignoredStaleAppStage = null;
    } else if (normalizedAppMilestone !== this._ignoredStaleAppStage) {
      this._ignoredStaleAppStage = null;
      if (this._applyBootStage(normalizedAppMilestone)) {
        bootStageChanged = true;
      }
    }

    if (appFrames !== null) {
      if (appFrames < this._lastSeenAppFrames) {
        this._lastSeenAppFrames = appFrames;
      }
      if (appFrames > this._lastSeenAppFrames) {
        this._lastSeenAppFrames = appFrames;
        const { framesChanged, fpsChanged } = this._recordLiveFrames(appFrames);
        if (framesChanged || fpsChanged) {
          telemetryChanged = true;
        }
        if (appGpu && typeof appGpu === 'object') {
          const rp = toNonNegativeInt(safeGet(appGpu, 'realPackDrawCount'), null);
          const fb = toNonNegativeInt(safeGet(appGpu, 'fallbackDrawCount'), null);
          const ve = toNonNegativeInt(safeGet(appGpu, 'validationErrorCount'), null);
          if (rp !== null && rp !== this._gpuTelemetry.realPackDrawCount) {
            this._gpuTelemetry.realPackDrawCount = rp;
            this._hasGpuTelemetry = true;
            telemetryChanged = true;
          }
          if (fb !== null && fb !== this._gpuTelemetry.fallbackDrawCount) {
            this._gpuTelemetry.fallbackDrawCount = fb;
            this._hasGpuTelemetry = true;
            telemetryChanged = true;
          }
          if (ve !== null) {
            if (ve < this._baselineAppValidationErrorCount) {
              this._baselineAppValidationErrorCount = ve;
            }
            const effectiveVe = Math.max(0, ve - this._baselineAppValidationErrorCount);
            if (effectiveVe > this._validationErrorCount) {
              this._gpuTelemetry.validationErrorCount = effectiveVe;
              this._validationErrorCount = effectiveVe;
              telemetryChanged = true;
            }
          }
          if (isPlainObject(safeGet(appGpu, 'gpuMemory'))) {
            if (this._applyMemoryTelemetry(safeGet(appGpu, 'gpuMemory'), appGpu)) {
              telemetryChanged = true;
            }
          }
          if (isPlainObject(safeGet(appGpu, 'shaderPackStats'))) {
            if (this._applyGpuTelemetry(safeGet(appGpu, 'shaderPackStats'), appGpu)) {
              telemetryChanged = true;
            }
          }
          if (isPlainObject(safeGet(appGpu, 'swapchainStats'))) {
            if (this._applyGpuTelemetry(safeGet(appGpu, 'swapchainStats'), appGpu)) {
              telemetryChanged = true;
            }
          }
          const appLowFps = toNonNegativeFiniteNumber(
            pickFirstDefined(appGpu, ['onePercentLowFps', 'one_percent_low_fps']),
            null
          );
          if (appLowFps !== null && appLowFps !== this._gpuTelemetry.onePercentLowFps) {
            this._gpuTelemetry.onePercentLowFps = appLowFps;
            this._hasGpuTelemetry = true;
            telemetryChanged = true;
          }
          const appP99 = toNonNegativeFiniteNumber(
            pickFirstDefined(appGpu, ['p99FrameMs', 'p99_frame_ms']),
            null
          );
          if (appP99 !== null && appP99 !== this._gpuTelemetry.p99FrameMs) {
            this._gpuTelemetry.p99FrameMs = appP99;
            this._hasGpuTelemetry = true;
            telemetryChanged = true;
          }
          const appZeroCopy = toNonNegativeInt(
            pickFirstDefined(appGpu, [
              'zeroCopyUploads',
              'zero_copy_uploads',
              'binkZeroCopyUploads',
              'zeroCopyFramesForwarded',
            ]),
            null
          );
          if (appZeroCopy !== null && appZeroCopy !== this._gpuTelemetry.zeroCopyUploads) {
            this._gpuTelemetry.zeroCopyUploads = appZeroCopy;
            this._hasGpuTelemetry = true;
            telemetryChanged = true;
          }
        }
      }
    }

    return { bootStageChanged, telemetryChanged };
  }

  _buildConciseHudStatus() {
    return formatConciseHudStatus({
      gpuTelemetry: this._gpuTelemetry,
      validation: this.getValidationSummary(),
      bootMode: this.getBootMode(),
      bootStage: this._bootStage,
      lastExternalHudStatus: this._lastExternalHudStatus,
    });
  }

  _syncLiveHudReadouts(opts = {}) {
    if (this._destroyed) {
      return;
    }
    let payload = null;
    if (opts.includeFrames !== false && (this._liveFramesPresented > 0 || opts.forceFrames === true)) {
      payload = {
        framesPresented: this._liveFramesPresented,
        fps: this._liveFps,
      };
    }
    const bootSummary = this._buildBootSummaryPayload(opts.forceBootSummary === true);
    if (bootSummary) {
      if (!payload) payload = {};
      payload.bootSummary = bootSummary;
    }
    if (payload !== null) {
      this._pushHudMetrics(payload);
    }

    if (opts.updateHudStatus === undefined) {
      const concise = this._buildConciseHudStatus();
      if (concise && concise.text !== this._lastConciseHudStatus) {
        this._lastConciseHudStatus = concise.text;
        this._setHudStatus(concise.text, concise.level);
      }
    }
  }

  _observeExternalHudStatus(text, _level) {
    if (typeof text !== 'string') {
      return;
    }
    this._lastExternalHudStatus = text;
    let bootStageChanged = false;
    const parsed = extractBootMilestoneFromText(text);
    if (parsed && this._applyBootStage(parsed)) {
      bootStageChanged = true;
    }
    const appSync = this._syncFromAppSources();
    if (appSync.bootStageChanged) {
      bootStageChanged = true;
    }
    if (bootStageChanged || appSync.telemetryChanged) {
      this._renderBootDiagnostics({ updateHudStatus: false });
      const bootSummary = this._buildBootSummaryPayload(false);
      if (bootSummary || appSync.telemetryChanged) {
        let metricsPatch = null;
        if (bootSummary) {
          metricsPatch = { bootSummary };
        }
        if (appSync.telemetryChanged && this._liveFramesPresented > 0) {
          if (!metricsPatch) metricsPatch = {};
          metricsPatch.framesPresented = this._liveFramesPresented;
          metricsPatch.fps = this._liveFps;
        }
        if (metricsPatch !== null) {
          this._pushHudMetrics(metricsPatch);
        }
      }
    }
  }

  _interceptExternalHudMetrics(metrics, opts = {}) {
    if (!isPlainObject(metrics)) {
      return metrics;
    }
    const force = Boolean(opts && opts.force === true);
    let diagChanged = false;

    const appSync = this._syncFromAppSources();
    if (appSync.bootStageChanged || appSync.telemetryChanged) {
      diagChanged = true;
    }

    const incomingBootSummary = safeGet(metrics, 'bootSummary');
    if (isPlainObject(incomingBootSummary)) {
      if (this._applyBootStage(incomingBootSummary)) {
        diagChanged = true;
      }
    } else if (safeGet(metrics, 'milestone') !== undefined || safeGet(metrics, 'stage') !== undefined) {
      if (
        this._applyBootStage({
          stage: safeGet(metrics, 'milestone') ?? safeGet(metrics, 'stage'),
          progressPct: safeGet(metrics, 'progressPct'),
          readyForSplash: safeGet(metrics, 'readyForSplash'),
          elapsedMs: safeGet(metrics, 'elapsedMs'),
        })
      ) {
        diagChanged = true;
      }
    }

    const frameStats = safeGet(metrics, 'frameStats');
    const gpuStats = safeGet(metrics, 'gpuStats');
    const incomingFramesRaw = pickFirstDefined(metrics, [
      'framesPresented',
      'frames_presented',
      'presentCount',
      'present_count',
      'totalFrames',
    ]);
    const nestedFramesRaw =
      incomingFramesRaw !== undefined
        ? incomingFramesRaw
        : isPlainObject(frameStats)
          ? pickFirstDefined(frameStats, ['framesPresented', 'presentCount', 'totalFrames'])
          : isPlainObject(gpuStats)
            ? pickFirstDefined(gpuStats, ['presentCount', 'framesPresented'])
            : undefined;
    const incomingFrames = toNonNegativeInt(nestedFramesRaw, null);
    const incomingFps = toNonNegativeFiniteNumber(safeGet(metrics, 'fps'), null);
    const incomingTs = toNonNegativeFiniteNumber(
      safeGet(metrics, 'timestampMs') ?? safeGet(metrics, 'timestamp'),
      null
    );

    if (
      this._applyStructuredTelemetryPayload(metrics, { includeFrameStatsPresent: true })
    ) {
      diagChanged = true;
    }

    if (incomingFrames !== null || (incomingFps !== null && incomingFps > 0)) {
      const { framesChanged, fpsChanged } = this._recordLiveFrames(incomingFrames, {
        fps: incomingFps,
        timestampMs: incomingTs,
      });
      if (framesChanged || fpsChanged) {
        diagChanged = true;
      }
    }

    if (diagChanged) {
      this._renderBootDiagnostics({ updateHudStatus: false, force });
    }

    return patchExternalHudMetrics(this, metrics, incomingFrames, (f) =>
      this._buildBootSummaryPayload(f)
    );
  }

  _applyGpuTelemetry(input, outer = null) {
    return applyGpuTelemetryState(this, input, outer);
  }

  _applyAudioTelemetry(input, outer = null) {
    return applyAudioTelemetryState(this, input, outer);
  }

  _applyPthreadTelemetry(input, outer = null) {
    return applyPthreadTelemetryState(this, input, outer);
  }

  _applyFrameBudgetTelemetry(input, outer = null) {
    return applyFrameBudgetTelemetryState(this, input, outer);
  }

  _applyMemoryTelemetry(input, outer = null) {
    return applyMemoryTelemetryState(this, input, outer);
  }

  _applyIoTelemetry(input, outer = null, opts = {}) {
    return applyIoTelemetryState(this, input, outer, opts);
  }

  _applyOpfsTelemetry(input, outer = null) {
    return applyOpfsTelemetryState(this, input, outer);
  }

  _applyStructuredTelemetryPayload(payload, opts = {}) {
    return applyStructuredTelemetryState(this, payload, opts);
  }

  /**
   * Returns the current sanitized WebGPU adapter label (`'nvidia / turing'`, etc.) or `null`.
   *
   * @returns {string|null}
   */
  getGpuAdapter() {
    return this._gpuTelemetry.gpuAdapter;
  }

  /**
   * Updates the active WebGPU adapter label (sanitized lowercase vendor/arch, max 96 chars,
   * no host paths or secrets) and re-renders HUD diagnostics.
   *
   * @param {string|object|null|undefined} label
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   * @returns {string|null} Sanitized adapter label or `null`.
   */
  setGpuAdapter(label, options = {}) {
    if (this._destroyed) {
      return this._gpuTelemetry.gpuAdapter;
    }
    const opts = isPlainObject(options) ? options : {};
    let sanitized;
    if (typeof label === 'string' && label === this._lastRawGpuAdapter) {
      sanitized = this._gpuTelemetry.gpuAdapter;
    } else {
      sanitized = sanitizeGpuAdapterLabel(label);
      this._gpuTelemetry.gpuAdapter = sanitized;
      this._lastRawGpuAdapter = typeof label === 'string' ? label : undefined;
    }
    if (sanitized !== null) {
      this._hasGpuTelemetry = true;
    }
    this._gpuTelemetry.updatedAtMs = this._safeNowMs();
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
    return sanitized;
  }

  /**
   * Updates honest GPU worker telemetry (`gpu-stats` / W83) keeping real-pack draws
   * strictly separate from fallback draws, sanitizing all counters to non-negative integers.
   *
   * @param {object|null|undefined} stats
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  updateGpuStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().gpu;
    }
    const opts = isPlainObject(options) ? options : {};
    let gpuChanged = this._applyGpuTelemetry(stats);
    if (isPlainObject(stats)) {
      const fbNested =
        (isPlainObject(safeGet(stats, 'frameBudget')) && safeGet(stats, 'frameBudget')) ||
        (isPlainObject(safeGet(stats, 'frame_budget')) && safeGet(stats, 'frame_budget')) ||
        null;
      if (fbNested) {
        if (this._applyFrameBudgetTelemetry(fbNested, stats)) {
          gpuChanged = true;
        }
      } else if (hasAnyDefinedKey(stats, FRAME_BUDGET_TELEMETRY_FIELD_KEYS)) {
        if (this._applyFrameBudgetTelemetry(stats)) {
          gpuChanged = true;
        }
      }

      const memNested =
        (isPlainObject(safeGet(stats, 'memory')) && safeGet(stats, 'memory')) ||
        (isPlainObject(safeGet(stats, 'memoryStats')) && safeGet(stats, 'memoryStats')) ||
        null;
      if (memNested) {
        if (this._applyMemoryTelemetry(memNested, stats)) {
          gpuChanged = true;
        }
      } else if (hasAnyDefinedKey(stats, MEMORY_TELEMETRY_FIELD_KEYS)) {
        if (this._applyMemoryTelemetry(stats)) {
          gpuChanged = true;
        }
      }

      const ioNested =
        (isPlainObject(safeGet(stats, 'io')) && safeGet(stats, 'io')) ||
        (isPlainObject(safeGet(stats, 'ioStats')) && safeGet(stats, 'ioStats')) ||
        null;
      if (ioNested) {
        if (this._applyIoTelemetry(ioNested, stats, { allowLanesAlias: true })) {
          gpuChanged = true;
        }
      } else if (hasAnyDefinedKey(stats, IO_TELEMETRY_FIELD_KEYS)) {
        if (this._applyIoTelemetry(stats)) {
          gpuChanged = true;
        }
      }
    }
    const appSync = this._syncFromAppSources();
    if (gpuChanged || appSync.bootStageChanged || appSync.telemetryChanged) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
        skipStatusReturn: true,
      });
      this._syncLiveHudReadouts({
        includeFrames: true,
        updateHudStatus: opts.updateHudStatus,
      });
    }
    return this.getTelemetry().gpu;
  }

  /**
   * Updates 30 FPS frame-budget diagnostics (`fps30ComplianceRate` clamped `[0, 1]`,
   * `dominantBottleneck` allowlisted) and re-renders the Diagnostics panel.
   *
   * @param {{ fps30ComplianceRate?: number|null, dominantBottleneck?: string|null }|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  setFrameBudgetStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().frameBudget;
    }
    const opts = isPlainObject(options) ? options : {};
    let changed = false;
    if (stats === null) {
      this._frameBudgetTelemetry = createInitialFrameBudgetTelemetry();
      this._hasFrameBudgetTelemetry = false;
      this._frameBudgetTelemetry.updatedAtMs = this._safeNowMs();
      changed = true;
    } else if (isPlainObject(stats)) {
      changed = this._applyFrameBudgetTelemetry(stats);
    }
    if (changed || opts.force === true) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
    }
    return this.getTelemetry().frameBudget;
  }

  /**
   * Updates JS heap memory diagnostics (`jsHeapUsedMb`, `jsHeapTotalMb`, non-negative
   * finite MB) and re-renders the Diagnostics panel.
   *
   * @param {{ jsHeapUsedMb?: number|null, jsHeapTotalMb?: number|null }|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  setMemoryStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().memory;
    }
    const opts = isPlainObject(options) ? options : {};
    let changed = false;
    if (stats === null) {
      this._memoryTelemetry = createInitialMemoryTelemetry();
      this._hasMemoryTelemetry = false;
      this._memoryTelemetry.updatedAtMs = this._safeNowMs();
      changed = true;
    } else if (isPlainObject(stats)) {
      changed = this._applyMemoryTelemetry(stats);
    }
    if (changed || opts.force === true) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
    }
    return this.getTelemetry().memory;
  }

  /**
   * Updates HTTPFS I/O mailbox lane count (`lanes` sanitized to a positive integer
   * or `null`) and re-renders the Diagnostics panel.
   *
   * @param {number|object|null|undefined} lanes
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  setIoMailboxLanes(lanes, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().io;
    }
    const opts = isPlainObject(options) ? options : {};
    if (isPlainObject(lanes)) {
      const applied = this._applyIoTelemetry(lanes, null, { allowLanesAlias: true });
      if (!applied) {
        this._ioTelemetry = createInitialIoTelemetry();
        this._hasIoTelemetry = false;
        this._ioTelemetry.updatedAtMs = this._safeNowMs();
      }
    } else {
      const sanitized = sanitizeMailboxLanes(lanes);
      this._ioTelemetry.mailboxLanes = sanitized;
      if (sanitized === null) {
        this._ioTelemetry.activeMailboxLanes = null;
        this._ioTelemetry.peakMailboxLanes = null;
        this._ioTelemetry.rangeCacheHitRatePct = null;
      }
      this._hasIoTelemetry = sanitized !== null;
      this._ioTelemetry.updatedAtMs = this._safeNowMs();
    }
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
    return this.getTelemetry().io;
  }

  /**
   * Updates sanitized OPFS warm-boot hit-rate telemetry (`opfsHits`, `opfsMisses`,
   * `opfsWrites`, `opfsInvalidations`, `bytesFromOpfs`, `bytesFromNetwork`, `opfsHitRatePct`)
   * and re-renders Diagnostics when visible. Passing `null` resets OPFS telemetry cleanly.
   *
   * @param {object|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  setOpfsWarmBootStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().opfs;
    }
    const opts = isPlainObject(options) ? options : {};
    let changed = false;
    if (stats === null) {
      this._opfsTelemetry = createInitialOpfsTelemetry();
      this._explicitOpfsHitRatePct = null;
      this._hasOpfsTelemetry = false;
      this._opfsTelemetry.updatedAtMs = this._safeNowMs();
      changed = true;
    } else if (isPlainObject(stats)) {
      changed = this._applyOpfsTelemetry(stats);
    }
    if (changed || opts.force === true) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
    }
    return this.getTelemetry().opfs;
  }

  /** Alias for `setOpfsWarmBootStats()`. */
  updateOpfsStats(stats, options = {}) {
    return this.setOpfsWarmBootStats(stats, options);
  }

  /**
   * Ingests performance & frame-budget telemetry (30 FPS compliance rate, dominant
   * bottleneck, JS heap MB, HTTPFS mailbox lanes, plus 1%-low FPS / p99 frame time /
   * FPS) without bloating the compact primary HUD card.
   *
   * @param {object|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  updatePerfStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry();
    }
    const opts = isPlainObject(options) ? options : {};
    let changed = false;
    if (isPlainObject(stats)) {
      if (this._applyStructuredTelemetryPayload(stats, { includeFrameStatsPresent: true })) {
        changed = true;
      }
      const explicitFps = toNonNegativeFiniteNumber(safeGet(stats, 'fps'), null);
      if (explicitFps !== null && explicitFps > 0) {
        const { fpsChanged } = this._recordLiveFrames(null, { fps: explicitFps });
        if (fpsChanged) {
          changed = true;
        }
      }
    }
    if (changed || opts.force === true) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
      if (this._liveFramesPresented > 0) {
        this._syncLiveHudReadouts({
          includeFrames: true,
          updateHudStatus: opts.updateHudStatus,
        });
      }
    }
    return this.getTelemetry();
  }

  /**
   * Handles `splash-frame-presented` notifications from `app_bootstrap.js` / `wgpu_worker`,
   * updating live Frames, rolling FPS, and advancing the boot milestone to `FIRST_PRESENT`.
   *
   * @param {object|null|undefined} event
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  onSplashFramePresented(event, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().gpu;
    }
    if (!isPlainObject(event)) {
      return this.getTelemetry().gpu;
    }
    if (safeGet(event, 'ok') === false) {
      return this.getTelemetry().gpu;
    }
    const opts = isPlainObject(options) ? options : {};
    applySplashFramePresentedState(this, event);
    this._syncFromAppSources();
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
      skipStatusReturn: true,
    });
    this._syncLiveHudReadouts({
      includeFrames: true,
      updateHudStatus: opts.updateHudStatus,
    });
    return this.getTelemetry().gpu;
  }

  recordSplashFramePresented(event, options = {}) {
    return this.onSplashFramePresented(event, options);
  }

  handleSplashFramePresented(event, options = {}) {
    return this.onSplashFramePresented(event, options);
  }

  /**
   * Records a presented frame count (or increments by 1 when omitted) and updates
   * live Frames, rolling FPS, and optional `FIRST_PRESENT` milestone readouts.
   *
   * @param {number|object|null|undefined} [input]
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  recordFramePresented(input, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().gpu;
    }
    if (typeof input === 'number' || typeof input === 'bigint') {
      const count = toNonNegativeInt(input, null);
      return this.onSplashFramePresented(
        {
          ok: true,
          framesPresented: count !== null ? count : this._liveFramesPresented + 1,
          firstPresent: count === null ? true : count >= 1,
        },
        options
      );
    }
    if (isPlainObject(input)) {
      return this.onSplashFramePresented(input, options);
    }
    return this.onSplashFramePresented(
      {
        ok: true,
        framesPresented: this._liveFramesPresented + 1,
        firstPresent: true,
      },
      options
    );
  }

  /**
   * Processes a HUD metrics update (e.g. from `PerfMonitor` or runtime telemetry),
   * protecting live `Frames` and rolling `FPS` from being overwritten back to `0`
   * by `PerfMonitor` ticks while `wgpu_worker` presents frames.
   *
   * @param {object|null|undefined} metrics
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  updateMetrics(metrics, options = {}) {
    if (this._destroyed || !isPlainObject(metrics)) {
      return this.getTelemetry();
    }
    const opts = isPlainObject(options) ? options : {};
    const patched = this._interceptExternalHudMetrics(metrics, opts);
    if (opts.updateHudStatus === true) {
      this._renderBootDiagnostics({ updateHudStatus: true, force: opts.force === true });
    }
    this._pushHudMetrics(patched);
    return this.getTelemetry();
  }

  /**
   * Updates honest Audio worker telemetry (`audio-stats` / W84) with normalized
   * `outputState` (`'active' | 'suspended' | 'headless-drain'`) and sanitized counters.
   *
   * @param {object|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  updateAudioStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().audio;
    }
    const opts = isPlainObject(options) ? options : {};
    if (this._applyAudioTelemetry(stats)) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
    }
    return this.getTelemetry().audio;
  }

  /**
   * Updates honest Pthread / Wasm Loader telemetry (W86 / R37) including active/peak
   * thread counts, load queue depth, and normalized indirect dispatch mode.
   *
   * @param {object|null|undefined} stats
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  updatePthreadStats(stats, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry().pthread;
    }
    const opts = isPlainObject(options) ? options : {};
    if (this._applyPthreadTelemetry(stats)) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
      });
    }
    return this.getTelemetry().pthread;
  }

  /**
   * Ingests a unified telemetry update or worker stats message (`gpu-stats`,
   * `audio-stats`, `pthread-stats`, or a combined `{ gpu, audio, pthread }` object).
   *
   * @param {object|null|undefined} payload
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  updateTelemetry(payload, options = {}) {
    if (this._destroyed) {
      return this.getTelemetry();
    }
    const opts = isPlainObject(options) ? options : {};
    let bootStageChanged = false;
    if (isPlainObject(payload)) {
      const summary = safeGet(payload, 'bootSummary');
      if (isPlainObject(summary) && this._applyBootStage(summary)) {
        bootStageChanged = true;
      } else if (safeGet(payload, 'milestone') !== undefined || safeGet(payload, 'stage') !== undefined) {
        if (
          this._applyBootStage({
            stage: safeGet(payload, 'milestone') ?? safeGet(payload, 'stage'),
            progressPct: safeGet(payload, 'progressPct'),
            readyForSplash: safeGet(payload, 'readyForSplash'),
            elapsedMs: safeGet(payload, 'elapsedMs'),
          })
        ) {
          bootStageChanged = true;
        }
      }
    }
    const structuredChanged = this._applyStructuredTelemetryPayload(payload, {
      includeFrameStatsPresent: true,
    });
    const appSync = this._syncFromAppSources();
    if (structuredChanged || bootStageChanged || appSync.bootStageChanged || appSync.telemetryChanged) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: opts.force === true,
        skipStatusReturn: true,
      });
      this._syncLiveHudReadouts({
        includeFrames: this._liveFramesPresented > 0,
        updateHudStatus: opts.updateHudStatus,
      });
    } else if (opts.force === true) {
      this._renderBootDiagnostics({
        updateHudStatus: opts.updateHudStatus === true,
        force: true,
      });
    }
    return this.getTelemetry();
  }

  /**
   * Resets tracked GPU, Audio, and Pthread telemetry back to clean initial defaults.
   *
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  resetTelemetry(options = {}) {
    if (this._destroyed) {
      return this.getTelemetry();
    }
    const opts = isPlainObject(options) ? options : {};
    this._gpuTelemetry = createInitialGpuTelemetry();
    this._lastRawGpuAdapter = undefined;
    this._validationErrors = [];
    this._validationErrorCount = 0;
    this._validationErrorSeq = 0;
    this._audioTelemetry = createInitialAudioTelemetry();
    this._pthreadTelemetry = createInitialPthreadTelemetry();
    this._frameBudgetTelemetry = createInitialFrameBudgetTelemetry();
    this._memoryTelemetry = createInitialMemoryTelemetry();
    this._ioTelemetry = createInitialIoTelemetry();
    this._opfsTelemetry = createInitialOpfsTelemetry();
    this._explicitOpfsHitRatePct = null;
    this._hasGpuTelemetry = false;
    this._hasAudioTelemetry = false;
    this._hasGuestAudioTelemetry = false;
    this._hasPthreadTelemetry = false;
    this._hasFrameBudgetTelemetry = false;
    this._hasMemoryTelemetry = false;
    this._hasIoTelemetry = false;
    this._hasOpfsTelemetry = false;
    this._liveFramesPresented = 0;
    this._liveFps = 0;
    this._fpsSamples = [];
    this._lastConciseHudStatus = null;
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force !== false,
    });
    return this.getTelemetry();
  }

  /**
   * Returns a defensive snapshot of sanitized GPU, Audio, and Pthread telemetry.
   */
  getTelemetry() {
    return buildTelemetrySnapshot(this);
  }

  // --- Boot Mode, Split-Module Progress & Live WebGPU Validation Errors (W69) ---

  _isActiveSmokeSession() {
    const state = this._getSessionState();
    if (state === SESSION_STATE.RUNNING_SMOKE) {
      return true;
    }
    const mode = this._getSessionMode();
    if (mode === 'smoke') {
      return true;
    }
    return Boolean(this._smokeDemoRunner && this._smokeDemoRunner.running);
  }

  _isActiveWasmSession() {
    const state = this._getSessionState();
    if (state === SESSION_STATE.RUNNING_WASM) {
      return true;
    }
    return this._getSessionMode() === 'wasm';
  }

  /**
   * Returns the canonical active boot mode: `'real-wasm64'`, `'smoke'`, or `'idle'`.
   * Guarantees that an active smoke-demo session is NEVER reported as `'real-wasm64'`.
   *
   * @returns {'real-wasm64'|'smoke'|'idle'}
   */
  getBootMode() {
    if (this._isActiveSmokeSession()) {
      return BOOT_MODE.SMOKE;
    }
    if (this._explicitBootMode !== null) {
      return this._explicitBootMode;
    }
    if (this._isActiveWasmSession()) {
      return BOOT_MODE.REAL_WASM64;
    }
    try {
      const orchestrator = this._app && this._app.bootOrchestrator;
      if (orchestrator && typeof orchestrator.getState === 'function') {
        const orchState = orchestrator.getState();
        if (orchState && typeof orchState.bootMode === 'string') {
          return normalizeBootMode(orchState.bootMode);
        }
      }
    } catch {
      // Ignore optional orchestrator errors.
    }
    return BOOT_MODE.IDLE;
  }

  /**
   * Explicitly updates the tracked boot mode (`'real-wasm64'`, `'smoke'`, or `'idle'`)
   * and re-renders badge/status elements. If an active smoke-demo session is running
   * or `options.firstPresentSource` indicates smoke frames, the mode stays `'smoke'`
   * so smoke-demo frames are never mislabeled as real recompiled game frames.
   *
   * @param {string} mode
   * @param {{
   *   firstPresentSource?: string|null,
   *   isSmoke?: boolean,
   *   sideModuleCount?: number,
   *   loadedSideModules?: number,
   *   loadedModules?: Array<string>,
   *   updateHudStatus?: boolean,
   * }} [options]
   */
  setBootMode(mode, options = {}) {
    if (this._destroyed) {
      return this.getBootStatus();
    }
    const opts = isPlainObject(options) ? options : {};
    let normalized = normalizeBootMode(mode);

    const sourceMode =
      opts.firstPresentSource !== undefined && opts.firstPresentSource !== null
        ? normalizeBootMode(opts.firstPresentSource)
        : null;

    if (this._isActiveSmokeSession()) {
      // Active smoke sessions must never be mislabeled as real Wasm64.
      // Leave _explicitBootMode untouched when a live session/runner owns lifecycle
      // so stopping the smoke session transitions cleanly back to idle.
      if (!this._sessionController && !this._smokeDemoRunner) {
        this._explicitBootMode = BOOT_MODE.SMOKE;
      }
    } else if (opts.isSmoke === true || sourceMode === BOOT_MODE.SMOKE) {
      this._explicitBootMode = BOOT_MODE.SMOKE;
    } else {
      this._explicitBootMode = normalized;
    }

    if (
      opts.sideModuleCount !== undefined ||
      opts.loadedSideModules !== undefined ||
      Array.isArray(opts.loadedModules)
    ) {
      this._applySideModuleProgress({
        sideModuleCount: opts.sideModuleCount,
        loadedCount: opts.loadedSideModules,
        loadedModules: opts.loadedModules,
      });
    }

    return this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus !== false,
      force: opts.force === true,
    });
  }

  _applySideModuleProgress(progress) {
    return applySideModuleProgressState(this, progress);
  }

  /**
   * Alias for `setSideModuleProgress()` matching app_bootstrap preflight hooks.
   */
  setSideModules(progress, options = {}) {
    return this.setSideModuleProgress(progress, options);
  }

  /**
   * Updates split-module (`guest_part_*.wasm`) progress counts/names and re-renders boot status.
   *
   * @param {{
   *   sideModuleCount?: number,
   *   side_module_count?: number,
   *   total?: number,
   *   totalCount?: number,
   *   loadedCount?: number,
   *   loadedSideModules?: number,
   *   loaded?: number,
   *   sideModules?: Array<string|object>,
   *   loadedModules?: Array<string|object>,
   *   currentModule?: string|null,
   * }} progress
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  setSideModuleProgress(progress, options = {}) {
    if (this._destroyed) {
      return this.getSideModuleProgress();
    }
    const opts = isPlainObject(options) ? options : {};
    this._applySideModuleProgress(progress);
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
    return this.getSideModuleProgress();
  }

  /**
   * Records a single split side module (e.g. `guest_part_0.wasm`) as loaded,
   * sanitizing any host path or query string to its safe basename and deduplicating names.
   *
   * @param {string} moduleName
   * @param {{ sideModuleCount?: number, capToTotal?: boolean, updateHudStatus?: boolean }} [options]
   */
  recordSideModuleLoaded(moduleName, options = {}) {
    if (this._destroyed) {
      return this.getSideModuleProgress();
    }
    const opts = isPlainObject(options) ? options : {};
    if (opts.sideModuleCount !== undefined) {
      this._sideModuleCount = Math.max(
        this._sideModuleCount,
        toNonNegativeInt(opts.sideModuleCount, 0)
      );
      if (this._sideModuleCount > 0) {
        this._sideModuleTotalKnown = true;
      }
    }

    const safeName = sanitizeSideModuleName(moduleName);
    if (safeName) {
      const safeLower = safeName.toLowerCase();
      const alreadyLoaded = this._loadedSideModuleNames.some(
        (existing) => existing.toLowerCase() === safeLower
      );
      if (!alreadyLoaded) {
        if (this._loadedSideModuleNames.length < MAX_SIDE_MODULE_NAMES) {
          this._loadedSideModuleNames.push(safeName);
        }
        this._loadedSideModuleCount = Math.max(
          this._loadedSideModuleCount + 1,
          this._loadedSideModuleNames.length
        );
      }
      this._currentSideModule = safeName;
    } else if (moduleName !== undefined && moduleName !== null) {
      this._loadedSideModuleCount += 1;
    }

    if (opts.capToTotal === true && this._sideModuleCount > 0) {
      if (this._loadedSideModuleCount > this._sideModuleCount) {
        this._loadedSideModuleCount = this._sideModuleCount;
      }
    } else if (this._loadedSideModuleCount > this._sideModuleCount) {
      this._sideModuleCount = this._loadedSideModuleCount;
    }

    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
    return this.getSideModuleProgress();
  }

  /**
   * Ingests a progress log label (e.g. `Split-module Wasm64 layout detected (5 side modules).`,
   * `Loading Wasm side module (guest_part_0.wasm)...`, or
   * `[wasm] playgta6web Wasm64 runtime initialized (ABI v1)`) and updates split-module
   * progress state and bound HUD display elements accordingly.
   *
   * @param {unknown} label
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  ingestProgressLog(label, options = {}) {
    if (this._destroyed) {
      return null;
    }
    const opts = isPlainObject(options) ? options : {};
    const updateHudStatus = opts.updateHudStatus === true;

    const milestoneInfo = extractBootMilestoneFromText(label);
    let milestoneChanged = false;
    if (milestoneInfo && this._applyBootStage(milestoneInfo)) {
      milestoneChanged = true;
    }

    const parsed = parseSideModuleProgressLabel(label);
    if (!parsed) {
      if (milestoneChanged) {
        this._renderBootDiagnostics({ updateHudStatus });
        this._syncLiveHudReadouts({
          includeFrames: false,
          updateHudStatus: false,
        });
      }
      return null;
    }

    if (parsed.kind === 'runtime_starting') {
      if (this._runtimeInitialized) {
        this._runtimeInitialized = false;
        this._loadedSideModuleCount = 0;
        this._loadedSideModuleNames = [];
        this._currentSideModule = null;
        if (this._sideModuleCount > 0) {
          this._renderBootDiagnostics({ updateHudStatus });
        }
      }
      return {
        handled: true,
        kind: parsed.kind,
        progress: this.getSideModuleProgress(),
      };
    }

    if (parsed.kind === 'layout') {
      if (this._runtimeInitialized) {
        this._runtimeInitialized = false;
        this._loadedSideModuleCount = 0;
        this._loadedSideModuleNames = [];
        this._currentSideModule = null;
        this._sideModuleCount = parsed.sideModuleCount;
        this._sideModuleTotalKnown = parsed.sideModuleCount > 0;
      } else if (parsed.sideModuleCount > 0) {
        this._sideModuleTotalKnown = true;
        this._sideModuleCount = Math.max(this._sideModuleCount, parsed.sideModuleCount);
      } else if (this._loadedSideModuleCount === 0) {
        this._sideModuleTotalKnown = false;
        this._sideModuleCount = 0;
      }
      this._renderBootDiagnostics({ updateHudStatus });
      return {
        handled: true,
        kind: parsed.kind,
        sideModuleCount: parsed.sideModuleCount,
        progress: this.getSideModuleProgress(),
      };
    }

    if (parsed.kind === 'module') {
      const progress = this.recordSideModuleLoaded(parsed.moduleName, {
        updateHudStatus,
        capToTotal: this._sideModuleTotalKnown,
      });
      return {
        handled: true,
        kind: parsed.kind,
        moduleName: parsed.moduleName,
        progress,
      };
    }

    if (parsed.kind === 'runtime_initialized') {
      if (this._isActiveSmokeSession() || this.getBootMode() === BOOT_MODE.SMOKE) {
        return null;
      }
      this._runtimeInitialized = true;
      let rendered = false;
      if (this._sideModuleCount > 0 && this._loadedSideModuleCount < this._sideModuleCount) {
        this._loadedSideModuleCount = this._sideModuleCount;
        this._renderBootDiagnostics({ updateHudStatus });
        rendered = true;
      }
      if (milestoneChanged) {
        if (!rendered) {
          this._renderBootDiagnostics({ updateHudStatus });
        }
        this._syncLiveHudReadouts({
          includeFrames: false,
          updateHudStatus: false,
        });
      }
      return {
        handled: true,
        kind: parsed.kind,
        progress: this.getSideModuleProgress(),
      };
    }

    return null;
  }

  /**
   * Resets tracked split-module progress back to zero and re-renders boot status.
   *
   * @param {{ updateHudStatus?: boolean }} [options]
   */
  resetSideModuleProgress(options = {}) {
    if (this._destroyed) {
      return this.getSideModuleProgress();
    }
    const opts = isPlainObject(options) ? options : {};
    this._sideModuleCount = 0;
    this._sideModuleTotalKnown = false;
    this._loadedSideModuleCount = 0;
    this._loadedSideModuleNames = [];
    this._currentSideModule = null;
    this._runtimeInitialized = false;
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
    return this.getSideModuleProgress();
  }

  /**
   * Returns a defensive snapshot of tracked split-module (`guest_part_*.wasm`) progress.
   */
  getSideModuleProgress() {
    return formatSideModuleProgressSnapshot({
      sideModuleCount: this._sideModuleCount,
      loadedSideModuleCount: this._loadedSideModuleCount,
      loadedSideModuleNames: this._loadedSideModuleNames,
      currentSideModule: this._currentSideModule,
    });
  }

  _normalizeValidationErrorRecord(record, fallbackSeq) {
    return normalizeValidationErrorRecord(
      record,
      fallbackSeq,
      this._maxValidationMessageLength,
      this._now
    );
  }

  /**
   * Records a single live WebGPU validation/OOM/internal error into the bounded,
   * sanitized error ring, updates bound HUD display elements (without throwing when
   * optional DOM elements are absent), and returns the sanitized record.
   *
   * @param {object|Error|string|null|undefined} record
   * @param {{ silent?: boolean }} [options]
   * @returns {object|null}
   */
  recordValidationError(record, options = {}) {
    if (this._destroyed || record === null || record === undefined) {
      return null;
    }
    const opts = isPlainObject(options) ? options : {};
    this._validationErrorSeq += 1;
    const normalized = this._normalizeValidationErrorRecord(record, this._validationErrorSeq);
    if (!normalized) {
      this._validationErrorSeq -= 1;
      return null;
    }

    if (normalized.seq > this._validationErrorSeq) {
      this._validationErrorSeq = normalized.seq;
    }
    this._validationErrorCount += 1;
    this._validationErrors.push(normalized);
    if (this._validationErrors.length > this._maxValidationErrors) {
      this._validationErrors.shift();
    }

    if (opts.silent !== true) {
      this._hudLog(`[WebGPU ${normalized.type}] ${normalized.message}`, 'error');
    }

    this._renderBootDiagnostics({ updateHudStatus: false, force: opts.force === true });
    return { ...normalized };
  }

  /**
   * Replaces the bounded live WebGPU validation error list (e.g. from a worker snapshot
   * such as `WgpuSwapchain.getValidationErrors()`), sanitizing each entry, capping
   * history length to `maxValidationErrors`, and re-rendering optional DOM elements.
   *
   * @param {Array|Iterable|null|undefined} list
   * @param {{ totalCount?: number }} [options]
   */
  setValidationErrors(list, options = {}) {
    if (this._destroyed) {
      return this.getValidationSummary();
    }
    const opts = isPlainObject(options) ? options : {};

    let rawItems = [];
    if (Array.isArray(list)) {
      rawItems = list;
    } else if (list && typeof list !== 'string' && typeof list[Symbol.iterator] === 'function') {
      try {
        rawItems = Array.from(list);
      } catch {
        rawItems = [];
      }
    }

    const sanitizedAll = [];
    let maxSeq = 0;
    for (let i = 0; i < rawItems.length; i += 1) {
      const entry = this._normalizeValidationErrorRecord(rawItems[i], i + 1);
      if (entry) {
        if (entry.seq > maxSeq) {
          maxSeq = entry.seq;
        }
        sanitizedAll.push(entry);
      }
    }

    const bounded =
      sanitizedAll.length > this._maxValidationErrors
        ? sanitizedAll.slice(-this._maxValidationErrors)
        : sanitizedAll;

    const explicitTotal =
      typeof opts.totalCount === 'number' && Number.isFinite(opts.totalCount) && opts.totalCount >= 0
        ? Math.floor(opts.totalCount)
        : null;

    const hadErrors = this._validationErrorCount > 0;
    this._validationErrors = bounded;
    this._validationErrorCount =
      explicitTotal !== null
        ? Math.max(explicitTotal, sanitizedAll.length)
        : sanitizedAll.length;
    this._gpuTelemetry.validationErrorCount = this._validationErrorCount;
    this._validationErrorSeq = Math.max(this._validationErrorSeq, maxSeq, this._validationErrorCount);
    if (hadErrors && this._validationErrorCount === 0) {
      this._lastConciseHudStatus = null;
    }

    this._renderBootDiagnostics({
      updateHudStatus:
        opts.updateHudStatus !== undefined
          ? opts.updateHudStatus === true
          : hadErrors && this._validationErrorCount === 0,
      force: opts.force === true,
    });
    return this.getValidationSummary();
  }

  /**
   * Clears all recorded live WebGPU validation errors and resets the counter to zero,
   * recovering the HUD status bar from red back to clean green/neutral.
   */
  clearValidationErrors(options = {}) {
    if (this._destroyed) {
      return this.getValidationSummary();
    }
    const opts = isPlainObject(options) ? options : {};
    const hadErrors = this._validationErrorCount > 0 || this._gpuTelemetry.validationErrorCount > 0;
    this._validationErrors = [];
    this._validationErrorCount = 0;
    this._gpuTelemetry.validationErrorCount = 0;
    this._lastConciseHudStatus = null;
    this._renderBootDiagnostics({
      updateHudStatus:
        opts.updateHudStatus !== undefined ? opts.updateHudStatus === true : hadErrors,
      force: opts.force === true,
    });
    return this.getValidationSummary();
  }

  /**
   * Returns deduplicated sanitized GPU validation errors grouped by (type, message)
   * with occurrence counts and first/last timestamps for clean diagnostic export.
   *
   * @returns {Array<{ type: string, message: string, occurrences: number, firstSeenMs: number|null, lastSeenMs: number|null, source: string|null }>}
   */
  getDeduplicatedValidationErrors() {
    return deduplicateValidationErrors(this._validationErrors);
  }

  /**
   * Returns a defensive summary of live WebGPU validation errors including total count,
   * bounded history size, latest sanitized error record/message, and formatted status text.
   */
  getValidationSummary() {
    return buildValidationSummary(
      this._validationErrors,
      this._validationErrorCount,
      this._maxValidationErrors
    );
  }

  /**
   * Returns a complete snapshot of boot mode, badge/status labels, split-module progress,
   * and live WebGPU validation error state.
   */
  getBootStatus() {
    return buildBootStatusSnapshot(this, {
      bootMode: this.getBootMode(),
      sideModules: this.getSideModuleProgress(),
      validation: this.getValidationSummary(),
      telemetry: this.getTelemetry(),
    });
  }

  /**
   * Binds optional display DOM elements for bootMode badge, boot status, split-module
   * progress, and live WebGPU validation errors. Never throws when elements are absent.
   *
   * @param {{
   *   bootModeBadge?: object|null,
   *   bootStatusEl?: object|null,
   *   sideModuleStatusEl?: object|null,
   *   validationCountEl?: object|null,
   *   validationLatestEl?: object|null,
   *   validationBannerEl?: object|null,
   * }} [elementMap]
   * @returns {() => void} Idempotent unbind function.
   */
  _resetDomWriteCache() {
    this._domWriteCache = new WeakMap();
    if (this._domWriteStats) {
      this._domWriteStats._cache = this._domWriteCache;
    }
  }

  bindDisplayElements(elementMap = {}) {
    if (elementMap !== undefined && (elementMap === null || typeof elementMap !== 'object')) {
      throw new TypeError('bindDisplayElements expects an object mapping display keys to elements');
    }

    this._unbindDiagnosticsDisclosureToggle();
    this._diagTargetCache = null;
    this._resetDomWriteCache();
    this._diagnosticsRenderDeferred = false;
    this._unmountDiagnosticsSection();
    this._displayElements = {};
    const map = elementMap || {};
    for (const key of SUPPORTED_DISPLAY_ELEMENTS) {
      const el = map[key];
      if (el !== undefined && el !== null && typeof el === 'object') {
        this._displayElements[key] = el;
      }
    }
    for (const key of ['staleBuildBadge', 'staleBuildBadgeEl']) {
      const el = map[key];
      if (el !== undefined && el !== null && typeof el === 'object') {
        this._displayElements[key] = el;
      }
    }

    if (!this._visible && this._skipHiddenDomWrites) {
      this._renderVisibility();
      this._hiddenRenderDeferred = true;
      this._renderDirty = true;
    } else {
      this._renderBootDiagnostics({
        updateHudStatus: false,
        force: true,
        recordRenderTimestamp: false,
      });
    }

    let active = true;
    return () => {
      if (!active) return;
      active = false;
      this.unbindDisplayElements();
    };
  }

  /**
   * Detaches all bound display elements. Idempotent.
   */
  unbindDisplayElements() {
    this._unbindDiagnosticsDisclosureToggle();
    this._diagTargetCache = null;
    this._resetDomWriteCache();
    this._diagnosticsRenderDeferred = false;
    this._unmountDiagnosticsSection();
    this._displayElements = {};
  }

  _unbindDiagnosticsDisclosureToggle() {
    const binding = this._diagDisclosureToggleBinding;
    this._diagDisclosureToggleBinding = null;
    if (!binding || !binding.el) {
      return;
    }
    try {
      if (typeof binding.el.removeEventListener === 'function') {
        binding.el.removeEventListener('toggle', binding.handler);
      }
    } catch {
      // Ignore teardown errors on lightweight mock elements.
    }
  }

  _bindDiagnosticsDisclosureToggle(disclosureEl) {
    if (!disclosureEl || typeof disclosureEl !== 'object') {
      this._unbindDiagnosticsDisclosureToggle();
      return;
    }
    if (
      this._diagDisclosureToggleBinding &&
      this._diagDisclosureToggleBinding.el === disclosureEl
    ) {
      return;
    }
    this._unbindDiagnosticsDisclosureToggle();
    if (typeof disclosureEl.addEventListener !== 'function') {
      return;
    }
    const handler = () => {
      if (this._destroyed || !this._visible) {
        return;
      }
      if (disclosureEl.open !== false && this._diagnosticsRenderDeferred) {
        this._diagnosticsRenderDeferred = false;
        this._renderBootDiagnostics({
          updateHudStatus: false,
          force: true,
          skipStatusReturn: true,
        });
      }
    };
    try {
      disclosureEl.addEventListener('toggle', handler);
      this._diagDisclosureToggleBinding = { el: disclosureEl, handler };
    } catch {
      this._diagDisclosureToggleBinding = null;
    }
  }

  _unmountDiagnosticsSection() {
    const mounted = this._mountedDiagnosticsSection;
    this._mountedDiagnosticsSection = null;
    if (!mounted || !mounted.section) {
      return;
    }
    try {
      if (mounted.section.parentNode && typeof mounted.section.parentNode.removeChild === 'function') {
        mounted.section.parentNode.removeChild(mounted.section);
      }
    } catch {
      // Ignore teardown errors on lightweight or detached mock DOM nodes.
    }
  }

  _resolveDiagnosticsPanelTarget() {
    const els = this._displayElements;
    const explicit = els.diagnosticsPanelEl || els.diagnosticsContainerEl || null;
    const rootEl = this._getHudRootElement();
    const cached = this._diagTargetCache;
    if (
      cached &&
      cached.rootEl === rootEl &&
      cached.explicitContainer === explicit
    ) {
      return cached;
    }

    let container = null;
    let disclosureEl = null;
    let isExplicit = false;

    if (explicit) {
      container = explicit;
      isExplicit = true;
      if (
        explicit.tagName &&
        String(explicit.tagName).toUpperCase() === 'DETAILS'
      ) {
        disclosureEl = explicit;
      } else if (
        explicit.parentNode &&
        typeof explicit.parentNode === 'object' &&
        (explicit.parentNode.open !== undefined ||
          (explicit.parentNode.tagName &&
            String(explicit.parentNode.tagName).toUpperCase() === 'DETAILS'))
      ) {
        disclosureEl = explicit.parentNode;
      }
    } else if (rootEl && typeof rootEl.querySelector === 'function') {
      try {
        const foundDisclosure = rootEl.querySelector('#hud-diagnostics-disclosure');
        const collapsibleContent =
          rootEl.querySelector('#hud-diagnostics-disclosure .astryx-collapsible-content') ||
          foundDisclosure;
        if (foundDisclosure && typeof foundDisclosure === 'object') {
          disclosureEl = foundDisclosure;
        } else if (
          collapsibleContent &&
          collapsibleContent.parentNode &&
          typeof collapsibleContent.parentNode === 'object' &&
          (collapsibleContent.parentNode.open !== undefined ||
            (collapsibleContent.parentNode.tagName &&
              String(collapsibleContent.parentNode.tagName).toUpperCase() === 'DETAILS'))
        ) {
          disclosureEl = collapsibleContent.parentNode;
        }
        if (collapsibleContent && typeof collapsibleContent === 'object') {
          container = collapsibleContent;
        }
      } catch {
        // Ignore querySelector errors on synthetic mocks.
      }
    }

    this._bindDiagnosticsDisclosureToggle(disclosureEl);
    const resolved = {
      rootEl,
      explicitContainer: explicit,
      container,
      disclosureEl,
      explicit: isExplicit,
    };
    this._diagTargetCache = resolved;
    return resolved;
  }

  _isDiagnosticsDrawerCollapsed(diagTarget) {
    if (!diagTarget || !diagTarget.container) {
      return false;
    }
    const disclosure = diagTarget.disclosureEl;
    if (disclosure && (disclosure.open === false || disclosure.hidden === true)) {
      return true;
    }
    const container = diagTarget.container;
    if (container.hidden === true || container.open === false) {
      return true;
    }
    const parent = container.parentNode;
    if (parent && typeof parent === 'object' && (parent.open === false || parent.hidden === true)) {
      return true;
    }
    return false;
  }

  _ensureDiagnosticsSection(container) {
    if (!container || typeof container !== 'object' || typeof container.appendChild !== 'function') {
      return null;
    }
    if (this._mountedDiagnosticsSection && this._mountedDiagnosticsSection.container === container) {
      return this._mountedDiagnosticsSection;
    }

    const doc =
      (container.ownerDocument && typeof container.ownerDocument.createElement === 'function'
        ? container.ownerDocument
        : null) ||
      (typeof document !== 'undefined' && document && typeof document.createElement === 'function'
        ? document
        : null);
    if (!doc) {
      return null;
    }

    this._unmountDiagnosticsSection();

    try {
      const section = doc.createElement('section');
      section.className = 'diag-group';
      if (typeof section.setAttribute === 'function') {
        section.setAttribute('data-hud-section', 'w289-diagnostics');
        section.setAttribute('aria-label', '30 FPS budget, memory, and I/O');
      }

      const head = doc.createElement('div');
      head.className = 'diag-group-head';
      const headTitle = doc.createElement('span');
      headTitle.textContent = '30 FPS Budget & Memory';
      head.appendChild(headTitle);
      section.appendChild(head);

      const kvList = doc.createElement('div');
      kvList.className = 'kv-list';

      const makeRow = (labelText, valueKey) => {
        const row = doc.createElement('div');
        row.className = 'kv-row';
        const labelEl = doc.createElement('span');
        labelEl.className = 'kv-label';
        labelEl.textContent = labelText;
        const valueEl = doc.createElement('span');
        valueEl.className = 'kv-value';
        valueEl.textContent = '--';
        if (typeof valueEl.setAttribute === 'function') {
          valueEl.setAttribute('data-hud-metric', valueKey);
        }
        row.appendChild(labelEl);
        row.appendChild(valueEl);
        kvList.appendChild(row);
        return valueEl;
      };

      const budgetValueEl = makeRow('30 FPS Budget', 'frame-budget');
      const memoryValueEl = makeRow('JS Heap', 'js-heap');
      const lanesValueEl = makeRow('I/O Lanes', 'mailbox-lanes');

      section.appendChild(kvList);
      container.appendChild(section);

      this._mountedDiagnosticsSection = {
        container,
        doc,
        section,
        kvList,
        budgetValueEl,
        memoryValueEl,
        lanesValueEl,
        opfsValueEl: null,
      };
      return this._mountedDiagnosticsSection;
    } catch {
      return null;
    }
  }

  /**
   * Configures the minimum interval (in ms) between non-forced DOM renders.
   * Pass `0` to disable throttling (default).
   *
   * @param {number} intervalMs
   * @returns {number} Effective `minRenderIntervalMs`.
   */
  setMinRenderIntervalMs(intervalMs) {
    this._minRenderIntervalMs =
      typeof intervalMs === 'number' && Number.isFinite(intervalMs) && intervalMs > 0
        ? intervalMs
        : 0;
    return this._minRenderIntervalMs;
  }

  /**
   * Returns dirty-check DOM write counters and render throttle telemetry.
   */
  getRenderStats() {
    return {
      domWrites: this._domWriteStats.domWrites,
      domWritesElided: this._domWriteStats.domWritesElided,
      renderCount: this._renderCount,
      throttledRenders: this._throttledRenders,
      minRenderIntervalMs: this._minRenderIntervalMs,
      lastRenderTimestampMs: this._lastRenderTimestampMs,
      dirty: this._renderDirty,
    };
  }

  /**
   * Resets dirty-check DOM write and throttle counters back to zero.
   */
  resetRenderStats() {
    this._domWriteStats.domWrites = 0;
    this._domWriteStats.domWritesElided = 0;
    this._renderCount = 0;
    this._throttledRenders = 0;
    return this.getRenderStats();
  }

  /**
   * Flushes any throttled/dirty DOM render immediately (or unconditionally when
   * `options.force === true`).
   *
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  flushRender(options = {}) {
    if (this._destroyed) {
      return this.getBootStatus();
    }
    const opts = isPlainObject(options) ? options : {};
    if (!this._renderDirty && opts.force !== true) {
      return this.getBootStatus();
    }
    return this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: true,
    });
  }

  /**
   * Re-renders all bound boot mode, split-module, and validation-error display elements.
   *
   * @param {{ updateHudStatus?: boolean, force?: boolean }} [options]
   */
  renderBootStatus(options = {}) {
    if (this._destroyed) {
      return this.getBootStatus();
    }
    const opts = isPlainObject(options) ? options : {};
    return this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus === true,
      force: opts.force === true,
    });
  }

  _renderBootDiagnostics(options = {}) {
    const opts = isPlainObject(options) ? options : {};
    const force = opts.force === true;
    const recordRenderTimestamp = opts.recordRenderTimestamp !== false;
    const skipStatusReturn = opts.skipStatusReturn === true;
    const nowMs = this._safeNowMs();
    const hidden = !this._visible;
    if (hidden && this._skipHiddenDomWrites && !force) {
      this._renderDirty = true;
      this._hiddenRenderDeferred = true;
      this._throttledRenders += 1;
      return skipStatusReturn ? null : this.getBootStatus();
    }

    const effectiveMinIntervalMs = hidden
      ? Math.max(this._minRenderIntervalMs, HIDDEN_HUD_MIN_RENDER_INTERVAL_MS)
      : this._minRenderIntervalMs;

    if (
      !force &&
      effectiveMinIntervalMs > 0 &&
      this._lastRenderTimestampMs !== null
    ) {
      const elapsedMs = nowMs - this._lastRenderTimestampMs;
      if (elapsedMs >= 0 && elapsedMs < effectiveMinIntervalMs) {
        this._renderDirty = true;
        if (hidden) {
          this._hiddenRenderDeferred = true;
        }
        this._throttledRenders += 1;
        return skipStatusReturn ? null : this.getBootStatus();
      }
    }

    const status = this.getBootStatus();
    if (recordRenderTimestamp) {
      this._lastRenderTimestampMs = nowMs;
    }
    this._renderDirty = false;
    this._renderCount += 1;

    const els = this._displayElements;
    const domStats = this._domWriteStats;

    if (hidden) {
      if (this._skipHiddenDomWrites) {
        this._hiddenRenderDeferred = true;
        this._renderVisibility();
        return status;
      }
      // HUD is hidden (e.g. ?hideHud=1 or F3): skip visual-only DOM sections/tooltips and
      // update only the core telemetry text/data attributes inspected by run_browser_boot.py.
      this._hiddenRenderDeferred = true;

      if (els.bootModeBadge) {
        safeSetText(els.bootModeBadge, status.badgeText, domStats);
        safeSetDataset(els.bootModeBadge, 'bootMode', status.bootMode, domStats);
        safeSetDataset(els.bootModeBadge, 'state', status.badgeState, domStats);
      }
      if (els.bootStatusEl) {
        safeSetText(els.bootStatusEl, status.statusText, domStats);
        safeSetDataset(els.bootStatusEl, 'bootMode', status.bootMode, domStats);
        safeSetDataset(
          els.bootStatusEl,
          'state',
          status.statusLevel === 'error' ? 'err' : status.statusLevel,
          domStats
        );
      }
      if (els.sideModuleStatusEl) {
        const sm = status.sideModules;
        const pthreadText = status.telemetry && status.telemetry.pthread.statusText;
        const smText = sm.active
          ? pthreadText
            ? `${sm.statusText} · ${pthreadText}`
            : sm.statusText
          : 'No split modules';
        safeSetText(els.sideModuleStatusEl, smText, domStats);
        safeSetDataset(els.sideModuleStatusEl, 'loaded', String(sm.loadedCount), domStats);
        safeSetDataset(els.sideModuleStatusEl, 'total', String(sm.sideModuleCount), domStats);
      }
      if (els.validationCountEl) {
        const validation = status.validation;
        safeSetText(els.validationCountEl, String(validation.count), domStats);
        safeSetDataset(els.validationCountEl, 'count', String(validation.count), domStats);
        safeSetDataset(els.validationCountEl, 'state', validation.hasErrors ? 'err' : 'ok', domStats);
      }
      if (els.framesEl) {
        safeSetText(els.framesEl, String(status.framesPresented), domStats);
        safeSetDataset(els.framesEl, 'frames', String(status.framesPresented), domStats);
      }
      if (els.fpsEl) {
        safeSetText(els.fpsEl, formatFpsDisplay(status.fps), domStats);
        safeSetDataset(els.fpsEl, 'fps', String(status.fps), domStats);
      }
      if (els.bootStageEl) {
        safeSetText(els.bootStageEl, status.bootStage, domStats);
        safeSetDataset(els.bootStageEl, 'stage', status.bootStage, domStats);
      }

      this._renderVisibility();
      this._renderScriptedInputBadge();

      if (
        opts.updateHudStatus === true &&
        this._hud &&
        typeof this._hud.setStatus === 'function'
      ) {
        this._setHudStatus(status.statusText, status.statusLevel);
      }

      return status;
    }

    this._hiddenRenderDeferred = false;

    const collapsed = this._isHudCollapsed();
    if (collapsed && !force) {
      // HUD is collapsed (#hud.collapsed hides #hud-body via display:none):
      // update only the visible header-bar pills and skip ~35 hidden #hud-body DOM writes.
      this._collapsedRenderDeferred = true;
      if (els.bootModeBadge) {
        safeSetText(els.bootModeBadge, status.badgeText, domStats);
        safeSetDataset(els.bootModeBadge, 'bootMode', status.bootMode, domStats);
        safeSetDataset(els.bootModeBadge, 'state', status.badgeState, domStats);
        safeSetTitle(els.bootModeBadge, status.statusText, domStats);
        safeSetAttribute(els.bootModeBadge, 'aria-label', `Boot mode: ${status.badgeText}`, domStats);
      }
      if (els.pillFpsEl) {
        safeSetText(els.pillFpsEl, `${formatFpsDisplay(status.fps)} fps`, domStats);
      }
      this._renderVisibility();
      this._renderScriptedInputBadge();
      this._renderStaleBuildBadge();
      if (
        opts.updateHudStatus === true &&
        this._hud &&
        typeof this._hud.setStatus === 'function'
      ) {
        this._setHudStatus(status.statusText, status.statusLevel);
      }
      return status;
    }

    this._collapsedRenderDeferred = false;

    if (els.bootModeBadge) {
      safeSetText(els.bootModeBadge, status.badgeText, domStats);
      safeSetDataset(els.bootModeBadge, 'bootMode', status.bootMode, domStats);
      safeSetDataset(els.bootModeBadge, 'state', status.badgeState, domStats);
      safeSetTitle(els.bootModeBadge, status.statusText, domStats);
      safeSetAttribute(els.bootModeBadge, 'aria-label', `Boot mode: ${status.badgeText}`, domStats);
    }

    if (els.bootStatusEl) {
      safeSetText(els.bootStatusEl, status.statusText, domStats);
      safeSetDataset(els.bootStatusEl, 'bootMode', status.bootMode, domStats);
      safeSetDataset(
        els.bootStatusEl,
        'state',
        status.statusLevel === 'error' ? 'err' : status.statusLevel,
        domStats
      );
      safeSetTitle(els.bootStatusEl, status.statusText, domStats);
    }

    if (els.sideModuleStatusEl) {
      const sm = status.sideModules;
      const pthreadText = status.telemetry && status.telemetry.pthread.statusText;
      const smText = sm.active
        ? pthreadText
          ? `${sm.statusText} · ${pthreadText}`
          : sm.statusText
        : 'No split modules';
      const smState = !sm.active ? '' : sm.complete ? 'ok' : 'info';
      safeSetText(els.sideModuleStatusEl, smText, domStats);
      safeSetDataset(els.sideModuleStatusEl, 'loaded', String(sm.loadedCount), domStats);
      safeSetDataset(els.sideModuleStatusEl, 'total', String(sm.sideModuleCount), domStats);
      safeSetDataset(els.sideModuleStatusEl, 'state', smState, domStats);
      safeSetTitle(els.sideModuleStatusEl, smText, domStats);
    }

    const validation = status.validation;
    if (els.validationCountEl) {
      safeSetText(els.validationCountEl, String(validation.count), domStats);
      safeSetDataset(els.validationCountEl, 'count', String(validation.count), domStats);
      safeSetDataset(els.validationCountEl, 'state', validation.hasErrors ? 'err' : 'ok', domStats);
    }

    if (els.validationLatestEl) {
      const latestText = validation.hasErrors
        ? validation.latestMessage || validation.statusText
        : 'None';
      safeSetText(els.validationLatestEl, latestText, domStats);
      safeSetDataset(els.validationLatestEl, 'state', validation.hasErrors ? 'err' : '', domStats);
      safeSetTitle(els.validationLatestEl, latestText, domStats);
    }

    if (els.validationBannerEl) {
      safeSetHidden(els.validationBannerEl, !validation.hasErrors, domStats);
      safeSetDataset(els.validationBannerEl, 'count', String(validation.count), domStats);
      safeSetDataset(
        els.validationBannerEl,
        'hasErrors',
        validation.hasErrors ? 'true' : 'false',
        domStats
      );
      safeSetDataset(els.validationBannerEl, 'state', validation.hasErrors ? 'err' : 'ok', domStats);
      const hasChildren =
        (Array.isArray(els.validationBannerEl.children) &&
          els.validationBannerEl.children.length > 0) ||
        (typeof els.validationBannerEl.childElementCount === 'number' &&
          els.validationBannerEl.childElementCount > 0);
      if (!hasChildren) {
        safeSetText(els.validationBannerEl, validation.statusText, domStats);
      }
    }

    const liveFrames = status.framesPresented;
    const liveFps = status.fps;
    const formattedFps = formatFpsDisplay(liveFps);
    const gpuTelemetry = status.telemetry && status.telemetry.gpu ? status.telemetry.gpu : null;
    const gpuStatus = gpuTelemetry ? gpuTelemetry.statusText : '';
    const onePercentLowText = gpuTelemetry ? gpuTelemetry.onePercentLowFpsText : '';
    const p99FrameMsText = gpuTelemetry ? gpuTelemetry.p99FrameMsText : '';
    const zeroCopyUploadsText = gpuTelemetry ? gpuTelemetry.zeroCopyUploadsText : '';
    const perfSummaryText = gpuTelemetry ? gpuTelemetry.perfSummaryText : '';

    if (els.framesEl) {
      safeSetText(els.framesEl, String(liveFrames), domStats);
      safeSetDataset(els.framesEl, 'frames', String(liveFrames), domStats);
      safeSetTitle(
        els.framesEl,
        gpuStatus || perfSummaryText || `${liveFrames} frame${liveFrames === 1 ? '' : 's'} presented`,
        domStats
      );
    }

    if (els.fpsEl) {
      safeSetText(els.fpsEl, formattedFps, domStats);
      safeSetDataset(els.fpsEl, 'fps', String(liveFps), domStats);
      safeSetDataset(els.fpsEl, 'state', liveFps >= 30 ? 'ok' : 'info', domStats);
      if (status.onePercentLowFps !== null) {
        safeSetDataset(els.fpsEl, 'onePercentLowFps', String(status.onePercentLowFps), domStats);
      } else if (hasDatasetKey(els.fpsEl, 'onePercentLowFps')) {
        safeSetDataset(els.fpsEl, 'onePercentLowFps', '', domStats);
      }
      if (status.p99FrameMs !== null) {
        safeSetDataset(els.fpsEl, 'p99FrameMs', String(status.p99FrameMs), domStats);
      } else if (hasDatasetKey(els.fpsEl, 'p99FrameMs')) {
        safeSetDataset(els.fpsEl, 'p99FrameMs', '', domStats);
      }
      if (perfSummaryText) {
        safeSetTitle(els.fpsEl, perfSummaryText, domStats);
      } else if (typeof els.fpsEl.title === 'string' && els.fpsEl.title.length > 0) {
        safeSetTitle(els.fpsEl, '', domStats);
      }
    }

    if (els.pillFpsEl) {
      safeSetText(els.pillFpsEl, `${formattedFps} fps`, domStats);
    }

    if (els.onePercentLowFpsEl) {
      safeSetText(els.onePercentLowFpsEl, onePercentLowText || '--', domStats);
      safeSetDataset(
        els.onePercentLowFpsEl,
        'onePercentLowFps',
        status.onePercentLowFps !== null ? String(status.onePercentLowFps) : '',
        domStats
      );
      safeSetTitle(els.onePercentLowFpsEl, onePercentLowText, domStats);
    }

    if (els.p99FrameMsEl) {
      safeSetText(els.p99FrameMsEl, p99FrameMsText || '--', domStats);
      safeSetDataset(
        els.p99FrameMsEl,
        'p99FrameMs',
        status.p99FrameMs !== null ? String(status.p99FrameMs) : '',
        domStats
      );
      safeSetTitle(els.p99FrameMsEl, p99FrameMsText, domStats);
    }

    const zeroCopyEl = els.zeroCopyUploadsEl || els.binkZeroCopyEl || null;
    if (zeroCopyEl) {
      safeSetText(zeroCopyEl, zeroCopyUploadsText || '--', domStats);
      safeSetDataset(
        zeroCopyEl,
        'zeroCopyUploads',
        status.zeroCopyUploads !== null ? String(status.zeroCopyUploads) : '',
        domStats
      );
      safeSetTitle(zeroCopyEl, zeroCopyUploadsText, domStats);
    }

    const gpuAdapterEl = els.gpuAdapterEl || els.gpuAdapterBadgeEl || null;
    if (gpuAdapterEl) {
      const adapterLabel = gpuTelemetry ? gpuTelemetry.gpuAdapter : null;
      const adapterTitle = gpuTelemetry ? gpuTelemetry.gpuAdapterText : '';
      safeSetText(gpuAdapterEl, adapterLabel || '--', domStats);
      safeSetDataset(gpuAdapterEl, 'gpuAdapter', adapterLabel || '', domStats);
      safeSetDataset(gpuAdapterEl, 'state', adapterLabel ? 'ok' : '', domStats);
      safeSetTitle(gpuAdapterEl, adapterTitle, domStats);
    }

    const loadingEl = els.loadingAssetsBadgeEl || els.loadingAssetsEl || els.blackLoadingEl || null;
    if (loadingEl) {
      const loadingAssets = gpuTelemetry ? gpuTelemetry.loadingAssets : false;
      const blackLoadingMs = gpuTelemetry ? gpuTelemetry.blackLoadingMs : null;
      const firstVisibleFrameMs = gpuTelemetry ? gpuTelemetry.firstVisibleFrameMs : null;
      const loadingStatusText = gpuTelemetry ? gpuTelemetry.loadingStatusText : '';
      const activeLoadingIndicator = loadingAssets || Boolean(loadingStatusText);
      safeSetHidden(loadingEl, !activeLoadingIndicator, domStats);
      safeSetAttribute(
        loadingEl,
        'aria-hidden',
        activeLoadingIndicator ? 'false' : 'true',
        domStats
      );
      safeSetText(loadingEl, loadingStatusText, domStats);
      safeSetDataset(loadingEl, 'loadingAssets', loadingAssets ? 'true' : 'false', domStats);
      safeSetDataset(
        loadingEl,
        'blackLoadingMs',
        blackLoadingMs !== null ? String(blackLoadingMs) : '',
        domStats
      );
      safeSetDataset(
        loadingEl,
        'firstVisibleFrameMs',
        firstVisibleFrameMs !== null ? String(firstVisibleFrameMs) : '',
        domStats
      );
      safeSetDataset(
        loadingEl,
        'state',
        loadingAssets ? 'info' : firstVisibleFrameMs !== null ? 'ok' : blackLoadingMs !== null ? 'info' : '',
        domStats
      );
      safeSetTitle(loadingEl, loadingStatusText, domStats);
    }

    if (els.firstVisibleFrameEl) {
      const firstVisibleFrameMs = gpuTelemetry ? gpuTelemetry.firstVisibleFrameMs : null;
      const firstVisibleText = gpuTelemetry ? gpuTelemetry.firstVisibleFrameText : '';
      safeSetText(els.firstVisibleFrameEl, firstVisibleText || '--', domStats);
      safeSetDataset(
        els.firstVisibleFrameEl,
        'firstVisibleFrameMs',
        firstVisibleFrameMs !== null ? String(firstVisibleFrameMs) : '',
        domStats
      );
      safeSetDataset(
        els.firstVisibleFrameEl,
        'state',
        firstVisibleFrameMs !== null ? 'ok' : '',
        domStats
      );
      safeSetTitle(els.firstVisibleFrameEl, firstVisibleText, domStats);
    }

    const audioTelemetry = status.telemetry && status.telemetry.audio ? status.telemetry.audio : null;
    if (els.audioStatusEl && audioTelemetry) {
      safeSetText(els.audioStatusEl, audioTelemetry.statusText || '--', domStats);
      safeSetDataset(els.audioStatusEl, 'outputState', audioTelemetry.outputState, domStats);
      safeSetDataset(
        els.audioStatusEl,
        'framesDrained',
        String(audioTelemetry.framesDrained),
        domStats
      );
      safeSetDataset(els.audioStatusEl, 'underruns', String(audioTelemetry.underruns), domStats);
      safeSetDataset(els.audioStatusEl, 'overruns', String(audioTelemetry.overruns), domStats);
      safeSetDataset(
        els.audioStatusEl,
        'guestRingAttached',
        audioTelemetry.guestRingAttached ? 'true' : 'false',
        domStats
      );
      safeSetDataset(
        els.audioStatusEl,
        'guestFramesDrained',
        String(audioTelemetry.guestFramesDrained),
        domStats
      );
      safeSetDataset(
        els.audioStatusEl,
        'guestUnderruns',
        String(audioTelemetry.guestUnderruns),
        domStats
      );
      safeSetDataset(
        els.audioStatusEl,
        'guestPeakLevel',
        String(audioTelemetry.guestPeakLevel),
        domStats
      );
      safeSetDataset(
        els.audioStatusEl,
        'state',
        audioTelemetry.guestRingAttached || audioTelemetry.outputState === AUDIO_OUTPUT_STATE.ACTIVE
          ? 'ok'
          : 'info',
        domStats
      );
      safeSetTitle(els.audioStatusEl, audioTelemetry.statusText, domStats);
    }

    if (els.audioRingEl && audioTelemetry) {
      const ringText = audioTelemetry.audioRingSummaryText || '';
      safeSetText(els.audioRingEl, ringText || '--', domStats);
      safeSetDataset(
        els.audioRingEl,
        'guestRingAttached',
        audioTelemetry.guestRingAttached ? 'true' : 'false',
        domStats
      );
      safeSetDataset(
        els.audioRingEl,
        'guestFramesDrained',
        String(audioTelemetry.guestFramesDrained),
        domStats
      );
      safeSetDataset(
        els.audioRingEl,
        'framesDrained',
        String(audioTelemetry.framesDrained),
        domStats
      );
      safeSetDataset(els.audioRingEl, 'outputState', audioTelemetry.outputState, domStats);
      safeSetDataset(
        els.audioRingEl,
        'state',
        audioTelemetry.guestRingAttached
          ? audioTelemetry.guestUnderruns > 0 || audioTelemetry.overruns > 0
            ? 'warn'
            : 'ok'
          : '',
        domStats
      );
      safeSetTitle(els.audioRingEl, ringText, domStats);
    }

    if (els.guestAudioStatusEl && audioTelemetry) {
      const guestText = audioTelemetry.guestStatusText || '';
      safeSetText(els.guestAudioStatusEl, guestText || '--', domStats);
      safeSetDataset(
        els.guestAudioStatusEl,
        'guestRingAttached',
        audioTelemetry.guestRingAttached ? 'true' : 'false',
        domStats
      );
      safeSetDataset(
        els.guestAudioStatusEl,
        'guestFramesDrained',
        String(audioTelemetry.guestFramesDrained),
        domStats
      );
      safeSetDataset(
        els.guestAudioStatusEl,
        'guestUnderruns',
        String(audioTelemetry.guestUnderruns),
        domStats
      );
      safeSetDataset(
        els.guestAudioStatusEl,
        'guestPeakLevel',
        String(audioTelemetry.guestPeakLevel),
        domStats
      );
      safeSetDataset(
        els.guestAudioStatusEl,
        'state',
        audioTelemetry.guestRingAttached
          ? audioTelemetry.guestUnderruns > 0
            ? 'warn'
            : 'ok'
          : '',
        domStats
      );
      safeSetTitle(els.guestAudioStatusEl, guestText, domStats);
    }

    if (els.bootStageEl) {
      safeSetText(els.bootStageEl, status.bootStage, domStats);
      safeSetDataset(els.bootStageEl, 'stage', status.bootStage, domStats);
      safeSetDataset(
        els.bootStageEl,
        'state',
        status.readyForSplash || status.progressPct >= 100 ? 'ok' : '',
        domStats
      );
    }

    if (els.bootProgressBarEl) {
      safeSetAttribute(
        els.bootProgressBarEl,
        'aria-valuenow',
        String(Math.round(status.progressPct)),
        domStats
      );
    }

    if (els.bootProgressFillEl) {
      safeSetStyleWidth(els.bootProgressFillEl, `${status.progressPct.toFixed(1)}%`, domStats);
      safeSetDataset(
        els.bootProgressFillEl,
        'state',
        status.readyForSplash || status.progressPct >= 100 ? 'ok' : '',
        domStats
      );
    }

    if (els.bootElapsedEl && this._bootElapsedMs !== null) {
      safeSetText(els.bootElapsedEl, formatElapsedSeconds(this._bootElapsedMs), domStats);
    }

    const frameBudgetTelemetry =
      status.telemetry && status.telemetry.frameBudget ? status.telemetry.frameBudget : null;
    const memoryTelemetry =
      status.telemetry && status.telemetry.memory ? status.telemetry.memory : null;
    const ioTelemetry = status.telemetry && status.telemetry.io ? status.telemetry.io : null;
    const opfsTelemetry = status.telemetry && status.telemetry.opfs ? status.telemetry.opfs : null;
    const diagSummaryText =
      status.telemetry && typeof status.telemetry.diagnosticsSummaryText === 'string'
        ? status.telemetry.diagnosticsSummaryText
        : '';

    const frameBudgetEl = els.frameBudgetEl || els.fps30BudgetEl || null;
    if (frameBudgetEl && frameBudgetTelemetry) {
      safeSetText(frameBudgetEl, frameBudgetTelemetry.statusText || '--', domStats);
      safeSetDataset(
        frameBudgetEl,
        'fps30ComplianceRate',
        frameBudgetTelemetry.fps30ComplianceRate !== null
          ? String(frameBudgetTelemetry.fps30ComplianceRate)
          : '',
        domStats
      );
      safeSetDataset(
        frameBudgetEl,
        'dominantBottleneck',
        frameBudgetTelemetry.dominantBottleneck || '',
        domStats
      );
      safeSetDataset(frameBudgetEl, 'state', frameBudgetTelemetry.state, domStats);
      safeSetTitle(frameBudgetEl, frameBudgetTelemetry.statusText, domStats);
    }

    const bottleneckEl = els.dominantBottleneckEl || els.bottleneckEl || null;
    if (bottleneckEl && frameBudgetTelemetry) {
      const bn = frameBudgetTelemetry.dominantBottleneck;
      safeSetText(bottleneckEl, bn || '--', domStats);
      safeSetDataset(bottleneckEl, 'dominantBottleneck', bn || '', domStats);
      safeSetDataset(
        bottleneckEl,
        'state',
        bn === null
          ? ''
          : bn === DOMINANT_BOTTLENECK.WITHIN_BUDGET
            ? 'ok'
            : 'warn',
        domStats
      );
      safeSetTitle(bottleneckEl, bn ? `Bottleneck: ${bn}` : '', domStats);
    }

    const gpuMemoryEl = els.gpuMemoryEl || els.vramStatsEl || null;
    if (gpuMemoryEl && memoryTelemetry) {
      safeSetText(gpuMemoryEl, memoryTelemetry.gpuMemoryText || '--', domStats);
      safeSetDataset(
        gpuMemoryEl,
        'liveBufferBytes',
        memoryTelemetry.liveBufferBytes !== null ? String(memoryTelemetry.liveBufferBytes) : '',
        domStats
      );
      safeSetDataset(
        gpuMemoryEl,
        'liveTextureBytes',
        memoryTelemetry.liveTextureBytes !== null ? String(memoryTelemetry.liveTextureBytes) : '',
        domStats
      );
      safeSetDataset(
        gpuMemoryEl,
        'peakBufferBytes',
        memoryTelemetry.peakBufferBytes !== null ? String(memoryTelemetry.peakBufferBytes) : '',
        domStats
      );
      safeSetDataset(
        gpuMemoryEl,
        'peakTextureBytes',
        memoryTelemetry.peakTextureBytes !== null ? String(memoryTelemetry.peakTextureBytes) : '',
        domStats
      );
      safeSetTitle(gpuMemoryEl, memoryTelemetry.gpuMemoryText, domStats);
    }

    if (els.wasmMemoryEl && memoryTelemetry) {
      safeSetText(els.wasmMemoryEl, memoryTelemetry.wasmMemoryText || '--', domStats);
      safeSetDataset(
        els.wasmMemoryEl,
        'wasmLinearMemoryBytes',
        memoryTelemetry.wasmLinearMemoryBytes !== null
          ? String(memoryTelemetry.wasmLinearMemoryBytes)
          : '',
        domStats
      );
    }

    if (els.shaderStreamingEl && gpuTelemetry) {
      safeSetText(els.shaderStreamingEl, gpuTelemetry.shaderStreamingText || '--', domStats);
      safeSetDataset(
        els.shaderStreamingEl,
        'rangedShaderReady',
        gpuTelemetry.rangedShaderReady !== null ? String(gpuTelemetry.rangedShaderReady) : '',
        domStats
      );
      safeSetDataset(
        els.shaderStreamingEl,
        'rangedShaderFetches',
        gpuTelemetry.rangedShaderFetches !== null ? String(gpuTelemetry.rangedShaderFetches) : '',
        domStats
      );
    }

    if (els.swapchainColorModeEl && gpuTelemetry) {
      safeSetText(els.swapchainColorModeEl, gpuTelemetry.swapchainColorMode || '--', domStats);
      safeSetDataset(
        els.swapchainColorModeEl,
        'swapchainColorMode',
        gpuTelemetry.swapchainColorMode || '',
        domStats
      );
    }

    const memoryStatsEl = els.memoryStatsEl || els.jsHeapEl || null;
    if (memoryStatsEl && memoryTelemetry) {
      safeSetText(memoryStatsEl, memoryTelemetry.statusText || '--', domStats);
      safeSetDataset(
        memoryStatsEl,
        'jsHeapUsedMb',
        memoryTelemetry.jsHeapUsedMb !== null ? String(memoryTelemetry.jsHeapUsedMb) : '',
        domStats
      );
      safeSetDataset(
        memoryStatsEl,
        'jsHeapTotalMb',
        memoryTelemetry.jsHeapTotalMb !== null ? String(memoryTelemetry.jsHeapTotalMb) : '',
        domStats
      );
      safeSetDataset(memoryStatsEl, 'state', memoryTelemetry.state, domStats);
      safeSetTitle(memoryStatsEl, memoryTelemetry.statusText, domStats);
    }

    const ioMailboxLanesEl = els.ioMailboxLanesEl || els.mailboxLanesEl || null;
    if (ioMailboxLanesEl && ioTelemetry) {
      safeSetText(ioMailboxLanesEl, ioTelemetry.statusText || '--', domStats);
      safeSetDataset(
        ioMailboxLanesEl,
        'mailboxLanes',
        ioTelemetry.mailboxLanes !== null ? String(ioTelemetry.mailboxLanes) : '',
        domStats
      );
      if (ioTelemetry.activeMailboxLanes !== null || hasDatasetKey(ioMailboxLanesEl, 'activeMailboxLanes')) {
        safeSetDataset(
          ioMailboxLanesEl,
          'activeMailboxLanes',
          ioTelemetry.activeMailboxLanes !== null ? String(ioTelemetry.activeMailboxLanes) : '',
          domStats
        );
      }
      if (ioTelemetry.peakMailboxLanes !== null || hasDatasetKey(ioMailboxLanesEl, 'peakMailboxLanes')) {
        safeSetDataset(
          ioMailboxLanesEl,
          'peakMailboxLanes',
          ioTelemetry.peakMailboxLanes !== null ? String(ioTelemetry.peakMailboxLanes) : '',
          domStats
        );
      }
      if (ioTelemetry.rangeCacheHitRatePct !== null || hasDatasetKey(ioMailboxLanesEl, 'rangeCacheHitRatePct')) {
        safeSetDataset(
          ioMailboxLanesEl,
          'rangeCacheHitRatePct',
          ioTelemetry.rangeCacheHitRatePct !== null ? String(ioTelemetry.rangeCacheHitRatePct) : '',
          domStats
        );
      }
      safeSetDataset(ioMailboxLanesEl, 'state', ioTelemetry.state, domStats);
      safeSetTitle(ioMailboxLanesEl, ioTelemetry.statusText, domStats);
    }

    const opfsWarmBootEl = els.opfsWarmBootEl || els.opfsHitRateEl || null;
    if (opfsWarmBootEl && opfsTelemetry) {
      safeSetText(opfsWarmBootEl, opfsTelemetry.statusText || '--', domStats);
      safeSetDataset(
        opfsWarmBootEl,
        'opfsHitRatePct',
        opfsTelemetry.opfsHitRatePct !== null ? String(opfsTelemetry.opfsHitRatePct) : '',
        domStats
      );
      safeSetDataset(opfsWarmBootEl, 'opfsHits', String(opfsTelemetry.opfsHits), domStats);
      safeSetDataset(opfsWarmBootEl, 'opfsMisses', String(opfsTelemetry.opfsMisses), domStats);
      safeSetDataset(opfsWarmBootEl, 'opfsWrites', String(opfsTelemetry.opfsWrites), domStats);
      safeSetDataset(opfsWarmBootEl, 'state', opfsTelemetry.state, domStats);
      safeSetTitle(opfsWarmBootEl, opfsTelemetry.statusText, domStats);
    }

    if (els.diagnosticsSummaryEl && frameBudgetTelemetry && memoryTelemetry && ioTelemetry) {
      safeSetText(els.diagnosticsSummaryEl, diagSummaryText || '--', domStats);
      safeSetDataset(
        els.diagnosticsSummaryEl,
        'fps30ComplianceRate',
        frameBudgetTelemetry.fps30ComplianceRate !== null
          ? String(frameBudgetTelemetry.fps30ComplianceRate)
          : '',
        domStats
      );
      safeSetDataset(
        els.diagnosticsSummaryEl,
        'dominantBottleneck',
        frameBudgetTelemetry.dominantBottleneck || '',
        domStats
      );
      safeSetDataset(
        els.diagnosticsSummaryEl,
        'jsHeapUsedMb',
        memoryTelemetry.jsHeapUsedMb !== null ? String(memoryTelemetry.jsHeapUsedMb) : '',
        domStats
      );
      safeSetDataset(
        els.diagnosticsSummaryEl,
        'mailboxLanes',
        ioTelemetry.mailboxLanes !== null ? String(ioTelemetry.mailboxLanes) : '',
        domStats
      );
      const summaryState =
        frameBudgetTelemetry.state === 'err'
          ? 'err'
          : frameBudgetTelemetry.state === 'warn' ||
              memoryTelemetry.state === 'warn' ||
              ioTelemetry.state === 'warn'
            ? 'warn'
            : diagSummaryText
              ? 'ok'
              : '';
      safeSetDataset(els.diagnosticsSummaryEl, 'state', summaryState, domStats);
      safeSetTitle(els.diagnosticsSummaryEl, diagSummaryText, domStats);
    }

    const diagTarget = this._resolveDiagnosticsPanelTarget();
    if (diagTarget.container && frameBudgetTelemetry && memoryTelemetry && ioTelemetry) {
      const hasW289Data =
        this._hasFrameBudgetTelemetry ||
        this._hasMemoryTelemetry ||
        this._hasIoTelemetry ||
        this._hasOpfsTelemetry;
      if (diagTarget.explicit || hasW289Data || this._mountedDiagnosticsSection) {
        if (this._isDiagnosticsDrawerCollapsed(diagTarget)) {
          this._diagnosticsRenderDeferred = true;
        } else {
          this._diagnosticsRenderDeferred = false;
          const mounted = this._ensureDiagnosticsSection(diagTarget.container);
          if (mounted) {
          safeSetText(
            mounted.budgetValueEl,
            frameBudgetTelemetry.valueText || '--',
            domStats
          );
          safeSetDataset(
            mounted.budgetValueEl,
            'fps30ComplianceRate',
            frameBudgetTelemetry.fps30ComplianceRate !== null
              ? String(frameBudgetTelemetry.fps30ComplianceRate)
              : '',
            domStats
          );
          safeSetDataset(
            mounted.budgetValueEl,
            'dominantBottleneck',
            frameBudgetTelemetry.dominantBottleneck || '',
            domStats
          );
          safeSetDataset(mounted.budgetValueEl, 'state', frameBudgetTelemetry.state, domStats);
          safeSetTitle(mounted.budgetValueEl, frameBudgetTelemetry.statusText, domStats);

          safeSetText(mounted.memoryValueEl, memoryTelemetry.valueText || '--', domStats);
          safeSetDataset(
            mounted.memoryValueEl,
            'jsHeapUsedMb',
            memoryTelemetry.jsHeapUsedMb !== null ? String(memoryTelemetry.jsHeapUsedMb) : '',
            domStats
          );
          safeSetDataset(
            mounted.memoryValueEl,
            'jsHeapTotalMb',
            memoryTelemetry.jsHeapTotalMb !== null ? String(memoryTelemetry.jsHeapTotalMb) : '',
            domStats
          );
          safeSetDataset(mounted.memoryValueEl, 'state', memoryTelemetry.state, domStats);
          safeSetTitle(mounted.memoryValueEl, memoryTelemetry.statusText, domStats);

          safeSetText(
            mounted.lanesValueEl,
            ioTelemetry.valueText || '--',
            domStats
          );
          safeSetDataset(
            mounted.lanesValueEl,
            'mailboxLanes',
            ioTelemetry.mailboxLanes !== null ? String(ioTelemetry.mailboxLanes) : '',
            domStats
          );
          safeSetDataset(mounted.lanesValueEl, 'state', ioTelemetry.state, domStats);
          safeSetTitle(mounted.lanesValueEl, ioTelemetry.statusText, domStats);

          if (this._hasOpfsTelemetry && opfsTelemetry) {
            if (!mounted.opfsValueEl && mounted.doc && mounted.kvList) {
              try {
                const row = mounted.doc.createElement('div');
                row.className = 'kv-row';
                const labelEl = mounted.doc.createElement('span');
                labelEl.className = 'kv-label';
                labelEl.textContent = 'OPFS Warm-Boot';
                const valueEl = mounted.doc.createElement('span');
                valueEl.className = 'kv-value';
                valueEl.textContent = '--';
                if (typeof valueEl.setAttribute === 'function') {
                  valueEl.setAttribute('data-hud-metric', 'opfs-warm-boot');
                }
                row.appendChild(labelEl);
                row.appendChild(valueEl);
                mounted.kvList.appendChild(row);
                mounted.opfsValueEl = valueEl;
              } catch {
                mounted.opfsValueEl = null;
              }
            }
            if (mounted.opfsValueEl) {
              safeSetText(mounted.opfsValueEl, opfsTelemetry.valueText || '--', domStats);
              safeSetDataset(
                mounted.opfsValueEl,
                'opfsHitRatePct',
                opfsTelemetry.opfsHitRatePct !== null ? String(opfsTelemetry.opfsHitRatePct) : '',
                domStats
              );
              safeSetDataset(mounted.opfsValueEl, 'state', opfsTelemetry.state, domStats);
              safeSetTitle(mounted.opfsValueEl, opfsTelemetry.statusText, domStats);
            }
          } else if (mounted.opfsValueEl) {
            safeSetText(mounted.opfsValueEl, '--', domStats);
            safeSetDataset(mounted.opfsValueEl, 'opfsHitRatePct', '', domStats);
            safeSetDataset(mounted.opfsValueEl, 'state', '', domStats);
            safeSetTitle(mounted.opfsValueEl, '', domStats);
          }

          const ensureOptionalRow = (prop, labelText, metricKey) => {
            if (!mounted[prop] && mounted.doc && mounted.kvList) {
              try {
                const row = mounted.doc.createElement('div');
                row.className = 'kv-row';
                const labelEl = mounted.doc.createElement('span');
                labelEl.className = 'kv-label';
                labelEl.textContent = labelText;
                const valueEl = mounted.doc.createElement('span');
                valueEl.className = 'kv-value';
                valueEl.textContent = '--';
                if (typeof valueEl.setAttribute === 'function') {
                  valueEl.setAttribute('data-hud-metric', metricKey);
                }
                row.appendChild(labelEl);
                row.appendChild(valueEl);
                mounted.kvList.appendChild(row);
                mounted[prop] = valueEl;
              } catch {
                mounted[prop] = null;
              }
            }
            return mounted[prop];
          };

          if (memoryTelemetry.gpuMemoryText) {
            const vramEl = ensureOptionalRow('gpuVramValueEl', 'GPU VRAM', 'gpu-vram');
            if (vramEl) {
              safeSetText(vramEl, memoryTelemetry.gpuMemoryText, domStats);
              safeSetDataset(vramEl, 'state', 'ok', domStats);
              safeSetTitle(vramEl, memoryTelemetry.gpuMemoryText, domStats);
            }
          } else if (mounted.gpuVramValueEl) {
            safeSetText(mounted.gpuVramValueEl, '--', domStats);
            safeSetDataset(mounted.gpuVramValueEl, 'state', '', domStats);
          }

          if (memoryTelemetry.wasmMemoryText) {
            const wasmEl = ensureOptionalRow('wasmMemoryValueEl', 'Wasm Memory', 'wasm-memory');
            if (wasmEl) {
              safeSetText(wasmEl, memoryTelemetry.wasmMemoryText, domStats);
              safeSetDataset(wasmEl, 'state', 'ok', domStats);
            }
          } else if (mounted.wasmMemoryValueEl) {
            safeSetText(mounted.wasmMemoryValueEl, '--', domStats);
            safeSetDataset(mounted.wasmMemoryValueEl, 'state', '', domStats);
          }

          if (gpuTelemetry && gpuTelemetry.shaderStreamingText) {
            const shaderEl = ensureOptionalRow(
              'shaderStreamingValueEl',
              'Shader Stream',
              'shader-stream'
            );
            if (shaderEl) {
              safeSetText(shaderEl, gpuTelemetry.shaderStreamingText, domStats);
              safeSetDataset(shaderEl, 'state', 'ok', domStats);
            }
          } else if (mounted.shaderStreamingValueEl) {
            safeSetText(mounted.shaderStreamingValueEl, '--', domStats);
            safeSetDataset(mounted.shaderStreamingValueEl, 'state', '', domStats);
          }

          if (gpuTelemetry && gpuTelemetry.swapchainColorMode) {
            const colorEl = ensureOptionalRow('swapchainColorValueEl', 'Color Mode', 'color-mode');
            if (colorEl) {
              safeSetText(colorEl, gpuTelemetry.swapchainColorMode, domStats);
              safeSetDataset(colorEl, 'state', 'ok', domStats);
            }
          } else if (mounted.swapchainColorValueEl) {
            safeSetText(mounted.swapchainColorValueEl, '--', domStats);
            safeSetDataset(mounted.swapchainColorValueEl, 'state', '', domStats);
          }
        } else if (diagTarget.explicit) {
          safeSetText(diagTarget.container, diagSummaryText || '--', domStats);
          safeSetDataset(
            diagTarget.container,
            'fps30ComplianceRate',
            frameBudgetTelemetry.fps30ComplianceRate !== null
              ? String(frameBudgetTelemetry.fps30ComplianceRate)
              : '',
            domStats
          );
          safeSetDataset(
            diagTarget.container,
            'dominantBottleneck',
            frameBudgetTelemetry.dominantBottleneck || '',
            domStats
          );
          safeSetDataset(
            diagTarget.container,
            'jsHeapUsedMb',
            memoryTelemetry.jsHeapUsedMb !== null ? String(memoryTelemetry.jsHeapUsedMb) : '',
            domStats
          );
          safeSetDataset(
            diagTarget.container,
            'mailboxLanes',
            ioTelemetry.mailboxLanes !== null ? String(ioTelemetry.mailboxLanes) : '',
            domStats
          );
          safeSetTitle(diagTarget.container, diagSummaryText, domStats);
        }
        }
      }
    }

    this._renderVisibility();
    this._renderScriptedInputBadge();
    this._renderStaleBuildBadge();

    if (
      opts.updateHudStatus === true &&
      this._hud &&
      typeof this._hud.setStatus === 'function'
    ) {
      this._setHudStatus(status.statusText, status.statusLevel);
    }

    return status;
  }

  // --- HUD Visibility Toggle & Scripted-Input Status Indicator (W143) ---

  _getHudRootElement() {
    const els = this._displayElements;
    return els.hudRootEl || els.rootEl || els.hudRoot || this._hudRootEl || null;
  }

  _getScriptedInputBadgeElement() {
    const els = this._displayElements;
    return (
      els.scriptedInputBadge ||
      els.scriptedInputBadgeEl ||
      els.scriptedInputStatusEl ||
      this._scriptedInputBadgeEl ||
      null
    );
  }

  _getStaleBuildBadgeElement() {
    const els = this._displayElements;
    return els.staleBuildBadge || els.staleBuildBadgeEl || this._staleBuildBadgeEl || null;
  }

  _renderStaleBuildBadge() {
    const badgeEl = this._getStaleBuildBadgeElement();
    if (!badgeEl) {
      return;
    }
    const domStats = this._domWriteStats;
    const warning = this._staleBuildWarning;
    if (warning) {
      safeSetHidden(badgeEl, false, domStats);
      safeSetAttribute(badgeEl, 'aria-hidden', 'false', domStats);
      safeSetAttribute(badgeEl, 'aria-label', `Stale build: ${warning}`, domStats);
      safeSetText(badgeEl, 'STALE BUILD', domStats);
      safeSetDataset(badgeEl, 'stale', 'true', domStats);
      safeSetDataset(badgeEl, 'state', 'warn', domStats);
      safeSetTitle(badgeEl, warning, domStats);
    } else {
      safeSetHidden(badgeEl, true, domStats);
      safeSetAttribute(badgeEl, 'aria-hidden', 'true', domStats);
      safeSetAttribute(badgeEl, 'aria-label', 'Build artifacts up to date', domStats);
      safeSetText(badgeEl, 'STALE BUILD', domStats);
      safeSetDataset(badgeEl, 'stale', 'false', domStats);
      safeSetDataset(badgeEl, 'state', 'warn', domStats);
      safeSetTitle(badgeEl, '', domStats);
    }
  }

  /**
   * Updates the amber `STALE BUILD` HUD pill badge from `/api/status` staleness warnings
   * (`wasmStaleWarning`, `shaderPackStaleWarning`) or an explicit warning string.
   *
   * @param {object|string|null|undefined} statusOrWarning
   * @returns {{ stale: boolean, warning: string|null, wasmStaleWarning: string|null, shaderPackStaleWarning: string|null }}
   */
  setStaleBuildStatus(statusOrWarning) {
    let wasmWarn = null;
    let shaderWarn = null;
    let combined = null;

    if (typeof statusOrWarning === 'string') {
      const cleaned = statusOrWarning.trim();
      if (cleaned.length > 0) {
        combined = cleaned;
      }
    } else if (statusOrWarning && typeof statusOrWarning === 'object') {
      if (typeof statusOrWarning.wasmStaleWarning === 'string') {
        const cleaned = statusOrWarning.wasmStaleWarning.trim();
        if (cleaned.length > 0) wasmWarn = cleaned;
      }
      if (typeof statusOrWarning.shaderPackStaleWarning === 'string') {
        const cleaned = statusOrWarning.shaderPackStaleWarning.trim();
        if (cleaned.length > 0) shaderWarn = cleaned;
      }
      const parts = [];
      if (wasmWarn) parts.push(wasmWarn);
      if (shaderWarn) parts.push(shaderWarn);
      if (parts.length > 0) {
        combined = parts.join('\n');
      } else if (typeof statusOrWarning.warning === 'string') {
        const cleaned = statusOrWarning.warning.trim();
        if (cleaned.length > 0) combined = cleaned;
      }
    }

    this._staleBuildWarning = combined;
    this._staleBuildWarnings = Object.freeze({
      wasmStaleWarning: wasmWarn,
      shaderPackStaleWarning: shaderWarn,
    });
    if (!this._visible) {
      this._hiddenRenderDeferred = true;
      this._renderDirty = true;
    } else {
      this._renderStaleBuildBadge();
    }
    return this.getStaleBuildStatus();
  }

  /**
   * Returns current stale-build HUD badge state.
   *
   * @returns {{ stale: boolean, warning: string|null, wasmStaleWarning: string|null, shaderPackStaleWarning: string|null }}
   */
  getStaleBuildStatus() {
    return {
      stale: Boolean(this._staleBuildWarning),
      warning: this._staleBuildWarning,
      wasmStaleWarning: this._staleBuildWarnings.wasmStaleWarning,
      shaderPackStaleWarning: this._staleBuildWarnings.shaderPackStaleWarning,
    };
  }

  _renderVisibility() {
    const rootEl = this._getHudRootElement();
    if (!rootEl) {
      return;
    }
    const domStats = this._domWriteStats;
    const hidden = !this._visible;
    if (hidden) {
      try {
        const doc =
          rootEl.ownerDocument || (typeof document !== 'undefined' ? document : null);
        const activeEl = doc && doc.activeElement ? doc.activeElement : null;
        if (
          activeEl &&
          typeof rootEl.contains === 'function' &&
          rootEl.contains(activeEl) &&
          typeof activeEl.blur === 'function'
        ) {
          activeEl.blur();
        }
      } catch {
        // Ignore focus blur errors on lightweight mock DOM nodes.
      }
    } else if (rootEl.style && rootEl.style.display === 'none') {
      try {
        rootEl.style.display = '';
        domStats.domWrites += 1;
      } catch {
        // Ignore style errors on frozen mocks.
      }
    }
    safeSetHidden(rootEl, hidden, domStats);
    safeSetAttribute(rootEl, 'aria-hidden', hidden ? 'true' : 'false', domStats);
    safeSetDataset(rootEl, 'hudVisible', this._visible ? 'true' : 'false', domStats);
  }

  _renderScriptedInputBadge() {
    const badgeEl = this._getScriptedInputBadgeElement();
    if (!badgeEl) {
      return;
    }
    const domStats = this._domWriteStats;
    const preset = this._scriptedInputPreset;
    if (preset) {
      const label = `Scripted input: ${preset}`;
      safeSetHidden(badgeEl, false, domStats);
      safeSetAttribute(badgeEl, 'aria-hidden', 'false', domStats);
      safeSetText(badgeEl, label, domStats);
      safeSetDataset(badgeEl, 'preset', preset, domStats);
      safeSetDataset(badgeEl, 'active', 'true', domStats);
      safeSetDataset(badgeEl, 'state', 'info', domStats);
      safeSetTitle(badgeEl, label, domStats);
    } else {
      safeSetHidden(badgeEl, true, domStats);
      safeSetAttribute(badgeEl, 'aria-hidden', 'true', domStats);
      safeSetText(badgeEl, '', domStats);
      safeSetDataset(badgeEl, 'preset', '', domStats);
      safeSetDataset(badgeEl, 'active', 'false', domStats);
      safeSetDataset(badgeEl, 'state', '', domStats);
      safeSetTitle(badgeEl, '', domStats);
    }
  }

  /**
   * Returns whether the HUD root container is currently visible (default `true`).
   *
   * @returns {boolean}
   */
  isVisible() {
    return this._visible;
  }

  /**
   * Sets HUD visibility, updating the bound root HUD element's `hidden`,
   * `aria-hidden`, and `data-hud-visible` attributes cleanly. Safe no-op when
   * no DOM root element is bound or after `destroy()`.
   *
   * @param {boolean} visible
   * @returns {boolean} Current HUD visibility.
   */
  setVisible(visible) {
    if (this._destroyed || this._inSetVisible) {
      return this._visible;
    }
    const nextVisible = Boolean(visible);
    const becameVisible = nextVisible && !this._visible;
    this._inSetVisible = true;
    try {
      this._visible = nextVisible;
      this._renderVisibility();
      const panel = this._getGpuBootPanel();
      if (panel) {
        try {
          if (this._visible && typeof panel.show === 'function') {
            panel.show();
          } else if (!this._visible && typeof panel.hide === 'function') {
            panel.hide();
          }
        } catch {
          // Ignore optional panel visibility errors.
        }
      }
      if (becameVisible && (this._hiddenRenderDeferred || this._renderDirty)) {
        this._renderStaleBuildBadge();
        this._renderBootDiagnostics({ updateHudStatus: false, force: true, skipStatusReturn: true });
      }
      if (this._hud && typeof this._hud.setVisible === 'function') {
        try {
          this._hud.setVisible(this._visible);
        } catch {
          // Ignore optional HUD visibility callback errors.
        }
      }
      return this._visible;
    } finally {
      this._inSetVisible = false;
    }
  }

  /**
   * Toggles HUD visibility between visible and hidden.
   *
   * @returns {boolean} New HUD visibility.
   */
  toggleVisible() {
    if (this._destroyed) {
      return this._visible;
    }
    return this.setVisible(!this._visible);
  }

  /**
   * Alias for `toggleVisible()`.
   *
   * @returns {boolean} New HUD visibility.
   */
  toggleVisibility() {
    return this.toggleVisible();
  }

  /**
   * Zero-layout-read check for whether `#hud` is currently collapsed (`#hud.collapsed`).
   *
   * @returns {boolean}
   */
  _isHudCollapsed() {
    if (this._collapsed) {
      return true;
    }
    const rootEl = this._getHudRootElement();
    if (!rootEl || typeof rootEl !== 'object') {
      return false;
    }
    try {
      if (rootEl.classList && typeof rootEl.classList.contains === 'function') {
        return Boolean(rootEl.classList.contains('collapsed'));
      }
      if (typeof rootEl.className === 'string' && rootEl.className.length > 0) {
        return /(?:^|\s)collapsed(?:\s|$)/.test(rootEl.className);
      }
    } catch {
      // Ignore read errors on mock elements.
    }
    return false;
  }

  /**
   * Returns whether the HUD panel is currently collapsed.
   *
   * @returns {boolean}
   */
  isCollapsed() {
    return this._isHudCollapsed();
  }

  /**
   * Sets collapsed HUD state (hiding `#hud-body` while keeping header pills live).
   * Uncollapsing flushes any deferred `#hud-body` telemetry writes immediately.
   *
   * @param {boolean} collapsed
   * @returns {boolean}
   */
  setCollapsed(collapsed) {
    if (this._destroyed) {
      return this._isHudCollapsed();
    }
    const nextCollapsed = Boolean(collapsed);
    const wasCollapsed = this._isHudCollapsed();
    this._collapsed = nextCollapsed;
    const rootEl = this._getHudRootElement();
    if (rootEl && rootEl.classList && typeof rootEl.classList.toggle === 'function') {
      try {
        rootEl.classList.toggle('collapsed', nextCollapsed);
      } catch {
        // Ignore mock classList errors.
      }
    }
    if (!nextCollapsed && (wasCollapsed || this._collapsedRenderDeferred || this._renderDirty)) {
      this._collapsedRenderDeferred = false;
      if (this._visible) {
        this._renderBootDiagnostics({ updateHudStatus: false, force: true, skipStatusReturn: true });
      }
    }
    return this._isHudCollapsed();
  }

  /**
   * Returns whether strict zero-DOM-write capture mode is active while hidden (`?hud=0`).
   *
   * @returns {boolean}
   */
  getSkipHiddenDomWrites() {
    return this._skipHiddenDomWrites;
  }

  /**
   * Enables or disables strict zero-DOM-write mode while hidden (e.g. `?hud=0` capture).
   *
   * @param {boolean} skip
   * @returns {boolean}
   */
  setSkipHiddenDomWrites(skip) {
    this._skipHiddenDomWrites = Boolean(skip);
    return this._skipHiddenDomWrites;
  }

  /**
   * Binds a 3D gameplay `<canvas>` viewport to `ViewportUxController` for safe
   * user-gesture AudioContext unlock, Pointer Lock camera look (never swallowing Escape),
   * and Fullscreen transitions without ever modifying canvas resolution or DPR.
   *
   * @param {object} canvas
   * @param {object} [options]
   * @returns {() => void} Idempotent unbind function.
   */
  bindViewport(canvas, options = {}) {
    if (this._destroyed || !canvas || typeof canvas !== 'object') {
      return () => {};
    }
    this.unbindViewport();
    const opts = isPlainObject(options) ? options : {};
    const appUnlock =
      !opts.unlockAudio && this._app && typeof this._app.unlockAudio === 'function'
        ? (source) => this._app.unlockAudio(source)
        : opts.unlockAudio || null;
    const ux = new ViewportUxController({
      ...opts,
      canvas,
      unlockAudio: appUnlock,
      now: opts.now || this._now,
    });
    this._viewportUx = ux;
    let active = true;
    return () => {
      if (!active) return;
      active = false;
      if (this._viewportUx === ux) {
        this.unbindViewport();
      }
    };
  }

  /**
   * Detaches any active `ViewportUxController` cleanly. Idempotent.
   */
  unbindViewport() {
    const ux = this._viewportUx;
    this._viewportUx = null;
    if (ux && typeof ux.destroy === 'function') {
      try {
        ux.destroy();
      } catch {
        // Ignore teardown errors.
      }
    }
  }

  /**
   * Resumes a suspended AudioContext cleanly via the bound viewport controller or app.
   *
   * @param {string} [source='hud']
   */
  async unlockAudio(source = 'hud') {
    if (this._destroyed) {
      return { ok: false, unlocked: false, state: 'destroyed', source, error: 'HudController destroyed' };
    }
    if (this._viewportUx) {
      return this._viewportUx.unlockAudio(source);
    }
    if (this._app && typeof this._app.unlockAudio === 'function') {
      try {
        await this._app.unlockAudio(source);
        return { ok: true, unlocked: true, state: 'running', source, error: null };
      } catch (err) {
        return {
          ok: false,
          unlocked: false,
          state: 'suspended',
          source,
          error: toErrorMessage(err, 'Audio unlock failed'),
        };
      }
    }
    return { ok: false, unlocked: false, state: 'unknown', source, error: 'No audio target bound' };
  }

  async requestPointerLock(options = {}) {
    if (!this._viewportUx) {
      return { ok: false, locked: false, error: 'No viewport bound' };
    }
    return this._viewportUx.requestPointerLock(options);
  }

  async exitPointerLock() {
    if (!this._viewportUx) {
      return { ok: true, locked: false, error: null };
    }
    return this._viewportUx.exitPointerLock();
  }

  async togglePointerLock(options = {}) {
    if (!this._viewportUx) {
      return { ok: false, locked: false, error: 'No viewport bound' };
    }
    return this._viewportUx.togglePointerLock(options);
  }

  async requestFullscreen() {
    if (!this._viewportUx) {
      return { ok: false, fullscreen: false, error: 'No viewport bound' };
    }
    return this._viewportUx.requestFullscreen();
  }

  async exitFullscreen() {
    if (!this._viewportUx) {
      return { ok: true, fullscreen: false, error: null };
    }
    return this._viewportUx.exitFullscreen();
  }

  async toggleFullscreen() {
    if (!this._viewportUx) {
      return { ok: false, fullscreen: false, error: 'No viewport bound' };
    }
    return this._viewportUx.toggleFullscreen();
  }

  getViewportState() {
    return this._viewportUx ? this._viewportUx.getState() : null;
  }

  /**
   * Attaches a `keydown` listener on `target` (defaulting to `window` or `document`
   * when available) that toggles HUD visibility on `key` (default `'F3'`) without
   * interfering with text inputs (`<input>`, `<textarea>`, `<select>`, or
   * `contenteditable` targets) or modifier chords. Replaces any previous toggle
   * key binding to prevent duplicate listeners.
   *
   * @param {EventTarget|null|undefined} [target]
   * @param {string} [key='F3']
   * @returns {() => void} Idempotent unbind function.
   */
  bindToggleKey(target, key = DEFAULT_TOGGLE_KEY) {
    if (this._destroyed) {
      return () => {};
    }

    let resolvedTarget = target;
    if (resolvedTarget === undefined) {
      if (typeof window !== 'undefined' && window) {
        resolvedTarget = window;
      } else if (typeof document !== 'undefined' && document) {
        resolvedTarget = document;
      } else {
        resolvedTarget = null;
      }
    }

    if (resolvedTarget === null) {
      this.unbindToggleKey();
      return () => {};
    }

    if (
      typeof resolvedTarget !== 'object' ||
      typeof resolvedTarget.addEventListener !== 'function' ||
      typeof resolvedTarget.removeEventListener !== 'function'
    ) {
      throw new TypeError(
        'bindToggleKey requires an EventTarget with addEventListener/removeEventListener'
      );
    }

    const normalizedKey =
      typeof key === 'string' && key.trim().length > 0 ? key.trim() : DEFAULT_TOGGLE_KEY;
    const expectedKeyLower = normalizedKey.toLowerCase();

    this.unbindToggleKey();

    const handler = (event) => {
      if (this._destroyed || !event || typeof event !== 'object') {
        return;
      }
      if (event.defaultPrevented || event.repeat) {
        return;
      }
      if (event.ctrlKey || event.altKey || event.metaKey) {
        return;
      }
      const eventKey = typeof event.key === 'string' ? event.key : '';
      const eventCode = typeof event.code === 'string' ? event.code : '';
      const matchesKey =
        eventKey.toLowerCase() === expectedKeyLower ||
        (eventCode.length > 0 && eventCode.toLowerCase() === expectedKeyLower);
      if (!matchesKey) {
        return;
      }
      if (isEditableEventTarget(event.target)) {
        return;
      }
      if (typeof event.preventDefault === 'function') {
        try {
          event.preventDefault();
        } catch {
          // Ignore preventDefault errors on synthetic events.
        }
      }
      this.toggleVisible();
    };

    resolvedTarget.addEventListener('keydown', handler);
    this._toggleKeyBinding = {
      target: resolvedTarget,
      key: normalizedKey,
      handler,
    };

    let active = true;
    return () => {
      if (!active) return;
      active = false;
      if (this._toggleKeyBinding && this._toggleKeyBinding.handler === handler) {
        this.unbindToggleKey();
      }
    };
  }

  /**
   * Removes any `keydown` shortcut listener previously attached via `bindToggleKey()`.
   * Idempotent.
   */
  unbindToggleKey() {
    const binding = this._toggleKeyBinding;
    this._toggleKeyBinding = null;
    if (!binding) {
      return;
    }
    try {
      binding.target.removeEventListener('keydown', binding.handler);
    } catch {
      // Ignore teardown errors from detached/mock targets.
    }
  }

  /**
   * Returns the currently active sanitized scripted-input preset name, or `null`
   * when no scripted-input playback is active.
   *
   * @returns {string|null}
   */
  getScriptedInputStatus() {
    return this._scriptedInputPreset;
  }

  /**
   * Updates the scripted-input status indicator. Strictly validates preset names
   * against `/^[a-z0-9][a-z0-9_-]{0,31}$/i` (rejecting paths, URLs, or arbitrary
   * text to `null`), stores `scriptedInputPreset`, and renders cleanly into any
   * bound badge element and HUD status line.
   *
   * @param {string|null|undefined} presetOrNull
   * @param {{ updateHudStatus?: boolean }} [options]
   * @returns {string|null} Sanitized active preset name or `null`.
   */
  setScriptedInputStatus(presetOrNull, options = {}) {
    if (this._destroyed) {
      return this._scriptedInputPreset;
    }
    const opts = isPlainObject(options) ? options : {};
    this._scriptedInputPreset = sanitizeScriptedInputPreset(presetOrNull);
    if (!this._visible && this._skipHiddenDomWrites && opts.force !== true) {
      this._hiddenRenderDeferred = true;
      this._renderDirty = true;
      return this._scriptedInputPreset;
    }
    this._renderScriptedInputBadge();
    this._renderBootDiagnostics({
      updateHudStatus: opts.updateHudStatus !== false,
      force: opts.force === true,
    });
    return this._scriptedInputPreset;
  }

  /**
   * Switches the active input profile via `inputProfiles.setActiveProfile(profileId)`
   * and persists it via `inputProfiles.save()`.
   *
   * @param {string} profileId
   */
  async switchInputProfile(profileId) {
    const action = HUD_ACTIONS.SWITCH_INPUT_PROFILE;
    if (!this._inputProfiles || typeof this._inputProfiles.setActiveProfile !== 'function') {
      return this._finishAction(
        action,
        false,
        'Input profile manager unavailable; cannot switch profile.',
        { error: 'Input profile manager is not configured' },
        'warn'
      );
    }

    try {
      const profile = this._inputProfiles.setActiveProfile(profileId);
      let persisted = false;
      if (typeof this._inputProfiles.save === 'function') {
        persisted = Boolean(this._inputProfiles.save());
      }

      this._syncBoundControlState();

      const label = profile && profile.name ? `${profile.name} (${profile.id})` : String(profileId);
      const summary = `Switched input profile to ${label}${persisted ? ' (saved)' : ''}.`;

      return this._finishAction(
        action,
        true,
        summary,
        { profileId: profile ? profile.id : profileId, profile, persisted },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to switch input profile');
      return this._finishAction(
        action,
        false,
        `Failed to switch input profile: ${error}`,
        { error, profileId }
      );
    }
  }

  /**
   * Toggles the WebGPU G5 smoke demo via `sessionController` (stopping if currently
   * running smoke demo, restarting with `{ preferSmoke: true }` if running Wasm64,
   * or starting with `{ preferSmoke: true }` if idle/stopped/error). Falls back to
   * `smokeDemoRunner.start()` / `stop()` when no `sessionController` is configured.
   */
  async toggleSmokeDemo() {
    const action = HUD_ACTIONS.TOGGLE_SMOKE_DEMO;
    const hasSession =
      this._sessionController &&
      typeof this._sessionController.start === 'function' &&
      typeof this._sessionController.stop === 'function';
    const hasSmokeRunner =
      this._smokeDemoRunner &&
      typeof this._smokeDemoRunner.start === 'function' &&
      typeof this._smokeDemoRunner.stop === 'function';

    if (!hasSession && !hasSmokeRunner) {
      return this._finishAction(
        action,
        false,
        'Session controller unavailable; cannot toggle smoke demo.',
        { error: 'Session controller is not configured' },
        'warn'
      );
    }

    try {
      if (hasSession) {
        const currentState = this._getSessionState();

        if (currentState === SESSION_STATE.RUNNING_SMOKE) {
          const sessionResult = await this._sessionController.stop();
          const state = this._getSessionState();
          this._explicitBootMode = null;
          this._renderBootDiagnostics({ updateHudStatus: false });
          const summary = 'Stopped smoke demo session.';
          return this._finishAction(
            action,
            true,
            summary,
            { running: false, state, sessionResult },
            'info'
          );
        }

        const sessionResult =
          currentState === SESSION_STATE.RUNNING_WASM &&
          typeof this._sessionController.restart === 'function'
            ? await this._sessionController.restart({ preferSmoke: true })
            : await this._sessionController.start({ preferSmoke: true });

        const state = this._getSessionState();
        if (sessionResult && sessionResult.ok === false) {
          this._renderBootDiagnostics({ updateHudStatus: false });
          const error = toErrorMessage(
            sessionResult.error ||
              (Array.isArray(sessionResult.reasons) ? sessionResult.reasons[0] : null),
            'Failed to start smoke demo'
          );
          return this._finishAction(
            action,
            false,
            `Failed to start smoke demo: ${error}`,
            { error, running: false, state, sessionResult }
          );
        }

        this._explicitBootMode = null;
        this._renderBootDiagnostics({ updateHudStatus: false });
        const summary = `Started smoke demo session (state: ${state}).`;
        return this._finishAction(
          action,
          true,
          summary,
          { running: state === SESSION_STATE.RUNNING_SMOKE, state, sessionResult },
          'ok'
        );
      }

      // Direct SmokeDemoRunner fallback when no RuntimeSessionController is supplied.
      if (this._smokeDemoRunner.running) {
        this._smokeDemoRunner.stop();
        this._explicitBootMode = null;
        this._renderBootDiagnostics({ updateHudStatus: false });
        return this._finishAction(
          action,
          true,
          'Stopped smoke demo runner.',
          { running: false, state: this._getSessionState() },
          'info'
        );
      }

      this._smokeDemoRunner.start();
      this._explicitBootMode = null;
      this._renderBootDiagnostics({ updateHudStatus: false });
      return this._finishAction(
        action,
        true,
        'Started smoke demo runner.',
        { running: Boolean(this._smokeDemoRunner.running), state: this._getSessionState() },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to toggle smoke demo');
      return this._finishAction(action, false, `Failed to toggle smoke demo: ${error}`, {
        error,
        state: this._getSessionState(),
      });
    }
  }

  /**
   * Cleanly restarts the active runtime session via `sessionController.restart({ preferSmoke })`.
   *
   * @param {{ preferSmoke?: boolean }} [options]
   */
  async restartSession(options = {}) {
    const action = HUD_ACTIONS.RESTART_SESSION;
    const preferSmoke = Boolean(options && typeof options === 'object' && options.preferSmoke);

    if (!this._sessionController || typeof this._sessionController.restart !== 'function') {
      return this._finishAction(
        action,
        false,
        'Session controller unavailable; cannot restart session.',
        { error: 'Session controller is not configured' },
        'warn'
      );
    }

    try {
      this._captureAppFramesBaseline();
      this._loadedSideModuleCount = 0;
      this._loadedSideModuleNames = [];
      this._currentSideModule = null;
      this._runtimeInitialized = false;
      this._gpuTelemetry = createInitialGpuTelemetry();
      this._lastRawGpuAdapter = undefined;
      this._validationErrors = [];
      this._validationErrorCount = 0;
      this._validationErrorSeq = 0;
      this._audioTelemetry = createInitialAudioTelemetry();
      this._pthreadTelemetry = createInitialPthreadTelemetry();
      this._frameBudgetTelemetry = createInitialFrameBudgetTelemetry();
      this._memoryTelemetry = createInitialMemoryTelemetry();
      this._ioTelemetry = createInitialIoTelemetry();
      this._opfsTelemetry = createInitialOpfsTelemetry();
      this._explicitOpfsHitRatePct = null;
      this._hasGpuTelemetry = false;
      this._hasAudioTelemetry = false;
      this._hasGuestAudioTelemetry = false;
      this._hasPthreadTelemetry = false;
      this._hasFrameBudgetTelemetry = false;
      this._hasMemoryTelemetry = false;
      this._hasIoTelemetry = false;
      this._hasOpfsTelemetry = false;
      this._liveFramesPresented = 0;
      this._liveFps = 0;
      this._fpsSamples = [];
      this._bootStage = null;
      this._bootStageIndex = -1;
      this._bootProgressPct = 0;
      this._bootReadyForSplash = false;
      this._bootElapsedMs = 0;
      this._bootMilestoneTimings = createInitialBootMilestoneTimings();
      this._lastPushedBootStage = null;
      this._lastPushedProgressPct = -1;
      this._lastExternalHudStatus = null;
      this._lastConciseHudStatus = null;

      this._renderBootDiagnostics({ updateHudStatus: false, force: true });
      this._pushHudMetrics({
        framesPresented: 0,
        totalFrames: 0,
        fps: 0,
        bootSummary: {
          stage: 'BOOTING',
          progressPct: 0,
          readyForSplash: false,
          elapsedMs: 0,
        },
      });

      const sessionResult = await this._sessionController.restart({ preferSmoke });
      const state = this._getSessionState();
      const mode = this._getSessionMode();

      if (sessionResult && sessionResult.ok === false) {
        this._explicitBootMode = null;
        this._renderBootDiagnostics({ updateHudStatus: false, force: true });
        const error = toErrorMessage(
          sessionResult.error ||
            (Array.isArray(sessionResult.reasons) ? sessionResult.reasons[0] : null),
          'Session restart failed'
        );
        return this._finishAction(
          action,
          false,
          `Failed to restart session: ${error}`,
          { error, state, mode, preferSmoke, sessionResult }
        );
      }

      this._explicitBootMode = null;
      this._renderBootDiagnostics({ updateHudStatus: false, force: true });
      this._pushHudMetrics({
        framesPresented: this._liveFramesPresented,
        totalFrames: this._liveFramesPresented,
        fps: this._liveFps,
        ...(this._bootStage
          ? {}
          : {
              bootSummary: {
                stage: 'BOOTING',
                progressPct: 0,
                readyForSplash: false,
                elapsedMs: 0,
              },
            }),
      });

      const summary = `Restarted runtime session (mode: ${mode}, state: ${state}).`;
      return this._finishAction(
        action,
        true,
        summary,
        { state, mode, preferSmoke, sessionResult },
        'ok'
      );
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to restart session');
      return this._finishAction(action, false, `Failed to restart session: ${error}`, {
        error,
        state: this._getSessionState(),
        mode: this._getSessionMode(),
        preferSmoke,
      });
    }
  }

  // --- DOM Control Wiring ---

  /**
   * Binds DOM click/change handlers for any provided HUD control elements.
   * Replaces any previously bound controls to avoid duplicate listeners.
   *
   * @param {{
   *   clearCacheBtn?: EventTarget|null,
   *   exportSavesBtn?: EventTarget|null,
   *   recordTraceBtn?: EventTarget|null,
   *   exportTraceBtn?: EventTarget|null,
   *   exportCrashBtn?: EventTarget|null,
   *   exportMissingShadersBtn?: EventTarget|null,
   *   restartBtn?: EventTarget|null,
   *   smokeDemoBtn?: EventTarget|null,
   *   profileSelect?: EventTarget|null,
   * }} [buttonMap]
   * @returns {() => void} Idempotent unbind function.
   */
  bindButtons(buttonMap = {}) {
    if (buttonMap !== undefined && (buttonMap === null || typeof buttonMap !== 'object')) {
      throw new TypeError('bindButtons expects an object mapping control names to DOM elements');
    }

    this.unbindButtons();

    const map = buttonMap || {};
    const handlersByKey = {
      clearCacheBtn: () => {
        void this.clearOpfsCache();
      },
      exportSavesBtn: () => {
        void this.exportSaves();
      },
      recordTraceBtn: () => {
        void this.toggleGpuRecording();
      },
      exportTraceBtn: () => {
        void this.exportGpuTrace();
      },
      exportCrashBtn: () => {
        void this.exportCrashReport();
      },
      exportMissingShadersBtn: () => {
        void this.exportMissingShaders();
      },
      restartBtn: () => {
        void this.restartSession();
      },
      smokeDemoBtn: () => {
        void this.toggleSmokeDemo();
      },
      profileSelect: (event) => {
        const el = map.profileSelect;
        const selected =
          event && event.target && typeof event.target.value === 'string'
            ? event.target.value
            : el && typeof el.value === 'string'
              ? el.value
              : '';
        void this.switchInputProfile(selected);
      },
    };

    for (const [key, eventType] of SUPPORTED_BUTTON_BINDINGS) {
      const element = map[key];
      if (element === undefined || element === null) {
        continue;
      }
      validateEventTarget(element, key);
      const handler = handlersByKey[key];
      element.addEventListener(eventType, handler);
      this._boundListeners.push({ key, element, eventType, handler });
      this._boundElements[key] = element;
    }

    let hasDisplayOverride = false;
    for (const key of SUPPORTED_DISPLAY_ELEMENTS) {
      const element = map[key];
      if (element !== undefined && element !== null && typeof element === 'object') {
        this._displayElements[key] = element;
        hasDisplayOverride = true;
      }
    }

    this._syncBoundControlState();
    if (hasDisplayOverride) {
      this._renderBootDiagnostics({
        updateHudStatus: false,
        force: true,
        recordRenderTimestamp: false,
      });
    }

    let active = true;
    return () => {
      if (!active) return;
      active = false;
      this.unbindButtons();
    };
  }

  /**
   * Removes all DOM event listeners previously attached via `bindButtons()`. Idempotent.
   */
  unbindButtons() {
    for (const entry of this._boundListeners) {
      try {
        entry.element.removeEventListener(entry.eventType, entry.handler);
      } catch {
        // Ignore teardown errors from detached/mock elements.
      }
    }
    this._boundListeners = [];
    this._boundElements = {};
  }

  /**
   * Tears down all bound DOM listeners and marks this controller destroyed. Idempotent.
   */
  destroy() {
    this._detachHudLogObserver();
    this._detachHudMetricsObserver();
    this._detachHudStatusObserver();
    this.unbindToggleKey();
    this.unbindViewport();
    this.unbindButtons();
    this.unbindDisplayElements();
    this._unbindDiagnosticsDisclosureToggle();
    this._diagTargetCache = null;
    this._resetDomWriteCache();
    this._fpsSamples.length = 0;
    this._hudRootEl = null;
    this._scriptedInputBadgeEl = null;
    this._staleBuildBadgeEl = null;
    this._renderDirty = false;
    this._hiddenRenderDeferred = false;
    this._collapsedRenderDeferred = false;
    this._diagnosticsRenderDeferred = false;
    this._lastRenderTimestampMs = null;
    this._destroyed = true;
  }

  // --- State Introspection ---

  /**
   * Returns current HUD control states across recording, session lifecycle,
   * active input profile, and last executed action.
   */
  getState() {
    return {
      isRecording: this._isRecording(),
      sessionState: this._getSessionState(),
      sessionMode: this._getSessionMode(),
      activeProfileId: this._getActiveProfileId(),
      lastAction: this._lastAction ? { ...this._lastAction } : null,
      boundControlCount: this._boundListeners.length,
      destroyed: this._destroyed,
    };
  }

  /**
   * Returns a complete defensive HUD snapshot including control state, visibility,
   * scripted-input status, boot diagnostics, render stats, and honest GPU/Audio/Pthread telemetry.
   */
  getSnapshot() {
    const bootStatus = this.getBootStatus();
    const telemetry = this.getTelemetry();
    return formatHudSnapshot({
      baseState: this.getState(),
      visible: this._visible,
      scriptedInputPreset: this._scriptedInputPreset,
      bootStatus,
      telemetry,
      domWriteStats: this._domWriteStats,
      minRenderIntervalMs: this._minRenderIntervalMs,
      throttledRenders: this._throttledRenders,
      renderStats: this.getRenderStats(),
    });
  }

  /**
   * Returns a defensive diagnostics snapshot surfacing 30 FPS frame-budget status,
   * dominant bottleneck, JS heap memory MB, HTTPFS I/O mailbox lanes & concurrency,
   * live audio ring frames drained, OPFS warm-boot hit rate, and full HUD telemetry & boot status.
   */
  getDiagnosticsSnapshot() {
    return formatDiagnosticsSnapshot(this.getSnapshot());
  }
}

export default HudController;
