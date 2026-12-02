// Configuration constants, URL/query parsers, environment resolvers, and
// pure sanitization/normalization helpers extracted from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import {
  FIRST_VISIBLE_FRAME_ANCHOR_PRESETS,
  INPUT_SCRIPT_PRESETS,
} from '../input/input_bridge.js';
import { FRAME_BOTTLENECKS } from '../telemetry/perf_monitor.js';
import { sanitizeString } from '../telemetry/crash_report.js';
import { FAST_BOOT_MILESTONES, sanitizeGpuAdapter } from '../telemetry/boot_tracer.js';

export const GUEST_RELAUNCH_MESSAGE_TYPE = 'guest-relaunch';
export const MAX_GUEST_RELAUNCHES = 3;
const GUEST_RELAUNCH_COUNT_KEY = 'pg6.guestRelaunchCount';

/** Clears the self-relaunch counter (called once a boot presents its first frame). */
export function resetGuestRelaunchCount(windowObj) {
  try {
    if (windowObj && windowObj.sessionStorage) {
      windowObj.sessionStorage.removeItem(GUEST_RELAUNCH_COUNT_KEY);
    }
  } catch {
    // Ignore storage failures.
  }
}

/**
 * Counts a guest self-relaunch in sessionStorage and says whether another one is allowed
 * (at most MAX_GUEST_RELAUNCHES per tab session, so a relaunch loop cannot spin forever).
 * Without storage the relaunch is allowed.
 */
export function shouldRelaunchGuest(windowObj, max = MAX_GUEST_RELAUNCHES) {
  const safeMax = toNonNegativeInt(max, MAX_GUEST_RELAUNCHES);
  if (safeMax === 0) {
    return false;
  }
  let storage = null;
  try {
    storage = windowObj && windowObj.sessionStorage ? windowObj.sessionStorage : null;
  } catch {
    storage = null;
  }
  if (!storage) {
    return true;
  }
  try {
    const rawCount = Number.parseInt(storage.getItem(GUEST_RELAUNCH_COUNT_KEY) || '0', 10);
    const count = Number.isFinite(rawCount) && rawCount > 0 ? Math.floor(rawCount) : 0;
    if (count >= safeMax) {
      return false;
    }
    storage.setItem(GUEST_RELAUNCH_COUNT_KEY, String(count + 1));
  } catch {
    // Storage failures never block the relaunch.
  }
  return true;
}

export const DEFAULT_LOADER_URL = new URL('../loader.js', import.meta.url).href;
export const DEFAULT_SHADER_PACK_URL = '/shaders/fallback.wgsl.pack';
export const DEFAULT_DUMP_ENDPOINT = '/__pg6_dump/';
export const DEFAULT_VIEWPORT_WIDTH = 640;
export const DEFAULT_VIEWPORT_HEIGHT = 360;
export const DEFAULT_CANVAS_FORMAT = 'bgra8unorm';
export const DEFAULT_MAX_VALIDATION_ERRORS = 32;
export const DEFAULT_SPLASH_FADE_OUT_MS = 220;
export const DEFAULT_STREAM_SHADERS_THRESHOLD_MB = 64;
export const DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES =
  DEFAULT_STREAM_SHADERS_THRESHOLD_MB * 1024 * 1024;
export const MAX_STREAM_THRESHOLD_MB = 4096;
export const MAX_STREAM_THRESHOLD_BYTES = MAX_STREAM_THRESHOLD_MB * 1024 * 1024;
export const MIN_STREAM_THRESHOLD_BYTES = 1;

export const BYTES_PER_MIB = 1024 * 1024;
const SAFE_INPUT_SCRIPT_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const POSITIVE_DECIMAL_RE = /^(?:\d+(?:\.\d+)?|\.\d+)$/;

const BUILTIN_INPUT_SCRIPT_PRESETS = Object.freeze([
  'start-screen',
  'menu-flow',
  'calibration-skip',
  'intro-watch',
]);

const ALLOWED_INPUT_SCRIPT_PRESETS = (() => {
  const map = new Map();
  if (INPUT_SCRIPT_PRESETS && typeof INPUT_SCRIPT_PRESETS === 'object') {
    const keys = Object.keys(INPUT_SCRIPT_PRESETS);
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      const lower = key.toLowerCase();
      if (SAFE_INPUT_SCRIPT_RE.test(lower)) {
        map.set(lower, key);
      }
    }
  }
  for (let i = 0; i < BUILTIN_INPUT_SCRIPT_PRESETS.length; i += 1) {
    const preset = BUILTIN_INPUT_SCRIPT_PRESETS[i];
    if (!map.has(preset)) {
      map.set(preset, preset);
    }
  }
  return map;
})();

const FIRST_VISIBLE_FRAME_ANCHOR_PRESET_SET = new Set(
  Array.isArray(FIRST_VISIBLE_FRAME_ANCHOR_PRESETS) ? FIRST_VISIBLE_FRAME_ANCHOR_PRESETS : []
);

export function resolveInputScriptStartOptions(preset, callerOptions) {
  const hasCallerOptions = Boolean(
    callerOptions && typeof callerOptions === 'object' && !Array.isArray(callerOptions)
  );
  if (!FIRST_VISIBLE_FRAME_ANCHOR_PRESET_SET.has(preset)) {
    return hasCallerOptions ? { ...callerOptions } : null;
  }
  if (
    hasCallerOptions &&
    (callerOptions.startOn !== undefined || callerOptions.waitForFirstVisibleFrame !== undefined)
  ) {
    return { ...callerOptions };
  }
  return hasCallerOptions
    ? { ...callerOptions, startOn: 'FIRST_VISIBLE_FRAME' }
    : { startOn: 'FIRST_VISIBLE_FRAME' };
}

export function buildPreloaderStreamOptions(streamConfig) {
  if (streamConfig && isPositiveFinite(streamConfig.streamThresholdBytes)) {
    return {
      streamThresholdBytes: streamConfig.streamThresholdBytes,
    };
  }
  return {};
}

export const MAX_VALIDATION_ERROR_MESSAGE_LENGTH = 512;
export const MAX_VALIDATION_ERROR_CODE_LENGTH = 64;
const MAX_TELEMETRY_URL_LENGTH = 512;
const MAX_SIDE_MODULE_URLS = 256;
const ABSOLUTE_URL_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;
const HTTP_SCHEME_RE = /^https?:/i;
const WASM_EXT_RE = /\.wasm$/i;
const WIN_DRIVE_PREFIX_RE = /^[a-zA-Z]:[\\/]/;
const POSIX_HOST_ROOT_RE =
  /^\/(?:home|Users|root|tmp|var|etc|opt|usr|mnt|media|Volumes|private|srv|proc|sys|dev|run|Library|Applications)(?:\/|$)/i;
const CONTROL_CHAR_RE = /[\x00-\x1F\x7F]/;
const CONTROL_CHARS_STRIP_RE = /[\x00-\x1F\x7F]+/g;
const CRLF_TAB_RE = /[\r\n\t]+/g;
const MULTI_SPACE_RE = /\s{2,}/g;
const QUERY_OR_HASH_RE = /[?#]/;
const LEADING_SLASHES_RE = /^\/+/;
const WHITESPACE_OR_HYPHEN_RE = /[\s-]+/g;
const SCRIPT_TAG_RE = /<script\b[\s\S]*?<\/script>/gi;
const HTML_TAG_RE = /<[^>]*>/g;
const INLINE_URL_RE = /\b(?:https?|file|data|javascript|ftp|wss?):\/\/[^\s"'`<>)\]},;]*/gi;
const INLINE_SCHEME_RE = /\b(?:javascript|data):[^\s"'`<>)\]},;]*/gi;
const STACK_MULTILINE_RE = /\r?\n[ \t]*at[ \t]+[\s\S]*$/;
const STACK_INLINE_RE =
  /\s+at\s+(?:[A-Za-z0-9_.$<>]+\s+\([^)]*:\d+:\d+\)|(?:file:\/\/|https?:\/\/|[A-Za-z]:[\\/]|\/)[^\s)]+:\d+:\d+)/g;
const DATA_URI_BASE64_RE = /\bdata:[^\s;,'"`<>]+;base64,[A-Za-z0-9+/=]{16,}/gi;
const BYTE_CSV_DUMP_RE = /(?:\b(?:0x)?[0-9a-fA-F]{1,4}\s*,\s*){16,}(?:0x)?[0-9a-fA-F]{1,4}\b/g;
const HEX_SPACED_DUMP_RE = /(?:\b[0-9a-fA-F]{2}\s+){16,}[0-9a-fA-F]{2}\b/g;
const HEX_LONG_DUMP_RE = /\b(?:0x)?[0-9a-fA-F]{48,}\b/g;
const BASE64_BLOB_RE =
  /(^|[\s"'`(\[=,:])[A-Za-z0-9+/]{64,}={0,2}(?=$|[\s"'`)\]=,.;:])/g;
const TILDE_HOST_PATH_RE = /(^|[\s"'`(\[=,:])~\/[^\s"'`)\]]+/g;
const WASM64_DESCRIPTOR_KEYS = Object.freeze(['address', 'index']);
const ADAPTER_FALLBACK_KEYS = Object.freeze([
  'gpuAdapter',
  'gpu_adapter',
  'adapterLabel',
  'adapter_label',
  'label',
  'description',
  'device',
  'name',
]);
const BOOT_URL_PROPS = Object.freeze(['url', 'path', 'href']);
const EMPTY_BOOT_URL_OPTIONS = Object.freeze({
  inputScript: null,
  streamThresholdMb: DEFAULT_STREAM_SHADERS_THRESHOLD_MB,
  streamThresholdBytes: DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
  dumpPipelines: false,
  allowDumpWrites: false,
  dumpEndpoint: null,
});
const PICK_NOT_FOUND = Object.freeze({ found: false, value: undefined });
let cachedNativeWasm64MemoryCtor = null;
let cachedNativeWasm64Result = false;

const INDIRECT_DISPATCH_ALIASES = Object.freeze({
  shard: 'shard',
  sharded: 'shard',
  'shard-dispatch': 'shard',
  shard_dispatch: 'shard',
  'split-shard': 'shard',
  split_shard: 'shard',
  table: 'table',
  'indirect-table': 'table',
  indirect_table: 'table',
  'wasm-table': 'table',
  wasm_table: 'table',
  monolithic: 'table',
});

const AUDIO_OUTPUT_STATE_ALIASES = Object.freeze({
  running: 'running',
  active: 'running',
  playing: 'running',
  suspended: 'suspended',
  paused: 'suspended',
  closed: 'closed',
  stopped: 'closed',
  interrupted: 'interrupted',
  idle: 'idle',
  ready: 'idle',
  uninitialized: 'idle',
  degraded: 'degraded',
  fallback: 'degraded',
  error: 'error',
  failed: 'error',
  unknown: 'unknown',
});

export const LOADER_TELEMETRY_MESSAGE_TYPES = new Set([
  'pthread-stats',
  'pthread-status',
  'loader-stats',
  'loader-status',
  'loader-telemetry',
  'runtime-stats',
  'runtime-telemetry',
  'manifest-stats',
  'shard-dispatch',
  'boot-telemetry',
]);

export const AUDIO_RING_MESSAGE_TYPES = new Set([
  'audio-ring',
  'audio-ring-status',
  'audio-ring-attached',
  'audio-ring-telemetry',
  'audio-ring-attempt',
]);

export const SESSION_PHASE_MESSAGE_TYPES = new Set(['session-phase', 'phase-transition']);

export const MEMORY_PRESSURE_MESSAGE_TYPES = new Set([
  'memory-pressure',
  'soft-memory-pressure',
  'vram-pressure',
  'memory-reclaim',
]);

export const AUDIO_RING_ATTACHED_LOG_RE =
  /\b(?:audio_ring_attached|audioRingAttached|guest_ring_attached|guestRingAttached|pcm_ring_attached|pcmRingAttached)\s*[=:]\s*(true|false|yes|no|1|0)\b/i;
export const AUDIO_RING_RETRIES_LOG_RE = /\bretries\s*[=:]\s*(\d+)\b/i;
export const AUDIO_RING_ATTEMPTS_LOG_RE =
  /\b(?:audio_ring_attach_attempts|audioRingAttachAttempts|attach_attempts|attachAttempts|attempts)\s*[=:]\s*(\d+)\b/i;

export const DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS = 250;
export const DEFAULT_AUDIO_RING_MAX_RETRIES = 120;

export const FAST_BOOT_MILESTONE_TO_SESSION_PHASE = Object.freeze({
  START_SCREEN: 'start_screen',
  INTRO_VIDEO: 'intro_video',
  MAIN_MENU: 'main_menu',
  IN_GAME: 'in_game',
});

export const CANONICAL_SESSION_PHASES = Object.freeze([
  'boot',
  'start_screen',
  'intro_video',
  'main_menu',
  'in_game',
]);
export const CANONICAL_SESSION_PHASE_SET = new Set(CANONICAL_SESSION_PHASES);

export const PERF_TELEMETRY_MESSAGE_TYPES = new Set([
  'perf-stats',
  'perf-telemetry',
  'frame-stats',
  'frame-telemetry',
]);

export const IO_TELEMETRY_MESSAGE_TYPES = new Set([
  'io-stats',
  'io-telemetry',
  'httpfs-stats',
  'mailbox-stats',
]);

const ALLOWED_FRAME_BOTTLENECKS = new Set(Object.values(FRAME_BOTTLENECKS));
const FAST_BOOT_PRESSURE_LEVEL_SET = new Set(['low', 'medium', 'high', 'critical']);
const FAST_BOOT_MILESTONE_SET = new Set(FAST_BOOT_MILESTONES);

export const FAST_BOOT_TRACER_METHODS = Object.freeze({
  START_SCREEN: 'recordStartScreen',
  INTRO_VIDEO: 'recordIntroVideo',
  MAIN_MENU: 'recordMainMenu',
  IN_GAME: 'recordInGame',
});

export const FAST_BOOT_MESSAGE_TYPE_TO_MILESTONE = Object.freeze({
  'start-screen': 'START_SCREEN',
  start_screen: 'START_SCREEN',
  'intro-video': 'INTRO_VIDEO',
  intro_video: 'INTRO_VIDEO',
  'main-menu': 'MAIN_MENU',
  main_menu: 'MAIN_MENU',
  'in-game': 'IN_GAME',
  in_game: 'IN_GAME',
});

const FAST_BOOT_MILESTONE_LOG_PATTERNS = Object.freeze([
  [
    'START_SCREEN',
    /\bSTART_SCREEN\b|\bstart[\s_-]*screen\b|\bpress[\s_-]*(?:any[\s_-]*button|start)\b/i,
  ],
  [
    'INTRO_VIDEO',
    /\bINTRO_VIDEO\b|\bintro[\s_-]*(?:video|movie|cinematic|bink)\b|\bopening[\s_-]*(?:video|cinematic)\b/i,
  ],
  ['MAIN_MENU', /\bMAIN_MENU\b|\bmain[\s_-]*menu\b|\btitle[\s_-]*menu\b/i],
  [
    'IN_GAME',
    /\bIN_GAME\b|\bin[\s_-]*game\b|\bgameplay[\s_-]*(?:started|active|ready|entered)\b/i,
  ],
]);
const FAST_BOOT_MILESTONE_ANY_RE =
  /\b(?:START_SCREEN|INTRO_VIDEO|MAIN_MENU|IN_GAME|start[\s_-]*screen|press[\s_-]*(?:any[\s_-]*button|start)|intro[\s_-]*(?:video|movie|cinematic|bink)|opening[\s_-]*(?:video|cinematic)|main[\s_-]*menu|title[\s_-]*menu|in[\s_-]*game|gameplay[\s_-]*(?:started|active|ready|entered))\b/i;

export const PANEL_PERF_TELEMETRY_KEYS = Object.freeze([
  'fps30ComplianceRate',
  'frameJitterMs',
  'jsHeapUsedMb',
  'vramBudgetUtilization',
  'bindGroupHitRate',
  'mailboxLanes',
]);

export function defaultNow() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

export function defaultEpochNow() {
  return Date.now();
}

export function isPositiveFinite(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

export function isEventTargetLike(obj) {
  return Boolean(
    obj &&
      typeof obj === 'object' &&
      typeof obj.addEventListener === 'function' &&
      typeof obj.removeEventListener === 'function'
  );
}

export function detectWasm64(wasmApi) {
  if (!wasmApi || typeof wasmApi.Memory !== 'function') {
    return false;
  }
  const isNativeMemoryCtor =
    typeof WebAssembly !== 'undefined' &&
    WebAssembly &&
    wasmApi.Memory === WebAssembly.Memory;
  if (isNativeMemoryCtor && cachedNativeWasm64MemoryCtor === wasmApi.Memory) {
    return cachedNativeWasm64Result;
  }
  // Probe spec-standard `{ address: 'i64' }` (Chrome 133+, Firefox 134+, Node 22+)
  // first, then fall back to legacy proposal `{ index: 'i64' }`. Passing BigInt
  // `initial`/`maximum` ensures non-Wasm64 engines (or mocks) that silently ignore
  // unknown descriptor keys still throw a TypeError on BigInt-to-Number coercion.
  let supported = false;
  for (let i = 0; i < WASM64_DESCRIPTOR_KEYS.length; i += 1) {
    const key = WASM64_DESCRIPTOR_KEYS[i];
    try {
      const mem = new wasmApi.Memory({ initial: 1n, maximum: 2n, [key]: 'i64' });
      if (!mem || typeof mem !== 'object') {
        continue;
      }
      if (typeof mem.type === 'function') {
        try {
          const info = mem.type();
          if (info && typeof info === 'object') {
            const addr = info.address ?? info.index;
            if (addr !== undefined && addr !== 'i64') {
              continue;
            }
          }
        } catch {
          // Ignore optional type-reflection errors.
        }
      }
      supported = true;
      break;
    } catch {
      // Try next descriptor key or report unsupported below.
    }
  }
  if (isNativeMemoryCtor) {
    cachedNativeWasm64MemoryCtor = wasmApi.Memory;
    cachedNativeWasm64Result = supported;
  }
  return supported;
}

export function resolveDefaultWindow(options) {
  const opts = options && typeof options === 'object' ? options : {};
  if (opts.windowObj !== undefined) {
    return opts.windowObj;
  }
  return typeof window !== 'undefined' ? window : null;
}

export function resolveDefaultDocument(options, windowObj) {
  const opts = options && typeof options === 'object' ? options : {};
  if (opts.documentObj !== undefined) {
    return opts.documentObj;
  }
  if (windowObj && windowObj.document) {
    return windowObj.document;
  }
  return typeof document !== 'undefined' ? document : null;
}

export function resolveDefaultNavigator(options, windowObj) {
  const opts = options && typeof options === 'object' ? options : {};
  if (opts.navigatorObj !== undefined) {
    return opts.navigatorObj;
  }
  if (windowObj && windowObj.navigator) {
    return windowObj.navigator;
  }
  return typeof navigator !== 'undefined' ? navigator : null;
}

export function resolveDefaultStorage(options, windowObj, hasExplicitWindow) {
  const opts = options && typeof options === 'object' ? options : {};
  if (opts.inputProfileOptions && opts.inputProfileOptions.storage !== undefined) {
    return opts.inputProfileOptions.storage;
  }
  if (opts.storage !== undefined) {
    return opts.storage;
  }
  if (hasExplicitWindow) {
    try {
      const ls = windowObj && windowObj.localStorage;
      if (ls && typeof ls.getItem === 'function' && typeof ls.setItem === 'function') {
        return ls;
      }
    } catch {
      return null;
    }
    return null;
  }
  return undefined;
}

export function resolveDefaultFetch(options, windowObj) {
  const opts = options && typeof options === 'object' ? options : {};
  if (opts.fetchImpl !== undefined) {
    return opts.fetchImpl;
  }
  if (windowObj && typeof windowObj.fetch === 'function') {
    return windowObj.fetch.bind(windowObj);
  }
  if (typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function') {
    return globalThis.fetch.bind(globalThis);
  }
  return null;
}

export function resolveDefaultDataBase(options, windowObj) {
  const opts = options && typeof options === 'object' ? options : {};
  if (typeof opts.dataBase === 'string' && opts.dataBase.length > 0) {
    return opts.dataBase;
  }
  const origin = windowObj && windowObj.location && windowObj.location.origin;
  if (typeof origin === 'string' && origin.length > 0 && origin !== 'null') {
    return `${origin}/data/`;
  }
  return '/data/';
}

export function resolveDefaultBootBase(options, windowObj) {
  const opts = options && typeof options === 'object' ? options : {};
  if (typeof opts.bootBase === 'string' && opts.bootBase.length > 0) {
    return opts.bootBase;
  }
  const origin = windowObj && windowObj.location && windowObj.location.origin;
  if (typeof origin === 'string' && origin.length > 0 && origin !== 'null') {
    return `${origin}/boot/`;
  }
  return '/boot/';
}

export function resolveDefaultGameBase(options = {}, windowObj = null) {
  const opts = options && typeof options === 'object' ? options : {};
  if (typeof opts.gameBase === 'string' && opts.gameBase.length > 0) {
    return opts.gameBase;
  }
  const origin = windowObj && windowObj.location && windowObj.location.origin;
  if (typeof origin === 'string' && origin.length > 0 && origin !== 'null') {
    return `${origin}/game/`;
  }
  return '/game/';
}

export function sanitizeInputScriptPreset(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 64 || CONTROL_CHAR_RE.test(trimmed)) {
    return null;
  }
  const lower = trimmed.toLowerCase();
  if (!SAFE_INPUT_SCRIPT_RE.test(lower)) {
    return null;
  }
  return ALLOWED_INPUT_SCRIPT_PRESETS.get(lower) ?? null;
}

export function parseStreamThresholdMb(raw) {
  let parsed = null;
  if (typeof raw === 'number') {
    parsed = raw;
  } else if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.length > 32 || !POSITIVE_DECIMAL_RE.test(trimmed)) {
      return null;
    }
    parsed = Number(trimmed);
  } else {
    return null;
  }
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return null;
  }
  const mb = Math.min(parsed, MAX_STREAM_THRESHOLD_MB);
  const bytes = Math.max(
    MIN_STREAM_THRESHOLD_BYTES,
    Math.min(MAX_STREAM_THRESHOLD_BYTES, Math.floor(mb * BYTES_PER_MIB))
  );
  return { mb, bytes };
}

export function parsePositiveStreamBytes(raw) {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) {
    return null;
  }
  return Math.max(
    MIN_STREAM_THRESHOLD_BYTES,
    Math.min(MAX_STREAM_THRESHOLD_BYTES, Math.floor(raw))
  );
}

export function parseBooleanQueryFlag(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const normalized = raw.trim().toLowerCase();
  if (normalized === '1' || normalized === 'true' || normalized === 'yes' || normalized === 'on') {
    return true;
  }
  if (normalized === '0' || normalized === 'false' || normalized === 'no' || normalized === 'off') {
    return false;
  }
  return null;
}

export function getQueryParamInsensitive(params, name) {
  if (params.has(name)) {
    return params.get(name);
  }
  const targetLower = name.toLowerCase();
  for (const [key, value] of params.entries()) {
    if (key.toLowerCase() === targetLower) {
      return value;
    }
  }
  return null;
}

export function getLastQueryParamInsensitive(params, name) {
  const targetLower = name.toLowerCase();
  let lastValue = null;
  for (const [key, value] of params.entries()) {
    if (key.toLowerCase() === targetLower) {
      lastValue = value;
    }
  }
  return lastValue;
}

const GPU_ADAPTER_LOG_RE = /(?:\[wgpu_worker\]\s*)?WebGPU\s+adapter\s*:\s*(.+)$/i;
const WGPU_WORKER_READY_ADAPTER_RE =
  /^(?:\[loader\]\s*)?wgpu_worker\s+ready\s*\(([^)]+)\)\s*$/i;
const WEBGPU_FRAME_PRESENTED_LABEL_RE = /^WebGPU\s+frame\s+#(\d+)\s+presented$/i;
const FRAME_PRESENTED_LOG_MILESTONES = Object.freeze(new Set([1, 10, 60]));
const FRAME_PRESENTED_LOG_INTERVAL_FRAMES = 300;
const FRAME_PRESENTED_LOG_INTERVAL_MS = 10000;
export const FRAME_PRESENTED_HUD_THROTTLE_MS = 100;
export const HIDDEN_HUD_FRAME_METRICS_THROTTLE_MS = 500;
export const JS_HEAP_SAMPLE_THROTTLE_MS = 1000;
export const MAX_SYNTHETIC_FRAME_DELTA_STEPS = 2048;
export const FIRST_VISIBLE_FRAME_LOG_RE =
  /\bFIRST_VISIBLE_FRAME\b|\bfirst[\s_-]*(?:visible|non[\s_-]*black)[\s_-]*frame\b/i;
export const VISIBLE_FRAME_LOG_FAILURE_RE =
  /\b(?:fail(?:ed|s|ure)?|error|timeout|timed[\s_-]*out|abort(?:ed)?)\b/i;

/**
 * Parses a loader per-frame presentation log label (e.g. `"WebGPU frame #42 presented"`),
 * returning the positive integer frame number or `null` for non-matching strings.
 *
 * @param {unknown} label
 * @returns {number|null}
 */
export function parseWebGpuFramePresentedLabel(label) {
  if (typeof label !== 'string' || label.length < 25 || label.indexOf('#') === -1) {
    return null;
  }
  const m = WEBGPU_FRAME_PRESENTED_LABEL_RE.exec(label.trim());
  if (!m) {
    return null;
  }
  const parsed = Number.parseInt(m[1], 10);
  return Number.isSafeInteger(parsed) && parsed >= 1 ? parsed : null;
}

/**
 * Determines whether a `"WebGPU frame #N presented"` log should be recorded into
 * `CrashReporter.recentLogs` / HUD log DOM, preserving frame #1 and milestone frames
 * (`#10`, `#60`) while throttling steady-state logging to at most once every 300 frames
 * or 10 seconds so the 200-entry diagnostic ring is never flooded.
 *
 * @param {number} frameNum
 * @param {{ lastLoggedFrame?: number, lastLoggedAtMs?: number, nowMs?: number }} [state]
 * @returns {boolean}
 */
export function shouldLogWebGpuPresentedFrame(frameNum, state = {}) {
  if (!Number.isSafeInteger(frameNum) || frameNum < 1) {
    return false;
  }
  if (FRAME_PRESENTED_LOG_MILESTONES.has(frameNum)) {
    return true;
  }
  if (frameNum <= 60) {
    return false;
  }
  const lastLoggedFrame =
    state && Number.isSafeInteger(state.lastLoggedFrame) && state.lastLoggedFrame >= 0
      ? state.lastLoggedFrame
      : 0;
  if (frameNum - lastLoggedFrame >= FRAME_PRESENTED_LOG_INTERVAL_FRAMES) {
    return true;
  }
  const lastLoggedAtMs =
    state && typeof state.lastLoggedAtMs === 'number' && Number.isFinite(state.lastLoggedAtMs)
      ? state.lastLoggedAtMs
      : -Infinity;
  const nowMs =
    state && typeof state.nowMs === 'number' && Number.isFinite(state.nowMs) ? state.nowMs : null;
  if (nowMs !== null && nowMs - lastLoggedAtMs >= FRAME_PRESENTED_LOG_INTERVAL_MS) {
    return true;
  }
  return false;
}

function stripHtmlAndUrlsFromAdapterText(text) {
  if (text.indexOf('<') === -1 && text.indexOf(':') === -1) {
    return text;
  }
  return text
    .replace(SCRIPT_TAG_RE, ' ')
    .replace(HTML_TAG_RE, ' ')
    .replace(INLINE_URL_RE, ' ')
    .replace(INLINE_SCHEME_RE, ' ');
}

export function extractSanitizedGpuAdapter(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw === 'string') {
    return sanitizeGpuAdapter(stripHtmlAndUrlsFromAdapterText(raw));
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const src =
      raw.info && typeof raw.info === 'object' && !Array.isArray(raw.info) ? raw.info : raw;
    const direct = sanitizeGpuAdapter(src);
    if (direct) {
      return direct;
    }
    const sourceCount = src === raw ? 1 : 2;
    for (let s = 0; s < sourceCount; s += 1) {
      const source = s === 0 ? src : raw;
      for (let k = 0; k < ADAPTER_FALLBACK_KEYS.length; k += 1) {
        const key = ADAPTER_FALLBACK_KEYS[k];
        if (
          Object.prototype.hasOwnProperty.call(source, key) &&
          typeof source[key] === 'string' &&
          source[key].trim().length > 0
        ) {
          const sanitized = sanitizeGpuAdapter(stripHtmlAndUrlsFromAdapterText(source[key]));
          if (sanitized) {
            return sanitized;
          }
        }
      }
    }
  }
  return null;
}

/**
 * Extracts and sanitizes a WebGPU adapter label from a worker/runtime log line
 * (e.g. `[wgpu_worker] WebGPU adapter: NVIDIA / Turing`), or returns `null`.
 *
 * @param {unknown} line
 * @returns {string|null}
 */
export function extractGpuAdapterFromLogLine(line) {
  if (typeof line !== 'string' || line.length === 0) {
    return null;
  }
  if (line.indexOf(':') !== -1) {
    const m = GPU_ADAPTER_LOG_RE.exec(line);
    if (m) {
      return extractSanitizedGpuAdapter(m[1]);
    }
  }
  if (line.indexOf('(') !== -1) {
    const readyMatch = WGPU_WORKER_READY_ADAPTER_RE.exec(line.trim());
    if (readyMatch) {
      const candidate = readyMatch[1].trim();
      const lower = candidate.toLowerCase();
      if (!candidate || lower === 'webgpu' || lower === 'unknown' || lower === 'gpu') {
        return null;
      }
      return extractSanitizedGpuAdapter(candidate);
    }
  }
  return null;
}

export const CONSOLE_WASM_LOG_PREFIX = '[pg6-boot] ';
const CONSOLE_WASM_LOG_LINE_RE = /(?:\[wasm\]|\[boot\]|\bd3d12_xs:)/i;

/**
 * Parses the optional `?consoleWasmLog=1` (or `?console_wasm_log=1`) query parameter
 * (`1`/`true`/`on`/`yes` -> `true`; `0`/`false`/`no`/`off`/absent/invalid -> `false`;
 * case-insensitive; last occurrence wins). Defaults to `false` so normal users keep a
 * clean DevTools console.
 *
 * @param {string|URLSearchParams|URL|Location|object|null|undefined} search
 * @returns {boolean}
 */
export function parseConsoleWasmLogQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return false;
  }
  let raw = null;
  for (const [key, value] of params.entries()) {
    const lower = String(key).trim().toLowerCase();
    if (lower === 'consolewasmlog' || lower === 'console_wasm_log') {
      raw = value;
    }
  }
  if (raw === null) {
    return false;
  }
  return parseBooleanQueryFlag(raw) === true;
}

/**
 * Returns `true` when `line` is a guest/boot/d3d12_xs log line that should be streamed
 * untruncated to `console.info('[pg6-boot] ' + line)` when `?consoleWasmLog=1` is enabled.
 *
 * @param {unknown} line
 * @returns {boolean}
 */
export function shouldStreamConsoleWasmLogLine(line) {
  if (typeof line !== 'string' || line.length === 0) {
    return false;
  }
  return CONSOLE_WASM_LOG_LINE_RE.test(line);
}

/**
 * Parses the optional `?splashHold=` / `?holdUntilVisible=` query parameter
 * (`1`/`true`/`on`/`yes` -> `true`, `0`/`false`/`no`/`off` -> `false`;
 * case-insensitive; last occurrence across either alias wins).
 * Returns `true`, `false`, or `null` when absent or invalid.
 *
 * @param {string|URLSearchParams|URL|Location|object|null|undefined} search
 * @returns {boolean|null}
 */
export function parseSplashHoldQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  let raw = null;
  for (const [key, value] of params.entries()) {
    const lower = String(key).trim().toLowerCase();
    if (lower === 'splashhold' || lower === 'holduntilvisible') {
      raw = value;
    }
  }
  if (raw === null) {
    return null;
  }
  return parseBooleanQueryFlag(raw);
}

const BCPACK_TABLES_CONTROL_RE = /[\x00-\x1f\x7f]/;
const BCPACK_TABLES_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;

export const VALID_MEMORY_PROFILES = Object.freeze([
  'default',
  'balanced',
  'high',
  'low',
  'low-ram',
  '16gb',
]);
const VALID_MEMORY_PROFILE_SET = new Set(VALID_MEMORY_PROFILES);

function hasUnsafeEncodedSegment(seg) {
  if (!seg.includes('%')) {
    return false;
  }
  let current = seg;
  for (let pass = 0; pass < 2; pass += 1) {
    let decoded;
    try {
      decoded = decodeURIComponent(current);
    } catch {
      return true;
    }
    if (
      decoded === '..' ||
      decoded === '.' ||
      BCPACK_TABLES_CONTROL_RE.test(decoded) ||
      decoded.includes('/') ||
      decoded.includes('\\')
    ) {
      return true;
    }
    if (decoded === current || !decoded.includes('%')) {
      break;
    }
    current = decoded;
  }
  return false;
}

function hasRawTraversalSegment(pathPart) {
  if (typeof pathPart !== 'string' || pathPart.length === 0) {
    return false;
  }
  const segments = pathPart.split('/');
  for (let i = 0; i < segments.length; i += 1) {
    const seg = segments[i];
    if (seg === '..' || hasUnsafeEncodedSegment(seg)) {
      return true;
    }
  }
  return false;
}

function getLastQueryParamAcrossAliases(params, aliases) {
  if (!params) {
    return null;
  }
  let raw = null;
  for (const [key, value] of params.entries()) {
    const lower = String(key).trim().toLowerCase();
    for (let i = 0; i < aliases.length; i += 1) {
      if (lower === aliases[i]) {
        raw = value;
        break;
      }
    }
  }
  return raw;
}

/**
 * Parses `?hud=0|1|false|true|off|on|no|yes` (case-insensitive, last occurrence wins).
 * Returns `true`, `false`, or `null` when absent or malformed.
 */
export function parseHudQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  const raw = getLastQueryParamAcrossAliases(params, ['hud', 'showhud', 'show_hud']);
  if (raw === null) {
    return null;
  }
  return parseBooleanQueryFlag(raw);
}

/**
 * Parses `?lowRam=1|0` / `?low_ram=1|0` (case-insensitive, last occurrence wins).
 * Returns `true`, `false`, or `null` when absent or malformed.
 */
export function parseLowRamQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  const raw = getLastQueryParamAcrossAliases(params, ['lowram', 'low_ram']);
  if (raw === null) {
    return null;
  }
  return parseBooleanQueryFlag(raw);
}

/**
 * Parses `?ramProfile=` / `?ram_profile=` / `?memoryProfile=` (with `?lowRam=1` fallback
 * to `'low'`), strictly allowlisted to `VALID_MEMORY_PROFILES`.
 * Returns a canonical profile string or `null` when absent or invalid.
 */
export function parseMemoryProfileQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  const raw = getLastQueryParamAcrossAliases(params, [
    'ramprofile',
    'ram_profile',
    'memoryprofile',
    'memory_profile',
  ]);
  if (typeof raw === 'string') {
    const normalized = raw.trim().toLowerCase();
    if (normalized.length > 0 && normalized.length <= 32 && VALID_MEMORY_PROFILE_SET.has(normalized)) {
      return normalized;
    }
    return null;
  }
  if (parseLowRamQuery(params) === true) {
    return 'low';
  }
  return null;
}

/**
 * Parses `?opfsL2=0|1` / `?opfs_l2=0|1` (case-insensitive, last occurrence wins).
 * Returns `true`, `false`, or `null` when absent or malformed.
 */
export function parseOpfsL2Query(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  const raw = getLastQueryParamAcrossAliases(params, ['opfsl2', 'opfs_l2']);
  if (raw === null) {
    return null;
  }
  return parseBooleanQueryFlag(raw);
}

/**
 * Parses `?shaderPack=` / `?shaderPackUrl=` / `?shader_pack=` / `?wgslPack=`
 * (case-insensitive, last occurrence wins), rejecting host-path injections,
 * traversal segments, control chars, and non-HTTP(S) schemes.
 */
export function parseShaderPackQuery(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return null;
  }
  const raw = getLastQueryParamAcrossAliases(params, [
    'shaderpack',
    'shaderpackurl',
    'shader_pack',
    'shader_pack_url',
    'wgslpack',
  ]);
  if (raw === null) {
    return null;
  }
  const clean = sanitizeTelemetryUrl(raw);
  if (!clean) {
    return null;
  }
  // Reject bare scalar garbage (e.g. `?shaderPack=NaN`, `?shaderPack=-1`, `?shaderPack=0`)
  // that does not reference a shader pack path or file.
  if (!clean.includes('/') && !/\.(?:pack|wgsl|wgpk)$/i.test(clean)) {
    return null;
  }
  return clean;
}

/**
 * Normalizes a user-supplied BCPack table option or `?bcpackTables=` query value.
 * Returns `false` when explicitly disabled (`0`, `false`, `off`, `no`, `none`, `""`),
 * a sanitized `/data/...` or `/boot/...` path string when valid, or `null` when absent/invalid.
 */
export function parseBcpackTablesOption(rawValue) {
  if (rawValue === undefined || rawValue === null || rawValue === true) {
    return null;
  }
  if (rawValue === false || rawValue === 0) {
    return false;
  }
  if (typeof rawValue !== 'string') {
    return null;
  }
  const trimmed = rawValue.trim();
  const lower = trimmed.toLowerCase();
  if (
    trimmed.length === 0 ||
    lower === '0' ||
    lower === 'false' ||
    lower === 'off' ||
    lower === 'no' ||
    lower === 'none'
  ) {
    return false;
  }
  if (
    trimmed.length > MAX_TELEMETRY_URL_LENGTH ||
    BCPACK_TABLES_CONTROL_RE.test(trimmed) ||
    trimmed.includes('\\') ||
    trimmed.includes('?') ||
    trimmed.includes('#') ||
    trimmed.startsWith('//') ||
    trimmed.startsWith('~') ||
    WIN_DRIVE_PREFIX_RE.test(trimmed) ||
    POSIX_HOST_ROOT_RE.test(trimmed) ||
    BCPACK_TABLES_SCHEME_RE.test(trimmed)
  ) {
    return null;
  }
  let s = trimmed;
  while (s.startsWith('/') || s.startsWith('./')) {
    s = s.startsWith('/') ? s.slice(1) : s.slice(2);
  }
  if (!s) {
    return null;
  }
  const rawSegments = s.split('/');
  const cleanSegments = [];
  for (let i = 0; i < rawSegments.length; i += 1) {
    const seg = rawSegments[i];
    if (!seg || seg === '.' || seg === '..' || seg === '~') {
      return null;
    }
    if (hasUnsafeEncodedSegment(seg)) {
      return null;
    }
    cleanSegments.push(seg);
  }
  if (cleanSegments.length === 0) {
    return null;
  }
  const firstLower = cleanSegments[0].toLowerCase();
  if (firstLower === 'data' || firstLower === 'boot') {
    if (cleanSegments.length < 2) {
      return null;
    }
    return `/${firstLower}/${cleanSegments.slice(1).join('/')}`;
  }
  return `/data/${cleanSegments.join('/')}`;
}

/**
 * Extracts `?bcpackTables=` / `?bcpack_tables=` from a URL search string, full href,
 * Location-like object, or URLSearchParams.
 */
export function parseBcpackTablesQuery(searchOrHref) {
  try {
    const params = toUrlSearchParams(searchOrHref);
    if (!params) {
      return null;
    }
    const raw = getLastQueryParamAcrossAliases(params, ['bcpacktables', 'bcpack_tables']);
    if (raw === null) {
      return null;
    }
    return parseBcpackTablesOption(raw);
  } catch {
    return null;
  }
}

export function toUrlSearchParams(search) {
  if (search === null || search === undefined || search === '') {
    return null;
  }
  if (typeof URLSearchParams === 'function' && search instanceof URLSearchParams) {
    return search;
  }
  let raw = null;
  if (typeof search === 'string') {
    raw = search;
  } else if (typeof search === 'object') {
    try {
      if (typeof search.search === 'string') {
        raw = search.search;
      } else if (typeof search.href === 'string') {
        raw = search.href;
      }
    } catch {
      return null;
    }
  }
  if (typeof raw !== 'string' || raw.length === 0) {
    return null;
  }
  const withoutHash = raw.split('#', 1)[0].trim();
  if (!withoutHash) {
    return null;
  }
  let query = '';
  if (ABSOLUTE_URL_RE.test(withoutHash) || withoutHash.includes('://')) {
    const qIdx = withoutHash.indexOf('?');
    query = qIdx >= 0 ? withoutHash.slice(qIdx + 1) : '';
  } else if (withoutHash.startsWith('?')) {
    query = withoutHash.slice(1);
  } else if (withoutHash.includes('?')) {
    query = withoutHash.slice(withoutHash.indexOf('?') + 1);
  } else if (withoutHash.startsWith('/') || !withoutHash.includes('=')) {
    query = '';
  } else {
    query = withoutHash;
  }
  if (!query) {
    return null;
  }
  try {
    return new URLSearchParams(query);
  } catch {
    return null;
  }
}

/**
 * Pure URL query-parameter parser and sanitizer for bootstrap options:
 * - `?inputScript=<preset>` (case-insensitive, strictly allowlisted to known preset IDs:
 *   `start-screen`, `menu-flow`, `calibration-skip`, `intro-watch`, and valid presets in `INPUT_SCRIPT_PRESETS`)
 * - `?streamThresholdMb=<N>` (finite positive number clamped to safe bounds, converted to bytes; defaults to 64 MiB auto Range streaming)
 * - `?dumpPipelines=1|true` (enables opt-in MEMFS `/pg6_dump` pipeline dump sync in `loader.js`, default `false`)
 * - `?allowDumpWrites=1|true` (enables opt-in `/pg6_dump/*` write forwarding in `io_worker.js` to `/__pg6_dump/`, default `false`)
 *
 * @param {string|URLSearchParams|URL|Location|object|null|undefined} search
 * @returns {Readonly<{
 *   inputScript: string | null,
 *   streamThresholdMb: number,
 *   streamThresholdBytes: number,
 *   dumpPipelines: boolean,
 *   allowDumpWrites: boolean,
 *   dumpEndpoint: string | null,
 * }>}
 */
export function parseBootUrlOptions(search) {
  const params = toUrlSearchParams(search);
  if (!params) {
    return EMPTY_BOOT_URL_OPTIONS;
  }

  const inputScript = sanitizeInputScriptPreset(getQueryParamInsensitive(params, 'inputScript'));
  const parsedThreshold = parseStreamThresholdMb(
    getQueryParamInsensitive(params, 'streamThresholdMb')
  );
  const dumpPipelinesFlag = parseBooleanQueryFlag(
    getQueryParamInsensitive(params, 'dumpPipelines')
  );
  const allowDumpWritesFlag = parseBooleanQueryFlag(
    getQueryParamInsensitive(params, 'allowDumpWrites')
  );

  const streamThresholdMb =
    parsedThreshold !== null ? parsedThreshold.mb : DEFAULT_STREAM_SHADERS_THRESHOLD_MB;
  const streamThresholdBytes =
    parsedThreshold !== null ? parsedThreshold.bytes : DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES;

  const dumpPipelines = dumpPipelinesFlag === true;
  const allowDumpWrites = allowDumpWritesFlag === true;
  const dumpEndpoint = allowDumpWrites ? DEFAULT_DUMP_ENDPOINT : null;

  return Object.freeze({
    inputScript,
    streamThresholdMb,
    streamThresholdBytes,
    dumpPipelines,
    allowDumpWrites,
    dumpEndpoint,
  });
}

export function sanitizeDumpEndpoint(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const clean = sanitizeTelemetryUrl(raw);
  if (!clean) {
    return null;
  }
  return clean.endsWith('/') ? clean : `${clean}/`;
}

export function resolveBooleanOverride(value, fallback) {
  if (typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'string') {
    const parsed = parseBooleanQueryFlag(value);
    if (parsed !== null) {
      return parsed;
    }
  }
  return fallback;
}

export function resolveDumpConfigOverride(source, base) {
  const baseDumpPipelines = Boolean(base && base.dumpPipelines === true);
  const baseAllowDumpWrites = Boolean(base && base.allowDumpWrites === true);
  const baseDumpEndpoint = baseAllowDumpWrites
    ? (base && typeof base.dumpEndpoint === 'string' && base.dumpEndpoint) || DEFAULT_DUMP_ENDPOINT
    : null;

  if (!source || typeof source !== 'object') {
    return Object.freeze({
      dumpPipelines: baseDumpPipelines,
      allowDumpWrites: baseAllowDumpWrites,
      dumpEndpoint: baseDumpEndpoint,
    });
  }

  const hasDumpPipelines =
    Object.prototype.hasOwnProperty.call(source, 'dumpPipelines') &&
    source.dumpPipelines !== undefined;
  const hasAllowDumpWrites =
    Object.prototype.hasOwnProperty.call(source, 'allowDumpWrites') &&
    source.allowDumpWrites !== undefined;
  const hasDumpEndpoint =
    Object.prototype.hasOwnProperty.call(source, 'dumpEndpoint') &&
    source.dumpEndpoint !== undefined;

  if (!hasDumpPipelines && !hasAllowDumpWrites && !hasDumpEndpoint) {
    return Object.freeze({
      dumpPipelines: baseDumpPipelines,
      allowDumpWrites: baseAllowDumpWrites,
      dumpEndpoint: baseDumpEndpoint,
    });
  }

  const dumpPipelines = hasDumpPipelines
    ? resolveBooleanOverride(source.dumpPipelines, baseDumpPipelines)
    : baseDumpPipelines;
  const allowDumpWrites = hasAllowDumpWrites
    ? resolveBooleanOverride(source.allowDumpWrites, baseAllowDumpWrites)
    : baseAllowDumpWrites;

  let dumpEndpoint = null;
  if (allowDumpWrites) {
    if (hasDumpEndpoint) {
      dumpEndpoint = sanitizeDumpEndpoint(source.dumpEndpoint) || DEFAULT_DUMP_ENDPOINT;
    } else {
      dumpEndpoint = baseDumpEndpoint || DEFAULT_DUMP_ENDPOINT;
    }
  }

  return Object.freeze({
    dumpPipelines,
    allowDumpWrites,
    dumpEndpoint,
  });
}

export function resolveInputScriptOverride(source, fallback) {
  if (!source || typeof source !== 'object') {
    return fallback;
  }
  if (
    !Object.prototype.hasOwnProperty.call(source, 'inputScript') ||
    source.inputScript === undefined
  ) {
    return fallback;
  }
  if (source.inputScript === null || source.inputScript === false || source.inputScript === '') {
    return null;
  }
  return sanitizeInputScriptPreset(source.inputScript);
}

export function resolveStreamConfigOverride(source, base) {
  if (!source || typeof source !== 'object') {
    return base;
  }
  const hasThresholdBytes =
    Object.prototype.hasOwnProperty.call(source, 'streamThresholdBytes') &&
    source.streamThresholdBytes !== undefined;
  const hasThresholdMb =
    Object.prototype.hasOwnProperty.call(source, 'streamThresholdMb') &&
    source.streamThresholdMb !== undefined;

  if (!hasThresholdBytes && !hasThresholdMb) {
    return base;
  }

  let bytes = null;
  let mb = null;
  if (hasThresholdBytes) {
    const parsedBytes = parsePositiveStreamBytes(source.streamThresholdBytes);
    if (parsedBytes !== null) {
      bytes = parsedBytes;
      mb = parsedBytes / BYTES_PER_MIB;
    }
  }
  if (bytes === null && hasThresholdMb) {
    const parsedMb = parseStreamThresholdMb(source.streamThresholdMb);
    if (parsedMb !== null) {
      bytes = parsedMb.bytes;
      mb = parsedMb.mb;
    }
  }

  if (bytes !== null) {
    return Object.freeze({
      streamThresholdMb: mb,
      streamThresholdBytes: bytes,
    });
  }

  return base;
}

export function pickBootUrl(...candidates) {
  for (let c = 0; c < candidates.length; c += 1) {
    const candidate = candidates[c];
    if (typeof candidate === 'string') {
      const trimmed = candidate.trim();
      if (trimmed.length > 0 && !CONTROL_CHAR_RE.test(trimmed)) {
        return trimmed;
      }
    } else if (candidate && typeof candidate === 'object') {
      for (let p = 0; p < BOOT_URL_PROPS.length; p += 1) {
        let val;
        try {
          val = candidate[BOOT_URL_PROPS[p]];
        } catch {
          val = undefined;
        }
        if (typeof val === 'string') {
          const trimmed = val.trim();
          if (trimmed.length > 0 && !CONTROL_CHAR_RE.test(trimmed)) {
            return trimmed;
          }
        }
      }
    }
  }
  return null;
}

export function toNonNegativeInt(value, fallback = null) {
  if (
    value === undefined ||
    value === null ||
    value === '' ||
    typeof value === 'boolean' ||
    typeof value === 'symbol' ||
    typeof value === 'object'
  ) {
    return fallback;
  }
  if (typeof value === 'bigint') {
    if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
      return fallback;
    }
    return Number(value);
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) {
    return fallback;
  }
  return Math.floor(n);
}

export function toSafeNonNegativeInt(value, fallback = 0) {
  const parsed = toNonNegativeInt(value, null);
  return parsed === null ? fallback : parsed;
}

export function sanitizeNonNegativeFiniteNumber(raw) {
  if (
    raw === undefined ||
    raw === null ||
    raw === '' ||
    typeof raw === 'boolean' ||
    typeof raw === 'symbol' ||
    typeof raw === 'object' ||
    typeof raw === 'bigint'
  ) {
    return null;
  }
  const n = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(n) || n < 0) {
    return null;
  }
  return n === 0 ? 0 : n;
}

export function sanitizeUnitInterval(raw) {
  if (
    raw === undefined ||
    raw === null ||
    raw === '' ||
    typeof raw === 'boolean' ||
    typeof raw === 'symbol' ||
    typeof raw === 'object' ||
    typeof raw === 'bigint'
  ) {
    return null;
  }
  const n = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(n)) {
    return null;
  }
  const clamped = Math.min(1, Math.max(0, n));
  return clamped === 0 ? 0 : clamped;
}

export function sanitizePositiveInt(raw) {
  const parsed = toNonNegativeInt(raw, null);
  return parsed !== null && parsed >= 1 ? parsed : null;
}

export function normalizeDominantBottleneck(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  if (ALLOWED_FRAME_BOTTLENECKS.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toLowerCase().replace(WHITESPACE_OR_HYPHEN_RE, '_');
  return normalized && ALLOWED_FRAME_BOTTLENECKS.has(normalized) ? normalized : null;
}

export function normalizeFastBootMilestone(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  if (FAST_BOOT_MILESTONE_SET.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toUpperCase().replace(WHITESPACE_OR_HYPHEN_RE, '_');
  return normalized && FAST_BOOT_MILESTONE_SET.has(normalized) ? normalized : null;
}

export function sanitizeFastBootPressureLevel(raw) {
  if (typeof raw !== 'string') {
    return 'unknown';
  }
  if (FAST_BOOT_PRESSURE_LEVEL_SET.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toLowerCase();
  return FAST_BOOT_PRESSURE_LEVEL_SET.has(normalized) ? normalized : 'unknown';
}

export function detectFastBootMilestonesFromLog(text) {
  if (typeof text !== 'string' || text.length === 0) {
    return [];
  }
  if (!FAST_BOOT_MILESTONE_ANY_RE.test(text)) {
    return [];
  }
  if (VISIBLE_FRAME_LOG_FAILURE_RE.test(text)) {
    return [];
  }
  const matched = [];
  for (let i = 0; i < FAST_BOOT_MILESTONE_LOG_PATTERNS.length; i += 1) {
    const [milestone, pattern] = FAST_BOOT_MILESTONE_LOG_PATTERNS[i];
    if (pattern.test(text)) {
      matched.push(milestone);
    }
  }
  return matched;
}

export function normalizeIndirectDispatch(raw) {
  if (typeof raw !== 'string') {
    return 'unknown';
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return 'unknown';
  }
  return Object.prototype.hasOwnProperty.call(INDIRECT_DISPATCH_ALIASES, normalized)
    ? INDIRECT_DISPATCH_ALIASES[normalized]
    : 'unknown';
}

export function normalizeAudioOutputState(raw) {
  if (typeof raw !== 'string') {
    return 'unknown';
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return 'unknown';
  }
  return Object.prototype.hasOwnProperty.call(AUDIO_OUTPUT_STATE_ALIASES, normalized)
    ? AUDIO_OUTPUT_STATE_ALIASES[normalized]
    : 'unknown';
}

export function sanitizeTelemetryUrl(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  if (
    !trimmed ||
    trimmed.length > MAX_TELEMETRY_URL_LENGTH ||
    CONTROL_CHAR_RE.test(trimmed) ||
    trimmed.includes('\\') ||
    trimmed.startsWith('//') ||
    trimmed === '~' ||
    trimmed.startsWith('~/') ||
    WIN_DRIVE_PREFIX_RE.test(trimmed)
  ) {
    return null;
  }
  const withoutQuery = trimmed.split(QUERY_OR_HASH_RE, 1)[0];
  if (!withoutQuery) {
    return null;
  }
  if (ABSOLUTE_URL_RE.test(trimmed)) {
    if (!HTTP_SCHEME_RE.test(trimmed)) {
      return null;
    }
    const schemeEnd = withoutQuery.indexOf('://');
    if (schemeEnd !== -1) {
      const firstSlash = withoutQuery.indexOf('/', schemeEnd + 3);
      if (firstSlash !== -1) {
        const rawPath = withoutQuery.slice(firstSlash);
        if (hasRawTraversalSegment(rawPath) || POSIX_HOST_ROOT_RE.test(rawPath)) {
          return null;
        }
      }
    }
    if (typeof URL === 'function') {
      try {
        const parsed = new URL(trimmed);
        if (parsed.username || parsed.password) {
          return null;
        }
        if (hasRawTraversalSegment(parsed.pathname) || POSIX_HOST_ROOT_RE.test(parsed.pathname)) {
          return null;
        }
        return `${parsed.origin}${parsed.pathname}`;
      } catch {
        return null;
      }
    }
    return withoutQuery;
  }
  if (POSIX_HOST_ROOT_RE.test(withoutQuery)) {
    return null;
  }
  const stripped = withoutQuery.replace(LEADING_SLASHES_RE, '');
  if (hasRawTraversalSegment(stripped)) {
    return null;
  }
  return withoutQuery;
}

export function sanitizeDiagnosticText(raw, maxLength = MAX_VALIDATION_ERROR_MESSAGE_LENGTH) {
  if (raw === null || raw === undefined) {
    return '';
  }
  let text = typeof raw === 'string' ? raw : String(raw);
  // Strip multi-line and inline JS stack frames so raw exception stacks never leak.
  text = text.replace(STACK_MULTILINE_RE, '');
  text = text.replace(STACK_INLINE_RE, '');
  text = text.replace(CRLF_TAB_RE, ' ').replace(CONTROL_CHARS_STRIP_RE, '');
  text = sanitizeString(text);
  if (text.indexOf('~/') !== -1) {
    text = text.replace(TILDE_HOST_PATH_RE, '$1[REDACTED_PATH]');
  }
  // Strip embedded data URIs, byte arrays, long hex dumps, and base64 blobs so
  // diagnostic messages never carry raw memory or asset dumps.
  text = text.replace(DATA_URI_BASE64_RE, '<buffer>');
  text = text.replace(BYTE_CSV_DUMP_RE, '<buffer>');
  text = text.replace(HEX_SPACED_DUMP_RE, '<buffer>');
  text = text.replace(HEX_LONG_DUMP_RE, '<buffer>');
  text = text.replace(BASE64_BLOB_RE, '$1<buffer>');
  text = text.replace(MULTI_SPACE_RE, ' ').trim();
  if (text.length > maxLength) {
    text = `${text.slice(0, Math.max(0, maxLength - 3))}...`;
  }
  return text;
}

export function sanitizeValidationErrorCode(raw, fallback = 'validation') {
  if (raw === null || raw === undefined || raw === '') {
    return fallback;
  }
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? String(Math.trunc(raw)) : fallback;
  }
  if (typeof raw !== 'string') {
    return fallback;
  }
  const cleaned = sanitizeDiagnosticText(raw, MAX_VALIDATION_ERROR_CODE_LENGTH);
  if (!cleaned || cleaned.includes('[REDACTED')) {
    return fallback;
  }
  return cleaned;
}

export function classifyGpuValidationErrorType(raw, fallback = 'validation') {
  if (typeof raw !== 'string') {
    return fallback;
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return fallback;
  }
  if (
    normalized === 'out-of-memory' ||
    normalized === 'out_of_memory' ||
    normalized === 'outofmemory' ||
    normalized === 'oom' ||
    normalized.includes('outofmemory') ||
    normalized.includes('out-of-memory') ||
    normalized.includes('out_of_memory')
  ) {
    return 'out-of-memory';
  }
  if (normalized === 'validation' || normalized.includes('validation')) {
    return 'validation';
  }
  if (normalized === 'internal' || normalized.includes('internal')) {
    return 'internal';
  }
  if (normalized === 'unknown') {
    return 'unknown';
  }
  return fallback;
}

function sanitizeSideModuleUrl(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const clean = sanitizeTelemetryUrl(raw);
  if (!clean || !WASM_EXT_RE.test(clean)) {
    return null;
  }
  return clean;
}

export function sanitizeSideModuleUrls(rawList) {
  if (!Array.isArray(rawList)) {
    return [];
  }
  const out = [];
  const seen = new Set();
  for (let i = 0; i < rawList.length && out.length < MAX_SIDE_MODULE_URLS; i += 1) {
    const clean = sanitizeSideModuleUrl(rawList[i]);
    if (clean && !seen.has(clean)) {
      seen.add(clean);
      out.push(clean);
    }
  }
  return out;
}

function pickSanitizedBootUrl(...candidates) {
  for (let c = 0; c < candidates.length; c += 1) {
    const picked = pickBootUrl(candidates[c]);
    if (picked) {
      const clean = sanitizeTelemetryUrl(picked);
      if (clean) {
        return clean;
      }
    }
  }
  return null;
}

export function extractBootAssetUrls(source) {
  if (!source || typeof source !== 'object') {
    return {};
  }
  const out = {};
  const bootBase = pickSanitizedBootUrl(source.bootBase);
  const gameBase = pickSanitizedBootUrl(source.gameBase);
  const shaderPackUrl = pickSanitizedBootUrl(
    source.preferredShaderPackUrl,
    source.shaderPackUrl,
    source.shaderPack,
    source.wgslPack
  );
  const wgslSubgroupsPackUrl = pickSanitizedBootUrl(
    source.wgslSubgroupsPackUrl,
    source.subgroupsShaderPackUrl,
    source.subgroupsPackUrl,
    source.wgslSubgroupsPack
  );
  const reflectionManifestUrl = pickSanitizedBootUrl(
    source.reflectionManifestUrl,
    source.reflectionUrl,
    source.reflectionManifest
  );
  const pgimUrl = pickSanitizedBootUrl(source.pgimUrl, source.pgim, source.pgimImage);
  const programManifestUrl = pickSanitizedBootUrl(source.programManifestUrl, source.programManifest);
  if (bootBase) out.bootBase = bootBase;
  if (gameBase) out.gameBase = gameBase;
  if (shaderPackUrl) out.shaderPackUrl = shaderPackUrl;
  if (wgslSubgroupsPackUrl) out.wgslSubgroupsPackUrl = wgslSubgroupsPackUrl;
  if (reflectionManifestUrl) out.reflectionManifestUrl = reflectionManifestUrl;
  if (pgimUrl) out.pgimUrl = pgimUrl;
  if (programManifestUrl) out.programManifestUrl = programManifestUrl;

  if (Array.isArray(source.sideModuleUrls)) {
    out.sideModuleUrls = sanitizeSideModuleUrls(source.sideModuleUrls);
  }
  const parsedSideModuleCount = toNonNegativeInt(source.sideModuleCount, null);
  if (parsedSideModuleCount !== null) {
    out.sideModuleCount =
      Array.isArray(out.sideModuleUrls) && out.sideModuleUrls.length > parsedSideModuleCount
        ? out.sideModuleUrls.length
        : parsedSideModuleCount;
  } else if (Array.isArray(out.sideModuleUrls)) {
    out.sideModuleCount = out.sideModuleUrls.length;
  }
  return out;
}

export function createCapabilityProbe({ windowObj, navigatorObj, webgpuAdapterFactory }) {
  return () => {
    const g = typeof globalThis !== 'undefined' ? globalThis : {};
    const host = windowObj && typeof windowObj === 'object' ? windowObj : g;
    const nav = navigatorObj && typeof navigatorObj === 'object' ? navigatorObj : null;

    let crossOriginIsolated = false;
    try {
      crossOriginIsolated =
        windowObj && typeof windowObj === 'object' && 'crossOriginIsolated' in windowObj
          ? windowObj.crossOriginIsolated === true
          : g.crossOriginIsolated === true;
    } catch {
      crossOriginIsolated = false;
    }

    let sharedArrayBuffer = false;
    try {
      sharedArrayBuffer =
        windowObj && typeof windowObj === 'object' && 'SharedArrayBuffer' in windowObj
          ? typeof windowObj.SharedArrayBuffer === 'function'
          : typeof SharedArrayBuffer === 'function';
    } catch {
      sharedArrayBuffer = false;
    }

    let webgpu = false;
    try {
      webgpu = Boolean(
        typeof webgpuAdapterFactory === 'function' || (nav && 'gpu' in nav && nav.gpu != null)
      );
    } catch {
      webgpu = typeof webgpuAdapterFactory === 'function';
    }

    let wasmApi = null;
    try {
      wasmApi =
        windowObj && typeof windowObj === 'object' && 'WebAssembly' in windowObj
          ? windowObj.WebAssembly
          : typeof WebAssembly !== 'undefined'
            ? WebAssembly
            : null;
    } catch {
      wasmApi = null;
    }
    const wasm64 = detectWasm64(wasmApi);

    let opfs = false;
    try {
      opfs = Boolean(nav && nav.storage && typeof nav.storage.getDirectory === 'function');
    } catch {
      opfs = false;
    }

    let gamepad = false;
    try {
      gamepad = Boolean(nav && typeof nav.getGamepads === 'function');
    } catch {
      gamepad = false;
    }

    let audioWorklet = false;
    try {
      const hasAudioContext =
        typeof host.AudioContext === 'function' ||
        typeof host.webkitAudioContext === 'function' ||
        typeof g.AudioContext === 'function' ||
        typeof g.webkitAudioContext === 'function';
      const hasAudioWorkletNode =
        typeof host.AudioWorkletNode === 'function' || typeof g.AudioWorkletNode === 'function';
      audioWorklet = Boolean(hasAudioContext && hasAudioWorkletNode);
    } catch {
      audioWorklet = false;
    }

    return {
      crossOriginIsolated,
      sharedArrayBuffer,
      webgpu,
      wasm64,
      opfs,
      gamepad,
      audioWorklet,
    };
  };
}

export function collectPlainSources(candidates) {
  const out = [];
  for (let i = 0; i < candidates.length; i += 1) {
    const item = candidates[i];
    if (item && typeof item === 'object' && !Array.isArray(item)) {
      out.push(item);
    }
  }
  return out;
}

export function pickFirstDefinedField(sources, keys) {
  for (let i = 0; i < sources.length; i += 1) {
    const src = sources[i];
    for (let j = 0; j < keys.length; j += 1) {
      const key = keys[j];
      if (Object.prototype.hasOwnProperty.call(src, key) && src[key] !== undefined) {
        return { found: true, value: src[key] };
      }
    }
  }
  return PICK_NOT_FOUND;
}

export function pickFirstBooleanField(sources, keys) {
  for (let i = 0; i < sources.length; i += 1) {
    const src = sources[i];
    for (let j = 0; j < keys.length; j += 1) {
      const key = keys[j];
      if (Object.prototype.hasOwnProperty.call(src, key) && typeof src[key] === 'boolean') {
        return { found: true, value: src[key] };
      }
    }
  }
  return PICK_NOT_FOUND;
}

export function invokeFirstHook(target, methodNames, ...args) {
  if (!target || typeof target !== 'object') {
    return false;
  }
  for (let i = 0; i < methodNames.length; i += 1) {
    const fn = target[methodNames[i]];
    if (typeof fn === 'function') {
      try {
        fn.apply(target, args);
      } catch {
        // Optional observer hooks must never disrupt bootstrap or runtime execution.
      }
      return true;
    }
  }
  return false;
}
