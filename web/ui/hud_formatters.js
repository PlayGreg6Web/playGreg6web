// Pure telemetry formatters, sanitizers, swapchain/tonemap token formatters,
// byte/rate/percentage formatters, and export/snapshot payload builders for
// playgta6web's browser HUD controller.
// Zero DOM dependencies; pure ES module compatible with Browser and Node.js.

import { formatBytes } from '../storage/storage_manager.js';
import { sanitizeString } from '../telemetry/crash_report.js';
import {
  ALLOWED_SWAPCHAIN_COLOR_MODES,
  ALLOWED_SWAPCHAIN_FORMATS,
  ALLOWED_TONE_MAP_MODES,
  AUDIO_OUTPUT_STATE,
  AUDIO_OUTPUT_STATE_ALIASES,
  BOOT_MODE,
  DEFAULT_AUDIO_SAMPLE_RATE_HZ,
  DOMINANT_BOTTLENECK_SET,
  MAX_GPU_ADAPTER_LABEL_LENGTH,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  POST_PRESENT_BOOT_MILESTONE_SET,
  SCRIPTED_INPUT_PRESET_RE,
} from './hud_constants.js';

const WS_OR_UNDERSCORE_RE = /[\s_]+/g;
const WS_OR_HYPHEN_RE = /[\s-]+/g;
const CRLF_TAB_RE = /[\r\n\t]+/g;
const CONTROL_CHAR_RE = /[\x00-\x1F\x7F]/;
const CONTROL_CHARS_STRIP_RE = /[\x00-\x1F\x7F]+/g;
const MULTI_SPACE_RE = /\s{2,}/g;
const QUERY_OR_HASH_RE = /[?#]/;
const SIDE_MODULE_NAME_RE = /^[A-Za-z0-9._-]{1,64}$/;
const DATA_URI_BASE64_RE = /\bdata:[^\s;,'"`<>]+;base64,[A-Za-z0-9+/=]{16,}/gi;
const BYTE_CSV_DUMP_RE = /(?:\b(?:0x)?[0-9a-fA-F]{1,4}\s*,\s*){16,}(?:0x)?[0-9a-fA-F]{1,4}\b/g;
const HEX_SPACED_DUMP_RE = /(?:\b[0-9a-fA-F]{2}\s+){16,}[0-9a-fA-F]{2}\b/g;
const HEX_LONG_DUMP_RE = /\b(?:0x)?[0-9a-fA-F]{48,}\b/g;
const BASE64_BLOB_RE =
  /(^|[\s"'`(\[=,:])[A-Za-z0-9+/]{64,}={0,2}(?=$|[\s"'`)\]=,.;:])/g;
const MULTI_SEG_POSIX_PATH_RE =
  /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/){2,}[A-Za-z0-9._~+-]+/g;
const TILDE_HOST_PATH_RE = /(^|[\s"'`(\[=,:])~\/[^\s"'`)\]]+/g;
const SCRIPT_TAG_RE = /<script\b[\s\S]*?<\/script>/gi;
const HTML_TAG_RE = /<[^>]*>/g;
const INLINE_URL_RE = /\b(?:https?|file|data|javascript|ftp|wss?):\/\/[^\s"'`<>)\]},;]*/gi;
const INLINE_SCHEME_RE = /\b(?:javascript|data):[^\s"'`<>)\]},;]*/gi;
const REDACTED_TOKEN_RE = /\??\[REDACTED(?:_[A-Z0-9_]+)?\]/gi;
const WIN_BACKSLASH_TOKEN_RE = /(?:^|\s)[^\s]*\\[^\s]*/g;
const PATH_TRAVERSAL_RE = /\.\.(?:[\\/][^\s]*)?/g;
const POSIX_MULTI_SEG_RE = /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._~+-]*/g;
const POSIX_TWO_SEG_RE = /(^|[\s"'`(\[=,:])\/[A-Za-z0-9._-]+\/[A-Za-z0-9._~+-]+/g;
const QUERY_FRAGMENT_TOKEN_RE = /[?#][^\s]*/g;
const EMPTY_BRACKETS_RE = /\(\s*\)|\[\s*\]/g;
const ADAPTER_DISALLOWED_CHARS_RE = /[^a-z0-9 /._:+(),-]+/g;
const SLASH_SPACING_RE = /\s*\/\s*/g;
const MULTI_SLASH_RE = /(?:\s*\/\s*){2,}/g;
const EDGE_PUNCT_RE = /^[\/\s,;:-]+|[\/\s,;:-]+$/g;
const TRAILING_PUNCT_RE = /[\/\s,;:-]+$/g;

const FRAME_BUDGET_RATE_KEYS = Object.freeze([
  'fps30ComplianceRate',
  'fps30_compliance_rate',
  'complianceRate30Fps',
  'compliance_rate_30fps',
  'fps30Compliance',
  'fps30_compliance',
]);
const FRAME_BUDGET_BOTTLENECK_KEYS = Object.freeze([
  'dominantBottleneck',
  'dominant_bottleneck',
  'bottleneck',
]);
const MEMORY_USED_MB_KEYS = Object.freeze([
  'jsHeapUsedMb',
  'js_heap_used_mb',
  'heapUsedMb',
  'heap_used_mb',
]);
const MEMORY_TOTAL_MB_KEYS = Object.freeze([
  'jsHeapTotalMb',
  'js_heap_total_mb',
  'heapTotalMb',
  'heap_total_mb',
]);
const IO_LANES_KEYS = Object.freeze([
  'mailboxLanes',
  'mailbox_lanes',
  'ioMailboxLanes',
  'io_mailbox_lanes',
  'lanes',
]);
const IO_ACTIVE_KEYS = Object.freeze([
  'activeMailboxLanes',
  'active_mailbox_lanes',
  'activeLanes',
  'active_lanes',
  'httpfsActiveConcurrency',
  'httpfs_active_concurrency',
]);
const IO_PEAK_KEYS = Object.freeze([
  'peakMailboxLanes',
  'peak_mailbox_lanes',
  'peakLanes',
  'peak_lanes',
  'httpfsPeakConcurrency',
  'httpfs_peak_concurrency',
  'maxMailboxLanes',
  'max_mailbox_lanes',
]);
const IO_HIT_PCT_KEYS = Object.freeze([
  'rangeCacheHitRatePct',
  'range_cache_hit_rate_pct',
  'slabHitRatePct',
  'slab_hit_rate_pct',
  'httpfsHitRatePct',
  'httpfs_hit_rate_pct',
]);
const IO_HIT_RATIO_KEYS = Object.freeze([
  'rangeCacheHitRate',
  'range_cache_hit_rate',
  'slabHitRate',
  'slab_hit_rate',
]);
const OPFS_HITS_KEYS = Object.freeze([
  'opfsHits',
  'opfs_hits',
  'opfsCacheHits',
  'opfs_cache_hits',
]);
const OPFS_MISSES_KEYS = Object.freeze([
  'opfsMisses',
  'opfs_misses',
  'opfsCacheMisses',
  'opfs_cache_misses',
]);
const OPFS_WRITES_KEYS = Object.freeze(['opfsWrites', 'opfs_writes']);
const OPFS_BYTES_KEYS = Object.freeze(['bytesFromOpfs', 'bytes_from_opfs']);
const OPFS_NET_BYTES_KEYS = Object.freeze(['bytesFromNetwork', 'bytes_from_network']);
const OPFS_HIT_PCT_KEYS = Object.freeze([
  'opfsHitRatePct',
  'opfs_hit_rate_pct',
  'warmBootHitRatePct',
  'warm_boot_hit_rate_pct',
]);
const OPFS_HIT_RATIO_KEYS = Object.freeze(['opfsHitRate', 'opfs_hit_rate']);
const GPU_ADAPTER_FALLBACK_KEYS = Object.freeze([
  'gpuAdapter',
  'gpu_adapter',
  'adapterLabel',
  'adapter_label',
  'label',
  'description',
  'device',
  'name',
]);
const PERF_ONE_PCT_LOW_KEYS = Object.freeze([
  'onePercentLowFps',
  'one_percent_low_fps',
  'fps1PercentLow',
  'low1PercentFps',
]);
const PERF_P99_KEYS = Object.freeze([
  'p99FrameMs',
  'p99_frame_ms',
  'p99FrameTimeMs',
  'p99_frame_time_ms',
]);
const PERF_ZERO_COPY_KEYS = Object.freeze([
  'zeroCopyUploads',
  'zero_copy_uploads',
  'binkZeroCopyUploads',
  'bink_zero_copy_uploads',
  'zeroCopyFramesForwarded',
  'zero_copy_frames_forwarded',
  'zeroCopyFrames',
  'binkZeroCopyFrames',
]);
const BOOT_STAGE_WORD_RE_CACHE = new Map();

function getBootStageWordRegExp(stage) {
  let re = BOOT_STAGE_WORD_RE_CACHE.get(stage);
  if (!re) {
    re = new RegExp(`\\b${stage}\\b`, 'i');
    BOOT_STAGE_WORD_RE_CACHE.set(stage, re);
  }
  return re;
}

export function toErrorMessage(err, fallback = 'Unknown error') {
  if (err instanceof Error && typeof err.message === 'string' && err.message.length > 0) {
    return err.message;
  }
  if (typeof err === 'string' && err.length > 0) {
    return err;
  }
  if (err && typeof err === 'object' && typeof err.message === 'string' && err.message.length > 0) {
    return err.message;
  }
  return fallback;
}

export function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function safeGet(obj, key) {
  if (!obj || typeof obj !== 'object') {
    return undefined;
  }
  try {
    return obj[key];
  } catch {
    return undefined;
  }
}

export function pickFirstDefined(obj, keys) {
  if (!obj || typeof obj !== 'object') {
    return undefined;
  }
  for (let i = 0; i < keys.length; i += 1) {
    const val = safeGet(obj, keys[i]);
    if (val !== undefined) {
      return val;
    }
  }
  return undefined;
}

export function pickTelemetryField(primary, secondary, keys) {
  const fromPrimary = pickFirstDefined(primary, keys);
  if (fromPrimary !== undefined) {
    return fromPrimary;
  }
  if (secondary && secondary !== primary) {
    return pickFirstDefined(secondary, keys);
  }
  return undefined;
}

export function hasAnyDefinedKey(obj, keys) {
  return pickFirstDefined(obj, keys) !== undefined;
}

export function toUint8Array(data) {
  if (data instanceof Uint8Array) {
    return data;
  }
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  throw new TypeError('Expected binary trace data (Uint8Array, ArrayBufferView, or ArrayBuffer)');
}

export function toNonNegativeInt(value, fallback = 0) {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }
  if (typeof value === 'boolean' || typeof value === 'symbol' || typeof value === 'object') {
    return fallback;
  }
  if (typeof value === 'bigint') {
    if (value < 0n) {
      return fallback;
    }
    return value > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(value);
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) {
    return fallback;
  }
  return Math.min(Number.MAX_SAFE_INTEGER, Math.floor(n));
}

export function toNonNegativeFiniteNumber(value, fallback = null) {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }
  if (typeof value === 'boolean' || typeof value === 'symbol' || typeof value === 'object') {
    return fallback;
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) {
    return fallback;
  }
  return n;
}

export function toUnitIntervalNumber(value, fallback = 0) {
  const n = toNonNegativeFiniteNumber(value, null);
  if (n === null) {
    return fallback;
  }
  return Math.min(1, n);
}

export function sanitizeSwapchainFormatToken(raw) {
  if (typeof raw !== 'string') return null;
  if (ALLOWED_SWAPCHAIN_FORMATS.has(raw)) return raw;
  const token = raw.trim().toLowerCase();
  return token.length > 0 && token.length <= 32 && ALLOWED_SWAPCHAIN_FORMATS.has(token)
    ? token
    : null;
}

export function sanitizeToneMapModeToken(raw) {
  if (typeof raw !== 'string') return null;
  if (ALLOWED_TONE_MAP_MODES.has(raw)) return raw;
  const token = raw.trim().toLowerCase();
  return ALLOWED_TONE_MAP_MODES.has(token) ? token : null;
}

/**
 * Sanitizes a swapchain color mode string against a strict allowlist or derives
 * a canonical mode from toneMapMode / isHdrStream / toneMapActive / applySrgbEncode / swapchainFormat.
 *
 * @param {unknown} raw
 * @param {object} [ctx]
 * @returns {string|null}
 */
export function normalizeSwapchainColorMode(raw, ctx = null) {
  if (typeof raw === 'string') {
    if (ALLOWED_SWAPCHAIN_COLOR_MODES.has(raw)) {
      return raw;
    }
    const token = raw
      .trim()
      .toLowerCase()
      .replace(WS_OR_UNDERSCORE_RE, '-');
    if (token.length > 0 && token.length <= 32 && ALLOWED_SWAPCHAIN_COLOR_MODES.has(token)) {
      return token;
    }
  }
  if (ctx && typeof ctx === 'object') {
    const toneMapMode = sanitizeToneMapModeToken(ctx.toneMapMode);
    const isHdr = Boolean(ctx.isHdrStream);
    const toneMapActive = Boolean(ctx.toneMapActive);
    const applySrgb = typeof ctx.applySrgbEncode === 'boolean' ? ctx.applySrgbEncode : null;
    const fmt = sanitizeSwapchainFormatToken(ctx.swapchainFormat);
    if (toneMapActive) {
      if (toneMapMode === 'aces') return 'hdr-tonemap-aces';
      if (toneMapMode === 'reinhard') return 'hdr-tonemap-reinhard';
      return 'hdr-tonemap';
    }
    if (isHdr || fmt === 'rgba16float' || fmt === 'rg11b10ufloat' || fmt === 'rgba32float') {
      if (toneMapMode === 'aces') return 'hdr-tonemap-aces';
      if (toneMapMode === 'reinhard') return 'hdr-tonemap-reinhard';
      return 'hdr-linear';
    }
    if (applySrgb === true) {
      return 'srgb-encode';
    }
    if (fmt && fmt.endsWith('-srgb')) {
      return 'sdr-srgb';
    }
    if (fmt && (fmt === 'bgra8unorm' || fmt === 'rgba8unorm' || fmt === 'rgb10a2unorm')) {
      return 'sdr-passthrough';
    }
  }
  return null;
}

/**
 * Recursively clones a value into a JSON-safe structure that never throws on
 * BigInt values, circular object graphs, Error instances, or typed arrays.
 *
 * @param {unknown} value
 * @param {WeakSet<object>} [seen]
 * @param {number} [depth]
 * @returns {unknown}
 */
export function sanitizeForJson(value, seen = new WeakSet(), depth = 0) {
  if (value === null || value === undefined) {
    return value === undefined ? null : null;
  }
  const kind = typeof value;
  if (kind === 'boolean') return value;
  if (kind === 'number') return Number.isFinite(value) ? value : null;
  if (kind === 'bigint') return value.toString();
  if (kind === 'string') return value;
  if (kind === 'symbol' || kind === 'function') return undefined;
  if (depth >= 12) return '[MaxDepth]';

  if (value instanceof Error) {
    return {
      name: typeof value.name === 'string' ? value.name : 'Error',
      message: sanitizeString(typeof value.message === 'string' ? value.message : ''),
    };
  }
  if (value instanceof Date) {
    return Number.isFinite(value.getTime()) ? value.toISOString() : null;
  }
  if (ArrayBuffer.isView(value)) {
    return `[TypedArray byteLength=${value.byteLength}]`;
  }
  if (value instanceof ArrayBuffer) {
    return `[ArrayBuffer byteLength=${value.byteLength}]`;
  }

  if (typeof value === 'object') {
    if (seen.has(value)) {
      return '[Circular]';
    }
    seen.add(value);
    try {
      if (Array.isArray(value)) {
        const out = [];
        const cap = Math.min(value.length, 512);
        for (let i = 0; i < cap; i += 1) {
          const item = sanitizeForJson(value[i], seen, depth + 1);
          out.push(item === undefined ? null : item);
        }
        return out;
      }
      const out = {};
      const keys = Object.keys(value);
      for (let i = 0; i < keys.length; i += 1) {
        const key = keys[i];
        let propVal;
        try {
          propVal = value[key];
        } catch {
          propVal = '[Unreadable]';
        }
        if (propVal === undefined || typeof propVal === 'function' || typeof propVal === 'symbol') {
          continue;
        }
        const cleaned = sanitizeForJson(propVal, seen, depth + 1);
        if (cleaned !== undefined) {
          out[key] = cleaned;
        }
      }
      return out;
    } finally {
      seen.delete(value);
    }
  }
  return null;
}

/**
 * Serializes any value to JSON safely without throwing on BigInt or circular references.
 *
 * @param {unknown} value
 * @param {number} [space=2]
 * @returns {string}
 */
export function safeJsonStringify(value, space = 2) {
  return JSON.stringify(sanitizeForJson(value), null, space);
}

/**
 * Sanitizes a live WebGPU validation error message for HUD display:
 * strips control chars, host filesystem paths, file:// URLs, query strings,
 * auth tokens, and embedded binary/hex/base64 dumps, then caps length.
 *
 * @param {unknown} raw
 * @param {number} [maxLength=MAX_VALIDATION_ERROR_MESSAGE_LENGTH]
 * @returns {string}
 */
export function sanitizeValidationErrorMessage(
  raw,
  maxLength = MAX_VALIDATION_ERROR_MESSAGE_LENGTH
) {
  const limit =
    typeof maxLength === 'number' && Number.isFinite(maxLength) && maxLength >= 1
      ? Math.floor(maxLength)
      : MAX_VALIDATION_ERROR_MESSAGE_LENGTH;

  let text = '';
  if (typeof raw === 'string') {
    text = raw;
  } else if (raw instanceof Error) {
    text = typeof raw.message === 'string' && raw.message.length > 0 ? raw.message : raw.name;
  } else if (raw && typeof raw === 'object') {
    if (typeof raw.message === 'string' && raw.message.length > 0) {
      text = raw.message;
    } else if (raw.error && typeof raw.error === 'object' && typeof raw.error.message === 'string') {
      text = raw.error.message;
    } else if (typeof raw.error === 'string' && raw.error.length > 0) {
      text = raw.error;
    } else if (typeof raw.reason === 'string' && raw.reason.length > 0) {
      text = raw.reason;
    }
  } else if (raw !== null && raw !== undefined) {
    text = String(raw);
  }

  // Normalize whitespace and remove control characters before path/token redaction.
  text = text.replace(CRLF_TAB_RE, ' ').replace(CONTROL_CHARS_STRIP_RE, '');
  text = sanitizeString(text);

  // Strip embedded data URIs, byte arrays, long hex dumps, and base64 blobs.
  text = text.replace(DATA_URI_BASE64_RE, '[REDACTED_BUFFER]');
  text = text.replace(BYTE_CSV_DUMP_RE, '[REDACTED_BUFFER]');
  text = text.replace(HEX_SPACED_DUMP_RE, '[REDACTED_BUFFER]');
  text = text.replace(HEX_LONG_DUMP_RE, '[REDACTED_BUFFER]');
  text = text.replace(BASE64_BLOB_RE, '$1[REDACTED_BUFFER]');

  // Also strip any remaining multi-segment POSIX host paths or tilde home paths missed by known root lists.
  text = text.replace(MULTI_SEG_POSIX_PATH_RE, '$1[REDACTED_PATH]');
  if (text.indexOf('~/') !== -1) {
    text = text.replace(TILDE_HOST_PATH_RE, '$1[REDACTED_PATH]');
  }

  text = text.replace(MULTI_SPACE_RE, ' ').trim();
  if (!text) {
    text = 'WebGPU validation error';
  }

  if (text.length > limit) {
    if (limit <= 3) {
      return text.slice(0, limit);
    }
    return `${text.slice(0, limit - 3)}...`;
  }
  return text;
}

/**
 * Sanitizes a 30 FPS frame-budget compliance rate into a finite number clamped
 * to `[0, 1]`, returning `null` for non-finite, missing, or non-numeric inputs.
 *
 * @param {unknown} raw
 * @returns {number|null}
 */
export function sanitizeFps30ComplianceRate(raw) {
  if (raw === undefined || raw === null || raw === '') {
    return null;
  }
  if (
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

/**
 * Sanitizes an HTTPFS I/O mailbox lane count to a positive integer (`>= 1`),
 * returning `null` for zero, negative, non-finite, or invalid inputs.
 *
 * @param {unknown} raw
 * @returns {number|null}
 */
export function sanitizeMailboxLanes(raw) {
  if (raw === undefined || raw === null || raw === '') {
    return null;
  }
  if (typeof raw === 'boolean' || typeof raw === 'symbol' || typeof raw === 'object') {
    return null;
  }
  if (typeof raw === 'bigint') {
    if (raw < 1n) {
      return null;
    }
    return raw > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(raw);
  }
  const n = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(n) || n < 1) {
    return null;
  }
  return Math.min(Number.MAX_SAFE_INTEGER, Math.floor(n));
}

/**
 * Sanitizes a percentage value into `[0, 100]` (rounded to 1 decimal place),
 * returning `null` for negative, non-finite, boolean, object, or hostile inputs.
 * When `isUnitRatio` is `true`, values in `[0, 1]` are scaled by 100.
 *
 * @param {unknown} raw
 * @param {boolean} [isUnitRatio=false]
 * @returns {number|null}
 */
export function sanitizePercentage(raw, isUnitRatio = false) {
  if (raw === undefined || raw === null || raw === '') {
    return null;
  }
  if (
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
  const scaled = isUnitRatio && n <= 1 ? n * 100 : n;
  const clamped = Math.min(100, Math.max(0, scaled));
  const rounded = Math.round(clamped * 10) / 10;
  return rounded === 0 ? 0 : rounded;
}

export function sanitizeSideModuleName(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  let candidate = raw.trim();
  if (!candidate) {
    return null;
  }
  // Strip query strings / fragments before extracting basename.
  const qIdx = candidate.search(QUERY_OR_HASH_RE);
  if (qIdx !== -1) {
    candidate = candidate.slice(0, qIdx);
  }
  // Extract only the final path segment (works for both POSIX and Windows separators).
  const lastSlash = Math.max(candidate.lastIndexOf('/'), candidate.lastIndexOf('\\'));
  if (lastSlash !== -1) {
    candidate = candidate.slice(lastSlash + 1);
  }
  candidate = candidate.trim();
  if (!candidate || candidate === '.' || candidate === '..') {
    return null;
  }
  if (!SIDE_MODULE_NAME_RE.test(candidate)) {
    return null;
  }
  return candidate;
}

/**
 * Strictly sanitizes a scripted-input preset identifier for HUD display.
 * Accepts only `/^[a-z0-9][a-z0-9_-]{0,31}$/i` (rejecting paths, URLs,
 * control characters, and arbitrary text to `null`).
 *
 * @param {unknown} raw
 * @returns {string|null}
 */
export function sanitizeScriptedInputPreset(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  if (!trimmed || CONTROL_CHAR_RE.test(trimmed)) {
    return null;
  }
  if (!SCRIPTED_INPUT_PRESET_RE.test(trimmed)) {
    return null;
  }
  return trimmed;
}

function allowlistBottleneckToken(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  if (DOMINANT_BOTTLENECK_SET.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toLowerCase().replace(WS_OR_HYPHEN_RE, '_');
  if (!normalized || !DOMINANT_BOTTLENECK_SET.has(normalized)) {
    return null;
  }
  return normalized;
}

function resolveAudioOutputToken(raw) {
  if (typeof raw !== 'string') {
    return AUDIO_OUTPUT_STATE.SUSPENDED;
  }
  if (Object.prototype.hasOwnProperty.call(AUDIO_OUTPUT_STATE_ALIASES, raw)) {
    return AUDIO_OUTPUT_STATE_ALIASES[raw];
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return AUDIO_OUTPUT_STATE.SUSPENDED;
  }
  return Object.prototype.hasOwnProperty.call(AUDIO_OUTPUT_STATE_ALIASES, normalized)
    ? AUDIO_OUTPUT_STATE_ALIASES[normalized]
    : AUDIO_OUTPUT_STATE.SUSPENDED;
}

export function formatCleanPct(pct) {
  const rounded = Math.round(pct * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded}%` : `${rounded.toFixed(1)}%`;
}

export function formatRoundedMbValue(mb) {
  const rounded = Math.round(mb * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded}` : rounded.toFixed(1);
}

export function formatCompliancePct(rate) {
  const pct = Math.round(rate * 1000) / 10;
  return Number.isInteger(pct) ? `${pct}%` : `${pct.toFixed(1)}%`;
}

export function formatFrameBudgetValueText(rate, bottleneck) {
  if (rate !== null && bottleneck !== null) {
    return `${formatCompliancePct(rate)} (${bottleneck})`;
  }
  if (rate !== null) {
    return formatCompliancePct(rate);
  }
  if (bottleneck !== null) {
    return bottleneck;
  }
  return '';
}

export function formatMemoryValueText(usedMb, totalMb) {
  if (usedMb !== null && totalMb !== null) {
    return `${formatRoundedMbValue(usedMb)} / ${formatRoundedMbValue(totalMb)} MB`;
  }
  if (usedMb !== null) {
    return `${formatRoundedMbValue(usedMb)} MB`;
  }
  if (totalMb !== null) {
    return `-- / ${formatRoundedMbValue(totalMb)} MB`;
  }
  return '';
}

export function formatMemoryByteSize(bytes) {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) {
    return '';
  }
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${Math.floor(bytes)} B`;
}

export function formatGpuMemoryValueText(m) {
  if (!isPlainObject(m)) {
    return '';
  }
  const totalLive =
    m.totalLiveGpuBytes !== null && m.totalLiveGpuBytes !== undefined
      ? m.totalLiveGpuBytes
      : m.liveBufferBytes !== null || m.liveTextureBytes !== null
        ? (m.liveBufferBytes || 0) + (m.liveTextureBytes || 0)
        : m.vramBytes;
  const totalPeak =
    m.peakBufferBytes !== null || m.peakTextureBytes !== null
      ? (m.peakBufferBytes || 0) + (m.peakTextureBytes || 0)
      : null;
  if (totalLive === null || totalLive === undefined) {
    if (totalPeak !== null) {
      return `peak ${formatMemoryByteSize(totalPeak)}`;
    }
    return '';
  }
  const parts = [];
  if (m.liveBufferBytes !== null && m.liveBufferBytes !== undefined) {
    parts.push(`buf ${formatMemoryByteSize(m.liveBufferBytes)}`);
  }
  if (m.liveTextureBytes !== null && m.liveTextureBytes !== undefined) {
    parts.push(`tex ${formatMemoryByteSize(m.liveTextureBytes)}`);
  }
  if (totalPeak !== null && totalPeak > 0) {
    parts.push(`peak ${formatMemoryByteSize(totalPeak)}`);
  }
  const base = formatMemoryByteSize(totalLive);
  return parts.length > 0 ? `${base} (${parts.join(', ')})` : base;
}

export function formatShaderStreamingValueText(g) {
  if (!isPlainObject(g)) {
    return '';
  }
  const hasReady = typeof g.rangedShaderReady === 'number';
  const hasFetches = typeof g.rangedShaderFetches === 'number';
  if (!hasReady && !hasFetches) {
    return g.rangedPackActive === true ? 'Active' : '';
  }
  const ready = hasReady ? g.rangedShaderReady : 0;
  const fetches = hasFetches ? g.rangedShaderFetches : 0;
  const pending =
    typeof g.asyncShaderPendingCount === 'number' && g.asyncShaderPendingCount > 0
      ? ` (${g.asyncShaderPendingCount} pending)`
      : '';
  return `${ready} ready · ${fetches} fetch${fetches === 1 ? '' : 'es'}${pending}`;
}

/**
 * Formats 30 FPS frame-budget compliance and dominant bottleneck for Diagnostics
 * display (e.g. `'30 FPS budget: 96.4% (gpu_bound)'`). Returns `''` when unset.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatFrameBudgetStatus(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'frameBudget'))
    ? safeGet(input, 'frameBudget')
    : input;
  const rate = sanitizeFps30ComplianceRate(pickFirstDefined(source, FRAME_BUDGET_RATE_KEYS));
  const bottleneck = allowlistBottleneckToken(
    pickFirstDefined(source, FRAME_BUDGET_BOTTLENECK_KEYS)
  );
  const valueText = formatFrameBudgetValueText(rate, bottleneck);
  return valueText ? `30 FPS budget: ${valueText}` : '';
}

/**
 * Formats JS heap memory usage in MB for Diagnostics display
 * (e.g. `'JS heap: 256 / 512 MB'`, `'JS heap: 42.5 MB'`). Returns `''` when unset.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatMemoryStats(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'memory')) ? safeGet(input, 'memory') : input;
  const usedMb = toNonNegativeFiniteNumber(pickFirstDefined(source, MEMORY_USED_MB_KEYS), null);
  const totalMb = toNonNegativeFiniteNumber(pickFirstDefined(source, MEMORY_TOTAL_MB_KEYS), null);
  const valueText = formatMemoryValueText(usedMb, totalMb);
  return valueText ? `JS heap: ${valueText}` : '';
}

/**
 * Formats HTTPFS I/O mailbox lane count and optional live concurrency / cache hit-rate
 * for Diagnostics display (e.g. `'I/O lanes: 4'`, `'I/O: 8/8 lanes (peak 8, cache 94.2%)'`).
 * Returns `''` when unset or invalid.
 *
 * @param {unknown} lanes
 * @returns {string}
 */
export function formatIoMailboxLanes(lanes) {
  if (!isPlainObject(lanes)) {
    const count = sanitizeMailboxLanes(lanes);
    return count !== null ? `I/O lanes: ${count}` : '';
  }
  const source = isPlainObject(safeGet(lanes, 'io')) ? safeGet(lanes, 'io') : lanes;
  const count = sanitizeMailboxLanes(pickFirstDefined(source, IO_LANES_KEYS));
  const active = toNonNegativeInt(pickFirstDefined(source, IO_ACTIVE_KEYS), null);
  const peak = toNonNegativeInt(pickFirstDefined(source, IO_PEAK_KEYS), null);
  const rawHitPct = pickFirstDefined(source, IO_HIT_PCT_KEYS);
  const rawHitRatio = pickFirstDefined(source, IO_HIT_RATIO_KEYS);
  const hitRatePct =
    rawHitPct !== undefined
      ? sanitizePercentage(rawHitPct, false)
      : rawHitRatio !== undefined
        ? sanitizePercentage(rawHitRatio, true)
        : null;

  if (count === null && active === null && peak === null && hitRatePct === null) {
    return '';
  }

  // Backward-compatible exact format when only mailboxLanes is set.
  if (count !== null && active === null && peak === null && hitRatePct === null) {
    return `I/O lanes: ${count}`;
  }

  const details = [];
  if (peak !== null) {
    details.push(`peak ${peak}`);
  }
  if (hitRatePct !== null) {
    details.push(`cache ${formatCleanPct(hitRatePct)}`);
  }

  if (active !== null && count !== null) {
    return details.length > 0
      ? `I/O: ${active}/${count} lanes (${details.join(', ')})`
      : `I/O: ${active}/${count} lanes`;
  }
  if (count !== null) {
    return `I/O lanes: ${count} (${details.join(', ')})`;
  }
  if (peak !== null) {
    return hitRatePct !== null
      ? `I/O lanes: peak ${peak} (cache ${formatCleanPct(hitRatePct)})`
      : `I/O lanes: peak ${peak}`;
  }
  return `I/O cache: ${formatCleanPct(hitRatePct)}`;
}

export function formatIoValueText(io) {
  if (!isPlainObject(io)) {
    return '';
  }
  const { mailboxLanes: count, activeMailboxLanes: active, peakMailboxLanes: peak, rangeCacheHitRatePct: hit } = io;
  if (count === null && active === null && peak === null && hit === null) {
    return '';
  }
  if (count !== null && active === null && peak === null && hit === null) {
    return String(count);
  }
  const details = [];
  if (peak !== null) {
    details.push(`peak ${peak}`);
  }
  if (hit !== null) {
    details.push(`cache ${formatCleanPct(hit)}`);
  }
  if (active !== null && count !== null) {
    return details.length > 0 ? `${active}/${count} lanes (${details.join(', ')})` : `${active}/${count} lanes`;
  }
  if (count !== null) {
    return details.length > 0 ? `${count} lanes (${details.join(', ')})` : String(count);
  }
  return details.join(', ');
}

export function computeOpfsHitRatePct(hits, misses, bytesFromOpfs, bytesFromNetwork, explicitPct) {
  if (explicitPct !== null && explicitPct !== undefined) {
    return explicitPct;
  }
  const lookups = hits + misses;
  if (lookups > 0) {
    return Math.round((hits / lookups) * 1000) / 10;
  }
  const totalBytes = bytesFromOpfs + bytesFromNetwork;
  if (totalBytes > 0) {
    return Math.round((bytesFromOpfs / totalBytes) * 1000) / 10;
  }
  return null;
}

/**
 * Formats sanitized OPFS warm-boot hit-rate telemetry for Diagnostics display
 * (e.g. `'OPFS warm-boot: 90% (18/20 hits, 128 MiB cached)'`). Returns `''` when unset.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatOpfsWarmBootStatus(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const nested =
    (isPlainObject(safeGet(input, 'opfs')) && safeGet(input, 'opfs')) ||
    (isPlainObject(safeGet(input, 'opfsTelemetry')) && safeGet(input, 'opfsTelemetry')) ||
    (isPlainObject(safeGet(input, 'preloadTelemetry')) && safeGet(input, 'preloadTelemetry')) ||
    input;

  const hits = toNonNegativeInt(pickFirstDefined(nested, OPFS_HITS_KEYS), 0);
  const misses = toNonNegativeInt(pickFirstDefined(nested, OPFS_MISSES_KEYS), 0);
  const writes = toNonNegativeInt(pickFirstDefined(nested, OPFS_WRITES_KEYS), 0);
  const bytesFromOpfs = toNonNegativeInt(pickFirstDefined(nested, OPFS_BYTES_KEYS), 0);
  const bytesFromNetwork = toNonNegativeInt(pickFirstDefined(nested, OPFS_NET_BYTES_KEYS), 0);
  const rawPct = pickFirstDefined(nested, OPFS_HIT_PCT_KEYS);
  const rawRatio = pickFirstDefined(nested, OPFS_HIT_RATIO_KEYS);
  const explicitPct =
    rawPct !== undefined
      ? sanitizePercentage(rawPct, false)
      : rawRatio !== undefined
        ? sanitizePercentage(rawRatio, true)
        : null;

  const hitRatePct = computeOpfsHitRatePct(hits, misses, bytesFromOpfs, bytesFromNetwork, explicitPct);
  const lookups = hits + misses;

  if (hitRatePct === null && lookups === 0 && writes === 0 && bytesFromOpfs === 0 && bytesFromNetwork === 0) {
    return '';
  }

  const details = [];
  if (lookups > 0) {
    details.push(`${hits}/${lookups} hits`);
  }
  if (bytesFromOpfs > 0) {
    details.push(`${formatBytes(bytesFromOpfs)} cached`);
  }
  if (writes > 0 && hits === 0) {
    details.push(`${writes} write${writes === 1 ? '' : 's'}`);
  }

  if (hitRatePct !== null) {
    return details.length > 0
      ? `OPFS warm-boot: ${formatCleanPct(hitRatePct)} (${details.join(', ')})`
      : `OPFS warm-boot: ${formatCleanPct(hitRatePct)}`;
  }
  return `OPFS warm-boot: ${details.join(', ')}`;
}

export function formatOpfsValueText(opfs) {
  if (!isPlainObject(opfs)) {
    return '';
  }
  const { opfsHitRatePct, opfsHits, opfsMisses, opfsWrites, bytesFromOpfs } = opfs;
  const lookups = opfsHits + opfsMisses;
  if (opfsHitRatePct === null && lookups === 0 && opfsWrites === 0 && bytesFromOpfs === 0) {
    return '';
  }
  if (opfsHitRatePct !== null) {
    return lookups > 0
      ? `${formatCleanPct(opfsHitRatePct)} (${opfsHits}/${lookups})`
      : formatCleanPct(opfsHitRatePct);
  }
  return `${opfsWrites} write${opfsWrites === 1 ? '' : 's'}`;
}

/**
 * Formats a concise combined Diagnostics line covering 30 FPS budget, JS heap MB,
 * HTTPFS mailbox lanes, and optional OPFS warm-boot / live audio ring metrics,
 * cleanly omitting any unset metrics.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatDiagnosticsSummary(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const parts = [];
  const budgetText = formatFrameBudgetStatus(input);
  if (budgetText) {
    parts.push(budgetText);
  }
  const memoryText = formatMemoryStats(input);
  if (memoryText) {
    parts.push(memoryText);
  }
  const ioSource = isPlainObject(safeGet(input, 'io')) ? safeGet(input, 'io') : input;
  const lanesText = formatIoMailboxLanes(ioSource);
  if (lanesText) {
    parts.push(lanesText);
  }
  const opfsText = formatOpfsWarmBootStatus(input);
  if (opfsText) {
    parts.push(opfsText);
  }
  const audioSource = isPlainObject(safeGet(input, 'audio')) ? safeGet(input, 'audio') : null;
  if (audioSource) {
    const audioRingText = formatAudioRingSummary(audioSource);
    if (audioRingText) {
      parts.push(audioRingText);
    }
  }
  return parts.join(' · ');
}

/**
 * Sanitizes an active WebGPU adapter label (or adapter info object) into a safe,
 * lowercase vendor/architecture label (e.g. `'nvidia / turing'`, `'intel / gen-12lp'`),
 * capped at `maxLength` (default 96 chars) with zero host paths, URLs, scripts,
 * control characters, or secrets. Returns `null` when empty or wholly invalid.
 *
 * @param {unknown} raw
 * @param {number} [maxLength=MAX_GPU_ADAPTER_LABEL_LENGTH]
 * @returns {string|null}
 */
export function sanitizeGpuAdapterLabel(raw, maxLength = MAX_GPU_ADAPTER_LABEL_LENGTH) {
  const limit =
    typeof maxLength === 'number' && Number.isFinite(maxLength) && maxLength >= 1
      ? Math.min(MAX_GPU_ADAPTER_LABEL_LENGTH, Math.floor(maxLength))
      : MAX_GPU_ADAPTER_LABEL_LENGTH;

  let text = '';
  if (typeof raw === 'string') {
    text = raw;
  } else if (isPlainObject(raw)) {
    const nestedInfo = safeGet(raw, 'info');
    const source = isPlainObject(nestedInfo) ? nestedInfo : raw;
    const rawVendor = safeGet(source, 'vendor');
    const rawArch = safeGet(source, 'architecture') ?? safeGet(source, 'arch');
    const parts = [];
    if (typeof rawVendor === 'string' && rawVendor.trim().length > 0) {
      parts.push(rawVendor.trim());
    }
    if (typeof rawArch === 'string' && rawArch.trim().length > 0) {
      const archTrimmed = rawArch.trim();
      if (
        parts.length === 0 ||
        parts[0].toLowerCase() !== archTrimmed.toLowerCase()
      ) {
        parts.push(archTrimmed);
      }
    }
    if (parts.length > 0) {
      text = parts.join(' / ');
    } else {
      const fallback = pickFirstDefined(source, GPU_ADAPTER_FALLBACK_KEYS);
      if (typeof fallback === 'string') {
        text = fallback;
      } else {
        return null;
      }
    }
  } else {
    return null;
  }

  // Strip control characters and collapse whitespace before redaction.
  text = text.replace(CRLF_TAB_RE, ' ').replace(CONTROL_CHARS_STRIP_RE, '');
  if (!text.trim()) {
    return null;
  }

  // Strip HTML/script blocks, URLs, and inline query/secret tokens.
  if (text.indexOf('<') !== -1 || text.indexOf(':') !== -1) {
    text = text.replace(SCRIPT_TAG_RE, ' ');
    text = text.replace(HTML_TAG_RE, ' ');
    text = text.replace(INLINE_URL_RE, ' ');
    text = text.replace(INLINE_SCHEME_RE, ' ');
  }

  // Redact host filesystem paths, file:// URLs, tokens, and binary blobs.
  text = sanitizeString(text);
  text = text.replace(REDACTED_TOKEN_RE, ' ');

  // Strip any remaining Windows backslash paths, path traversal, tilde paths, or multi-segment POSIX paths.
  text = text.replace(WIN_BACKSLASH_TOKEN_RE, ' ');
  text = text.replace(PATH_TRAVERSAL_RE, ' ');
  if (text.indexOf('~/') !== -1) {
    text = text.replace(TILDE_HOST_PATH_RE, '$1 ');
  }
  text = text.replace(POSIX_MULTI_SEG_RE, '$1 ');
  text = text.replace(POSIX_TWO_SEG_RE, '$1 ');
  text = text.replace(QUERY_FRAGMENT_TOKEN_RE, ' ');

  text = text.toLowerCase();
  text = text.replace(EMPTY_BRACKETS_RE, ' ');
  text = text.replace(ADAPTER_DISALLOWED_CHARS_RE, ' ');
  text = text.replace(SLASH_SPACING_RE, ' / ');
  text = text.replace(MULTI_SLASH_RE, ' / ');
  text = text.replace(MULTI_SPACE_RE, ' ').trim();
  text = text.replace(EDGE_PUNCT_RE, '').trim();

  if (!text) {
    return null;
  }

  if (text.length > limit) {
    text = text
      .slice(0, limit)
      .replace(TRAILING_PUNCT_RE, '')
      .trim();
  }

  return text || null;
}

export function formatDurationShortMs(ms) {
  const value = toNonNegativeFiniteNumber(ms, null);
  if (value === null) {
    return '';
  }
  if (value >= 1000) {
    return `${(value / 1000).toFixed(1)}s`;
  }
  return `${Math.round(value)}ms`;
}

export function formatElapsedSeconds(ms) {
  const clamped = typeof ms === 'number' && Number.isFinite(ms) && ms > 0 ? ms : 0;
  return `${(clamped / 1000).toFixed(1)}s`;
}

/**
 * Formats a sanitized WebGPU adapter label for HUD display (e.g. `'GPU: nvidia / turing'`).
 * Returns `''` when absent or invalid.
 *
 * @param {unknown} label
 * @returns {string}
 */
export function formatGpuAdapter(label) {
  const safe = sanitizeGpuAdapterLabel(label);
  return safe ? `GPU: ${safe}` : '';
}

/**
 * Formats a black-loading duration in milliseconds for HUD display
 * (e.g. `'Black loading: 3.5s'`, `'Black loading: 450ms'`). Returns `''` when absent.
 *
 * @param {unknown} ms
 * @returns {string}
 */
export function formatBlackLoadingMs(ms) {
  const formatted = formatDurationShortMs(ms);
  return formatted ? `Black loading: ${formatted}` : '';
}

/**
 * Formats time-to-first-visible-frame in milliseconds for HUD display
 * (e.g. `'First visible frame: 4.1s'`). Returns `''` when absent.
 *
 * @param {unknown} ms
 * @returns {string}
 */
export function formatFirstVisibleFrameMs(ms) {
  const formatted = formatDurationShortMs(ms);
  return formatted ? `First visible frame: ${formatted}` : '';
}

/**
 * Formats the combined loading-assets / black-loading / first-visible-frame
 * indicator text for HUD display. Returns `''` when none are set.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatLoadingStatus(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'gpu')) ? safeGet(input, 'gpu') : input;
  const loadingAssets = safeGet(source, 'loadingAssets') === true;
  const blackMs = toNonNegativeFiniteNumber(safeGet(source, 'blackLoadingMs'), null);
  const firstMs = toNonNegativeFiniteNumber(safeGet(source, 'firstVisibleFrameMs'), null);

  if (loadingAssets) {
    const dur = formatDurationShortMs(blackMs);
    return dur ? `Loading assets (${dur})` : 'Loading assets';
  }
  if (firstMs !== null) {
    return `First visible frame: ${formatDurationShortMs(firstMs)}`;
  }
  if (blackMs !== null) {
    return `Black loading: ${formatDurationShortMs(blackMs)}`;
  }
  return '';
}

/**
 * Formats guest audio PCM ring status (attachment, drained frames, underruns,
 * and normalized peak level percentage) for HUD display.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatGuestAudioStatus(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'audio')) ? safeGet(input, 'audio') : input;
  const attached = safeGet(source, 'guestRingAttached') === true;
  const drained = toNonNegativeInt(safeGet(source, 'guestFramesDrained'), 0);
  const underruns = toNonNegativeInt(safeGet(source, 'guestUnderruns'), 0);
  const peak = toUnitIntervalNumber(safeGet(source, 'guestPeakLevel'), 0);

  const details = [];
  if (drained > 0) {
    details.push(`${drained} drained`);
  }
  if (underruns > 0) {
    details.push(`${underruns} underrun${underruns === 1 ? '' : 's'}`);
  }
  if (peak > 0) {
    details.push(`peak ${Math.round(peak * 100)}%`);
  }

  const stateLabel = attached ? 'attached' : 'detached';
  return details.length > 0
    ? `Guest PCM: ${stateLabel} (${details.join(', ')})`
    : `Guest PCM: ${stateLabel}`;
}

/**
 * Formats an audio PCM frame count into a compact human-readable label
 * (e.g. `'12.6M frames'`, `'480.0K frames'`, `'4800 frames'`).
 *
 * @param {unknown} frames
 * @returns {string}
 */
export function formatAudioFrameCount(frames) {
  const count = toNonNegativeInt(frames, null);
  if (count === null) {
    return '';
  }
  if (count >= 1_000_000) {
    return `${(count / 1_000_000).toFixed(1)}M frames`;
  }
  if (count >= 10_000) {
    return `${(count / 1_000).toFixed(1)}K frames`;
  }
  return `${count} frame${count === 1 ? '' : 's'}`;
}

/**
 * Computes approximate playback duration in seconds for a drained audio frame count
 * at the given sample rate (default 48 kHz), returning `null` if invalid.
 *
 * @param {unknown} frames
 * @param {number} [sampleRateHz=48000]
 * @returns {number|null}
 */
export function formatAudioDrainedDurationSec(frames, sampleRateHz = DEFAULT_AUDIO_SAMPLE_RATE_HZ) {
  const count = toNonNegativeInt(frames, null);
  const rate =
    typeof sampleRateHz === 'number' && Number.isFinite(sampleRateHz) && sampleRateHz > 0
      ? sampleRateHz
      : DEFAULT_AUDIO_SAMPLE_RATE_HZ;
  if (count === null) {
    return null;
  }
  return Math.round((count / rate) * 10) / 10;
}

/**
 * Formats host + optional guest audio status matching HUD status lines.
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatAudioStatus(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'audio')) ? safeGet(input, 'audio') : input;
  const outputState = resolveAudioOutputToken(safeGet(source, 'outputState'));
  const framesDrained = toNonNegativeInt(safeGet(source, 'framesDrained'), 0);
  const underruns = toNonNegativeInt(safeGet(source, 'underruns'), 0);
  const overruns = toNonNegativeInt(safeGet(source, 'overruns'), 0);

  const details = [];
  if (framesDrained > 0) {
    details.push(`${framesDrained} drained`);
  }
  if (underruns > 0) {
    details.push(`${underruns} underrun${underruns === 1 ? '' : 's'}`);
  }
  if (overruns > 0) {
    details.push(`${overruns} overrun${overruns === 1 ? '' : 's'}`);
  }
  const baseText =
    details.length > 0 ? `Audio: ${outputState} (${details.join(', ')})` : `Audio: ${outputState}`;
  const hasGuest =
    safeGet(source, 'guestRingAttached') === true ||
    toNonNegativeInt(safeGet(source, 'guestFramesDrained'), 0) > 0 ||
    toNonNegativeInt(safeGet(source, 'guestUnderruns'), 0) > 0 ||
    toUnitIntervalNumber(safeGet(source, 'guestPeakLevel'), 0) > 0;
  if (!hasGuest) {
    return baseText;
  }
  const guestText = formatGuestAudioStatus(source);
  return guestText ? `${baseText} · ${guestText}` : baseText;
}

/**
 * Formats a concise human-readable M4 live audio ring summary including
 * ring attachment, formatted frame count, and approximate 48 kHz duration
 * (e.g. `'Audio ring: attached (12.6M frames, 262.5s @ 48kHz, active)'`).
 *
 * @param {object|null|undefined} input
 * @returns {string}
 */
export function formatAudioRingSummary(input) {
  if (!isPlainObject(input)) {
    return '';
  }
  const source = isPlainObject(safeGet(input, 'audio')) ? safeGet(input, 'audio') : input;
  const attached = safeGet(source, 'guestRingAttached') === true;
  const guestDrained = toNonNegativeInt(safeGet(source, 'guestFramesDrained'), 0);
  const hostDrained = toNonNegativeInt(safeGet(source, 'framesDrained'), 0);
  const drained = guestDrained > 0 ? guestDrained : hostDrained;
  const underruns = Math.max(
    toNonNegativeInt(safeGet(source, 'guestUnderruns'), 0),
    toNonNegativeInt(safeGet(source, 'underruns'), 0)
  );
  const overruns = toNonNegativeInt(safeGet(source, 'overruns'), 0);
  const rawOutputState = safeGet(source, 'outputState');
  const outputState =
    typeof rawOutputState === 'string' && rawOutputState.trim().length > 0
      ? resolveAudioOutputToken(rawOutputState)
      : null;

  if (!attached && drained === 0 && underruns === 0 && overruns === 0) {
    return '';
  }

  const parts = [];
  if (drained > 0) {
    const secs = formatAudioDrainedDurationSec(drained);
    parts.push(
      secs !== null && secs >= 0.1
        ? `${formatAudioFrameCount(drained)} / ${secs.toFixed(1)}s`
        : formatAudioFrameCount(drained)
    );
  }
  if (outputState) {
    parts.push(outputState);
  }
  if (underruns > 0) {
    parts.push(`${underruns} underrun${underruns === 1 ? '' : 's'}`);
  }
  if (overruns > 0) {
    parts.push(`${overruns} overrun${overruns === 1 ? '' : 's'}`);
  }

  const label = attached ? 'ring attached' : 'ring detached';
  return parts.length > 0 ? `Audio: ${label} (${parts.join(', ')})` : `Audio: ${label}`;
}

/**
 * Formats an FPS number for HUD display matching `web/index.html` (`0.0` for 0,
 * one decimal below 10 FPS, rounded integer at or above 10 FPS).
 *
 * @param {unknown} fps
 * @returns {string}
 */
export function formatFpsDisplay(fps) {
  const value = toNonNegativeFiniteNumber(fps, 0);
  return value >= 10 ? Math.round(value).toString() : value.toFixed(1);
}

/**
 * Formats a 1%-low FPS telemetry value for HUD display (e.g. `'1% low: 54 fps'`,
 * `'1% low: 8.5 fps'`). Returns `''` when absent or invalid.
 *
 * @param {unknown} fps
 * @returns {string}
 */
export function formatOnePercentLowFps(fps) {
  const value = toNonNegativeFiniteNumber(fps, null);
  if (value === null) {
    return '';
  }
  return `1% low: ${formatFpsDisplay(value)} fps`;
}

/**
 * Formats a p99 frame time in milliseconds for HUD display (e.g. `'p99: 18.4 ms'`).
 * Returns `''` when absent or invalid.
 *
 * @param {unknown} frameMs
 * @returns {string}
 */
export function formatP99FrameMs(frameMs) {
  const value = toNonNegativeFiniteNumber(frameMs, null);
  if (value === null) {
    return '';
  }
  return `p99: ${value.toFixed(1)} ms`;
}

/**
 * Formats a Bink2 zero-copy texture upload counter for HUD display
 * (e.g. `'Bink2 zero-copy: 120'`). Returns `''` when absent or invalid.
 *
 * @param {unknown} uploads
 * @returns {string}
 */
export function formatZeroCopyUploads(uploads) {
  const value = toNonNegativeInt(uploads, null);
  if (value === null) {
    return '';
  }
  return `Bink2 zero-copy: ${value}`;
}

/**
 * Formats a combined single-line summary of optional frame-pacing & Bink2
 * zero-copy telemetry (`onePercentLowFps`, `p99FrameMs`, `zeroCopyUploads`),
 * cleanly omitting any unset or invalid metrics.
 *
 * @param {object|null|undefined} metrics
 * @returns {string}
 */
export function formatPerfMetricsSummary(metrics) {
  if (!isPlainObject(metrics)) {
    return '';
  }
  const source = isPlainObject(safeGet(metrics, 'gpu')) ? safeGet(metrics, 'gpu') : metrics;
  const parts = [];
  const lowText = formatOnePercentLowFps(pickFirstDefined(source, PERF_ONE_PCT_LOW_KEYS));
  if (lowText) {
    parts.push(lowText);
  }
  const p99Text = formatP99FrameMs(pickFirstDefined(source, PERF_P99_KEYS));
  if (p99Text) {
    parts.push(p99Text);
  }
  const zeroCopyText = formatZeroCopyUploads(pickFirstDefined(source, PERF_ZERO_COPY_KEYS));
  if (zeroCopyText) {
    parts.push(zeroCopyText);
  }
  return parts.join(' · ');
}

/**
 * Formats a defensive snapshot of tracked split-module (`guest_part_*.wasm`) progress.
 *
 * @param {{
 *   sideModuleCount: number,
 *   loadedSideModuleCount: number,
 *   loadedSideModuleNames: string[],
 *   currentSideModule: string|null,
 * }} state
 */
export function formatSideModuleProgressSnapshot(state) {
  const sideModuleCount = state.sideModuleCount;
  const loadedCount =
    sideModuleCount > 0
      ? Math.min(state.loadedSideModuleCount, sideModuleCount)
      : state.loadedSideModuleCount;
  const active = sideModuleCount > 0 || loadedCount > 0;
  const remainingCount = Math.max(0, sideModuleCount - loadedCount);
  const complete = sideModuleCount > 0 && loadedCount >= sideModuleCount;
  const progressPct =
    sideModuleCount > 0
      ? Math.round((loadedCount / sideModuleCount) * 10000) / 100
      : 0;

  let statusText = '';
  if (active) {
    if (complete) {
      statusText = `Side modules: ${loadedCount}/${sideModuleCount} loaded`;
    } else {
      const pctLabel = Number.isInteger(progressPct)
        ? `${progressPct}%`
        : `${progressPct.toFixed(1)}%`;
      statusText = `Side modules: ${loadedCount}/${sideModuleCount} (${pctLabel})`;
    }
  }

  return {
    active,
    sideModuleCount,
    loadedCount,
    remainingCount,
    complete,
    progressPct,
    loadedModules: state.loadedSideModuleNames.slice(),
    currentModule: state.currentSideModule,
    statusText,
  };
}

/**
 * Formats the concise live HUD status text/level when draws or post-present
 * milestones are active, returning `null` when no status update is needed.
 */
export function formatConciseHudStatus({
  gpuTelemetry,
  validation,
  bootMode,
  bootStage,
  lastExternalHudStatus,
}) {
  const g = gpuTelemetry;
  const level = validation.hasErrors
    ? 'error'
    : bootMode === BOOT_MODE.SMOKE
      ? 'warn'
      : 'ok';

  if (g.realPackDrawCount > 0 || g.fallbackDrawCount > 0) {
    const text =
      g.fallbackDrawCount > 0
        ? `Draws: ${g.realPackDrawCount} real, ${g.fallbackDrawCount} fallback`
        : `Draws: ${g.realPackDrawCount} real`;
    return { text, level };
  }
  if (
    bootStage === 'FIRST_PRESENT' ||
    POST_PRESENT_BOOT_MILESTONE_SET.has(bootStage)
  ) {
    const text = `Boot 100%: ${bootStage}`;
    if (lastExternalHudStatus && getBootStageWordRegExp(bootStage).test(lastExternalHudStatus)) {
      return null;
    }
    return { text, level };
  }
  return null;
}

/**
 * Builds the sanitized `extra` payload attached to exported diagnostic crash reports.
 */
export function buildCrashReportExtraPayload({
  telemetrySnap,
  panelState,
  validationErrorCount,
  deduplicatedErrors,
  callerExtra,
}) {
  const panelGpuMem =
    panelState && isPlainObject(panelState.gpuMemoryStats) ? panelState.gpuMemoryStats : null;
  const panelMem =
    panelState && isPlainObject(panelState.memoryStats) ? panelState.memoryStats : null;
  const panelShader =
    panelState && isPlainObject(panelState.shaderStreamingStats)
      ? panelState.shaderStreamingStats
      : null;
  const panelColor =
    panelState && isPlainObject(panelState.swapchainColorStats)
      ? panelState.swapchainColorStats
      : null;
  const panelCompat =
    panelState && isPlainObject(panelState.compatStats) ? panelState.compatStats : null;

  const mem = telemetrySnap.memory;
  const gpu = telemetrySnap.gpu;
  const hudExtra = {
    memory_stats: {
      jsHeapUsedMb: mem.jsHeapUsedMb ?? (panelMem ? panelMem.jsHeapUsedMb : null),
      jsHeapTotalMb: mem.jsHeapTotalMb,
      vramBudgetUtilization: panelMem ? panelMem.vramBudgetUtilization : null,
      liveBufferBytes: mem.liveBufferBytes ?? (panelGpuMem ? panelGpuMem.liveBufferBytes : null),
      liveTextureBytes:
        mem.liveTextureBytes ?? (panelGpuMem ? panelGpuMem.liveTextureBytes : null),
      peakBufferBytes: mem.peakBufferBytes ?? (panelGpuMem ? panelGpuMem.peakBufferBytes : null),
      peakTextureBytes:
        mem.peakTextureBytes ?? (panelGpuMem ? panelGpuMem.peakTextureBytes : null),
      stagingPoolBytes:
        mem.stagingPoolBytes ?? (panelGpuMem ? panelGpuMem.stagingPoolBytes : null),
      totalLiveGpuBytes:
        mem.totalLiveGpuBytes ?? (panelGpuMem ? panelGpuMem.totalLiveGpuBytes : null),
      vramBytes: mem.vramBytes ?? (panelGpuMem ? panelGpuMem.totalLiveGpuBytes : null),
      wasmLinearMemoryBytes:
        mem.wasmLinearMemoryBytes ?? (panelGpuMem ? panelGpuMem.wasmLinearMemoryBytes : null),
    },
    swapchainFormat: gpu.swapchainFormat ?? (panelCompat ? panelCompat.swapchainFormat : null),
    swapchainColorMode:
      gpu.swapchainColorMode ?? (panelColor ? panelColor.swapchainColorMode : null),
    shaderStreaming: {
      rangedShaderReady:
        gpu.rangedShaderReady ?? (panelShader ? panelShader.rangedShaderReady : null),
      rangedShaderFetches:
        gpu.rangedShaderFetches ?? (panelShader ? panelShader.rangedShaderFetches : null),
      rangedShaderErrors:
        gpu.rangedShaderErrors ?? (panelShader ? panelShader.rangedShaderErrors : null),
      asyncShaderPendingCount:
        gpu.asyncShaderPendingCount ??
        (panelShader ? panelShader.asyncShaderPendingCount : null),
      rangedPackActive:
        gpu.rangedPackActive ?? (panelShader ? panelShader.rangedPackActive : null),
    },
    gpuValidationErrors: {
      totalCount: validationErrorCount,
      uniqueCount: deduplicatedErrors.length,
      deduplicated: deduplicatedErrors,
    },
  };

  if (callerExtra !== undefined) {
    const safeCallerExtra = sanitizeForJson(callerExtra);
    return isPlainObject(safeCallerExtra)
      ? { ...hudExtra, ...safeCallerExtra }
      : { ...hudExtra, callerExtra: safeCallerExtra };
  }
  return hudExtra;
}

/**
 * Formats the complete defensive HUD snapshot payload returned by `getSnapshot()`.
 */
export function formatHudSnapshot({
  baseState,
  visible,
  scriptedInputPreset,
  bootStatus,
  telemetry,
  domWriteStats,
  minRenderIntervalMs,
  throttledRenders,
  renderStats,
}) {
  return {
    ...baseState,
    visible,
    scriptedInputPreset,
    gpuAdapter: telemetry.gpu.gpuAdapter,
    blackLoadingMs: telemetry.gpu.blackLoadingMs,
    firstVisibleFrameMs: telemetry.gpu.firstVisibleFrameMs,
    loadingAssets: telemetry.gpu.loadingAssets,
    guestRingAttached: telemetry.audio.guestRingAttached,
    guestFramesDrained: telemetry.audio.guestFramesDrained,
    guestUnderruns: telemetry.audio.guestUnderruns,
    guestPeakLevel: telemetry.audio.guestPeakLevel,
    fps30ComplianceRate: telemetry.frameBudget.fps30ComplianceRate,
    dominantBottleneck: telemetry.frameBudget.dominantBottleneck,
    jsHeapUsedMb: telemetry.memory.jsHeapUsedMb,
    jsHeapTotalMb: telemetry.memory.jsHeapTotalMb,
    mailboxLanes: telemetry.io.mailboxLanes,
    activeMailboxLanes: telemetry.io.activeMailboxLanes,
    peakMailboxLanes: telemetry.io.peakMailboxLanes,
    rangeCacheHitRatePct: telemetry.io.rangeCacheHitRatePct,
    opfsHits: telemetry.opfs.opfsHits,
    opfsMisses: telemetry.opfs.opfsMisses,
    opfsWrites: telemetry.opfs.opfsWrites,
    opfsInvalidations: telemetry.opfs.opfsInvalidations,
    bytesFromOpfs: telemetry.opfs.bytesFromOpfs,
    bytesFromNetwork: telemetry.opfs.bytesFromNetwork,
    opfsHitRatePct: telemetry.opfs.opfsHitRatePct,
    audioRingSummaryText: telemetry.audio.audioRingSummaryText,
    playabilityState: bootStatus.playabilityState,
    bootMilestoneTimings: bootStatus.bootMilestoneTimings,
    diagnosticsSummaryText: telemetry.diagnosticsSummaryText,
    frameBudget: telemetry.frameBudget,
    memory: telemetry.memory,
    io: telemetry.io,
    opfs: telemetry.opfs,
    domWrites: domWriteStats.domWrites,
    domWritesElided: domWriteStats.domWritesElided,
    minRenderIntervalMs,
    throttledRenders,
    renderStats,
    bootStatus,
    telemetry,
  };
}

/**
 * Formats the defensive diagnostics snapshot payload returned by `getDiagnosticsSnapshot()`.
 */
export function formatDiagnosticsSnapshot(snapshot) {
  const { frameBudget, memory, io, opfs, audio } = snapshot.telemetry;
  return {
    ...snapshot,
    fps30ComplianceRate: frameBudget.fps30ComplianceRate,
    dominantBottleneck: frameBudget.dominantBottleneck,
    frameBudgetStatusText: frameBudget.statusText,
    jsHeapUsedMb: memory.jsHeapUsedMb,
    jsHeapTotalMb: memory.jsHeapTotalMb,
    memoryStatusText: memory.statusText,
    mailboxLanes: io.mailboxLanes,
    activeMailboxLanes: io.activeMailboxLanes,
    peakMailboxLanes: io.peakMailboxLanes,
    rangeCacheHitRatePct: io.rangeCacheHitRatePct,
    ioMailboxStatusText: io.statusText,
    opfsHits: opfs.opfsHits,
    opfsMisses: opfs.opfsMisses,
    opfsWrites: opfs.opfsWrites,
    opfsInvalidations: opfs.opfsInvalidations,
    bytesFromOpfs: opfs.bytesFromOpfs,
    bytesFromNetwork: opfs.bytesFromNetwork,
    opfsHitRatePct: opfs.opfsHitRatePct,
    opfsWarmBootStatusText: opfs.statusText,
    audioRingSummaryText: audio.audioRingSummaryText,
    diagnosticsSummaryText: snapshot.telemetry.diagnosticsSummaryText,
    frameBudget: { ...frameBudget },
    memory: { ...memory },
    io: { ...io },
    opfs: { ...opfs },
  };
}
