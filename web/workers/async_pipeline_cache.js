// W102 / W138 / W168 / W203 / W263 / W305: priority-scheduled, bounded-concurrency async GPU pipeline compilation.
//
// A burst of ~200 createRenderPipeline() calls on one frame blocks the GPU process long enough to
// trip a Windows WDDM TDR and lose the Dawn instance. AsyncPipelineCache routes every compile
// through create{Render,Compute}PipelineAsync with at most `maxConcurrentCompiles` (default 4,
// bounded integers clamped to [1, 16]; 0 = legacy unlimited opt-out, dynamically adjustable via
// setMaxConcurrentCompiles) compilations in flight, prioritizing Start Screen / UI / Main Menu
// shaders via explicit priority tiers (CRITICAL = 0, HIGH = 1, NORMAL = 2, BACKGROUND = 3) in
// prewarm() and compile*() calls (alongside legacy numeric/lane priorities, FIFO within equal
// priority), coalesces concurrent identical pipelines by `id` or canonical key
// (`(kind, dedupeKey/canonicalKey)` or opt-in descriptor canonicalization, promoting queued jobs
// when a higher-priority caller arrives or via promote()/promoteTier()), retries once with a
// `fallbackDescriptor` (e.g. layout: 'auto') when the primary descriptor rejects (unless
// device-lost), tracks compile latency percentiles (`p50CompileMs`, `p95CompileMs`) in a bounded
// ring alongside `queuedByPriority`, `activeCompiles`, `peakActiveCompiles`, `compileStallCount`,
// `avgCompileMs`, `coalescedCompiles`, and `compileErrors` via getTelemetry(), getStats(), and
// resetStats(), and drops results that resolve after reset(newDevice) (device loss) instead of
// writing them into the new device.
//
// Zero external dependencies; UMD export for classic Web Workers loaded through importScripts
// (globalThis.PlayGta6AsyncPipelineCache) and Node.js (module.exports), like render_state_packets.js.
// compile*() never rejects: it resolves { id, status: 'ready'|'failed'|'stale'|'deleted', ... }.
(function (globalScope) {
  'use strict';

let oomRetryMod = (globalScope && globalScope.PlayGta6AsyncPipelineOomRetry) || null;
let watchdogMod = (globalScope && globalScope.PlayGta6AsyncPipelineWatchdog) || null;
let swapchainPriority = (globalScope && globalScope.PlayGta6SwapchainCompilePriority) || null;
if (typeof importScripts === 'function') {
  if (!oomRetryMod) { try { importScripts('./async_pipeline_oom_retry.js'); oomRetryMod = globalScope.PlayGta6AsyncPipelineOomRetry || null; } catch {} }
  if (!watchdogMod) { try { importScripts('./async_pipeline_watchdog.js'); watchdogMod = globalScope.PlayGta6AsyncPipelineWatchdog || null; } catch {} }
  if (!swapchainPriority) { try { importScripts('./swapchain_compile_priority.js'); swapchainPriority = globalScope.PlayGta6SwapchainCompilePriority || null; } catch {} }
}
if (typeof require === 'function' && typeof module !== 'undefined' && module.exports) {
  if (!oomRetryMod) { try { oomRetryMod = require('./async_pipeline_oom_retry.js'); } catch {} }
  if (!watchdogMod) { try { watchdogMod = require('./async_pipeline_watchdog.js'); } catch {} }
  if (!swapchainPriority) { try { swapchainPriority = require('./swapchain_compile_priority.js'); } catch {} }
}
const FALLBACK_OOM_RE = /\bE_OUTOFMEMORY\b|0x8007000e|\bout\s+of\s+(?:video\s+|gpu\s+)?memory\b|\bGPUOutOfMemoryError\b/i;
function isOutOfMemoryError(err) {
  if (oomRetryMod && typeof oomRetryMod.isOutOfMemoryError === 'function') return oomRetryMod.isOutOfMemoryError(err);
  if (!err) return false;
  if (typeof err === 'string') return FALLBACK_OOM_RE.test(err);
  return err.name === 'GPUOutOfMemoryError' || (typeof err.message === 'string' && FALLBACK_OOM_RE.test(err.message));
}

const DEFAULT_MAX_CONCURRENT_PIPELINES = 4;
const MIN_CONCURRENT_COMPILES = 1;
const MAX_CONCURRENT_COMPILES = 16;
const DEFAULT_COMPILE_STALL_THRESHOLD_MS = 16;
const DEFAULT_COMPILE_LATENCY_RING_SIZE = 128;
const DEFAULT_MAX_QUARANTINED_PIPELINES = 512;
const DEFAULT_MAX_COMPLETED_DEDUPE_ENTRIES = 4096;
const DEFAULT_MAX_CACHED_PIPELINES = 4096;
const DEFAULT_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE = 4;
const DEFAULT_COMPUTE_STARVATION_MS = 500;
const DEFAULT_MEGA_SHADER_WGSL_BYTES = 512 * 1024;
const DEFAULT_MEGA_COMPUTE_WGSL_BYTES = 256 * 1024;
// #2419: non-mega DEMAND picks allowed ahead of a waiting drawn mega-shader before it gets its turn.
const DEFAULT_MAX_CRITICAL_MEGA_BYPASSES = 16;
const IGNORE_TOP_LEVEL_LABEL_OPTS = Object.freeze({ ignoreTopLevelLabel: true });

const PIPELINE_FAILURE_REASON = Object.freeze({
  VALIDATION: 'validation', WGSL_COMPILE: 'wgsl_compile', LAYOUT_MISMATCH: 'layout_mismatch',
  UNSUPPORTED_FEATURE: 'unsupported_feature', DEVICE_LOST: 'device_lost',
  OUT_OF_MEMORY: 'out_of_memory', NULL_PIPELINE: 'null_pipeline', OTHER: 'other',
});
const FAILURE_REASON_BUCKETS = Object.freeze(Object.values(PIPELINE_FAILURE_REASON));

const PIPELINE_KIND = Object.freeze({ RENDER: 'render', COMPUTE: 'compute' });

const DEFAULT_PIPELINE_PRIORITY = Object.freeze({
  render: 10,
  compute: 0,
});

// W305: Priority tiers for 30 FPS Main Menu & 3D scene transition PSO scheduling
// (lower tier number = higher urgency: CRITICAL UI compiles ahead of BACKGROUND world shaders).
const PIPELINE_PRIORITY_TIER = Object.freeze({
  CRITICAL: 0,
  HIGH: 1,
  NORMAL: 2,
  BACKGROUND: 3,
});

const PIPELINE_PRIORITY_LANE = Object.freeze({
  BACKGROUND: -10,
  PREWARM: -10,
  WARMUP: -10,
  SPECULATIVE: -10,
  LOW: 0,
  COMPUTE: 0,
  NORMAL: 10,
  RENDER: 10,
  HIGH: 20,
  DEMAND: 100,
  URGENT: 100,
  CRITICAL: 100,
});

const TIER_TO_PRIORITY_SCORE = Object.freeze({
  [PIPELINE_PRIORITY_TIER.CRITICAL]: PIPELINE_PRIORITY_LANE.CRITICAL,
  [PIPELINE_PRIORITY_TIER.HIGH]: PIPELINE_PRIORITY_LANE.HIGH,
  [PIPELINE_PRIORITY_TIER.NORMAL]: PIPELINE_PRIORITY_LANE.NORMAL,
  [PIPELINE_PRIORITY_TIER.BACKGROUND]: PIPELINE_PRIORITY_LANE.BACKGROUND,
});

const PIPELINE_STATUS = Object.freeze({
  PENDING: 'pending',
  READY: 'ready',
  FAILED: 'failed',
  // The entry was dropped by reset(newDevice) before its compilation finished.
  STALE: 'stale',
  // The entry was removed with delete(id) before its compilation finished.
  DELETED: 'deleted',
});

const DEVICE_METHODS = Object.freeze({
  render: Object.freeze({ async: 'createRenderPipelineAsync', sync: 'createRenderPipeline' }),
  compute: Object.freeze({ async: 'createComputePipelineAsync', sync: 'createComputePipeline' }),
});

/**
 * @param {unknown} value
 * @returns {number}
 */
function normalizeMaxConcurrent(value) {
  const n = Number(value);
  if (Number.isInteger(n) && n >= MIN_CONCURRENT_COMPILES) {
    return Math.min(MAX_CONCURRENT_COMPILES, n);
  }
  return DEFAULT_MAX_CONCURRENT_PIPELINES;
}

/**
 * Normalize `maxConcurrentCompiles`: positive integers are clamped to [1, 16] so sudden shader
 * bursts never saturate Chrome Tint / D3D12 compiler threads and stall 30 FPS presentation;
 * explicit 0 preserves the legacy unlimited opt-out; invalid values fall back to default 4.
 * @param {unknown} value
 * @returns {number}
 */
function normalizeMaxConcurrentCompiles(value) {
  if (value === 0) return 0;
  const n = Number(value);
  if (Number.isInteger(n) && n >= MIN_CONCURRENT_COMPILES) {
    return Math.min(MAX_CONCURRENT_COMPILES, n);
  }
  return DEFAULT_MAX_CONCURRENT_PIPELINES;
}

/**
 * @param {unknown} value
 * @returns {number}
 */
function normalizeStallThresholdMs(value) {
  if (value === 0) return 0;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : DEFAULT_COMPILE_STALL_THRESHOLD_MS;
}

/**
 * @param {unknown} value
 * @returns {number}
 */
function normalizeLatencyRingSize(value) {
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_COMPILE_LATENCY_RING_SIZE;
}

/**
 * Deterministic nearest-rank percentile over a sorted ascending numeric array.
 * @param {Float64Array | number[]} sorted
 * @param {number} count
 * @param {number} fraction
 * @returns {number}
 */
function percentileFromSorted(sorted, count, fraction) {
  if (count <= 0) return 0;
  const idx = Math.min(count - 1, Math.max(0, Math.ceil(fraction * count) - 1));
  return sorted[idx];
}

const _opaqueObjectIds = new WeakMap();
let _nextOpaqueObjectId = 1;

const SMALL_INT_STRINGS = new Array(257);
for (let i = 0; i <= 256; i += 1) {
  SMALL_INT_STRINGS[i] = String(i);
}

const HEX_BYTE_STRINGS = new Array(256);
for (let i = 0; i < 256; i += 1) {
  HEX_BYTE_STRINGS[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
}

const _canonKeyPool = [];
const MAX_CANON_KEY_POOL_DEPTH = 16;
const _canonSeenScratch = new Set();
let _canonSeenBusy = false;
const _canonSinkScratch = { buf: '' };
let _canonSinkBusy = false;

function acquireCanonKeysArray() {
  return _canonKeyPool.length > 0 ? _canonKeyPool.pop() : [];
}

function releaseCanonKeysArray(arr) {
  arr.length = 0;
  if (_canonKeyPool.length < MAX_CANON_KEY_POOL_DEPTH) {
    _canonKeyPool.push(arr);
  }
}

function formatSmallInt(n) {
  if (n >= 0 && n <= 256 && (n | 0) === n) {
    return SMALL_INT_STRINGS[n];
  }
  return String(n);
}

function getOpaqueObjectId(obj) {
  let id = _opaqueObjectIds.get(obj);
  if (id === undefined) {
    id = _nextOpaqueObjectId;
    _nextOpaqueObjectId += 1;
    _opaqueObjectIds.set(obj, id);
  }
  return id;
}

function isPlainObject(value) {
  if (value === null || typeof value !== 'object') return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function writeCanonicalNode(node, depth, ignoreTopLevelLabel, seen, sink) {
  if (node === null) {
    sink.buf += 'null';
    return;
  }
  const type = typeof node;
  if (type === 'undefined') {
    sink.buf += 'undefined';
    return;
  }
  if (type === 'string') {
    sink.buf += 's';
    sink.buf += formatSmallInt(node.length);
    sink.buf += ':';
    sink.buf += node;
    return;
  }
  if (type === 'number') {
    if (Number.isFinite(node)) {
      sink.buf += 'n:';
      sink.buf += Object.is(node, -0) ? '0' : formatSmallInt(node);
    } else {
      sink.buf += 'nf:';
      sink.buf += String(node);
    }
    return;
  }
  if (type === 'boolean') {
    sink.buf += node ? 'b:1' : 'b:0';
    return;
  }
  if (type === 'bigint') {
    sink.buf += 'bi:';
    sink.buf += node.toString();
    return;
  }
  if (type === 'function' || type === 'symbol') {
    sink.buf += '@ref#';
    sink.buf += formatSmallInt(getOpaqueObjectId(node));
    return;
  }

  if (seen.has(node)) {
    sink.buf += '@cycle#';
    sink.buf += formatSmallInt(getOpaqueObjectId(node));
    return;
  }
  seen.add(node);
  try {
    if (Array.isArray(node)) {
      sink.buf += '[';
      sink.buf += formatSmallInt(node.length);
      sink.buf += ':';
      for (let i = 0; i < node.length; i += 1) {
        if (i > 0) sink.buf += ',';
        writeCanonicalNode(node[i], depth + 1, ignoreTopLevelLabel, seen, sink);
      }
      sink.buf += ']';
      return;
    }
    if (ArrayBuffer.isView(node)) {
      const bytes = new Uint8Array(node.buffer, node.byteOffset, node.byteLength);
      const tag = node.constructor ? node.constructor.name : 'View';
      sink.buf += '@';
      sink.buf += tag;
      sink.buf += ':';
      sink.buf += formatSmallInt(bytes.length);
      sink.buf += ':';
      for (let i = 0; i < bytes.length; i += 1) {
        sink.buf += HEX_BYTE_STRINGS[bytes[i]];
      }
      return;
    }
    if (node instanceof ArrayBuffer) {
      const bytes = new Uint8Array(node);
      sink.buf += '@ArrayBuffer:';
      sink.buf += formatSmallInt(bytes.length);
      sink.buf += ':';
      for (let i = 0; i < bytes.length; i += 1) {
        sink.buf += HEX_BYTE_STRINGS[bytes[i]];
      }
      return;
    }
    if (!isPlainObject(node)) {
      sink.buf += '@obj#';
      sink.buf += formatSmallInt(getOpaqueObjectId(node));
      return;
    }
    const keys = acquireCanonKeysArray();
    try {
      for (const k in node) {
        if (!Object.prototype.hasOwnProperty.call(node, k)) continue;
        if (depth === 0 && ignoreTopLevelLabel && k === 'label') continue;
        if (node[k] === undefined) continue;
        keys.push(k);
      }
      if (keys.length > 1) {
        keys.sort();
      }
      sink.buf += '{';
      sink.buf += formatSmallInt(keys.length);
      sink.buf += ':';
      for (let i = 0; i < keys.length; i += 1) {
        if (i > 0) sink.buf += ',';
        const k = keys[i];
        sink.buf += formatSmallInt(k.length);
        sink.buf += ':';
        sink.buf += k;
        sink.buf += '=';
        writeCanonicalNode(node[k], depth + 1, ignoreTopLevelLabel, seen, sink);
      }
      sink.buf += '}';
    } finally {
      releaseCanonKeysArray(keys);
    }
  } finally {
    seen.delete(node);
  }
}

/**
 * Deterministically serialize a pipeline key or descriptor into a stable, 100% injective canonical
 * string with zero `JSON.stringify` and zero `Object.keys` allocations.
 * Preserves non-empty strings verbatim for O(1) hot-path overhead, sorts plain object keys via
 * pooled scratch arrays, and assigns stable WeakMap identities to opaque objects (e.g.
 * GPUShaderModule / GPUPipelineLayout).
 *
 * @param {unknown} value
 * @param {{ ignoreTopLevelLabel?: boolean }} [options]
 * @returns {string | null}
 */
function canonicalizePipelineKey(value, options = null) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'string') return value !== '' ? value : null;
  if (typeof value === 'number') return Number.isFinite(value) ? formatSmallInt(value) : null;
  if (typeof value === 'bigint' || typeof value === 'boolean') return String(value);

  const ignoreTopLevelLabel = !!(options && options.ignoreTopLevelLabel);
  const reuseSeen = !_canonSeenBusy;
  const reuseSink = !_canonSinkBusy;
  const seen = reuseSeen ? _canonSeenScratch : new Set();
  const sink = reuseSink ? _canonSinkScratch : { buf: '' };
  if (reuseSeen) {
    _canonSeenBusy = true;
    seen.clear();
  }
  if (reuseSink) {
    _canonSinkBusy = true;
    sink.buf = '';
  }
  try {
    writeCanonicalNode(value, 0, ignoreTopLevelLabel, seen, sink);
    const result = sink.buf;
    return result !== '' ? result : null;
  } finally {
    if (reuseSink) {
      sink.buf = '';
      _canonSinkBusy = false;
    }
    if (reuseSeen) {
      seen.clear();
      _canonSeenBusy = false;
    }
  }
}

/**
 * Heuristic check for WebGPU device-loss / destroyed errors so failed in-flight jobs on a
 * lost device skip pointless fallbackDescriptor retries and clean up immediately.
 * @param {unknown} err
 * @returns {boolean}
 */
function isDeviceLostError(err) {
  if (!err) return false;
  if (typeof err === 'object') {
    if (err.reason === 'destroyed' || err.reason === 'unknown') return true;
    if (err.name === 'GPUDeviceLostError') return true;
    if (err.cause && err.cause !== err && isDeviceLostError(err.cause)) return true;
  }
  const msg = typeof err === 'string'
    ? err
    : (err && typeof err.message === 'string' ? err.message : '');
  return /\b(?:gpu\s*)?device\s+(was\s+)?(lost|destroyed)\b|\bgpu\s*device\s*lost\b|\bvalid\s+external\s+instance\s+reference\s+no\s+longer\s+exists\b/i.test(msg);
}

/**
 * Normalize bounded quarantine capacity (0 disables quarantine; invalid values default to 512).
 * @param {unknown} value
 * @returns {number}
 */
function normalizeMaxQuarantined(value) {
  if (value === 0) return 0;
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_MAX_QUARANTINED_PIPELINES;
}

/**
 * Normalize bounded completed-dedupe LRU capacity (0 disables post-completion dedupe caching
 * while still coalescing concurrent in-flight/queued compiles; invalid values default to 4096).
 * @param {unknown} value
 * @returns {number}
 */
function normalizeMaxCompletedDedupeEntries(value) {
  if (value === 0) return 0;
  if (value === Infinity) return Infinity;
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_MAX_COMPLETED_DEDUPE_ENTRIES;
}

/**
 * Normalize bounded compiled-pipeline LRU capacity (`0` or `Infinity` opts out of LRU eviction;
 * positive integers cap ready compiled render+compute entries; invalid values default to 2048).
 * @param {unknown} value
 * @returns {number}
 */
function normalizeMaxCachedPipelines(value) {
  if (value === 0 || value === Infinity) return Infinity;
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_MAX_CACHED_PIPELINES;
}

function createEmptyReasonCounts() {
  return {
    validation: 0, wgsl_compile: 0, layout_mismatch: 0, unsupported_feature: 0,
    device_lost: 0, out_of_memory: 0, null_pipeline: 0, other: 0,
  };
}

function classifyCompileFailureReason(err) {
  if (isDeviceLostError(err)) return PIPELINE_FAILURE_REASON.DEVICE_LOST;
  if (isOutOfMemoryError(err)) return PIPELINE_FAILURE_REASON.OUT_OF_MEMORY;
  const msg = typeof err === 'string'
    ? err
    : (err && typeof err.message === 'string' ? err.message : '');
  const name = err && typeof err === 'object' && typeof err.name === 'string' ? err.name : '';

  if (/\bno\s+gpu\s+device\b|\bdevice\s+unavailable\b|\bdevice\s+lost\b/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.DEVICE_LOST;
  }
  if (/\b(?:returned|resolved)\s+(?:no|null|empty|undefined)\s+pipeline\b|\b(?:null|empty)\s+pipeline\b/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.NULL_PIPELINE;
  }
  if (/\blayout\b|\bbind\s*group\b|\bbinding\s+mismatch\b|\bpipeline\s*layout\b|\b@group\s*\(/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.LAYOUT_MISMATCH;
  }
  if (/\bunsupported\b|\bnot\s+supported\b|\bfeature\b|\blimit\b|\bexceeds\s+max\b|\bextension\b|\bstorage\s+texture\s+format\b/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.UNSUPPORTED_FEATURE;
  }
  if (/\bwgsl\b|\btint\b|\bshader\b|\bentry\s*point\b|\bsyntax\b|\bparse\b|\bspir-?v\b|\bnaga\b/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.WGSL_COMPILE;
  }
  if (name === 'GPUValidationError' || /\bvalidation\b|\binvalid\b|\bformat\s+mismatch\b|\btype\s+mismatch\b/i.test(msg)) {
    return PIPELINE_FAILURE_REASON.VALIDATION;
  }
  return PIPELINE_FAILURE_REASON.OTHER;
}

/**
 * @param {unknown} value
 * @returns {boolean}
 */
function hasFinitePriority(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

/**
 * Parse a numeric priority or named priority lane (e.g. 'urgent', 'high', 'normal', 'low', 'background', 'prewarm').
 * @param {unknown} value
 * @returns {number | null}
 */
function parsePriorityValue(value) {
  if (hasFinitePriority(value)) return value;
  if (typeof value === 'string') {
    const key = value.trim().toUpperCase();
    if (key && Object.prototype.hasOwnProperty.call(PIPELINE_PRIORITY_LANE, key)) {
      return PIPELINE_PRIORITY_LANE[key];
    }
  }
  return null;
}

/**
 * @param {'render' | 'compute'} kind
 * @param {unknown} priority
 * @param {boolean} prioritizeGraphics
 * @param {unknown} [lane]
 * @returns {number}
 */
function resolvePipelinePriority(kind, priority, prioritizeGraphics, lane) {
  const parsedPriority = parsePriorityValue(priority);
  if (parsedPriority !== null) return parsedPriority;
  const parsedLane = parsePriorityValue(lane);
  if (parsedLane !== null) return parsedLane;
  if (!prioritizeGraphics) return 0;
  return kind === PIPELINE_KIND.RENDER
    ? DEFAULT_PIPELINE_PRIORITY.render
    : DEFAULT_PIPELINE_PRIORITY.compute;
}

/**
 * W305: Parse a priority tier (`CRITICAL = 0`, `HIGH = 1`, `NORMAL = 2`, `BACKGROUND = 3`),
 * a named tier/lane string ('critical', 'high', 'normal', 'background', ...), or `{ tier / priorityTier }`
 * into its internal scheduling score (higher score dispatches earlier).
 * @param {unknown} value
 * @returns {number | null}
 */
function parsePriorityTier(value) {
  if (typeof value === 'number' && Number.isInteger(value)) {
    if (Object.prototype.hasOwnProperty.call(TIER_TO_PRIORITY_SCORE, value)) {
      return TIER_TO_PRIORITY_SCORE[value];
    }
    return null;
  }
  if (typeof value === 'string') {
    const key = value.trim().toUpperCase();
    if (key && Object.prototype.hasOwnProperty.call(PIPELINE_PRIORITY_TIER, key)) {
      return TIER_TO_PRIORITY_SCORE[PIPELINE_PRIORITY_TIER[key]];
    }
    if (key && Object.prototype.hasOwnProperty.call(PIPELINE_PRIORITY_LANE, key)) {
      return PIPELINE_PRIORITY_LANE[key];
    }
    return null;
  }
  if (value && typeof value === 'object') {
    if (value.priorityTier !== undefined) return parsePriorityTier(value.priorityTier);
    if (value.tier !== undefined) return parsePriorityTier(value.tier);
  }
  return null;
}

/**
 * @param {number} priority
 * @returns {'urgent' | 'high' | 'normal' | 'low' | 'background'}
 */
function classifyPriorityLane(priority) {
  if (priority >= PIPELINE_PRIORITY_LANE.URGENT) return 'urgent';
  if (priority >= PIPELINE_PRIORITY_LANE.HIGH) return 'high';
  if (priority >= PIPELINE_PRIORITY_LANE.NORMAL) return 'normal';
  if (priority >= PIPELINE_PRIORITY_LANE.LOW) return 'low';
  return 'background';
}

/**
 * W305: Map an internal scheduling score to one of the 4 priority tier telemetry buckets.
 * @param {number} priority
 * @returns {'critical' | 'high' | 'normal' | 'background'}
 */
function classifyPriorityTier(priority) {
  if (priority >= PIPELINE_PRIORITY_LANE.CRITICAL) return 'critical';
  if (priority >= PIPELINE_PRIORITY_LANE.HIGH) return 'high';
  if (priority >= PIPELINE_PRIORITY_LANE.LOW) return 'normal';
  return 'background';
}

/**
 * @param {'render' | 'compute'} kind
 * @param {string | null} dedupeKey
 * @returns {string | null}
 */
function makeDedupeMapKey(kind, dedupeKey) {
  return dedupeKey !== null ? `${kind}\0${dedupeKey}` : null;
}

function defaultNow() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
}

/**
 * @param {unknown} err
 * @returns {Error}
 */
/**
 * #2419: names the shaders of a pipeline descriptor for compile-stall logs, as
 * `vs=<hash>:<wgslBytes>,fs=...` from the `__pg6Shader` tag the worker puts on pack shader modules
 * ('?' when untagged), plus their total WGSL size.
 */
function describeDescriptorShaders(descriptor) {
  if (!descriptor || typeof descriptor !== 'object') return { shaders: null, wgslBytes: null };
  const parts = [];
  let wgslBytes = 0;
  let known = false;
  for (const [stage, key] of [['vs', 'vertex'], ['fs', 'fragment'], ['cs', 'compute']]) {
    const mod = descriptor[key] && descriptor[key].module;
    if (!mod) continue;
    const tag = mod.__pg6Shader;
    const bytes = tag && Number.isFinite(tag.bytes) ? tag.bytes : null;
    if (bytes !== null) {
      wgslBytes += bytes;
      known = true;
    }
    parts.push(`${stage}=${(tag && tag.hash) || '?'}:${bytes !== null ? bytes : '?'}`);
  }
  return { shaders: parts.length ? parts.join(',') : null, wgslBytes: known ? wgslBytes : null };
}

/** #2419 compileNowSync: whether every stage of `descriptor` still has its shader module attached. */
function descriptorModulesAttached(descriptor) {
  if (!descriptor || typeof descriptor !== 'object') return false;
  if (descriptor.compute) return Boolean(descriptor.compute.module);
  if (!descriptor.vertex || !descriptor.vertex.module) return false;
  return !descriptor.fragment || Boolean(descriptor.fragment.module);
}

const NOW_STARTED = Object.freeze({ status: 'started' });
const NOW_UNAVAILABLE = Object.freeze({ status: 'unavailable' });

function toError(err) {
  if (err instanceof Error) return err;
  if (err && typeof err === 'object' && typeof err.message === 'string') {
    const wrapped = new Error(err.message);
    wrapped.cause = err;
    return wrapped;
  }
  return new Error(String(err));
}

function createEmptyLaneCounts() { return { urgent: 0, high: 0, normal: 0, low: 0, background: 0 }; }
function createEmptyTierCounts() { return { critical: 0, high: 0, normal: 0, background: 0 }; }

const _demandProbe = { kind: 'render', wgslBytes: null, isSwapchainTarget: false, priority: null };
function jobHasHigherPriority(a, b) {
  // compile_demand_priority.js (#2419, ?compilePriority=demand): per-frame demand ranks order DEMAND jobs.
  if (a.demandRank !== b.demandRank && a.demandRank !== undefined && b.demandRank !== undefined) return a.demandRank > b.demandRank;
  return swapchainPriority ? swapchainPriority.jobHasHigherPriority(a, b) : (a.priority > b.priority || (a.priority === b.priority && a.seq < b.seq));
}

function getModuleWgslBytes(mod) {
  if (!mod || typeof mod !== 'object') return -1;
  const tag = mod.__pg6Shader;
  if (tag && typeof tag.bytes === 'number' && Number.isFinite(tag.bytes) && tag.bytes >= 0) {
    return Math.floor(tag.bytes);
  }
  if (typeof mod.wgslBytes === 'number' && Number.isFinite(mod.wgslBytes) && mod.wgslBytes >= 0) {
    return Math.floor(mod.wgslBytes);
  }
  if (typeof mod.code === 'string' && mod.code.length > 0) {
    return mod.code.length;
  }
  return -1;
}

/**
 * Zero-alloc WGSL byte size estimate for mega-shader scheduling at enqueue time.
 * Reads explicit `options.wgslBytes`, `descriptor.wgslBytes`, or stage module `__pg6Shader.bytes`.
 */
function estimateDescriptorWgslBytes(descriptor, opts, fb) {
  if (opts && typeof opts.wgslBytes === 'number' && Number.isFinite(opts.wgslBytes) && opts.wgslBytes > 0) {
    return Math.floor(opts.wgslBytes);
  }
  if (fb && typeof fb.wgslBytes === 'number' && Number.isFinite(fb.wgslBytes) && fb.wgslBytes > 0) {
    return Math.floor(fb.wgslBytes);
  }
  if (!descriptor || typeof descriptor !== 'object') return null;
  if (typeof descriptor.wgslBytes === 'number' && Number.isFinite(descriptor.wgslBytes) && descriptor.wgslBytes > 0) {
    return Math.floor(descriptor.wgslBytes);
  }
  let total = 0;
  let known = false;
  const vsBytes = descriptor.vertex ? getModuleWgslBytes(descriptor.vertex.module) : -1;
  if (vsBytes >= 0) {
    total += vsBytes;
    known = true;
  }
  const fsBytes = descriptor.fragment ? getModuleWgslBytes(descriptor.fragment.module) : -1;
  if (fsBytes >= 0) {
    total += fsBytes;
    known = true;
  }
  const csBytes = descriptor.compute ? getModuleWgslBytes(descriptor.compute.module) : -1;
  if (csBytes >= 0) {
    total += csBytes;
    known = true;
  }
  return known ? total : null;
}

function normalizeMegaShaderWgslBytes(value) {
  if (value === 0 || value === Infinity) return Infinity;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : DEFAULT_MEGA_SHADER_WGSL_BYTES;
}
function normalizeMegaComputeWgslBytes(value, generalLimit) {
  if (value === 0 || value === Infinity) return Infinity;
  const n = Number(value);
  if (Number.isFinite(n) && n > 0) return Math.floor(n);
  return generalLimit === Infinity ? Infinity : Math.min(generalLimit, DEFAULT_MEGA_COMPUTE_WGSL_BYTES);
}
function isMegaComputeJob(job) {
  return job !== null && job.kind === PIPELINE_KIND.COMPUTE && job.isMegaShader === true;
}

function isCriticalMegaJob(job) {
  return (
    job.isMegaShader === true &&
    (job.drawn === true || job.priority >= PIPELINE_PRIORITY_LANE.CRITICAL)
  );
}

function isDemandJob(job) {
  return job.drawn === true || job.priority >= PIPELINE_PRIORITY_LANE.HIGH;
}

function normalizeMaxSpeculativeConcurrent(value) {
  if (value === undefined || value === null || value === 0 || value === Infinity) {
    return Infinity;
  }
  const n = Number(value);
  if (Number.isInteger(n) && n >= MIN_CONCURRENT_COMPILES) {
    return Math.min(MAX_CONCURRENT_COMPILES, n);
  }
  return Infinity;
}

function normalizePacingMs(value, fallback) {
  if (value === undefined || value === null) return fallback;
  const n = Number(value);
  if (Number.isFinite(n) && n >= 0) return Math.floor(n);
  return fallback;
}

function isFairComputeJob(job) {
  return (
    !job.isMegaShader &&
    job.kind === PIPELINE_KIND.COMPUTE &&
    job.priority >= DEFAULT_PIPELINE_PRIORITY.compute
  );
}

function isDemandFairComputeJob(job) {
  return isFairComputeJob(job) && isDemandJob(job);
}

function isFairRenderJob(job) {
  return (
    !job.isMegaShader &&
    job.kind === PIPELINE_KIND.RENDER &&
    job.priority >= DEFAULT_PIPELINE_PRIORITY.compute
  );
}

function isDemandFairRenderJob(job) {
  return isFairRenderJob(job) && isDemandJob(job);
}

function isDemandNonMegaJob(job) {
  return !job.isMegaShader && isDemandJob(job);
}

const DEFAULT_MAX_CONSECUTIVE_COMPUTES_BEFORE_RENDER = 2;

function normalizeFairRenderQuota(value) {
  if (value === 0) return 0;
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE;
}

function normalizeFairComputeQuota(value) {
  if (value === 0) return 0;
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : DEFAULT_MAX_CONSECUTIVE_COMPUTES_BEFORE_RENDER;
}

function normalizeComputeStarvationMs(value) {
  if (value === 0) return 0;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : DEFAULT_COMPUTE_STARVATION_MS;
}

class AsyncPipelineCache {
  /**
   * @param {{
   *   device?: GPUDevice | null,
   *   maxConcurrent?: number,
   *   maxConcurrentCompiles?: number,
   *   prioritizeGraphics?: boolean,
   *   maxConsecutiveRendersBeforeCompute?: number,
   *   computeStarvationMs?: number,
   *   coalesceByDescriptor?: boolean,
   *   stallThresholdMs?: number,
   *   compileLatencyRingSize?: number,
   *   latencySampleCapacity?: number,
   *   nowFn?: (() => number) | null,
   *   onReady?: ((id: unknown, pipeline: object, meta: object) => void) | null,
   *   onError?: ((id: unknown, err: Error, meta: object) => void) | null,
   *   onStall?: ((detail: object) => void) | null,
   *   logger?: { warn?: Function, debug?: Function } | null,
   * }} [options]
   */
  constructor({
    device = null,
    maxConcurrent,
    maxConcurrentCompiles,
    prioritizeGraphics = true,
    maxConsecutiveRendersBeforeCompute,
    maxConsecutiveComputesBeforeRender,
    computeStarvationMs,
    megaShaderWgslBytes,
    megaComputeWgslBytes,
    hasPendingGraphicsWork = null,
    maxSpeculativeConcurrent,
    interCompileYieldMs,
    slowCompileYieldMs,
    slowCompileThresholdMs,
    shouldDeferStart = null,
    lazyPsoPolicy = null,
    pipelineBudget = null,
    demandPriority = null,
    slotPolicy = null,
    deferStartRetryMs,
    maxDeferStartMs,
    setTimeoutFn = null,
    clearTimeoutFn = null,
    coalesceByDescriptor = false,
    stallThresholdMs = DEFAULT_COMPILE_STALL_THRESHOLD_MS,
    compileLatencyRingSize,
    latencySampleCapacity,
    quarantineFailed,
    quarantineFailedKeys,
    maxQuarantined,
    maxQuarantinedKeys,
    maxOomRetries,
    oomRetryDelayMs,
    maxOomRetryDelayMs, failRetry, failRetryDelayMs,
    megaHoldTimeoutMs,
    maxDedupeEntries,
    maxCompletedDedupeEntries,
    maxCachedPipelines,
    maxEntries,
    maxPipelines,
    nowFn = null,
    onReady = null,
    onError = null,
    onStall = null,
    logger = null,
  } = {}) {
    this.device = device;
    const hasMaxConcurrent = maxConcurrent !== undefined;
    const hasMaxConcurrentCompiles = maxConcurrentCompiles !== undefined;
    if (hasMaxConcurrentCompiles) {
      this.maxConcurrentCompiles = normalizeMaxConcurrentCompiles(maxConcurrentCompiles);
      if (hasMaxConcurrent) {
        const legacyMax = normalizeMaxConcurrent(maxConcurrent);
        this.maxConcurrent = this.maxConcurrentCompiles > 0
          ? Math.min(legacyMax, this.maxConcurrentCompiles)
          : legacyMax;
      } else {
        this.maxConcurrent = this.maxConcurrentCompiles;
      }
    } else {
      this.maxConcurrent = normalizeMaxConcurrent(maxConcurrent);
      this.maxConcurrentCompiles = this.maxConcurrent;
    }
    this._concurrencyLimit = this.maxConcurrent > 0 ? this.maxConcurrent : Infinity;
    this.prioritizeGraphics = prioritizeGraphics !== false;
    this._maxConsecutiveRendersBeforeCompute = normalizeFairRenderQuota(maxConsecutiveRendersBeforeCompute);
    this._maxConsecutiveComputesBeforeRender = normalizeFairComputeQuota(maxConsecutiveComputesBeforeRender);
    this._computeStarvationMs = normalizeComputeStarvationMs(computeStarvationMs);
    this.megaShaderWgslBytes = normalizeMegaShaderWgslBytes(megaShaderWgslBytes);
    this.megaComputeWgslBytes = normalizeMegaComputeWgslBytes(megaComputeWgslBytes, this.megaShaderWgslBytes);
    this._hasPendingGraphicsWork = typeof hasPendingGraphicsWork === 'function' ? hasPendingGraphicsWork : null;
    this._megaComputeDeferTimer = null;
    this._maxSpeculativeConcurrent = normalizeMaxSpeculativeConcurrent(maxSpeculativeConcurrent);
    this._interCompileYieldMs = normalizePacingMs(interCompileYieldMs, 0);
    this._slowCompileYieldMs = normalizePacingMs(slowCompileYieldMs, 0);
    this._slowCompileThresholdMs = normalizePacingMs(slowCompileThresholdMs, 100);
    this._shouldDeferStart = typeof shouldDeferStart === 'function' ? shouldDeferStart : null;
    // lazy_pso_compile.js (#2419): holds speculative starts behind DEMAND work when enabled, logs `[pso_compile]`.
    this._lazyPso = lazyPsoPolicy && typeof lazyPsoPolicy.holdSpeculative === 'function' ? lazyPsoPolicy : null;
    // pipeline_memory_budget.js (#2419): over budget or with a deep demand queue only fresh-demand compiles start.
    this._pipelineBudget = pipelineBudget && typeof pipelineBudget.shouldHold === 'function' ? pipelineBudget : null;
    this.demandPriority = demandPriority && typeof demandPriority.onFrame === 'function' ? demandPriority : null; // compile_demand_priority.js
    this._deferStartRetryMs = Math.max(1, normalizePacingMs(deferStartRetryMs, 16));
    this._maxDeferStartMs = normalizePacingMs(maxDeferStartMs, 250);
    this._setTimeoutFn = typeof setTimeoutFn === 'function' ? setTimeoutFn : (typeof setTimeout === 'function' ? setTimeout : null);
    this._clearTimeoutFn = typeof clearTimeoutFn === 'function' ? clearTimeoutFn : (typeof clearTimeout === 'function' ? clearTimeout : null);
    this._oomRetry = oomRetryMod && typeof oomRetryMod.createController === 'function'
      ? oomRetryMod.createController({ maxOomRetries, oomRetryDelayMs, maxOomRetryDelayMs }, this._setTimeoutFn, this._clearTimeoutFn)
      : null;
    this._failRetry = oomRetryMod && typeof oomRetryMod.createFailRetryController === 'function' ? oomRetryMod.createFailRetryController({ failRetry, failRetryDelayMs }, this._setTimeoutFn, this._clearTimeoutFn) : null; // #2419 one retry of a failed compile
    this._watchdog = watchdogMod && typeof watchdogMod.createWatchdog === 'function'
      ? watchdogMod.createWatchdog({ megaHoldTimeoutMs }, this._setTimeoutFn, this._clearTimeoutFn, () => this._now())
      : null;
    this.coalesceByDescriptor = coalesceByDescriptor === true;
    this.stallThresholdMs = normalizeStallThresholdMs(stallThresholdMs);
    this._latencyRingSize = normalizeLatencyRingSize(
      compileLatencyRingSize !== undefined ? compileLatencyRingSize : latencySampleCapacity,
    );
    this._latencyRing = new Float64Array(this._latencyRingSize);
    this._latencySortScratch = new Float64Array(this._latencyRingSize);
    this._latencyRingHead = 0;
    this._latencyRingCount = 0;
    this._quarantineFailed = quarantineFailed !== undefined
      ? quarantineFailed !== false
      : (quarantineFailedKeys !== undefined ? quarantineFailedKeys !== false : true);
    this._maxQuarantined = normalizeMaxQuarantined(
      maxQuarantined !== undefined ? maxQuarantined : maxQuarantinedKeys,
    );
    this._maxCompletedDedupeEntries = normalizeMaxCompletedDedupeEntries(
      maxCompletedDedupeEntries !== undefined ? maxCompletedDedupeEntries : maxDedupeEntries,
    );
    const rawMaxCached = maxCachedPipelines !== undefined
      ? maxCachedPipelines
      : (maxEntries !== undefined ? maxEntries : maxPipelines);
    this._maxCachedPipelines = normalizeMaxCachedPipelines(rawMaxCached);
    this._maxFailedEntries = Math.max(this._maxQuarantined, 512);
    this._nowFn = typeof nowFn === 'function' ? nowFn : defaultNow;
    this.onReady = typeof onReady === 'function' ? onReady : null;
    this.onError = typeof onError === 'function' ? onError : null;
    this.onStall = typeof onStall === 'function' ? onStall : null;
    this.logger = logger;
    this.generation = 0;

    /** id -> { id, kind, state, pipeline, error, job, dedupeKey, dedupeMapKey, promise, resolve, _readyPromise } */
    this._entries = new Map();
    /** Bounded O(1) LRU order of READY compiled pipeline IDs (never evicts PENDING entries) */
    this._readyLruIds = new Set();
    this._readyLruMruId = undefined;
    /** Bounded FIFO/LRU set of FAILED entry IDs so failed records never leak unboundedly */
    this._failedEntryIds = new Set();
    /** `${kind}\0${dedupeKey}` -> pending job, or { kind, done: true, pipeline, refCount } once compiled */
    this._dedupe = new Map();
    /** Bounded LRU order of completed dedupeMapKeys (never evicts pending in-flight/queued jobs) */
    this._completedDedupeKeys = new Set();
    this._completedDedupeMruKey = undefined;
    /** LRU Set of quarantine records + secondary lookup indexes by id and dedupeMapKey */
    this._quarantine = new Set();
    this._quarantineIdIndex = new Map();
    this._quarantineDedupeIndex = new Map();
    this._quarantinedByReason = createEmptyReasonCounts();
    /** Indexed binary max-heap ordered by (priority DESC, seq ASC) with O(log N) ops */
    this._queue = [];
    this._priorityCounts = new Map();
    this._minPriorityHeap = [];
    this._queuedLaneCounts = createEmptyLaneCounts();
    this._queuedTierCounts = createEmptyTierCounts();
    this._queuedFairComputeCount = 0;
    this._queuedDemandFairComputeCount = 0;
    this._queuedFairRenderCount = 0;
    this._queuedDemandFairRenderCount = 0;
    this._queuedMegaCount = 0;
    this._queuedCriticalMegaCount = 0;
    this._queuedDemandCount = 0;
    this._queuedDemandNonMegaCount = 0;
    this._consecutiveRenderDispatches = 0;
    this._consecutiveComputeDispatches = 0;
    this._maxCriticalMegaBypasses = DEFAULT_MAX_CRITICAL_MEGA_BYPASSES;
    this._criticalMegaBypasses = 0;
    this._nextSeq = 0;
    this._inFlight = 0;
    this._megaInFlight = 0;
    this._speculativeInFlight = 0;
    this._pumpTimer = null;
    this._pumpTimerIsDefer = false;
    this._pacingUntilMs = 0;
    this._deferStartSinceMs = 0;
    this._idleWaiters = [];

    this._stats = {
      peakQueueDepth: 0,
      compiled: 0,
      failed: 0,
      dedupeHits: 0,
      syncFallbacks: 0,
      autoLayoutRetries: 0,
      discardedStale: 0,
    };
    this._peakInFlightCompiles = 0;
    // #2419 compileNowSync counters (separate from _stats so getStats() keeps its shape).
    this._nowStats = { syncCompiles: 0, inFlightDuplicates: 0, startedAsync: 0, unavailable: 0 };
    this._failedAsyncCompiles = 0;
    this._compileErrors = 0;
    this._coalescedCompiles = 0;
    this._deviceLostRejections = 0;
    this._asyncCompileCount = 0;
    this._asyncCompileTotalMs = 0;
    this._maxCompileMs = 0;
    this._lastCompileMs = 0;
    this._priorityPromotions = 0;
    this._queuedPromotions = 0;
    this._drawPreemptions = 0;
    this._computeStarvationBoosts = 0;
    this._megaShaderCompiles = 0;
    this._interCompileYields = 0;
    this._externalDeferYields = 0;
    this._dedupedCount = 0;
    this._inFlightDedupedCount = 0;
    this._queuedDedupedCount = 0;
    this._startedJobCount = 0;
    this._totalQueueWaitMs = 0;
    this._maxQueueWaitMs = 0;
    this._stallCount = 0;
    this._quarantineHits = 0;
    this._quarantineEvictions = 0;
    this._dedupeEvictions = 0;
    this._pipelineEvictions = 0;
    this._quarantineHitsByReason = createEmptyReasonCounts();
    this._failuresByReason = createEmptyReasonCounts();
    // async_pipeline_slot_policy.js (#2419): mega lane, adaptive slot limit, aged-demand defer bound, occupancy.
    this._slotPolicy = null;
    if (slotPolicy && typeof slotPolicy.attach === 'function') slotPolicy.attach(this, slotPolicy.options);
  }

  /**
   * Dynamically adjust the maximum number of concurrent async pipeline compiles.
   * Raising the limit immediately drains eligible queued compiles.
   * @param {number} limit positive integer, or 0 for unlimited.
   * @returns {number} the active maxConcurrentCompiles limit.
   */
  setMaxConcurrentCompiles(limit) {
    const normalized = normalizeMaxConcurrentCompiles(limit);
    this.maxConcurrentCompiles = normalized;
    this.maxConcurrent = normalized;
    this._concurrencyLimit = normalized > 0 ? normalized : Infinity;
    this._pump();
    return this.maxConcurrentCompiles;
  }

  /**
   * Promote a queued pipeline compilation by entry `id` or `dedupeKey` to a higher priority
   * (numeric, named lane such as 'critical', 'urgent', 'high', 'normal', or `{ tier }`).
   * @param {unknown} idOrKey
   * @param {number | string | { tier?: number | string, priorityTier?: number | string }} [priority]
   * @param {'render' | 'compute' | null} [kind]
   * @returns {boolean} whether any queued job was promoted.
   */
  promote(idOrKey, priority = PIPELINE_PRIORITY_LANE.URGENT, kind = null) {
    const targetPriority = (priority && typeof priority === 'object')
      ? parsePriorityTier(priority)
      : parsePriorityValue(priority);
    if (targetPriority === null) return false;

    const entry = this._entries.get(idOrKey);
    if (entry && entry.state === PIPELINE_STATUS.PENDING && entry.job && !entry.job.started) {
      if (kind !== null && entry.kind !== kind) return false;
      const promoted = this._promoteQueuedJob(entry.job, targetPriority);
      if (promoted && this._inFlight < this._concurrencyLimit) {
        this._pump();
      }
      return promoted;
    }

    const canonicalKey = canonicalizePipelineKey(idOrKey);
    if (canonicalKey !== null) {
      let promoted = false;
      if (kind === PIPELINE_KIND.RENDER || kind === PIPELINE_KIND.COMPUTE) {
        const shared = this._dedupe.get(makeDedupeMapKey(kind, canonicalKey));
        if (shared && !shared.done && !shared.started) {
          promoted = this._promoteQueuedJob(shared, targetPriority);
        }
      } else {
        const sharedR = this._dedupe.get(makeDedupeMapKey(PIPELINE_KIND.RENDER, canonicalKey));
        if (sharedR && !sharedR.done && !sharedR.started && this._promoteQueuedJob(sharedR, targetPriority)) {
          promoted = true;
        }
        const sharedC = this._dedupe.get(makeDedupeMapKey(PIPELINE_KIND.COMPUTE, canonicalKey));
        if (sharedC && !sharedC.done && !sharedC.started && this._promoteQueuedJob(sharedC, targetPriority)) {
          promoted = true;
        }
      }
      if (promoted && this._inFlight < this._concurrencyLimit) {
        this._pump();
      }
      return promoted;
    }

    return false;
  }

  /**
   * W305: Elevate a queued pipeline compilation to a W305 priority tier
   * (`CRITICAL = 0`, `HIGH = 1`, `NORMAL = 2`, `BACKGROUND = 3` or tier name).
   * @param {unknown} idOrKey
   * @param {number | string} [tier]
   * @param {'render' | 'compute' | null} [kind]
   * @returns {boolean}
   */
  promoteTier(idOrKey, tier = PIPELINE_PRIORITY_TIER.CRITICAL, kind = null) {
    const score = parsePriorityTier(tier);
    if (score === null) return false;
    return this.promote(idOrKey, score, kind);
  }

  _resolveDemandPriority(job, opts) {
    return swapchainPriority ? swapchainPriority.resolveDemandPriority(job, opts) : Math.max(PIPELINE_PRIORITY_LANE.DEMAND, (job && job.priority) || 0, (opts && opts.minPriority) || 0);
  }
  _wakePumpForDemand() {
    if (this._pumpTimer !== null && !this._pumpTimerIsDefer) this._clearPumpTimer();
    if (this._inFlight < this._concurrencyLimit) this._pump();
  }
  _promoteJobOnDraw(job, opts) {
    const wasSwap = job.isSwapchainTarget;
    if (opts && (opts.swapchainTarget || opts.isSwapchainPass)) job.isSwapchainTarget = true;
    if (this._pipelineBudget !== null) this._pipelineBudget.stampDemand(job);
    if (this.demandPriority !== null) this.demandPriority.noteDemand(job, opts);
    this._markQueuedJobDrawn(job);
    if (job.started) return false;
    if (this._promoteQueuedJob(job, this._resolveDemandPriority(job, opts))) { this._drawPreemptions += 1; return true; }
    if (!wasSwap && job.isSwapchainTarget && job._heapIndex >= 0) this._heapSiftUp(job._heapIndex);
    return false;
  }
  promoteOnDraw(idOrKey, kind = null, opts = null) {
    if (kind && typeof kind === 'object') { opts = kind; kind = null; }
    const entry = this._entries.get(idOrKey);
    if (entry && entry.state === PIPELINE_STATUS.PENDING && entry.job) {
      if (kind !== null && entry.kind !== kind) return false;
      const promoted = this._promoteJobOnDraw(entry.job, opts);
      if (!entry.job.started) this._wakePumpForDemand();
      return promoted;
    }
    const canonicalKey = canonicalizePipelineKey(idOrKey);
    if (canonicalKey !== null) {
      let promoted = false, markedQueued = false;
      const sharedR = kind !== PIPELINE_KIND.COMPUTE ? this._dedupe.get(makeDedupeMapKey(PIPELINE_KIND.RENDER, canonicalKey)) : null;
      if (sharedR && !sharedR.done) { if (!sharedR.started) markedQueued = true; if (this._promoteJobOnDraw(sharedR, opts)) promoted = true; }
      const sharedC = kind !== PIPELINE_KIND.RENDER ? this._dedupe.get(makeDedupeMapKey(PIPELINE_KIND.COMPUTE, canonicalKey)) : null;
      if (sharedC && !sharedC.done) { if (!sharedC.started) markedQueued = true; if (this._promoteJobOnDraw(sharedC, opts)) promoted = true; }
      if (promoted || markedQueued) this._wakePumpForDemand();
      return promoted;
    }
    return false;
  }
  markDrawn(idOrKey, kind = null, opts = null) { return this.promoteOnDraw(idOrKey, kind, opts); }
  compileOnDraw(id, descriptor, options = null) {
    const opts = options && typeof options === 'object' ? options : null;
    const kind = opts && opts.kind === PIPELINE_KIND.COMPUTE ? PIPELINE_KIND.COMPUTE : PIPELINE_KIND.RENDER;
    _demandProbe.kind = kind;
    _demandProbe.wgslBytes = estimateDescriptorWgslBytes(descriptor, opts, null);
    _demandProbe.isSwapchainTarget = Boolean(opts && (opts.swapchainTarget || opts.isSwapchainPass));
    _demandProbe.priority = opts ? parsePriorityValue(opts.priority) : null;
    return this._compile(kind, id, descriptor, opts, null, this._resolveDemandPriority(_demandProbe, opts), true);
  }

  /**
   * W379: Check whether a pipeline `id` or `dedupeKey`/`canonicalKey` is currently quarantined
   * due to a previous permanent compilation failure.
   * @param {unknown} idOrKey
   * @param {'render' | 'compute' | null} [kind]
   * @returns {boolean}
   */
  isQuarantined(idOrKey, kind = null) {
    if (this._quarantine.size === 0) return false;
    const byId = this._quarantineIdIndex.get(idOrKey);
    if (byId && (kind === null || byId.kind === kind)) {
      return true;
    }
    const canonicalKey = canonicalizePipelineKey(idOrKey);
    if (canonicalKey !== null) {
      if (kind === PIPELINE_KIND.RENDER || kind === PIPELINE_KIND.COMPUTE) {
        return this._quarantineDedupeIndex.has(makeDedupeMapKey(kind, canonicalKey));
      }
      return (
        this._quarantineDedupeIndex.has(makeDedupeMapKey(PIPELINE_KIND.RENDER, canonicalKey)) ||
        this._quarantineDedupeIndex.has(makeDedupeMapKey(PIPELINE_KIND.COMPUTE, canonicalKey))
      );
    }
    return false;
  }

  /**
   * W379: Clear all quarantined failed pipelines, or a single quarantined `id`/`dedupeKey`.
   * @param {unknown} [idOrKey]
   * @param {'render' | 'compute' | null} [kind]
   * @returns {number} Number of quarantine records removed.
   */
  clearQuarantine(idOrKey, kind = null) {
    if (idOrKey === undefined) {
      const removed = this._quarantine.size;
      this._quarantine.clear();
      this._quarantineIdIndex.clear();
      this._quarantineDedupeIndex.clear();
      this._quarantinedByReason = createEmptyReasonCounts();
      if (this._oomRetry) this._oomRetry.clearKeyCounts();
      return removed;
    }
    let removed = 0;
    const byId = this._quarantineIdIndex.get(idOrKey);
    if (byId && (kind === null || byId.kind === kind)) {
      if (this._deleteQuarantineRecord(byId)) removed += 1;
    }
    const canonicalKey = canonicalizePipelineKey(idOrKey);
    if (canonicalKey !== null) {
      if (kind === PIPELINE_KIND.RENDER || kind === PIPELINE_KIND.COMPUTE) {
        const rec = this._quarantineDedupeIndex.get(makeDedupeMapKey(kind, canonicalKey));
        if (rec && this._deleteQuarantineRecord(rec)) removed += 1;
      } else {
        const recR = this._quarantineDedupeIndex.get(makeDedupeMapKey(PIPELINE_KIND.RENDER, canonicalKey));
        if (recR && this._deleteQuarantineRecord(recR)) removed += 1;
        const recC = this._quarantineDedupeIndex.get(makeDedupeMapKey(PIPELINE_KIND.COMPUTE, canonicalKey));
        if (recC && this._deleteQuarantineRecord(recC)) removed += 1;
      }
    }
    return removed;
  }

  /**
   * W379: Return a sanitized summary of quarantined pipelines (counts by fixed reason bucket,
   * total quarantined, cumulative quarantine hits, evictions, and failure counts by reason).
   */
  getQuarantineSummary() {
    return {
      enabled: this._quarantineFailed,
      maxQuarantined: this._maxQuarantined,
      totalQuarantined: this._quarantine.size,
      quarantineHits: this._quarantineHits,
      evictions: this._quarantineEvictions,
      byReason: this._getQuarantinedReasonBreakdown(),
      hitsByReason: { ...this._quarantineHitsByReason },
      failuresByReason: { ...this._failuresByReason },
    };
  }

  /**
   * W305: Priority-tiered async pipeline prewarm for Start Screen / UI / Main Menu & 3D scene
   * transitions. Accepts either a single `(id, descriptor, options)` request or a batch array
   * `prewarm([{ id, descriptor, kind?, priority?, priorityTier?, dedupeKey?, canonicalKey?,
   * fallbackDescriptor? }, ...], defaultOptions?)`.
   *
   * Within `prewarm()`, `priority` and `priorityTier` interpret W305 tiers:
   *   `CRITICAL = 0` > `HIGH = 1` > `NORMAL = 2` > `BACKGROUND = 3` (default).
   * Batch calls dispatch higher-priority tiers first into available concurrency slots while
   * returning results aligned 1:1 with the caller's request order.
   */
  prewarm(idOrRequests, descriptorOrOptions, options = null) {
    if (Array.isArray(idOrRequests)) {
      const batchDefaults = descriptorOrOptions && typeof descriptorOrOptions === 'object'
        ? descriptorOrOptions
        : null;
      const count = idOrRequests.length;
      const promises = new Array(count);
      const planned = [];
      for (let i = 0; i < count; i += 1) {
        const req = idOrRequests[i];
        if (!req || typeof req !== 'object') {
          promises[i] = Promise.resolve({
            id: undefined,
            status: PIPELINE_STATUS.FAILED,
            error: new Error('AsyncPipelineCache: invalid prewarm request entry'),
          });
          continue;
        }
        const score = this._resolvePrewarmPriorityScore(req, batchDefaults);
        const rawKind = req.kind !== undefined ? req.kind : (batchDefaults ? batchDefaults.kind : undefined);
        const kind = rawKind === PIPELINE_KIND.COMPUTE ? PIPELINE_KIND.COMPUTE : PIPELINE_KIND.RENDER;
        const estBytes = estimateDescriptorWgslBytes(req.descriptor, req, batchDefaults);
        const megaLimit = this._megaThresholdForKind(kind);
        const isDeprioritizedMega =
          megaLimit !== Infinity &&
          estBytes !== null &&
          estBytes >= megaLimit &&
          score < PIPELINE_PRIORITY_LANE.CRITICAL &&
          req.drawn !== true &&
          req.demand !== true;
        planned.push({ index: i, req, kind, score, isDeprioritizedMega });
      }
      planned.sort((a, b) => {
        if (a.isDeprioritizedMega !== b.isDeprioritizedMega) {
          return a.isDeprioritizedMega ? 1 : -1;
        }
        return (b.score - a.score) || (a.index - b.index);
      });
      for (let i = 0; i < planned.length; i += 1) {
        const item = planned[i];
        const req = item.req;
        const reqId = req.id !== undefined ? req.id : req.key;
        promises[item.index] = this._compile(item.kind, reqId, req.descriptor, req, batchDefaults, item.score, false);
      }
      return Promise.all(promises);
    }
    return this._prewarmOne(idOrRequests, descriptorOrOptions, options);
  }

  /**
   * Compile a render pipeline without blocking the GPU process on a burst.
   * @param {unknown} id
   * @param {GPURenderPipelineDescriptor} descriptor
   * @param {{ dedupeKey?: string, priority?: number, allowSyncFallback?: boolean,
   *   fallbackDescriptor?: GPURenderPipelineDescriptor | null }} [options]
   * @returns {Promise<{ id: unknown, status: string, pipeline?: GPURenderPipeline, error?: Error }>}
   */
  compileRenderPipeline(id, descriptor, options = null) {
    return this._compile(PIPELINE_KIND.RENDER, id, descriptor, options, null, null, false);
  }

  /**
   * Compute counterpart of compileRenderPipeline().
   * @param {unknown} id
   * @param {GPUComputePipelineDescriptor} descriptor
   * @param {{ dedupeKey?: string, priority?: number, allowSyncFallback?: boolean,
   *   fallbackDescriptor?: GPUComputePipelineDescriptor | null } | null} [options]
   * @returns {Promise<{ id: unknown, status: string, pipeline?: GPUComputePipeline, error?: Error }>}
   */
  compileComputePipeline(id, descriptor, options = null) {
    return this._compile(PIPELINE_KIND.COMPUTE, id, descriptor, options, null, null, false);
  }

  /** @returns {object | null} the ready pipeline for `id`, else null. */
  get(id) {
    const entry = this._entries.get(id);
    if (entry && entry.state === PIPELINE_STATUS.READY) {
      this._touchReadyEntry(id);
      return entry.pipeline;
    }
    return null;
  }

  hasReady(id) {
    const entry = this._entries.get(id);
    return !!entry && entry.state === PIPELINE_STATUS.READY;
  }

  isPending(id) {
    const entry = this._entries.get(id);
    return !!entry && entry.state === PIPELINE_STATUS.PENDING;
  }

  hasFailed(id) {
    const entry = this._entries.get(id);
    return !!entry && entry.state === PIPELINE_STATUS.FAILED;
  }

  /** @returns {boolean} whether the active compile slots are currently full. */
  isAtCapacity() {
    return (
      (this._lazyPso !== null && this._lazyPso.enabled === true) ||
      this._inFlight >= this._concurrencyLimit ||
      (this._megaInFlight > 0 && (this._slotPolicy === null || !this._slotPolicy.megaLane)) ||
      this._speculativeInFlight >= this._maxSpeculativeConcurrent ||
      this._pumpTimer !== null
    );
  }

  /**
   * Forget `id`. A queued compilation that no other id is waiting on is dropped from the queue;
   * an in-flight one still finishes (it holds a GPU slot) but no longer writes into `id`.
   * @returns {boolean} whether an entry existed.
   */
  delete(id) {
    const entry = this._entries.get(id);
    const qRec = this._quarantineIdIndex.get(id);
    if (qRec) {
      this._quarantineIdIndex.delete(id);
      qRec.ids.delete(id);
      if (qRec.ids.size === 0 && qRec.dedupeMapKey === null) {
        if (this._quarantine.delete(qRec)) {
          const prevCount = this._quarantinedByReason[qRec.reason] || 0;
          this._quarantinedByReason[qRec.reason] = prevCount > 0 ? prevCount - 1 : 0;
        }
      }
    }
    if (!entry) return false;
    this._entries.delete(id);
    if (this._readyLruIds.delete(id) && this._readyLruMruId === id) {
      this._readyLruMruId = undefined;
    }
    this._failedEntryIds.delete(id);
    if (entry.state === PIPELINE_STATUS.READY && entry.dedupeMapKey !== null) {
      const rec = this._dedupe.get(entry.dedupeMapKey);
      if (rec && rec.done === true && rec.refCount > 0) {
        rec.refCount -= 1;
      }
    }
    entry.pipeline = null;
    entry._readyPromise = null;
    const job = entry.job;
    if (job) {
      job.ids.delete(id);
      if (job._waiterSpecs !== null) {
        job._waiterSpecs.delete(id);
      }
      if (job.ids.size === 0 && !job.started) {
        if (this._oomRetry) this._oomRetry.cancelJob(job); if (this._failRetry) this._failRetry.cancelJob(job);
        this._removeQueuedJob(job);
        if (job.dedupeMapKey !== null && this._dedupe.get(job.dedupeMapKey) === job) {
          this._dedupe.delete(job.dedupeMapKey);
        }
        this._finishJobLifecycle(job);
        if (this._queue.length === 0) this._clearMegaComputeDeferTimer();
        this._checkIdle();
      } else if (job.ids.size > 0 && !job.started && job.ownerId === id) {
        const nextOwnerId = job.ids.values().next().value;
        job.ownerId = nextOwnerId;
        if (job._waiterSpecs !== null) {
          const nextSpec = job._waiterSpecs.get(nextOwnerId);
          job._waiterSpecs.delete(nextOwnerId);
          if (nextSpec) {
            job.descriptor = nextSpec.descriptor;
            if (nextSpec.fallbackDescriptor) {
              job.fallbackDescriptor = nextSpec.fallbackDescriptor;
            }
            job.onStart = nextSpec.onStart;
            job.onSettle = nextSpec.onSettle;
          }
        }
      }
    }
    if (entry.state === PIPELINE_STATUS.PENDING) {
      const resolve = entry.resolve;
      entry.resolve = null;
      if (resolve) resolve({ id, status: PIPELINE_STATUS.DELETED });
    }
    return true;
  }

  /**
   * Switch to a new device (device loss / re-init). Clears every table, quarantine, and the queue;
   * anything the old device resolves or rejects later is counted in `discardedStale` and otherwise ignored.
   * Callers still awaiting a compile from the old generation get { status: 'stale' }.
   * @param {GPUDevice | null} newDevice
   */
  reset(newDevice = null) {
    this.generation += 1;
    const pending = [];
    const jobsToFinish = new Set();
    for (const entry of this._entries.values()) {
      if (entry.state === PIPELINE_STATUS.PENDING) {
        pending.push(entry);
        if (entry.job) jobsToFinish.add(entry.job);
      }
    }
    this._entries.clear();
    this._readyLruIds.clear();
    this._readyLruMruId = undefined;
    this._failedEntryIds.clear();
    this._dedupe.clear();
    this._completedDedupeKeys.clear();
    this._completedDedupeMruKey = undefined;
    this._quarantine.clear();
    this._quarantineIdIndex.clear();
    this._quarantineDedupeIndex.clear();
    this._quarantinedByReason = createEmptyReasonCounts();
    for (let i = 0; i < this._queue.length; i += 1) {
      this._queue[i]._heapIndex = -1;
      jobsToFinish.add(this._queue[i]);
    }
    this._queue.length = 0;
    this._priorityCounts.clear();
    this._minPriorityHeap.length = 0;
    this._queuedLaneCounts = createEmptyLaneCounts();
    this._queuedTierCounts = createEmptyTierCounts();
    this._queuedFairComputeCount = 0;
    this._queuedDemandFairComputeCount = 0;
    this._queuedFairRenderCount = 0;
    this._queuedDemandFairRenderCount = 0;
    this._queuedMegaCount = 0;
    this._queuedCriticalMegaCount = 0;
    this._queuedDemandCount = 0;
    this._queuedDemandNonMegaCount = 0;
    this._consecutiveRenderDispatches = 0;
    this._consecutiveComputeDispatches = 0;
    this._criticalMegaBypasses = 0;
    this._inFlight = 0;
    this._megaInFlight = 0;
    this._speculativeInFlight = 0;
    this._clearPumpTimer();
    if (this._oomRetry) this._oomRetry.reset(); if (this._failRetry) this._failRetry.reset();
    if (this._watchdog) this._watchdog.reset();
    this.device = newDevice;
    for (const job of jobsToFinish) {
      this._finishJobLifecycle(job);
    }
    for (let i = 0; i < pending.length; i += 1) {
      const entry = pending[i];
      const resolve = entry.resolve;
      entry.resolve = null;
      if (resolve) resolve({ id: entry.id, status: PIPELINE_STATUS.STALE });
    }
    this._checkIdle();
  }

  onDeviceLost(newDevice = null) {
    this.reset(newDevice);
  }

  /**
   * Full teardown for worker shutdown / unrecoverable device loss.
   * Idempotent: clears all tables, queues, quarantine records, callbacks, and scratch rings.
   */
  destroy() {
    this.reset(null);
    this._hasPendingGraphicsWork = null;
    this.onReady = null;
    this.onError = null;
    this.onStall = null;
    this.logger = null;
    this._latencyRing.fill(0);
    this._latencySortScratch.fill(0);
    this._latencyRingHead = 0;
    this._latencyRingCount = 0;
  }

  /** @returns {Promise<void>} resolves once nothing is queued or in flight for this generation. */
  whenIdle() {
    if (this._isIdle()) return Promise.resolve();
    return new Promise((resolve) => this._idleWaiters.push(resolve));
  }

  flush() {
    return this.whenIdle();
  }

  /**
   * W263: Reset all cumulative telemetry counters and the bounded compile-latency ring
   * without disturbing cached pipelines, queued work, active compiles, quarantined entries, or device generation.
   */
  resetStats() {
    this._stats.peakQueueDepth = this._queue.length;
    this._stats.compiled = 0;
    this._stats.failed = 0;
    this._stats.dedupeHits = 0;
    this._stats.syncFallbacks = 0;
    this._stats.autoLayoutRetries = 0;
    this._stats.discardedStale = 0;
    this._peakInFlightCompiles = this._inFlight;
    this._failedAsyncCompiles = 0;
    this._compileErrors = 0;
    this._coalescedCompiles = 0;
    this._deviceLostRejections = 0;
    this._asyncCompileCount = 0;
    this._asyncCompileTotalMs = 0;
    this._maxCompileMs = 0;
    this._lastCompileMs = 0;
    this._priorityPromotions = 0;
    this._queuedPromotions = 0;
    this._drawPreemptions = 0;
    this._computeStarvationBoosts = 0;
    this._megaShaderCompiles = 0;
    this._interCompileYields = 0;
    this._externalDeferYields = 0;
    this._dedupedCount = 0;
    this._inFlightDedupedCount = 0;
    this._queuedDedupedCount = 0;
    this._startedJobCount = 0;
    this._totalQueueWaitMs = 0;
    this._maxQueueWaitMs = 0;
    this._stallCount = 0;
    this._quarantineHits = 0;
    this._quarantineEvictions = 0;
    this._dedupeEvictions = 0;
    this._pipelineEvictions = 0;
    this._quarantineHitsByReason = createEmptyReasonCounts();
    this._failuresByReason = createEmptyReasonCounts();
    this._latencyRing.fill(0);
    this._latencyRingHead = 0;
    this._latencyRingCount = 0;
  }

  getStats() {
    const avgCompileMs = this._asyncCompileCount > 0
      ? this._asyncCompileTotalMs / this._asyncCompileCount
      : 0;
    const avgQueueWaitMs = this._startedJobCount > 0
      ? this._totalQueueWaitMs / this._startedJobCount
      : 0;
    const { p50CompileMs, p95CompileMs } = this._computeCompileLatencyPercentiles();
    const queuedByPriority = this._getQueuedPriorityBreakdown();
    const quarantinedByReason = this._getQuarantinedReasonBreakdown();
    const stats = {
      generation: this.generation,
      maxConcurrent: this.maxConcurrent,
      queued: this._queue.length,
      inFlight: this._inFlight,
      ...this._stats,
      inFlightCompiles: this._inFlight,
      peakInFlightCompiles: this._peakInFlightCompiles,
      activeCompiles: this._inFlight,
      peakConcurrentCompiles: this._peakInFlightCompiles,
      queuedCompiles: this._queue.length,
      failedAsyncCompiles: this._failedAsyncCompiles, failRetriesScheduled: this._failRetry ? this._failRetry.totalRetriesScheduled : 0,
      avgAsyncCompileMs: avgCompileMs,
      avgCompileMs,
      maxCompileMs: this._maxCompileMs,
      priorityPromotions: this._priorityPromotions,
    };
    // W203 / W263 / W305 / W379 canonical telemetry properties exposed on getStats() as non-enumerable
    // properties so legacy deepEqual snapshots keep their exact own-enumerable shape while callers
    // reading stats.queuedByPriority / peakActiveCompiles / compileStallCount / p50CompileMs /
    // p95CompileMs / coalescedCompiles / compileErrors / quarantinedCount / quarantineHits /
    // quarantinedByReason / drawPreemptions work without needing a separate call.
    // Use getTelemetry() for an all-enumerable snapshot.
    Object.defineProperties(stats, {
      inFlightCount: { value: this._inFlight, enumerable: false, configurable: true },
      queuedCount: { value: this._queue.length, enumerable: false, configurable: true },
      queuedByPriority: { value: queuedByPriority, enumerable: false, configurable: true },
      peakActiveCompiles: { value: this._peakInFlightCompiles, enumerable: false, configurable: true },
      compileStallCount: { value: this._stallCount, enumerable: false, configurable: true },
      promotedCount: { value: this._queuedPromotions, enumerable: false, configurable: true },
      drawPreemptions: { value: this._drawPreemptions, enumerable: false, configurable: true },
      computeStarvationBoosts: { value: this._computeStarvationBoosts, enumerable: false, configurable: true },
      megaShaderWgslBytes: { value: this.megaShaderWgslBytes, enumerable: false, configurable: true },
      megaInFlight: { value: this._megaInFlight, enumerable: false, configurable: true },
      queuedMegaCount: { value: this._queuedMegaCount, enumerable: false, configurable: true },
      megaShaderCompiles: { value: this._megaShaderCompiles, enumerable: false, configurable: true },
      maxSpeculativeConcurrent: { value: this._maxSpeculativeConcurrent, enumerable: false, configurable: true },
      speculativeInFlight: { value: this._speculativeInFlight, enumerable: false, configurable: true },
      interCompileYieldMs: { value: this._interCompileYieldMs, enumerable: false, configurable: true },
      interCompileYields: { value: this._interCompileYields, enumerable: false, configurable: true },
      externalDeferYields: { value: this._externalDeferYields, enumerable: false, configurable: true },
      dedupedCount: { value: this._dedupedCount, enumerable: false, configurable: true },
      completedCount: { value: this._stats.compiled, enumerable: false, configurable: true },
      failedCount: { value: this._stats.failed, enumerable: false, configurable: true },
      stallCount: { value: this._stallCount, enumerable: false, configurable: true },
      maxQueueWaitMs: { value: this._maxQueueWaitMs, enumerable: false, configurable: true },
      avgQueueWaitMs: { value: avgQueueWaitMs, enumerable: false, configurable: true },
      coalescedCompiles: { value: this._coalescedCompiles, enumerable: false, configurable: true },
      compileErrors: { value: this._compileErrors, enumerable: false, configurable: true },
      p50CompileMs: { value: p50CompileMs, enumerable: false, configurable: true },
      p95CompileMs: { value: p95CompileMs, enumerable: false, configurable: true },
      compileLatencySampleCount: { value: this._latencyRingCount, enumerable: false, configurable: true },
      compileLatencyRingSize: { value: this._latencyRingSize, enumerable: false, configurable: true },
      deviceLostRejections: { value: this._deviceLostRejections, enumerable: false, configurable: true },
      quarantinedCount: { value: this._quarantine.size, enumerable: false, configurable: true },
      quarantineHits: { value: this._quarantineHits, enumerable: false, configurable: true },
      quarantineEvictions: { value: this._quarantineEvictions, enumerable: false, configurable: true },
      quarantinedByReason: { value: quarantinedByReason, enumerable: false, configurable: true },
      dedupeCacheSize: { value: this._completedDedupeKeys.size, enumerable: false, configurable: true },
      dedupeEvictions: { value: this._dedupeEvictions, enumerable: false, configurable: true },
      cachedPipelineCount: { value: this._readyLruIds.size, enumerable: false, configurable: true },
      maxCachedPipelines: { value: this._maxCachedPipelines, enumerable: false, configurable: true },
      pipelineEvictions: { value: this._pipelineEvictions, enumerable: false, configurable: true },
    });
    return stats;
  }

  /**
   * W203 / W263 / W305 / W379: Return an all-enumerable compile queue, priority tier, coalescing,
   * quarantine reason-count, draw-preemption, latency percentile & stall telemetry snapshot.
   */
  getTelemetry() {
    const avgCompileMs = this._asyncCompileCount > 0
      ? this._asyncCompileTotalMs / this._asyncCompileCount
      : 0;
    const avgQueueWaitMs = this._startedJobCount > 0
      ? this._totalQueueWaitMs / this._startedJobCount
      : 0;
    const { p50CompileMs, p95CompileMs } = this._computeCompileLatencyPercentiles();
    const quarantinedByReason = this._getQuarantinedReasonBreakdown();
    return {
      generation: this.generation,
      maxConcurrentCompiles: this.maxConcurrentCompiles,
      activeCompiles: this._inFlight,
      peakActiveCompiles: this._peakInFlightCompiles,
      inFlightCount: this._inFlight,
      peakInFlightCount: this._peakInFlightCompiles,
      queuedCount: this._queue.length,
      peakQueuedCount: this._stats.peakQueueDepth,
      promotedCount: this._queuedPromotions,
      priorityPromotions: this._priorityPromotions,
      drawPreemptions: this._drawPreemptions,
      computeStarvationBoosts: this._computeStarvationBoosts,
      megaShaderWgslBytes: this.megaShaderWgslBytes,
      megaInFlight: this._megaInFlight,
      queuedMegaCount: this._queuedMegaCount,
      megaShaderCompiles: this._megaShaderCompiles,
      maxSpeculativeConcurrent: this._maxSpeculativeConcurrent,
      speculativeInFlight: this._speculativeInFlight,
      interCompileYieldMs: this._interCompileYieldMs,
      interCompileYields: this._interCompileYields,
      externalDeferYields: this._externalDeferYields,
      lazyPso: this._lazyPso !== null ? this._lazyPso.getStats() : null,
      compileDemand: this.demandPriority !== null ? this.demandPriority.getStats() : null,
      dedupedCount: this._dedupedCount,
      coalescedCompiles: this._coalescedCompiles,
      inFlightDedupedCount: this._inFlightDedupedCount,
      queuedDedupedCount: this._queuedDedupedCount,
      dedupeCacheSize: this._completedDedupeKeys.size,
      dedupeEvictions: this._dedupeEvictions,
      cachedPipelineCount: this._readyLruIds.size,
      maxCachedPipelines: this._maxCachedPipelines,
      pipelineEvictions: this._pipelineEvictions,
      completedCount: this._stats.compiled,
      failedCount: this._stats.failed,
      compileErrors: this._compileErrors,
      failedAsyncCompiles: this._failedAsyncCompiles, failRetriesScheduled: this._failRetry ? this._failRetry.totalRetriesScheduled : 0,
      deviceLostRejections: this._deviceLostRejections,
      quarantinedCount: this._quarantine.size,
      quarantineHits: this._quarantineHits,
      quarantineEvictions: this._quarantineEvictions,
      quarantinedByReason,
      failuresByReason: { ...this._failuresByReason },
      maxCompileMs: this._maxCompileMs,
      avgCompileMs,
      p50CompileMs,
      p95CompileMs,
      compileLatencySampleCount: this._latencyRingCount,
      compileLatencyRingSize: this._latencyRingSize,
      lastCompileMs: this._lastCompileMs,
      maxQueueWaitMs: this._maxQueueWaitMs,
      avgQueueWaitMs,
      stallThresholdMs: this.stallThresholdMs,
      stallCount: this._stallCount,
      compileStallCount: this._stallCount,
      queueByLane: this._getQueuedLaneBreakdown(),
      queuedByPriority: this._getQueuedPriorityBreakdown(),
    };
  }

  // -------------------------------------------------------------------------------------------

  _resolvePrewarmPriorityScore(opts, fallbackOpts = null) {
    let rawTier;
    if (opts && opts.priorityTier !== undefined) rawTier = opts.priorityTier;
    else if (opts && opts.tier !== undefined) rawTier = opts.tier;
    else if (opts && opts.priority !== undefined) rawTier = opts.priority;
    else if (fallbackOpts && fallbackOpts.priorityTier !== undefined) rawTier = fallbackOpts.priorityTier;
    else if (fallbackOpts && fallbackOpts.tier !== undefined) rawTier = fallbackOpts.tier;
    else if (fallbackOpts && fallbackOpts.priority !== undefined) rawTier = fallbackOpts.priority;
    else rawTier = PIPELINE_PRIORITY_TIER.BACKGROUND;
    const tierScore = parsePriorityTier(rawTier);
    if (tierScore !== null) return tierScore;
    const numeric = parsePriorityValue(rawTier);
    if (numeric !== null) return numeric;
    return PIPELINE_PRIORITY_LANE.BACKGROUND;
  }

  _prewarmOne(id, descriptor, options) {
    const opts = options && typeof options === 'object' ? options : null;
    const kind = opts && opts.kind === PIPELINE_KIND.COMPUTE
      ? PIPELINE_KIND.COMPUTE
      : PIPELINE_KIND.RENDER;
    const priorityScore = this._resolvePrewarmPriorityScore(opts, null);
    return this._compile(kind, id, descriptor, opts, null, priorityScore, false);
  }

  _compile(kind, id, descriptor, options, fallbackOptions = null, priorityOverride = null, drawnOverride = false) {
    // Zero-alloc O(1) fast path for already-ready and already-in-flight IDs (avoids key
    // canonicalization, descriptor traversal, and priority parsing on hot cache hits).
    const existing = this._entries.get(id);
    if (existing !== undefined) {
      if (existing.state === PIPELINE_STATUS.READY) {
        this._touchReadyEntry(id);
        if (existing._readyPromise === null) {
          existing._readyPromise = Promise.resolve({
            id,
            status: PIPELINE_STATUS.READY,
            pipeline: existing.pipeline,
          });
        }
        return existing._readyPromise;
      }
      if (existing.state === PIPELINE_STATUS.PENDING && existing.job && existing.job.started) {
        this._dedupedCount += 1;
        this._coalescedCompiles += 1;
        this._inFlightDedupedCount += 1;
        if (
          drawnOverride ||
          (options && (options.drawn === true || options.demand === true)) ||
          (fallbackOptions && (fallbackOptions.drawn === true || fallbackOptions.demand === true))
        ) {
          existing.job.drawn = true;
          if (this._pipelineBudget !== null) this._pipelineBudget.stampDemand(existing.job);
        }
        return existing.promise;
      }
    }

    const opts = options && typeof options === 'object' ? options : null;
    const fb = fallbackOptions && typeof fallbackOptions === 'object' ? fallbackOptions : null;

    let rawKey;
    if (opts && opts.dedupeKey !== undefined) rawKey = opts.dedupeKey;
    else if (opts && opts.canonicalKey !== undefined) rawKey = opts.canonicalKey;
    else if (opts && opts.key !== undefined) rawKey = opts.key;
    else if (fb && fb.dedupeKey !== undefined) rawKey = fb.dedupeKey;
    else if (fb && fb.canonicalKey !== undefined) rawKey = fb.canonicalKey;
    else if (fb && fb.key !== undefined) rawKey = fb.key;
    else rawKey = undefined;

    let dedupeKey = canonicalizePipelineKey(rawKey);
    const optCoalesce = opts && opts.coalesceByDescriptor !== undefined
      ? opts.coalesceByDescriptor
      : (fb ? fb.coalesceByDescriptor : undefined);
    const shouldCoalesceByDescriptor = optCoalesce === true
      || (optCoalesce !== false && this.coalesceByDescriptor);
    if (dedupeKey === null && shouldCoalesceByDescriptor && descriptor && typeof descriptor === 'object') {
      dedupeKey = canonicalizePipelineKey(descriptor, IGNORE_TOP_LEVEL_LABEL_OPTS);
    }
    const dedupeMapKey = makeDedupeMapKey(kind, dedupeKey);

    const optDrawn = opts && opts.drawn !== undefined ? opts.drawn : (fb ? fb.drawn : undefined);
    const optDemand = opts && opts.demand !== undefined ? opts.demand : (fb ? fb.demand : undefined);
    const isDrawnDemand = drawnOverride || optDrawn === true || optDemand === true;

    let priority;
    let hasExplicitPriority;
    if (priorityOverride !== null) {
      priority = priorityOverride;
      hasExplicitPriority = true;
    } else {
      const rawTier = opts && opts.priorityTier !== undefined
        ? opts.priorityTier
        : (opts && opts.tier !== undefined
          ? opts.tier
          : (fb && fb.priorityTier !== undefined
            ? fb.priorityTier
            : (fb ? fb.tier : undefined)));
      const parsedTier = rawTier !== undefined ? parsePriorityTier(rawTier) : null;
      const rawPriority = opts && opts.priority !== undefined
        ? opts.priority
        : (fb ? fb.priority : undefined);
      const parsedPriority = parsedTier !== null ? parsedTier : parsePriorityValue(rawPriority);
      const rawLane = opts && opts.lane !== undefined
        ? opts.lane
        : (fb ? fb.lane : undefined);
      const parsedLane = parsedPriority === null ? parsePriorityValue(rawLane) : null;
      const optWarmup = (opts && (opts.warmup === true || opts.isWarmup === true))
        || (fb && (fb.warmup === true || fb.isWarmup === true));
      const semanticPriority = (parsedPriority === null && parsedLane === null)
        ? (isDrawnDemand
          ? PIPELINE_PRIORITY_LANE.DEMAND
          : (optWarmup ? PIPELINE_PRIORITY_LANE.WARMUP : null))
        : null;
      hasExplicitPriority = parsedTier !== null
        || parsedPriority !== null
        || parsedLane !== null
        || semanticPriority !== null;
      priority = resolvePipelinePriority(
        kind,
        parsedPriority !== null ? parsedPriority : (parsedLane !== null ? parsedLane : semanticPriority),
        this.prioritizeGraphics,
      );
    }

    const optAllowSync = opts && opts.allowSyncFallback !== undefined
      ? opts.allowSyncFallback
      : (fb ? fb.allowSyncFallback : undefined);
    const allowSyncFallback = optAllowSync !== false;
    const fallbackDescriptor = (opts && opts.fallbackDescriptor)
      || (fb && fb.fallbackDescriptor)
      || null;
    const bypassQuarantine = (opts && opts.bypassQuarantine === true)
      || (fb && fb.bypassQuarantine === true);
    const noFailRetry = (opts && opts.failRetry === false)
      || (fb && fb.failRetry === false);
    const onStart = (opts && typeof opts.onStart === 'function' ? opts.onStart : null)
      || (fb && typeof fb.onStart === 'function' ? fb.onStart : null);
    const onSettle = (opts && typeof opts.onSettle === 'function' ? opts.onSettle : null)
      || (fb && typeof fb.onSettle === 'function' ? fb.onSettle : null);
    const estimatedWgslBytes = estimateDescriptorWgslBytes(descriptor, opts, fb);
    const isSwapchainTarget = Boolean((opts && (opts.swapchainTarget || opts.isSwapchainPass)) || (fb && (fb.swapchainTarget || fb.isSwapchainPass)));
    if (priorityOverride === null && isDrawnDemand && priority >= PIPELINE_PRIORITY_LANE.DEMAND) {
      _demandProbe.kind = kind;
      _demandProbe.wgslBytes = estimatedWgslBytes;
      _demandProbe.isSwapchainTarget = isSwapchainTarget;
      _demandProbe.priority = priority;
      priority = this._resolveDemandPriority(_demandProbe, opts || fb);
    }
    const megaLimit = this._megaThresholdForKind(kind);
    const isMegaShader = megaLimit !== Infinity && estimatedWgslBytes !== null && estimatedWgslBytes >= megaLimit;

    if (existing && existing.state === PIPELINE_STATUS.PENDING) {
      this._dedupedCount += 1;
      this._coalescedCompiles += 1;
      this._queuedDedupedCount += 1;
      if (existing.job) {
        if (isSwapchainTarget) existing.job.isSwapchainTarget = true;
        if (!noFailRetry && existing.job.noFailRetry) existing.job.noFailRetry = false;
        if (isDrawnDemand) { if (this._pipelineBudget !== null) this._pipelineBudget.stampDemand(existing.job); this._markQueuedJobDrawn(existing.job); }
        if (!existing.job.started && isMegaShader && !existing.job.isMegaShader) {
          this._markQueuedJobMega(existing.job, estimatedWgslBytes);
        }
        if (!existing.job.fallbackDescriptor && fallbackDescriptor) {
          existing.job.fallbackDescriptor = fallbackDescriptor;
        }
        if (existing.kind === kind || hasExplicitPriority) {
          if (this._promoteQueuedJob(existing.job, priority) && isDrawnDemand) {
            this._drawPreemptions += 1;
          }
        }
        if (!existing.job.started && isDemandJob(existing.job)) this._wakePumpForDemand();
      }
      return existing.promise;
    }

    if (this._quarantineFailed && this._maxQuarantined > 0 && !bypassQuarantine) {
      const quarantined = this._findQuarantineRecord(kind, id, dedupeMapKey);
      if (quarantined) {
        this._touchQuarantineRecord(quarantined);
        return Promise.resolve({
          id,
          status: PIPELINE_STATUS.FAILED,
          quarantined: true,
          reason: quarantined.reason,
          error: new Error(`AsyncPipelineCache: pipeline quarantined (${quarantined.reason})`),
          kind,
          generation: this.generation,
          dedupeKey,
          dedupe: false,
          syncFallback: false,
          retried: false,
        });
      }
    }

    let entryResolve;
    const entryPromise = new Promise((res) => {
      entryResolve = res;
    });
    const entry = {
      id,
      kind,
      state: PIPELINE_STATUS.PENDING,
      pipeline: null,
      error: null,
      job: null,
      dedupeKey,
      dedupeMapKey,
      promise: entryPromise,
      resolve: entryResolve,
      _readyPromise: null,
    };
    this._failedEntryIds.delete(id);
    this._entries.set(id, entry);

    if (dedupeMapKey !== null) {
      const shared = this._dedupe.get(dedupeMapKey);
      if (shared && shared.kind === kind) {
        this._stats.dedupeHits += 1;
        this._dedupedCount += 1;
        if (shared.done) {
          this._touchCompletedDedupe(dedupeMapKey);
          this._finishReady(entry, shared.pipeline, true, false, Boolean(shared.retried));
        } else {
          this._coalescedCompiles += 1;
          entry.job = shared;
          shared.ids.add(id);
          if (isSwapchainTarget) shared.isSwapchainTarget = true;
          if (!noFailRetry && shared.noFailRetry) shared.noFailRetry = false;
          if (isDrawnDemand) this._markQueuedJobDrawn(shared);
          if (shared.started) {
            this._inFlightDedupedCount += 1;
          } else {
            this._queuedDedupedCount += 1;
            if (isMegaShader && !shared.isMegaShader) {
              this._markQueuedJobMega(shared, estimatedWgslBytes);
            }
            if (!shared.fallbackDescriptor && fallbackDescriptor) {
              shared.fallbackDescriptor = fallbackDescriptor;
            }
            if (descriptor || fallbackDescriptor || onStart || onSettle) {
              if (shared._waiterSpecs === null) {
                shared._waiterSpecs = new Map();
              }
              shared._waiterSpecs.set(id, {
                descriptor,
                fallbackDescriptor,
                onStart,
                onSettle,
              });
            }
            if (this._promoteQueuedJob(shared, priority) && isDrawnDemand) {
              this._drawPreemptions += 1;
            }
            if (isDemandJob(shared)) this._wakePumpForDemand();
          }
        }
        return entryPromise;
      }
    }

    const job = {
      kind,
      descriptor,
      fallbackDescriptor,
      dedupeKey,
      dedupeMapKey,
      priority,
      drawn: isDrawnDemand,
      demandFrame: isDrawnDemand && this._pipelineBudget !== null ? this._pipelineBudget.currentFrame() : -1,
      wgslBytes: estimatedWgslBytes,
      isMegaShader,
      isSwapchainTarget,
      noFailRetry,
      seq: (this._nextSeq += 1),
      generation: this.generation,
      ownerId: id,
      ids: new Set([id]),
      started: false,
      enqueuedAtMs: this._now(),
      startedAtMs: 0,
      retried: false,
      onStart,
      onSettle,
      _waiterSpecs: null,
      _lifecycleFinished: false,
      _countedMegaInFlight: false,
      _countedSpeculativeInFlight: false,
      _heapIndex: -1,
    };
    entry.job = job;

    const methods = DEVICE_METHODS[kind];
    const device = this.device;
    if (!device || typeof device[methods.async] !== 'function') {
      this._compileSync(job, device, methods, allowSyncFallback);
      return entryPromise;
    }

    if (dedupeMapKey !== null) this._dedupe.set(dedupeMapKey, job);
    if (device.__playgta6WarmList) device.__playgta6WarmList.noteRequestedPipeline(kind, descriptor); // record at request time (pipeline_warm_use.js)
    this._enqueueJob(job);
    if (isDemandJob(job)) this._wakePumpForDemand();
    else this._pump();
    return entryPromise;
  }

  _minPriorityHeapPush(priority) {
    const heap = this._minPriorityHeap;
    let idx = heap.length;
    heap.push(priority);
    while (idx > 0) {
      const parent = (idx - 1) >>> 1;
      if (heap[parent] <= priority) break;
      heap[idx] = heap[parent];
      idx = parent;
    }
    heap[idx] = priority;
  }

  _peekMinQueuedPriority() {
    const heap = this._minPriorityHeap;
    const counts = this._priorityCounts;
    while (heap.length > 0) {
      const top = heap[0];
      if (counts.has(top)) return top;
      const last = heap.pop();
      if (heap.length > 0) {
        let idx = 0;
        const len = heap.length;
        while (true) {
          const left = (idx << 1) + 1;
          if (left >= len) break;
          const right = left + 1;
          const smallest = right < len && heap[right] < heap[left] ? right : left;
          if (last <= heap[smallest]) break;
          heap[idx] = heap[smallest];
          idx = smallest;
        }
        heap[idx] = last;
      }
    }
    return Infinity;
  }

  _trackQueuedPriorityAdd(priority) {
    const prev = this._priorityCounts.get(priority);
    if (prev === undefined) {
      this._priorityCounts.set(priority, 1);
      this._minPriorityHeapPush(priority);
    } else {
      this._priorityCounts.set(priority, prev + 1);
    }
    this._queuedLaneCounts[classifyPriorityLane(priority)] += 1;
    this._queuedTierCounts[classifyPriorityTier(priority)] += 1;
  }

  _trackQueuedPriorityRemove(priority) {
    const prev = this._priorityCounts.get(priority);
    if (prev !== undefined) {
      if (prev <= 1) {
        this._priorityCounts.delete(priority);
      } else {
        this._priorityCounts.set(priority, prev - 1);
      }
    }
    this._queuedLaneCounts[classifyPriorityLane(priority)] -= 1;
    this._queuedTierCounts[classifyPriorityTier(priority)] -= 1;
  }

  _heapSiftUp(idx) {
    const heap = this._queue;
    const job = heap[idx];
    while (idx > 0) {
      const parentIdx = (idx - 1) >>> 1;
      const parent = heap[parentIdx];
      if (!jobHasHigherPriority(job, parent)) break;
      heap[idx] = parent;
      parent._heapIndex = idx;
      idx = parentIdx;
    }
    heap[idx] = job;
    job._heapIndex = idx;
  }

  _heapSiftDown(idx) {
    const heap = this._queue;
    const len = heap.length;
    const job = heap[idx];
    while (true) {
      const left = (idx << 1) + 1;
      if (left >= len) break;
      const right = left + 1;
      let best = left;
      if (right < len && jobHasHigherPriority(heap[right], heap[left])) {
        best = right;
      }
      const bestJob = heap[best];
      if (!jobHasHigherPriority(bestJob, job)) break;
      heap[idx] = bestJob;
      bestJob._heapIndex = idx;
      idx = best;
    }
    heap[idx] = job;
    job._heapIndex = idx;
  }

  _trackQueuedJobFlagsAdd(job) {
    if (isFairComputeJob(job)) this._queuedFairComputeCount += 1;
    if (isDemandFairComputeJob(job)) this._queuedDemandFairComputeCount += 1;
    if (isFairRenderJob(job)) this._queuedFairRenderCount += 1;
    if (isDemandFairRenderJob(job)) this._queuedDemandFairRenderCount += 1;
    if (job.isMegaShader) this._queuedMegaCount += 1;
    if (isCriticalMegaJob(job)) this._queuedCriticalMegaCount += 1;
    if (isDemandJob(job)) this._queuedDemandCount += 1;
    if (isDemandNonMegaJob(job)) this._queuedDemandNonMegaCount += 1;
  }

  _trackQueuedJobFlagsRemove(job) {
    if (isFairComputeJob(job) && this._queuedFairComputeCount > 0) this._queuedFairComputeCount -= 1;
    if (isDemandFairComputeJob(job) && this._queuedDemandFairComputeCount > 0) this._queuedDemandFairComputeCount -= 1;
    if (isFairRenderJob(job) && this._queuedFairRenderCount > 0) this._queuedFairRenderCount -= 1;
    if (isDemandFairRenderJob(job) && this._queuedDemandFairRenderCount > 0) this._queuedDemandFairRenderCount -= 1;
    if (job.isMegaShader && this._queuedMegaCount > 0) this._queuedMegaCount -= 1;
    if (isCriticalMegaJob(job) && this._queuedCriticalMegaCount > 0) this._queuedCriticalMegaCount -= 1;
    if (isDemandJob(job) && this._queuedDemandCount > 0) this._queuedDemandCount -= 1;
    if (isDemandNonMegaJob(job) && this._queuedDemandNonMegaCount > 0) this._queuedDemandNonMegaCount -= 1;
  }

  _heapPop() {
    const heap = this._queue;
    const len = heap.length;
    if (len === 0) return null;
    const top = heap[0];
    top._heapIndex = -1;
    const last = heap.pop();
    if (len > 1) {
      heap[0] = last;
      last._heapIndex = 0;
      this._heapSiftDown(0);
    }
    this._trackQueuedPriorityRemove(top.priority);
    this._trackQueuedJobFlagsRemove(top);
    if (heap.length === 0) {
      this._minPriorityHeap.length = 0;
    }
    return top;
  }

  _removeQueuedJob(job) {
    const idx = job._heapIndex;
    const heap = this._queue;
    if (idx < 0 || idx >= heap.length || heap[idx] !== job) return false;
    job._heapIndex = -1;
    const last = heap.pop();
    if (idx < heap.length) {
      heap[idx] = last;
      last._heapIndex = idx;
      const parentIdx = (idx - 1) >>> 1;
      if (idx > 0 && jobHasHigherPriority(last, heap[parentIdx])) {
        this._heapSiftUp(idx);
      } else {
        this._heapSiftDown(idx);
      }
    }
    this._trackQueuedPriorityRemove(job.priority);
    this._trackQueuedJobFlagsRemove(job);
    if (heap.length === 0) {
      this._minPriorityHeap.length = 0;
    }
    return true;
  }

  _enqueueJob(job) {
    const promotedAhead = this._queue.length > 0 && job.priority > this._peekMinQueuedPriority();
    const idx = this._queue.length;
    this._queue.push(job);
    job._heapIndex = idx;
    this._heapSiftUp(idx);
    this._trackQueuedPriorityAdd(job.priority);
    this._trackQueuedJobFlagsAdd(job);
    if (promotedAhead) {
      this._priorityPromotions += 1;
      if (job.drawn) {
        this._drawPreemptions += 1;
      }
    }
    if (this._queue.length > this._stats.peakQueueDepth) {
      this._stats.peakQueueDepth = this._queue.length;
    }
  }

  _markQueuedJobDrawn(job) {
    if (!job || job.drawn === true) return;
    const isQueued =
      !job.started &&
      job._heapIndex >= 0 &&
      job._heapIndex < this._queue.length &&
      this._queue[job._heapIndex] === job;
    if (isQueued) this._trackQueuedJobFlagsRemove(job);
    job.drawn = true;
    if (isQueued) this._trackQueuedJobFlagsAdd(job);
  }

  _markQueuedJobMega(job, wgslBytes) {
    if (!job || job.started || job.isMegaShader) return;
    const isQueued =
      job._heapIndex >= 0 &&
      job._heapIndex < this._queue.length &&
      this._queue[job._heapIndex] === job;
    if (isQueued) this._trackQueuedJobFlagsRemove(job);
    job.isMegaShader = true;
    if (wgslBytes !== null) {
      job.wgslBytes = wgslBytes;
    }
    if (isQueued) this._trackQueuedJobFlagsAdd(job);
  }

  _promoteQueuedJob(job, newPriority) {
    if (!job || job.started || !hasFinitePriority(newPriority) || newPriority <= job.priority) return false;
    const currentIndex = job._heapIndex;
    if (currentIndex < 0 || currentIndex >= this._queue.length || this._queue[currentIndex] !== job) return false;
    this._trackQueuedPriorityRemove(job.priority);
    this._trackQueuedJobFlagsRemove(job);
    job.priority = newPriority;
    this._trackQueuedPriorityAdd(newPriority);
    this._trackQueuedJobFlagsAdd(job);
    this._heapSiftUp(currentIndex);
    this._priorityPromotions += 1;
    this._queuedPromotions += 1;
    return true;
  }

  _hasEligibleFairComputeForRenderPriority(renderPriority) {
    if (renderPriority > DEFAULT_PIPELINE_PRIORITY.render) {
      return this._queuedDemandFairComputeCount > 0;
    }
    return this._queuedFairComputeCount > 0;
  }

  _hasEligibleFairRenderForComputePriority(computePriority) {
    if (computePriority > DEFAULT_PIPELINE_PRIORITY.render) {
      return this._queuedDemandFairRenderCount > 0;
    }
    return this._queuedFairRenderCount > 0;
  }

  _pickFairCandidate(heap, priority, pickCompute) {
    const requireDemand = priority > DEFAULT_PIPELINE_PRIORITY.render;
    const avail = pickCompute
      ? (requireDemand ? this._queuedDemandFairComputeCount : this._queuedFairComputeCount)
      : (requireDemand ? this._queuedDemandFairRenderCount : this._queuedFairRenderCount);
    if (avail <= 0) return null;
    const quotaReached = pickCompute
      ? (this._maxConsecutiveRendersBeforeCompute > 0 && this._consecutiveRenderDispatches >= this._maxConsecutiveRendersBeforeCompute)
      : (this._maxConsecutiveComputesBeforeRender > 0 && this._consecutiveComputeDispatches >= this._maxConsecutiveComputesBeforeRender);
    const otherPassedOver = pickCompute
      ? (this._maxConsecutiveComputesBeforeRender > 0 && this._consecutiveComputeDispatches >= this._maxConsecutiveComputesBeforeRender)
      : (this._maxConsecutiveRendersBeforeCompute > 0 && this._consecutiveRenderDispatches >= this._maxConsecutiveRendersBeforeCompute);
    const canAgeBoost = !quotaReached && !otherPassedOver && this._computeStarvationMs > 0;
    if (!quotaReached && !canAgeBoost) return null;
    const now = canAgeBoost ? this._now() : 0;
    let best = null;
    for (let i = 0; i < heap.length; i += 1) {
      const cand = heap[i];
      if (!(pickCompute ? isFairComputeJob(cand) : isFairRenderJob(cand))) continue;
      if (requireDemand && !isDemandJob(cand)) continue;
      if (!quotaReached && (now - cand.enqueuedAtMs) < this._computeStarvationMs) continue;
      if (best === null || jobHasHigherPriority(cand, best)) best = cand;
    }
    return best;
  }

  _updateFairRenderCounter(job) {
    if (!job) return;
    if (job.kind === PIPELINE_KIND.COMPUTE) {
      this._consecutiveRenderDispatches = 0;
      this._consecutiveComputeDispatches =
        !job.isMegaShader && this.prioritizeGraphics && this._hasEligibleFairRenderForComputePriority(job.priority)
          ? this._consecutiveComputeDispatches + 1
          : 0;
    } else if (job.kind === PIPELINE_KIND.RENDER) {
      this._consecutiveComputeDispatches = 0;
      this._consecutiveRenderDispatches =
        !job.isMegaShader && this.prioritizeGraphics && this._hasEligibleFairComputeForRenderPriority(job.priority)
          ? this._consecutiveRenderDispatches + 1
          : 0;
    }
  }

  _maybePickSymmetricFairCounterpart(heap, chosen) {
    if (!this.prioritizeGraphics || !chosen || chosen.isMegaShader) return null;
    const pickCompute = chosen.kind === PIPELINE_KIND.RENDER && this._hasEligibleFairComputeForRenderPriority(chosen.priority);
    const pickRender = !pickCompute && chosen.kind === PIPELINE_KIND.COMPUTE && this._hasEligibleFairRenderForComputePriority(chosen.priority);
    if (!pickCompute && !pickRender) return null;
    const best = this._pickFairCandidate(heap, chosen.priority, pickCompute);
    if (best === null) return null;
    this._removeQueuedJob(best);
    this._updateFairRenderCounter(best);
    if (pickCompute) this._computeStarvationBoosts += 1;
    return best;
  }

  _pickBestNonMegaJob(heap) {
    let bestNonMega = null;
    for (let i = 0; i < heap.length; i += 1) {
      const cand = heap[i];
      if (cand.isMegaShader) continue;
      if (bestNonMega === null || jobHasHigherPriority(cand, bestNonMega)) {
        bestNonMega = cand;
      }
    }
    if (bestNonMega === null) return null;
    const fair = this._maybePickSymmetricFairCounterpart(heap, bestNonMega);
    if (fair !== null) return fair;
    this._removeQueuedJob(bestNonMega);
    this._updateFairRenderCounter(bestNonMega);
    return bestNonMega;
  }

  _pickBestDemandJob(heap, nonMegaOnly = false, deferMegaCompute = false, freshOnly = false) {
    const forceCritMega = !nonMegaOnly && this._queuedCriticalMegaCount > 0 && this._criticalMegaBypassBoundReached();
    const preferNonMega = nonMegaOnly || (!forceCritMega && this._queuedDemandNonMegaCount > 0);
    const budget = freshOnly ? this._pipelineBudget : null;
    let bestDemand = null, bestCritMega = null;
    for (let i = 0; i < heap.length; i += 1) {
      const cand = heap[i];
      if (!isDemandJob(cand) || (budget !== null && !budget.isFreshDemand(cand)) || (deferMegaCompute && isMegaComputeJob(cand))) continue;
      if (forceCritMega && isCriticalMegaJob(cand) && (bestCritMega === null || jobHasHigherPriority(cand, bestCritMega))) bestCritMega = cand;
      if (cand.isMegaShader && (preferNonMega || this._megaBlocked())) continue;
      if (bestDemand === null || jobHasHigherPriority(cand, bestDemand)) bestDemand = cand;
    }
    if (bestCritMega !== null && (!bestDemand || !bestDemand.isSwapchainTarget)) {
      if (this._megaBlocked()) return null;
      bestDemand = bestCritMega;
    }
    if (bestDemand === null) return null;
    const fair = !bestDemand.isMegaShader && budget === null ? this._maybePickSymmetricFairCounterpart(heap, bestDemand) : null;
    const picked = fair !== null ? fair : bestDemand;
    if (fair === null) { this._removeQueuedJob(picked); this._updateFairRenderCounter(picked); }
    if (picked.isMegaShader) this._criticalMegaBypasses = 0;
    else if (!nonMegaOnly && this._queuedCriticalMegaCount > 0 && !picked.isSwapchainTarget) this._criticalMegaBypasses += 1;
    return picked;
  }

  _pickNextJob() {
    const heap = this._queue;
    if (heap.length === 0) return null;
    const deferMegaCompute = this._queuedMegaCount > 0 && this._shouldDeferMegaCompute();

    if (this._pipelineBudget !== null && this._pipelineBudget.shouldHold(this)) return this._queuedDemandCount > 0 ? this._pickBestDemandJob(heap, false, deferMegaCompute, true) : null;

    const lazyHold = this._lazyPso !== null && this._lazyPso.holdSpeculative(this);
    if (lazyHold || this._speculativeInFlight >= this._maxSpeculativeConcurrent) {
      if (this._queuedDemandCount <= 0) return null;
      const top = heap[0];
      if (this._megaBlocked() && top && isCriticalMegaJob(top) && !deferMegaCompute && this._queuedDemandNonMegaCount <= 0) return null;
      return this._pickBestDemandJob(heap, false, deferMegaCompute);
    }

    if (deferMegaCompute && isMegaComputeJob(heap[0])) {
      if (this._queuedDemandNonMegaCount > 0) return this._pickBestDemandJob(heap, true, true);
      if (this._queuedMegaCount < heap.length) return this._pickBestNonMegaJob(heap);
      if (this._megaBlocked()) return null;
      let bestRenderMega = null;
      for (let i = 0; i < heap.length; i += 1) {
        const cand = heap[i];
        if (!isMegaComputeJob(cand) && (bestRenderMega === null || jobHasHigherPriority(cand, bestRenderMega))) bestRenderMega = cand;
      }
      if (bestRenderMega === null) return null;
      this._removeQueuedJob(bestRenderMega);
      this._updateFairRenderCounter(bestRenderMega);
      this._criticalMegaBypasses = 0;
      return bestRenderMega;
    }

    if (this._queuedMegaCount > 0) {
      const top = heap[0];
      const hasNonMega = this._queuedMegaCount < heap.length;
      if (this._megaBlocked()) {
        if (!hasNonMega) return null;
        if (top && isCriticalMegaJob(top)) {
          if (this._queuedDemandNonMegaCount > 0 && !this._criticalMegaBypassBoundReached()) {
            this._criticalMegaBypasses += 1;
            return this._pickBestDemandJob(heap, true, deferMegaCompute);
          }
          return null;
        }
        if (top && top.isMegaShader) return this._pickBestNonMegaJob(heap);
      } else if (hasNonMega && top && top.isMegaShader) {
        if (!isCriticalMegaJob(top)) {
          const picked = this._pickBestNonMegaJob(heap);
          if (picked !== null) return picked;
        } else if (this._queuedDemandNonMegaCount > 0 && !this._criticalMegaBypassBoundReached()) {
          const picked = this._pickBestDemandJob(heap, true, deferMegaCompute);
          if (picked !== null) {
            this._criticalMegaBypasses += 1;
            return picked;
          }
        }
      } else if (this._queuedCriticalMegaCount > 0 && top && !top.isMegaShader && !top.isSwapchainTarget) {
        if (this._criticalMegaBypassBoundReached()) {
          if (this._megaBlocked()) return null;
          let bestCritMega = null;
          for (let i = 0; i < heap.length; i += 1) {
            const c = heap[i];
            if (isCriticalMegaJob(c) && (!deferMegaCompute || !isMegaComputeJob(c)) && (bestCritMega === null || jobHasHigherPriority(c, bestCritMega))) bestCritMega = c;
          }
          if (bestCritMega !== null) {
            this._removeQueuedJob(bestCritMega);
            this._updateFairRenderCounter(bestCritMega);
            this._criticalMegaBypasses = 0;
            return bestCritMega;
          }
        } else {
          this._criticalMegaBypasses += 1;
        }
      }
    }

    if (this.prioritizeGraphics) {
      const fair = this._maybePickSymmetricFairCounterpart(heap, heap[0]);
      if (fair !== null) return fair;
    }
    const job = this._heapPop();
    this._updateFairRenderCounter(job);
    if (job && job.isMegaShader) this._criticalMegaBypasses = 0;
    return job;
  }

  /** A mega job waits for idle slots, or with the slot policy's mega lane only for a running mega. */
  _megaBlocked() { return this._slotPolicy !== null && this._slotPolicy.megaLane ? this._megaInFlight > 0 : this._inFlight > 0; }

  _criticalMegaBypassBoundReached() {
    return this._maxCriticalMegaBypasses > 0 && this._criticalMegaBypasses >= this._maxCriticalMegaBypasses;
  }

  _getQueuedLaneBreakdown() {
    const c = this._queuedLaneCounts;
    return {
      urgent: c.urgent,
      high: c.high,
      normal: c.normal,
      low: c.low,
      background: c.background,
    };
  }

  _getQueuedPriorityBreakdown() {
    const c = this._queuedTierCounts;
    return {
      critical: c.critical,
      high: c.high,
      normal: c.normal,
      background: c.background,
    };
  }

  _touchReadyEntry(id) {
    if (this._readyLruMruId === id) return;
    if (this._readyLruIds.delete(id)) {
      this._readyLruIds.add(id);
      this._readyLruMruId = id;
    }
  }

  _evictReadyPipelinesIfNeeded(protectedId) {
    if (this._maxCachedPipelines === Infinity) return;
    while (this._readyLruIds.size > this._maxCachedPipelines) {
      let evictId;
      for (const candidateId of this._readyLruIds) {
        if (candidateId !== protectedId) {
          evictId = candidateId;
          break;
        }
      }
      if (evictId === undefined) break;
      this._readyLruIds.delete(evictId);
      if (this._readyLruMruId === evictId) {
        this._readyLruMruId = undefined;
      }
      const evicted = this._entries.get(evictId);
      if (!evicted || evicted.state !== PIPELINE_STATUS.READY) continue;
      this._entries.delete(evictId);
      if (evicted.dedupeMapKey !== null) {
        const rec = this._dedupe.get(evicted.dedupeMapKey);
        if (rec && rec.done === true) {
          if (rec.refCount > 0) rec.refCount -= 1;
          if (rec.refCount <= 0) {
            this._dedupe.delete(evicted.dedupeMapKey);
            if (this._completedDedupeKeys.delete(evicted.dedupeMapKey) && this._completedDedupeMruKey === evicted.dedupeMapKey) {
              this._completedDedupeMruKey = undefined;
            }
          }
        }
      }
      evicted.pipeline = null;
      evicted._readyPromise = null;
      evicted.promise = null;
      evicted.job = null;
      this._pipelineEvictions += 1;
    }
  }

  _trackFailedEntry(id) {
    this._failedEntryIds.delete(id);
    this._failedEntryIds.add(id);
    while (this._failedEntryIds.size > this._maxFailedEntries) {
      const oldestId = this._failedEntryIds.values().next().value;
      if (oldestId === undefined) break;
      this._failedEntryIds.delete(oldestId);
      const existing = this._entries.get(oldestId);
      if (existing && existing.state === PIPELINE_STATUS.FAILED) {
        this._entries.delete(oldestId);
      }
    }
  }

  _touchCompletedDedupe(dedupeMapKey) {
    if (this._completedDedupeMruKey === dedupeMapKey) return;
    if (this._completedDedupeKeys.delete(dedupeMapKey)) {
      this._completedDedupeKeys.add(dedupeMapKey);
      this._completedDedupeMruKey = dedupeMapKey;
    }
  }

  _setCompletedDedupe(dedupeMapKey, kind, pipeline, retried = false) {
    if (this._maxCompletedDedupeEntries === 0) {
      const existing = this._dedupe.get(dedupeMapKey);
      if (existing && !existing.done) {
        this._dedupe.delete(dedupeMapKey);
      }
      return;
    }
    this._dedupe.set(dedupeMapKey, { kind, done: true, pipeline, retried: Boolean(retried), refCount: 0 });
    if (this._completedDedupeMruKey !== dedupeMapKey) {
      this._completedDedupeKeys.delete(dedupeMapKey);
      this._completedDedupeKeys.add(dedupeMapKey);
      this._completedDedupeMruKey = dedupeMapKey;
    }
    while (this._completedDedupeKeys.size > this._maxCompletedDedupeEntries) {
      const oldestKey = this._completedDedupeKeys.values().next().value;
      if (oldestKey === undefined) break;
      this._completedDedupeKeys.delete(oldestKey);
      if (this._completedDedupeMruKey === oldestKey) {
        this._completedDedupeMruKey = undefined;
      }
      const rec = this._dedupe.get(oldestKey);
      if (rec && rec.done === true) {
        this._dedupe.delete(oldestKey);
        this._dedupeEvictions += 1;
      }
    }
  }

  _finishJobLifecycle(job) {
    if (!job || job._lifecycleFinished) return;
    if (this._watchdog) this._watchdog.trackEnd(job);
    job._lifecycleFinished = true;
    job._countedMegaInFlight = false;
    job._countedSpeculativeInFlight = false;
    job.descriptor = null;
    job.fallbackDescriptor = null;
    job._waiterSpecs = null;
    const onSettle = job.onSettle;
    job.onStart = null;
    job.onSettle = null;
    if (typeof onSettle === 'function') {
      try {
        onSettle(job.ownerId);
      } catch (_) {
        // Lifecycle cleanup callback must never break the compile pump.
      }
    }
  }

  _compileSync(job, device, methods, allowSyncFallback) {
    try {
      if (!device || !allowSyncFallback || typeof device[methods.sync] !== 'function') {
        const reason = !device
          ? 'AsyncPipelineCache: no GPU device'
          : `AsyncPipelineCache: device has no ${methods.async}` +
            (allowSyncFallback ? ` or ${methods.sync}` : ' and allowSyncFallback is false');
        this._completeJob(job, null, new Error(reason), false);
        return;
      }
      if (typeof job.onStart === 'function') {
        const startHook = job.onStart;
        job.onStart = null;
        let startRes;
        try {
          startRes = startHook(job.ownerId, job.ids.size);
        } catch (err) {
          this._completeJob(job, null, toError(err), true);
          return;
        }
        if (startRes && typeof startRes === 'object') {
          if (startRes.cancel === true) {
            this._completeJob(job, null, new Error('AsyncPipelineCache: pipeline compile cancelled'), true);
            return;
          }
          if (startRes.descriptor !== undefined) job.descriptor = startRes.descriptor;
          if (startRes.fallbackDescriptor !== undefined) job.fallbackDescriptor = startRes.fallbackDescriptor;
        }
      }
      this._stats.syncFallbacks += 1;
      let pipeline = null;
      let error = null;
      try {
        pipeline = device[methods.sync](job.descriptor);
      } catch (err) {
        error = toError(err);
        const deviceLost = isDeviceLostError(error);
        if (deviceLost) {
          this._deviceLostRejections += 1;
        } else if (job.fallbackDescriptor) {
          job.retried = true;
          this._stats.autoLayoutRetries += 1;
          try {
            pipeline = device[methods.sync](job.fallbackDescriptor);
            error = null;
          } catch (retryErr) {
            error = toError(retryErr);
            if (isDeviceLostError(error)) {
              this._deviceLostRejections += 1;
            }
          }
        }
      }
      if (!error && (pipeline === null || pipeline === undefined)) {
        error = new Error(`AsyncPipelineCache: ${methods.sync} returned no pipeline`);
      }
      if (!error && job.dedupeMapKey !== null) {
        this._setCompletedDedupe(job.dedupeMapKey, job.kind, pipeline, job.retried);
      }
      this._completeJob(job, pipeline, error, true);
    } finally {
      this._finishJobLifecycle(job);
    }
  }

  /**
   * #2419 computeNoSkip: compile pending pipeline `id` right now instead of letting the dispatches
   * (or draws) that need it be skipped. A queued job leaves the queue and compiles with the
   * synchronous device method (its waiters settle as usual); a job already in flight is duplicated
   * synchronously from its descriptor. A job whose onStart hook must first await a shader starts
   * asynchronously ahead of the queue instead ('started').
   * `validation` is the popErrorScope() promise of the synchronous create (sync creation reports an
   * explicit-layout mismatch there instead of throwing); `fallbackDescriptor` is the layout:'auto'
   * retry the async path would have used.
   * @returns {{ status: 'ready', pipeline: object, retried: boolean, validation: Promise<unknown> | null,
   *   fallbackDescriptor: object | null } | { status: 'started' | 'unavailable' }}
   */
  compileNowSync(id, kind = null) {
    const entry = this._entries.get(id);
    const device = this.device;
    const job = entry && entry.state === PIPELINE_STATUS.PENDING ? entry.job : null;
    const methods = job ? DEVICE_METHODS[job.kind] : null;
    if (!job || (kind !== null && entry.kind !== kind) || !device || typeof device[methods.sync] !== 'function') {
      this._nowStats.unavailable += 1;
      return NOW_UNAVAILABLE;
    }
    const scoped = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    if (job.started) {
      const descriptor = job.descriptor || job.fallbackDescriptor;
      if (!descriptorModulesAttached(descriptor)) return NOW_STARTED;
      if (scoped) device.pushErrorScope('validation');
      let pipeline = null;
      try {
        pipeline = device[methods.sync](descriptor);
      } catch (_) {
        pipeline = null;
      }
      const validation = scoped ? device.popErrorScope() : null;
      if (!pipeline) return NOW_STARTED;
      this._nowStats.inFlightDuplicates += 1;
      const fallbackDescriptor = job.descriptor ? job.fallbackDescriptor || null : null;
      return { status: 'ready', pipeline, retried: !job.descriptor, validation, fallbackDescriptor };
    }
    this._removeQueuedJob(job);
    job.started = true;
    job.startedAtMs = this._now();
    let fallbackDescriptor = job.fallbackDescriptor || null;
    if (typeof job.onStart === 'function') {
      const startHook = job.onStart;
      job.onStart = null;
      let startRes;
      try {
        startRes = startHook(job.ownerId, job.ids.size);
      } catch (err) {
        startRes = Promise.reject(err);
      }
      if (startRes && typeof startRes.then === 'function') {
        this._inFlight += 1;
        job._slotHeld = true;
        if (this._watchdog) this._watchdog.trackStart(this, job);
        this._nowStats.startedAsync += 1;
        startRes.then(
          (resolved) => this._continueStartedJob(job, resolved),
          (err) => this._onSettled(job, null, toError(err)),
        );
        return NOW_STARTED;
      }
      if (startRes && typeof startRes === 'object' && startRes.fallbackDescriptor !== undefined) {
        fallbackDescriptor = startRes.fallbackDescriptor || null;
      }
      // _compileSync applies the hook result (cancel / built descriptor) itself.
      job.onStart = () => startRes;
    }
    if (scoped) device.pushErrorScope('validation');
    this._compileSync(job, device, methods, true);
    const validation = scoped ? device.popErrorScope() : null;
    this._checkIdle();
    if (entry.state !== PIPELINE_STATUS.READY || !entry.pipeline) {
      this._nowStats.unavailable += 1;
      return NOW_UNAVAILABLE;
    }
    this._nowStats.syncCompiles += 1;
    const retried = job.retried === true;
    return { status: 'ready', pipeline: entry.pipeline, retried, validation, fallbackDescriptor: retried ? null : fallbackDescriptor };
  }

  /** #2419 compileNowSync counters. */
  getNowCompileStats() {
    return { ...this._nowStats };
  }

  /** lazy_pso_compile.js wake-up at the end of its idle window (ignored after a device reset). */
  pumpLazy(generation) {
    if (generation !== this.generation || this._queue.length === 0) return;
    this._pump();
    this._checkIdle();
  }

  setHasPendingGraphicsWork(fn) {
    this._hasPendingGraphicsWork = typeof fn === 'function' ? fn : null;
    if (!this._shouldDeferMegaCompute() && this._queue.length > 0) {
      this._clearMegaComputeDeferTimer();
      this._pump();
      this._checkIdle();
    }
  }

  _megaThresholdForKind(kind) {
    return kind === PIPELINE_KIND.COMPUTE ? this.megaComputeWgslBytes : this.megaShaderWgslBytes;
  }

  _shouldDeferMegaCompute() {
    const pred = this._hasPendingGraphicsWork;
    if (typeof pred !== 'function') return false;
    try { return Boolean(pred()); } catch (_) { return false; }
  }

  _clearMegaComputeDeferTimer() {
    if (this._megaComputeDeferTimer === null) return;
    const timer = this._megaComputeDeferTimer;
    this._megaComputeDeferTimer = null;
    const clearFn = this._clearTimeoutFn;
    if (typeof clearFn === 'function') { try { clearFn(timer); } catch (_) {} }
  }

  _scheduleMegaComputeDeferRetry() {
    if (this._megaComputeDeferTimer !== null) return;
    const scheduleFn = this._setTimeoutFn;
    if (typeof scheduleFn !== 'function') return;
    const gen = this.generation;
    this._megaComputeDeferTimer = scheduleFn(() => {
      this._megaComputeDeferTimer = null;
      if (gen !== this.generation) return;
      this._pump();
      this._checkIdle();
    }, this._deferStartRetryMs);
  }

  notifyExternalReady() {
    let wake = false;
    if (this._pumpTimer !== null && this._pumpTimerIsDefer) {
      this._clearPumpTimer();
      wake = true;
    } else if (this._megaComputeDeferTimer !== null) {
      this._clearMegaComputeDeferTimer();
      wake = true;
    } else if (this._inFlight === 0 && this._queuedMegaCount > 0) {
      wake = true;
    }
    if (wake && this._queue.length > 0) {
      this._pump();
      this._checkIdle();
    }
  }

  _clearPumpTimer() {
    this._clearMegaComputeDeferTimer();
    if (this._pumpTimer !== null) {
      const timer = this._pumpTimer;
      this._pumpTimer = null;
      this._pumpTimerIsDefer = false;
      const clearFn = this._clearTimeoutFn;
      if (typeof clearFn === 'function') { try { clearFn(timer); } catch (_) {} }
    }
    this._pacingUntilMs = 0;
    this._deferStartSinceMs = 0;
  }

  _shouldDeferCompileStart() {
    const pred = this._shouldDeferStart;
    if (typeof pred !== 'function') return false;
    let defer = false;
    try { defer = Boolean(pred()); } catch (_) { defer = false; }
    if (!defer) {
      this._deferStartSinceMs = 0;
      return false;
    }
    const now = this._now();
    if (this._deferStartSinceMs === 0) {
      this._deferStartSinceMs = now;
    }
    const bound = this._slotPolicy !== null ? this._slotPolicy.deferBoundMs(this, this._maxDeferStartMs) : this._maxDeferStartMs;
    if (bound > 0 && now - this._deferStartSinceMs >= bound) {
      // Safety bound: never starve pipeline compiles forever if an external predicate sticks.
      // Leave _deferStartSinceMs intact until the current _pump() pass finishes filling slots.
      return false;
    }
    return true;
  }

  _scheduleDeferRetryTimer() {
    if (this._pumpTimer !== null) return;
    const scheduleFn = this._setTimeoutFn;
    if (typeof scheduleFn !== 'function') return;
    const gen = this.generation;
    this._pumpTimerIsDefer = true;
    this._externalDeferYields += 1;
    this._pumpTimer = scheduleFn(() => {
      this._pumpTimer = null;
      this._pumpTimerIsDefer = false;
      if (gen !== this.generation) return;
      this._pump();
      this._checkIdle();
    }, this._deferStartRetryMs);
  }

  _computeInterCompileDelayMs(elapsedMs) {
    const base = this._interCompileYieldMs;
    const slow = this._slowCompileYieldMs;
    if (base <= 0 && slow <= 0) return 0;
    // Never stall active DEMAND backlog behind inter-compile or slow-compile speculative pacing.
    if (this._queuedDemandCount > 0 && this._inFlight < this._concurrencyLimit) return 0;
    if (slow > base && elapsedMs >= this._slowCompileThresholdMs && this._queuedDemandCount <= 0) return slow;
    return base;
  }

  _schedulePacedPump(elapsedMs) {
    const delayMs = this._computeInterCompileDelayMs(elapsedMs);
    const scheduleFn = this._setTimeoutFn;
    if (delayMs <= 0 || typeof scheduleFn !== 'function') {
      this._pump();
      return;
    }
    if (this._pumpTimer !== null) {
      return;
    }
    const gen = this.generation;
    this._pacingUntilMs = this._now() + delayMs;
    this._pumpTimerIsDefer = false;
    this._interCompileYields += 1;
    // Call scheduleFn unbound (not `this._setTimeoutFn(...)`) so Web Worker / Window
    // `setTimeout` never throws `TypeError: Illegal invocation`.
    this._pumpTimer = scheduleFn(() => {
      this._pumpTimer = null;
      this._pumpTimerIsDefer = false;
      this._pacingUntilMs = 0;
      if (gen !== this.generation) return;
      this._pump();
      this._checkIdle();
    }, delayMs);
  }

  _pump() {
    if (this._lazyPso !== null) this._lazyPso.observe(this);
    if (this._pumpTimer !== null) return;
    let deferBypassed = false;
    try {
      while (this._inFlight < this._concurrencyLimit && (this._megaInFlight === 0 || (this._slotPolicy !== null && this._slotPolicy.megaLane)) && this._queue.length > 0) {
        if (!deferBypassed) {
          if (this._shouldDeferCompileStart()) {
            this._scheduleDeferRetryTimer();
            break;
          }
          if (this._deferStartSinceMs !== 0) {
            deferBypassed = true;
          }
        }
        const job = this._pickNextJob();
        if (!job) {
          if (this._inFlight === 0 && this._queuedMegaCount > 0 && this._shouldDeferMegaCompute()) {
            this._scheduleMegaComputeDeferRetry();
          }
          break;
        }
        job.started = true;
        job.startedAtMs = this._now();
        const queueWaitMs = Math.max(0, job.startedAtMs - job.enqueuedAtMs);
        this._startedJobCount += 1;
        this._totalQueueWaitMs += queueWaitMs;
        if (queueWaitMs > this._maxQueueWaitMs) {
          this._maxQueueWaitMs = queueWaitMs;
        }
        this._inFlight += 1;
        job._slotHeld = true;
        if (!isDemandJob(job)) {
          job._countedSpeculativeInFlight = true;
          this._speculativeInFlight += 1;
        }
        if (job.isMegaShader) {
          job._countedMegaInFlight = true;
          this._megaInFlight += 1;
          this._megaShaderCompiles += 1;
        }
        if (this._watchdog) this._watchdog.trackStart(this, job);
        if (this._inFlight > this._peakInFlightCompiles) {
          this._peakInFlightCompiles = this._inFlight;
        }
        if (typeof job.onStart === 'function') {
          const startHook = job.onStart;
          job.onStart = null;
          let startRes;
          try {
            startRes = startHook(job.ownerId, job.ids.size);
          } catch (err) {
            this._onSettled(job, null, toError(err));
            continue;
          }
          if (startRes && typeof startRes.then === 'function') {
            startRes.then(
              (resolved) => this._continueStartedJob(job, resolved),
              (err) => {
                this._onSettled(job, null, toError(err));
              },
            );
            continue;
          }
          if (startRes && typeof startRes === 'object') {
            if (startRes.cancel === true) {
              this._abortStartedJob(job);
              continue;
            }
            if (startRes.descriptor !== undefined) job.descriptor = startRes.descriptor;
            if (startRes.fallbackDescriptor !== undefined) {
              job.fallbackDescriptor = startRes.fallbackDescriptor;
            }
          }
          if (!job.descriptor) {
            this._abortStartedJob(job);
            continue;
          }
        }
        this._issue(job, job.descriptor);
      }
    } finally {
      if (deferBypassed) {
        this._deferStartSinceMs = 0;
      }
    }
    if (this._queue.length === 0) this._clearMegaComputeDeferTimer();
  }

  /** Issues a started job once its asynchronous onStart hook resolved. */
  _continueStartedJob(job, resolved) {
    if (job.generation !== this.generation || job._lifecycleFinished) {
      if (job.generation !== this.generation) {
        this._stats.discardedStale += 1;
      }
      this._finishJobLifecycle(job);
      return;
    }
    if (job.ids.size === 0) {
      this._abortStartedJob(job);
      return;
    }
    if (resolved && typeof resolved === 'object') {
      if (resolved.cancel === true) {
        this._abortStartedJob(job);
        return;
      }
      if (resolved.descriptor !== undefined) job.descriptor = resolved.descriptor;
      if (resolved.fallbackDescriptor !== undefined) {
        job.fallbackDescriptor = resolved.fallbackDescriptor;
      }
    }
    if (!job.descriptor) {
      this._abortStartedJob(job);
      return;
    }
    this._issue(job, job.descriptor);
  }

  _releaseJobSlot(job) {
    if (job.generation !== this.generation || !job._slotHeld) return;
    job._slotHeld = false;
    if (this._inFlight > 0) this._inFlight -= 1;
    if (job._countedMegaInFlight) {
      job._countedMegaInFlight = false;
      if (this._megaInFlight > 0) this._megaInFlight -= 1;
    }
    if (job._countedSpeculativeInFlight) {
      job._countedSpeculativeInFlight = false;
      if (this._speculativeInFlight > 0) this._speculativeInFlight -= 1;
    }
  }

  _abortStartedJob(job) {
    this._releaseJobSlot(job);
    if (job.generation === this.generation) {
      if (job.dedupeMapKey !== null && this._dedupe.get(job.dedupeMapKey) === job) {
        this._dedupe.delete(job.dedupeMapKey);
      }
      for (const id of job.ids) {
        const entry = this._entries.get(id);
        if (entry && entry.job === job && entry.state === PIPELINE_STATUS.PENDING) {
          this._entries.delete(id);
          entry.job = null;
          const resolve = entry.resolve;
          entry.resolve = null;
          if (resolve) resolve({ id, status: PIPELINE_STATUS.DELETED });
        }
      }
    }
    this._finishJobLifecycle(job);
    if (job.generation === this.generation) {
      this._pump();
      this._checkIdle();
    }
  }

  _recordCompileLatency(elapsedMs) {
    const sample = Number.isFinite(elapsedMs) && elapsedMs >= 0 ? elapsedMs : 0;
    this._latencyRing[this._latencyRingHead] = sample;
    this._latencyRingHead = (this._latencyRingHead + 1) % this._latencyRingSize;
    if (this._latencyRingCount < this._latencyRingSize) {
      this._latencyRingCount += 1;
    }
  }

  _computeCompileLatencyPercentiles() {
    const count = this._latencyRingCount;
    if (count <= 0) {
      return { p50CompileMs: 0, p95CompileMs: 0 };
    }
    const ring = this._latencyRing;
    const scratch = this._latencySortScratch;
    for (let i = 0; i < count; i += 1) {
      scratch[i] = ring[i];
    }
    const sorted = count === this._latencyRingSize ? scratch : scratch.subarray(0, count);
    sorted.sort();
    return {
      p50CompileMs: percentileFromSorted(sorted, count, 0.5),
      p95CompileMs: percentileFromSorted(sorted, count, 0.95),
    };
  }

  _issue(job, descriptor) {
    const device = this.device;
    const described = describeDescriptorShaders(descriptor);
    job.shaders = described.shaders;
    if (described.wgslBytes !== null) {
      job.wgslBytes = described.wgslBytes;
      const megaLimit = this._megaThresholdForKind(job.kind);
      if (!job._countedMegaInFlight && megaLimit !== Infinity && described.wgslBytes >= megaLimit) {
        job.isMegaShader = true;
        if (job._slotHeld) { job._countedMegaInFlight = true; this._megaInFlight += 1; }
        this._megaShaderCompiles += 1;
      }
    }
    if (this._watchdog) this._watchdog.markIssued(this, job);
    const method = DEVICE_METHODS[job.kind].async;
    let promise;
    if (!device || typeof device[method] !== 'function') {
      promise = Promise.reject(new Error(`AsyncPipelineCache: GPU device unavailable or lost (${method})`));
    } else {
      try {
        promise = Promise.resolve(device[method](descriptor));
      } catch (err) {
        promise = Promise.reject(err);
      }
    }
    promise.then(
      (pipeline) => this._onSettled(job, pipeline, null),
      (err) => this._onSettled(job, null, toError(err)),
    );
  }

  _onSettled(job, pipeline, error) {
    if (job.generation !== this.generation) {
      this._stats.discardedStale += 1;
      this._finishJobLifecycle(job);
      this._log('debug', 'discarded pipeline compile from a previous device generation', {
        kind: job.kind,
        generation: job.generation,
        failed: !!error,
      });
      return;
    }

    if (!error && (pipeline === null || pipeline === undefined)) {
      error = new Error(`AsyncPipelineCache: ${DEVICE_METHODS[job.kind].async} resolved no pipeline`);
    }

    const deviceLost = !!error && isDeviceLostError(error);
    const oomError = !!error && !deviceLost && isOutOfMemoryError(error);

    if (oomError && this._oomRetry && this._oomRetry.tryScheduleRetry(this, job, error)) {
      return; // slot released and bounded backoff retry scheduled
    }

    if (error && job.fallbackDescriptor && !job.retried && !deviceLost && !oomError) {
      job.retried = true;
      job.descriptor = null;
      this._stats.autoLayoutRetries += 1;
      this._log('warn', 'pipeline compile rejected; retrying with fallbackDescriptor', {
        kind: job.kind,
        message: error.message,
      });
      this._issue(job, job.fallbackDescriptor);
      return; // keeps its concurrency slot
    }
    if (error && !deviceLost && !oomError && this._failRetry && this._failRetry.tryScheduleRetry(this, job, classifyCompileFailureReason(error))) return; // #2419 retried once on queue idle

    let slotReleased = false;
    let settledElapsedMs = 0;
    try {
      const elapsedMs = Math.max(0, this._now() - job.startedAtMs);
      settledElapsedMs = elapsedMs;
      this._lastCompileMs = elapsedMs;
      this._asyncCompileCount += 1;
      this._asyncCompileTotalMs += elapsedMs;
      this._recordCompileLatency(elapsedMs);
      if (elapsedMs > this._maxCompileMs) {
        this._maxCompileMs = elapsedMs;
      }
      if (this.stallThresholdMs > 0 && elapsedMs >= this.stallThresholdMs) {
        this._stallCount += 1;
        this._invokeStall({
          id: job.ownerId,
          ids: Array.from(job.ids),
          kind: job.kind,
          dedupeKey: job.dedupeKey,
          elapsedMs,
          thresholdMs: this.stallThresholdMs,
          retried: job.retried,
          failed: !!error,
          generation: this.generation,
          shaders: job.shaders || null,
          wgslBytes: job.wgslBytes ?? null,
        });
      }
      if (job.generation !== this.generation) {
        slotReleased = true;
        this._stats.discardedStale += 1;
        return;
      }
      if (error) {
        this._failedAsyncCompiles += 1;
        if (deviceLost) {
          this._deviceLostRejections += 1;
        }
      }
      slotReleased = true;
      this._releaseJobSlot(job);
      if (job.dedupeMapKey !== null && this._dedupe.get(job.dedupeMapKey) === job) {
        if (error || job.ids.size === 0) this._dedupe.delete(job.dedupeMapKey);
        else this._setCompletedDedupe(job.dedupeMapKey, job.kind, pipeline, job.retried);
      }
      this._completeJob(job, pipeline, error, false);
    } catch (err) {
      const internalErr = toError(err);
      this._log('warn', 'AsyncPipelineCache internal error', { message: internalErr.message });
      if (job.generation === this.generation) {
        if (job.dedupeMapKey !== null && this._dedupe.get(job.dedupeMapKey) === job) {
          this._dedupe.delete(job.dedupeMapKey);
        }
        for (const id of job.ids) {
          const entry = this._entries.get(id);
          if (entry && entry.job === job && entry.state === PIPELINE_STATUS.PENDING) {
            this._finishFailed(entry, error || internalErr, id !== job.ownerId, false, job.retried, PIPELINE_FAILURE_REASON.OTHER, false);
          }
        }
      }
    } finally {
      if (!slotReleased) this._releaseJobSlot(job);
      this._finishJobLifecycle(job);
      if (job.generation === this.generation) {
        if (this._queue.length > 0 && this._computeInterCompileDelayMs(settledElapsedMs) > 0) {
          this._schedulePacedPump(settledElapsedMs);
        } else {
          this._pump();
        }
        this._checkIdle();
      }
    }
  }

  _completeJob(job, pipeline, error, syncFallback) {
    let reason = null;
    let quarantined = false;
    if (error) {
      this._stats.failed += 1;
      this._compileErrors += 1;
      reason = classifyCompileFailureReason(error);
      this._failuresByReason[reason] = (this._failuresByReason[reason] || 0) + 1;
      const oomAllowedToQuarantine = reason !== PIPELINE_FAILURE_REASON.OUT_OF_MEMORY ||
        (this._oomRetry ? this._oomRetry.recordTerminalFailure(job) : false);
      if (
        this._quarantineFailed &&
        this._maxQuarantined > 0 &&
        reason !== PIPELINE_FAILURE_REASON.DEVICE_LOST &&
        !isDeviceLostError(error) &&
        oomAllowedToQuarantine
      ) {
        this._quarantineJobFailure(job, reason);
        quarantined = true;
      }
    } else {
      if (this._oomRetry) this._oomRetry.clearKey(job);
      this._stats.compiled += 1;
    }
    const retried = job.retried;
    const ownerId = job.ownerId;
    for (const id of job.ids) {
      const entry = this._entries.get(id);
      if (!entry || entry.job !== job) continue;
      const isDedupe = id !== ownerId;
      if (error) this._finishFailed(entry, error, isDedupe, syncFallback, retried, reason, quarantined);
      else this._finishReady(entry, pipeline, isDedupe, syncFallback, retried);
    }
  }

  _findQuarantineRecord(kind, id, dedupeMapKey) {
    if (this._quarantine.size === 0) return null;
    const byId = this._quarantineIdIndex.get(id);
    if (byId && byId.kind === kind) {
      return byId;
    }
    if (dedupeMapKey !== null) {
      const byDedupe = this._quarantineDedupeIndex.get(dedupeMapKey);
      if (byDedupe && byDedupe.kind === kind) {
        return byDedupe;
      }
    }
    return null;
  }

  _touchQuarantineRecord(record) {
    record.hits += 1;
    record.lastHitAtMs = this._now();
    this._quarantineHits += 1;
    this._quarantineHitsByReason[record.reason] = (this._quarantineHitsByReason[record.reason] || 0) + 1;
    // Refresh recency in bounded LRU set.
    this._quarantine.delete(record);
    this._quarantine.add(record);
  }

  _deleteQuarantineRecord(record) {
    if (!record || !this._quarantine.has(record)) return false;
    this._quarantine.delete(record);
    const prevCount = this._quarantinedByReason[record.reason] || 0;
    this._quarantinedByReason[record.reason] = prevCount > 0 ? prevCount - 1 : 0;
    for (const id of record.ids) {
      if (this._quarantineIdIndex.get(id) === record) {
        this._quarantineIdIndex.delete(id);
      }
    }
    if (record.dedupeMapKey !== null && this._quarantineDedupeIndex.get(record.dedupeMapKey) === record) {
      this._quarantineDedupeIndex.delete(record.dedupeMapKey);
    }
    return true;
  }

  _quarantineJobFailure(job, reason) {
    if (job.ids.size === 0 && job.dedupeMapKey === null) {
      return;
    }
    const now = this._now();
    let record = job.dedupeMapKey !== null ? this._quarantineDedupeIndex.get(job.dedupeMapKey) : null;
    if (!record) {
      for (const id of job.ids) {
        const existing = this._quarantineIdIndex.get(id);
        if (existing && existing.kind === job.kind) {
          record = existing;
          break;
        }
      }
    }
    if (record) {
      if (record.reason !== reason) {
        const prevCount = this._quarantinedByReason[record.reason] || 0;
        this._quarantinedByReason[record.reason] = prevCount > 0 ? prevCount - 1 : 0;
        this._quarantinedByReason[reason] = (this._quarantinedByReason[reason] || 0) + 1;
        record.reason = reason;
      }
      record.failures += 1;
      for (const id of job.ids) {
        record.ids.add(id);
        this._quarantineIdIndex.set(id, record);
      }
      if (job.dedupeMapKey !== null) {
        record.dedupeKey = job.dedupeKey;
        record.dedupeMapKey = job.dedupeMapKey;
        this._quarantineDedupeIndex.set(job.dedupeMapKey, record);
      }
      this._quarantine.delete(record);
      this._quarantine.add(record);
      return;
    }

    const ids = new Set(job.ids);
    const fresh = {
      kind: job.kind,
      ids,
      dedupeKey: job.dedupeKey,
      dedupeMapKey: job.dedupeMapKey,
      reason,
      failures: 1,
      hits: 0,
      quarantinedAtMs: now,
      lastHitAtMs: null,
    };
    this._quarantine.add(fresh);
    this._quarantinedByReason[reason] = (this._quarantinedByReason[reason] || 0) + 1;
    for (const id of ids) {
      const prev = this._quarantineIdIndex.get(id);
      if (prev && prev !== fresh) {
        prev.ids.delete(id);
        if (prev.ids.size === 0 && prev.dedupeMapKey === null) {
          if (this._quarantine.delete(prev)) {
            const prevCount = this._quarantinedByReason[prev.reason] || 0;
            this._quarantinedByReason[prev.reason] = prevCount > 0 ? prevCount - 1 : 0;
          }
        }
      }
      this._quarantineIdIndex.set(id, fresh);
    }
    if (fresh.dedupeMapKey !== null) {
      this._quarantineDedupeIndex.set(fresh.dedupeMapKey, fresh);
    }

    while (this._quarantine.size > this._maxQuarantined) {
      const oldest = this._quarantine.values().next().value;
      if (!this._deleteQuarantineRecord(oldest)) break;
      this._quarantineEvictions += 1;
    }
  }

  _getQuarantinedReasonBreakdown() {
    const c = this._quarantinedByReason;
    return {
      validation: c.validation, wgsl_compile: c.wgsl_compile, layout_mismatch: c.layout_mismatch,
      unsupported_feature: c.unsupported_feature, device_lost: c.device_lost,
      out_of_memory: c.out_of_memory, null_pipeline: c.null_pipeline, other: c.other,
    };
  }

  _finishReady(entry, pipeline, dedupe, syncFallback, retried) {
    entry.state = PIPELINE_STATUS.READY;
    entry.pipeline = pipeline;
    entry.job = null;
    this._failedEntryIds.delete(entry.id);
    if (entry.dedupeMapKey !== null) {
      const rec = this._dedupe.get(entry.dedupeMapKey);
      if (rec && rec.done === true) {
        rec.refCount = (rec.refCount || 0) + 1;
      }
    }
    if (this._readyLruMruId !== entry.id) {
      this._readyLruIds.delete(entry.id);
      this._readyLruIds.add(entry.id);
      this._readyLruMruId = entry.id;
    }
    this._evictReadyPipelinesIfNeeded(entry.id);
    const generation = this.generation;
    const kind = entry.kind;
    const dedupeKey = entry.dedupeKey;
    const isDedupe = !!dedupe;
    const isSync = !!syncFallback;
    const isRetried = !!retried;
    const resolve = entry.resolve;
    entry.resolve = null;
    if (resolve) {
      resolve({
        id: entry.id,
        status: PIPELINE_STATUS.READY,
        pipeline,
        kind,
        generation,
        dedupeKey,
        dedupe: isDedupe,
        syncFallback: isSync,
        retried: isRetried,
      });
    }
    if (this.onReady) {
      this._invoke(this.onReady, 'onReady', entry.id, pipeline, {
        kind,
        generation,
        dedupeKey,
        dedupe: isDedupe,
        syncFallback: isSync,
        retried: isRetried,
      });
    }
  }

  _finishFailed(entry, error, dedupe, syncFallback, retried, reason, quarantined) {
    entry.state = PIPELINE_STATUS.FAILED;
    entry.error = error;
    entry.job = null;
    if (this._readyLruIds.delete(entry.id) && this._readyLruMruId === entry.id) {
      this._readyLruMruId = undefined;
    }
    this._trackFailedEntry(entry.id);
    const generation = this.generation;
    const kind = entry.kind;
    const dedupeKey = entry.dedupeKey;
    const isDedupe = !!dedupe;
    const isSync = !!syncFallback;
    const isRetried = !!retried;
    const result = {
      id: entry.id,
      status: PIPELINE_STATUS.FAILED,
      error,
      kind,
      generation,
      dedupeKey,
      dedupe: isDedupe,
      syncFallback: isSync,
      retried: isRetried,
    };
    if (reason) result.reason = reason;
    if (quarantined) result.quarantined = true;
    const resolve = entry.resolve;
    entry.resolve = null;
    if (resolve) resolve(result);
    if (this.onError) {
      const fullMeta = {
        kind,
        generation,
        dedupeKey,
        dedupe: isDedupe,
        syncFallback: isSync,
        retried: isRetried,
      };
      if (reason) fullMeta.reason = reason;
      if (quarantined) fullMeta.quarantined = true;
      this._invoke(this.onError, 'onError', entry.id, error, fullMeta);
    }
  }

  _invoke(callback, name, id, value, meta) {
    if (!callback) return;
    try {
      const result = callback(id, value, meta);
      if (result && typeof result.then === 'function') {
        result.then(null, (err) => {
          this._log('warn', `AsyncPipelineCache ${name} callback rejected`, { message: toError(err).message });
        });
      }
    } catch (err) {
      this._log('warn', `AsyncPipelineCache ${name} callback threw`, { message: toError(err).message });
    }
  }

  _invokeStall(detail) {
    if (!this.onStall) return;
    try {
      const result = this.onStall(detail);
      if (result && typeof result.then === 'function') {
        result.then(null, (err) => {
          this._log('warn', 'AsyncPipelineCache onStall callback rejected', { message: toError(err).message });
        });
      }
    } catch (err) {
      this._log('warn', 'AsyncPipelineCache onStall callback threw', { message: toError(err).message });
    }
  }

  _isIdle() {
    return this._inFlight === 0 && this._queue.length === 0 && (!this._oomRetry || this._oomRetry.pendingCount === 0) && (!this._failRetry || this._failRetry.pendingCount === 0);
  }

  _checkIdle() {
    if (!this._isIdle() || this._idleWaiters.length === 0) return;
    const waiters = this._idleWaiters;
    this._idleWaiters = [];
    for (const resolve of waiters) resolve();
  }

  _now() {
    try {
      const value = Number(this._nowFn());
      return Number.isFinite(value) ? value : 0;
    } catch {
      return 0;
    }
  }

  _log(level, message, detail) {
    const logger = this.logger;
    if (!logger || typeof logger[level] !== 'function') return;
    try {
      logger[level](message, detail);
    } catch {
      // A broken logger must never break pipeline compilation.
    }
  }
}

AsyncPipelineCache.prototype._supportsCompileLifecycleHooks = true;

const exportedApi = {
  AsyncPipelineCache,
  DEFAULT_MAX_CONCURRENT_PIPELINES,
  MIN_CONCURRENT_COMPILES,
  MAX_CONCURRENT_COMPILES,
  DEFAULT_PIPELINE_PRIORITY,
  DEFAULT_COMPILE_STALL_THRESHOLD_MS,
  DEFAULT_COMPILE_LATENCY_RING_SIZE,
  DEFAULT_MAX_QUARANTINED_PIPELINES,
  DEFAULT_MAX_COMPLETED_DEDUPE_ENTRIES,
  DEFAULT_MAX_CACHED_PIPELINES,
  DEFAULT_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE,
  DEFAULT_COMPUTE_STARVATION_MS,
  DEFAULT_MEGA_SHADER_WGSL_BYTES,
  DEFAULT_MEGA_COMPUTE_WGSL_BYTES,
  PIPELINE_KIND,
  PIPELINE_PRIORITY_LANE,
  PIPELINE_PRIORITY_TIER,
  PIPELINE_STATUS,
  PIPELINE_FAILURE_REASON,
  canonicalizePipelineKey,
  classifyPriorityTier,
  parsePriorityTier,
  isDeviceLostError,
  isOutOfMemoryError,
  classifyCompileFailureReason,
};

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6AsyncPipelineCache = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6AsyncPipelineCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
