'use strict';

// SharedArrayBuffer HTTPFS mailbox protocol matching runtime/os/httpfs_mailbox.h.
// Zero external dependencies; compatible with classic Web Workers (importScripts) and Node.
(function initPlayGta6HttpfsMailbox() {
const HTTPFS_MAILBOX_VERSION = 1;
const HTTPFS_HEADER_BYTES = 40;
const HTTPFS_PAYLOAD_BYTES = 1024 * 1024; // 1 MiB default fixed transfer buffer
const HTTPFS_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024; // 16 MiB bounded upper cap for large multi-MiB SAB lanes
const HTTPFS_MAILBOX_BYTES = HTTPFS_HEADER_BYTES + HTTPFS_PAYLOAD_BYTES;

// Mailbox state machine transitions for Atomics.wait / Atomics.notify:
//   Idle -> Claimed (client CAS) -> RequestReady (client) -> ResponseReady / Error (worker)
//        -> [RequestReady (client, next chunk) -> ...] -> Idle (client + notify)
//   Any  -> Shutdown (teardown to wake blocked responder/client threads)
const HttpfsStatus = Object.freeze({
  Idle: 0,
  RequestReady: 1,
  ResponseReady: 2,
  Claimed: 3,
  Error: -1,
  Shutdown: -2,
  // Uppercase convenience aliases
  IDLE: 0,
  REQUEST_READY: 1,
  PENDING: 1,
  RESPONSE_READY: 2,
  DONE: 2,
  CLAIMED: 3,
  ERROR: -1,
  SHUTDOWN: -2,
});

const HttpfsOp = Object.freeze({
  None: 0,
  Open: 1,
  Read: 2,
  Close: 3,
  // 4 is reserved for io_worker.js opt-in /pg6_dump/ write forwarding (HTTPFS_OP_WRITE).
  Stat: 5,
  // Uppercase convenience aliases
  NONE: 0,
  OPEN: 1,
  READ: 2,
  CLOSE: 3,
  STAT: 5,
});

// Exact byte offsets matching static_assert(offsetof(HttpfsMailbox, ...)) in runtime/os/httpfs_mailbox.h.
const HttpfsOffsets = Object.freeze({
  STATUS: 0,           // int32_t  (0..4)
  OP: 4,               // uint32_t (4..8)
  HANDLE: 8,           // int32_t  (8..12)
  PAYLOAD_CAPACITY: 12,// uint32_t (12..16)
  OFFSET: 16,          // uint64_t (16..24)
  LENGTH: 24,          // uint64_t (24..32)
  RESULT: 32,          // int64_t  (32..40)
  PAYLOAD: 40,         // uint8_t[payload_capacity]
});

const HTTPFS_DIRECTSTORAGE_CHUNK_BYTES = 64 * 1024; // 64 KiB DirectStorage streaming burst chunk
const HTTPFS_READAHEAD_BASE_BYTES = 256 * 1024;     // 256 KiB initial sequential window
const HTTPFS_READAHEAD_MID_BYTES = 1024 * 1024;     // 1 MiB sustained sequential burst window
const HTTPFS_READAHEAD_MAX_BYTES = 2 * 1024 * 1024; // 2 MiB default read-ahead upper cap
const HTTPFS_DEFAULT_PIPELINE_SLOTS = 4;            // Default multi-slot HTTPFS pipeline depth
const HTTPFS_MAX_PIPELINE_SLOTS = 16;               // Bounded upper cap for multi-slot pool
const MAX_RETAINED_CLOSED_TELEMETRY = 64;           // Bounded closed-handle telemetry history
const VIDEO_READAHEAD_EXT_RE = /\.(?:bk2|bik)$/i;

const HTTPFS_DEFAULT_CACHE_MAX_BYTES = 32 * 1024 * 1024; // 32 MiB default bounded LRU chunk cache
const HTTPFS_DEFAULT_CACHE_CHUNK_SIZE = 256 * 1024;      // 256 KiB default HTTP Range cache chunk
const HTTPFS_DEFAULT_READAHEAD_CHUNKS = 2;               // 2 chunks sequential read-ahead prefetch
const HTTPFS_MAX_READAHEAD_CHUNKS = 8;                   // Upper bound for read-ahead chunk count
const HTTPFS_DEFAULT_MAX_CONCURRENT_PREFETCHES = 4;      // Cap in-flight background prefetches
const HTTPFS_DEFAULT_RETRY_BACKOFF_MS = 20;              // Base backoff for opt-in transient retries
const HTTPFS_MAX_RETRY_BACKOFF_MS = 1000;                // Cap for opt-in transient retry backoff
const HTTPFS_CLIENT_SYNC_SPIN_ITERS = 64;                // Brief user-space spin before Atomics.wait
const HTTPFS_CLIENT_POOL_WAIT_SLICE_MS = 1;              // Tight bounded wait slice when all N lanes are busy so sibling releases are noticed fast
const HTTPFS_HOST_SYNC_SPIN_SINGLE_ITERS = 64;           // Brief host spin after sync hit (1 lane)
const HTTPFS_HOST_SYNC_SPIN_POOL_ITERS = 16;             // Brief host spin after sync hit (pool)
const HTTPFS_MAX_TRACKED_URLS = 1024;                    // Bounded metadata maps per worker
const HTTPFS_CLIENT_VIEW_CACHE_MAX = 16;                 // Bounded per-client partial payload view cache
const HTTPFS_INITIAL_PATH_SCRATCH_BYTES = 256;           // Initial reusable non-shared UTF-8 path scratch
const HTTPFS_POOL_SUPER_SENTINEL = Symbol('HttpfsMailboxSyncPoolClient');
const IMMUTABLE_GAME_RPF_RE = /^\/game\/.+\.rpf$/i;
const IMMUTABLE_SHADERS_RE = /^\/shaders\/.+$/i;

const EMPTY_UINT8 = new Uint8Array(0);
const MAX_SAFE_INT_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const TWO_POW_32 = 4294967296;
const MAX_SAFE_UINT32_HI = 0x001fffff;
const MIN_SAFE_INT32_HI = -0x00200000;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: false });
let _modulePathDecodeScratch = null;

function writeUint64LE(headerView, byteOffset, value) {
  if (typeof value === 'number') {
    const lo = value >>> 0;
    const hi = value >= TWO_POW_32 ? Math.floor(value / TWO_POW_32) : 0;
    headerView.setUint32(byteOffset, lo, true);
    headerView.setUint32(byteOffset + 4, hi, true);
    return;
  }
  headerView.setBigUint64(byteOffset, value, true);
}

function writeInt64LE(headerView, byteOffset, value) {
  if (typeof value === 'number') {
    if (value >= 0) {
      const lo = value >>> 0;
      const hi = value >= TWO_POW_32 ? Math.floor(value / TWO_POW_32) : 0;
      headerView.setUint32(byteOffset, lo, true);
      headerView.setInt32(byteOffset + 4, hi, true);
      return;
    }
    if (value >= -2147483648) {
      headerView.setInt32(byteOffset, value | 0, true);
      headerView.setInt32(byteOffset + 4, -1, true);
      return;
    }
    headerView.setBigInt64(byteOffset, BigInt(value), true);
    return;
  }
  headerView.setBigInt64(byteOffset, value, true);
}

function readInt64ResultNum(headerView, byteOffset) {
  const lo = headerView.getUint32(byteOffset, true);
  const hi = headerView.getInt32(byteOffset + 4, true);
  if (hi === 0) {
    return lo;
  }
  if (hi === -1 && (lo & 0x80000000) !== 0) {
    return lo | 0;
  }
  if (hi >= 0 && hi <= MAX_SAFE_UINT32_HI) {
    return hi * TWO_POW_32 + lo;
  }
  if (hi < 0 && hi >= MIN_SAFE_INT32_HI) {
    return hi * TWO_POW_32 + lo;
  }
  return Number(headerView.getBigInt64(byteOffset, true));
}

function copyBytesInto(src, srcOffset, dst, dstOffset, copyLen) {
  if (copyLen <= 0) {
    return;
  }
  if (srcOffset === 0 && copyLen === src.byteLength) {
    dst.set(src, dstOffset);
    return;
  }
  if (copyLen <= 64) {
    for (let i = 0; i < copyLen; i += 1) {
      dst[dstOffset + i] = src[srcOffset + i];
    }
    return;
  }
  dst.set(src.subarray(srcOffset, srcOffset + copyLen), dstOffset);
}

function copyCachedChunkSliceInto(entry, srcOffset, dst, dstOffset, copyLen) {
  if (copyLen <= 0) {
    return;
  }
  const src = entry.bytes;
  if (srcOffset === 0 && copyLen === src.byteLength) {
    dst.set(src, dstOffset);
    return;
  }
  if (copyLen <= 64) {
    for (let i = 0; i < copyLen; i += 1) {
      dst[dstOffset + i] = src[srcOffset + i];
    }
    return;
  }
  if (
    entry._lastSliceStart === srcOffset &&
    entry._lastSliceLen === copyLen &&
    entry._lastSliceView !== null
  ) {
    dst.set(entry._lastSliceView, dstOffset);
    return;
  }
  const view = src.subarray(srcOffset, srcOffset + copyLen);
  entry._lastSliceStart = srcOffset;
  entry._lastSliceLen = copyLen;
  entry._lastSliceView = view;
  dst.set(view, dstOffset);
}

// Returns +str.length for pure ASCII (zero-alloc), or -utf8ByteLength for non-ASCII UTF-8.
function measurePathUtf8(str) {
  const len = str.length;
  let i = 0;
  for (; i < len; i += 1) {
    if (str.charCodeAt(i) >= 0x80) {
      break;
    }
  }
  if (i === len) {
    return len;
  }
  let bytes = i;
  for (; i < len; i += 1) {
    const code = str.charCodeAt(i);
    if (code < 0x80) {
      bytes += 1;
    } else if (code < 0x800) {
      bytes += 2;
    } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < len) {
      const next = str.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        bytes += 4;
        i += 1;
      } else {
        bytes += 3;
      }
    } else {
      bytes += 3;
    }
  }
  return -bytes;
}

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function isVideoReadAheadPath(relPath) {
  return typeof relPath === 'string' && relPath.length > 0 && VIDEO_READAHEAD_EXT_RE.test(relPath);
}

function toNonNegFiniteNumber(value) {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : NaN;
  }
  if (typeof value === 'bigint') {
    if (value < 0n || value > MAX_SAFE_INT_BIGINT) {
      return NaN;
    }
    return Number(value);
  }
  return NaN;
}

function positiveIntOr(value, fallback) {
  if (value === undefined || value === null) {
    return fallback;
  }
  const n = Math.floor(Number(value));
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * Compute adaptive read-ahead window size for sequential 64 KiB DirectStorage bursts
 * and 4K Bink2 (.bk2/.bik) streaming reads.
 *
 * Ramps cleanly across tiers: 256 KiB -> 1 MiB -> 2 MiB, capped by `maxReadAheadBytes`.
 * Returns 0 for non-sequential (sequentialCount <= 0), invalid request sizes, or maxReadAheadBytes <= 0.
 */
function computeReadAheadWindowSize(requestBytes, sequentialCount, options = {}) {
  const req = toNonNegFiniteNumber(requestBytes);
  if (!Number.isFinite(req) || req <= 0) {
    return 0;
  }
  const seq = Math.floor(toNonNegFiniteNumber(sequentialCount));
  if (!Number.isFinite(seq) || seq <= 0) {
    return 0;
  }

  const opts = options && typeof options === 'object' ? options : {};
  const maxCap =
    opts.maxReadAheadBytes !== undefined && opts.maxReadAheadBytes !== null
      ? Math.floor(Number(opts.maxReadAheadBytes))
      : HTTPFS_READAHEAD_MAX_BYTES;
  if (!Number.isFinite(maxCap) || maxCap <= 0) {
    return 0;
  }

  const isVideo =
    typeof opts.isVideoStream === 'boolean'
      ? opts.isVideoStream
      : isVideoReadAheadPath(opts.path);

  const baseBytes = positiveIntOr(
    opts.baseReadAheadBytes !== undefined ? opts.baseReadAheadBytes : opts.minReadAheadBytes,
    HTTPFS_READAHEAD_BASE_BYTES,
  );
  const midBytes = Math.max(
    baseBytes,
    positiveIntOr(opts.midReadAheadBytes, HTTPFS_READAHEAD_MID_BYTES),
  );
  const highBytes = Math.max(
    midBytes,
    positiveIntOr(opts.highReadAheadBytes, HTTPFS_READAHEAD_MAX_BYTES),
  );

  // 4K Bink2 (.bk2/.bik) streams ramp faster (seq 1 -> 256 KiB, 2 -> 1 MiB, 4 -> 2 MiB)
  // than general 64 KiB DirectStorage streaming bursts (seq 1 -> 256 KiB, 4 -> 1 MiB, 8 -> 2 MiB).
  const midThreshold = positiveIntOr(opts.rampMidThreshold, isVideo ? 2 : 4);
  const highThreshold = Math.max(
    midThreshold + 1,
    positiveIntOr(opts.rampHighThreshold, isVideo ? 4 : 8),
  );

  let targetBytes;
  if (seq >= highThreshold) {
    targetBytes = highBytes;
  } else if (seq >= midThreshold) {
    targetBytes = midBytes;
  } else {
    targetBytes = baseBytes;
  }

  const desired = Math.max(targetBytes, Math.ceil(req));
  return Math.min(maxCap, desired);
}

function normalizeReadAheadConfig(options = {}, defaultEnabled = false) {
  const opts = options && typeof options === 'object' ? options : {};
  const nested =
    opts.readAhead && typeof opts.readAhead === 'object' ? opts.readAhead : null;

  let enabled;
  if (typeof opts.readAhead === 'boolean') {
    enabled = opts.readAhead;
  } else if (typeof opts.readAheadEnabled === 'boolean') {
    enabled = opts.readAheadEnabled;
  } else if (nested && typeof nested.enabled === 'boolean') {
    enabled = nested.enabled;
  } else if (
    nested !== null ||
    opts.maxReadAheadBytes !== undefined ||
    opts.baseReadAheadBytes !== undefined ||
    opts.midReadAheadBytes !== undefined ||
    opts.highReadAheadBytes !== undefined
  ) {
    enabled = true;
  } else {
    enabled = Boolean(defaultEnabled);
  }

  const rawMax =
    nested && nested.maxReadAheadBytes !== undefined
      ? nested.maxReadAheadBytes
      : opts.maxReadAheadBytes;
  const maxReadAheadBytes =
    rawMax !== undefined && rawMax !== null
      ? Math.max(0, Math.floor(Number(rawMax)))
      : HTTPFS_READAHEAD_MAX_BYTES;
  if (!Number.isFinite(maxReadAheadBytes) || maxReadAheadBytes <= 0) {
    enabled = false;
  }

  const pickOpt = (key) => (nested && nested[key] !== undefined ? nested[key] : opts[key]);
  return {
    enabled,
    maxReadAheadBytes: Number.isFinite(maxReadAheadBytes) ? maxReadAheadBytes : 0,
    baseReadAheadBytes: pickOpt('baseReadAheadBytes'),
    minReadAheadBytes: pickOpt('minReadAheadBytes'),
    midReadAheadBytes: pickOpt('midReadAheadBytes'),
    highReadAheadBytes: pickOpt('highReadAheadBytes'),
    rampMidThreshold: pickOpt('rampMidThreshold'),
    rampHighThreshold: pickOpt('rampHighThreshold'),
    backgroundPrefetch: Boolean(pickOpt('backgroundPrefetch')),
  };
}

function createHandleTelemetryRecord(handle, isVideoStream = false) {
  return {
    handle,
    reads: 0,
    sequentialCount: 0,
    maxSequentialCount: 0,
    burstReads: 0,
    expectedNextOffset: -1,
    lastOffset: -1,
    totalWaitMs: 0,
    waitSamples: 0,
    maxWaitMs: 0,
    activePendingSlots: 0,
    peakPendingSlots: 0,
    currentWindowBytes: 0,
    readAheadBytesServed: 0,
    readAheadHits: 0,
    readAheadFetches: 0,
    coalescedSlotReads: 0,
    isVideoStream: Boolean(isVideoStream),
    closed: false,
    raBuffer: null,
    nextRaBuffer: null,
    inFlightReadAhead: null,
  };
}

function snapshotHandleTelemetry(rec) {
  return {
    handle: rec.handle,
    reads: rec.reads,
    sequentialCount: rec.sequentialCount,
    maxSequentialCount: rec.maxSequentialCount,
    burstReads: rec.burstReads,
    avgWaitMs: rec.waitSamples > 0 ? rec.totalWaitMs / rec.waitSamples : 0,
    totalWaitMs: rec.totalWaitMs,
    maxWaitMs: rec.maxWaitMs,
    peakPendingSlots: rec.peakPendingSlots,
    currentWindowBytes: rec.currentWindowBytes,
    readAheadBytesServed: rec.readAheadBytesServed,
    readAheadHits: rec.readAheadHits,
    readAheadFetches: rec.readAheadFetches,
    coalescedSlotReads: rec.coalescedSlotReads,
    isVideoStream: rec.isVideoStream,
    closed: rec.closed,
  };
}

function extractUrlPathname(url) {
  if (typeof url !== 'string' || url.length === 0) {
    return '';
  }
  const trimmed = url.trim();
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed)) {
    try {
      return new URL(trimmed).pathname;
    } catch {
      return '';
    }
  }
  const qIdx = trimmed.indexOf('?');
  const hIdx = trimmed.indexOf('#');
  let cut = trimmed.length;
  if (qIdx >= 0 && qIdx < cut) {
    cut = qIdx;
  }
  if (hIdx >= 0 && hIdx < cut) {
    cut = hIdx;
  }
  const withoutQuery = cut === trimmed.length ? trimmed : trimmed.slice(0, cut);
  if (!withoutQuery) {
    return '';
  }
  return withoutQuery.charCodeAt(0) === 47 ? withoutQuery : `/${withoutQuery}`;
}

/**
 * Returns true if the URL points to an immutable `/game/*.rpf` archive or
 * `/shaders/*` shader asset eligible for bounded LRU chunk caching and
 * sequential read-ahead prefetching.
 */
function isCacheableImmutableUrl(url) {
  const pathname = extractUrlPathname(url);
  if (!pathname) {
    return false;
  }
  return IMMUTABLE_GAME_RPF_RE.test(pathname) || IMMUTABLE_SHADERS_RE.test(pathname);
}

function normalizeUrlBasePrefix(base, fallback) {
  const raw = typeof base === 'string' && base.length > 0 ? base : fallback;
  if (!raw) {
    return '/';
  }
  return raw.endsWith('/') ? raw : `${raw}/`;
}

function joinOriginAndPath(baseUrl, pathStr) {
  if (typeof baseUrl !== 'string' || baseUrl.length === 0) {
    return pathStr;
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(pathStr)) {
    return pathStr;
  }
  const origin = baseUrl.replace(/\/+$/, '');
  const rel = pathStr.startsWith('/') ? pathStr : `/${pathStr}`;
  return `${origin}${rel}`;
}

function resolveHttpfsUrl(cleanPath, options = {}) {
  const opts = options && typeof options === 'object' ? options : {};
  if (typeof opts.urlResolver === 'function') {
    return opts.urlResolver(cleanPath);
  }
  const baseUrl = typeof opts.baseUrl === 'string' ? opts.baseUrl : '';
  const gameBase = joinOriginAndPath(baseUrl, normalizeUrlBasePrefix(opts.gameBase, '/game/'));
  const shadersBase = joinOriginAndPath(
    baseUrl,
    normalizeUrlBasePrefix(opts.shadersBase, '/shaders/'),
  );
  const dataBase = joinOriginAndPath(baseUrl, normalizeUrlBasePrefix(opts.dataBase, '/'));

  const lower = cleanPath.toLowerCase();
  if (lower.startsWith('game/')) {
    return `${gameBase}${cleanPath.slice(5)}`;
  }
  if (lower.startsWith('shaders/')) {
    return `${shadersBase}${cleanPath.slice(8)}`;
  }
  if (lower.endsWith('.rpf')) {
    return `${gameBase}${cleanPath}`;
  }
  return `${dataBase}${cleanPath}`;
}

function getHeaderCaseInsensitive(headers, name) {
  if (!headers) {
    return null;
  }
  const lower = name.toLowerCase();
  if (typeof headers.get === 'function') {
    const direct = headers.get(name);
    if (direct !== undefined && direct !== null) {
      return String(direct);
    }
    const lowerVal = headers.get(lower);
    if (lowerVal !== undefined && lowerVal !== null) {
      return String(lowerVal);
    }
    if (typeof headers.entries === 'function') {
      for (const [k, v] of headers.entries()) {
        if (String(k).toLowerCase() === lower && v !== undefined && v !== null) {
          return String(v);
        }
      }
    }
    return null;
  }
  if (typeof headers === 'object') {
    for (const k in headers) {
      if (
        Object.prototype.hasOwnProperty.call(headers, k) &&
        k.toLowerCase() === lower &&
        headers[k] !== undefined &&
        headers[k] !== null
      ) {
        return String(headers[k]);
      }
    }
  }
  return null;
}

function parseContentRangeHeader(header) {
  if (typeof header !== 'string') {
    return null;
  }
  const match = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(header.trim());
  if (!match) {
    return null;
  }
  const start = Number(match[1]);
  const end = Number(match[2]);
  const total = match[3] === '*' ? null : Number(match[3]);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start) {
    return null;
  }
  if (total !== null && (!Number.isSafeInteger(total) || total < 0)) {
    return null;
  }
  return { start, end, total };
}

function parseUnsatisfiedRangeTotal(header) {
  if (typeof header !== 'string') {
    return null;
  }
  const match = /^bytes\s+\*\/(\d+)$/i.exec(header.trim());
  if (!match) {
    return null;
  }
  const total = Number(match[1]);
  return Number.isSafeInteger(total) && total >= 0 ? total : null;
}

function setBoundedMapEntry(map, key, value, maxEntries) {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxEntries) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) {
      map.delete(oldest);
    }
  }
  map.set(key, value);
}

function makeHttpfsChunkKey(url, chunkIndex) {
  return `${url}\0${chunkIndex}`;
}

function createEmptyCacheStats() {
  return {
    cacheHits: 0,
    cacheMisses: 0,
    cacheBytes: 0,
    cacheEvictions: 0,
    prefetchIssued: 0,
    prefetchHits: 0,
    coalescedReads: 0,
    crossLaneCoalesced: 0,
    bytesServedFromCache: 0,
    bytesFetchedFromNetwork: 0,
  };
}

function isRetryableHttpStatus(status) {
  return status === 408 || status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

/**
 * Bounded in-worker LRU chunk cache + adaptive sequential read-ahead prefetcher for
 * immutable `/game/*.rpf` and `/shaders/*` HTTP Range reads.
 *
 * - Safe opt-out when `cacheMaxBytes === 0` (direct uncached HTTP Range reads).
 * - Coalesces duplicate in-flight fetches for the same `(url, chunkIndex)`.
 * - Zero-copy direct SAB write via `tryReadIntoSync()` / `readInto()`.
 * - Adaptive sequential read-ahead depth with bounded in-flight prefetch concurrency.
 * - Clamps cleanly at range boundaries and EOF (`206`, `200`, and `416`).
 * - Exposes sanitized telemetry via `getStats()` with zero paths or URLs.
 */
class HttpfsLruChunkCache {
  constructor(options = {}) {
    const opts = options && typeof options === 'object' ? options : {};

    const fetchFn =
      typeof opts.fetchImpl === 'function'
        ? opts.fetchImpl
        : typeof opts.fetch === 'function'
          ? opts.fetch
          : typeof fetch === 'function'
            ? fetch.bind(globalThis)
            : null;
    this._fetchImpl = fetchFn;

    if (opts.cacheMaxBytes === undefined || opts.cacheMaxBytes === null) {
      this._cacheMaxBytes = HTTPFS_DEFAULT_CACHE_MAX_BYTES;
    } else {
      const parsedMax = Math.floor(Number(opts.cacheMaxBytes));
      this._cacheMaxBytes = Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : 0;
    }

    if (opts.chunkSize === undefined || opts.chunkSize === null) {
      this._chunkSize = HTTPFS_DEFAULT_CACHE_CHUNK_SIZE;
    } else {
      const parsedChunk = Math.floor(Number(opts.chunkSize));
      if (!Number.isFinite(parsedChunk) || parsedChunk <= 0) {
        throw new RangeError(`HttpfsLruChunkCache chunkSize must be a positive integer: ${opts.chunkSize}`);
      }
      this._chunkSize = parsedChunk;
    }

    if (opts.readAheadChunks === undefined || opts.readAheadChunks === null) {
      this._readAheadChunks = HTTPFS_DEFAULT_READAHEAD_CHUNKS;
    } else {
      const parsedRa = Math.floor(Number(opts.readAheadChunks));
      this._readAheadChunks =
        Number.isFinite(parsedRa) && parsedRa > 0
          ? Math.min(parsedRa, HTTPFS_MAX_READAHEAD_CHUNKS)
          : 0;
    }

    const rawMaxRa =
      opts.maxReadAheadChunks !== undefined && opts.maxReadAheadChunks !== null
        ? Math.floor(Number(opts.maxReadAheadChunks))
        : HTTPFS_MAX_READAHEAD_CHUNKS;
    this._maxReadAheadChunks =
      this._readAheadChunks > 0
        ? Math.min(
            HTTPFS_MAX_READAHEAD_CHUNKS,
            Math.max(
              this._readAheadChunks,
              Number.isFinite(rawMaxRa) && rawMaxRa > 0 ? rawMaxRa : HTTPFS_MAX_READAHEAD_CHUNKS,
            ),
          )
        : 0;
    this._adaptiveReadAhead =
      this._readAheadChunks > 0 && opts.adaptiveReadAhead !== false;

    const rawMaxConc =
      opts.maxConcurrentPrefetches !== undefined && opts.maxConcurrentPrefetches !== null
        ? Math.floor(Number(opts.maxConcurrentPrefetches))
        : HTTPFS_DEFAULT_MAX_CONCURRENT_PREFETCHES;
    this._maxConcurrentPrefetches =
      Number.isFinite(rawMaxConc) && rawMaxConc > 0
        ? Math.min(rawMaxConc, HTTPFS_MAX_READAHEAD_CHUNKS)
        : HTTPFS_DEFAULT_MAX_CONCURRENT_PREFETCHES;

    const rawMaxRetries =
      opts.maxRetries !== undefined && opts.maxRetries !== null
        ? Math.floor(Number(opts.maxRetries))
        : 0;
    this._maxRetries = Number.isFinite(rawMaxRetries) && rawMaxRetries > 0 ? Math.min(rawMaxRetries, 8) : 0;

    const rawRetryBackoff =
      opts.retryBackoffMs !== undefined && opts.retryBackoffMs !== null
        ? Math.floor(Number(opts.retryBackoffMs))
        : HTTPFS_DEFAULT_RETRY_BACKOFF_MS;
    this._retryBackoffMs =
      Number.isFinite(rawRetryBackoff) && rawRetryBackoff >= 0
        ? Math.min(rawRetryBackoff, HTTPFS_MAX_RETRY_BACKOFF_MS)
        : HTTPFS_DEFAULT_RETRY_BACKOFF_MS;

    this._sequentialThreshold = positiveIntOr(opts.sequentialThreshold, 1);
    this._useDefaultCacheable = typeof opts.isCacheableUrl !== 'function';
    this._isCacheableFn =
      this._useDefaultCacheable ? isCacheableImmutableUrl : opts.isCacheableUrl;

    this._cache = new Map();
    this._urlChunks = new Map();
    this._cacheBytes = 0;
    this._mruKey = null;
    this._mruEntry = null;
    this._generation = 0;
    this._destroyed = false;
    this._inFlight = new Map();
    this._pendingPrefetches = new Set();
    this._activePrefetchCount = 0;
    this._fileSizes = new Map();
    this._seqState = new Map();
    this._cacheableUrlCache = new Map();
    this._seqScratchResult = { isSequential: false, sequentialCount: 0, endChunk: 0 };
    this._resolveScratch = { fromCache: false, bytes: null, promise: null, entry: null };

    this._stats = {
      cacheHits: 0,
      cacheMisses: 0,
      cacheEvictions: 0,
      prefetchIssued: 0,
      prefetchHits: 0,
      coalescedReads: 0,
      crossLaneCoalesced: 0,
      bytesServedFromCache: 0,
      bytesFetchedFromNetwork: 0,
      retryAttempts: 0,
    };
  }

  get cacheMaxBytes() {
    return this._cacheMaxBytes;
  }

  get chunkSize() {
    return this._chunkSize;
  }

  get readAheadChunks() {
    return this._readAheadChunks;
  }

  get cacheBytes() {
    return this._cacheBytes;
  }

  isCacheableUrl(url) {
    if (this._useDefaultCacheable && typeof url === 'string') {
      const cached = this._cacheableUrlCache.get(url);
      if (cached !== undefined) {
        return cached;
      }
      const res = isCacheableImmutableUrl(url);
      setBoundedMapEntry(this._cacheableUrlCache, url, res, HTTPFS_MAX_TRACKED_URLS);
      return res;
    }
    return Boolean(this._isCacheableFn(url));
  }

  getKnownSize(url) {
    const val = this._fileSizes.get(url);
    return val !== undefined ? val : null;
  }

  getStats() {
    return {
      enabled: this._cacheMaxBytes > 0,
      cacheMaxBytes: this._cacheMaxBytes,
      chunkSize: this._chunkSize,
      readAheadChunks: this._readAheadChunks,
      adaptiveReadAhead: this._adaptiveReadAhead,
      maxReadAheadChunks: this._maxReadAheadChunks,
      maxConcurrentPrefetches: this._maxConcurrentPrefetches,
      cacheEntries: this._cache.size,
      inFlightRequests: this._inFlight.size,
      activePrefetches: this._activePrefetchCount,
      cacheHits: this._stats.cacheHits,
      cacheMisses: this._stats.cacheMisses,
      cacheBytes: this._cacheBytes,
      cacheEvictions: this._stats.cacheEvictions,
      prefetchIssued: this._stats.prefetchIssued,
      prefetchHits: this._stats.prefetchHits,
      coalescedReads: this._stats.coalescedReads,
      crossLaneCoalesced: this._stats.crossLaneCoalesced,
      bytesServedFromCache: this._stats.bytesServedFromCache,
      bytesFetchedFromNetwork: this._stats.bytesFetchedFromNetwork,
      retryAttempts: this._stats.retryAttempts,
    };
  }

  resetStats() {
    this._stats.cacheHits = 0;
    this._stats.cacheMisses = 0;
    this._stats.cacheEvictions = 0;
    this._stats.prefetchIssued = 0;
    this._stats.prefetchHits = 0;
    this._stats.coalescedReads = 0;
    this._stats.crossLaneCoalesced = 0;
    this._stats.bytesServedFromCache = 0;
    this._stats.bytesFetchedFromNetwork = 0;
    this._stats.retryAttempts = 0;
  }

  clear(options = {}) {
    this._generation += 1;
    this._cache.clear();
    this._urlChunks.clear();
    this._cacheBytes = 0;
    this._mruKey = null;
    this._mruEntry = null;
    this._seqState.clear();
    this._cacheableUrlCache.clear();
    this._resolveScratch.bytes = null;
    this._resolveScratch.promise = null;
    this._resolveScratch.entry = null;
    if (options && options.clearFileSizes) {
      this._fileSizes.clear();
    }
    if (options && options.resetStats) {
      this.resetStats();
    }
  }

  destroy() {
    this._destroyed = true;
    this.clear({ clearFileSizes: true });
    this._inFlight.clear();
    this._pendingPrefetches.clear();
    this._activePrefetchCount = 0;
  }

  async flushPrefetches() {
    while (this._pendingPrefetches.size > 0) {
      const batch = Array.from(this._pendingPrefetches);
      await Promise.allSettled(batch);
    }
  }

  _requireFetch() {
    const fn = this._fetchImpl || (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    if (typeof fn !== 'function') {
      throw new Error('HttpfsLruChunkCache requires a fetch implementation');
    }
    return fn;
  }

  _recordKnownSize(url, totalSize) {
    if (Number.isSafeInteger(totalSize) && totalSize >= 0) {
      setBoundedMapEntry(this._fileSizes, url, totalSize, HTTPFS_MAX_TRACKED_URLS);
    }
  }

  _lookupCachedEntry(url, chunkIndex) {
    const mru = this._mruEntry;
    if (mru !== null && mru.url === url && mru.chunkIndex === chunkIndex) {
      return mru;
    }
    const urlMap = this._urlChunks.get(url);
    return urlMap !== undefined ? urlMap.get(chunkIndex) : undefined;
  }

  _removeFromUrlIndex(url, chunkIndex) {
    const urlMap = this._urlChunks.get(url);
    if (urlMap !== undefined) {
      urlMap.delete(chunkIndex);
      if (urlMap.size === 0) {
        this._urlChunks.delete(url);
      }
    }
  }

  _touchEntry(key, entry) {
    if (this._mruKey === key) {
      return;
    }
    this._cache.delete(key);
    this._cache.set(key, entry);
    this._mruKey = key;
    this._mruEntry = entry;
  }

  _insertEntry(key, url, chunkIndex, bytes, isPrefetch, consumedPrefetch, takeOwnership = false) {
    if (this._cacheMaxBytes <= 0 || !(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
      return;
    }
    if (bytes.byteLength > this._cacheMaxBytes) {
      return;
    }

    const existing = this._cache.get(key);
    if (existing) {
      this._cacheBytes -= existing.byteLength;
      this._cache.delete(key);
      this._removeFromUrlIndex(existing.url, existing.chunkIndex);
      if (this._mruKey === key) {
        this._mruKey = null;
        this._mruEntry = null;
      }
    }

    while (this._cacheBytes + bytes.byteLength > this._cacheMaxBytes && this._cache.size > 0) {
      const oldestKey = this._cache.keys().next().value;
      const oldest = this._cache.get(oldestKey);
      this._cache.delete(oldestKey);
      if (this._mruKey === oldestKey) {
        this._mruKey = null;
        this._mruEntry = null;
      }
      if (oldest) {
        this._cacheBytes -= oldest.byteLength;
        this._removeFromUrlIndex(oldest.url, oldest.chunkIndex);
      }
      this._stats.cacheEvictions += 1;
    }

    // Take ownership directly for exact-sized freshly fetched network buffers (zero extra copy);
    // otherwise copy into an exact-sized Uint8Array so oversized backing buffers are never pinned.
    let stored;
    if (
      takeOwnership &&
      bytes.byteOffset === 0 &&
      bytes.byteLength === bytes.buffer.byteLength
    ) {
      stored = bytes;
    } else {
      stored = new Uint8Array(bytes.byteLength);
      stored.set(bytes);
    }

    const entry = {
      key,
      url,
      chunkIndex,
      bytes: stored,
      byteLength: stored.byteLength,
      prefetched: Boolean(isPrefetch),
      consumedPrefetch: Boolean(consumedPrefetch),
      _lastSliceStart: -1,
      _lastSliceLen: -1,
      _lastSliceView: null,
    };
    this._cache.set(key, entry);
    let urlMap = this._urlChunks.get(url);
    if (urlMap === undefined) {
      urlMap = new Map();
      this._urlChunks.set(url, urlMap);
    }
    urlMap.set(chunkIndex, entry);
    this._mruKey = key;
    this._mruEntry = entry;
    this._cacheBytes += stored.byteLength;
  }

  async _fetchRawRangeOnce(url, start, end) {
    const fetchFn = this._requireFetch();
    // no-store: skip Chrome's per-URL HTTP cache lock, which serializes concurrent range requests (#2419).
    const res = await fetchFn(url, {
      method: 'GET',
      cache: 'no-store',
      headers: {
        Range: `bytes=${start}-${end}`,
      },
    });

    if (res.status === 416) {
      const cr = getHeaderCaseInsensitive(res.headers, 'Content-Range');
      const total = parseUnsatisfiedRangeTotal(cr);
      if (total !== null) {
        this._recordKnownSize(url, total);
      }
      return { bytes: EMPTY_UINT8, eof: true, status: 416 };
    }

    if (res.status === 206) {
      const cr = parseContentRangeHeader(getHeaderCaseInsensitive(res.headers, 'Content-Range'));
      if (cr && cr.total !== null) {
        this._recordKnownSize(url, cr.total);
      }
      const rawBuf = await res.arrayBuffer();
      const body = new Uint8Array(rawBuf);
      this._stats.bytesFetchedFromNetwork += body.byteLength;

      const knownTotal = this.getKnownSize(url);
      const reachedKnownEof = knownTotal !== null && start + body.byteLength >= knownTotal;
      const unknownTotalShort =
        knownTotal === null && body.byteLength < end - start + 1;
      return {
        bytes: body,
        eof: reachedKnownEof || unknownTotalShort,
        status: 206,
      };
    }

    if (res.status === 200) {
      const rawBuf = await res.arrayBuffer();
      const full = new Uint8Array(rawBuf);
      this._stats.bytesFetchedFromNetwork += full.byteLength;
      this._recordKnownSize(url, full.byteLength);
      if (start >= full.byteLength) {
        return { bytes: EMPTY_UINT8, eof: true, status: 200 };
      }
      const sliceEnd = Math.min(end + 1, full.byteLength);
      return {
        bytes: full.slice(start, sliceEnd),
        eof: true,
        status: 200,
      };
    }

    const err = new Error(`HTTPFS range request failed (HTTP ${res.status})`);
    err.status = res.status;
    throw err;
  }

  async _fetchRawRange(url, start, end) {
    const maxRetries = this._maxRetries;
    if (maxRetries <= 0) {
      return this._fetchRawRangeOnce(url, start, end);
    }
    const generation = this._generation;
    let attempt = 0;
    while (true) {
      if (this._destroyed || this._generation !== generation) {
        throw new Error('HTTPFS range request aborted');
      }
      try {
        return await this._fetchRawRangeOnce(url, start, end);
      } catch (err) {
        if (this._destroyed || this._generation !== generation) {
          throw err;
        }
        const status = err && typeof err.status === 'number' ? err.status : null;
        const retryable = status === null || isRetryableHttpStatus(status);
        if (!retryable || attempt >= maxRetries) {
          throw err;
        }
        const delayMs = Math.min(
          HTTPFS_MAX_RETRY_BACKOFF_MS,
          this._retryBackoffMs * (1 << attempt),
        );
        attempt += 1;
        this._stats.retryAttempts += 1;
        if (delayMs > 0 && typeof setTimeout === 'function') {
          await new Promise((r) => setTimeout(r, delayMs));
        }
        if (this._destroyed || this._generation !== generation) {
          throw err;
        }
      }
    }
  }

  async _fetchExactRange(url, start, length) {
    if (length <= 0) {
      return EMPTY_UINT8;
    }
    const knownTotal = this.getKnownSize(url);
    if (knownTotal !== null && start >= knownTotal) {
      return EMPTY_UINT8;
    }
    const targetLen =
      knownTotal !== null ? Math.min(length, knownTotal - start) : length;
    if (targetLen <= 0) {
      return EMPTY_UINT8;
    }

    const parts = [];
    let collected = 0;
    while (collected < targetLen) {
      const curStart = start + collected;
      const curKnown = this.getKnownSize(url);
      if (curKnown !== null && curStart >= curKnown) {
        break;
      }
      const remaining =
        curKnown !== null
          ? Math.min(targetLen - collected, curKnown - curStart)
          : targetLen - collected;
      if (remaining <= 0) {
        break;
      }
      const curEnd = curStart + remaining - 1;
      const resp = await this._fetchRawRange(url, curStart, curEnd);
      if (resp.bytes.byteLength > 0) {
        const take =
          resp.bytes.byteLength > remaining
            ? resp.bytes.subarray(0, remaining)
            : resp.bytes;
        parts.push(take);
        collected += take.byteLength;
      }
      if (resp.eof || resp.bytes.byteLength === 0) {
        break;
      }
    }

    if (parts.length === 0) {
      return EMPTY_UINT8;
    }
    if (parts.length === 1) {
      return parts[0];
    }
    const merged = new Uint8Array(collected);
    let cursor = 0;
    for (let i = 0; i < parts.length; i += 1) {
      merged.set(parts[i], cursor);
      cursor += parts[i].byteLength;
    }
    return merged;
  }

  async _fetchExactRangeInto(url, start, length, dst, dstOffset) {
    if (length <= 0) {
      return 0;
    }
    const knownTotal = this.getKnownSize(url);
    if (knownTotal !== null && start >= knownTotal) {
      return 0;
    }
    const targetLen =
      knownTotal !== null ? Math.min(length, knownTotal - start) : length;
    if (targetLen <= 0) {
      return 0;
    }

    let collected = 0;
    while (collected < targetLen) {
      const curStart = start + collected;
      const curKnown = this.getKnownSize(url);
      if (curKnown !== null && curStart >= curKnown) {
        break;
      }
      const remaining =
        curKnown !== null
          ? Math.min(targetLen - collected, curKnown - curStart)
          : targetLen - collected;
      if (remaining <= 0) {
        break;
      }
      const curEnd = curStart + remaining - 1;
      const resp = await this._fetchRawRange(url, curStart, curEnd);
      if (resp.bytes.byteLength > 0) {
        const copyLen = Math.min(resp.bytes.byteLength, remaining);
        if (copyLen > 0) {
          copyBytesInto(resp.bytes, 0, dst, dstOffset + collected, copyLen);
          collected += copyLen;
        }
      }
      if (resp.eof || resp.bytes.byteLength === 0) {
        break;
      }
    }
    return collected;
  }

  async _fetchChunkNetwork(url, chunkIndex) {
    const chunkStart = chunkIndex * this._chunkSize;
    const chunkBytes = await this._fetchExactRange(url, chunkStart, this._chunkSize);
    if (chunkBytes.byteLength < this._chunkSize && !this._fileSizes.has(url)) {
      this._recordKnownSize(url, chunkStart + chunkBytes.byteLength);
    }
    return chunkBytes;
  }

  _startChunkFetch(url, chunkIndex, isPrefetch, originLane = -1) {
    const key = makeHttpfsChunkKey(url, chunkIndex);
    const generation = this._generation;
    const prefetchFlag = Boolean(isPrefetch);
    const inFlightEntry = {
      promise: null,
      isPrefetch: prefetchFlag,
      prefetchHitCounted: false,
      originLane: typeof originLane === 'number' && originLane >= 0 ? Math.floor(originLane) : -1,
    };

    if (prefetchFlag) {
      this._activePrefetchCount += 1;
    }

    const promise = this._fetchChunkNetwork(url, chunkIndex).then(
      (chunkBytes) => {
        if (prefetchFlag) {
          this._activePrefetchCount = Math.max(0, this._activePrefetchCount - 1);
        }
        if (this._inFlight.get(key) === inFlightEntry) {
          this._inFlight.delete(key);
        }
        if (
          chunkBytes.byteLength > 0 &&
          this._cacheMaxBytes > 0 &&
          this._generation === generation
        ) {
          this._insertEntry(
            key,
            url,
            chunkIndex,
            chunkBytes,
            inFlightEntry.isPrefetch,
            inFlightEntry.prefetchHitCounted,
            true,
          );
        }
        return chunkBytes;
      },
      (err) => {
        if (prefetchFlag) {
          this._activePrefetchCount = Math.max(0, this._activePrefetchCount - 1);
        }
        if (this._inFlight.get(key) === inFlightEntry) {
          this._inFlight.delete(key);
        }
        throw err;
      },
    );

    inFlightEntry.promise = promise;
    this._inFlight.set(key, inFlightEntry);

    if (prefetchFlag) {
      this._stats.prefetchIssued += 1;
      const tracked = promise.catch(() => {});
      this._pendingPrefetches.add(tracked);
      tracked.finally(() => {
        this._pendingPrefetches.delete(tracked);
      });
    } else {
      this._stats.cacheMisses += 1;
    }

    return promise;
  }

  _updateSequentialState(url, offset, length, laneIndex = -1) {
    const startChunk = Math.floor(offset / this._chunkSize);
    const endChunk = Math.floor((offset + length - 1) / this._chunkSize);
    const prev = this._seqState.get(url) || null;
    const maxClusterGap = Math.min(this._chunkSize >> 1, 64 * 1024);

    let isSequential = false;
    if (prev !== null) {
      if (offset === prev.lastEndOffset || offset === prev.frontierEndOffset) {
        isSequential = true;
      } else if (
        (startChunk === prev.lastChunkIndex + 1 || startChunk === prev.frontierChunkIndex + 1) &&
        offset > prev.lastOffset
      ) {
        isSequential = true;
      } else if (
        offset > prev.lastEndOffset &&
        offset - prev.lastEndOffset <= maxClusterGap
      ) {
        // Forward-clustered reads with small sector/entry alignment gaps (e.g. RPF9 2K/4K padding).
        isSequential = true;
      } else if (
        laneIndex >= 0 &&
        offset !== prev.lastOffset &&
        offset > prev.lastOffset - this._chunkSize &&
        offset <= prev.frontierEndOffset + this._chunkSize &&
        (offset + length > prev.frontierEndOffset || endChunk >= prev.frontierChunkIndex)
      ) {
        // Multi-lane out-of-order sequential bursts advancing within +/-1 chunk of the stream frontier.
        isSequential = true;
      }
    }

    const sequentialCount = isSequential ? prev.sequentialCount + 1 : 0;
    const frontierEndOffset = isSequential
      ? Math.max(prev.frontierEndOffset, offset + length)
      : offset + length;
    const frontierChunkIndex = isSequential
      ? Math.max(prev.frontierChunkIndex, endChunk)
      : endChunk;
    if (prev !== null) {
      prev.lastOffset = offset;
      prev.lastLength = length;
      prev.lastEndOffset = offset + length;
      prev.lastChunkIndex = endChunk;
      prev.frontierEndOffset = frontierEndOffset;
      prev.frontierChunkIndex = frontierChunkIndex;
      prev.sequentialCount = sequentialCount;
    } else {
      const nextState = {
        lastOffset: offset,
        lastLength: length,
        lastEndOffset: offset + length,
        lastChunkIndex: endChunk,
        frontierEndOffset,
        frontierChunkIndex,
        sequentialCount,
      };
      setBoundedMapEntry(this._seqState, url, nextState, HTTPFS_MAX_TRACKED_URLS);
    }
    const out = this._seqScratchResult;
    out.isSequential = isSequential;
    out.sequentialCount = sequentialCount;
    out.endChunk = frontierChunkIndex;
    return out;
  }

  _computeAdaptivePrefetchCount(sequentialCount, maxBudgetChunks) {
    const base = this._readAheadChunks;
    if (base <= 0 || maxBudgetChunks < 2) {
      return 0;
    }
    let desired = base;
    if (this._adaptiveReadAhead && this._maxReadAheadChunks > base) {
      if (sequentialCount >= 8) {
        desired = Math.min(this._maxReadAheadChunks, base * 4);
      } else if (sequentialCount >= 4) {
        desired = Math.min(this._maxReadAheadChunks, base * 2);
      }
    }
    // Never let adaptive ramp exceed half the LRU capacity (prevents self-eviction thrash),
    // while still honoring explicit `readAheadChunks` up to `maxBudgetChunks - 1`.
    const adaptiveBudgetCap = Math.max(base, Math.floor(maxBudgetChunks / 2));
    return Math.max(0, Math.min(desired, adaptiveBudgetCap, maxBudgetChunks - 1));
  }

  _schedulePrefetches(url, endChunk, sequentialCount) {
    if (
      this._cacheMaxBytes <= 0 ||
      this._readAheadChunks <= 0 ||
      sequentialCount < this._sequentialThreshold
    ) {
      return;
    }
    const maxBudgetChunks = Math.floor(this._cacheMaxBytes / this._chunkSize);
    if (maxBudgetChunks < 2) {
      return;
    }
    const prefetchCount = this._computeAdaptivePrefetchCount(sequentialCount, maxBudgetChunks);
    if (prefetchCount <= 0) {
      return;
    }
    const knownTotal = this.getKnownSize(url);
    const urlMap = this._urlChunks.get(url);

    for (let i = 1; i <= prefetchCount; i += 1) {
      if (this._activePrefetchCount >= this._maxConcurrentPrefetches) {
        break;
      }
      const targetChunk = endChunk + i;
      const targetStart = targetChunk * this._chunkSize;
      if (knownTotal !== null && targetStart >= knownTotal) {
        break;
      }
      if (urlMap !== undefined && urlMap.has(targetChunk)) {
        continue;
      }
      const key = makeHttpfsChunkKey(url, targetChunk);
      if (this._inFlight.has(key)) {
        continue;
      }
      this._startChunkFetch(url, targetChunk, true);
    }
  }

  async probe(url) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new Error('HTTPFS probe requires a non-empty URL');
    }
    if (this._fileSizes.has(url)) {
      return { size: this._fileSizes.get(url) };
    }
    if (this._lookupCachedEntry(url, 0) !== undefined) {
      return { size: this.getKnownSize(url) };
    }
    await this._fetchRawRange(url, 0, 0);
    return { size: this.getKnownSize(url) };
  }

  _resolveChunkHandle(url, chunkIdx, laneIndex, outHandle = null) {
    const target = outHandle || { fromCache: false, bytes: null, promise: null, entry: null };
    const cached = this._lookupCachedEntry(url, chunkIdx);
    if (cached !== undefined) {
      this._touchEntry(cached.key, cached);
      this._stats.cacheHits += 1;
      if (cached.prefetched && !cached.consumedPrefetch) {
        cached.consumedPrefetch = true;
        this._stats.prefetchHits += 1;
      }
      target.fromCache = true;
      target.bytes = cached.bytes;
      target.promise = null;
      target.entry = cached;
      return target;
    }

    const key = makeHttpfsChunkKey(url, chunkIdx);
    const existingInFlight = this._inFlight.get(key);
    if (existingInFlight) {
      this._stats.coalescedReads += 1;
      const sameExplicitDemandLane =
        laneIndex >= 0 &&
        existingInFlight.originLane >= 0 &&
        existingInFlight.originLane === laneIndex &&
        !existingInFlight.isPrefetch;
      if (!sameExplicitDemandLane) {
        this._stats.crossLaneCoalesced += 1;
      }
      if (existingInFlight.isPrefetch && !existingInFlight.prefetchHitCounted) {
        existingInFlight.prefetchHitCounted = true;
        this._stats.prefetchHits += 1;
      }
      target.fromCache = false;
      target.bytes = null;
      target.promise = existingInFlight.promise;
      target.entry = null;
      return target;
    }

    const promise = this._startChunkFetch(url, chunkIdx, false, laneIndex);
    target.fromCache = false;
    target.bytes = null;
    target.promise = promise;
    target.entry = null;
    return target;
  }

  /**
   * Zero-copy synchronous cache read directly into caller-provided `dst` at `dstOffset`.
   * Returns exact bytes written (>= 0) on hit/EOF, or -1 on cache miss/bypass.
   */
  tryReadIntoSync(url, offset, length, dst, dstOffset = 0, options = null) {
    const off = typeof offset === 'number' && Number.isInteger(offset) && offset >= 0
      ? offset
      : toSafeNonNegNumber(offset, 'offset');
    const len = typeof length === 'number' && Number.isInteger(length) && length >= 0
      ? length
      : toSafeNonNegNumber(length, 'length');
    if (len === 0) {
      return 0;
    }
    if (this._cacheMaxBytes <= 0 || !this.isCacheableUrl(url)) {
      return -1;
    }

    const knownTotal = this.getKnownSize(url);
    if (knownTotal !== null && off >= knownTotal) {
      return 0;
    }

    const effectiveEnd = knownTotal !== null ? Math.min(off + len, knownTotal) : off + len;
    const effectiveLen = effectiveEnd - off;
    if (effectiveLen <= 0) {
      return 0;
    }

    const laneIndex =
      options && typeof options.laneIndex === 'number' && options.laneIndex >= 0
        ? Math.floor(options.laneIndex)
        : -1;
    const trackSequential = !(options && options.trackSequential === false);

    const chunkSize = this._chunkSize;
    const firstChunk = Math.floor(off / chunkSize);
    const lastChunk = Math.floor((effectiveEnd - 1) / chunkSize);

    // Fast path (99% of reads): single cached chunk -> zero intermediate arrays, strings, or buffers!
    if (firstChunk === lastChunk) {
      const entry = this._lookupCachedEntry(url, firstChunk);
      if (entry === undefined) {
        return -1;
      }
      this._touchEntry(entry.key, entry);
      this._stats.cacheHits += 1;
      if (entry.prefetched && !entry.consumedPrefetch) {
        entry.consumedPrefetch = true;
        this._stats.prefetchHits += 1;
      }

      const sliceStart = off - firstChunk * chunkSize;
      const available = Math.max(0, entry.byteLength - sliceStart);
      const copyLen = Math.min(effectiveLen, available);
      if (copyLen > 0) {
        copyCachedChunkSliceInto(entry, sliceStart, dst, dstOffset, copyLen);
        this._stats.bytesServedFromCache += copyLen;
        if (trackSequential) {
          const seq = this._updateSequentialState(url, off, copyLen, laneIndex);
          if (seq.isSequential) {
            this._schedulePrefetches(url, seq.endChunk, seq.sequentialCount);
          }
        }
      }
      return copyLen;
    }

    // Multi-chunk path: confirm all chunks are resident before mutating dst or LRU state.
    const urlMap = this._urlChunks.get(url);
    if (urlMap === undefined) {
      return -1;
    }
    for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
      if (!urlMap.has(idx)) {
        return -1;
      }
    }

    let cursor = 0;
    for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
      const entry = urlMap.get(idx);
      this._touchEntry(entry.key, entry);
      this._stats.cacheHits += 1;
      if (entry.prefetched && !entry.consumedPrefetch) {
        entry.consumedPrefetch = true;
        this._stats.prefetchHits += 1;
      }

      const chunkStart = idx * chunkSize;
      const sliceStart = Math.max(0, off - chunkStart);
      const remaining = effectiveLen - cursor;
      const available = Math.max(0, entry.byteLength - sliceStart);
      const copyLen = Math.min(remaining, available);
      if (copyLen > 0) {
        copyCachedChunkSliceInto(entry, sliceStart, dst, dstOffset + cursor, copyLen);
        cursor += copyLen;
        this._stats.bytesServedFromCache += copyLen;
      }
      if (entry.byteLength < chunkSize) {
        break;
      }
    }

    if (cursor > 0 && trackSequential) {
      const seq = this._updateSequentialState(url, off, cursor, laneIndex);
      if (seq.isSequential) {
        this._schedulePrefetches(url, seq.endChunk, seq.sequentialCount);
      }
    }
    return cursor;
  }

  tryReadSync(url, offset, length, options = null) {
    const off = toSafeNonNegNumber(offset, 'offset');
    const len = toSafeNonNegNumber(length, 'length');
    if (len === 0) {
      return EMPTY_UINT8;
    }
    if (this._cacheMaxBytes <= 0 || !this.isCacheableUrl(url)) {
      return null;
    }

    const knownTotal = this.getKnownSize(url);
    if (knownTotal !== null && off >= knownTotal) {
      return EMPTY_UINT8;
    }

    const effectiveEnd = knownTotal !== null ? Math.min(off + len, knownTotal) : off + len;
    const effectiveLen = effectiveEnd - off;
    if (effectiveLen <= 0) {
      return EMPTY_UINT8;
    }

    const chunkSize = this._chunkSize;
    const firstChunk = Math.floor(off / chunkSize);
    const lastChunk = Math.floor((effectiveEnd - 1) / chunkSize);

    // Single-chunk fast path: single native slice copy (isolated from cached chunk, zero array alloc).
    if (firstChunk === lastChunk) {
      const entry = this._lookupCachedEntry(url, firstChunk);
      if (entry === undefined) {
        return null;
      }
      this._touchEntry(entry.key, entry);
      this._stats.cacheHits += 1;
      if (entry.prefetched && !entry.consumedPrefetch) {
        entry.consumedPrefetch = true;
        this._stats.prefetchHits += 1;
      }

      const sliceStart = off - firstChunk * chunkSize;
      const available = Math.max(0, entry.byteLength - sliceStart);
      const copyLen = Math.min(effectiveLen, available);
      const result = copyLen > 0 ? entry.bytes.slice(sliceStart, sliceStart + copyLen) : EMPTY_UINT8;
      if (copyLen > 0) {
        this._stats.bytesServedFromCache += copyLen;
        const laneIndex =
          options && typeof options.laneIndex === 'number' && options.laneIndex >= 0
            ? Math.floor(options.laneIndex)
            : -1;
        const trackSequential = !(options && options.trackSequential === false);
        if (trackSequential) {
          const seq = this._updateSequentialState(url, off, copyLen, laneIndex);
          if (seq.isSequential) {
            this._schedulePrefetches(url, seq.endChunk, seq.sequentialCount);
          }
        }
      }
      return result;
    }

    const urlMap = this._urlChunks.get(url);
    if (urlMap === undefined) {
      return null;
    }
    for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
      if (!urlMap.has(idx)) {
        return null;
      }
    }

    const out = new Uint8Array(effectiveLen);
    const written = this.tryReadIntoSync(url, off, effectiveLen, out, 0, options);
    if (written < 0) {
      return null;
    }
    return written === out.byteLength ? out : out.slice(0, written);
  }

  /**
   * Zero-copy async read directly into caller-provided `dst` at `dstOffset`.
   * Resolves to exact bytes written (>= 0) without intermediate payload copies.
   */
  async readInto(url, offset, length, dst, dstOffset = 0, options = {}) {
    const off = typeof offset === 'number' && Number.isInteger(offset) && offset >= 0
      ? offset
      : toSafeNonNegNumber(offset, 'offset');
    const len = typeof length === 'number' && Number.isInteger(length) && length >= 0
      ? length
      : toSafeNonNegNumber(length, 'length');
    if (len === 0) {
      return 0;
    }

    const trackSequential = !(options && options.trackSequential === false);
    const laneIndex =
      options && typeof options.laneIndex === 'number' && options.laneIndex >= 0
        ? Math.floor(options.laneIndex)
        : -1;
    const knownTotalBefore = this.getKnownSize(url);
    if (knownTotalBefore !== null && off >= knownTotalBefore) {
      return 0;
    }

    if (this._cacheMaxBytes <= 0 || !this.isCacheableUrl(url)) {
      this._stats.cacheMisses += 1;
      return this._fetchExactRangeInto(url, off, len, dst, dstOffset);
    }

    const effectiveEndBefore =
      knownTotalBefore !== null ? Math.min(off + len, knownTotalBefore) : off + len;
    const effectiveLenBefore = effectiveEndBefore - off;
    if (effectiveLenBefore <= 0) {
      return 0;
    }

    const chunkSize = this._chunkSize;
    const firstChunk = Math.floor(off / chunkSize);
    let lastChunk = Math.floor((effectiveEndBefore - 1) / chunkSize);

    let hasSeqInfo = false;
    let seqIsSequential = false;
    let seqCount = 0;
    let seqEndChunk = 0;
    let prefetchScheduledEarly = false;
    if (trackSequential) {
      const seqInfo = this._updateSequentialState(url, off, effectiveLenBefore, laneIndex);
      hasSeqInfo = true;
      seqIsSequential = seqInfo.isSequential;
      seqCount = seqInfo.sequentialCount;
      seqEndChunk = seqInfo.endChunk;
      if (seqIsSequential && knownTotalBefore !== null) {
        this._schedulePrefetches(url, seqEndChunk, seqCount);
        prefetchScheduledEarly = true;
      }
    }

    let cursor = 0;

    // Single-chunk fast path: zero Map / array / wrapper allocations!
    if (firstChunk === lastChunk) {
      const h = this._resolveChunkHandle(url, firstChunk, laneIndex, this._resolveScratch);
      const fromCache = h.fromCache;
      const entry = h.entry;
      const chunkBytes = fromCache ? h.bytes : await h.promise;
      if (chunkBytes && chunkBytes.byteLength > 0) {
        const sliceStart = off - firstChunk * chunkSize;
        const available = Math.max(0, chunkBytes.byteLength - sliceStart);
        const copyLen = Math.min(effectiveLenBefore, available);
        if (copyLen > 0) {
          if (entry !== null) {
            copyCachedChunkSliceInto(entry, sliceStart, dst, dstOffset, copyLen);
          } else {
            copyBytesInto(chunkBytes, sliceStart, dst, dstOffset, copyLen);
          }
          cursor = copyLen;
          if (fromCache) {
            this._stats.bytesServedFromCache += copyLen;
          }
        }
      }
    } else {
      const spanCount = lastChunk - firstChunk + 1;
      const chunkBytesArr = new Array(spanCount);
      const chunkFromCacheArr = new Array(spanCount);
      const chunkEntryArr = new Array(spanCount);

      if (knownTotalBefore === null) {
        const firstHandle = this._resolveChunkHandle(url, firstChunk, laneIndex, this._resolveScratch);
        const firstFromCache = firstHandle.fromCache;
        const firstEntry = firstHandle.entry;
        const firstBytes = firstFromCache ? firstHandle.bytes : await firstHandle.promise;
        chunkBytesArr[0] = firstBytes;
        chunkFromCacheArr[0] = firstFromCache;
        chunkEntryArr[0] = firstEntry;

        if (firstBytes.byteLength < chunkSize) {
          lastChunk = firstChunk;
        } else {
          const knownAfterFirst = this.getKnownSize(url);
          if (knownAfterFirst !== null) {
            const clampedEnd = Math.min(off + len, knownAfterFirst);
            lastChunk =
              clampedEnd <= off ? firstChunk : Math.floor((clampedEnd - 1) / chunkSize);
          }
        }

        // Now that file size / EOF status is known from chunk 0, kick off sequential prefetches
        // immediately so they overlap with the remaining chunks of this read.
        if (
          trackSequential &&
          hasSeqInfo &&
          seqIsSequential &&
          !prefetchScheduledEarly &&
          this.getKnownSize(url) !== null
        ) {
          this._schedulePrefetches(url, Math.max(seqEndChunk, lastChunk), seqCount);
          prefetchScheduledEarly = true;
        }

        if (lastChunk > firstChunk) {
          const restPromises = [];
          for (let idx = firstChunk + 1; idx <= lastChunk; idx += 1) {
            const slot = idx - firstChunk;
            const h = this._resolveChunkHandle(url, idx, laneIndex, this._resolveScratch);
            if (h.fromCache) {
              chunkBytesArr[slot] = h.bytes;
              chunkFromCacheArr[slot] = true;
              chunkEntryArr[slot] = h.entry;
            } else {
              chunkFromCacheArr[slot] = false;
              chunkEntryArr[slot] = null;
              restPromises.push(
                h.promise.then((bytes) => {
                  chunkBytesArr[slot] = bytes;
                }),
              );
            }
          }
          if (restPromises.length > 0) {
            await Promise.all(restPromises);
          }
        }
      } else {
        const pending = [];
        for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
          const slot = idx - firstChunk;
          const h = this._resolveChunkHandle(url, idx, laneIndex, this._resolveScratch);
          if (h.fromCache) {
            chunkBytesArr[slot] = h.bytes;
            chunkFromCacheArr[slot] = true;
            chunkEntryArr[slot] = h.entry;
          } else {
            chunkFromCacheArr[slot] = false;
            chunkEntryArr[slot] = null;
            pending.push(
              h.promise.then((bytes) => {
                chunkBytesArr[slot] = bytes;
              }),
            );
          }
        }
        if (pending.length > 0) {
          await Promise.all(pending);
        }
      }

      for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
        const slot = idx - firstChunk;
        const bytes = chunkBytesArr[slot];
        if (!bytes || bytes.byteLength === 0) {
          break;
        }
        const chunkStart = idx * chunkSize;
        const sliceStart = Math.max(0, off - chunkStart);
        const remaining = effectiveLenBefore - cursor;
        const available = Math.max(0, bytes.byteLength - sliceStart);
        const copyLen = Math.min(remaining, available);
        if (copyLen > 0) {
          const entry = chunkEntryArr[slot];
          if (entry !== null && entry !== undefined) {
            copyCachedChunkSliceInto(entry, sliceStart, dst, dstOffset + cursor, copyLen);
          } else {
            copyBytesInto(bytes, sliceStart, dst, dstOffset + cursor, copyLen);
          }
          cursor += copyLen;
          if (chunkFromCacheArr[slot]) {
            this._stats.bytesServedFromCache += copyLen;
          }
        }
        if (bytes.byteLength < chunkSize) {
          break;
        }
      }
    }

    if (trackSequential && hasSeqInfo) {
      if (cursor < effectiveLenBefore) {
        const state = this._seqState.get(url);
        if (state && state.lastOffset === off) {
          const prevEnd = off + effectiveLenBefore;
          state.lastLength = cursor;
          state.lastEndOffset = off + cursor;
          state.lastChunkIndex =
            cursor > 0 ? Math.floor((off + cursor - 1) / chunkSize) : firstChunk;
          if (state.frontierEndOffset === prevEnd) {
            state.frontierEndOffset = state.lastEndOffset;
            state.frontierChunkIndex = state.lastChunkIndex;
          }
        }
      }
      if (seqIsSequential && !prefetchScheduledEarly && cursor > 0) {
        const finalEndChunk = Math.floor((off + cursor - 1) / chunkSize);
        this._schedulePrefetches(url, Math.max(seqEndChunk, finalEndChunk), seqCount);
      }
    }

    return cursor;
  }

  async read(url, offset, length, options = {}) {
    const off = toSafeNonNegNumber(offset, 'offset');
    const len = toSafeNonNegNumber(length, 'length');
    if (len === 0) {
      return EMPTY_UINT8;
    }

    const knownTotalBefore = this.getKnownSize(url);
    if (knownTotalBefore !== null && off >= knownTotalBefore) {
      return EMPTY_UINT8;
    }

    // Opt-out (cacheMaxBytes === 0) or non-immutable URL: direct HTTP Range read without caching.
    if (this._cacheMaxBytes <= 0 || !this.isCacheableUrl(url)) {
      this._stats.cacheMisses += 1;
      return this._fetchExactRange(url, off, len);
    }

    const effectiveEndBefore =
      knownTotalBefore !== null ? Math.min(off + len, knownTotalBefore) : off + len;
    const effectiveLenBefore = effectiveEndBefore - off;
    if (effectiveLenBefore <= 0) {
      return EMPTY_UINT8;
    }

    const out = new Uint8Array(effectiveLenBefore);
    const written = await this.readInto(url, off, effectiveLenBefore, out, 0, options);
    return written === out.byteLength ? out : out.slice(0, written);
  }
}

function hasHttpRangeCacheOptions(opts) {
  return Boolean(
    opts &&
      (typeof opts.fetchImpl === 'function' ||
        typeof opts.fetch === 'function' ||
        opts.chunkCache !== undefined ||
        opts.baseUrl !== undefined ||
        opts.gameBase !== undefined ||
        opts.shadersBase !== undefined ||
        opts.dataBase !== undefined ||
        typeof opts.urlResolver === 'function' ||
        opts.cacheMaxBytes !== undefined ||
        opts.chunkSize !== undefined ||
        opts.readAheadChunks !== undefined ||
        opts.enableHttpRange === true),
  );
}

function createSharedMailboxHostState(options = {}, defaultReadAheadEnabled = false, slotCount = 1) {
  const opts = options && typeof options === 'object' ? options : {};
  const backend = opts.backend || null;
  const hasExternalBackend = Boolean(
    opts.rangeCache ||
      typeof opts.getRangeCache === 'function' ||
      typeof opts.open === 'function' ||
      typeof opts.read === 'function' ||
      typeof opts.readInto === 'function' ||
      typeof opts.tryReadIntoSync === 'function' ||
      (backend &&
        (typeof backend.open === 'function' ||
          typeof backend.read === 'function' ||
          typeof backend.readInto === 'function' ||
          typeof backend.tryReadIntoSync === 'function')),
  );

  let chunkCache = null;
  let ownsChunkCache = false;
  if (opts.chunkCache && typeof opts.chunkCache.read === 'function') {
    chunkCache = opts.chunkCache;
  } else if (!hasExternalBackend && hasHttpRangeCacheOptions(opts)) {
    chunkCache = new HttpfsLruChunkCache({
      fetchImpl: opts.fetchImpl,
      fetch: opts.fetch,
      cacheMaxBytes: opts.cacheMaxBytes,
      chunkSize: opts.chunkSize,
      readAheadChunks: opts.readAheadChunks,
      adaptiveReadAhead: opts.adaptiveReadAhead,
      maxReadAheadChunks: opts.maxReadAheadChunks,
      maxConcurrentPrefetches: opts.maxConcurrentPrefetches,
      maxRetries: opts.maxRetries,
      retryBackoffMs: opts.retryBackoffMs,
      sequentialThreshold: opts.sequentialThreshold,
      isCacheableUrl: opts.isCacheableUrl,
    });
    ownsChunkCache = true;
  }

  return {
    slotCount: Math.max(1, Math.floor(Number(slotCount) || 1)),
    handles: new Map(),
    nextHandle: 1,
    handleRecords: new Map(),
    closedOrder: [],
    manifestIndex: null,
    manifestIndexSource: null,
    manifestIndexFiles: null,
    manifestIndexLen: -1,
    now: typeof opts.now === 'function' ? opts.now : defaultNowMs,
    readAhead: normalizeReadAheadConfig(opts, defaultReadAheadEnabled),
    chunkCache,
    ownsChunkCache,
    urlConfig: {
      baseUrl: opts.baseUrl,
      gameBase: opts.gameBase,
      shadersBase: opts.shadersBase,
      dataBase: opts.dataBase,
      urlResolver: opts.urlResolver,
    },
    stats: {
      requests: 0,
      syncFastPathHits: 0,
      asyncPathHits: 0,
      burstReads: 0,
      totalWaitMs: 0,
      waitSamples: 0,
      maxWaitMs: 0,
      activePendingSlots: 0,
      peakPendingSlots: 0,
      activeLanes: 0,
      peakActiveLanes: 0,
      readAheadBytesServed: 0,
      readAheadHits: 0,
      readAheadFetches: 0,
      coalescedSlotReads: 0,
    },
  };
}

function isSharedOrArrayBuffer(buf) {
  if (buf instanceof ArrayBuffer) return true;
  if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) return true;
  return false;
}

function assertValidMailboxBuffer(sab) {
  if (!isSharedOrArrayBuffer(sab)) {
    throw new TypeError('HttpfsMailbox requires a SharedArrayBuffer (or ArrayBuffer)');
  }
  if (sab.byteLength < HTTPFS_HEADER_BYTES) {
    throw new RangeError(
      `HttpfsMailbox buffer too small: ${sab.byteLength} < ${HTTPFS_HEADER_BYTES}`,
    );
  }
}

function normalizeRelPath(relPath) {
  if (typeof relPath !== 'string' || relPath.length === 0) {
    throw new Error('HTTPFS path must be a non-empty string');
  }
  const len = relPath.length;
  let start = 0;
  while (start < len && relPath.charCodeAt(start) === 47) {
    start += 1;
  }
  if (start === len) {
    throw new Error(`Invalid HTTPFS path: ${relPath}`);
  }
  let segStart = start;
  for (let i = start; i < len; i += 1) {
    const c = relPath.charCodeAt(i);
    if (c === 92 || c === 0) {
      throw new Error(`Invalid HTTPFS path: ${relPath}`);
    }
    if (c === 47) {
      const segLen = i - segStart;
      if (
        segLen === 0 ||
        (segLen === 1 && relPath.charCodeAt(segStart) === 46) ||
        (segLen === 2 &&
          relPath.charCodeAt(segStart) === 46 &&
          relPath.charCodeAt(segStart + 1) === 46)
      ) {
        throw new Error(`Invalid HTTPFS path segment in: ${relPath}`);
      }
      segStart = i + 1;
    }
  }
  const lastLen = len - segStart;
  if (
    lastLen === 0 ||
    (lastLen === 1 && relPath.charCodeAt(segStart) === 46) ||
    (lastLen === 2 &&
      relPath.charCodeAt(segStart) === 46 &&
      relPath.charCodeAt(segStart + 1) === 46)
  ) {
    throw new Error(`Invalid HTTPFS path segment in: ${relPath}`);
  }
  return start === 0 ? relPath : relPath.slice(start);
}

function toSafeUint64BigInt(value, label) {
  if (typeof value === 'bigint') {
    if (value < 0n) {
      throw new RangeError(`${label} must be non-negative`);
    }
    return value;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0 || !Number.isInteger(value)) {
      throw new RangeError(`${label} must be a non-negative integer`);
    }
    return BigInt(value);
  }
  throw new TypeError(`${label} must be a Number or BigInt`);
}

function toSafeNonNegNumber(value, label) {
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0 || !Number.isInteger(value)) {
      throw new RangeError(`${label} must be a non-negative integer`);
    }
    return value;
  }
  if (typeof value === 'bigint') {
    if (value < 0n || value > MAX_SAFE_INT_BIGINT) {
      throw new RangeError(`${label} out of safe integer range`);
    }
    return Number(value);
  }
  throw new TypeError(`${label} must be a Number or BigInt`);
}

function initHttpfsMailbox(sab, payloadCapacity) {
  assertValidMailboxBuffer(sab);
  const available = sab.byteLength - HTTPFS_HEADER_BYTES;
  const maxCap = Math.min(available, HTTPFS_MAX_PAYLOAD_BYTES);
  const requested =
    payloadCapacity === undefined || payloadCapacity === null || payloadCapacity === 0
      ? maxCap
      : Math.min(Math.floor(payloadCapacity), maxCap);

  if (!Number.isInteger(requested) || requested < 0) {
    throw new RangeError(`Invalid payloadCapacity: ${payloadCapacity}`);
  }

  const header = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
  const statusView = new Int32Array(sab, 0, 1);

  header.setUint32(HttpfsOffsets.OP, HttpfsOp.None, true);
  header.setInt32(HttpfsOffsets.HANDLE, -1, true);
  header.setUint32(HttpfsOffsets.PAYLOAD_CAPACITY, requested, true);
  header.setBigUint64(HttpfsOffsets.OFFSET, 0n, true);
  header.setBigUint64(HttpfsOffsets.LENGTH, 0n, true);
  header.setBigInt64(HttpfsOffsets.RESULT, 0n, true);
  Atomics.store(statusView, 0, HttpfsStatus.Idle);

  return sab;
}

function createHttpfsMailboxBuffer(payloadCapacity = HTTPFS_PAYLOAD_BYTES) {
  if (typeof SharedArrayBuffer === 'undefined') {
    throw new Error('SharedArrayBuffer is unavailable in this environment');
  }
  const cap =
    payloadCapacity === undefined || payloadCapacity === null || payloadCapacity === 0
      ? HTTPFS_PAYLOAD_BYTES
      : Math.min(Math.floor(payloadCapacity), HTTPFS_MAX_PAYLOAD_BYTES);
  if (!Number.isInteger(cap) || cap <= 0) {
    throw new RangeError(`Invalid payloadCapacity: ${payloadCapacity}`);
  }
  const sab = new SharedArrayBuffer(HTTPFS_HEADER_BYTES + cap);
  return initHttpfsMailbox(sab, cap);
}

function effectivePayloadCapacity(headerView, payloadByteLength) {
  const configured = headerView.getUint32(HttpfsOffsets.PAYLOAD_CAPACITY, true);
  const limit = Math.min(payloadByteLength, HTTPFS_MAX_PAYLOAD_BYTES);
  if (configured === 0) {
    return limit;
  }
  return Math.min(configured, limit);
}

function decodeSabUtf8(payloadView, byteLength, scratchOwner = null) {
  if (byteLength <= 0) {
    return '';
  }
  // Pure-ASCII fast path: zero Uint8Array/subarray allocations and zero TextDecoder overhead.
  let allAscii = true;
  for (let i = 0; i < byteLength; i += 1) {
    if (payloadView[i] >= 0x80) {
      allAscii = false;
      break;
    }
  }
  if (allAscii) {
    let out = '';
    let i = 0;
    const limit8 = byteLength - 7;
    for (; i < limit8; i += 8) {
      out += String.fromCharCode(
        payloadView[i],
        payloadView[i + 1],
        payloadView[i + 2],
        payloadView[i + 3],
        payloadView[i + 4],
        payloadView[i + 5],
        payloadView[i + 6],
        payloadView[i + 7],
      );
    }
    for (; i < byteLength; i += 1) {
      out += String.fromCharCode(payloadView[i]);
    }
    return out;
  }

  // Non-ASCII UTF-8 path: TextDecoder.decode rejects views backed by SharedArrayBuffer;
  // copy into a reusable non-shared scratch buffer instead of allocating per request.
  let scratch = scratchOwner ? scratchOwner._pathDecodeScratch : _modulePathDecodeScratch;
  if (!scratch || scratch.byteLength < byteLength) {
    const nextSize = Math.min(
      HTTPFS_PAYLOAD_BYTES,
      Math.max(HTTPFS_INITIAL_PATH_SCRATCH_BYTES, byteLength),
    );
    scratch = new Uint8Array(Math.max(nextSize, byteLength));
    if (scratchOwner) {
      scratchOwner._pathDecodeScratch = scratch;
    } else {
      _modulePathDecodeScratch = scratch;
    }
  }
  if (byteLength <= 256) {
    for (let i = 0; i < byteLength; i += 1) {
      scratch[i] = payloadView[i];
    }
  } else {
    scratch.set(payloadView.subarray(0, byteLength), 0);
  }
  return textDecoder.decode(
    byteLength === scratch.byteLength ? scratch : scratch.subarray(0, byteLength),
  );
}

function isThenable(value) {
  return (
    value !== null &&
    (typeof value === 'object' || typeof value === 'function') &&
    typeof value.then === 'function'
  );
}

function extractReadBytes(res) {
  if (res === null || res === undefined) {
    return undefined;
  }
  const raw =
    typeof res === 'object' &&
    !ArrayBuffer.isView(res) &&
    !(res instanceof ArrayBuffer) &&
    res.bytes !== undefined
      ? res.bytes
      : res;
  if (raw === null || raw === undefined) {
    return undefined;
  }
  if (raw instanceof Uint8Array) {
    return raw;
  }
  if (raw instanceof ArrayBuffer) {
    return new Uint8Array(raw);
  }
  if (ArrayBuffer.isView(raw)) {
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  return null;
}

class HttpfsMailboxHost {
  constructor(sab, options = {}) {
    assertValidMailboxBuffer(sab);
    this.sab = sab;
    this._isShared = typeof SharedArrayBuffer !== 'undefined' && sab instanceof SharedArrayBuffer;
    this._statusView = new Int32Array(sab, 0, 1);
    this._headerView = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
    this._payloadView = new Uint8Array(
      sab,
      HTTPFS_HEADER_BYTES,
      sab.byteLength - HTTPFS_HEADER_BYTES,
    );

    const backend = options.backend || null;
    this._rangeCache = options.rangeCache || null;
    this._getRangeCache = typeof options.getRangeCache === 'function' ? options.getRangeCache : null;
    this._manifest = options.manifest || null;
    this._getManifest = typeof options.getManifest === 'function' ? options.getManifest : null;
    this._probeOnOpen = options.probeOnOpen !== false;
    this._forcePoll = Boolean(options.forcePoll);
    this._fallbackPollMs =
      Number.isInteger(options.fallbackPollMs) && options.fallbackPollMs > 0
        ? options.fallbackPollMs
        : 2;

    this._customOpen =
      typeof options.open === 'function'
        ? options.open
        : backend && typeof backend.open === 'function'
          ? backend.open.bind(backend)
          : null;
    this._customRead =
      typeof options.read === 'function'
        ? options.read
        : backend && typeof backend.read === 'function'
          ? backend.read.bind(backend)
          : null;
    this._customReadInto =
      typeof options.readInto === 'function'
        ? options.readInto
        : backend && typeof backend.readInto === 'function'
          ? backend.readInto.bind(backend)
          : null;
    this._customTryReadIntoSync =
      typeof options.tryReadIntoSync === 'function'
        ? options.tryReadIntoSync
        : backend && typeof backend.tryReadIntoSync === 'function'
          ? backend.tryReadIntoSync.bind(backend)
          : null;
    this._customClose =
      typeof options.close === 'function'
        ? options.close
        : backend && typeof backend.close === 'function'
          ? backend.close.bind(backend)
          : null;
    this._customStat =
      typeof options.stat === 'function'
        ? options.stat
        : backend && typeof backend.stat === 'function'
          ? backend.stat.bind(backend)
          : null;

    this._ownsShared = !(options._sharedState && typeof options._sharedState === 'object');
    this._shared = this._ownsShared
      ? createSharedMailboxHostState(options, false)
      : options._sharedState;
    this._handles = this._shared.handles;
    this._stats = this._shared.stats;
    this._now = this._shared.now;
    this._slotRequests = 0;
    this._slotSyncFastPathHits = 0;
    this._slotAsyncPathHits = 0;
    this._laneIndex =
      Number.isInteger(options._laneIndex) && options._laneIndex >= 0 ? options._laneIndex : -1;
    this._laneReadOptions = { laneIndex: this._laneIndex };
    const raCfg = this._shared.readAhead;
    this._raWindowOpts = {
      path: undefined,
      isVideoStream: false,
      maxReadAheadBytes: raCfg.maxReadAheadBytes,
      baseReadAheadBytes: raCfg.baseReadAheadBytes,
      minReadAheadBytes: raCfg.minReadAheadBytes,
      midReadAheadBytes: raCfg.midReadAheadBytes,
      highReadAheadBytes: raCfg.highReadAheadBytes,
      rampMidThreshold: raCfg.rampMidThreshold,
      rampHighThreshold: raCfg.rampHighThreshold,
    };
    this._pathDecodeScratch = null;
    this._inFlight = false;
    this._inFlightPromise = null;
    this._pool = options._pool || null;
    this._slotActive = false;
    this._hasPendingFinalize = false;
    this._reqStartMs = 0;
    this._reqHandleRec = null;
    this._pendingReadRec = null;
    this._pendingReadOffset = 0;
    this._pendingReadReqLen = 0;
    this._pendingReadProvisionalNext = 0;
    this._running = false;
    this._destroyed = false;
    this._loopPromise = null;
    this._pollTimer = null;
    this._pollResolve = null;
    this._macroChannel = null;
    this._macroResolve = null;

    // Pre-bound async continuations to eliminate per-request closure allocations.
    this._onAsyncDone = () => {
      this._finalizeTiming();
      return true;
    };
    this._onAsyncErrOpenStat = () => {
      this.completeResponse(-2, HttpfsStatus.Error);
      this._finalizeTiming();
      return true;
    };
    this._onAsyncErrReadClose = () => {
      this.completeResponse(-5, HttpfsStatus.Error);
      this._finalizeTiming();
      return true;
    };
    this._onReadIntoComplete = (written) => {
      const rec = this._pendingReadRec;
      const offset = this._pendingReadOffset;
      const reqLen = this._pendingReadReqLen;
      const provisionalNextOffset = this._pendingReadProvisionalNext;
      this._pendingReadRec = null;
      if (typeof written === 'number' && Number.isFinite(written)) {
        if (written < 0) {
          this.completeResponse(Math.trunc(written), HttpfsStatus.Error);
          return;
        }
        const n = written > reqLen ? reqLen : Math.trunc(written);
        if (rec && n < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
          rec.expectedNextOffset = offset + n;
        }
        this.completeResponse(n, HttpfsStatus.ResponseReady);
        return;
      }
      if (written === undefined) {
        this.completeResponse(-9, HttpfsStatus.Error);
        return;
      }
      this.completeResponse(-5, HttpfsStatus.Error);
    };
  }

  get payloadCapacity() {
    return effectivePayloadCapacity(this._headerView, this._payloadView.byteLength);
  }

  get isRunning() {
    return this._running;
  }

  get syncFastPathHits() {
    return this._stats.syncFastPathHits;
  }

  get chunkCache() {
    return this._shared.chunkCache || null;
  }

  flushPrefetches() {
    const cc = this._shared.chunkCache;
    if (cc && typeof cc.flushPrefetches === 'function') {
      return cc.flushPrefetches();
    }
    return Promise.resolve();
  }

  _getOrCreateHandleRecord(handle, isVideoStream = false) {
    let rec = this._shared.handleRecords.get(handle);
    if (!rec) {
      rec = createHandleTelemetryRecord(handle, isVideoStream);
      this._shared.handleRecords.set(handle, rec);
    }
    return rec;
  }

  _initHandleRecordOnOpen(handle, cleanPath) {
    const isVideo = isVideoReadAheadPath(cleanPath);
    const rec = createHandleTelemetryRecord(handle, isVideo);
    this._shared.handleRecords.set(handle, rec);
    const closedIdx = this._shared.closedOrder.indexOf(handle);
    if (closedIdx >= 0) {
      this._shared.closedOrder.splice(closedIdx, 1);
    }
    return rec;
  }

  _markHandleClosed(handle) {
    const rec = this._shared.handleRecords.get(handle);
    if (!rec) {
      return;
    }
    rec.raBuffer = null;
    rec.nextRaBuffer = null;
    rec.inFlightReadAhead = null;
    rec.closed = true;
    const closedIdx = this._shared.closedOrder.indexOf(handle);
    if (closedIdx >= 0) {
      this._shared.closedOrder.splice(closedIdx, 1);
    }
    this._shared.closedOrder.push(handle);
    while (this._shared.closedOrder.length > MAX_RETAINED_CLOSED_TELEMETRY) {
      const evicted = this._shared.closedOrder.shift();
      const evictedRec = this._shared.handleRecords.get(evicted);
      if (evictedRec && evictedRec.closed) {
        this._shared.handleRecords.delete(evicted);
      }
    }
  }

  getHandleTelemetry(handle) {
    const rec = this._shared.handleRecords.get(handle);
    return rec ? snapshotHandleTelemetry(rec) : null;
  }

  getStats() {
    const handles = {};
    for (const [handle, rec] of this._shared.handleRecords.entries()) {
      handles[String(handle)] = snapshotHandleTelemetry(rec);
    }
    const cc = this._shared.chunkCache;
    const cacheStats =
      cc && typeof cc.getStats === 'function' ? cc.getStats() : createEmptyCacheStats();
    return {
      requests: this._stats.requests,
      syncFastPathHits: this._stats.syncFastPathHits,
      asyncPathHits: this._stats.asyncPathHits,
      burstReads: this._stats.burstReads,
      avgWaitMs:
        this._stats.waitSamples > 0 ? this._stats.totalWaitMs / this._stats.waitSamples : 0,
      totalWaitMs: this._stats.totalWaitMs,
      maxWaitMs: this._stats.maxWaitMs,
      activePendingSlots: this._stats.activePendingSlots,
      peakPendingSlots: this._stats.peakPendingSlots,
      readAheadEnabled: this._shared.readAhead.enabled,
      maxReadAheadBytes: this._shared.readAhead.maxReadAheadBytes,
      readAheadBytesServed: this._stats.readAheadBytesServed,
      readAheadHits: this._stats.readAheadHits,
      readAheadFetches: this._stats.readAheadFetches,
      coalescedSlotReads: this._stats.coalescedSlotReads,
      cacheHits: cacheStats.cacheHits,
      cacheMisses: cacheStats.cacheMisses,
      cacheBytes: cacheStats.cacheBytes,
      cacheEvictions: cacheStats.cacheEvictions,
      prefetchIssued: cacheStats.prefetchIssued,
      prefetchHits: cacheStats.prefetchHits,
      coalescedReads: cacheStats.coalescedReads,
      crossLaneCoalesced: cacheStats.crossLaneCoalesced,
      bytesServedFromCache: cacheStats.bytesServedFromCache,
      bytesFetchedFromNetwork: cacheStats.bytesFetchedFromNetwork,
      handles,
    };
  }

  resetStats() {
    const st = this._stats;
    st.requests = 0;
    st.syncFastPathHits = 0;
    st.asyncPathHits = 0;
    st.burstReads = 0;
    st.totalWaitMs = 0;
    st.waitSamples = 0;
    st.maxWaitMs = 0;
    st.peakPendingSlots = st.activePendingSlots;
    st.peakActiveLanes = st.activeLanes;
    st.readAheadBytesServed = 0;
    st.readAheadHits = 0;
    st.readAheadFetches = 0;
    st.coalescedSlotReads = 0;
    this._slotRequests = 0;
    this._slotSyncFastPathHits = 0;
    this._slotAsyncPathHits = 0;
    for (const rec of this._shared.handleRecords.values()) {
      rec.reads = 0;
      rec.burstReads = 0;
      rec.totalWaitMs = 0;
      rec.waitSamples = 0;
      rec.maxWaitMs = 0;
      rec.peakPendingSlots = rec.activePendingSlots;
      rec.readAheadBytesServed = 0;
      rec.readAheadHits = 0;
      rec.readAheadFetches = 0;
      rec.coalescedSlotReads = 0;
    }
    const cc = this._shared.chunkCache;
    if (cc && typeof cc.resetStats === 'function') {
      cc.resetStats();
    }
  }

  _resolveRangeCache() {
    if (this._getRangeCache) {
      return this._getRangeCache();
    }
    return this._rangeCache;
  }

  _resolveManifest() {
    if (this._getManifest) {
      return this._getManifest();
    }
    return this._manifest;
  }

  _getManifestIndex() {
    const manifest = this._resolveManifest();
    if (!manifest || !Array.isArray(manifest.files)) {
      return null;
    }
    const files = manifest.files;
    const shared = this._shared;
    if (
      shared.manifestIndex !== null &&
      shared.manifestIndexSource === manifest &&
      shared.manifestIndexFiles === files &&
      shared.manifestIndexLen === files.length
    ) {
      return shared.manifestIndex;
    }
    const index = new Map();
    for (let i = 0; i < files.length; i += 1) {
      const entry = files[i];
      if (!entry || typeof entry.path !== 'string') {
        continue;
      }
      try {
        const normalized = normalizeRelPath(entry.path);
        if (!index.has(normalized)) {
          index.set(normalized, entry);
        }
      } catch {
        // Ignore malformed manifest entries.
      }
    }
    shared.manifestIndex = index;
    shared.manifestIndexSource = manifest;
    shared.manifestIndexFiles = files;
    shared.manifestIndexLen = files.length;
    return index;
  }

  _manifestFindEntry(cleanPath) {
    const index = this._getManifestIndex();
    if (index === null) {
      return { known: null, entry: null };
    }
    const entry = index.get(cleanPath);
    if (entry !== undefined) {
      return { known: true, entry };
    }
    return { known: false, entry: null };
  }

  _manifestHasFile(cleanPath) {
    const index = this._getManifestIndex();
    if (index === null) {
      return null;
    }
    return index.has(cleanPath);
  }

  _finalizeTiming() {
    if (!this._hasPendingFinalize) {
      return;
    }
    this._hasPendingFinalize = false;
    this._inFlight = false;
    this._inFlightPromise = null;
    this._pendingReadRec = null;
    if (this._slotActive) {
      this._slotActive = false;
      this._stats.activeLanes = Math.max(0, this._stats.activeLanes - 1);
    }
    const elapsed = Math.max(0, this._now() - this._reqStartMs);
    this._stats.activePendingSlots = Math.max(0, this._stats.activePendingSlots - 1);
    this._stats.totalWaitMs += elapsed;
    this._stats.waitSamples += 1;
    if (elapsed > this._stats.maxWaitMs) {
      this._stats.maxWaitMs = elapsed;
    }
    const handleRec = this._reqHandleRec;
    this._reqHandleRec = null;
    if (handleRec) {
      handleRec.activePendingSlots = Math.max(0, handleRec.activePendingSlots - 1);
      handleRec.totalWaitMs += elapsed;
      handleRec.waitSamples += 1;
      if (elapsed > handleRec.maxWaitMs) {
        handleRec.maxWaitMs = elapsed;
      }
    }
  }

  completeResponse(result, status = HttpfsStatus.ResponseReady) {
    if (this._hasPendingFinalize) {
      this._finalizeTiming();
    }
    if (!this._isShared) {
      if (this._statusView[0] === HttpfsStatus.Shutdown && status !== HttpfsStatus.Shutdown) {
        return;
      }
      writeInt64LE(this._headerView, HttpfsOffsets.RESULT, result);
      this._statusView[0] = status;
      return;
    }
    if (status === HttpfsStatus.Shutdown) {
      writeInt64LE(this._headerView, HttpfsOffsets.RESULT, result);
      Atomics.store(this._statusView, 0, HttpfsStatus.Shutdown);
      Atomics.notify(this._statusView, 0);
      return;
    }
    if (Atomics.load(this._statusView, 0) === HttpfsStatus.Shutdown) {
      return;
    }
    writeInt64LE(this._headerView, HttpfsOffsets.RESULT, result);
    // Atomically publish response without ever overwriting a concurrent Shutdown signal.
    for (;;) {
      const cur = Atomics.load(this._statusView, 0);
      if (cur === HttpfsStatus.Shutdown) {
        return;
      }
      if (Atomics.compareExchange(this._statusView, 0, cur, status) === cur) {
        // Wake all waiters on statusView[0] so the active lane owner wakes even when
        // contending pthreads are also sleeping on this shared lane.
        Atomics.notify(this._statusView, 0);
        return;
      }
    }
  }

  _finishOpenResult(handle, cleanPath) {
    if (typeof handle === 'number' && Number.isInteger(handle) && handle >= 0) {
      this._initHandleRecordOnOpen(handle, cleanPath);
      this.completeResponse(handle, HttpfsStatus.ResponseReady);
    } else {
      const errCode = typeof handle === 'number' && handle < 0 ? Math.trunc(handle) : -2;
      this.completeResponse(errCode, HttpfsStatus.Error);
    }
  }

  _finishStatResult(res) {
    if (typeof res === 'number') {
      if (Number.isSafeInteger(res) && res >= 0) {
        this.completeResponse(res, HttpfsStatus.ResponseReady);
      } else if (Number.isFinite(res) && res < 0) {
        this.completeResponse(Math.trunc(res), HttpfsStatus.Error);
      } else {
        this.completeResponse(-2, HttpfsStatus.Error);
      }
      return;
    }
    if (typeof res === 'bigint') {
      if (res >= 0n) {
        this.completeResponse(res, HttpfsStatus.ResponseReady);
      } else {
        this.completeResponse(res, HttpfsStatus.Error);
      }
      return;
    }
    if (res && typeof res === 'object') {
      const sizeVal = res.size !== undefined ? res.size : res.fileSize;
      if (typeof sizeVal === 'number' && Number.isSafeInteger(sizeVal) && sizeVal >= 0) {
        this.completeResponse(sizeVal, HttpfsStatus.ResponseReady);
        return;
      }
      if (typeof sizeVal === 'bigint' && sizeVal >= 0n) {
        this.completeResponse(sizeVal, HttpfsStatus.ResponseReady);
        return;
      }
    }
    this.completeResponse(-2, HttpfsStatus.Error);
  }

  _finishReadResult(res, reqLen) {
    const bytes = extractReadBytes(res);
    if (bytes === undefined) {
      this.completeResponse(-9, HttpfsStatus.Error);
      return;
    }
    if (bytes === null) {
      this.completeResponse(-5, HttpfsStatus.Error);
      return;
    }
    const toCopy = Math.min(bytes.byteLength, reqLen);
    if (toCopy > 0) {
      copyBytesInto(bytes, 0, this._payloadView, 0, toCopy);
    }
    this.completeResponse(toCopy, HttpfsStatus.ResponseReady);
  }

  _finishCloseResult(res, handle) {
    if (res === false || (typeof res === 'number' && res < 0)) {
      const errCode = typeof res === 'number' && res < 0 ? Math.trunc(res) : -9;
      this.completeResponse(errCode, HttpfsStatus.Error);
    } else {
      if (typeof handle === 'number' && handle >= 0) {
        this._markHandleClosed(handle);
      }
      this.completeResponse(0, HttpfsStatus.ResponseReady);
    }
  }

  _tryCopyFromSingleBufferIntoPayload(buf, offset, reqLen) {
    if (!buf || !(buf.bytes instanceof Uint8Array)) {
      return -1;
    }
    const rel = offset - buf.startOffset;
    if (rel < 0 || rel >= buf.bytes.byteLength) {
      return -1;
    }
    const avail = buf.bytes.byteLength - rel;
    let toCopy = -1;
    if (avail >= reqLen) {
      toCopy = reqLen;
    } else if (buf.eof && avail > 0) {
      toCopy = avail;
    } else {
      return -1;
    }
    if (toCopy > 0) {
      copyBytesInto(buf.bytes, rel, this._payloadView, 0, toCopy);
    }
    return toCopy;
  }

  _tryCopyFromReadAheadBufferIntoPayload(rec, offset, reqLen) {
    if (!rec) {
      return -1;
    }
    const primary = this._tryCopyFromSingleBufferIntoPayload(rec.raBuffer, offset, reqLen);
    if (primary >= 0) {
      return primary;
    }
    if (rec.nextRaBuffer) {
      const promoted = this._tryCopyFromSingleBufferIntoPayload(rec.nextRaBuffer, offset, reqLen);
      if (promoted >= 0) {
        rec.raBuffer = rec.nextRaBuffer;
        rec.nextRaBuffer = null;
        return promoted;
      }
    }
    return -1;
  }

  _tryServeFromSingleBuffer(buf, offset, reqLen) {
    if (!buf || !(buf.bytes instanceof Uint8Array)) {
      return null;
    }
    const rel = offset - buf.startOffset;
    if (rel < 0 || rel >= buf.bytes.byteLength) {
      return null;
    }
    const avail = buf.bytes.byteLength - rel;
    if (avail >= reqLen) {
      return buf.bytes.subarray(rel, rel + reqLen);
    }
    if (buf.eof && avail > 0) {
      return buf.bytes.subarray(rel, rel + avail);
    }
    return null;
  }

  _tryServeFromReadAheadBuffer(rec, offset, reqLen) {
    if (!rec) {
      return null;
    }
    const primary = this._tryServeFromSingleBuffer(rec.raBuffer, offset, reqLen);
    if (primary !== null) {
      return primary;
    }
    if (rec.nextRaBuffer) {
      const promoted = this._tryServeFromSingleBuffer(rec.nextRaBuffer, offset, reqLen);
      if (promoted !== null) {
        rec.raBuffer = rec.nextRaBuffer;
        rec.nextRaBuffer = null;
        return promoted;
      }
    }
    return null;
  }

  _invokeBackendRead(cache, handle, entryPath, readOffset, readLen) {
    if (this._customRead) {
      return this._customRead(handle, readOffset, readLen);
    }
    return cache.read(entryPath, readOffset, readLen);
  }

  _finishReadWithTelemetry(res, expectedReqLen, isReadAheadHit, rec, offset, provisionalNextOffset) {
    const bytes = extractReadBytes(res);
    if (bytes === undefined) {
      this.completeResponse(-9, HttpfsStatus.Error);
      return;
    }
    if (bytes === null) {
      this.completeResponse(-5, HttpfsStatus.Error);
      return;
    }
    const toCopy = Math.min(bytes.byteLength, expectedReqLen);
    if (toCopy < expectedReqLen && rec.expectedNextOffset === provisionalNextOffset) {
      rec.expectedNextOffset = offset + toCopy;
    }
    if (isReadAheadHit && toCopy > 0) {
      rec.readAheadHits += 1;
      rec.readAheadBytesServed += toCopy;
      this._stats.readAheadHits += 1;
      this._stats.readAheadBytesServed += toCopy;
    }
    if (toCopy > 0) {
      copyBytesInto(bytes, 0, this._payloadView, 0, toCopy);
    }
    this.completeResponse(toCopy, HttpfsStatus.ResponseReady);
  }

  _maybeScheduleBackgroundReadAhead(rec, cache, handle, entryPath, offset, reqLen) {
    const raCfg = this._shared.readAhead;
    if (!raCfg.backgroundPrefetch || !raCfg.enabled || rec.closed) {
      return;
    }
    const buf = rec.raBuffer;
    if (!buf || buf.eof || rec.nextRaBuffer || rec.inFlightReadAhead) {
      return;
    }
    const bufEnd = buf.startOffset + buf.bytes.byteLength;
    const consumedEnd = offset + reqLen;
    // Prefetch next sequential window asynchronously once >= 50% of current window is consumed.
    if (consumedEnd - buf.startOffset < (buf.bytes.byteLength >> 1)) {
      return;
    }
    const raOpts = this._raWindowOpts;
    raOpts.path = entryPath || undefined;
    raOpts.isVideoStream = rec.isVideoStream;
    const nextWindowBytes = computeReadAheadWindowSize(reqLen, Math.max(1, rec.sequentialCount + 1), raOpts);
    if (nextWindowBytes <= 0) {
      return;
    }
    let res;
    try {
      res = this._invokeBackendRead(cache, handle, entryPath, bufEnd, nextWindowBytes);
    } catch {
      return;
    }
    rec.readAheadFetches += 1;
    this._stats.readAheadFetches += 1;
    if (isThenable(res)) {
      let inflightEntry = null;
      const sharedPromise = res.then(
        (resolved) => {
          if (rec.inFlightReadAhead === inflightEntry) {
            rec.inFlightReadAhead = null;
          }
          if (rec.closed) {
            return null;
          }
          const bytes = extractReadBytes(resolved);
          if (!bytes || bytes.byteLength === 0) {
            if (bytes && bytes.byteLength === 0 && rec.raBuffer === buf) {
              buf.eof = true;
            }
            return null;
          }
          const stored = new Uint8Array(bytes.byteLength);
          stored.set(bytes);
          rec.nextRaBuffer = {
            startOffset: bufEnd,
            bytes: stored,
            eof: bytes.byteLength < reqLen,
          };
          return stored;
        },
        () => {
          if (rec.inFlightReadAhead === inflightEntry) {
            rec.inFlightReadAhead = null;
          }
          return null;
        },
      );
      inflightEntry = {
        startOffset: bufEnd,
        endOffset: bufEnd + nextWindowBytes,
        promise: sharedPromise,
      };
      rec.inFlightReadAhead = inflightEntry;
    } else {
      const bytes = extractReadBytes(res);
      if (bytes && bytes.byteLength === 0 && rec.raBuffer === buf) {
        buf.eof = true;
      } else if (bytes && bytes.byteLength > 0 && !rec.closed) {
        const stored = new Uint8Array(bytes.byteLength);
        stored.set(bytes);
        rec.nextRaBuffer = {
          startOffset: bufEnd,
          bytes: stored,
          eof: bytes.byteLength < reqLen,
        };
      }
    }
  }

  _handleOpen(lengthBig, cap) {
    if (lengthBig === 0n || lengthBig > BigInt(cap)) {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }
    return this._handleOpenValidated(Number(lengthBig));
  }

  _handleOpenValidated(pathLen) {
    const rawPath = decodeSabUtf8(this._payloadView, pathLen, this);
    let cleanPath;
    try {
      cleanPath = normalizeRelPath(rawPath);
    } catch {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }

    if (this._customOpen) {
      const handle = this._customOpen(cleanPath);
      if (isThenable(handle)) {
        return handle.then((resolved) => {
          this._finishOpenResult(resolved, cleanPath);
        });
      }
      this._finishOpenResult(handle, cleanPath);
      return;
    }

    const inManifest = this._manifestHasFile(cleanPath);
    if (inManifest === false) {
      this.completeResponse(-2, HttpfsStatus.Error);
      return;
    }

    const cache = this._resolveRangeCache();
    const chunkCache = !cache ? this._shared.chunkCache : null;
    const cacheReadable =
      cache &&
      (typeof cache.read === 'function' ||
        typeof cache.readInto === 'function' ||
        typeof cache.tryReadIntoSync === 'function' ||
        typeof cache.readCachedRangeInto === 'function');
    if (!cacheReadable && !chunkCache) {
      this.completeResponse(-19, HttpfsStatus.Error);
      return;
    }

    if (chunkCache) {
      const url = resolveHttpfsUrl(cleanPath, this._shared.urlConfig);
      if (inManifest === null && this._probeOnOpen) {
        const probe = chunkCache.probe(url);
        if (isThenable(probe)) {
          return probe.then(
            () => {
              const handle = this._shared.nextHandle;
              this._shared.nextHandle += 1;
              this._handles.set(handle, { path: cleanPath, url });
              this._initHandleRecordOnOpen(handle, cleanPath);
              this.completeResponse(handle, HttpfsStatus.ResponseReady);
            },
            () => {
              this.completeResponse(-2, HttpfsStatus.Error);
            },
          );
        }
      }

      const handle = this._shared.nextHandle;
      this._shared.nextHandle += 1;
      this._handles.set(handle, { path: cleanPath, url });
      this._initHandleRecordOnOpen(handle, cleanPath);
      this.completeResponse(handle, HttpfsStatus.ResponseReady);
      return;
    }

    if (inManifest === null && this._probeOnOpen && typeof cache.read === 'function') {
      const probe = cache.read(cleanPath, 0, 1);
      if (isThenable(probe)) {
        return probe.then(
          () => {
            const handle = this._shared.nextHandle;
            this._shared.nextHandle += 1;
            this._handles.set(handle, { path: cleanPath });
            this._initHandleRecordOnOpen(handle, cleanPath);
            this.completeResponse(handle, HttpfsStatus.ResponseReady);
          },
          () => {
            this.completeResponse(-2, HttpfsStatus.Error);
          },
        );
      }
    }

    const handle = this._shared.nextHandle;
    this._shared.nextHandle += 1;
    this._handles.set(handle, { path: cleanPath });
    this._initHandleRecordOnOpen(handle, cleanPath);
    this.completeResponse(handle, HttpfsStatus.ResponseReady);
  }

  _handleRead(handle, offsetBig, lengthBig, cap) {
    if (offsetBig > MAX_SAFE_INT_BIGINT) {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }

    const offset = Number(offsetBig);
    const reqLen = lengthBig > BigInt(cap) ? cap : Number(lengthBig);
    if (offset > Number.MAX_SAFE_INTEGER - reqLen) {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }
    return this._handleReadValidated(handle, offset, reqLen);
  }

  _handleReadValidated(handle, offset, reqLen) {
    let entryPath = null;
    let entryUrl = null;
    let entryObj = null;
    let cache = null;
    let chunkCache = null;
    const hasCustomReader = Boolean(
      this._customRead || this._customReadInto || this._customTryReadIntoSync,
    );
    if (!hasCustomReader) {
      const entry = this._handles.get(handle);
      if (!entry) {
        this.completeResponse(-9, HttpfsStatus.Error);
        return;
      }
      entryObj = entry;
      entryPath = entry.path;
      entryUrl = entry.url || null;
      if (reqLen === 0) {
        this.completeResponse(0, HttpfsStatus.ResponseReady);
        return;
      }
      cache = this._resolveRangeCache();
      chunkCache = !cache ? this._shared.chunkCache : null;
      const cacheReadable =
        cache &&
        (typeof cache.read === 'function' ||
          typeof cache.readInto === 'function' ||
          typeof cache.tryReadIntoSync === 'function' ||
          typeof cache.readCachedRangeInto === 'function');
      if (!cacheReadable && !chunkCache) {
        this.completeResponse(-19, HttpfsStatus.Error);
        return;
      }
    } else if (reqLen === 0) {
      this.completeResponse(0, HttpfsStatus.ResponseReady);
      return;
    }

    let rec =
      this._reqHandleRec !== null && this._reqHandleRec.handle === handle
        ? this._reqHandleRec
        : this._shared.handleRecords.get(handle);
    if (!rec) {
      rec = createHandleTelemetryRecord(handle, isVideoReadAheadPath(entryPath));
      this._shared.handleRecords.set(handle, rec);
    }
    const slotCount = this._shared.slotCount || 1;
    let wasExpected = false;
    if (rec.expectedNextOffset >= 0) {
      if (slotCount <= 1) {
        wasExpected = offset === rec.expectedNextOffset;
      } else {
        // In multi-slot pipelining, sibling slots from the same sequential burst may wake up
        // slightly out of strict offset order within +/- slotCount chunks of the stream frontier.
        const forwardSlack = (slotCount - 1) * reqLen;
        const backwardSlack = slotCount * reqLen;
        wasExpected =
          offset !== rec.lastOffset &&
          offset >= rec.expectedNextOffset - backwardSlack &&
          offset <= rec.expectedNextOffset + forwardSlack;
      }
    }
    rec.reads += 1;
    rec.lastOffset = offset;
    if (wasExpected) {
      rec.sequentialCount += 1;
      if (rec.sequentialCount > rec.maxSequentialCount) {
        rec.maxSequentialCount = rec.sequentialCount;
      }
      rec.burstReads += 1;
      this._stats.burstReads += 1;
    } else {
      rec.sequentialCount = 0;
    }
    const provisionalNextOffset = offset + reqLen;
    if (wasExpected && slotCount > 1) {
      rec.expectedNextOffset = Math.max(rec.expectedNextOffset, provisionalNextOffset);
    } else {
      rec.expectedNextOffset = provisionalNextOffset;
    }

    const raCfg = this._shared.readAhead;
    let windowBytes = 0;
    if (rec.sequentialCount > 0 && raCfg.maxReadAheadBytes > 0) {
      const raOpts = this._raWindowOpts;
      raOpts.path = entryPath || undefined;
      raOpts.isVideoStream = rec.isVideoStream;
      windowBytes = computeReadAheadWindowSize(reqLen, rec.sequentialCount, raOpts);
    }
    rec.currentWindowBytes = windowBytes;

    // Bounded in-worker LRU chunk cache + sequential read-ahead mode (no external RangeCache/custom read).
    if (chunkCache) {
      let url = entryUrl;
      if (!url) {
        url = resolveHttpfsUrl(entryPath, this._shared.urlConfig);
        if (entryObj) {
          entryObj.url = url;
        }
      }
      if (typeof chunkCache.tryReadIntoSync === 'function') {
        const syncWritten = chunkCache.tryReadIntoSync(
          url,
          offset,
          reqLen,
          this._payloadView,
          0,
          this._laneReadOptions,
        );
        if (syncWritten >= 0) {
          if (syncWritten < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
            rec.expectedNextOffset = offset + syncWritten;
          }
          this.completeResponse(syncWritten, HttpfsStatus.ResponseReady);
          return;
        }
      } else {
        const syncBytes = chunkCache.tryReadSync(url, offset, reqLen);
        if (syncBytes !== null) {
          this._finishReadWithTelemetry(
            syncBytes,
            reqLen,
            false,
            rec,
            offset,
            provisionalNextOffset,
          );
          return;
        }
      }
      if (typeof chunkCache.readInto === 'function') {
        this._pendingReadRec = rec;
        this._pendingReadOffset = offset;
        this._pendingReadReqLen = reqLen;
        this._pendingReadProvisionalNext = provisionalNextOffset;
        return chunkCache
          .readInto(url, offset, reqLen, this._payloadView, 0, this._laneReadOptions)
          .then(this._onReadIntoComplete);
      }
      return chunkCache.read(url, offset, reqLen, this._laneReadOptions).then((resolved) => {
        this._finishReadWithTelemetry(resolved, reqLen, false, rec, offset, provisionalNextOffset);
      });
    }

    // Preserve exact legacy direct pass-through when host-side read-ahead buffering is disabled,
    // preferring zero-copy tryReadIntoSync / readCachedRangeInto / readInto when supported.
    if (!raCfg.enabled) {
      if (hasCustomReader) {
        if (this._customTryReadIntoSync) {
          const syncWritten = this._customTryReadIntoSync(
            handle,
            offset,
            reqLen,
            this._payloadView,
            0,
          );
          if (typeof syncWritten === 'number' && syncWritten >= 0) {
            const n = syncWritten > reqLen ? reqLen : Math.trunc(syncWritten);
            if (n < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
              rec.expectedNextOffset = offset + n;
            }
            this.completeResponse(n, HttpfsStatus.ResponseReady);
            return;
          }
          if (!this._customReadInto && !this._customRead) {
            const errCode = typeof syncWritten === 'number' && syncWritten < 0 ? Math.trunc(syncWritten) : -5;
            this.completeResponse(errCode, HttpfsStatus.Error);
            return;
          }
        }
        if (this._customReadInto) {
          const resInto = this._customReadInto(handle, offset, reqLen, this._payloadView, 0);
          if (isThenable(resInto)) {
            this._pendingReadRec = rec;
            this._pendingReadOffset = offset;
            this._pendingReadReqLen = reqLen;
            this._pendingReadProvisionalNext = provisionalNextOffset;
            return resInto.then(this._onReadIntoComplete);
          }
          this._pendingReadRec = rec;
          this._pendingReadOffset = offset;
          this._pendingReadReqLen = reqLen;
          this._pendingReadProvisionalNext = provisionalNextOffset;
          this._onReadIntoComplete(resInto);
          return;
        }
      } else if (cache) {
        if (typeof cache.tryReadIntoSync === 'function') {
          const syncWritten = cache.tryReadIntoSync(entryPath, offset, reqLen, this._payloadView, 0);
          if (typeof syncWritten === 'number' && syncWritten >= 0) {
            const n = syncWritten > reqLen ? reqLen : Math.trunc(syncWritten);
            if (n < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
              rec.expectedNextOffset = offset + n;
            }
            this.completeResponse(n, HttpfsStatus.ResponseReady);
            return;
          }
        } else if (typeof cache.readCachedRangeInto === 'function') {
          const syncWritten = cache.readCachedRangeInto(entryPath, offset, reqLen, this._payloadView);
          if (typeof syncWritten === 'number' && syncWritten >= 0) {
            const n = syncWritten > reqLen ? reqLen : Math.trunc(syncWritten);
            if (n < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
              rec.expectedNextOffset = offset + n;
            }
            this.completeResponse(n, HttpfsStatus.ResponseReady);
            return;
          }
        }
        if (typeof cache.readInto === 'function') {
          const resInto = cache.readInto(entryPath, offset, reqLen, this._payloadView, 0);
          if (isThenable(resInto)) {
            this._pendingReadRec = rec;
            this._pendingReadOffset = offset;
            this._pendingReadReqLen = reqLen;
            this._pendingReadProvisionalNext = provisionalNextOffset;
            return resInto.then(this._onReadIntoComplete);
          }
          this._pendingReadRec = rec;
          this._pendingReadOffset = offset;
          this._pendingReadReqLen = reqLen;
          this._pendingReadProvisionalNext = provisionalNextOffset;
          this._onReadIntoComplete(resInto);
          return;
        }
      }

      const res = this._invokeBackendRead(cache, handle, entryPath, offset, reqLen);
      if (isThenable(res)) {
        return res.then((resolved) => {
          this._finishReadWithTelemetry(
            resolved,
            reqLen,
            false,
            rec,
            offset,
            provisionalNextOffset,
          );
        });
      }
      this._finishReadWithTelemetry(res, reqLen, false, rec, offset, provisionalNextOffset);
      return;
    }

    // 1. Synchronous zero-alloc hit from this handle's adaptive read-ahead window buffer.
    const raCopied = this._tryCopyFromReadAheadBufferIntoPayload(rec, offset, reqLen);
    if (raCopied >= 0) {
      if (raCopied < reqLen && rec.expectedNextOffset === provisionalNextOffset) {
        rec.expectedNextOffset = offset + raCopied;
      }
      if (raCopied > 0) {
        rec.readAheadHits += 1;
        rec.readAheadBytesServed += raCopied;
        this._stats.readAheadHits += 1;
        this._stats.readAheadBytesServed += raCopied;
      }
      this.completeResponse(raCopied, HttpfsStatus.ResponseReady);
      if (wasExpected && raCfg.backgroundPrefetch) {
        this._maybeScheduleBackgroundReadAhead(rec, cache, handle, entryPath, offset, reqLen);
      }
      return;
    }

    // 2. Coalesce onto an in-flight read-ahead fetch issued by a sibling pipeline slot.
    const inflight = rec.inFlightReadAhead;
    if (inflight && offset >= inflight.startOffset && offset + reqLen <= inflight.endOffset) {
      return inflight.promise.then((bufBytes) => {
        if (bufBytes instanceof Uint8Array) {
          const rel = offset - inflight.startOffset;
          if (rel >= 0 && rel + reqLen <= bufBytes.byteLength) {
            rec.coalescedSlotReads += 1;
            this._stats.coalescedSlotReads += 1;
            if (reqLen > 0) {
              copyBytesInto(bufBytes, rel, this._payloadView, 0, reqLen);
              rec.readAheadHits += 1;
              rec.readAheadBytesServed += reqLen;
              this._stats.readAheadHits += 1;
              this._stats.readAheadBytesServed += reqLen;
            }
            this.completeResponse(reqLen, HttpfsStatus.ResponseReady);
            return;
          }
        }
        const fallbackRes = this._invokeBackendRead(cache, handle, entryPath, offset, reqLen);
        if (isThenable(fallbackRes)) {
          return fallbackRes.then((resolved) => {
            this._finishReadWithTelemetry(
              resolved,
              reqLen,
              false,
              rec,
              offset,
              provisionalNextOffset,
            );
          });
        }
        this._finishReadWithTelemetry(
          fallbackRes,
          reqLen,
          false,
          rec,
          offset,
          provisionalNextOffset,
        );
      });
    }

    // 3. Miss: issue a single backend read sized to max(reqLen, adaptiveWindowBytes).
    const fetchLen = windowBytes > reqLen ? windowBytes : reqLen;
    const isWindowFetch = fetchLen > reqLen;
    if (isWindowFetch) {
      rec.readAheadFetches += 1;
      this._stats.readAheadFetches += 1;
    }

    const populateAndFinish = (res) => {
      const bytes = extractReadBytes(res);
      if (bytes === undefined || bytes === null) {
        this._finishReadWithTelemetry(res, reqLen, false, rec, offset, provisionalNextOffset);
        return null;
      }
      if (isWindowFetch && bytes.byteLength > reqLen) {
        const existing = rec.raBuffer;
        const existingCoversNew =
          existing &&
          existing.bytes &&
          existing.startOffset <= offset &&
          existing.startOffset + existing.bytes.byteLength >= offset + bytes.byteLength;
        if (existingCoversNew) {
          this._finishReadWithTelemetry(bytes, reqLen, false, rec, offset, provisionalNextOffset);
          return existing.bytes.subarray(
            offset - existing.startOffset,
            offset - existing.startOffset + bytes.byteLength,
          );
        }
        const stored = new Uint8Array(bytes.byteLength);
        stored.set(bytes);
        rec.raBuffer = {
          startOffset: offset,
          bytes: stored,
          eof: bytes.byteLength < reqLen,
        };
        rec.nextRaBuffer = null;
        this._finishReadWithTelemetry(stored, reqLen, false, rec, offset, provisionalNextOffset);
        return stored;
      }
      if (!wasExpected) {
        rec.raBuffer = null;
        rec.nextRaBuffer = null;
      }
      this._finishReadWithTelemetry(bytes, reqLen, false, rec, offset, provisionalNextOffset);
      return bytes;
    };

    const res = this._invokeBackendRead(cache, handle, entryPath, offset, fetchLen);
    if (isThenable(res)) {
      let inflightEntry = null;
      const wrapped = res.then(
        (resolved) => {
          const stored = populateAndFinish(resolved);
          if (rec.inFlightReadAhead === inflightEntry) {
            rec.inFlightReadAhead = null;
          }
          return stored;
        },
        (err) => {
          if (rec.inFlightReadAhead === inflightEntry) {
            rec.inFlightReadAhead = null;
          }
          throw err;
        },
      );
      if (isWindowFetch) {
        const sharedPromise = wrapped.then(
          (stored) => stored,
          () => null,
        );
        inflightEntry = {
          startOffset: offset,
          endOffset: offset + fetchLen,
          promise: sharedPromise,
        };
        rec.inFlightReadAhead = inflightEntry;
      }
      return wrapped;
    }

    populateAndFinish(res);
  }

  _handleClose(handle) {
    if (this._customClose) {
      const res = this._customClose(handle);
      if (isThenable(res)) {
        return res.then((resolved) => {
          this._finishCloseResult(resolved, handle);
        });
      }
      this._finishCloseResult(res, handle);
      return;
    }

    if (this._handles.delete(handle)) {
      this._markHandleClosed(handle);
      this.completeResponse(0, HttpfsStatus.ResponseReady);
    } else {
      this.completeResponse(-9, HttpfsStatus.Error);
    }
  }

  _handleStat(lengthBig, cap) {
    if (lengthBig === 0n || lengthBig > BigInt(cap)) {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }
    return this._handleStatValidated(Number(lengthBig));
  }

  _handleStatValidated(pathLen) {
    const rawPath = decodeSabUtf8(this._payloadView, pathLen, this);
    let cleanPath;
    try {
      cleanPath = normalizeRelPath(rawPath);
    } catch {
      this.completeResponse(-22, HttpfsStatus.Error);
      return;
    }

    if (this._customStat) {
      const res = this._customStat(cleanPath);
      if (isThenable(res)) {
        return res.then((resolved) => {
          this._finishStatResult(resolved);
        });
      }
      this._finishStatResult(res);
      return;
    }

    const manifestIndex = this._getManifestIndex();
    if (manifestIndex !== null) {
      const entry = manifestIndex.get(cleanPath);
      if (entry === undefined) {
        this.completeResponse(-2, HttpfsStatus.Error);
        return;
      }
      if (Number.isSafeInteger(entry.size) && entry.size >= 0) {
        this.completeResponse(entry.size, HttpfsStatus.ResponseReady);
        return;
      }
    }

    const cache = this._resolveRangeCache();
    const chunkCache = !cache ? this._shared.chunkCache : null;
    if (chunkCache) {
      const url = resolveHttpfsUrl(cleanPath, this._shared.urlConfig);
      const known = chunkCache.getKnownSize(url);
      if (Number.isSafeInteger(known) && known >= 0) {
        this.completeResponse(known, HttpfsStatus.ResponseReady);
        return;
      }
      if (typeof chunkCache.probe === 'function') {
        const probe = chunkCache.probe(url);
        if (isThenable(probe)) {
          return probe.then(
            () => {
              const probedSize = chunkCache.getKnownSize(url);
              if (Number.isSafeInteger(probedSize) && probedSize >= 0) {
                this.completeResponse(probedSize, HttpfsStatus.ResponseReady);
              } else {
                this.completeResponse(-38, HttpfsStatus.Error);
              }
            },
            () => {
              this.completeResponse(-2, HttpfsStatus.Error);
            },
          );
        }
      }
    }

    if (cache && typeof cache.stat === 'function') {
      const res = cache.stat(cleanPath);
      if (isThenable(res)) {
        return res.then((resolved) => {
          this._finishStatResult(resolved);
        });
      }
      this._finishStatResult(res);
      return;
    }

    this.completeResponse(-38, HttpfsStatus.Error);
  }

  _dispatchOnce() {
    if (this._destroyed || this._inFlight) {
      return false;
    }
    const status = Atomics.load(this._statusView, 0);
    if (status !== HttpfsStatus.RequestReady) {
      return false;
    }

    this._inFlight = true;
    this._slotActive = true;
    this._stats.requests += 1;
    this._slotRequests += 1;
    const header = this._headerView;
    const op = header.getUint32(HttpfsOffsets.OP, true);
    const handle = header.getInt32(HttpfsOffsets.HANDLE, true);
    const cap = effectivePayloadCapacity(header, this._payloadView.byteLength);

    const startMs = this._now();
    const trackHandle = (op === HttpfsOp.Read || op === HttpfsOp.Close) && handle >= 0 ? handle : null;
    const handleRec = trackHandle !== null ? this._getOrCreateHandleRecord(trackHandle) : null;

    this._stats.activePendingSlots += 1;
    if (this._stats.activePendingSlots > this._stats.peakPendingSlots) {
      this._stats.peakPendingSlots = this._stats.activePendingSlots;
    }
    this._stats.activeLanes += 1;
    if (this._stats.activeLanes > this._stats.peakActiveLanes) {
      this._stats.peakActiveLanes = this._stats.activeLanes;
    }
    if (handleRec) {
      handleRec.activePendingSlots += 1;
      if (handleRec.activePendingSlots > handleRec.peakPendingSlots) {
        handleRec.peakPendingSlots = handleRec.activePendingSlots;
      }
    }

    this._reqStartMs = startMs;
    this._reqHandleRec = handleRec;
    this._hasPendingFinalize = true;

    let pending;
    try {
      if (op === HttpfsOp.Read) {
        if (this._handleRead === HttpfsMailboxHost.prototype._handleRead) {
          const offsetLo = header.getUint32(HttpfsOffsets.OFFSET, true);
          const offsetHi = header.getUint32(HttpfsOffsets.OFFSET + 4, true);
          if (offsetHi > MAX_SAFE_UINT32_HI) {
            this.completeResponse(-22, HttpfsStatus.Error);
          } else {
            const lengthLo = header.getUint32(HttpfsOffsets.LENGTH, true);
            const lengthHi = header.getUint32(HttpfsOffsets.LENGTH + 4, true);
            const offset = offsetHi === 0 ? offsetLo : offsetHi * TWO_POW_32 + offsetLo;
            const reqLen = lengthHi !== 0 || lengthLo > cap ? cap : lengthLo;
            if (offset > Number.MAX_SAFE_INTEGER - reqLen) {
              this.completeResponse(-22, HttpfsStatus.Error);
            } else {
              pending = this._handleReadValidated(handle, offset, reqLen);
            }
          }
        } else {
          const offsetBig = header.getBigUint64(HttpfsOffsets.OFFSET, true);
          const lengthBig = header.getBigUint64(HttpfsOffsets.LENGTH, true);
          pending = this._handleRead(handle, offsetBig, lengthBig, cap);
        }
      } else if (op === HttpfsOp.Open) {
        if (this._handleOpen === HttpfsMailboxHost.prototype._handleOpen) {
          const lengthLo = header.getUint32(HttpfsOffsets.LENGTH, true);
          const lengthHi = header.getUint32(HttpfsOffsets.LENGTH + 4, true);
          if ((lengthHi === 0 && lengthLo === 0) || lengthHi !== 0 || lengthLo > cap) {
            this.completeResponse(-22, HttpfsStatus.Error);
          } else {
            pending = this._handleOpenValidated(lengthLo);
          }
        } else {
          const lengthBig = header.getBigUint64(HttpfsOffsets.LENGTH, true);
          pending = this._handleOpen(lengthBig, cap);
        }
      } else if (op === HttpfsOp.Close) {
        pending = this._handleClose(handle);
      } else if (op === HttpfsOp.Stat) {
        if (this._handleStat === HttpfsMailboxHost.prototype._handleStat) {
          const lengthLo = header.getUint32(HttpfsOffsets.LENGTH, true);
          const lengthHi = header.getUint32(HttpfsOffsets.LENGTH + 4, true);
          if ((lengthHi === 0 && lengthLo === 0) || lengthHi !== 0 || lengthLo > cap) {
            this.completeResponse(-22, HttpfsStatus.Error);
          } else {
            pending = this._handleStatValidated(lengthLo);
          }
        } else {
          const lengthBig = header.getBigUint64(HttpfsOffsets.LENGTH, true);
          pending = this._handleStat(lengthBig, cap);
        }
      } else {
        this.completeResponse(-1, HttpfsStatus.Error);
      }
    } catch {
      const errCode = op === HttpfsOp.Open || op === HttpfsOp.Stat ? -2 : -5;
      this.completeResponse(errCode, HttpfsStatus.Error);
      this._finalizeTiming();
      this._stats.syncFastPathHits += 1;
      this._slotSyncFastPathHits += 1;
      return true;
    }

    if (isThenable(pending)) {
      this._stats.asyncPathHits += 1;
      this._slotAsyncPathHits += 1;
      const tracked = pending.then(
        this._onAsyncDone,
        op === HttpfsOp.Open || op === HttpfsOp.Stat
          ? this._onAsyncErrOpenStat
          : this._onAsyncErrReadClose,
      );
      this._inFlightPromise = tracked;
      return tracked;
    }

    this._finalizeTiming();
    this._stats.syncFastPathHits += 1;
    this._slotSyncFastPathHits += 1;
    return true;
  }

  processOnce() {
    const dispatched = this._dispatchOnce();
    return isThenable(dispatched) ? dispatched : Promise.resolve(dispatched);
  }

  _closeMacroChannel() {
    if (this._macroResolve) {
      const fn = this._macroResolve;
      this._macroResolve = null;
      fn();
    }
    if (this._macroChannel) {
      try {
        this._macroChannel.port1.onmessage = null;
        this._macroChannel.port1.close();
        this._macroChannel.port2.close();
      } catch {
        // Ignore port teardown errors in mocked environments.
      }
      this._macroChannel = null;
    }
  }

  _yieldMacrotask() {
    if (typeof setImmediate === 'function') {
      return new Promise((resolve) => {
        setImmediate(resolve);
      });
    }
    if (typeof MessageChannel === 'function') {
      if (!this._macroChannel) {
        try {
          const ch = new MessageChannel();
          ch.port1.onmessage = () => {
            const fn = this._macroResolve;
            this._macroResolve = null;
            if (fn) {
              fn();
            }
          };
          this._macroChannel = ch;
        } catch {
          return Promise.resolve();
        }
      }
      return new Promise((resolve) => {
        this._macroResolve = resolve;
        this._macroChannel.port2.postMessage(0);
      });
    }
    return Promise.resolve();
  }

  _waitForChange(expectedStatus) {
    if (this._isShared && !this._forcePoll && typeof Atomics.waitAsync === 'function') {
      return Atomics.waitAsync(this._statusView, 0, expectedStatus).value;
    }
    return new Promise((resolve) => {
      if (typeof setTimeout !== 'function') {
        resolve('ok');
        return;
      }
      this._pollResolve = resolve;
      this._pollTimer = setTimeout(() => {
        this._pollTimer = null;
        this._pollResolve = null;
        resolve('timed-out');
      }, this._fallbackPollMs);
    });
  }

  start() {
    if (this._destroyed) {
      return Promise.resolve();
    }
    if (this._running && this._loopPromise) {
      return this._loopPromise;
    }
    this._running = true;
    const loop = (async () => {
      let syncBurst = 0;
      let syncStreak = 0;
      const isPool = this._shared.slotCount > 1;
      const syncBurstLimit = isPool ? 16 : 128;
      const syncMacroLimit = isPool ? 64 : 256;
      const syncSpinLimit = isPool
        ? HTTPFS_HOST_SYNC_SPIN_POOL_ITERS
        : HTTPFS_HOST_SYNC_SPIN_SINGLE_ITERS;
      try {
        while (this._running) {
          const status = Atomics.load(this._statusView, 0);
          if (status === HttpfsStatus.Shutdown) {
            break;
          }
          if (status === HttpfsStatus.RequestReady) {
            if (this._inFlight && this._inFlightPromise) {
              syncBurst = 0;
              syncStreak = 0;
              await this._inFlightPromise;
              continue;
            }
            const dispatched = this._dispatchOnce();
            if (isThenable(dispatched)) {
              syncBurst = 0;
              syncStreak = 0;
              if (this._pool) {
                this._pool._dispatchReadySiblings(this._laneIndex);
              }
              await dispatched;
            } else {
              syncBurst += 1;
              syncStreak += 1;
              if (this._pool) {
                this._pool._dispatchReadySiblings(this._laneIndex);
              }
              if (syncStreak >= syncMacroLimit) {
                syncBurst = 0;
                syncStreak = 0;
                await this._yieldMacrotask();
              } else if (syncBurst >= syncBurstLimit) {
                syncBurst = 0;
                await Promise.resolve();
              } else if (this._running) {
                // Brief bounded spin to catch back-to-back synchronous client chunks without
                // allocating an Atomics.waitAsync Promise or forcing an event-loop turn.
                for (let s = 0; s < syncSpinLimit; s += 1) {
                  const nextStatus = Atomics.load(this._statusView, 0);
                  if (
                    nextStatus === HttpfsStatus.RequestReady ||
                    nextStatus === HttpfsStatus.Shutdown
                  ) {
                    break;
                  }
                }
              }
            }
            continue;
          }
          if (this._pool) {
            this._pool._dispatchReadySiblings(this._laneIndex);
          }
          const waitResult = this._waitForChange(status);
          if (isThenable(waitResult)) {
            syncBurst = 0;
            syncStreak = 0;
            await waitResult;
          } else {
            syncBurst += 1;
            syncStreak += 1;
            if (syncStreak >= syncMacroLimit) {
              syncBurst = 0;
              syncStreak = 0;
              await this._yieldMacrotask();
            } else if (syncBurst >= syncBurstLimit) {
              syncBurst = 0;
              await Promise.resolve();
            }
          }
        }
      } finally {
        this._running = false;
        this._closeMacroChannel();
        if (this._loopPromise === loop) {
          this._loopPromise = null;
        }
      }
    })();
    this._loopPromise = loop;
    return loop;
  }

  shutdown() {
    Atomics.store(this._statusView, 0, HttpfsStatus.Shutdown);
    if (this._isShared) {
      Atomics.notify(this._statusView, 0);
    }
  }

  stop() {
    this._running = false;
    if (this._pollTimer !== null && typeof clearTimeout === 'function') {
      clearTimeout(this._pollTimer);
      this._pollTimer = null;
    }
    if (this._pollResolve) {
      const fn = this._pollResolve;
      this._pollResolve = null;
      fn('stopped');
    }
    this._closeMacroChannel();
    this.shutdown();
    const pending = this._loopPromise;
    this._pathDecodeScratch = null;
    this._pendingReadRec = null;
    return pending || Promise.resolve();
  }

  abort() {
    return this.stop();
  }

  onDeviceLost() {
    return this.stop();
  }

  destroy() {
    this._destroyed = true;
    const stopPromise = this.stop();
    this._reqHandleRec = null;
    this._pendingReadRec = null;
    this._pathDecodeScratch = null;
    this._inFlight = false;
    this._inFlightPromise = null;
    this._slotActive = false;
    this._hasPendingFinalize = false;
    if (this._ownsShared && this._shared) {
      for (const rec of this._shared.handleRecords.values()) {
        rec.raBuffer = null;
        rec.nextRaBuffer = null;
        rec.inFlightReadAhead = null;
      }
      this._shared.handles.clear();
      this._shared.handleRecords.clear();
      this._shared.closedOrder.length = 0;
      this._shared.manifestIndex = null;
      this._shared.manifestIndexSource = null;
      this._shared.manifestIndexFiles = null;
      this._shared.manifestIndexLen = -1;
      if (this._shared.ownsChunkCache && this._shared.chunkCache) {
        if (typeof this._shared.chunkCache.destroy === 'function') {
          this._shared.chunkCache.destroy();
        } else if (typeof this._shared.chunkCache.clear === 'function') {
          this._shared.chunkCache.clear({ clearFileSizes: true });
        }
      }
    }
    return stopPromise;
  }
}

function normalizePreferredLane(preferredLane, laneCount) {
  if (laneCount <= 1 || typeof preferredLane !== 'number' || !Number.isFinite(preferredLane)) {
    return 0;
  }
  const n = Math.floor(preferredLane);
  return ((n % laneCount) + laneCount) % laneCount;
}

function isValidMailboxHandle(handle) {
  return (
    typeof handle === 'number' &&
    Number.isInteger(handle) &&
    handle >= 0 &&
    handle <= 0x7fffffff
  );
}

function validateReadOffset(offset) {
  if (typeof offset === 'number') {
    if (!Number.isFinite(offset) || offset < 0 || !Number.isInteger(offset)) {
      throw new RangeError('offset must be a non-negative integer');
    }
    return;
  }
  if (typeof offset === 'bigint') {
    if (offset < 0n) {
      throw new RangeError('offset must be non-negative');
    }
    return;
  }
  throw new TypeError('offset must be a Number or BigInt');
}

class HttpfsMailboxClient {
  constructor(sab, optionsOrResponder = {}) {
    if (sab === HTTPFS_POOL_SUPER_SENTINEL) {
      return;
    }
    if (Array.isArray(sab)) {
      if (sab.length === 1) {
        sab = sab[0];
      } else {
        return new HttpfsMailboxSyncPoolClient(sab, optionsOrResponder);
      }
    }
    assertValidMailboxBuffer(sab);
    const options =
      typeof optionsOrResponder === 'function'
        ? { responder: optionsOrResponder }
        : optionsOrResponder || {};
    this.sab = sab;
    this._isShared = typeof SharedArrayBuffer !== 'undefined' && sab instanceof SharedArrayBuffer;
    this._statusView = new Int32Array(sab, 0, 1);
    this._headerView = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
    this._payloadView = new Uint8Array(
      sab,
      HTTPFS_HEADER_BYTES,
      sab.byteLength - HTTPFS_HEADER_BYTES,
    );
    this._responder = typeof options.responder === 'function' ? options.responder : null;
    this._timeoutMs =
      typeof options.timeoutMs === 'number' && options.timeoutMs > 0
        ? options.timeoutMs
        : 30000;
    // Pre-allocated per-lane scratch & bounded view caches for zero-alloc request hot paths.
    this._rtResult = { status: HttpfsStatus.Idle, result: 0n };
    this._lastStatus = HttpfsStatus.Idle;
    this._lastResultNum = 0;
    this._encodeScratch = null;
    this._lastSubarrayLen = -1;
    this._lastSubarrayView = null;
    this._payloadViewCache = null;
    this._destroyed = false;
  }

  setResponder(responder) {
    this._responder = typeof responder === 'function' ? responder : null;
  }

  get payloadCapacity() {
    return effectivePayloadCapacity(this._headerView, this._payloadView.byteLength);
  }

  shutdown() {
    if (this._statusView) {
      Atomics.store(this._statusView, 0, HttpfsStatus.Shutdown);
      if (this._isShared) {
        Atomics.notify(this._statusView, 0);
      }
    }
  }

  abort() {
    this.shutdown();
  }

  destroy() {
    this._destroyed = true;
    this._responder = null;
    this._encodeScratch = null;
    this._lastSubarrayLen = -1;
    this._lastSubarrayView = null;
    if (this._payloadViewCache !== null) {
      this._payloadViewCache.clear();
      this._payloadViewCache = null;
    }
  }

  static shutdownWaiter(sab) {
    if (Array.isArray(sab)) {
      for (let i = 0; i < sab.length; i += 1) {
        HttpfsMailboxClient.shutdownWaiter(sab[i]);
      }
      return;
    }
    assertValidMailboxBuffer(sab);
    const statusView = new Int32Array(sab, 0, 1);
    Atomics.store(statusView, 0, HttpfsStatus.Shutdown);
    if (typeof SharedArrayBuffer !== 'undefined' && sab instanceof SharedArrayBuffer) {
      Atomics.notify(statusView, 0);
    }
  }

  _tryAcquireLaneImmediate() {
    if (!this._isShared || typeof Atomics.compareExchange !== 'function') {
      if (this._statusView[0] === HttpfsStatus.Shutdown) {
        return HttpfsStatus.Shutdown;
      }
      this._statusView[0] = HttpfsStatus.Claimed;
      return HttpfsStatus.Idle;
    }
    return Atomics.compareExchange(
      this._statusView,
      0,
      HttpfsStatus.Idle,
      HttpfsStatus.Claimed,
    );
  }

  _acquireLaneSync() {
    let observed = this._tryAcquireLaneImmediate();
    if (observed === HttpfsStatus.Idle) {
      return true;
    }
    if (observed === HttpfsStatus.Shutdown) {
      return false;
    }

    // Brief bounded spin before entering OS futex sleep for contended shared lanes.
    for (let s = 0; s < HTTPFS_CLIENT_SYNC_SPIN_ITERS; s += 1) {
      observed = Atomics.load(this._statusView, 0);
      if (observed === HttpfsStatus.Idle) {
        observed = Atomics.compareExchange(
          this._statusView,
          0,
          HttpfsStatus.Idle,
          HttpfsStatus.Claimed,
        );
        if (observed === HttpfsStatus.Idle) {
          return true;
        }
      }
      if (observed === HttpfsStatus.Shutdown) {
        return false;
      }
    }

    const deadline = defaultNowMs() + this._timeoutMs;
    while (true) {
      observed = Atomics.compareExchange(
        this._statusView,
        0,
        HttpfsStatus.Idle,
        HttpfsStatus.Claimed,
      );
      if (observed === HttpfsStatus.Idle) {
        return true;
      }
      if (observed === HttpfsStatus.Shutdown) {
        return false;
      }
      const remaining = deadline - defaultNowMs();
      if (remaining <= 0) {
        return false;
      }
      const waitResult = Atomics.wait(this._statusView, 0, observed, remaining);
      if (waitResult === 'timed-out') {
        if (Atomics.load(this._statusView, 0) === HttpfsStatus.Idle) {
          continue;
        }
        return false;
      }
    }
  }

  async _acquireLaneAsync() {
    let observed = this._tryAcquireLaneImmediate();
    if (observed === HttpfsStatus.Idle) {
      return true;
    }
    if (observed === HttpfsStatus.Shutdown) {
      return false;
    }

    const deadline = defaultNowMs() + this._timeoutMs;
    while (true) {
      observed = Atomics.compareExchange(
        this._statusView,
        0,
        HttpfsStatus.Idle,
        HttpfsStatus.Claimed,
      );
      if (observed === HttpfsStatus.Idle) {
        return true;
      }
      if (observed === HttpfsStatus.Shutdown) {
        return false;
      }
      const remaining = deadline - defaultNowMs();
      if (remaining <= 0) {
        return false;
      }
      if (typeof Atomics.waitAsync === 'function') {
        const waitObj = Atomics.waitAsync(this._statusView, 0, observed, remaining);
        const waitResult = waitObj.async ? await waitObj.value : waitObj.value;
        if (waitResult === 'timed-out') {
          if (Atomics.load(this._statusView, 0) === HttpfsStatus.Idle) {
            continue;
          }
          return false;
        }
      } else {
        await new Promise((r) => setTimeout(r, 1));
      }
    }
  }

  _resetToIdle(status) {
    if (status === HttpfsStatus.Shutdown) {
      return;
    }
    if (!this._isShared) {
      if (this._statusView[0] !== HttpfsStatus.Shutdown) {
        this._statusView[0] = HttpfsStatus.Idle;
      }
      return;
    }
    // Atomically release back to Idle without clobbering a concurrent Shutdown,
    // and wake waiters so any pthread waiting to claim this lane proceeds immediately.
    for (;;) {
      const cur = Atomics.load(this._statusView, 0);
      if (cur === HttpfsStatus.Shutdown) {
        return;
      }
      if (Atomics.compareExchange(this._statusView, 0, cur, HttpfsStatus.Idle) === cur) {
        Atomics.notify(this._statusView, 0);
        return;
      }
    }
  }

  _publishRequestReady() {
    if (!this._isShared) {
      if (this._statusView[0] === HttpfsStatus.Shutdown) {
        return false;
      }
      this._statusView[0] = HttpfsStatus.RequestReady;
      return true;
    }
    for (;;) {
      const cur = Atomics.load(this._statusView, 0);
      if (cur === HttpfsStatus.Shutdown) {
        return false;
      }
      if (Atomics.compareExchange(this._statusView, 0, cur, HttpfsStatus.RequestReady) === cur) {
        // Wake all waiters so the host wakes even if contending clients are waiting on this lane.
        Atomics.notify(this._statusView, 0);
        return true;
      }
    }
  }

  _runRoundtripSyncCore() {
    if (!this._publishRequestReady()) {
      this._lastStatus = HttpfsStatus.Shutdown;
      this._lastResultNum = -1;
      return;
    }

    if (this._responder) {
      this._responder(this.sab);
    }
    this._awaitRoundtripSync();
  }

  // Waits for the host to answer a request already published with `_publishRequestReady()`.
  _awaitRoundtripSync() {
    let cur = this._isShared ? Atomics.load(this._statusView, 0) : this._statusView[0];
    if (!this._isShared) {
      if (cur === HttpfsStatus.RequestReady) {
        this._lastStatus = HttpfsStatus.Error;
        this._lastResultNum = -110;
        return;
      }
      this._lastStatus = cur;
      this._lastResultNum = readInt64ResultNum(this._headerView, HttpfsOffsets.RESULT);
      return;
    }

    if (cur === HttpfsStatus.RequestReady && !this._responder) {
      // Brief bounded spin before entering OS futex sleep to catch fast synchronous cache hits.
      for (let s = 0; s < HTTPFS_CLIENT_SYNC_SPIN_ITERS; s += 1) {
        cur = Atomics.load(this._statusView, 0);
        if (cur !== HttpfsStatus.RequestReady) {
          break;
        }
      }
    }
    if (cur === HttpfsStatus.RequestReady) {
      const deadline = defaultNowMs() + this._timeoutMs;
      while (cur === HttpfsStatus.RequestReady) {
        if (this._destroyed) {
          this._lastStatus = HttpfsStatus.Shutdown;
          this._lastResultNum = -1;
          return;
        }
        const remaining = deadline - defaultNowMs();
        if (remaining <= 0) {
          this._lastStatus = HttpfsStatus.Error;
          this._lastResultNum = -110;
          return;
        }
        const waitResult = Atomics.wait(
          this._statusView,
          0,
          HttpfsStatus.RequestReady,
          remaining,
        );
        cur = Atomics.load(this._statusView, 0);
        if (waitResult === 'timed-out' && cur === HttpfsStatus.RequestReady) {
          this._lastStatus = HttpfsStatus.Error;
          this._lastResultNum = -110;
          return;
        }
      }
    }

    this._lastStatus = cur;
    this._lastResultNum = readInt64ResultNum(this._headerView, HttpfsOffsets.RESULT);
  }

  _executeRoundtripSync() {
    this._runRoundtripSyncCore();
    const out = this._rtResult;
    out.status = this._lastStatus;
    out.result =
      this._lastStatus === HttpfsStatus.Shutdown
        ? -1n
        : this._lastStatus === HttpfsStatus.Error && this._lastResultNum === -110
          ? -110n
          : this._headerView.getBigInt64(HttpfsOffsets.RESULT, true);
    return out;
  }

  async _runRoundtripAsyncCore() {
    if (!this._publishRequestReady()) {
      this._lastStatus = HttpfsStatus.Shutdown;
      this._lastResultNum = -1;
      return;
    }

    if (this._responder) {
      await this._responder(this.sab);
    }

    let cur = this._isShared ? Atomics.load(this._statusView, 0) : this._statusView[0];
    if (!this._isShared) {
      if (cur === HttpfsStatus.RequestReady) {
        this._lastStatus = HttpfsStatus.Error;
        this._lastResultNum = -110;
        return;
      }
      this._lastStatus = cur;
      this._lastResultNum = readInt64ResultNum(this._headerView, HttpfsOffsets.RESULT);
      return;
    }

    if (cur === HttpfsStatus.RequestReady) {
      const deadline = defaultNowMs() + this._timeoutMs;
      while (cur === HttpfsStatus.RequestReady) {
        if (this._destroyed) {
          this._lastStatus = HttpfsStatus.Shutdown;
          this._lastResultNum = -1;
          return;
        }
        const remaining = deadline - defaultNowMs();
        if (remaining <= 0) {
          this._lastStatus = HttpfsStatus.Error;
          this._lastResultNum = -110;
          return;
        }
        if (typeof Atomics.waitAsync === 'function') {
          const waitObj = Atomics.waitAsync(
            this._statusView,
            0,
            HttpfsStatus.RequestReady,
            remaining,
          );
          const waitResult = waitObj.async ? await waitObj.value : waitObj.value;
          cur = Atomics.load(this._statusView, 0);
          if (waitResult === 'timed-out' && cur === HttpfsStatus.RequestReady) {
            this._lastStatus = HttpfsStatus.Error;
            this._lastResultNum = -110;
            return;
          }
        } else {
          await new Promise((r) => setTimeout(r, 1));
          cur = Atomics.load(this._statusView, 0);
        }
      }
    }

    this._lastStatus = cur;
    this._lastResultNum = readInt64ResultNum(this._headerView, HttpfsOffsets.RESULT);
  }

  async _executeRoundtripAsync() {
    await this._runRoundtripAsyncCore();
    const out = this._rtResult;
    out.status = this._lastStatus;
    out.result =
      this._lastStatus === HttpfsStatus.Shutdown
        ? -1n
        : this._lastStatus === HttpfsStatus.Error && this._lastResultNum === -110
          ? -110n
          : this._headerView.getBigInt64(HttpfsOffsets.RESULT, true);
    return out;
  }

  _writeReadRequest(h, offsetNum, chunk) {
    const header = this._headerView;
    header.setUint32(HttpfsOffsets.OP, HttpfsOp.Read, true);
    header.setInt32(HttpfsOffsets.HANDLE, h, true);
    writeUint64LE(header, HttpfsOffsets.OFFSET, offsetNum);
    header.setUint32(HttpfsOffsets.LENGTH, chunk >>> 0, true);
    header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
    header.setInt32(HttpfsOffsets.RESULT, -1, true);
    header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);
  }

  _copyPayloadToDst(got, dst, outCursor) {
    if (got <= 0) {
      return;
    }
    const payload = this._payloadView;
    if (got === payload.byteLength) {
      dst.set(payload, outCursor);
      return;
    }
    if (got <= 64) {
      for (let i = 0; i < got; i += 1) {
        dst[outCursor + i] = payload[i];
      }
      return;
    }
    if (this._lastSubarrayLen === got && this._lastSubarrayView !== null) {
      dst.set(this._lastSubarrayView, outCursor);
      return;
    }
    let cache = this._payloadViewCache;
    if (cache === null) {
      cache = new Map();
      this._payloadViewCache = cache;
    }
    let view = cache.get(got);
    if (view === undefined) {
      view = payload.subarray(0, got);
      setBoundedMapEntry(cache, got, view, HTTPFS_CLIENT_VIEW_CACHE_MAX);
    }
    this._lastSubarrayLen = got;
    this._lastSubarrayView = view;
    dst.set(view, outCursor);
  }

  _writePathPayload(op, relPath, measuredBytes) {
    const header = this._headerView;
    const payload = this._payloadView;
    let byteLen;
    if (measuredBytes > 0) {
      // Pure-ASCII fast path: write directly into SAB payload with zero temporary allocations.
      byteLen = measuredBytes;
      for (let i = 0; i < byteLen; i += 1) {
        payload[i] = relPath.charCodeAt(i);
      }
    } else {
      // Non-ASCII UTF-8 path: encode into reusable non-shared scratch buffer (SAB-safe).
      byteLen = -measuredBytes;
      let scratch = this._encodeScratch;
      if (!scratch || scratch.byteLength < byteLen) {
        const nextSize = Math.min(
          HTTPFS_PAYLOAD_BYTES,
          Math.max(HTTPFS_INITIAL_PATH_SCRATCH_BYTES, byteLen),
        );
        scratch = new Uint8Array(Math.max(nextSize, byteLen));
        this._encodeScratch = scratch;
      }
      const enc = textEncoder.encodeInto(relPath, scratch);
      byteLen = enc.written;
      if (byteLen <= 256) {
        for (let i = 0; i < byteLen; i += 1) {
          payload[i] = scratch[i];
        }
      } else if (byteLen === scratch.byteLength) {
        payload.set(scratch, 0);
      } else {
        payload.set(scratch.subarray(0, byteLen), 0);
      }
    }
    header.setUint32(HttpfsOffsets.OP, op, true);
    header.setInt32(HttpfsOffsets.HANDLE, -1, true);
    header.setUint32(HttpfsOffsets.OFFSET, 0, true);
    header.setUint32(HttpfsOffsets.OFFSET + 4, 0, true);
    header.setUint32(HttpfsOffsets.LENGTH, byteLen >>> 0, true);
    header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
    header.setInt32(HttpfsOffsets.RESULT, -1, true);
    header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);
  }

  _writeOpenRequest(encoded) {
    const header = this._headerView;
    header.setUint32(HttpfsOffsets.OP, HttpfsOp.Open, true);
    header.setInt32(HttpfsOffsets.HANDLE, -1, true);
    header.setUint32(HttpfsOffsets.OFFSET, 0, true);
    header.setUint32(HttpfsOffsets.OFFSET + 4, 0, true);
    header.setUint32(HttpfsOffsets.LENGTH, encoded.byteLength >>> 0, true);
    header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
    header.setInt32(HttpfsOffsets.RESULT, -1, true);
    header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);
    this._payloadView.set(encoded, 0);
  }

  _writeStatRequest(encoded) {
    const header = this._headerView;
    header.setUint32(HttpfsOffsets.OP, HttpfsOp.Stat, true);
    header.setInt32(HttpfsOffsets.HANDLE, -1, true);
    header.setUint32(HttpfsOffsets.OFFSET, 0, true);
    header.setUint32(HttpfsOffsets.OFFSET + 4, 0, true);
    header.setUint32(HttpfsOffsets.LENGTH, encoded.byteLength >>> 0, true);
    header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
    header.setInt32(HttpfsOffsets.RESULT, -1, true);
    header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);
    this._payloadView.set(encoded, 0);
  }

  _prepareOpen(relPath) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return false;
    }
    const cap = this.payloadCapacity;
    if (relPath.length > cap) {
      return false;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > cap) {
      return false;
    }
    this._writePathPayload(HttpfsOp.Open, relPath, measured);
    return true;
  }

  _openWithClaimedLane(relPath, measured) {
    let lastStatus = HttpfsStatus.Claimed;
    try {
      const byteLen = measured > 0 ? measured : -measured;
      if (byteLen === 0 || byteLen > this.payloadCapacity) {
        return -1;
      }
      this._writePathPayload(HttpfsOp.Open, relPath, measured);
      this._runRoundtripSyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      if (status !== HttpfsStatus.ResponseReady || result < 0) {
        return -1;
      }
      return result | 0;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  async _openAsyncWithClaimedLane(relPath, measured) {
    let lastStatus = HttpfsStatus.Claimed;
    try {
      const byteLen = measured > 0 ? measured : -measured;
      if (byteLen === 0 || byteLen > this.payloadCapacity) {
        return -1;
      }
      this._writePathPayload(HttpfsOp.Open, relPath, measured);
      await this._runRoundtripAsyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      if (status !== HttpfsStatus.ResponseReady || result < 0) {
        return -1;
      }
      return result | 0;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  open(relPath) {
    if (this._destroyed || typeof relPath !== 'string' || relPath.length === 0) {
      return -1;
    }
    const cap = this.payloadCapacity;
    if (relPath.length > cap) {
      return -1;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > cap) {
      return -1;
    }
    if (!this._acquireLaneSync()) {
      return -1;
    }
    return this._openWithClaimedLane(relPath, measured);
  }

  async openAsync(relPath) {
    if (this._destroyed || typeof relPath !== 'string' || relPath.length === 0) {
      return -1;
    }
    const cap = this.payloadCapacity;
    if (relPath.length > cap) {
      return -1;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > cap) {
      return -1;
    }
    const fast = this._tryAcquireLaneImmediate();
    if (fast === HttpfsStatus.Shutdown) {
      return -1;
    }
    if (fast !== HttpfsStatus.Idle && !(await this._acquireLaneAsync())) {
      return -1;
    }
    return this._openAsyncWithClaimedLane(relPath, measured);
  }

  _readWithClaimedLane(h, offset, dst, reqLen) {
    let lastStatus = HttpfsStatus.Claimed;
    const header = this._headerView;
    try {
      const cap = this.payloadCapacity;
      if (cap === 0) return -1;

      let useNumericOffset = false;
      let curOffsetNum = 0;
      let curOffsetBig = 0n;
      if (typeof offset === 'number') {
        if (offset + reqLen <= Number.MAX_SAFE_INTEGER) {
          useNumericOffset = true;
          curOffsetNum = offset;
        } else {
          curOffsetBig = BigInt(offset);
        }
      } else if (offset <= MAX_SAFE_INT_BIGINT && Number(offset) + reqLen <= Number.MAX_SAFE_INTEGER) {
        useNumericOffset = true;
        curOffsetNum = Number(offset);
      } else {
        curOffsetBig = offset;
      }

      let remaining = reqLen;
      let outCursor = 0;
      let totalRead = 0;

      // Keep the lane claimed across all chunks of a multi-chunk read (W367 optimization),
      // releasing to Idle + notify once in `finally`.
      while (remaining > 0) {
        const chunk = remaining < cap ? remaining : cap;
        header.setUint32(HttpfsOffsets.OP, HttpfsOp.Read, true);
        header.setInt32(HttpfsOffsets.HANDLE, h, true);
        if (useNumericOffset) {
          writeUint64LE(header, HttpfsOffsets.OFFSET, curOffsetNum);
        } else {
          header.setBigUint64(HttpfsOffsets.OFFSET, curOffsetBig, true);
        }
        header.setUint32(HttpfsOffsets.LENGTH, chunk >>> 0, true);
        header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
        header.setInt32(HttpfsOffsets.RESULT, -1, true);
        header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);

        this._runRoundtripSyncCore();
        const status = this._lastStatus;
        const result = this._lastResultNum;
        lastStatus = status;
        if (
          status !== HttpfsStatus.ResponseReady ||
          !Number.isSafeInteger(result) ||
          result < 0 ||
          result > chunk
        ) {
          return Number.isFinite(result) && result < 0 ? result : -1;
        }

        const got = result;
        if (got > 0) {
          this._copyPayloadToDst(got, dst, outCursor);
        }

        outCursor += got;
        if (useNumericOffset) {
          curOffsetNum += got;
        } else {
          curOffsetBig += BigInt(got);
        }
        remaining -= got;
        totalRead += got;

        if (got < chunk) {
          break;
        }
      }

      return totalRead;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  async _readAsyncWithClaimedLane(h, offset, dst, reqLen) {
    let lastStatus = HttpfsStatus.Claimed;
    const header = this._headerView;
    try {
      const cap = this.payloadCapacity;
      if (cap === 0) return -1;

      let useNumericOffset = false;
      let curOffsetNum = 0;
      let curOffsetBig = 0n;
      if (typeof offset === 'number') {
        if (offset + reqLen <= Number.MAX_SAFE_INTEGER) {
          useNumericOffset = true;
          curOffsetNum = offset;
        } else {
          curOffsetBig = BigInt(offset);
        }
      } else if (offset <= MAX_SAFE_INT_BIGINT && Number(offset) + reqLen <= Number.MAX_SAFE_INTEGER) {
        useNumericOffset = true;
        curOffsetNum = Number(offset);
      } else {
        curOffsetBig = offset;
      }

      let remaining = reqLen;
      let outCursor = 0;
      let totalRead = 0;

      while (remaining > 0) {
        const chunk = remaining < cap ? remaining : cap;
        header.setUint32(HttpfsOffsets.OP, HttpfsOp.Read, true);
        header.setInt32(HttpfsOffsets.HANDLE, h, true);
        if (useNumericOffset) {
          writeUint64LE(header, HttpfsOffsets.OFFSET, curOffsetNum);
        } else {
          header.setBigUint64(HttpfsOffsets.OFFSET, curOffsetBig, true);
        }
        header.setUint32(HttpfsOffsets.LENGTH, chunk >>> 0, true);
        header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
        header.setInt32(HttpfsOffsets.RESULT, -1, true);
        header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);

        await this._runRoundtripAsyncCore();
        const status = this._lastStatus;
        const result = this._lastResultNum;
        lastStatus = status;
        if (
          status !== HttpfsStatus.ResponseReady ||
          !Number.isSafeInteger(result) ||
          result < 0 ||
          result > chunk
        ) {
          return Number.isFinite(result) && result < 0 ? result : -1;
        }

        const got = result;
        if (got > 0) {
          this._copyPayloadToDst(got, dst, outCursor);
        }

        outCursor += got;
        if (useNumericOffset) {
          curOffsetNum += got;
        } else {
          curOffsetBig += BigInt(got);
        }
        remaining -= got;
        totalRead += got;

        if (got < chunk) {
          break;
        }
      }

      return totalRead;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  read(handle, offset, dst, len) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return -1;
    const h = handle | 0;
    if (!(dst instanceof Uint8Array)) return -1;
    const reqLen = len === undefined ? dst.byteLength : toSafeNonNegNumber(len, 'len');
    if (reqLen === 0) return 0;
    if (reqLen > dst.byteLength) return -1;

    if (this.payloadCapacity === 0) return -1;
    validateReadOffset(offset);

    if (!this._acquireLaneSync()) {
      return -1;
    }
    return this._readWithClaimedLane(h, offset, dst, reqLen);
  }

  async readAsync(handle, offset, dst, len) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return -1;
    const h = handle | 0;
    if (!(dst instanceof Uint8Array)) return -1;
    const reqLen = len === undefined ? dst.byteLength : toSafeNonNegNumber(len, 'len');
    if (reqLen === 0) return 0;
    if (reqLen > dst.byteLength) return -1;

    if (this.payloadCapacity === 0) return -1;
    validateReadOffset(offset);

    const fast = this._tryAcquireLaneImmediate();
    if (fast === HttpfsStatus.Shutdown) {
      return -1;
    }
    if (fast !== HttpfsStatus.Idle && !(await this._acquireLaneAsync())) {
      return -1;
    }
    return this._readAsyncWithClaimedLane(h, offset, dst, reqLen);
  }

  _closeWithClaimedLane(h) {
    let lastStatus = HttpfsStatus.Claimed;
    const header = this._headerView;
    try {
      header.setUint32(HttpfsOffsets.OP, HttpfsOp.Close, true);
      header.setInt32(HttpfsOffsets.HANDLE, h, true);
      header.setUint32(HttpfsOffsets.OFFSET, 0, true);
      header.setUint32(HttpfsOffsets.OFFSET + 4, 0, true);
      header.setUint32(HttpfsOffsets.LENGTH, 0, true);
      header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
      header.setInt32(HttpfsOffsets.RESULT, -1, true);
      header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);

      this._runRoundtripSyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      return status === HttpfsStatus.ResponseReady && result >= 0;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  async _closeAsyncWithClaimedLane(h) {
    let lastStatus = HttpfsStatus.Claimed;
    const header = this._headerView;
    try {
      header.setUint32(HttpfsOffsets.OP, HttpfsOp.Close, true);
      header.setInt32(HttpfsOffsets.HANDLE, h, true);
      header.setUint32(HttpfsOffsets.OFFSET, 0, true);
      header.setUint32(HttpfsOffsets.OFFSET + 4, 0, true);
      header.setUint32(HttpfsOffsets.LENGTH, 0, true);
      header.setUint32(HttpfsOffsets.LENGTH + 4, 0, true);
      header.setInt32(HttpfsOffsets.RESULT, -1, true);
      header.setInt32(HttpfsOffsets.RESULT + 4, -1, true);

      await this._runRoundtripAsyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      return status === HttpfsStatus.ResponseReady && result >= 0;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  close(handle) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return false;
    const h = handle | 0;
    if (!this._acquireLaneSync()) {
      return false;
    }
    return this._closeWithClaimedLane(h);
  }

  async closeAsync(handle) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return false;
    const h = handle | 0;
    const fast = this._tryAcquireLaneImmediate();
    if (fast === HttpfsStatus.Shutdown) {
      return false;
    }
    if (fast !== HttpfsStatus.Idle && !(await this._acquireLaneAsync())) {
      return false;
    }
    return this._closeAsyncWithClaimedLane(h);
  }

  _statWithClaimedLane(relPath, measured) {
    let lastStatus = HttpfsStatus.Claimed;
    try {
      const byteLen = measured > 0 ? measured : -measured;
      if (byteLen === 0 || byteLen > this.payloadCapacity) {
        return -22;
      }
      this._writePathPayload(HttpfsOp.Stat, relPath, measured);
      this._runRoundtripSyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      if (status !== HttpfsStatus.ResponseReady || result < 0) {
        return result < 0 ? result : -1;
      }
      return result;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  async _statAsyncWithClaimedLane(relPath, measured) {
    let lastStatus = HttpfsStatus.Claimed;
    try {
      const byteLen = measured > 0 ? measured : -measured;
      if (byteLen === 0 || byteLen > this.payloadCapacity) {
        return -22;
      }
      this._writePathPayload(HttpfsOp.Stat, relPath, measured);
      await this._runRoundtripAsyncCore();
      const status = this._lastStatus;
      const result = this._lastResultNum;
      lastStatus = status;
      if (status !== HttpfsStatus.ResponseReady || result < 0) {
        return result < 0 ? result : -1;
      }
      return result;
    } finally {
      this._resetToIdle(lastStatus);
    }
  }

  stat(relPath) {
    if (this._destroyed) {
      return -1;
    }
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return -22;
    }
    const cap = this.payloadCapacity;
    if (relPath.length > cap) {
      return -22;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > cap) {
      return -22;
    }
    if (!this._acquireLaneSync()) {
      return -1;
    }
    return this._statWithClaimedLane(relPath, measured);
  }

  async statAsync(relPath) {
    if (this._destroyed) {
      return -1;
    }
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return -22;
    }
    const cap = this.payloadCapacity;
    if (relPath.length > cap) {
      return -22;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > cap) {
      return -22;
    }
    const fast = this._tryAcquireLaneImmediate();
    if (fast === HttpfsStatus.Shutdown) {
      return -1;
    }
    if (fast !== HttpfsStatus.Idle && !(await this._acquireLaneAsync())) {
      return -1;
    }
    return this._statAsyncWithClaimedLane(relPath, measured);
  }
}

HttpfsMailboxClient.supportsLanePool = true;

/**
 * Zero-contention dynamic multi-lane HTTPFS mailbox client across all N SAB lanes.
 *
 * Eliminates birthday-paradox head-of-line blocking when many Wasm64 pthreads share an
 * N-lane SAB pool: each acquire performs a zero-allocation lock-free CAS scan starting at
 * `preferredLane` and wrapping across `(preferredLane + i) % N` before ever blocking on
 * `Atomics.wait()` on `preferredLane`, and rescans all N lanes after every wake.
 */
class HttpfsMailboxSyncPoolClient extends HttpfsMailboxClient {
  constructor(slotBuffers, optionsOrResponder = {}) {
    super(HTTPFS_POOL_SUPER_SENTINEL);
    if (
      !Array.isArray(slotBuffers) ||
      slotBuffers.length < 1 ||
      slotBuffers.length > HTTPFS_MAX_PIPELINE_SLOTS
    ) {
      throw new RangeError(
        `HttpfsMailboxSyncPoolClient requires 1..${HTTPFS_MAX_PIPELINE_SLOTS} SharedArrayBuffer slots`,
      );
    }
    const options =
      typeof optionsOrResponder === 'function'
        ? { responder: optionsOrResponder }
        : optionsOrResponder || {};
    const count = slotBuffers.length;
    this._laneCount = count;
    this._preferredLane = normalizePreferredLane(options.preferredLane, count);
    this._sabs = new Array(count);
    this._lanes = new Array(count);
    this._statusViews = new Array(count);
    this._isSharedLanes = new Uint8Array(count);
    this._responder = typeof options.responder === 'function' ? options.responder : null;
    this._timeoutMs =
      typeof options.timeoutMs === 'number' && options.timeoutMs > 0
        ? options.timeoutMs
        : 30000;
    this._waitSliceMs =
      typeof options.waitSliceMs === 'number' && options.waitSliceMs > 0
        ? Math.min(options.waitSliceMs, this._timeoutMs)
        : Math.min(HTTPFS_CLIENT_POOL_WAIT_SLICE_MS, this._timeoutMs);

    const laneOptions = {
      responder: this._responder,
      timeoutMs: this._timeoutMs,
    };
    let maxCap = 0;
    for (let i = 0; i < count; i += 1) {
      const sab = slotBuffers[i];
      assertValidMailboxBuffer(sab);
      const lane = new HttpfsMailboxClient(sab, laneOptions);
      this._sabs[i] = sab;
      this._lanes[i] = lane;
      this._statusViews[i] = lane._statusView;
      this._isSharedLanes[i] = lane._isShared ? 1 : 0;
      const cap = lane.payloadCapacity;
      if (cap > maxCap) {
        maxCap = cap;
      }
    }
    this.sab = this._sabs[this._preferredLane];
    this._maxPayloadCapacity = maxCap;
    this._acquires = 0;
    this._preferredHits = 0;
    this._spillHits = 0;
    this._waitCount = 0;
    this._lastLaneIndex = -1;
    this._acquiresByLane = new Uint32Array(count);
    this._destroyed = false;
  }

  get laneCount() {
    return this._laneCount;
  }

  get preferredLane() {
    return this._preferredLane;
  }

  get sabs() {
    return this._sabs;
  }

  get lastLaneIndex() {
    return this._lastLaneIndex;
  }

  get payloadCapacity() {
    return this._lanes[this._preferredLane].payloadCapacity;
  }

  setResponder(responder) {
    this._responder = typeof responder === 'function' ? responder : null;
    const lanes = this._lanes;
    for (let i = 0; i < lanes.length; i += 1) {
      lanes[i].setResponder(this._responder);
    }
  }

  getStats() {
    return {
      laneCount: this._laneCount,
      preferredLane: this._preferredLane,
      acquires: this._acquires,
      preferredHits: this._preferredHits,
      spillHits: this._spillHits,
      waitCount: this._waitCount,
      lastLaneIndex: this._lastLaneIndex,
      acquiresByLane: Array.from(this._acquiresByLane),
    };
  }

  resetStats() {
    this._acquires = 0;
    this._preferredHits = 0;
    this._spillHits = 0;
    this._waitCount = 0;
    this._lastLaneIndex = -1;
    this._acquiresByLane.fill(0);
  }

  shutdown() {
    const lanes = this._lanes;
    for (let i = 0; i < lanes.length; i += 1) {
      lanes[i].shutdown();
    }
  }

  abort() {
    this.shutdown();
  }

  destroy() {
    this._destroyed = true;
    this._responder = null;
    const lanes = this._lanes;
    for (let i = 0; i < lanes.length; i += 1) {
      lanes[i].destroy();
    }
  }

  _recordAcquire(laneIdx) {
    this._acquires += 1;
    this._lastLaneIndex = laneIdx;
    this._acquiresByLane[laneIdx] += 1;
    if (laneIdx === this._preferredLane) {
      this._preferredHits += 1;
    } else {
      this._spillHits += 1;
    }
  }

  _tryAcquireAnyLaneImmediate() {
    const count = this._laneCount;
    const preferred = this._preferredLane;
    const statusViews = this._statusViews;
    const isSharedLanes = this._isSharedLanes;
    const hasCas = typeof Atomics.compareExchange === 'function';
    let shutdownCount = 0;

    for (let i = 0; i < count; i += 1) {
      const idx = preferred + i;
      const laneIdx = idx < count ? idx : idx - count;
      const sv = statusViews[laneIdx];
      let observed;
      if (!isSharedLanes[laneIdx] || !hasCas) {
        observed = sv[0];
        if (observed === HttpfsStatus.Idle) {
          sv[0] = HttpfsStatus.Claimed;
          return laneIdx;
        }
      } else {
        observed = Atomics.compareExchange(
          sv,
          0,
          HttpfsStatus.Idle,
          HttpfsStatus.Claimed,
        );
        if (observed === HttpfsStatus.Idle) {
          return laneIdx;
        }
      }
      if (observed === HttpfsStatus.Shutdown) {
        shutdownCount += 1;
      }
    }
    return shutdownCount === count ? -2 : -1;
  }

  _acquireLaneSync() {
    const immediate = this._tryAcquireAnyLaneImmediate();
    if (immediate >= 0) {
      this._recordAcquire(immediate);
      return immediate;
    }
    if (immediate === -2) {
      return -1;
    }

    const count = this._laneCount;
    const preferred = this._preferredLane;
    const statusViews = this._statusViews;
    const isSharedLanes = this._isSharedLanes;
    const spinRounds = Math.max(1, (HTTPFS_CLIENT_SYNC_SPIN_ITERS / count) | 0);

    // Brief bounded spin across all lanes before entering OS futex sleep.
    for (let s = 0; s < spinRounds; s += 1) {
      let shutdownCount = 0;
      for (let i = 0; i < count; i += 1) {
        const idx = preferred + i;
        const laneIdx = idx < count ? idx : idx - count;
        const sv = statusViews[laneIdx];
        let observed = isSharedLanes[laneIdx] ? Atomics.load(sv, 0) : sv[0];
        if (observed === HttpfsStatus.Idle) {
          if (isSharedLanes[laneIdx]) {
            observed = Atomics.compareExchange(
              sv,
              0,
              HttpfsStatus.Idle,
              HttpfsStatus.Claimed,
            );
          } else {
            sv[0] = HttpfsStatus.Claimed;
          }
          if (observed === HttpfsStatus.Idle) {
            this._recordAcquire(laneIdx);
            return laneIdx;
          }
        }
        if (observed === HttpfsStatus.Shutdown) {
          shutdownCount += 1;
        }
      }
      if (shutdownCount === count) {
        return -1;
      }
    }

    const deadline = defaultNowMs() + this._timeoutMs;
    const waitSliceMs = this._waitSliceMs;
    while (true) {
      let shutdownCount = 0;
      let waitLane = -1;
      let waitObserved = HttpfsStatus.Idle;
      for (let i = 0; i < count; i += 1) {
        const idx = preferred + i;
        const laneIdx = idx < count ? idx : idx - count;
        const sv = statusViews[laneIdx];
        if (!isSharedLanes[laneIdx]) {
          const obs = sv[0];
          if (obs === HttpfsStatus.Idle) {
            sv[0] = HttpfsStatus.Claimed;
            this._recordAcquire(laneIdx);
            return laneIdx;
          }
          if (obs === HttpfsStatus.Shutdown) {
            shutdownCount += 1;
          }
          continue;
        }
        const obs = Atomics.compareExchange(
          sv,
          0,
          HttpfsStatus.Idle,
          HttpfsStatus.Claimed,
        );
        if (obs === HttpfsStatus.Idle) {
          this._recordAcquire(laneIdx);
          return laneIdx;
        }
        if (obs === HttpfsStatus.Shutdown) {
          shutdownCount += 1;
          continue;
        }
        if (waitLane < 0) {
          waitLane = laneIdx;
          waitObserved = obs;
        }
      }
      if (shutdownCount === count || waitLane < 0) {
        return -1;
      }
      const remaining = deadline - defaultNowMs();
      if (remaining <= 0) {
        return -1;
      }
      const slice = count > 1 && remaining > waitSliceMs ? waitSliceMs : remaining;
      this._waitCount += 1;
      Atomics.wait(statusViews[waitLane], 0, waitObserved, slice);
    }
  }

  async _acquireLaneAsync() {
    const immediate = this._tryAcquireAnyLaneImmediate();
    if (immediate >= 0) {
      this._recordAcquire(immediate);
      return immediate;
    }
    if (immediate === -2) {
      return -1;
    }

    const count = this._laneCount;
    const preferred = this._preferredLane;
    const statusViews = this._statusViews;
    const isSharedLanes = this._isSharedLanes;
    const deadline = defaultNowMs() + this._timeoutMs;
    const waitSliceMs = this._waitSliceMs;

    while (true) {
      let shutdownCount = 0;
      let waitLane = -1;
      let waitObserved = HttpfsStatus.Idle;
      for (let i = 0; i < count; i += 1) {
        const idx = preferred + i;
        const laneIdx = idx < count ? idx : idx - count;
        const sv = statusViews[laneIdx];
        if (!isSharedLanes[laneIdx]) {
          const obs = sv[0];
          if (obs === HttpfsStatus.Idle) {
            sv[0] = HttpfsStatus.Claimed;
            this._recordAcquire(laneIdx);
            return laneIdx;
          }
          if (obs === HttpfsStatus.Shutdown) {
            shutdownCount += 1;
          }
          continue;
        }
        const obs = Atomics.compareExchange(
          sv,
          0,
          HttpfsStatus.Idle,
          HttpfsStatus.Claimed,
        );
        if (obs === HttpfsStatus.Idle) {
          this._recordAcquire(laneIdx);
          return laneIdx;
        }
        if (obs === HttpfsStatus.Shutdown) {
          shutdownCount += 1;
          continue;
        }
        if (waitLane < 0) {
          waitLane = laneIdx;
          waitObserved = obs;
        }
      }
      if (shutdownCount === count || waitLane < 0) {
        return -1;
      }
      const remaining = deadline - defaultNowMs();
      if (remaining <= 0) {
        return -1;
      }
      const slice = count > 1 && remaining > waitSliceMs ? waitSliceMs : remaining;
      this._waitCount += 1;
      if (typeof Atomics.waitAsync === 'function') {
        const waitObj = Atomics.waitAsync(statusViews[waitLane], 0, waitObserved, slice);
        if (waitObj.async) {
          await waitObj.value;
        }
      } else {
        await new Promise((r) => setTimeout(r, 1));
      }
    }
  }

  open(relPath) {
    if (this._destroyed || typeof relPath !== 'string' || relPath.length === 0) {
      return -1;
    }
    const maxCap = this._maxPayloadCapacity;
    if (relPath.length > maxCap) {
      return -1;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > maxCap) {
      return -1;
    }
    const laneIdx = this._acquireLaneSync();
    if (laneIdx < 0) {
      return -1;
    }
    return this._lanes[laneIdx]._openWithClaimedLane(relPath, measured);
  }

  async openAsync(relPath) {
    if (this._destroyed || typeof relPath !== 'string' || relPath.length === 0) {
      return -1;
    }
    const maxCap = this._maxPayloadCapacity;
    if (relPath.length > maxCap) {
      return -1;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > maxCap) {
      return -1;
    }
    let laneIdx = this._tryAcquireAnyLaneImmediate();
    if (laneIdx === -2) {
      return -1;
    }
    if (laneIdx >= 0) {
      this._recordAcquire(laneIdx);
    } else {
      laneIdx = await this._acquireLaneAsync();
      if (laneIdx < 0) {
        return -1;
      }
    }
    return this._lanes[laneIdx]._openAsyncWithClaimedLane(relPath, measured);
  }

  read(handle, offset, dst, len) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return -1;
    const h = handle | 0;
    if (!(dst instanceof Uint8Array)) return -1;
    const reqLen = len === undefined ? dst.byteLength : toSafeNonNegNumber(len, 'len');
    if (reqLen === 0) return 0;
    if (reqLen > dst.byteLength) return -1;

    if (this._maxPayloadCapacity === 0) return -1;
    validateReadOffset(offset);

    const laneIdx = this._acquireLaneSync();
    if (laneIdx < 0) {
      return -1;
    }
    return this._lanes[laneIdx]._readWithClaimedLane(h, offset, dst, reqLen);
  }

  async readAsync(handle, offset, dst, len) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return -1;
    const h = handle | 0;
    if (!(dst instanceof Uint8Array)) return -1;
    const reqLen = len === undefined ? dst.byteLength : toSafeNonNegNumber(len, 'len');
    if (reqLen === 0) return 0;
    if (reqLen > dst.byteLength) return -1;

    if (this._maxPayloadCapacity === 0) return -1;
    validateReadOffset(offset);

    let laneIdx = this._tryAcquireAnyLaneImmediate();
    if (laneIdx === -2) {
      return -1;
    }
    if (laneIdx >= 0) {
      this._recordAcquire(laneIdx);
    } else {
      laneIdx = await this._acquireLaneAsync();
      if (laneIdx < 0) {
        return -1;
      }
    }
    return this._lanes[laneIdx]._readAsyncWithClaimedLane(h, offset, dst, reqLen);
  }

  // Concurrent multi-range read: spreads the chunks of several ranges over every lane that is free
  // right now (it blocks for the first lane only), so one pthread keeps several HTTP range requests
  // in flight without extra threads. Items are `{ handle, offset, dst, len }`; `item.result` gets
  // the bytes read (a short read ends that item, like read()) or a negative errno.
  readv(items) {
    const n = items.length;
    const lanes = this._lanes;
    let cap = lanes[0].payloadCapacity;
    for (let i = 1; i < lanes.length; i += 1) {
      cap = Math.min(cap, lanes[i].payloadCapacity);
    }
    let chunkTotal = 0;
    let eligible = !this._destroyed && !this._responder && lanes.length > 1 && cap > 0;
    for (let i = 0; eligible && i < n; i += 1) {
      const it = items[i];
      eligible =
        isValidMailboxHandle(it.handle) &&
        it.dst instanceof Uint8Array &&
        Number.isSafeInteger(it.offset) &&
        it.offset >= 0 &&
        it.len > 0 &&
        it.len <= it.dst.byteLength &&
        Number.isSafeInteger(it.offset + it.len);
      chunkTotal += eligible ? Math.ceil(it.len / cap) : 0;
    }
    for (let i = 0; eligible && i < lanes.length; i += 1) {
      eligible = this._isSharedLanes[i] === 1;
    }
    if (!eligible || chunkTotal < 2) {
      for (let i = 0; i < n; i += 1) {
        const it = items[i];
        it.result = this.read(it.handle, it.offset, it.dst, it.len);
      }
      return n;
    }

    const chunkItem = new Int32Array(chunkTotal);
    const chunkPos = new Float64Array(chunkTotal);
    const chunkGot = new Float64Array(chunkTotal).fill(-1);
    for (let i = 0, c = 0; i < n; i += 1) {
      for (let pos = 0; pos < items[i].len; pos += cap) {
        chunkItem[c] = i;
        chunkPos[c] = pos;
        c += 1;
      }
    }

    const first = this._acquireLaneSync();
    if (first < 0) {
      for (let i = 0; i < n; i += 1) {
        items[i].result = -1;
      }
      return n;
    }
    const held = [first];
    // Cap per-caller wave width to half the pool (min 2) so competing threads always retain free lanes.
    const want = Math.min(chunkTotal, Math.max(2, Math.floor(lanes.length / 2)));
    while (held.length < want) {
      const laneIdx = this._tryAcquireAnyLaneImmediate();
      if (laneIdx < 0) {
        break;
      }
      this._recordAcquire(laneIdx);
      held.push(laneIdx);
    }
    const laneStatus = new Int32Array(want).fill(HttpfsStatus.Claimed);
    const laneChunk = new Int32Array(want).fill(-1);
    const chunkErr = new Float64Array(chunkTotal);
    const waitSliceMs = Math.max(1, Math.min(this._waitSliceMs || HTTPFS_CLIENT_POOL_WAIT_SLICE_MS, HTTPFS_CLIENT_POOL_WAIT_SLICE_MS));
    const deadline = defaultNowMs() + this._timeoutMs;
    const dispatchSlot = (w, c) => {
      const it = items[chunkItem[c]];
      const lane = lanes[held[w]];
      const chunk = Math.min(cap, it.len - chunkPos[c]);
      lane._writeReadRequest(it.handle | 0, it.offset + chunkPos[c], chunk);
      if (!lane._publishRequestReady()) {
        laneStatus[w] = HttpfsStatus.Shutdown;
        laneChunk[w] = -1;
        chunkErr[c] = -1;
        return false;
      }
      laneStatus[w] = HttpfsStatus.RequestReady;
      laneChunk[w] = c;
      return true;
    };
    try {
      let next = 0;
      let inFlight = 0;
      for (let w = 0; w < held.length && next < chunkTotal; w += 1) {
        if (dispatchSlot(w, next)) {
          inFlight += 1;
        }
        next += 1;
      }
      let waitCursor = 0;
      const spinRounds = Math.max(1, (HTTPFS_CLIENT_SYNC_SPIN_ITERS / Math.max(1, held.length)) | 0);
      while (inFlight > 0) {
        let progressed = false;
        let firstActive = -1;
        let waitSlot = -1;
        for (let spin = 0; spin < spinRounds && !progressed; spin += 1) {
          firstActive = -1;
          waitSlot = -1;
          for (let w = 0; w < held.length; w += 1) {
            const c = laneChunk[w];
            if (c < 0) {
              continue;
            }
            const lane = lanes[held[w]];
            const st = Atomics.load(lane._statusView, 0);
            if (st === HttpfsStatus.RequestReady) {
              if (firstActive < 0) firstActive = w;
              if (waitSlot < 0 && w >= waitCursor) waitSlot = w;
              continue;
            }
            progressed = true;
            const result = readInt64ResultNum(lane._headerView, HttpfsOffsets.RESULT);
            lane._lastStatus = st;
            lane._lastResultNum = result;
            laneStatus[w] = st;
            laneChunk[w] = -1;
            inFlight -= 1;
            const it = items[chunkItem[c]];
            const chunk = Math.min(cap, it.len - chunkPos[c]);
            if (
              st !== HttpfsStatus.ResponseReady ||
              !Number.isSafeInteger(result) ||
              result < 0 ||
              result > chunk
            ) {
              chunkErr[c] = Number.isFinite(result) && result < 0 ? result : -1;
            } else {
              if (result > 0) {
                lane._copyPayloadToDst(result, it.dst, chunkPos[c]);
              }
              chunkGot[c] = result;
            }
            if (next < chunkTotal && st !== HttpfsStatus.Shutdown) {
              if (dispatchSlot(w, next)) {
                inFlight += 1;
              }
              next += 1;
            } else if (next >= chunkTotal && st !== HttpfsStatus.Shutdown) {
              lane._resetToIdle(st);
              held[w] = -1;
            }
          }
        }
        // Opportunistically grow up to `want` if sibling threads released lanes mid-readv.
        while (held.length < want && next < chunkTotal) {
          const extra = this._tryAcquireAnyLaneImmediate();
          if (extra < 0) break;
          this._recordAcquire(extra);
          const w = held.length;
          held.push(extra);
          laneStatus[w] = HttpfsStatus.Claimed;
          if (dispatchSlot(w, next)) {
            inFlight += 1;
          }
          next += 1;
          progressed = true;
        }
        if (progressed || inFlight === 0) {
          continue;
        }
        const remaining = deadline - defaultNowMs();
        if (remaining <= 0) {
          for (let w = 0; w < held.length; w += 1) {
            if (laneChunk[w] >= 0) {
              chunkErr[laneChunk[w]] = -110;
              laneChunk[w] = -1;
            }
          }
          break;
        }
        const targetW = waitSlot >= 0 ? waitSlot : firstActive;
        if (targetW < 0) {
          break;
        }
        waitCursor = (targetW + 1) % held.length;
        const slice =
          inFlight > 1 || (held.length < want && next < chunkTotal)
            ? Math.min(waitSliceMs, remaining)
            : remaining;
        Atomics.wait(lanes[held[targetW]]._statusView, 0, HttpfsStatus.RequestReady, slice);
      }
      for (; next < chunkTotal; next += 1) {
        chunkErr[next] = -1;
      }
    } finally {
      for (let w = 0; w < held.length; w += 1) {
        if (held[w] >= 0) {
          lanes[held[w]]._resetToIdle(laneStatus[w]);
        }
      }
    }

    // Per item: the contiguous prefix of full chunks, ending at the first short chunk; an error
    // chunk reached before that fails the item like a failed read().
    for (let i = 0, c = 0; i < n; i += 1) {
      const it = items[i];
      let total = 0;
      let ended = false;
      it.result = 0;
      for (; c < chunkTotal && chunkItem[c] === i; c += 1) {
        if (ended) {
          continue;
        }
        if (chunkGot[c] < 0) {
          it.result = chunkErr[c] < 0 ? chunkErr[c] : -1;
          ended = true;
          continue;
        }
        total += chunkGot[c];
        if (chunkGot[c] < Math.min(cap, it.len - chunkPos[c])) {
          ended = true;
        }
      }
      if (!ended || it.result === 0) {
        it.result = total;
      }
    }
    return n;
  }

  close(handle) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return false;
    const h = handle | 0;
    const laneIdx = this._acquireLaneSync();
    if (laneIdx < 0) {
      return false;
    }
    return this._lanes[laneIdx]._closeWithClaimedLane(h);
  }

  async closeAsync(handle) {
    if (this._destroyed || !isValidMailboxHandle(handle)) return false;
    const h = handle | 0;
    let laneIdx = this._tryAcquireAnyLaneImmediate();
    if (laneIdx === -2) {
      return false;
    }
    if (laneIdx >= 0) {
      this._recordAcquire(laneIdx);
    } else {
      laneIdx = await this._acquireLaneAsync();
      if (laneIdx < 0) {
        return false;
      }
    }
    return this._lanes[laneIdx]._closeAsyncWithClaimedLane(h);
  }

  stat(relPath) {
    if (this._destroyed) {
      return -1;
    }
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return -22;
    }
    const maxCap = this._maxPayloadCapacity;
    if (relPath.length > maxCap) {
      return -22;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > maxCap) {
      return -22;
    }
    const laneIdx = this._acquireLaneSync();
    if (laneIdx < 0) {
      return -1;
    }
    return this._lanes[laneIdx]._statWithClaimedLane(relPath, measured);
  }

  async statAsync(relPath) {
    if (this._destroyed) {
      return -1;
    }
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return -22;
    }
    const maxCap = this._maxPayloadCapacity;
    if (relPath.length > maxCap) {
      return -22;
    }
    const measured = measurePathUtf8(relPath);
    const byteLen = measured > 0 ? measured : -measured;
    if (byteLen === 0 || byteLen > maxCap) {
      return -22;
    }
    let laneIdx = this._tryAcquireAnyLaneImmediate();
    if (laneIdx === -2) {
      return -1;
    }
    if (laneIdx >= 0) {
      this._recordAcquire(laneIdx);
    } else {
      laneIdx = await this._acquireLaneAsync();
      if (laneIdx < 0) {
        return -1;
      }
    }
    return this._lanes[laneIdx]._statAsyncWithClaimedLane(relPath, measured);
  }
}

function createHttpfsMailboxPool(
  slotCount = HTTPFS_DEFAULT_PIPELINE_SLOTS,
  payloadCapacity = HTTPFS_PAYLOAD_BYTES,
) {
  const count = Math.floor(Number(slotCount));
  if (!Number.isInteger(count) || count < 1 || count > HTTPFS_MAX_PIPELINE_SLOTS) {
    throw new RangeError(
      `Invalid HTTPFS mailbox slotCount: ${slotCount} (expected 1..${HTTPFS_MAX_PIPELINE_SLOTS})`,
    );
  }
  const slots = [];
  for (let i = 0; i < count; i += 1) {
    slots.push(createHttpfsMailboxBuffer(payloadCapacity));
  }
  return slots;
}

class HttpfsMailboxPoolHost {
  constructor(slotBuffers, options = {}) {
    if (
      !Array.isArray(slotBuffers) ||
      slotBuffers.length < 1 ||
      slotBuffers.length > HTTPFS_MAX_PIPELINE_SLOTS
    ) {
      throw new RangeError(
        `HttpfsMailboxPoolHost requires 1..${HTTPFS_MAX_PIPELINE_SLOTS} SharedArrayBuffer slots`,
      );
    }
    this._shared = createSharedMailboxHostState(options, true, slotBuffers.length);
    const SlotCtor =
      typeof options._slotHostCtor === 'function' ? options._slotHostCtor : HttpfsMailboxHost;
    this._slots = slotBuffers.map(
      (sab, index) =>
        new SlotCtor(sab, {
          ...options,
          _sharedState: this._shared,
          _laneIndex: index,
          _pool: this,
        }),
    );
    // Pre-allocated scratch buffers for zero-allocation round-robin slot polling.
    this._syncedSlotsRef = this._slots;
    this._pollCursor = 0;
    this._pollResults = new Array(slotBuffers.length).fill(false);
    this._slotPromises = new Array(slotBuffers.length);
    this._destroyed = false;
  }

  _syncSlotLaneIndices() {
    const slots = this._slots;
    if (this._syncedSlotsRef === slots) {
      return;
    }
    const count = slots.length;
    for (let i = 0; i < count; i += 1) {
      const slot = slots[i];
      if (slot._laneIndex !== i) {
        slot._laneIndex = i;
        if (slot._laneReadOptions) {
          slot._laneReadOptions.laneIndex = i;
        } else {
          slot._laneReadOptions = { laneIndex: i };
        }
      }
      if (slot._pool !== this) {
        slot._pool = this;
      }
    }
    this._syncedSlotsRef = slots;
  }

  /**
   * Zero-allocation round-robin scan across sibling lanes to immediately dispatch any
   * non-in-flight `RequestReady` lane without waiting for its `Atomics.waitAsync` macrotask.
   */
  _dispatchReadySiblings(excludeIdx) {
    const slots = this._slots;
    const count = slots.length;
    if (count <= 1) {
      return 0;
    }
    const start = this._pollCursor % count;
    let dispatchedCount = 0;
    let lastDispatched = -1;
    for (let offset = 0; offset < count; offset += 1) {
      const idx = (start + offset) % count;
      if (idx === excludeIdx) {
        continue;
      }
      const slot = slots[idx];
      if (slot._inFlight) {
        continue;
      }
      if (Atomics.load(slot._statusView, 0) !== HttpfsStatus.RequestReady) {
        continue;
      }
      const dispatched = slot._dispatchOnce();
      if (dispatched !== false) {
        dispatchedCount += 1;
        lastDispatched = idx;
      }
    }
    if (lastDispatched >= 0) {
      this._pollCursor = (lastDispatched + 1) % count;
    }
    return dispatchedCount;
  }

  get slotCount() {
    return this._slots.length;
  }

  get isRunning() {
    const slots = this._slots;
    for (let i = 0; i < slots.length; i += 1) {
      if (slots[i].isRunning) {
        return true;
      }
    }
    return false;
  }

  get chunkCache() {
    return this._shared.chunkCache || null;
  }

  flushPrefetches() {
    return this._slots[0].flushPrefetches();
  }

  getHandleTelemetry(handle) {
    return this._slots[0].getHandleTelemetry(handle);
  }

  getStats() {
    this._syncSlotLaneIndices();
    const slots = this._slots;
    const count = slots.length;
    const base = slots[0].getStats();
    const requestsByLane = new Array(count);
    const perSlot = new Array(count);
    let summedLaneRequests = 0;
    for (let i = 0; i < count; i += 1) {
      const slot = slots[i];
      const laneReqs = slot._slotRequests;
      requestsByLane[i] = laneReqs;
      summedLaneRequests += laneReqs;
      perSlot[i] = {
        slotIndex: i,
        requests: laneReqs,
        syncFastPathHits: slot._slotSyncFastPathHits,
        asyncPathHits: slot._slotAsyncPathHits,
      };
    }
    const totalRequests = Math.max(this._shared.stats.requests, summedLaneRequests);
    return {
      ...base,
      slotCount: count,
      totalRequests,
      requestsByLane,
      activeLanes: this._shared.stats.activeLanes,
      peakActiveLanes: this._shared.stats.peakActiveLanes,
      perSlot,
    };
  }

  resetStats() {
    this._syncSlotLaneIndices();
    const slots = this._slots;
    slots[0].resetStats();
    for (let i = 1; i < slots.length; i += 1) {
      slots[i]._slotRequests = 0;
      slots[i]._slotSyncFastPathHits = 0;
      slots[i]._slotAsyncPathHits = 0;
    }
    this._pollCursor = 0;
  }

  /**
   * Fair, non-blocking, zero-allocation round-robin poll across all attached lanes.
   * Skips already in-flight async lanes without stalling other lanes and advances the
   * round-robin cursor past the last dispatched lane so no lane can starve siblings.
   */
  pollOnce(maxDispatches) {
    if (this._destroyed) {
      return 0;
    }
    this._syncSlotLaneIndices();
    const slots = this._slots;
    const count = slots.length;
    const budget =
      maxDispatches === undefined || maxDispatches === null
        ? count
        : Math.max(0, Math.min(count, Math.floor(Number(maxDispatches)) || 0));
    if (budget === 0) {
      return 0;
    }
    const start = this._pollCursor % count;
    let dispatchedCount = 0;
    let lastDispatched = -1;
    for (let offset = 0; offset < count && dispatchedCount < budget; offset += 1) {
      const idx = (start + offset) % count;
      const slot = slots[idx];
      if (slot._inFlight) {
        continue;
      }
      if (Atomics.load(slot._statusView, 0) !== HttpfsStatus.RequestReady) {
        continue;
      }
      const dispatched = slot._dispatchOnce();
      if (dispatched !== false) {
        dispatchedCount += 1;
        lastDispatched = idx;
      }
    }
    this._pollCursor = lastDispatched >= 0 ? (lastDispatched + 1) % count : (start + 1) % count;
    return dispatchedCount;
  }

  processOnce() {
    if (this._destroyed) {
      return Promise.resolve(new Array(this._slots.length).fill(false));
    }
    this._syncSlotLaneIndices();
    const slots = this._slots;
    const count = slots.length;
    if (this._pollResults.length !== count) {
      this._pollResults = new Array(count).fill(false);
    }
    const start = this._pollCursor % count;
    let hasPending = false;
    let lastDispatched = -1;
    for (let offset = 0; offset < count; offset += 1) {
      const idx = (start + offset) % count;
      const slot = slots[idx];
      const dispatched = slot._dispatchOnce();
      if (isThenable(dispatched)) {
        hasPending = true;
        this._pollResults[idx] = dispatched;
        lastDispatched = idx;
      } else {
        const didDispatch = Boolean(dispatched);
        this._pollResults[idx] = didDispatch;
        if (didDispatch) {
          lastDispatched = idx;
        }
      }
    }
    this._pollCursor = lastDispatched >= 0 ? (lastDispatched + 1) % count : (start + 1) % count;
    if (!hasPending) {
      return Promise.resolve(this._pollResults.slice());
    }
    return Promise.all(this._pollResults);
  }

  start() {
    if (this._destroyed) {
      return Promise.resolve([]);
    }
    this._syncSlotLaneIndices();
    const slots = this._slots;
    const count = slots.length;
    if (this._slotPromises.length !== count) {
      this._slotPromises = new Array(count);
    }
    for (let i = 0; i < count; i += 1) {
      this._slotPromises[i] = slots[i].start();
    }
    return Promise.all(this._slotPromises);
  }

  shutdown() {
    const slots = this._slots;
    for (let i = 0; i < slots.length; i += 1) {
      slots[i].shutdown();
    }
  }

  stop() {
    const slots = this._slots;
    const count = slots.length;
    if (this._slotPromises.length !== count) {
      this._slotPromises = new Array(count);
    }
    for (let i = 0; i < count; i += 1) {
      this._slotPromises[i] = slots[i].stop();
    }
    const done = Promise.all(this._slotPromises);
    for (let i = 0; i < count; i += 1) {
      this._slotPromises[i] = null;
    }
    return done;
  }

  abort() {
    return this.stop();
  }

  onDeviceLost() {
    return this.stop();
  }

  destroy() {
    this._destroyed = true;
    const stopPromise = this.stop();
    const slots = this._slots;
    for (let i = 0; i < slots.length; i += 1) {
      if (typeof slots[i].destroy === 'function') {
        slots[i].destroy();
      }
    }
    if (this._shared) {
      for (const rec of this._shared.handleRecords.values()) {
        rec.raBuffer = null;
        rec.nextRaBuffer = null;
        rec.inFlightReadAhead = null;
      }
      this._shared.handles.clear();
      this._shared.handleRecords.clear();
      this._shared.closedOrder.length = 0;
      this._shared.manifestIndex = null;
      this._shared.manifestIndexSource = null;
      this._shared.manifestIndexFiles = null;
      this._shared.manifestIndexLen = -1;
      if (this._shared.ownsChunkCache && this._shared.chunkCache) {
        if (typeof this._shared.chunkCache.destroy === 'function') {
          this._shared.chunkCache.destroy();
        } else if (typeof this._shared.chunkCache.clear === 'function') {
          this._shared.chunkCache.clear({ clearFileSizes: true });
        }
      }
    }
    this._pollResults.fill(false);
    return stopPromise;
  }
}

class HttpfsMailboxPoolClient {
  constructor(slotBuffers, options = {}) {
    if (
      !Array.isArray(slotBuffers) ||
      slotBuffers.length < 1 ||
      slotBuffers.length > HTTPFS_MAX_PIPELINE_SLOTS
    ) {
      throw new RangeError(
        `HttpfsMailboxPoolClient requires 1..${HTTPFS_MAX_PIPELINE_SLOTS} SharedArrayBuffer slots`,
      );
    }
    const count = slotBuffers.length;
    this._clients = slotBuffers.map((sab) => new HttpfsMailboxClient(sab, options));
    // O(1) ring buffer of free slot indices (zero Array.shift()).
    this._freeRing = new Int32Array(count);
    for (let i = 0; i < count; i += 1) {
      this._freeRing[i] = i;
    }
    this._freeHead = 0;
    this._freeTail = 0;
    this._freeCount = count;
    // O(1) cursor queue for contended waiters (zero Array.shift()).
    this._waiters = [];
    this._waiterHead = 0;
    this._destroyed = false;
    this._now = typeof options.now === 'function' ? options.now : defaultNowMs;
    this._stats = {
      requests: 0,
      activePendingSlots: 0,
      peakPendingSlots: 0,
      queuedAcquires: 0,
      totalWaitMs: 0,
      waitSamples: 0,
      maxWaitMs: 0,
    };
  }

  get slotCount() {
    return this._clients.length;
  }

  get availableSlots() {
    return this._freeCount;
  }

  _tryPopFreeSlot() {
    if (this._freeCount === 0) {
      return -1;
    }
    const slotIdx = this._freeRing[this._freeHead];
    this._freeHead += 1;
    if (this._freeHead === this._freeRing.length) {
      this._freeHead = 0;
    }
    this._freeCount -= 1;
    return slotIdx;
  }

  _waitForSlot() {
    if (this._destroyed) {
      return Promise.resolve(-1);
    }
    this._stats.queuedAcquires += 1;
    return new Promise((resolve) => {
      this._waiters.push(resolve);
    });
  }

  _acquireSlot() {
    const immediate = this._tryPopFreeSlot();
    if (immediate >= 0) {
      return Promise.resolve(immediate);
    }
    return this._waitForSlot();
  }

  _releaseSlot(slotIdx) {
    if (this._destroyed || slotIdx < 0) {
      return;
    }
    if (this._waiterHead < this._waiters.length) {
      const next = this._waiters[this._waiterHead];
      this._waiters[this._waiterHead] = null;
      this._waiterHead += 1;
      if (this._waiterHead === this._waiters.length) {
        this._waiters.length = 0;
        this._waiterHead = 0;
      } else if (this._waiterHead >= 64 && this._waiterHead * 2 >= this._waiters.length) {
        this._waiters = this._waiters.slice(this._waiterHead);
        this._waiterHead = 0;
      }
      next(slotIdx);
      return;
    }
    this._freeRing[this._freeTail] = slotIdx;
    this._freeTail += 1;
    if (this._freeTail === this._freeRing.length) {
      this._freeTail = 0;
    }
    this._freeCount += 1;
  }

  _beginSlotStats() {
    this._stats.activePendingSlots += 1;
    if (this._stats.activePendingSlots > this._stats.peakPendingSlots) {
      this._stats.peakPendingSlots = this._stats.activePendingSlots;
    }
  }

  _endSlotStats(startMs, slotIdx) {
    const elapsed = Math.max(0, this._now() - startMs);
    this._stats.activePendingSlots = Math.max(0, this._stats.activePendingSlots - 1);
    this._stats.totalWaitMs += elapsed;
    this._stats.waitSamples += 1;
    if (elapsed > this._stats.maxWaitMs) {
      this._stats.maxWaitMs = elapsed;
    }
    this._releaseSlot(slotIdx);
  }

  async _withSlot(fn) {
    const startMs = this._now();
    this._stats.requests += 1;
    let slotIdx = this._tryPopFreeSlot();
    if (slotIdx < 0) {
      slotIdx = await this._waitForSlot();
      if (slotIdx < 0) {
        return -1;
      }
    }
    this._beginSlotStats();
    try {
      return await fn(this._clients[slotIdx], slotIdx);
    } finally {
      this._endSlotStats(startMs, slotIdx);
    }
  }

  async openAsync(relPath) {
    const startMs = this._now();
    this._stats.requests += 1;
    let slotIdx = this._tryPopFreeSlot();
    if (slotIdx < 0) {
      slotIdx = await this._waitForSlot();
      if (slotIdx < 0) {
        return -1;
      }
    }
    this._beginSlotStats();
    try {
      return await this._clients[slotIdx].openAsync(relPath);
    } finally {
      this._endSlotStats(startMs, slotIdx);
    }
  }

  async readAsync(handle, offset, dst, len) {
    const startMs = this._now();
    this._stats.requests += 1;
    let slotIdx = this._tryPopFreeSlot();
    if (slotIdx < 0) {
      slotIdx = await this._waitForSlot();
      if (slotIdx < 0) {
        return -1;
      }
    }
    this._beginSlotStats();
    try {
      return await this._clients[slotIdx].readAsync(handle, offset, dst, len);
    } finally {
      this._endSlotStats(startMs, slotIdx);
    }
  }

  async closeAsync(handle) {
    const startMs = this._now();
    this._stats.requests += 1;
    let slotIdx = this._tryPopFreeSlot();
    if (slotIdx < 0) {
      slotIdx = await this._waitForSlot();
      if (slotIdx < 0) {
        return false;
      }
    }
    this._beginSlotStats();
    try {
      return await this._clients[slotIdx].closeAsync(handle);
    } finally {
      this._endSlotStats(startMs, slotIdx);
    }
  }

  async statAsync(relPath) {
    const startMs = this._now();
    this._stats.requests += 1;
    let slotIdx = this._tryPopFreeSlot();
    if (slotIdx < 0) {
      slotIdx = await this._waitForSlot();
      if (slotIdx < 0) {
        return -1;
      }
    }
    this._beginSlotStats();
    try {
      return await this._clients[slotIdx].statAsync(relPath);
    } finally {
      this._endSlotStats(startMs, slotIdx);
    }
  }

  shutdown() {
    for (let i = 0; i < this._clients.length; i += 1) {
      if (typeof this._clients[i].shutdown === 'function') {
        this._clients[i].shutdown();
      }
    }
    this.destroy();
  }

  abort() {
    this.shutdown();
  }

  destroy() {
    this._destroyed = true;
    this._freeCount = 0;
    this._freeHead = 0;
    this._freeTail = 0;
    for (let i = this._waiterHead; i < this._waiters.length; i += 1) {
      const fn = this._waiters[i];
      this._waiters[i] = null;
      if (typeof fn === 'function') {
        fn(-1);
      }
    }
    this._waiters.length = 0;
    this._waiterHead = 0;
    for (let i = 0; i < this._clients.length; i += 1) {
      if (typeof this._clients[i].destroy === 'function') {
        this._clients[i].destroy();
      }
    }
  }

  readBatchAsync(requests) {
    if (!Array.isArray(requests)) {
      return Promise.reject(new TypeError('readBatchAsync requires an array of read descriptors'));
    }
    return Promise.all(
      requests.map((req) => {
        const handle = req.handle;
        const offset = req.offset;
        const reqLen = req.len !== undefined ? req.len : req.length;
        const dst =
          req.dst instanceof Uint8Array
            ? req.dst
            : new Uint8Array(toSafeNonNegNumber(reqLen, 'len'));
        const len = reqLen !== undefined ? reqLen : dst.byteLength;
        return this.readAsync(handle, offset, dst, len).then((bytesRead) => ({
          handle,
          offset,
          bytesRead,
          dst,
        }));
      }),
    );
  }

  getStats() {
    return {
      slotCount: this._clients.length,
      availableSlots: this._freeCount,
      requests: this._stats.requests,
      activePendingSlots: this._stats.activePendingSlots,
      peakPendingSlots: this._stats.peakPendingSlots,
      queuedAcquires: this._stats.queuedAcquires,
      avgWaitMs:
        this._stats.waitSamples > 0 ? this._stats.totalWaitMs / this._stats.waitSamples : 0,
      totalWaitMs: this._stats.totalWaitMs,
      maxWaitMs: this._stats.maxWaitMs,
    };
  }
}

const exportedApi = {
  HTTPFS_MAILBOX_VERSION,
  HTTPFS_HEADER_BYTES,
  HTTPFS_PAYLOAD_BYTES,
  HTTPFS_MAX_PAYLOAD_BYTES,
  HTTPFS_MAILBOX_BYTES,
  HTTPFS_DIRECTSTORAGE_CHUNK_BYTES,
  HTTPFS_READAHEAD_BASE_BYTES,
  HTTPFS_READAHEAD_MID_BYTES,
  HTTPFS_READAHEAD_MAX_BYTES,
  HTTPFS_DEFAULT_PIPELINE_SLOTS,
  HTTPFS_MAX_PIPELINE_SLOTS,
  HTTPFS_DEFAULT_CACHE_MAX_BYTES,
  HTTPFS_DEFAULT_CACHE_CHUNK_SIZE,
  HTTPFS_DEFAULT_READAHEAD_CHUNKS,
  HTTPFS_MAX_READAHEAD_CHUNKS,
  HttpfsStatus,
  HttpfsOp,
  HttpfsOffsets,
  normalizeRelPath,
  isVideoReadAheadPath,
  isCacheableImmutableUrl,
  resolveHttpfsUrl,
  computeReadAheadWindowSize,
  HttpfsLruChunkCache,
  initHttpfsMailbox,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
  HttpfsMailboxHost,
  HttpfsMailboxClient,
  HttpfsMailboxSyncPoolClient,
  HttpfsMailboxPoolHost,
  HttpfsMailboxPoolClient,
};

if (typeof globalThis !== 'undefined') {
  globalThis.PlayGta6HttpfsMailbox = exportedApi;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = exportedApi;
}
})();
