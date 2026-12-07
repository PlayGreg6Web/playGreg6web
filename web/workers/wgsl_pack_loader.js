// Binary WGPK (.wgsl.pack) parser and WebGPU GPUShaderModule cache.
// Pure ES module with zero external dependencies — runs in Web Workers and Node.js.
// Binary layout matches shaders/src/pack.rs and shaders/src/convert.rs byte-for-byte.
//
// Binary codec & streaming range/LRU internals are extracted into cohesive dual UMD modules:
// - web/workers/wgpk_binary_format.js (globalThis.PlayGta6WgpkBinaryFormat)
// - web/workers/wgpk_range_fetcher.js (globalThis.PlayGta6WgpkRangeFetcher)

import './wgpk_binary_format.js';
import './wgpk_fetch_stats.js';
import './wgpk_demand_coalescer.js';
import './wgpk_range_fetcher.js';
import { applyRtBvhPrelude } from './rt_bvh_prelude.js';

const binaryFormat =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpkBinaryFormat) ||
  (typeof self !== 'undefined' && self.PlayGta6WgpkBinaryFormat);
const rangeFetcher =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpkRangeFetcher) ||
  (typeof self !== 'undefined' && self.PlayGta6WgpkRangeFetcher);

if (!binaryFormat) {
  throw new Error('Failed to load PlayGta6WgpkBinaryFormat module');
}
if (!rangeFetcher) {
  throw new Error('Failed to load PlayGta6WgpkRangeFetcher module');
}

// Re-export binary format constants and codecs with exact === identity.
export const {
  WGPK_MAGIC,
  WGPK_MAGIC_BYTES,
  WGPK_VERSION,
  WGPK_VERSION_V1,
  WGPK_VERSION_V2,
  WGPK_HEADER_BYTES,
  WGPK_ENTRY_BYTES,
  WGPK_ENTRY_BYTES_V1,
  WGPK_ENTRY_BYTES_V2,
  wgpkEntryBytes,
  inspectWgpkV3,
  SHADER_INDEX_ABI_VERSION,
  WGSL_PACK_VARIANT,
  resolveWgslPackSelection,
  selectWgslPackUrl,
  SHADER_STAGE,
  STAGE_NAMES,
  fnv1a64,
  normalizeHash,
  formatHashHex,
  buildWgpkTocBuffer,
  buildWgslPackBuffer,
} = binaryFormat;

// Re-export range fetcher constants and range coalescer with exact === identity.
export const {
  DEFAULT_INITIAL_RANGE_BYTES,
  DEFAULT_MAX_FULL_FALLBACK_BYTES,
  DEFAULT_MAX_CACHED_WGSL_BYTES,
  DEFAULT_MAX_COMPILED_MODULES,
  DEFAULT_MAX_CONCURRENT_RANGE_FETCHES,
  DEFAULT_MAX_RANGE_FETCH_RETRIES,
  DEFAULT_RANGE_RETRY_DELAY_MS,
  DEFAULT_RANGE_FETCH_TIMEOUT_MS,
  DEFAULT_PREFETCH_MAX_GAP_BYTES,
  DEFAULT_PREFETCH_MAX_SPAN_BYTES,
  DEFAULT_MAX_COALESCE_GAP_BYTES,
  DEFAULT_MAX_COALESCE_SPAN_BYTES,
  coalesceEntryRanges,
} = rangeFetcher;

// Internal binary format helpers.
const {
  U64_MAX,
  pickNonEmptyPackUrl,
  sanitizeNonNegativeInt,
  normalizeHashIterable,
  resolveStageCode,
  createDynamicShaderEntry,
  formatDynamicLookupRecord,
  parseWgpkBufferPayload,
  parseWgpkIndexSlice,
  parseShaderIndexJson,
} = binaryFormat;

// Internal range fetcher, FIFO semaphore, and hot-LRU cache helpers.
const {
  normalizeHeaderString,
  resolveFetchAndOptions,
  resolveMaxCacheBytes,
  validateMaxCacheEntries,
  validateMaxCompiledModules,
  validateReleaseSourceAfterCompile,
  validateInitialRangeBytes,
  validateStreamThresholdBytes,
  validateMaxFullFallbackBytes,
  validateMaxRangeChunkBytes,
  DEFAULT_MAX_RANGE_CHUNK_BYTES,
  validateMaxConcurrentRangeFetches,
  validateMaxRangeFetchRetries,
  validateRangeRetryDelayMs,
  validateRangeFetchTimeoutMs,
  validateSleepFn,
  resolvePrefetchMaxGapBytes,
  resolvePrefetchMaxSpanBytes,
  acquireRangeFetchSlotOnPack,
  abortQueuedRangeFetchesOnPack,
  releaseRangeFetchSlotOnPack,
  promoteRangeFetchWaiterOnPack,
  withRangeFetchSlotOnPack,
  createAbortError,
  touchWgslCacheOnPack,
  evictOldestUnpinnedOnPack,
  enforceCacheLimitsOnPack,
  putWgslCacheOnPack,
  pinHashesOnPack,
  unpinHashesOnPack,
  clearWgslCacheOnPack,
  releaseWgslTextOnPack,
  releaseAllWgslTextOnPack,
  fetchRangeChunkBoundedOnPack,
  detectChunkStaleReasonOnPack,
  detectErrorStaleReasonOnPack,
  reloadStaleIndexOnPack,
  getWgslAsyncOnPack,
  prefetchHashesOnPack,
  computePackStats,
  loadIndexFromUrlImpl,
  loadFromUrlImpl,
} = rangeFetcher;

function injectSubgroupUniformityDiagnostic(code) {
  if (typeof code !== 'string') return code;
  const hdr = code.length > 2048 ? code.slice(0, 2048) : code;
  const sgPos = hdr.indexOf('enable subgroups;');
  if (sgPos >= 0 && hdr.indexOf('subgroup_uniformity') < 0) {
    const sgIdx = sgPos + 'enable subgroups;'.length;
    return code.slice(0, sgIdx) + '\ndiagnostic(off, subgroup_uniformity);' + code.slice(sgIdx);
  }
  return code;
}

function hasExplicitPrefetchGap(opts) {
  if (!opts || typeof opts !== 'object') return false;
  if (typeof opts.hasExplicitPrefetchGap === 'boolean') return opts.hasExplicitPrefetchGap;
  return opts.maxCoalesceGapBytes != null || opts.maxGapBytes != null || opts.prefetchMaxGapBytes != null;
}

function hasExplicitPrefetchSpan(opts) {
  if (!opts || typeof opts !== 'object') return false;
  if (typeof opts.hasExplicitPrefetchSpan === 'boolean') return opts.hasExplicitPrefetchSpan;
  return opts.maxCoalesceSpanBytes != null || opts.maxSpanBytes != null || opts.prefetchMaxSpanBytes != null;
}

/**
 * Parsed view over a single `.wgsl.pack` archive with optional live dynamic WGSL overlays.
 */
export class WgslPack {
  /**
   * @param {object} init
   */
  constructor({
    version,
    entryBytes,
    flags,
    byteLength,
    dataStart,
    payloadBytes,
    lazyDecode,
    entryList,
    byHash,
    byHex,
    stageCounts,
    getDecodedCount,
    mode = 'buffer',
    url = null,
    fetchImpl = null,
    fetchInit = undefined,
    maxCacheBytes = undefined,
    maxCachedWgslBytes = DEFAULT_MAX_CACHED_WGSL_BYTES,
    maxCacheEntries = null,
    maxConcurrentRangeFetches = DEFAULT_MAX_CONCURRENT_RANGE_FETCHES,
    maxRangeFetchRetries = DEFAULT_MAX_RANGE_FETCH_RETRIES,
    rangeRetryDelayMs = DEFAULT_RANGE_RETRY_DELAY_MS,
    rangeFetchTimeoutMs = DEFAULT_RANGE_FETCH_TIMEOUT_MS,
    sleepFn = null,
    maxCoalesceGapBytes = undefined,
    prefetchMaxGapBytes = undefined,
    maxCoalesceSpanBytes = undefined,
    prefetchMaxSpanBytes = undefined,
    hasExplicitPrefetchGap: explicitPrefetchGap = undefined,
    hasExplicitPrefetchSpan: explicitPrefetchSpan = undefined,
    initialRangeFetches = 0,
    initialRangeBytesFetched = 0,
    initialRangeFetchRetries = 0,
    initialRangeBytes = DEFAULT_INITIAL_RANGE_BYTES,
    maxFullFallbackBytes = DEFAULT_MAX_FULL_FALLBACK_BYTES,
    maxRangeChunkBytes = DEFAULT_MAX_RANGE_CHUNK_BYTES,
    etag = null,
    lastModified = null,
    totalSize = null,
    wgslCache = null,
    pinnedWgslCache = null,
    rangedDecodeCounter = null,
    bufferTextState = null,
  }) {
    this.version = version;
    this.entryBytes = entryBytes ?? wgpkEntryBytes(version) ?? WGPK_ENTRY_BYTES;
    this.flags = flags;
    this.byteLength = byteLength;
    this.dataStart = dataStart;
    this.payloadBytes = payloadBytes;
    this.lazyDecode = lazyDecode;
    this.mode = mode;
    this.url = url;
    this.etag = normalizeHeaderString(etag);
    this.lastModified = normalizeHeaderString(lastModified);
    this.totalSize =
      totalSize !== undefined &&
      totalSize !== null &&
      Number.isSafeInteger(totalSize) &&
      totalSize >= 0
        ? totalSize
        : mode === 'buffer'
          ? byteLength
          : null;
    this.entries = byHash;
    this._byHex = byHex;
    this._entryList = entryList;
    this._stageCounts = stageCounts;
    this._getDecodedCount = getDecodedCount;
    this._dynamicEntries = new Map();
    this._dynamicHits = 0;

    // Ranged streaming state (bounded LRU cache with hot-hash pinning, FIFO concurrency
    // semaphore, transient retry, coalesced range prefetch, stale-index reload guard,
    // and concurrent in-flight deduplication).
    this._fetch = fetchImpl;
    this._fetchInit = fetchInit;
    this._initialRangeBytes =
      mode === 'ranged' ? validateInitialRangeBytes(initialRangeBytes) : null;
    this._maxFullFallbackBytes =
      mode === 'ranged' ? validateMaxFullFallbackBytes(maxFullFallbackBytes) : null;
    this._maxRangeChunkBytes =
      mode === 'ranged' ? validateMaxRangeChunkBytes(maxRangeChunkBytes) : null;
    this._destroyed = false;
    this._abortController =
      mode === 'ranged' && typeof AbortController === 'function' ? new AbortController() : null;
    this._maxCachedWgslBytes =
      mode === 'ranged'
        ? resolveMaxCacheBytes({ maxCacheBytes, maxCachedWgslBytes })
        : null;
    this._maxCacheEntries =
      mode === 'ranged' ? validateMaxCacheEntries(maxCacheEntries, null) : null;
    this._maxConcurrentRangeFetches =
      mode === 'ranged' ? validateMaxConcurrentRangeFetches(maxConcurrentRangeFetches) : null;
    this._maxRangeFetchRetries =
      mode === 'ranged' ? validateMaxRangeFetchRetries(maxRangeFetchRetries) : null;
    this._rangeRetryDelayMs =
      mode === 'ranged' ? validateRangeRetryDelayMs(rangeRetryDelayMs) : null;
    this._rangeFetchTimeoutMs =
      mode === 'ranged' ? validateRangeFetchTimeoutMs(rangeFetchTimeoutMs) : null;
    this._sleepFn = mode === 'ranged' ? validateSleepFn(sleepFn) : null;
    this._prefetchMaxGapBytes =
      mode === 'ranged'
        ? resolvePrefetchMaxGapBytes({ maxCoalesceGapBytes, prefetchMaxGapBytes })
        : null;
    this._prefetchMaxSpanBytes =
      mode === 'ranged'
        ? resolvePrefetchMaxSpanBytes({ maxCoalesceSpanBytes, prefetchMaxSpanBytes })
        : null;
    this._hasExplicitPrefetchGap =
      mode === 'ranged'
        ? typeof explicitPrefetchGap === 'boolean'
          ? explicitPrefetchGap
          : maxCoalesceGapBytes != null || prefetchMaxGapBytes != null
        : false;
    this._hasExplicitPrefetchSpan =
      mode === 'ranged'
        ? typeof explicitPrefetchSpan === 'boolean'
          ? explicitPrefetchSpan
          : maxCoalesceSpanBytes != null || prefetchMaxSpanBytes != null
        : false;
    this._pinnedHashes = new Set();
    this._pinnedWgslCache = pinnedWgslCache || new Map();
    this._pinnedWgslBytes = 0;
    this._wgslCache = wgslCache || new Map();
    this._evictableWgslBytes = 0;
    this._cachedWgslBytes = 0;
    this._mruKey = undefined;
    this._inFlightFetches = new Map();
    this._rangeFetchWaiters = [];
    this._activeRangeFetches = 0;
    this._peakConcurrentRangeFetches = 0;
    this._rangeFetches = sanitizeNonNegativeInt(initialRangeFetches, 0);
    this._rangeBytesFetched = sanitizeNonNegativeInt(initialRangeBytesFetched, 0);
    this._rangeFetchRetries = sanitizeNonNegativeInt(initialRangeFetchRetries, 0);
    this._staleIndexReloads = 0;
    this._indexGeneration = 0;
    this._indexReloadPromise = null;
    this._onIndexReloaded = null;
    this._cacheHits = 0;
    this._cacheMisses = 0;
    this._lruHits = 0;
    this._lruMisses = 0;
    this._wgslCacheEvictions = 0;
    this._prefetchBatches = 0;
    this._prefetchShaders = 0;
    this._coalescedRangeFetches = 0;
    this._coalescedEntriesFetched = 0;
    this._httpRequestsSavedByCoalescing = 0;
    this._coalescedGapBytes = 0;
    this._inFlightCoalesced = 0;
    this._rangedDecodeCounter = rangedDecodeCounter;
    // Post-compile WGSL text eviction state & telemetry (#2162, #1077).
    this._bufferTextState = bufferTextState || null;
    this._wgslTextBytesReleased = 0;
    this._wgslTextReleases = 0;
    this._wgslTextLazyRedecodes = 0;
    if (this._bufferTextState) {
      this._bufferTextState.onMutate = () => {
        this._statsVersion += 1;
      };
    }
    // W363: Monotonic mutation version + cached stats snapshot for O(1) steady-state stats().
    this._statsVersion = 0;
    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._cachedStatsDecodedCount = -1;
  }

  static loadFromBuffer(buffer, options = {}) {
    return parseWgslPack(buffer, options);
  }

  static loadIndexFromUrl(url, fetchImplOrOptions, maybeOptions) {
    return loadIndexFromUrl(url, fetchImplOrOptions, maybeOptions);
  }

  static loadFromUrl(url, fetchImplOrOptions, maybeOptions) {
    return loadFromUrl(url, fetchImplOrOptions, maybeOptions);
  }

  /** Number of distinct resolvable shader entries (static + non-overriding dynamic). */
  get size() {
    if (this._dynamicEntries.size === 0) {
      return this._entryList.length;
    }
    let extraDynamic = 0;
    for (const key of this._dynamicEntries.keys()) {
      if (!this.entries.has(key)) {
        extraDynamic += 1;
      }
    }
    return this._entryList.length + extraDynamic;
  }

  registerDynamicShader(hash, stage, wgslSource, meta) {
    const key = this._resolveHashKey(hash);
    const hasStatic = this.entries.has(key);
    const prevDynamic = this._dynamicEntries.get(key);
    const entry = createDynamicShaderEntry(hash, stage, wgslSource, meta, prevDynamic);

    if (hasStatic && !entry.override) {
      throw new Error(
        `Shader ${entry.hashHex} already exists in static WGSL pack; pass { override: true } to supersede it`
      );
    }

    this._dynamicEntries.set(key, entry);
    this._statsVersion += 1;
    return formatDynamicLookupRecord(entry, hasStatic);
  }

  hasDynamicShader(hash, stage) {
    const key = this._resolveHashKey(hash);
    const entry = this._dynamicEntries.get(key);
    if (!entry) {
      return false;
    }
    if (stage !== undefined && stage !== null) {
      return entry.stageCode === resolveStageCode(stage);
    }
    return true;
  }

  unregisterDynamicShader(hash) {
    const key = this._resolveHashKey(hash);
    const removed = this._dynamicEntries.delete(key);
    if (removed) {
      this._statsVersion += 1;
    }
    return removed;
  }

  clearDynamicShaders() {
    const count = this._dynamicEntries.size;
    if (count > 0) {
      this._dynamicEntries.clear();
      this._statsVersion += 1;
    }
    return count;
  }

  lookup(hash, stage) {
    const expectedStage =
      stage !== undefined && stage !== null ? resolveStageCode(stage) : null;

    let staticEntry;
    if (this._dynamicEntries.size > 0) {
      const key = this._resolveHashKey(hash);
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        if (expectedStage !== null && dynamicEntry.stageCode !== expectedStage) {
          return undefined;
        }
        this._dynamicHits += 1;
        this._statsVersion += 1;
        return formatDynamicLookupRecord(dynamicEntry, this.entries.has(key));
      }
      staticEntry = this.entries.get(key);
    } else if (typeof hash === 'string') {
      staticEntry = this._byHex.get(hash);
      if (staticEntry === undefined) {
        staticEntry = this.entries.get(normalizeHash(hash));
      }
    } else {
      staticEntry = this.entries.get(this._resolveHashKey(hash));
    }

    if (!staticEntry) {
      return undefined;
    }
    if (expectedStage !== null && staticEntry.stageCode !== expectedStage) {
      return undefined;
    }
    return {
      hash: staticEntry.hash,
      hashHex: staticEntry.hashHex,
      stage: staticEntry.stage,
      stageCode: staticEntry.stageCode,
      wgsl: staticEntry.wgsl,
      length: staticEntry.length,
      offset: staticEntry.offset,
      dynamic: false,
      overridesStatic: false,
      packName: null,
      source: 'pack',
      label: null,
      entryPoint: null,
      tags: [],
      revision: 0,
      registeredAt: null,
    };
  }

  get(hash, stage) {
    return this.lookup(hash, stage);
  }

  getByHash(hash) {
    if (this._dynamicEntries.size > 0) {
      const key = this._resolveHashKey(hash);
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        this._dynamicHits += 1;
        this._statsVersion += 1;
        return formatDynamicLookupRecord(dynamicEntry, this.entries.has(key));
      }
      return this.entries.get(key);
    }
    if (typeof hash === 'string') {
      const fast = this._byHex.get(hash);
      if (fast !== undefined) {
        return fast;
      }
    }
    const key = this._resolveHashKey(hash);
    return this.entries.get(key);
  }

  getEntry(hash) {
    return this.getByHash(hash);
  }

  hasCachedWgslText(hash) {
    const key = this._resolveHashKey(hash);
    if (this._dynamicEntries.has(key)) {
      return true;
    }
    if (this.mode === 'ranged') {
      return this._pinnedWgslCache.has(key) || this._wgslCache.has(key);
    }
    if (this._bufferTextState) {
      return this._bufferTextState.isCached(key);
    }
    return false;
  }

  releaseWgslText(hash, options = {}) {
    return releaseWgslTextOnPack(this, hash, options);
  }

  releaseAllWgslText(options = {}) {
    return releaseAllWgslTextOnPack(this, options);
  }

  getSource(hash) {
    const entry = this.getByHash(hash);
    return entry ? entry.wgsl : undefined;
  }

  getWgsl(hash) {
    return this.getSource(hash);
  }

  _resolveHashKey(hash) {
    if (typeof hash === 'bigint') {
      if (hash < 0n || hash > U64_MAX) {
        throw new RangeError(`Shader hash out of u64 range: ${hash.toString()}`);
      }
      return hash;
    }
    if (typeof hash === 'string') {
      const fast = this._byHex.get(hash);
      if (fast !== undefined) {
        return fast.hash;
      }
    }
    return normalizeHash(hash);
  }

  _touchWgslCache(key) {
    return touchWgslCacheOnPack(this, key);
  }

  _evictOldestUnpinned() {
    return evictOldestUnpinnedOnPack(this);
  }

  _enforceCacheLimits(extraBytes = 0, extraEntries = 0) {
    return enforceCacheLimitsOnPack(this, extraBytes, extraEntries);
  }

  _putWgslCache(key, wgsl, byteLength) {
    return putWgslCacheOnPack(this, key, wgsl, byteLength);
  }

  pinHashes(hashes) {
    return pinHashesOnPack(this, hashes);
  }

  unpinHashes(hashes) {
    return unpinHashesOnPack(this, hashes);
  }

  isPinned(hash) {
    return this._pinnedHashes.has(this._resolveHashKey(hash));
  }

  getPinnedHashes() {
    return Array.from(this._pinnedHashes);
  }

  clearWgslCache(options = {}) {
    return clearWgslCacheOnPack(this, options);
  }

  _acquireRangeFetchSlot(priority = false, signal = null, ahead = false) {
    return acquireRangeFetchSlotOnPack(this, priority, signal, ahead);
  }

  _releaseRangeFetchSlot() {
    return releaseRangeFetchSlotOnPack(this);
  }

  _withRangeFetchSlot(fn, opts = null) {
    return withRangeFetchSlotOnPack(this, fn, opts);
  }

  _fetchRangeChunkBounded(fetcher, start, end, opts = null) {
    return fetchRangeChunkBoundedOnPack(this, fetcher, start, end, opts);
  }

  _detectChunkStaleReason(chunk) {
    return detectChunkStaleReasonOnPack(this, chunk);
  }

  _detectErrorStaleReason(err) {
    return detectErrorStaleReasonOnPack(this, err);
  }

  _reloadStaleIndex(fetcher, observedGeneration) {
    return reloadStaleIndexOnPack(this, fetcher, observedGeneration);
  }

  getWgslAsync(hash, opts) {
    return getWgslAsyncOnPack(this, hash, opts);
  }

  promotePendingFetch(hash) {
    return promoteRangeFetchWaiterOnPack(this, hash);
  }

  prefetchHashes(hashes, options = {}) {
    return prefetchHashesOnPack(this, hashes, options);
  }

  has(hash) {
    if (this._dynamicEntries.size > 0) {
      const key = this._resolveHashKey(hash);
      if (this._dynamicEntries.has(key)) {
        return true;
      }
      return this.entries.has(key);
    }
    if (typeof hash === 'string') {
      if (this._byHex.has(hash)) {
        return true;
      }
    }
    const key = this._resolveHashKey(hash);
    return this.entries.has(key);
  }

  reset(options = {}) {
    const keepPinned = Boolean(options && options.keepPinned === true);
    const resetErr =
      options && options.reason instanceof Error
        ? options.reason
        : createAbortError(options && options.reason !== undefined ? { reason: options.reason } : null);
    this._resetGeneration = (this._resetGeneration || 0) + 1;
    this._resetReason = resetErr;
    if (this._abortController && typeof this._abortController.abort === 'function') {
      try {
        this._abortController.abort(resetErr);
      } catch (_) {
        // Best-effort abort of in-flight range fetches and retry timers.
      }
      this._abortController =
        !this._destroyed && this.mode === 'ranged' && typeof AbortController === 'function'
          ? new AbortController()
          : null;
    }
    abortQueuedRangeFetchesOnPack(this, resetErr);
    this._activeRangeFetches = 0;
    this._consecutiveAheadFetches = 0;
    this.clearWgslCache({ keepPinned });
    this._dynamicEntries.clear();
    this._inFlightFetches.clear();
    this._indexReloadPromise = null;
    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._cachedStatsDecodedCount = -1;
    if (!keepPinned) {
      this._pinnedHashes.clear();
    }
    this._statsVersion += 1;
  }

  destroy(options = {}) {
    const alreadyDestroyed = this._destroyed;
    this._destroyed = true;
    this._onIndexReloaded = null;
    if (!alreadyDestroyed) {
      this.reset(options);
    }
    if (this._bufferTextState) {
      if (typeof this._bufferTextState.dispose === 'function') {
        this._bufferTextState.dispose();
      } else {
        this.releaseAllWgslText({ includePinned: true });
      }
      this._bufferTextState = null;
    }
    if (this.entries && typeof this.entries.clear === 'function') {
      this.entries.clear();
    }
    if (this._byHex && typeof this._byHex.clear === 'function') {
      this._byHex.clear();
    }
    if (Array.isArray(this._entryList)) {
      this._entryList.length = 0;
    }
    this._fetch = null;
    this._fetchInit = undefined;
    if (!alreadyDestroyed) {
      this._statsVersion += 1;
    }
  }

  listEntries() {
    return this._entryList.slice();
  }

  listDynamicShaders(options = {}) {
    const expectedStage =
      options && options.stage !== undefined && options.stage !== null
        ? resolveStageCode(options.stage)
        : null;
    const includeSource = Boolean(options && options.includeSource);

    const results = [];
    for (const entry of this._dynamicEntries.values()) {
      if (expectedStage !== null && entry.stageCode !== expectedStage) {
        continue;
      }
      const item = {
        hash: entry.hash,
        hashHex: entry.hashHex,
        stage: entry.stage,
        stageCode: entry.stageCode,
        length: entry.length,
        dynamic: true,
        overridesStatic: this.entries.has(entry.hash),
        source: entry.source,
        label: entry.label,
        entryPoint: entry.entryPoint,
        tags: entry.tags.slice(),
        revision: entry.revision,
        registeredAt: entry.registeredAt,
      };
      if (includeSource) {
        item.wgsl = entry.wgsl;
      }
      results.push(item);
    }
    return results;
  }

  stats() {
    return computePackStats(this);
  }

  getStats() {
    return this.stats();
  }
}

/**
 * Parse and validate a binary `.wgsl.pack` (`WGPK`) buffer.
 *
 * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
 * @param {{ lazyDecode?: boolean }} [options]
 * @returns {WgslPack}
 */
export function parseWgslPack(buffer, options = {}) {
  return new WgslPack(parseWgpkBufferPayload(buffer, options));
}

/**
 * Parse only the WGPK header + entry table into a ranged-mode `WgslPack` without
 * holding payload bytes in memory. Payloads are fetched on demand via `getWgslAsync(hash)`.
 *
 * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} indexBuffer
 * @param {object} [options]
 * @returns {WgslPack}
 */
export function parseWgslPackIndex(indexBuffer, options = {}) {
  const {
    header,
    stageCounts,
    totalPayloadBytes,
    maxEnd,
    totalBytes,
    wgslCache,
    pinnedWgslCache,
    rangedDecodeCounter,
    byHash,
    byHex,
    entryList,
  } = parseWgpkIndexSlice(indexBuffer, options);

  const maxCachedWgslBytes = resolveMaxCacheBytes(options);
  const maxCacheEntries = validateMaxCacheEntries(
    options ? options.maxCacheEntries : undefined,
    null
  );
  const maxConcurrentRangeFetches = validateMaxConcurrentRangeFetches(
    options ? options.maxConcurrentRangeFetches : undefined
  );
  const maxRangeFetchRetries = validateMaxRangeFetchRetries(
    options ? options.maxRangeFetchRetries : undefined
  );
  const rangeRetryDelayMs = validateRangeRetryDelayMs(
    options ? options.rangeRetryDelayMs : undefined
  );
  const rangeFetchTimeoutMs = validateRangeFetchTimeoutMs(
    options ? options.rangeFetchTimeoutMs : undefined
  );
  const sleepFn = validateSleepFn(options ? options.sleepFn : undefined);
  const prefetchMaxGapBytes = resolvePrefetchMaxGapBytes(options);
  const prefetchMaxSpanBytes = resolvePrefetchMaxSpanBytes(options);
  const initialRangeBytes = validateInitialRangeBytes(
    options ? options.initialRangeBytes : undefined
  );
  const maxFullFallbackBytes = validateMaxFullFallbackBytes(
    options ? options.maxFullFallbackBytes : undefined
  );
  const maxRangeChunkBytes = validateMaxRangeChunkBytes(
    options ? options.maxRangeChunkBytes : undefined
  );
  const initialRangeFetches = sanitizeNonNegativeInt(
    options ? options.initialRangeFetches : 0,
    0
  );
  const initialRangeBytesFetched = sanitizeNonNegativeInt(
    options ? options.initialRangeBytesFetched : 0,
    0
  );
  const initialRangeFetchRetries = sanitizeNonNegativeInt(
    options ? options.initialRangeFetchRetries : 0,
    0
  );
  const etag = normalizeHeaderString(options ? options.etag : null);
  const lastModified = normalizeHeaderString(options ? options.lastModified : null);

  return new WgslPack({
    version: header.version,
    entryBytes: header.entryBytes,
    flags: header.flags,
    byteLength: totalBytes !== null ? totalBytes : Math.max(header.dataStart, maxEnd),
    dataStart: header.dataStart,
    payloadBytes: totalPayloadBytes,
    lazyDecode: true,
    entryList,
    byHash,
    byHex,
    stageCounts,
    getDecodedCount: () => rangedDecodeCounter.count,
    mode: 'ranged',
    url: options && options.url ? String(options.url) : null,
    fetchImpl: options && typeof options.fetch === 'function' ? options.fetch : null,
    fetchInit: options ? options.fetchInit : undefined,
    maxCachedWgslBytes,
    maxCacheEntries,
    maxConcurrentRangeFetches,
    maxRangeFetchRetries,
    rangeRetryDelayMs,
    rangeFetchTimeoutMs,
    sleepFn,
    prefetchMaxGapBytes,
    prefetchMaxSpanBytes,
    hasExplicitPrefetchGap: hasExplicitPrefetchGap(options),
    hasExplicitPrefetchSpan: hasExplicitPrefetchSpan(options),
    initialRangeBytes,
    maxFullFallbackBytes,
    maxRangeChunkBytes,
    initialRangeFetches,
    initialRangeBytesFetched,
    initialRangeFetchRetries,
    etag,
    lastModified,
    totalSize: totalBytes,
    wgslCache,
    pinnedWgslCache,
    rangedDecodeCounter,
  });
}

const PACK_LOAD_CALLBACKS = Object.freeze({
  parseBufferPack: parseWgslPack,
  parseIndexPack: parseWgslPackIndex,
});

/**
 * Fetch only the WGPK header + entry table from a URL using HTTP `206 Range` requests.
 * Falls back seamlessly to full in-memory buffer mode if the server responds `200 OK`.
 */
export async function loadIndexFromUrl(url, fetchImplOrOptions, maybeOptions) {
  return loadIndexFromUrlImpl(url, fetchImplOrOptions, maybeOptions, PACK_LOAD_CALLBACKS);
}

/**
 * Fetch a `.wgsl.pack` from a URL into a `WgslPack`.
 * When `options.streamThresholdBytes > 0`, probes the remote pack size and automatically
 * switches to ranged index-only mode if `totalSize > options.streamThresholdBytes`.
 */
export async function loadFromUrl(url, fetchImplOrOptions, maybeOptions) {
  return loadFromUrlImpl(url, fetchImplOrOptions, maybeOptions, PACK_LOAD_CALLBACKS);
}

/**
 * Alias for `parseWgslPack(buffer, options)`.
 *
 * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
 * @param {{ lazyDecode?: boolean }} [options]
 * @returns {WgslPack}
 */
export function loadFromBuffer(buffer, options = {}) {
  return parseWgslPack(buffer, options);
}

/**
 * Multi-pack WGSL loader and compiled WebGPU `GPUShaderModule` cache.
 */
export class WgslPackCache {
  /**
   * @param {{
   *   lazyDecode?: boolean,
   *   labelPrefix?: string,
   *   prewarmConcurrency?: number,
   *   fetch?: typeof fetch,
   * }} [options]
   */
  constructor(options = {}) {
    this._lazyDecode = options.lazyDecode !== undefined ? Boolean(options.lazyDecode) : true;
    this._labelPrefix = options.labelPrefix !== undefined ? String(options.labelPrefix) : 'wgpk';
    this._prewarmConcurrency =
      options.prewarmConcurrency !== undefined ? options.prewarmConcurrency : 8;
    if (!Number.isInteger(this._prewarmConcurrency) || this._prewarmConcurrency < 1) {
      throw new RangeError('prewarmConcurrency must be a positive integer');
    }
    this._fetch = typeof options.fetch === 'function' ? options.fetch : null;
    this._maxCachedWgslBytes = resolveMaxCacheBytes(options);
    this._maxCacheEntries = validateMaxCacheEntries(options.maxCacheEntries, null);
    this._initialRangeBytes = validateInitialRangeBytes(options.initialRangeBytes);
    this._maxFullFallbackBytes = validateMaxFullFallbackBytes(options.maxFullFallbackBytes);
    this._maxRangeChunkBytes = validateMaxRangeChunkBytes(options.maxRangeChunkBytes);
    this._streamThresholdBytes = validateStreamThresholdBytes(options.streamThresholdBytes, 0);
    this._maxConcurrentRangeFetches = validateMaxConcurrentRangeFetches(
      options.maxConcurrentRangeFetches
    );
    this._maxRangeFetchRetries = validateMaxRangeFetchRetries(options.maxRangeFetchRetries);
    this._rangeRetryDelayMs = validateRangeRetryDelayMs(options.rangeRetryDelayMs);
    this._rangeFetchTimeoutMs = validateRangeFetchTimeoutMs(options.rangeFetchTimeoutMs);
    this._sleepFn = validateSleepFn(options.sleepFn);
    this._prefetchMaxGapBytes = resolvePrefetchMaxGapBytes(options);
    this._prefetchMaxSpanBytes = resolvePrefetchMaxSpanBytes(options);
    this._hasExplicitPrefetchGap = hasExplicitPrefetchGap(options);
    this._hasExplicitPrefetchSpan = hasExplicitPrefetchSpan(options);
    this._releaseSourceAfterCompile = validateReleaseSourceAfterCompile(
      options.releaseSourceAfterCompile,
      'auto'
    );
    this._maxCompiledModules = validateMaxCompiledModules(
      options.maxCompiledModules !== undefined
        ? options.maxCompiledModules
        : options.maxCachedModules,
      DEFAULT_MAX_COMPILED_MODULES
    );
    this._hasSubgroups = options.hasSubgroups === true;
    this._preferSubgroups = options.preferSubgroups !== false;
    this._subgroupsPackUrl = pickNonEmptyPackUrl(
      options.subgroupsPackUrl,
      options.wgslSubgroupsPackUrl,
      options.subgroupsShaderPackUrl
    );
    this._activePackMode = WGSL_PACK_VARIANT.WORKGROUP_LDS;
    this._subgroupsPackFallbackCount = 0;

    this._packs = new Map();
    this._shaderEntries = new Map();
    this._shaderEntriesByHex = new Map();
    this._dynamicEntries = new Map();
    this._deviceModules = new Map();
    this._deviceMruKeys = new WeakMap();
    this._deviceGenerations = new WeakMap();
    this._indexMeta = new Map();
    this._pinnedHashes = new Set();
    this._shaderIndexAbiVersion = null;
    this._shaderIndexPackPath = null;
    this._nextPackId = 0;
    this._generation = 0;
    this._clearGeneration = 0;

    this._stats = {
      hits: 0,
      misses: 0,
      compiles: 0,
      evictions: 0,
      moduleLruEvictions: 0,
      dynamicHits: 0,
    };
    // W363: Monotonic mutation versions + cached stats / entry-stage counts for O(1) steady-state getStats().
    this._statsVersion = 0;
    this._entriesVersion = 0;
    this._cachedEntryCounts = null;
    this._cachedEntryCountsVersion = -1;
    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._cachedPackStamps = null;
  }

  _resolveHashKey(hash) {
    if (typeof hash === 'bigint') {
      if (hash < 0n || hash > U64_MAX) {
        throw new RangeError(`Shader hash out of u64 range: ${hash.toString()}`);
      }
      return hash;
    }
    if (typeof hash === 'string') {
      const fast = this._shaderEntriesByHex.get(hash);
      if (fast !== undefined) {
        return fast;
      }
    }
    return normalizeHash(hash);
  }

  _syncReloadedPack(pack, name) {
    if (this._packs.get(name) !== pack) {
      return;
    }
    for (const [hash, record] of this._shaderEntries.entries()) {
      if (record.packName === name) {
        this._shaderEntries.delete(hash);
        if (!this._dynamicEntries.has(hash)) {
          if (record.entry && typeof record.entry.hashHex === 'string') {
            this._shaderEntriesByHex.delete(record.entry.hashHex);
          }
          this._evictModuleOnly(hash);
        }
      }
    }
    const toPinOnPack = [];
    const entries = Array.isArray(pack._entryList) ? pack._entryList : pack.listEntries();
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (this._shaderEntries.has(entry.hash) && !this._dynamicEntries.has(entry.hash)) {
        this._evictModuleOnly(entry.hash);
      }
      this._shaderEntries.set(entry.hash, { entry, pack, packName: name });
      if (typeof entry.hashHex === 'string') {
        this._shaderEntriesByHex.set(entry.hashHex, entry.hash);
      }
      if (this._pinnedHashes.has(entry.hash)) {
        toPinOnPack.push(entry.hash);
      }
    }
    if (toPinOnPack.length > 0 && typeof pack.pinHashes === 'function') {
      pack.pinHashes(toPinOnPack);
    }
    this._cachedPackStamps = null;
    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._entriesVersion += 1;
    this._statsVersion += 1;
  }

  _registerPack(pack, packName) {
    const name =
      typeof packName === 'string' && packName.length > 0
        ? packName
        : `pack-${this._nextPackId++}`;

    // If replacing an existing pack with the same name, detach its old entries first.
    const previousPack = this._packs.get(name);
    if (previousPack) {
      this._cachedPackStamps = null;
      this._cachedStats = null;
      this._cachedStatsVersion = -1;
      previousPack._onIndexReloaded = null;
      for (const [hash, record] of this._shaderEntries.entries()) {
        if (record.packName === name) {
          this._shaderEntries.delete(hash);
          if (!this._dynamicEntries.has(hash)) {
            if (record.entry && typeof record.entry.hashHex === 'string') {
              this._shaderEntriesByHex.delete(record.entry.hashHex);
            }
            this._evictModuleOnly(hash);
          }
        }
      }
    }

    this._packs.set(name, pack);
    pack._onIndexReloaded = () => this._syncReloadedPack(pack, name);
    const toPinOnPack = [];
    const entries = Array.isArray(pack._entryList) ? pack._entryList : pack.listEntries();
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (this._shaderEntries.has(entry.hash) && !this._dynamicEntries.has(entry.hash)) {
        this._evictModuleOnly(entry.hash);
      }
      this._shaderEntries.set(entry.hash, { entry, pack, packName: name });
      if (typeof entry.hashHex === 'string') {
        this._shaderEntriesByHex.set(entry.hashHex, entry.hash);
      }
      if (this._pinnedHashes.has(entry.hash)) {
        toPinOnPack.push(entry.hash);
      }
    }
    if (toPinOnPack.length > 0 && typeof pack.pinHashes === 'function') {
      pack.pinHashes(toPinOnPack);
    }

    this._entriesVersion += 1;
    this._statsVersion += 1;
    return pack;
  }

  /**
   * Parse and register a `.wgsl.pack` binary buffer.
   * If a pack with the same `packName` is already loaded, its entries are replaced.
   * Active dynamic shader overrides are preserved across static pack loads.
   *
   * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
   * @param {string} [packName]
   * @param {{ lazyDecode?: boolean }} [options]
   * @returns {WgslPack}
   */
  loadPackBuffer(buffer, packName, options = {}) {
    const lazyDecode =
      options && options.lazyDecode !== undefined ? Boolean(options.lazyDecode) : this._lazyDecode;
    const pack = parseWgslPack(buffer, { lazyDecode });
    return this._registerPack(pack, packName);
  }

  /**
   * Alias for `loadPackBuffer` accepting either `(buffer, packName, options)` or `(buffer, options)`.
   *
   * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
   * @param {string | { packName?: string, lazyDecode?: boolean }} [packNameOrOptions]
   * @param {{ lazyDecode?: boolean }} [maybeOptions]
   * @returns {WgslPack}
   */
  loadFromBuffer(buffer, packNameOrOptions, maybeOptions) {
    if (packNameOrOptions && typeof packNameOrOptions === 'object') {
      return this.loadPackBuffer(buffer, packNameOrOptions.packName, packNameOrOptions);
    }
    return this.loadPackBuffer(buffer, packNameOrOptions, maybeOptions);
  }

  /**
   * Update hardware `subgroups` capability and optional subgroups pack preference on the cache.
   *
   * @param {boolean} hasSubgroups
   * @param {{ preferSubgroups?: boolean, subgroupsPackUrl?: string | null, wgslSubgroupsPackUrl?: string | null }} [opts]
   */
  setSubgroupsSupport(hasSubgroups, opts = {}) {
    this._hasSubgroups = hasSubgroups === true;
    if (opts && typeof opts === 'object') {
      if (opts.preferSubgroups !== undefined) {
        this._preferSubgroups = opts.preferSubgroups !== false;
      }
      if (
        opts.subgroupsPackUrl !== undefined ||
        opts.wgslSubgroupsPackUrl !== undefined ||
        opts.subgroupsShaderPackUrl !== undefined
      ) {
        this._subgroupsPackUrl = pickNonEmptyPackUrl(
          opts.subgroupsPackUrl,
          opts.wgslSubgroupsPackUrl,
          opts.subgroupsShaderPackUrl
        );
      }
    }
    this._statsVersion += 1;
  }

  get hasSubgroups() {
    return this._hasSubgroups;
  }

  get activePackVariant() {
    return this._activePackMode;
  }

  /**
   * Select a pack URL using this cache's `hasSubgroups` / `preferSubgroups` / `subgroupsPackUrl`
   * defaults combined with any per-call overrides.
   */
  selectPackUrl(defaultPackUrl, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    return selectWgslPackUrl({
      defaultPackUrl,
      subgroupsPackUrl: pickNonEmptyPackUrl(
        opts.subgroupsPackUrl,
        opts.wgslSubgroupsPackUrl,
        opts.subgroupsShaderPackUrl,
        this._subgroupsPackUrl
      ),
      hasSubgroups:
        opts.hasSubgroups !== undefined ? opts.hasSubgroups === true : this._hasSubgroups,
      preferSubgroups:
        opts.preferSubgroups !== undefined ? opts.preferSubgroups !== false : this._preferSubgroups,
    });
  }

  async _loadIndexSingleUrl(url, fetcher, options) {
    const pack = await loadIndexFromUrl(url, fetcher, {
      fetchInit: options.fetchInit,
      initialRangeBytes: options.initialRangeBytes ?? this._initialRangeBytes,
      maxFullFallbackBytes: options.maxFullFallbackBytes ?? this._maxFullFallbackBytes,
      maxRangeChunkBytes: options.maxRangeChunkBytes ?? this._maxRangeChunkBytes,
      requirePartialContent: options.requirePartialContent,
      maxCachedWgslBytes: resolveMaxCacheBytes(options, this._maxCachedWgslBytes),
      maxCacheEntries:
        options.maxCacheEntries !== undefined
          ? validateMaxCacheEntries(options.maxCacheEntries, null)
          : this._maxCacheEntries,
      maxConcurrentRangeFetches:
        options.maxConcurrentRangeFetches ?? this._maxConcurrentRangeFetches,
      maxRangeFetchRetries: options.maxRangeFetchRetries ?? this._maxRangeFetchRetries,
      rangeRetryDelayMs: options.rangeRetryDelayMs ?? this._rangeRetryDelayMs,
      rangeFetchTimeoutMs: options.rangeFetchTimeoutMs ?? this._rangeFetchTimeoutMs,
      sleepFn: options.sleepFn ?? this._sleepFn,
      prefetchMaxGapBytes: resolvePrefetchMaxGapBytes(options, this._prefetchMaxGapBytes),
      prefetchMaxSpanBytes: resolvePrefetchMaxSpanBytes(options, this._prefetchMaxSpanBytes),
      hasExplicitPrefetchGap: hasExplicitPrefetchGap(options) || this._hasExplicitPrefetchGap,
      hasExplicitPrefetchSpan: hasExplicitPrefetchSpan(options) || this._hasExplicitPrefetchSpan,
      lazyDecode: options.lazyDecode !== undefined ? options.lazyDecode : this._lazyDecode,
    });
    const name = options.packName ?? url;
    return this._registerPack(pack, name);
  }

  /**
   * Fetch only the WGPK header + entry table from a URL via HTTP `206 Range` and register
   * the resulting ranged pack (or buffer fallback on `200 OK`).
   *
   * @param {string} url
   * @param {typeof fetch | {
   *   packName?: string,
   *   fetch?: typeof fetch,
   *   fetchInit?: RequestInit,
   *   initialRangeBytes?: number,
   *   maxCachedWgslBytes?: number,
   *   lazyDecode?: boolean,
   *   subgroupsPackUrl?: string | null,
   *   wgslSubgroupsPackUrl?: string | null,
   *   hasSubgroups?: boolean,
   *   preferSubgroups?: boolean,
   * }} [fetchImplOrOptions]
   * @param {object} [maybeOptions]
   * @returns {Promise<WgslPack>}
   */
  async loadIndexFromUrl(url, fetchImplOrOptions, maybeOptions) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new TypeError('url must be a non-empty string');
    }
    const { fetcher, options } = resolveFetchAndOptions(
      fetchImplOrOptions,
      maybeOptions,
      this._fetch
    );
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for loadIndexFromUrl');
    }

    const selection = resolveWgslPackSelection({
      defaultPackUrl: url,
      subgroupsPackUrl: pickNonEmptyPackUrl(
        options.subgroupsPackUrl,
        options.wgslSubgroupsPackUrl,
        options.subgroupsShaderPackUrl,
        this._subgroupsPackUrl
      ),
      hasSubgroups:
        options.hasSubgroups !== undefined ? options.hasSubgroups === true : this._hasSubgroups,
      preferSubgroups:
        options.preferSubgroups !== undefined
          ? options.preferSubgroups !== false
          : this._preferSubgroups,
    });

    if (selection.usesSubgroupsPack && selection.url && selection.url !== url) {
      try {
        const pack = await this._loadIndexSingleUrl(selection.url, fetcher, options);
        this._activePackMode = WGSL_PACK_VARIANT.SUBGROUPS;
        this._statsVersion += 1;
        return pack;
      } catch (_subgroupsErr) {
        this._subgroupsPackFallbackCount += 1;
      }
    }

    const pack = await this._loadIndexSingleUrl(url, fetcher, options);
    this._activePackMode = WGSL_PACK_VARIANT.WORKGROUP_LDS;
    this._statsVersion += 1;
    return pack;
  }

  /**
   * Alias for `loadIndexFromUrl`.
   */
  loadPackIndexUrl(url, fetchImplOrOptions, maybeOptions) {
    return this.loadIndexFromUrl(url, fetchImplOrOptions, maybeOptions);
  }

  async _loadPackSingleUrl(url, fetcher, options) {
    const streamThresholdBytes = validateStreamThresholdBytes(
      options.streamThresholdBytes !== undefined
        ? options.streamThresholdBytes
        : this._streamThresholdBytes,
      0
    );
    const lazyDecode = options.lazyDecode !== undefined ? Boolean(options.lazyDecode) : this._lazyDecode;
    const name = options.packName ?? url;

    if (streamThresholdBytes > 0) {
      const pack = await loadFromUrl(url, fetcher, {
        fetchInit: options.fetchInit,
        lazyDecode,
        streamThresholdBytes,
        initialRangeBytes: options.initialRangeBytes ?? this._initialRangeBytes,
        maxFullFallbackBytes: options.maxFullFallbackBytes ?? this._maxFullFallbackBytes,
        maxRangeChunkBytes: options.maxRangeChunkBytes ?? this._maxRangeChunkBytes,
        requirePartialContent: options.requirePartialContent,
        maxCachedWgslBytes: resolveMaxCacheBytes(options, this._maxCachedWgslBytes),
        maxCacheEntries:
          options.maxCacheEntries !== undefined
            ? validateMaxCacheEntries(options.maxCacheEntries, null)
            : this._maxCacheEntries,
        maxConcurrentRangeFetches:
          options.maxConcurrentRangeFetches ?? this._maxConcurrentRangeFetches,
        maxRangeFetchRetries: options.maxRangeFetchRetries ?? this._maxRangeFetchRetries,
        rangeRetryDelayMs: options.rangeRetryDelayMs ?? this._rangeRetryDelayMs,
        rangeFetchTimeoutMs: options.rangeFetchTimeoutMs ?? this._rangeFetchTimeoutMs,
        sleepFn: options.sleepFn ?? this._sleepFn,
        prefetchMaxGapBytes: resolvePrefetchMaxGapBytes(options, this._prefetchMaxGapBytes),
        prefetchMaxSpanBytes: resolvePrefetchMaxSpanBytes(options, this._prefetchMaxSpanBytes),
        hasExplicitPrefetchGap: hasExplicitPrefetchGap(options) || this._hasExplicitPrefetchGap,
        hasExplicitPrefetchSpan: hasExplicitPrefetchSpan(options) || this._hasExplicitPrefetchSpan,
      });
      return this._registerPack(pack, name);
    }

    const response = await fetcher(url, options.fetchInit);
    if (!response || !response.ok) {
      const status = response ? response.status : 'unknown';
      const statusText = response && response.statusText ? ` ${response.statusText}` : '';
      throw new Error(`Failed to fetch WGSL pack from "${url}": HTTP ${status}${statusText}`);
    }

    const buffer = await response.arrayBuffer();
    return this.loadPackBuffer(buffer, name, { lazyDecode });
  }

  /**
   * Fetch a `.wgsl.pack` bundle from a URL and register it in the cache.
   * If `options.streamThresholdBytes > 0` (or configured on the cache), automatically uses
   * HTTP `206 Range` index-only mode when the remote pack exceeds the threshold.
   * When hardware `subgroups` support is enabled and a `subgroupsPackUrl` is provided,
   * selects the subgroups-compiled pack first and falls back cleanly to `url` on failure.
   *
   * @param {string} url
   * @param {typeof fetch | {
   *   packName?: string,
   *   lazyDecode?: boolean,
   *   fetch?: typeof fetch,
   *   fetchInit?: RequestInit,
   *   streamThresholdBytes?: number,
   *   initialRangeBytes?: number,
   *   maxCachedWgslBytes?: number,
   *   subgroupsPackUrl?: string | null,
   *   wgslSubgroupsPackUrl?: string | null,
   *   hasSubgroups?: boolean,
   *   preferSubgroups?: boolean,
   * }} [fetchImplOrOptions]
   * @param {object} [maybeOptions]
   * @returns {Promise<WgslPack>}
   */
  async loadPackUrl(url, fetchImplOrOptions, maybeOptions) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new TypeError('url must be a non-empty string');
    }
    const { fetcher, options } = resolveFetchAndOptions(
      fetchImplOrOptions,
      maybeOptions,
      this._fetch
    );
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for loadPackUrl');
    }

    const selection = resolveWgslPackSelection({
      defaultPackUrl: url,
      subgroupsPackUrl: pickNonEmptyPackUrl(
        options.subgroupsPackUrl,
        options.wgslSubgroupsPackUrl,
        options.subgroupsShaderPackUrl,
        this._subgroupsPackUrl
      ),
      hasSubgroups:
        options.hasSubgroups !== undefined ? options.hasSubgroups === true : this._hasSubgroups,
      preferSubgroups:
        options.preferSubgroups !== undefined
          ? options.preferSubgroups !== false
          : this._preferSubgroups,
    });

    if (selection.usesSubgroupsPack && selection.url && selection.url !== url) {
      try {
        const pack = await this._loadPackSingleUrl(selection.url, fetcher, options);
        this._activePackMode = WGSL_PACK_VARIANT.SUBGROUPS;
        this._statsVersion += 1;
        return pack;
      } catch (_subgroupsErr) {
        this._subgroupsPackFallbackCount += 1;
      }
    }

    const pack = await this._loadPackSingleUrl(url, fetcher, options);
    this._activePackMode = WGSL_PACK_VARIANT.WORKGROUP_LDS;
    this._statsVersion += 1;
    return pack;
  }

  /**
   * Alias for `loadPackUrl`.
   */
  loadFromUrl(url, fetchImplOrOptions, maybeOptions) {
    return this.loadPackUrl(url, fetchImplOrOptions, maybeOptions);
  }

  /**
   * Load optional `shader-index.json` metadata generated by `playgta6-shaders`.
   *
   * @param {object | string} indexData
   * @returns {{ abiVersion: number, pack: string | null, count: number }}
   */
  loadShaderIndex(indexData) {
    const parsed = parseShaderIndexJson(indexData);
    this._shaderIndexAbiVersion = parsed.abiVersion;
    this._shaderIndexPackPath = parsed.pack;

    for (let i = 0; i < parsed.entries.length; i += 1) {
      const entry = parsed.entries[i];
      this._indexMeta.set(entry.hash, entry);
    }

    this._statsVersion += 1;
    return {
      abiVersion: parsed.abiVersion,
      pack: this._shaderIndexPackPath,
      count: parsed.entries.length,
    };
  }

  /**
   * Fetch and register `shader-index.json` metadata from a URL.
   *
   * @param {string} url
   * @param {typeof fetch} [fetchImpl]
   */
  async loadShaderIndexUrl(url, fetchImpl) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new TypeError('url must be a non-empty string');
    }
    const fetcher = fetchImpl ?? this._fetch ?? globalThis.fetch;
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for loadShaderIndexUrl');
    }
    const response = await fetcher(url);
    if (!response || !response.ok) {
      const status = response ? response.status : 'unknown';
      const statusText = response && response.statusText ? ` ${response.statusText}` : '';
      throw new Error(`Failed to fetch shader-index.json from "${url}": HTTP ${status}${statusText}`);
    }
    const json = await response.json();
    return this.loadShaderIndex(json);
  }

  /**
   * Register a live dynamic WGSL shader at runtime (e.g., freshly translated RDNA2->WGSL
   * or hot-patched shader). Pass `{ override: true }` in `meta` to supersede an existing
   * static pack entry while preserving the static entry for `clearDynamicShaders()`.
   * Automatically evicts any stale compiled `GPUShaderModule` cached for `hash`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} stage
   * @param {string} wgslSource
   * @param {{ override?: boolean, label?: string, entryPoint?: string, source?: string, tags?: string[] }} [meta]
   */
  registerDynamicShader(hash, stage, wgslSource, meta) {
    const key = this._resolveHashKey(hash);
    const staticRecord = this._shaderEntries.get(key);
    const prevDynamic = this._dynamicEntries.get(key);
    const entry = createDynamicShaderEntry(hash, stage, wgslSource, meta, prevDynamic);

    if (staticRecord && !entry.override) {
      throw new Error(
        `Shader ${entry.hashHex} already exists in static pack "${staticRecord.packName}"; pass { override: true } to supersede it`
      );
    }

    this._dynamicEntries.set(key, entry);
    if (typeof entry.hashHex === 'string') {
      this._shaderEntriesByHex.set(entry.hashHex, key);
    }
    this._evictModuleOnly(key);
    this._entriesVersion += 1;
    this._statsVersion += 1;
    return formatDynamicLookupRecord(entry, Boolean(staticRecord));
  }

  /**
   * Check whether a dynamic shader is registered for `hash` (and optional `stage`).
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {boolean}
   */
  hasDynamicShader(hash, stage) {
    const key = this._resolveHashKey(hash);
    const entry = this._dynamicEntries.get(key);
    if (!entry) {
      return false;
    }
    if (stage !== undefined && stage !== null) {
      return entry.stageCode === resolveStageCode(stage);
    }
    return true;
  }

  /**
   * Remove a single dynamic shader by hash and evict its compiled module(s),
   * restoring any underlying static pack entry.
   *
   * @param {bigint | string | number} hash
   * @returns {boolean}
   */
  unregisterDynamicShader(hash) {
    const key = this._resolveHashKey(hash);
    const existing = this._dynamicEntries.get(key);
    const removed = this._dynamicEntries.delete(key);
    if (removed) {
      if (existing && typeof existing.hashHex === 'string' && !this._shaderEntries.has(key)) {
        this._shaderEntriesByHex.delete(existing.hashHex);
      }
      this._evictModuleOnly(key);
      this._entriesVersion += 1;
      this._statsVersion += 1;
    }
    return removed;
  }

  /**
   * Remove all dynamically registered shaders and evict their compiled `GPUShaderModule`s
   * while preserving all static packs, static entries, and shader-index metadata.
   *
   * @returns {number} Number of dynamic shaders cleared
   */
  clearDynamicShaders() {
    const count = this._dynamicEntries.size;
    if (count > 0) {
      for (const [key, entry] of this._dynamicEntries.entries()) {
        if (entry && typeof entry.hashHex === 'string' && !this._shaderEntries.has(key)) {
          this._shaderEntriesByHex.delete(entry.hashHex);
        }
        this._evictModuleOnly(key);
      }
      this._dynamicEntries.clear();
      this._entriesVersion += 1;
      this._statsVersion += 1;
    }
    return count;
  }

  /**
   * Look up a shader entry by hash (and optional stage), checking dynamic overrides first
   * and then static pack entries. Increments `dynamicHits` when resolved dynamically.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   */
  lookup(hash, stage) {
    const key = this._resolveHashKey(hash);
    const expectedStage =
      stage !== undefined && stage !== null ? resolveStageCode(stage) : null;

    if (this._dynamicEntries.size > 0) {
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        if (expectedStage !== null && dynamicEntry.stageCode !== expectedStage) {
          return undefined;
        }
        this._stats.dynamicHits += 1;
        this._statsVersion += 1;
        return formatDynamicLookupRecord(dynamicEntry, this._shaderEntries.has(key));
      }
    }

    const record = this._shaderEntries.get(key);
    if (!record) {
      return undefined;
    }
    if (expectedStage !== null && record.entry.stageCode !== expectedStage) {
      return undefined;
    }
    const indexMeta = this._indexMeta.size > 0 ? this._indexMeta.get(key) : undefined;
    return {
      hash: record.entry.hash,
      hashHex: record.entry.hashHex,
      stage: record.entry.stage,
      stageCode: record.entry.stageCode,
      wgsl: record.entry.wgsl,
      length: record.entry.length,
      offset: record.entry.offset,
      dynamic: false,
      overridesStatic: false,
      packName: record.packName,
      source: 'pack',
      label: null,
      entryPoint: indexMeta ? indexMeta.entryPoint : null,
      tags: [],
      revision: 0,
      registeredAt: null,
    };
  }

  /**
   * Alias for `lookup(hash, stage)`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   */
  get(hash, stage) {
    return this.lookup(hash, stage);
  }

  /**
   * Alias for `lookup(hash, stage)`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   */
  getEntry(hash, stage) {
    return this.lookup(hash, stage);
  }

  /**
   * Check whether a decoded JS WGSL string is currently retained in heap memory for `hash`
   * without triggering lazy UTF-8 decoding or HTTP Range fetches.
   *
   * @param {bigint | string | number} hash
   * @returns {boolean}
   */
  hasCachedWgslText(hash) {
    const key = this._resolveHashKey(hash);
    if (this._dynamicEntries.size > 0 && this._dynamicEntries.has(key)) {
      return true;
    }
    const record = this._shaderEntries.get(key);
    if (!record || !record.pack || typeof record.pack.hasCachedWgslText !== 'function') {
      return false;
    }
    return record.pack.hasCachedWgslText(key);
  }

  /**
   * Release the cached decoded JS WGSL string for `hash` from its backing pack while preserving
   * compact binary index metadata so `getWgsl(hash)` / `getWgslAsync(hash)` can lazily re-decode
   * on demand (#2162).
   *
   * @param {bigint | string | number} hash
   * @param {{ includePinned?: boolean }} [options]
   * @returns {boolean}
   */
  releaseWgslText(hash, options = {}) {
    const key = this._resolveHashKey(hash);
    const record = this._shaderEntries.get(key);
    if (!record || !record.pack || typeof record.pack.releaseWgslText !== 'function') {
      return false;
    }
    const released = record.pack.releaseWgslText(key, options);
    if (released) {
      this._statsVersion += 1;
    }
    return released;
  }

  /**
   * Release all cached decoded JS WGSL strings across all loaded packs while preserving compact
   * binary index metadata and compiled `GPUShaderModule` caches (#2162).
   *
   * @param {{ includePinned?: boolean }} [options]
   * @returns {{ releasedCount: number, bytesReleased: number }}
   */
  releaseAllWgslText(options = {}) {
    let releasedCount = 0;
    let bytesReleased = 0;
    for (const pack of this._packs.values()) {
      if (typeof pack.releaseAllWgslText === 'function') {
        const res = pack.releaseAllWgslText(options);
        releasedCount += res.releasedCount;
        bytesReleased += res.bytesReleased;
      }
    }
    if (releasedCount > 0) {
      this._statsVersion += 1;
    }
    return { releasedCount, bytesReleased };
  }

  /**
   * Return whether any dynamic override or loaded static pack contains the given shader hash
   * (optionally matching `stage`).
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {boolean}
   */
  hasShader(hash, stage) {
    const key = this._resolveHashKey(hash);
    const expectedStage =
      stage !== undefined && stage !== null ? resolveStageCode(stage) : null;

    if (this._dynamicEntries.size > 0) {
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        return expectedStage === null || dynamicEntry.stageCode === expectedStage;
      }
    }

    const record = this._shaderEntries.get(key);
    if (!record) {
      return false;
    }
    return expectedStage === null || record.entry.stageCode === expectedStage;
  }

  /**
   * Alias for `hasShader(hash, stage)`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {boolean}
   */
  has(hash, stage) {
    return this.hasShader(hash, stage);
  }

  /**
   * Get the WGSL source string for a shader hash, checking dynamic overrides first
   * and then loaded static packs.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {string | undefined}
   */
  getShaderSource(hash, stage) {
    const key = this._resolveHashKey(hash);
    const expectedStage =
      stage !== undefined && stage !== null ? resolveStageCode(stage) : null;

    if (this._dynamicEntries.size > 0) {
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        if (expectedStage !== null && dynamicEntry.stageCode !== expectedStage) {
          return undefined;
        }
        this._stats.dynamicHits += 1;
        this._statsVersion += 1;
        return dynamicEntry.wgsl;
      }
    }

    const record = this._shaderEntries.get(key);
    if (!record) {
      return undefined;
    }
    if (expectedStage !== null && record.entry.stageCode !== expectedStage) {
      return undefined;
    }
    return record.entry.wgsl;
  }

  /**
   * Alias for `getShaderSource(hash, stage)`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {string | undefined}
   */
  getWgsl(hash, stage) {
    return this.getShaderSource(hash, stage);
  }

  /**
   * Asynchronously retrieve the WGSL source string for a shader hash across both
   * full-buffer packs and HTTP-ranged packs (checking dynamic overrides first).
   *
   * @param {bigint | string | number} hash
   * @param {number | string} [stage]
   * @returns {Promise<string | null>}
   */
  async getWgslAsync(hash, stageOrOpts, maybeOpts) {
    const key = this._resolveHashKey(hash);
    let stage = stageOrOpts;
    let opts = maybeOpts;
    if (stageOrOpts !== undefined && stageOrOpts !== null && typeof stageOrOpts === 'object') {
      opts = stageOrOpts;
      stage = undefined;
    }
    const expectedStage =
      stage !== undefined && stage !== null ? resolveStageCode(stage) : null;

    if (this._dynamicEntries.size > 0) {
      const dynamicEntry = this._dynamicEntries.get(key);
      if (dynamicEntry) {
        if (expectedStage !== null && dynamicEntry.stageCode !== expectedStage) {
          return null;
        }
        this._stats.dynamicHits += 1;
        this._statsVersion += 1;
        return dynamicEntry.wgsl;
      }
    }

    const record = this._shaderEntries.get(key);
    if (!record) {
      return null;
    }
    if (expectedStage !== null && record.entry.stageCode !== expectedStage) {
      return null;
    }
    return record.pack.getWgslAsync(key, opts);
  }

  /**
   * Alias for `getWgslAsync(hash, stageOrOpts, maybeOpts)`.
   *
   * @param {bigint | string | number} hash
   * @param {number | string | { priority?: boolean, ahead?: boolean }} [stageOrOpts]
   * @param {{ priority?: boolean, ahead?: boolean }} [maybeOpts]
   * @returns {Promise<string | null>}
   */
  getShaderSourceAsync(hash, stageOrOpts, maybeOpts) {
    return this.getWgslAsync(hash, stageOrOpts, maybeOpts);
  }

  promotePendingFetch(hash) {
    const key = this._resolveHashKey(hash);
    const record = this._shaderEntries.get(key);
    if (!record || !record.pack || typeof record.pack.promotePendingFetch !== 'function') {
      return false;
    }
    return record.pack.promotePendingFetch(key);
  }

  /**
   * Pin one or more shader hashes across loaded (and future) packs so their decoded WGSL
   * payloads stay resident in cache and are never evicted under LRU byte or entry limits.
   *
   * @param {Iterable<bigint | string | number>} hashes
   * @returns {number} Number of hashes newly pinned
   */
  pinHashes(hashes) {
    const keys = normalizeHashIterable(hashes);
    let added = 0;
    let byPack = null;
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      if (!this._pinnedHashes.has(key)) {
        this._pinnedHashes.add(key);
        added += 1;
      }
      const record = this._shaderEntries.get(key);
      if (record && record.pack && typeof record.pack.pinHashes === 'function') {
        if (byPack === null) {
          byPack = new Map();
        }
        let list = byPack.get(record.pack);
        if (!list) {
          list = [];
          byPack.set(record.pack, list);
        }
        list.push(key);
      }
    }
    if (byPack !== null) {
      for (const [pack, list] of byPack.entries()) {
        pack.pinHashes(list);
      }
    }
    if (added > 0) {
      this._statsVersion += 1;
    }
    return added;
  }

  /**
   * Unpin one or more shader hashes across all loaded packs so they become eligible for
   * standard O(1) LRU eviction.
   *
   * @param {Iterable<bigint | string | number>} hashes
   * @returns {number} Number of hashes newly unpinned
   */
  unpinHashes(hashes) {
    const keys = normalizeHashIterable(hashes);
    if (keys.length === 0) {
      return 0;
    }
    const newlyUnpinned = new Set();
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      if (this._pinnedHashes.delete(key)) {
        newlyUnpinned.add(key);
      }
    }
    for (const pack of this._packs.values()) {
      if (typeof pack.unpinHashes === 'function') {
        if (pack._pinnedHashes && pack._pinnedHashes.size > 0) {
          for (let i = 0; i < keys.length; i += 1) {
            if (pack._pinnedHashes.has(keys[i])) {
              newlyUnpinned.add(keys[i]);
            }
          }
        }
        pack.unpinHashes(keys);
      }
    }
    const removed = newlyUnpinned.size;
    if (removed > 0) {
      this._statsVersion += 1;
    }
    return removed;
  }

  /**
   * Return whether a shader hash is currently pinned on this loader/cache or any loaded pack.
   *
   * @param {bigint | string | number} hash
   * @returns {boolean}
   */
  isPinned(hash) {
    const key = this._resolveHashKey(hash);
    if (this._pinnedHashes.has(key)) {
      return true;
    }
    const record = this._shaderEntries.get(key);
    if (record && record.pack && typeof record.pack.isPinned === 'function') {
      return record.pack.isPinned(key);
    }
    return false;
  }

  /**
   * Return all currently pinned shader hashes across this loader/cache and its loaded packs.
   *
   * @returns {bigint[]}
   */
  getPinnedHashes() {
    const union = new Set(this._pinnedHashes);
    for (const pack of this._packs.values()) {
      if (pack._pinnedHashes) {
        for (const key of pack._pinnedHashes) {
          union.add(key);
        }
      }
    }
    return Array.from(union);
  }

  /**
   * Prefetch a set of shader hashes across all loaded packs, coalescing nearby byte ranges
   * per ranged pack into batched HTTP `206 Range` fetches and populating each pack's bounded
   * hot-hash WGSL LRU cache.
   *
   * @param {Iterable<bigint | string | number>} hashes
   * @param {{
   *   maxCoalesceGapBytes?: number,
   *   maxGapBytes?: number,
   *   maxCoalesceSpanBytes?: number,
   *   maxSpanBytes?: number,
   *   prefetchMaxGapBytes?: number,
   *   prefetchMaxSpanBytes?: number,
   * }} [options]
   * @returns {Promise<{
   *   requested: number,
   *   prefetched: number,
   *   cached: number,
   *   inFlight: number,
   *   missing: number,
   *   batches: number,
   *   bytesFetched: number,
   * }>}
   */
  async prefetchHashes(hashes, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const hasGapOverride =
      opts.maxCoalesceGapBytes !== undefined ||
      opts.maxGapBytes !== undefined ||
      opts.prefetchMaxGapBytes !== undefined;
    const hasSpanOverride =
      opts.maxCoalesceSpanBytes !== undefined ||
      opts.maxSpanBytes !== undefined ||
      opts.prefetchMaxSpanBytes !== undefined;
    const maxGapBytes = hasGapOverride
      ? resolvePrefetchMaxGapBytes(opts, this._prefetchMaxGapBytes)
      : undefined;
    const maxSpanBytes = hasSpanOverride
      ? resolvePrefetchMaxSpanBytes(opts, this._prefetchMaxSpanBytes)
      : undefined;

    if (hashes === undefined || hashes === null) {
      return {
        requested: 0,
        prefetched: 0,
        cached: 0,
        inFlight: 0,
        missing: 0,
        batches: 0,
        bytesFetched: 0,
      };
    }
    if (typeof hashes === 'string' || typeof hashes[Symbol.iterator] !== 'function') {
      throw new TypeError('hashes must be an iterable of shader hashes');
    }

    const seen = new Set();
    let requested = 0;
    let cached = 0;
    let missing = 0;
    const byPack = new Map();

    for (const rawHash of hashes) {
      const key = this._resolveHashKey(rawHash);
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      requested += 1;

      if (this._dynamicEntries.has(key)) {
        cached += 1;
        continue;
      }

      const record = this._shaderEntries.get(key);
      if (!record) {
        missing += 1;
        continue;
      }

      let list = byPack.get(record.pack);
      if (!list) {
        list = [];
        byPack.set(record.pack, list);
      }
      list.push(key);
    }

    if (byPack.size === 0) {
      return {
        requested,
        prefetched: 0,
        cached,
        inFlight: 0,
        missing,
        batches: 0,
        bytesFetched: 0,
      };
    }

    const forwardOptions = {};
    if (maxGapBytes !== undefined) {
      forwardOptions.maxCoalesceGapBytes = maxGapBytes;
    }
    if (maxSpanBytes !== undefined) {
      forwardOptions.maxCoalesceSpanBytes = maxSpanBytes;
    }

    const results = await Promise.all(
      Array.from(byPack.entries(), ([pack, keys]) => pack.prefetchHashes(keys, forwardOptions))
    );

    let prefetched = 0;
    let inFlight = 0;
    let batches = 0;
    let bytesFetched = 0;
    for (let i = 0; i < results.length; i += 1) {
      const r = results[i];
      prefetched += r.prefetched;
      cached += r.cached;
      inFlight += r.inFlight;
      missing += r.missing;
      batches += r.batches;
      bytesFetched += r.bytesFetched;
    }

    return {
      requested,
      prefetched,
      cached,
      inFlight,
      missing,
      batches,
      bytesFetched,
    };
  }

  /**
   * Get combined dynamic + static pack + optional `shader-index.json` metadata for a shader hash.
   *
   * @param {bigint | string | number} hash
   */
  getShaderMetadata(hash) {
    const key = this._resolveHashKey(hash);
    const dynamicEntry = this._dynamicEntries.get(key);
    const record = this._shaderEntries.get(key);
    const indexMeta = this._indexMeta.get(key);
    if (!dynamicEntry && !record && !indexMeta) {
      return undefined;
    }
    if (dynamicEntry) {
      return {
        hash: key,
        hashHex: formatHashHex(key),
        stage: dynamicEntry.stage,
        stageCode: dynamicEntry.stageCode,
        packName: record ? record.packName : null,
        offset: record ? record.entry.offset : indexMeta ? indexMeta.packOffset : null,
        length: dynamicEntry.length,
        wgslPath: indexMeta ? indexMeta.wgslPath : null,
        entryPoint:
          dynamicEntry.entryPoint !== null
            ? dynamicEntry.entryPoint
            : indexMeta
              ? indexMeta.entryPoint
              : null,
        dynamic: true,
        overridesStatic: Boolean(record),
        source: dynamicEntry.source,
        label: dynamicEntry.label,
        tags: dynamicEntry.tags.slice(),
        revision: dynamicEntry.revision,
        registeredAt: dynamicEntry.registeredAt,
      };
    }
    return {
      hash: key,
      hashHex: formatHashHex(key),
      stage: record ? record.entry.stage : indexMeta.stage,
      stageCode: record ? record.entry.stageCode : null,
      packName: record ? record.packName : null,
      offset: record ? record.entry.offset : indexMeta.packOffset,
      length: record ? record.entry.length : indexMeta.packLength,
      wgslPath: indexMeta ? indexMeta.wgslPath : null,
      entryPoint: indexMeta ? indexMeta.entryPoint : null,
      dynamic: false,
      overridesStatic: false,
    };
  }

  _getDeviceMap(device, createIfMissing) {
    let map = this._deviceModules.get(device);
    if (!map && createIfMissing) {
      map = new Map();
      this._deviceModules.set(device, map);
    }
    return map;
  }

  _hasCachedModule(device, hashBigInt) {
    const map = this._deviceModules.get(device);
    return map ? map.has(hashBigInt) : false;
  }

  _setCachedDeviceModule(deviceMap, key, shaderModule) {
    if (deviceMap.has(key)) {
      deviceMap.delete(key);
    }
    deviceMap.set(key, shaderModule);
    this._deviceMruKeys.set(deviceMap, key);
    const cap = this._maxCompiledModules;
    if (cap !== null && cap > 0) {
      while (deviceMap.size > cap) {
        const oldestKey = deviceMap.keys().next().value;
        deviceMap.delete(oldestKey);
        if (this._deviceMruKeys.get(deviceMap) === oldestKey) {
          this._deviceMruKeys.delete(deviceMap);
        }
        this._stats.evictions += 1;
        this._stats.moduleLruEvictions += 1;
      }
    }
  }

  _touchDeviceModule(deviceMap, key, shaderModule) {
    if (deviceMap.size > 1 && this._deviceMruKeys.get(deviceMap) !== key) {
      deviceMap.delete(key);
      deviceMap.set(key, shaderModule);
    }
    this._deviceMruKeys.set(deviceMap, key);
  }

  _shouldReleaseSourceAfterCompile(pack) {
    if (!pack || typeof pack.releaseWgslText !== 'function') {
      return false;
    }
    if (this._releaseSourceAfterCompile === true) {
      return true;
    }
    if (this._releaseSourceAfterCompile === 'auto') {
      return pack.mode === 'buffer';
    }
    return false;
  }

  /**
   * Return a cached `GPUShaderModule` for `(device, hash)` or compile and cache it.
   * Resolves dynamic shader overrides ahead of static pack entries.
   *
   * @param {GPUDevice} device
   * @param {bigint | string | number} hash
   * @param {string} [labelPrefix]
   * @returns {GPUShaderModule}
   */
  getOrCreateShaderModule(device, hash, labelPrefix) {
    if (!device || typeof device.createShaderModule !== 'function') {
      throw new TypeError('device must provide a createShaderModule(descriptor) method');
    }

    const key = this._resolveHashKey(hash);
    let deviceMap = this._deviceModules.get(device);
    const cached = deviceMap !== undefined ? deviceMap.get(key) : undefined;
    if (cached !== undefined) {
      this._touchDeviceModule(deviceMap, key, cached);
      this._stats.hits += 1;
      if (this._dynamicEntries.size > 0 && this._dynamicEntries.has(key)) {
        this._stats.dynamicHits += 1;
      }
      this._statsVersion += 1;
      return cached;
    }

    this._stats.misses += 1;
    this._statsVersion += 1;
    const dynamicEntry = this._dynamicEntries.size > 0 ? this._dynamicEntries.get(key) : undefined;
    let entry;
    let staticPack = null;
    if (dynamicEntry) {
      this._stats.dynamicHits += 1;
      entry = dynamicEntry;
    } else {
      const record = this._shaderEntries.get(key);
      if (!record) {
        throw new Error(`Shader ${formatHashHex(key)} not found in any loaded WGSL pack`);
      }
      entry = record.entry;
      staticPack = record.pack;
    }

    const prefix = labelPrefix !== undefined ? String(labelPrefix) : this._labelPrefix;
    const baseLabel = prefix
      ? `${prefix}:${entry.stage}:${entry.hashHex}`
      : `${entry.stage}:${entry.hashHex}`;
    const label =
      dynamicEntry && dynamicEntry.label ? `${baseLabel}:${dynamicEntry.label}` : baseLabel;

    let shaderModule;
    try {
      const preparedCode = injectSubgroupUniformityDiagnostic(applyRtBvhPrelude(entry.wgsl));
      shaderModule = device.createShaderModule({
        label,
        code: preparedCode,
      });
    } finally {
      if (staticPack && this._shouldReleaseSourceAfterCompile(staticPack)) {
        staticPack.releaseWgslText(key);
      }
    }

    if (deviceMap === undefined) {
      deviceMap = this._getDeviceMap(device, true);
    }
    this._setCachedDeviceModule(deviceMap, key, shaderModule);
    this._stats.compiles += 1;
    this._statsVersion += 1;
    return shaderModule;
  }

  /**
   * Alias for `getOrCreateShaderModule(device, hash, labelPrefix)`.
   *
   * @param {GPUDevice} device
   * @param {bigint | string | number} hash
   * @param {string} [labelPrefix]
   * @returns {GPUShaderModule}
   */
  compileShaderModule(device, hash, labelPrefix) {
    return this.getOrCreateShaderModule(device, hash, labelPrefix);
  }

  /**
   * Async companion to `getOrCreateShaderModule` supporting both full-buffer and ranged packs.
   *
   * @param {GPUDevice} device
   * @param {bigint | string | number} hash
   * @param {string} [labelPrefix]
   * @returns {Promise<GPUShaderModule>}
   */
  async getOrCreateShaderModuleAsync(device, hash, labelPrefix) {
    if (!device || typeof device.createShaderModule !== 'function') {
      throw new TypeError('device must provide a createShaderModule(descriptor) method');
    }

    const key = this._resolveHashKey(hash);
    const existingDeviceMap = this._deviceModules.get(device);
    const cached = existingDeviceMap !== undefined ? existingDeviceMap.get(key) : undefined;
    if (cached !== undefined) {
      this._touchDeviceModule(existingDeviceMap, key, cached);
      this._stats.hits += 1;
      if (this._dynamicEntries.size > 0 && this._dynamicEntries.has(key)) {
        this._stats.dynamicHits += 1;
      }
      this._statsVersion += 1;
      return cached;
    }

    const dynamicEntry = this._dynamicEntries.size > 0 ? this._dynamicEntries.get(key) : undefined;
    if (dynamicEntry) {
      return this.getOrCreateShaderModule(device, key, labelPrefix);
    }

    const record = this._shaderEntries.get(key);
    if (!record) {
      this._stats.misses += 1;
      this._statsVersion += 1;
      throw new Error(`Shader ${formatHashHex(key)} not found in any loaded WGSL pack`);
    }

    if (record.pack.mode !== 'ranged') {
      return this.getOrCreateShaderModule(device, key, labelPrefix);
    }

    const observedClearGen = this._clearGeneration;
    const observedDeviceGen = this._deviceGenerations.get(device) || 0;
    const code = await record.pack.getWgslAsync(key);
    if (code === null) {
      this._stats.misses += 1;
      this._statsVersion += 1;
      throw new Error(`Shader ${formatHashHex(key)} not found in any loaded WGSL pack`);
    }

    // Halt cleanly without compiling onto a lost/cleared GPUDevice.
    if (
      observedClearGen !== this._clearGeneration ||
      observedDeviceGen !== (this._deviceGenerations.get(device) || 0)
    ) {
      const lostErr = createAbortError(null);
      lostErr.code = 'WGPK_DEVICE_LOST';
      throw lostErr;
    }

    // Re-check device cache in case a concurrent caller compiled while we awaited.
    let liveDeviceMap = this._deviceModules.get(device);
    if (liveDeviceMap !== undefined) {
      const cachedAfterFetch = liveDeviceMap.get(key);
      if (cachedAfterFetch !== undefined) {
        this._touchDeviceModule(liveDeviceMap, key, cachedAfterFetch);
        this._stats.hits += 1;
        this._statsVersion += 1;
        return cachedAfterFetch;
      }
    }

    this._stats.misses += 1;
    this._statsVersion += 1;
    const latestRecord = this._shaderEntries.get(key) || record;
    const prefix = labelPrefix !== undefined ? String(labelPrefix) : this._labelPrefix;
    const label = prefix
      ? `${prefix}:${latestRecord.entry.stage}:${latestRecord.entry.hashHex}`
      : `${latestRecord.entry.stage}:${latestRecord.entry.hashHex}`;

    let shaderModule;
    try {
      const preparedCode = injectSubgroupUniformityDiagnostic(applyRtBvhPrelude(code));
      shaderModule = device.createShaderModule({
        label,
        code: preparedCode,
      });
    } finally {
      if (latestRecord.pack && this._shouldReleaseSourceAfterCompile(latestRecord.pack)) {
        latestRecord.pack.releaseWgslText(key);
      }
    }

    if (
      observedClearGen === this._clearGeneration &&
      observedDeviceGen === (this._deviceGenerations.get(device) || 0)
    ) {
      if (liveDeviceMap === undefined) {
        liveDeviceMap = this._getDeviceMap(device, true);
      }
      this._setCachedDeviceModule(liveDeviceMap, key, shaderModule);
    }
    this._stats.compiles += 1;
    this._statsVersion += 1;
    return shaderModule;
  }

  /**
   * Batch-compile a set of shader hashes on `device` with bounded concurrency.
   * If `hashes` is omitted, prewarms every shader loaded across all packs.
   *
   * @param {GPUDevice} device
   * @param {Iterable<bigint | string | number>} [hashes]
   * @param {{
   *   concurrency?: number,
   *   labelPrefix?: string,
   *   awaitCompilationInfo?: boolean,
   * }} [options]
   * @returns {Promise<{
   *   total: number,
   *   compiled: number,
   *   cached: number,
   *   modules: Map<bigint, GPUShaderModule>,
   * }>}
   */
  async prewarm(device, hashes, options = {}) {
    if (!device || typeof device.createShaderModule !== 'function') {
      throw new TypeError('device must provide a createShaderModule(descriptor) method');
    }

    const concurrency =
      options && options.concurrency !== undefined
        ? options.concurrency
        : this._prewarmConcurrency;
    if (!Number.isInteger(concurrency) || concurrency < 1) {
      throw new RangeError('prewarm concurrency must be a positive integer');
    }

    const labelPrefix = options ? options.labelPrefix : undefined;
    const awaitCompilationInfo =
      options && options.awaitCompilationInfo !== undefined
        ? Boolean(options.awaitCompilationInfo)
        : true;

    // Deduplicate while preserving submission order (zero intermediate rawList allocation).
    const uniqueHashes = [];
    if (hashes === undefined || hashes === null) {
      for (const h of this._shaderEntries.keys()) {
        uniqueHashes.push(h);
      }
      if (this._dynamicEntries.size > 0) {
        for (const h of this._dynamicEntries.keys()) {
          if (!this._shaderEntries.has(h)) {
            uniqueHashes.push(h);
          }
        }
      }
    } else {
      const seen = new Set();
      for (const rawHash of hashes) {
        const h = this._resolveHashKey(rawHash);
        if (!seen.has(h)) {
          seen.add(h);
          uniqueHashes.push(h);
        }
      }
    }

    const modules = new Map();
    const startGen = this._generation;
    const signal = options && options.signal ? options.signal : null;
    let compiled = 0;
    let cached = 0;
    let cursor = 0;

    const worker = async () => {
      while (cursor < uniqueHashes.length) {
        if (this._generation !== startGen || (signal && signal.aborted)) {
          break;
        }
        const hash = uniqueHashes[cursor++];
        const alreadyCached = this._hasCachedModule(device, hash);
        const record = this._shaderEntries.get(hash);
        const useAsync =
          !alreadyCached &&
          !this._dynamicEntries.has(hash) &&
          record &&
          record.pack.mode === 'ranged';
        let mod;
        try {
          mod = useAsync
            ? await this.getOrCreateShaderModuleAsync(device, hash, labelPrefix)
            : this.getOrCreateShaderModule(device, hash, labelPrefix);
        } catch (err) {
          if (this._generation !== startGen || (signal && signal.aborted)) {
            break;
          }
          throw err;
        }
        if (this._generation !== startGen || (signal && signal.aborted)) {
          break;
        }
        modules.set(hash, mod);
        if (alreadyCached) {
          cached += 1;
        } else {
          compiled += 1;
          if (awaitCompilationInfo && mod && typeof mod.getCompilationInfo === 'function') {
            try {
              await mod.getCompilationInfo();
            } catch (infoErr) {
              if (this._generation !== startGen || (signal && signal.aborted)) {
                break;
              }
              throw infoErr;
            }
          }
        }
      }
    };

    const workerCount = Math.min(concurrency, uniqueHashes.length);
    const workers = [];
    for (let i = 0; i < workerCount; i += 1) {
      workers.push(worker());
    }
    await Promise.all(workers);

    return {
      total: uniqueHashes.length,
      compiled,
      cached,
      modules,
    };
  }

  _evictModuleOnly(key) {
    let removed = 0;
    for (const [device, map] of this._deviceModules.entries()) {
      if (map.delete(key)) {
        removed += 1;
        if (map.size === 0) {
          this._deviceMruKeys.delete(map);
          this._deviceModules.delete(device);
        } else if (this._deviceMruKeys.get(map) === key) {
          this._deviceMruKeys.delete(map);
        }
      }
    }
    if (removed > 0) {
      this._stats.evictions += removed;
      this._statsVersion += 1;
    }
    return removed > 0;
  }

  /**
   * Evict a compiled `GPUShaderModule` for `hash` from the cache.
   * Pass `{ removeSource: true }` to also drop its loaded pack / dynamic entry.
   *
   * @param {bigint | string | number} hash
   * @param {{ removeSource?: boolean }} [options]
   * @returns {boolean} True if a cached module (or source, when requested) was evicted
   */
  evict(hash, options = {}) {
    const key = this._resolveHashKey(hash);
    const evictedModule = this._evictModuleOnly(key);
    let evictedSource = false;
    if (options && options.removeSource) {
      const staticRec = this._shaderEntries.get(key);
      const dynRec = this._dynamicEntries.get(key);
      const removedStatic = this._shaderEntries.delete(key);
      const removedDynamic = this._dynamicEntries.delete(key);
      if (staticRec && staticRec.entry && typeof staticRec.entry.hashHex === 'string') {
        this._shaderEntriesByHex.delete(staticRec.entry.hashHex);
      }
      if (dynRec && typeof dynRec.hashHex === 'string') {
        this._shaderEntriesByHex.delete(dynRec.hashHex);
      }
      evictedSource = removedStatic || removedDynamic;
      if (evictedSource) {
        this._entriesVersion += 1;
        this._statsVersion += 1;
      }
    }
    return evictedModule || evictedSource;
  }

  /**
   * Drop all compiled `GPUShaderModule`s for a lost `GPUDevice` (or all devices when omitted)
   * while preserving loaded packs and shader indices for seamless device recovery.
   *
   * @param {GPUDevice | null} [device]
   * @returns {number} Number of compiled modules evicted
   */
  onDeviceLost(device = null) {
    this._generation += 1;
    let evicted = 0;
    if (device !== null && device !== undefined) {
      if (typeof device === 'object' || typeof device === 'function') {
        this._deviceGenerations.set(device, (this._deviceGenerations.get(device) || 0) + 1);
      }
      const map = this._deviceModules.get(device);
      if (map) {
        evicted = map.size;
        this._deviceMruKeys.delete(map);
        map.clear();
        this._deviceModules.delete(device);
      }
    } else {
      this._clearGeneration += 1;
      for (const map of this._deviceModules.values()) {
        evicted += map.size;
        this._deviceMruKeys.delete(map);
        map.clear();
      }
      this._deviceModules.clear();
    }
    if (evicted > 0) {
      this._stats.evictions += evicted;
      this._statsVersion += 1;
    }
    return evicted;
  }

  /**
   * Clear all loaded packs, dynamic shaders, cached shader modules, and index metadata.
   *
   * @param {{ resetStats?: boolean }} [options]
   */
  clear(options = {}) {
    this._generation += 1;
    this._clearGeneration += 1;
    this._cachedPackStamps = null;
    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._cachedEntryCounts = null;
    this._cachedEntryCountsVersion = -1;
    for (const pack of this._packs.values()) {
      pack._onIndexReloaded = null;
    }
    this._packs.clear();
    this._shaderEntries.clear();
    this._shaderEntriesByHex.clear();
    this._dynamicEntries.clear();
    for (const map of this._deviceModules.values()) {
      this._deviceMruKeys.delete(map);
      map.clear();
    }
    this._deviceModules.clear();
    this._indexMeta.clear();
    this._pinnedHashes.clear();
    this._shaderIndexAbiVersion = null;
    this._shaderIndexPackPath = null;
    if (options && options.resetStats) {
      this._stats.hits = 0;
      this._stats.misses = 0;
      this._stats.compiles = 0;
      this._stats.evictions = 0;
      this._stats.moduleLruEvictions = 0;
      this._stats.dynamicHits = 0;
    }
    this._entriesVersion += 1;
    this._statsVersion += 1;
  }

  /**
   * Reset all loaded packs, cached modules, and ranged WGSL LRU caches cleanly.
   *
   * @param {{ resetStats?: boolean }} [options]
   */
  reset(options = {}) {
    for (const pack of this._packs.values()) {
      if (typeof pack.reset === 'function') {
        pack.reset();
      } else if (typeof pack.clearWgslCache === 'function') {
        pack.clearWgslCache({ includePinned: true });
      }
    }
    this.clear(options);
  }

  /**
   * Destroy all owned packs, caches, and compiled shader module references. Idempotent.
   *
   * @param {{ resetStats?: boolean }} [options]
   */
  destroy(options = {}) {
    for (const pack of this._packs.values()) {
      if (typeof pack.destroy === 'function') {
        pack.destroy();
      } else if (typeof pack.clearWgslCache === 'function') {
        pack.clearWgslCache({ includePinned: true });
      }
    }
    this.clear(options);
  }

  /**
   * List metadata summaries for all dynamically registered shaders.
   *
   * @param {{ stage?: number | string, includeSource?: boolean }} [options]
   */
  listDynamicShaders(options = {}) {
    const expectedStage =
      options && options.stage !== undefined && options.stage !== null
        ? resolveStageCode(options.stage)
        : null;
    const includeSource = Boolean(options && options.includeSource);

    const results = [];
    for (const entry of this._dynamicEntries.values()) {
      if (expectedStage !== null && entry.stageCode !== expectedStage) {
        continue;
      }
      const item = {
        hash: entry.hash,
        hashHex: entry.hashHex,
        stage: entry.stage,
        stageCode: entry.stageCode,
        length: entry.length,
        dynamic: true,
        overridesStatic: this._shaderEntries.has(entry.hash),
        source: entry.source,
        label: entry.label,
        entryPoint: entry.entryPoint,
        tags: entry.tags.slice(),
        revision: entry.revision,
        registeredAt: entry.registeredAt,
      };
      if (includeSource) {
        item.wgsl = entry.wgsl;
      }
      results.push(item);
    }
    return results;
  }

  /**
   * List active resolvable shaders across static packs and dynamic overrides
   * without triggering lazy UTF-8 decoding unless `includeSource: true`.
   *
   * @param {{
   *   stage?: number | string,
   *   dynamicOnly?: boolean,
   *   staticOnly?: boolean,
   *   includeSource?: boolean,
   * }} [options]
   */
  listShaders(options = {}) {
    const expectedStage =
      options && options.stage !== undefined && options.stage !== null
        ? resolveStageCode(options.stage)
        : null;
    const dynamicOnly = Boolean(options && options.dynamicOnly);
    const staticOnly = Boolean(options && options.staticOnly);
    const includeSource = Boolean(options && options.includeSource);

    const results = [];
    const seen = new Set();

    if (!staticOnly) {
      for (const entry of this._dynamicEntries.values()) {
        seen.add(entry.hash);
        if (expectedStage !== null && entry.stageCode !== expectedStage) {
          continue;
        }
        const item = {
          hash: entry.hash,
          hashHex: entry.hashHex,
          stage: entry.stage,
          stageCode: entry.stageCode,
          length: entry.length,
          dynamic: true,
          overridesStatic: this._shaderEntries.has(entry.hash),
          packName: null,
          source: entry.source,
          label: entry.label,
          entryPoint: entry.entryPoint,
          tags: entry.tags.slice(),
          revision: entry.revision,
          registeredAt: entry.registeredAt,
        };
        if (includeSource) {
          item.wgsl = entry.wgsl;
        }
        results.push(item);
      }
    }

    if (!dynamicOnly) {
      for (const [hash, record] of this._shaderEntries.entries()) {
        if (!staticOnly && seen.has(hash)) {
          continue;
        }
        if (expectedStage !== null && record.entry.stageCode !== expectedStage) {
          continue;
        }
        const indexMeta = this._indexMeta.get(hash);
        const item = {
          hash,
          hashHex: record.entry.hashHex,
          stage: record.entry.stage,
          stageCode: record.entry.stageCode,
          length: record.entry.length,
          offset: record.entry.offset,
          dynamic: false,
          overridesStatic: false,
          overriddenByDynamic: this._dynamicEntries.has(hash),
          packName: record.packName,
          source: 'pack',
          label: null,
          entryPoint: indexMeta ? indexMeta.entryPoint : null,
          tags: [],
          revision: 0,
          registeredAt: null,
        };
        if (includeSource) {
          item.wgsl = record.entry.wgsl;
        }
        results.push(item);
      }
    }

    return results;
  }

  /**
   * Return a JSON-serializable introspection snapshot of loaded packs, index metadata,
   * dynamic overrides, and cache statistics.
   */
  inspect() {
    const stats = this.getStats();
    const dynamicShaders = [];
    for (const entry of this._dynamicEntries.values()) {
      dynamicShaders.push({
        hashHex: entry.hashHex,
        stage: entry.stage,
        stageCode: entry.stageCode,
        length: entry.length,
        overridesStatic: this._shaderEntries.has(entry.hash),
        source: entry.source,
        label: entry.label,
        entryPoint: entry.entryPoint,
        tags: entry.tags.slice(),
        revision: entry.revision,
        registeredAt: entry.registeredAt,
      });
    }

    return {
      stats,
      packNames: Array.from(this._packs.keys()),
      shaderIndex: {
        abiVersion: this._shaderIndexAbiVersion,
        packPath: this._shaderIndexPackPath,
        count: this._indexMeta.size,
      },
      dynamicShaders,
    };
  }

  _packStampsMatch() {
    const stamps = this._cachedPackStamps;
    if (!stamps || stamps.length !== this._packs.size) {
      return false;
    }
    let idx = 0;
    for (const pack of this._packs.values()) {
      const stamp = stamps[idx++];
      if (
        !stamp ||
        stamp.pack !== pack ||
        typeof pack._statsVersion !== 'number' ||
        stamp.version !== pack._statsVersion ||
        (typeof pack._getDecodedCount === 'function' &&
          stamp.decodedCount !== pack._getDecodedCount())
      ) {
        return false;
      }
    }
    return true;
  }

  _cloneCachedStats(cached) {
    const clonedPacks = {};
    const srcPacks = cached.packs;
    for (const name in srcPacks) {
      const ps = srcPacks[name];
      clonedPacks[name] = {
        ...ps,
        stageCounts: { ...ps.stageCounts },
        dynamicStageCounts: { ...ps.dynamicStageCounts },
      };
    }
    return {
      ...cached,
      stageCounts: { ...cached.stageCounts },
      dynamicStageCounts: { ...cached.dynamicStageCounts },
      packs: clonedPacks,
    };
  }

  /**
   * Return cache statistics across all loaded packs, dynamic shaders, and compiled modules.
   */
  getStats() {
    if (
      this._cachedStats !== null &&
      this._cachedStatsVersion === this._statsVersion &&
      this._packStampsMatch()
    ) {
      return this._cloneCachedStats(this._cachedStats);
    }

    let cachedModules = 0;
    for (const map of this._deviceModules.values()) {
      cachedModules += map.size;
    }

    let totalPackBytes = 0;
    let rangeFetches = 0;
    let rangeBytesFetched = 0;
    let rangeFetchRetries = 0;
    let staleIndexReloads = 0;
    let activeRangeFetches = 0;
    let peakConcurrentRangeFetches = 0;
    let cacheHits = 0;
    let cacheMisses = 0;
    let lruHits = 0;
    let lruMisses = 0;
    let lruBytes = 0;
    let cachedWgslBytes = 0;
    let cachedWgslEntries = 0;
    let pinnedBytes = 0;
    let pinnedCachedEntries = 0;
    let wgslCacheEvictions = 0;
    let prefetchBatches = 0;
    let prefetchShaders = 0;
    let coalescedRangeFetches = 0;
    let coalescedEntriesFetched = 0;
    let httpRequestsSavedByCoalescing = 0;
    let coalescedGapBytes = 0;
    let inFlightDeduplications = 0;
    let inFlightCount = 0;
    let wgslTextBytesRetained = 0;
    let wgslTextEntriesRetained = 0;
    let wgslTextBytesReleased = 0;
    let wgslTextReleases = 0;
    let wgslTextLazyRedecodes = 0;
    let hasBufferPack = false;
    let hasRangedPack = false;
    let pinnedUnion = null;
    const packs = {};
    const packStamps = [];
    let allPacksVersioned = true;
    for (const [name, pack] of this._packs.entries()) {
      if (typeof pack._statsVersion === 'number') {
        packStamps.push({
          pack,
          version: pack._statsVersion,
          decodedCount: typeof pack._getDecodedCount === 'function' ? pack._getDecodedCount() : 0,
        });
      } else {
        allPacksVersioned = false;
      }
      const s = pack.stats();
      totalPackBytes += sanitizeNonNegativeInt(s.byteLength, 0);
      rangeFetches += sanitizeNonNegativeInt(s.rangeFetchCount, 0);
      rangeBytesFetched += sanitizeNonNegativeInt(s.rangeBytesFetched, 0);
      rangeFetchRetries += sanitizeNonNegativeInt(s.rangeFetchRetries, 0);
      staleIndexReloads += sanitizeNonNegativeInt(s.staleIndexReloads, 0);
      activeRangeFetches += sanitizeNonNegativeInt(s.activeRangeFetches, 0);
      const packPeak = sanitizeNonNegativeInt(s.peakConcurrentRangeFetches, 0);
      if (packPeak > peakConcurrentRangeFetches) {
        peakConcurrentRangeFetches = packPeak;
      }
      cacheHits += sanitizeNonNegativeInt(s.cacheHits, 0);
      cacheMisses += sanitizeNonNegativeInt(s.cacheMisses, 0);
      lruHits += sanitizeNonNegativeInt(s.lruHits, 0);
      lruMisses += sanitizeNonNegativeInt(s.lruMisses, 0);
      lruBytes += sanitizeNonNegativeInt(s.lruBytes, 0);
      cachedWgslBytes += sanitizeNonNegativeInt(s.cachedWgslBytes, 0);
      cachedWgslEntries += sanitizeNonNegativeInt(s.cachedWgslEntries, 0);
      pinnedBytes += sanitizeNonNegativeInt(s.pinnedBytes, 0);
      pinnedCachedEntries += sanitizeNonNegativeInt(s.pinnedCachedEntries, 0);
      wgslCacheEvictions += sanitizeNonNegativeInt(s.lruEvictions, 0);
      prefetchBatches += sanitizeNonNegativeInt(s.prefetchBatches, 0);
      prefetchShaders += sanitizeNonNegativeInt(s.prefetchShaders, 0);
      coalescedRangeFetches += sanitizeNonNegativeInt(s.coalescedRangeFetches, 0);
      coalescedEntriesFetched += sanitizeNonNegativeInt(s.coalescedEntriesFetched, 0);
      httpRequestsSavedByCoalescing += sanitizeNonNegativeInt(s.httpRequestsSavedByCoalescing, 0);
      coalescedGapBytes += sanitizeNonNegativeInt(s.coalescedGapBytes, 0);
      inFlightDeduplications += sanitizeNonNegativeInt(s.inFlightCoalesced, 0);
      inFlightCount += sanitizeNonNegativeInt(s.inFlightCount, 0);
      wgslTextBytesRetained += sanitizeNonNegativeInt(s.wgslTextBytesRetained, 0);
      wgslTextEntriesRetained += sanitizeNonNegativeInt(s.wgslTextEntriesRetained, 0);
      wgslTextBytesReleased += sanitizeNonNegativeInt(s.wgslTextBytesReleased, 0);
      wgslTextReleases += sanitizeNonNegativeInt(s.wgslTextReleases, 0);
      wgslTextLazyRedecodes += sanitizeNonNegativeInt(s.wgslTextLazyRedecodes, 0);
      if (pack._pinnedHashes && pack._pinnedHashes.size > 0) {
        if (pinnedUnion === null) {
          pinnedUnion = new Set(this._pinnedHashes);
        }
        for (const key of pack._pinnedHashes) {
          pinnedUnion.add(key);
        }
      }
      if (s.mode === 'ranged') {
        hasRangedPack = true;
      } else {
        hasBufferPack = true;
      }
      packs[name] = s;
    }
    const pinnedCount = sanitizeNonNegativeInt(
      pinnedUnion !== null ? pinnedUnion.size : this._pinnedHashes.size,
      0
    );
    if (activeRangeFetches > peakConcurrentRangeFetches) {
      peakConcurrentRangeFetches = activeRangeFetches;
    }

    const mode =
      hasRangedPack && hasBufferPack
        ? 'mixed'
        : hasRangedPack
          ? 'ranged'
          : 'buffer';

    let entryCounts = this._cachedEntryCounts;
    if (entryCounts === null || this._cachedEntryCountsVersion !== this._entriesVersion) {
      const stageCounts = { vertex: 0, fragment: 0, compute: 0 };
      const dynamicStageCounts = { vertex: 0, fragment: 0, compute: 0 };
      let dynamicOverrideCount = 0;
      let dynamicPayloadBytes = 0;

      for (const [hash, entry] of this._dynamicEntries.entries()) {
        if (this._shaderEntries.has(hash)) {
          dynamicOverrideCount += 1;
        }
        dynamicPayloadBytes += entry.length;
        dynamicStageCounts[entry.stage] += 1;
        stageCounts[entry.stage] += 1;
      }

      for (const [hash, record] of this._shaderEntries.entries()) {
        if (!this._dynamicEntries.has(hash)) {
          stageCounts[record.entry.stage] += 1;
        }
      }

      const staticShaderCount = this._shaderEntries.size;
      const dynamicCount = this._dynamicEntries.size;
      const shaderCount = staticShaderCount + (dynamicCount - dynamicOverrideCount);
      entryCounts = {
        stageCounts,
        dynamicStageCounts,
        dynamicOverrideCount,
        dynamicPayloadBytes,
        staticShaderCount,
        dynamicCount,
        shaderCount,
      };
      this._cachedEntryCounts = entryCounts;
      this._cachedEntryCountsVersion = this._entriesVersion;
    }

    const totalLookups = this._stats.hits + this._stats.misses;
    const computed = {
      mode,
      packCount: this._packs.size,
      shaderCount: entryCounts.shaderCount,
      staticShaderCount: entryCounts.staticShaderCount,
      dynamicCount: entryCounts.dynamicCount,
      dynamicOverrideCount: entryCounts.dynamicOverrideCount,
      dynamicPayloadBytes: entryCounts.dynamicPayloadBytes,
      indexedMetadataCount: this._indexMeta.size,
      cachedModules,
      totalPackBytes,
      hits: this._stats.hits,
      misses: this._stats.misses,
      compiles: this._stats.compiles,
      evictions: this._stats.evictions,
      moduleLruEvictions: this._stats.moduleLruEvictions,
      maxCompiledModules: this._maxCompiledModules,
      releaseSourceAfterCompile: this._releaseSourceAfterCompile,
      wgslTextBytesRetained,
      wgslTextEntriesRetained,
      wgslTextBytesReleased,
      wgslTextReleases,
      wgslTextLazyRedecodes,
      dynamicHits: this._stats.dynamicHits,
      hitRate: totalLookups > 0 ? this._stats.hits / totalLookups : 0,
      rangeFetches,
      rangeFetchCount: rangeFetches,
      rangeBytesFetched,
      rangeFetchRetries,
      staleIndexReloads,
      activeRangeFetches,
      peakConcurrentRangeFetches,
      cacheHits,
      cacheMisses,
      cacheEvictions: wgslCacheEvictions,
      cacheEntries: cachedWgslEntries,
      cacheBytes: cachedWgslBytes,
      pinnedCount,
      pinnedBytes,
      pinnedCachedEntries,
      maxCacheBytes: this._maxCachedWgslBytes,
      maxCacheEntries: this._maxCacheEntries,
      lruHits,
      lruMisses,
      lruBytes,
      cachedWgslBytes,
      cachedWgslEntries,
      wgslCacheEvictions,
      lruEvictions: wgslCacheEvictions,
      prefetchBatches,
      prefetchCoalescedRanges: prefetchBatches,
      prefetchShaders,
      coalescedRangeFetches,
      coalescedEntriesFetched,
      httpRequestsSavedByCoalescing,
      coalescedGapBytes,
      inFlightDeduplications,
      inFlightCoalesced: inFlightDeduplications,
      inFlightCount,
      stageCounts: entryCounts.stageCounts,
      dynamicStageCounts: entryCounts.dynamicStageCounts,
      hasSubgroups: this._hasSubgroups,
      preferSubgroups: this._preferSubgroups,
      subgroupsPackActive: this._activePackMode === WGSL_PACK_VARIANT.SUBGROUPS,
      packVariant: this._activePackMode,
      subgroupsPackFallbackCount: this._subgroupsPackFallbackCount,
      packs,
    };

    if (allPacksVersioned) {
      this._cachedStats = computed;
      this._cachedStatsVersion = this._statsVersion;
      this._cachedPackStamps = packStamps;
      return this._cloneCachedStats(computed);
    }

    this._cachedStats = null;
    this._cachedStatsVersion = -1;
    this._cachedPackStamps = null;
    return {
      ...computed,
      stageCounts: { ...entryCounts.stageCounts },
      dynamicStageCounts: { ...entryCounts.dynamicStageCounts },
    };
  }
}

/**
 * Alias for `WgslPackCache` (multi-pack WGPK v1/v2 loader, bounded LRU cache,
 * hot-hash pinning, coalesced range prefetch, and WebGPU shader module cache).
 */
export const WgslPackLoader = WgslPackCache;
