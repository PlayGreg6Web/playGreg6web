'use strict';

// Bounded FIFO range-fetch semaphore, coalesced HTTP 206 Range fetcher with exponential-backoff
// retries & timeout guards, stale-index auto-reload, hot-hash WGSL LRU cache with pinning,
// and ranged pack URL loaders extracted from web/workers/wgsl_pack_loader.js
// (Wave-14 Track 5 / Issue #2356).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpkRangeFetcher), Browser/Node ESM side-effect import,
// and Node.js CommonJS (module.exports).

(function initPlayGta6WgpkRangeFetcher(root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6WgpkRangeFetcher &&
    typeof root.PlayGta6WgpkRangeFetcher.coalesceEntryRanges === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpkRangeFetcher;
    }
    return;
  }

  function resolveSiblingModule(globalKey, relPath) {
    if (root && typeof root === 'object' && root[globalKey]) {
      return root[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (root && typeof root === 'object' && root[globalKey]) {
          return root[globalKey];
        }
      } catch (_) {
        // Fall through to CommonJS require or standalone fallbacks.
      }
    }
    if (typeof require === 'function') {
      try {
        return require(relPath);
      } catch (_) {
        return null;
      }
    }
    return null;
  }

  const binMod = resolveSiblingModule('PlayGta6WgpkBinaryFormat', './wgpk_binary_format.js');
  // #2419 ranged fetch-path counters (optional: absent module = no counting).
  const fetchStatsMod = resolveSiblingModule('PlayGta6WgpkFetchStats', './wgpk_fetch_stats.js');

  // Standalone fallbacks so pure Range/FIFO/LRU helpers work even in an isolated VM
  // without sibling importScripts/require.
  const WGPK_HEADER_BYTES = binMod ? binMod.WGPK_HEADER_BYTES : 16;
  const U64_MAX = binMod ? binMod.U64_MAX : 0xffffffffffffffffn;
  const MAX_SAFE_INTEGER_BIGINT = binMod
    ? binMod.MAX_SAFE_INTEGER_BIGINT
    : BigInt(Number.MAX_SAFE_INTEGER);

  function getBinaryFormatOrThrow() {
    const mod = (root && typeof root === 'object' && root.PlayGta6WgpkBinaryFormat) || binMod;
    if (!mod) {
      throw new Error('PlayGta6WgpkBinaryFormat module is required for WGPK binary parsing');
    }
    return mod;
  }

  const sanitizeNonNegativeInt = binMod
    ? binMod.sanitizeNonNegativeInt
    : function fallbackSanitizeNonNegativeInt(value, fallback = 0) {
        if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
          return fallback;
        }
        const floored = Math.floor(value);
        return Number.isSafeInteger(floored) ? floored : Number.MAX_SAFE_INTEGER;
      };

  const normalizeSafeOffset = binMod
    ? binMod.normalizeSafeOffset
    : function fallbackNormalizeSafeOffset(value, label = 'offset') {
        if (typeof value === 'bigint') {
          if (value < 0n || value > MAX_SAFE_INTEGER_BIGINT) {
            throw new RangeError(`Invalid WGPK ${label}: ${value.toString()}`);
          }
          const num = Number(value);
          if (!Number.isSafeInteger(num) || num < 0) {
            throw new RangeError(`Invalid WGPK ${label}: ${value.toString()}`);
          }
          return num;
        }
        if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
          throw new RangeError(`Invalid WGPK ${label}: ${value}`);
        }
        return value;
      };

  const measureUtf8ByteLength =
    binMod && typeof binMod.measureUtf8ByteLength === 'function'
      ? binMod.measureUtf8ByteLength
      : function fallbackMeasureUtf8ByteLength(str) {
          if (typeof str !== 'string') {
            return 0;
          }
          const len = str.length;
          let bytes = len;
          for (let i = 0; i < len; i += 1) {
            const code = str.charCodeAt(i);
            if (code < 0x80) {
              continue;
            }
            if (code < 0x800) {
              bytes += 1;
            } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < len) {
              const next = str.charCodeAt(i + 1);
              if (next >= 0xdc00 && next <= 0xdfff) {
                bytes += 2;
                i += 1;
              } else {
                bytes += 2;
              }
            } else {
              bytes += 2;
            }
          }
          return bytes;
        };

  function computeInclusiveRangeEnd(start, length, label = 'range') {
    const end = start + length - 1;
    if (!Number.isSafeInteger(end) || end < start) {
      throw new RangeError(`WGPK ${label} [${start}..+${length}] exceeds safe integer bounds`);
    }
    return end;
  }

  const normalizeHash = binMod
    ? binMod.normalizeHash
    : function fallbackNormalizeHash(hash) {
        if (typeof hash === 'bigint') {
          if (hash < 0n || hash > U64_MAX) {
            throw new RangeError(`Shader hash out of u64 range: ${hash.toString()}`);
          }
          return hash;
        }
        if (typeof hash === 'number') {
          if (!Number.isInteger(hash) || !Number.isSafeInteger(hash) || hash < 0) {
            throw new RangeError(
              `Numeric shader hash must be a non-negative safe integer, got: ${hash}`
            );
          }
          return BigInt(hash);
        }
        if (typeof hash === 'string') {
          const trimmed = hash.trim();
          const rawHex =
            trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
          if (!/^[0-9a-fA-F]{1,16}$/.test(rawHex)) {
            throw new RangeError(`Invalid hex shader hash: ${JSON.stringify(hash)}`);
          }
          return BigInt(`0x${rawHex}`);
        }
        throw new TypeError(
          'Shader hash must be a BigInt, hex string, or non-negative safe integer'
        );
      };

  const normalizeHashIterable = binMod
    ? binMod.normalizeHashIterable
    : function fallbackNormalizeHashIterable(hashes) {
        if (hashes === undefined || hashes === null) {
          return [];
        }
        if (typeof hashes === 'string' || typeof hashes[Symbol.iterator] !== 'function') {
          throw new TypeError('hashes must be an iterable of shader hashes');
        }
        const seen = new Set();
        const keys = [];
        for (const rawHash of hashes) {
          const key = normalizeHash(rawHash);
          if (!seen.has(key)) {
            seen.add(key);
            keys.push(key);
          }
        }
        return keys;
      };

  /** Default initial byte window for HTTP 206 Range index loading (64 KiB: header + ~3,276 entries in 1 roundtrip). */
  const DEFAULT_INITIAL_RANGE_BYTES = 64 * 1024;

  /** Default upper cap for falling back to a full HTTP 200 OK buffer during ranged pack loading (256 MiB). */
  const DEFAULT_MAX_FULL_FALLBACK_BYTES = 256 * 1024 * 1024;

  /** Default bounded in-memory LRU cache budget for on-demand WGSL strings in ranged mode (32 MiB). */
  const DEFAULT_MAX_CACHED_WGSL_BYTES = 32 * 1024 * 1024;

  /** Default bounded LRU cap for compiled GPUShaderModule entries per GPUDevice (`0` / `null` = unlimited). */
  const DEFAULT_MAX_COMPILED_MODULES = 4096;

  /** Default maximum concurrent HTTP 206 Range payload fetches per ranged pack (`0` = unlimited).
   * Kept at 3 so Chrome's 6 HTTP/1.1 connections/origin budget leaves >=3 slots free for io_worker.js .rpf streaming. */
  const DEFAULT_MAX_CONCURRENT_RANGE_FETCHES = 3;

  /** Default maximum retries on transient HTTP 206 Range fetch failures (`0` = no retries). */
  const DEFAULT_MAX_RANGE_FETCH_RETRIES = 2;

  /** Default base backoff delay in milliseconds before retrying a transient Range fetch failure. */
  const DEFAULT_RANGE_RETRY_DELAY_MS = 25;

  /** Default per-request timeout in milliseconds for ranged HTTP 206 fetches (`0` = no timeout). */
  const DEFAULT_RANGE_FETCH_TIMEOUT_MS = 60000;

  /** Default maximum byte gap between nearby shaders to coalesce into a single prefetch HTTP 206 Range request (16 KiB, legacy alias). */
  const DEFAULT_PREFETCH_MAX_GAP_BYTES = 16 * 1024;

  /** Default maximum byte span for a single coalesced prefetch HTTP 206 Range request (512 KiB, legacy alias). */
  const DEFAULT_PREFETCH_MAX_SPAN_BYTES = 512 * 1024;

  /** Default maximum byte gap between nearby WGPK entries to coalesce into a single HTTP 206 Range fetch (64 KiB). */
  const DEFAULT_MAX_COALESCE_GAP_BYTES = 64 * 1024;

  /** Default maximum byte span for a single coalesced WGPK HTTP 206 Range fetch (2 MiB). */
  const DEFAULT_MAX_COALESCE_SPAN_BYTES = 2 * 1024 * 1024;

  /** Tight bounds for coalescing queued demand waiters into one HTTP 206 Range fetch (1 MiB span, <= 16 entries). */
  const DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES = 1024 * 1024;
  const DEFAULT_DEMAND_COALESCE_MAX_ENTRIES = 16;

  /** Default per-request HTTP 206 Range chunk cap (4 MiB; 0 = unlimited) so multi-MiB
   * un-collapsed 3D compute shaders stream in bounded slices without huge single-request buffers. */
  const DEFAULT_MAX_RANGE_CHUNK_BYTES = 4 * 1024 * 1024;

  /** Upper safety bound on HTTP 206 continuation chunks assembled for a single span. */
  const DEFAULT_MAX_CONTINUATION_CHUNKS = 4096;

  // ---- HTTP Range Header & Request Helpers ----

  const hasOwn = Object.prototype.hasOwnProperty;

  function isAsciiWhitespace(code) {
    return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d || code === 0x0b || code === 0x0c;
  }

  function getResponseHeader(response, headerName) {
    if (!response || !response.headers) {
      return null;
    }
    const headers = response.headers;
    if (typeof headers.get === 'function') {
      const val = headers.get(headerName);
      return val === undefined ? null : val;
    }
    if (hasOwn.call(headers, headerName)) {
      const direct = headers[headerName];
      return direct === undefined || direct === null ? null : String(direct);
    }
    const target = headerName.toLowerCase();
    if (target !== headerName && hasOwn.call(headers, target)) {
      const lowerDirect = headers[target];
      return lowerDirect === undefined || lowerDirect === null ? null : String(lowerDirect);
    }
    for (const k in headers) {
      if (hasOwn.call(headers, k) && k.toLowerCase() === target) {
        const v = headers[k];
        return v === undefined || v === null ? null : String(v);
      }
    }
    return null;
  }

  function normalizeHeaderString(value) {
    if (typeof value !== 'string') {
      return null;
    }
    const len = value.length;
    if (len === 0) {
      return null;
    }
    if (!isAsciiWhitespace(value.charCodeAt(0)) && !isAsciiWhitespace(value.charCodeAt(len - 1))) {
      return value;
    }
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : null;
  }

  function parseNonNegativeInt(raw) {
    if (raw === null || raw === undefined) {
      return null;
    }
    if (typeof raw === 'number') {
      return Number.isSafeInteger(raw) && raw >= 0 ? raw : null;
    }
    const str = typeof raw === 'string' ? raw : String(raw);
    const len = str.length;
    let start = 0;
    let end = len;
    while (start < end && isAsciiWhitespace(str.charCodeAt(start))) {
      start += 1;
    }
    while (end > start && isAsciiWhitespace(str.charCodeAt(end - 1))) {
      end -= 1;
    }
    if (start >= end) {
      return null;
    }
    let val = 0;
    for (let i = start; i < end; i += 1) {
      const d = str.charCodeAt(i) - 48;
      if (d < 0 || d > 9) {
        return null;
      }
      val = val * 10 + d;
      if (val > Number.MAX_SAFE_INTEGER) {
        return null;
      }
    }
    return Number.isSafeInteger(val) ? val : null;
  }

  function parseContentRange(headerValue) {
    if (typeof headerValue !== 'string') {
      return null;
    }
    const len = headerValue.length;
    let i = 0;
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    // Match case-insensitive "bytes"
    if (i + 6 > len) {
      return null;
    }
    const c0 = headerValue.charCodeAt(i) | 32;
    const c1 = headerValue.charCodeAt(i + 1) | 32;
    const c2 = headerValue.charCodeAt(i + 2) | 32;
    const c3 = headerValue.charCodeAt(i + 3) | 32;
    const c4 = headerValue.charCodeAt(i + 4) | 32;
    if (c0 !== 98 || c1 !== 121 || c2 !== 116 || c3 !== 101 || c4 !== 115) {
      return null;
    }
    i += 5;
    if (i >= len || !isAsciiWhitespace(headerValue.charCodeAt(i))) {
      return null;
    }
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    // Parse start digits
    const startBegin = i;
    let start = 0;
    while (i < len) {
      const d = headerValue.charCodeAt(i) - 48;
      if (d < 0 || d > 9) break;
      start = start * 10 + d;
      if (start > Number.MAX_SAFE_INTEGER) return null;
      i += 1;
    }
    if (i === startBegin || i >= len || headerValue.charCodeAt(i) !== 45) {
      // '-'
      return null;
    }
    i += 1;
    // Parse end digits
    const endBegin = i;
    let end = 0;
    while (i < len) {
      const d = headerValue.charCodeAt(i) - 48;
      if (d < 0 || d > 9) break;
      end = end * 10 + d;
      if (end > Number.MAX_SAFE_INTEGER) return null;
      i += 1;
    }
    if (i === endBegin || i >= len || headerValue.charCodeAt(i) !== 47) {
      // '/'
      return null;
    }
    i += 1;
    // Parse total ('*' or digits)
    let total = null;
    if (i < len && headerValue.charCodeAt(i) === 42) {
      // '*'
      i += 1;
    } else {
      const totalBegin = i;
      let t = 0;
      while (i < len) {
        const d = headerValue.charCodeAt(i) - 48;
        if (d < 0 || d > 9) break;
        t = t * 10 + d;
        if (t > Number.MAX_SAFE_INTEGER) return null;
        i += 1;
      }
      if (i === totalBegin) {
        return null;
      }
      total = t;
    }
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    if (i !== len) {
      return null;
    }
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end < start ||
      (total !== null && (!Number.isSafeInteger(total) || total <= end))
    ) {
      return null;
    }
    return { start, end, total };
  }

  function parseContentRangeTotal(headerValue) {
    if (typeof headerValue !== 'string') {
      return null;
    }
    const satisfied = parseContentRange(headerValue);
    if (satisfied) {
      return satisfied.total;
    }
    const len = headerValue.length;
    let i = 0;
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    if (i + 8 > len) {
      return null;
    }
    if (
      (headerValue.charCodeAt(i) | 32) !== 98 ||
      (headerValue.charCodeAt(i + 1) | 32) !== 121 ||
      (headerValue.charCodeAt(i + 2) | 32) !== 116 ||
      (headerValue.charCodeAt(i + 3) | 32) !== 101 ||
      (headerValue.charCodeAt(i + 4) | 32) !== 115
    ) {
      return null;
    }
    i += 5;
    if (i >= len || !isAsciiWhitespace(headerValue.charCodeAt(i))) {
      return null;
    }
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    if (i + 2 >= len || headerValue.charCodeAt(i) !== 42 || headerValue.charCodeAt(i + 1) !== 47) {
      return null;
    }
    i += 2;
    const totalBegin = i;
    let total = 0;
    while (i < len) {
      const d = headerValue.charCodeAt(i) - 48;
      if (d < 0 || d > 9) break;
      total = total * 10 + d;
      if (total > Number.MAX_SAFE_INTEGER) return null;
      i += 1;
    }
    if (i === totalBegin) {
      return null;
    }
    while (i < len && isAsciiWhitespace(headerValue.charCodeAt(i))) {
      i += 1;
    }
    if (i !== len) {
      return null;
    }
    return Number.isSafeInteger(total) && total >= 0 ? total : null;
  }

  function mergeRequestInit(baseInit, overrides = {}) {
    const hasBase = Boolean(baseInit && typeof baseInit === 'object');
    const overrideHeaders = overrides && overrides.headers ? overrides.headers : null;

    // Fast path: no baseInit headers (99% of ranged fetches pass undefined or { signal }).
    if (!hasBase || !baseInit.headers) {
      const init = hasBase ? { ...baseInit } : {};
      if (overrides.method !== undefined) {
        init.method = overrides.method;
      }
      if (overrides.cache !== undefined && init.cache === undefined) {
        init.cache = overrides.cache;
      }
      if (overrideHeaders) {
        const mergedHeaders = {};
        let hasAnyHeader = false;
        for (const key in overrideHeaders) {
          if (hasOwn.call(overrideHeaders, key)) {
            mergedHeaders[key] = overrideHeaders[key];
            hasAnyHeader = true;
          }
        }
        if (hasAnyHeader) {
          init.headers = mergedHeaders;
        }
      }
      return init;
    }

    const init = { ...baseInit };
    const mergedHeaders = {};
    let headerCount = 0;

    if (typeof init.headers.forEach === 'function') {
      init.headers.forEach((value, key) => {
        mergedHeaders[key] = value;
        headerCount += 1;
      });
    } else if (Array.isArray(init.headers)) {
      for (let i = 0; i < init.headers.length; i += 1) {
        const pair = init.headers[i];
        if (Array.isArray(pair) && pair.length >= 2) {
          mergedHeaders[String(pair[0])] = String(pair[1]);
          headerCount += 1;
        }
      }
    } else if (typeof init.headers === 'object') {
      const rawH = init.headers;
      for (const key in rawH) {
        if (hasOwn.call(rawH, key)) {
          mergedHeaders[key] = rawH[key];
          headerCount += 1;
        }
      }
    }

    if (overrideHeaders) {
      for (const key in overrideHeaders) {
        if (!hasOwn.call(overrideHeaders, key)) continue;
        // Remove any existing header with the same case-insensitive name before setting.
        const lower = key.toLowerCase();
        for (const existingKey in mergedHeaders) {
          if (hasOwn.call(mergedHeaders, existingKey) && existingKey.toLowerCase() === lower) {
            delete mergedHeaders[existingKey];
          }
        }
        mergedHeaders[key] = overrideHeaders[key];
        headerCount += 1;
      }
    }

    if (overrides.method !== undefined) {
      init.method = overrides.method;
    }
    if (overrides.cache !== undefined && init.cache === undefined) {
      init.cache = overrides.cache;
    }
    if (headerCount > 0) {
      init.headers = mergedHeaders;
    }
    return init;
  }

  function resolveFetchAndOptions(fetchImplOrOptions, maybeOptions, fallbackFetch) {
    let options;
    let fetcher;
    if (typeof fetchImplOrOptions === 'function') {
      fetcher = fetchImplOrOptions;
      options = maybeOptions && typeof maybeOptions === 'object' ? maybeOptions : {};
    } else {
      options =
        fetchImplOrOptions && typeof fetchImplOrOptions === 'object' ? fetchImplOrOptions : {};
      fetcher = options.fetch ?? fallbackFetch ?? globalThis.fetch;
    }
    return { fetcher, options };
  }

  // ---- Option Validators ----

  function validateNonNegInt(value, defaultValue, label) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(`${label} must be a non-negative integer, got: ${value}`);
    }
    return value;
  }

  function validateMaxCachedWgslBytes(value, defaultValue = DEFAULT_MAX_CACHED_WGSL_BYTES) {
    return validateNonNegInt(value, defaultValue, 'maxCachedWgslBytes');
  }

  function resolveMaxCacheBytes(options, defaultValue = DEFAULT_MAX_CACHED_WGSL_BYTES) {
    if (options && options.maxCacheBytes !== undefined) {
      return validateNonNegInt(options.maxCacheBytes, defaultValue, 'maxCacheBytes');
    }
    return validateMaxCachedWgslBytes(
      options ? options.maxCachedWgslBytes : undefined,
      defaultValue
    );
  }

  function validateMaxCacheEntries(value, defaultValue = null) {
    return validateNonNegInt(value, defaultValue, 'maxCacheEntries');
  }

  function validateMaxCompiledModules(value, defaultValue = DEFAULT_MAX_COMPILED_MODULES) {
    if (value === undefined) {
      return defaultValue;
    }
    if (value === null || value === 0) {
      return null;
    }
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(
        `maxCompiledModules must be a non-negative integer or null, got: ${value}`
      );
    }
    return value;
  }

  function validateReleaseSourceAfterCompile(value, defaultValue = 'auto') {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (value === true || value === false || value === 'auto') {
      return value;
    }
    throw new TypeError(
      `releaseSourceAfterCompile must be true, false, or 'auto', got: ${JSON.stringify(value)}`
    );
  }

  function validateInitialRangeBytes(value, defaultValue = DEFAULT_INITIAL_RANGE_BYTES) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < WGPK_HEADER_BYTES) {
      throw new RangeError(
        `initialRangeBytes must be an integer >= ${WGPK_HEADER_BYTES}, got: ${value}`
      );
    }
    return value;
  }

  function validateStreamThresholdBytes(value, defaultValue = 0) {
    return validateNonNegInt(value, defaultValue, 'streamThresholdBytes');
  }

  function validateMaxFullFallbackBytes(value, defaultValue = DEFAULT_MAX_FULL_FALLBACK_BYTES) {
    return validateNonNegInt(value, defaultValue, 'maxFullFallbackBytes');
  }

  function validateMaxRangeChunkBytes(value, defaultValue = DEFAULT_MAX_RANGE_CHUNK_BYTES) {
    return validateNonNegInt(value, defaultValue, 'maxRangeChunkBytes');
  }

  function validateMaxConcurrentRangeFetches(
    value,
    defaultValue = DEFAULT_MAX_CONCURRENT_RANGE_FETCHES
  ) {
    return validateNonNegInt(value, defaultValue, 'maxConcurrentRangeFetches');
  }

  function validateMaxRangeFetchRetries(
    value,
    defaultValue = DEFAULT_MAX_RANGE_FETCH_RETRIES
  ) {
    return validateNonNegInt(value, defaultValue, 'maxRangeFetchRetries');
  }

  function validateRangeRetryDelayMs(value, defaultValue = DEFAULT_RANGE_RETRY_DELAY_MS) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(
        `rangeRetryDelayMs must be a non-negative finite number, got: ${value}`
      );
    }
    return value;
  }

  function validateRangeFetchTimeoutMs(value, defaultValue = DEFAULT_RANGE_FETCH_TIMEOUT_MS) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(
        `rangeFetchTimeoutMs must be a non-negative finite number, got: ${value}`
      );
    }
    return value;
  }

  function validateSleepFn(value, defaultValue = null) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'function') {
      throw new TypeError('sleepFn must be a function');
    }
    return value;
  }

  function validatePrefetchMaxGapBytes(value, defaultValue = DEFAULT_MAX_COALESCE_GAP_BYTES) {
    return validateNonNegInt(value, defaultValue, 'prefetchMaxGapBytes');
  }

  function resolvePrefetchMaxGapBytes(options, defaultValue = DEFAULT_MAX_COALESCE_GAP_BYTES) {
    if (!options || typeof options !== 'object') {
      return defaultValue;
    }
    if (options.maxCoalesceGapBytes !== undefined) {
      return validateNonNegInt(options.maxCoalesceGapBytes, defaultValue, 'maxCoalesceGapBytes');
    }
    if (options.maxGapBytes !== undefined) {
      return validatePrefetchMaxGapBytes(options.maxGapBytes, defaultValue);
    }
    return validatePrefetchMaxGapBytes(options.prefetchMaxGapBytes, defaultValue);
  }

  function validatePrefetchMaxSpanBytes(value, defaultValue = DEFAULT_MAX_COALESCE_SPAN_BYTES) {
    if (value === undefined || value === null) {
      return defaultValue;
    }
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
      throw new RangeError(`prefetchMaxSpanBytes must be a positive integer, got: ${value}`);
    }
    return value;
  }

  function resolvePrefetchMaxSpanBytes(options, defaultValue = DEFAULT_MAX_COALESCE_SPAN_BYTES) {
    if (!options || typeof options !== 'object') {
      return defaultValue;
    }
    if (options.maxCoalesceSpanBytes !== undefined) {
      const val = options.maxCoalesceSpanBytes;
      if (val === null) {
        return defaultValue;
      }
      if (typeof val !== 'number' || !Number.isSafeInteger(val) || val < 1) {
        throw new RangeError(`maxCoalesceSpanBytes must be a positive integer, got: ${val}`);
      }
      return val;
    }
    if (options.maxSpanBytes !== undefined) {
      return validatePrefetchMaxSpanBytes(options.maxSpanBytes, defaultValue);
    }
    return validatePrefetchMaxSpanBytes(options.prefetchMaxSpanBytes, defaultValue);
  }

  // ---- Range Coalescing ----

  /**
   * Pure helper: sort WGPK entry descriptors by ascending byte offset and coalesce
   * adjacent/nearby ranges within `maxCoalesceGapBytes` (default 64 KiB) and
   * `maxCoalesceSpanBytes` (default 2 MiB) into merged HTTP `206 Range` spans.
   *
   * Zero-length entries are skipped (no HTTP Range fetch needed). A single entry whose
   * length exceeds `maxCoalesceSpanBytes` is emitted in its own exact single-entry span
   * so it can still be fetched intact. Does not mutate the caller's `entries` collection.
   *
   * @param {Iterable<{ offset?: number, start?: number, length?: number, end?: number }>} entries
   * @param {{
   *   maxCoalesceGapBytes?: number,
   *   maxGapBytes?: number,
   *   prefetchMaxGapBytes?: number,
   *   maxCoalesceSpanBytes?: number,
   *   maxSpanBytes?: number,
   *   prefetchMaxSpanBytes?: number,
   * }} [options]
   * @returns {Array<{
   *   start: number,
   *   end: number,
   *   rangeEnd: number,
   *   spanBytes: number,
   *   payloadBytes: number,
   *   gapBytes: number,
   *   entries: Array<object>,
   * }>}
   */
  function normalizeCoalesceEntry(entry, idx) {
    if (!entry || typeof entry !== 'object') {
      throw new TypeError(
        `Entry at index ${idx} must be an object with offset/start and length/end`
      );
    }
    const rawStartInput = entry.offset !== undefined ? entry.offset : entry.start;
    const rawStart = normalizeSafeOffset(rawStartInput, `entry[${idx}] byte offset`);

    let length;
    let end;
    if (entry.length !== undefined) {
      length = normalizeSafeOffset(entry.length, `entry[${idx}] byte length`);
      end = rawStart + length;
    } else if (entry.end !== undefined) {
      end = normalizeSafeOffset(entry.end, `entry[${idx}] byte end`);
      if (end < rawStart) {
        throw new RangeError(`Entry at index ${idx} has invalid byte end: ${entry.end}`);
      }
      length = end - rawStart;
    } else {
      throw new RangeError(`Entry at index ${idx} must specify length or end`);
    }

    if (!Number.isSafeInteger(end)) {
      throw new RangeError(
        `Entry at index ${idx} byte range [${rawStart}..+${length}] exceeds safe integer bounds`
      );
    }

    if (length === 0) {
      return null;
    }
    return { start: rawStart, end, length, entry };
  }

  function coalesceEntryRanges(entries, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const maxGapBytes = resolvePrefetchMaxGapBytes(opts, DEFAULT_MAX_COALESCE_GAP_BYTES);
    const maxSpanBytes = resolvePrefetchMaxSpanBytes(opts, DEFAULT_MAX_COALESCE_SPAN_BYTES);

    if (entries === undefined || entries === null) {
      return [];
    }
    if (typeof entries === 'string' || typeof entries[Symbol.iterator] !== 'function') {
      throw new TypeError('entries must be an iterable of WGPK entry ranges');
    }

    const normalized = [];
    let isSorted = true;
    let prevStart = -1;
    let prevEnd = -1;

    if (Array.isArray(entries)) {
      for (let idx = 0; idx < entries.length; idx += 1) {
        const item = normalizeCoalesceEntry(entries[idx], idx);
        if (item !== null) {
          if (isSorted && normalized.length > 0) {
            if (item.start < prevStart || (item.start === prevStart && item.end < prevEnd)) {
              isSorted = false;
            }
          }
          prevStart = item.start;
          prevEnd = item.end;
          normalized.push(item);
        }
      }
    } else {
      let idx = 0;
      for (const entry of entries) {
        const item = normalizeCoalesceEntry(entry, idx);
        if (item !== null) {
          if (isSorted && normalized.length > 0) {
            if (item.start < prevStart || (item.start === prevStart && item.end < prevEnd)) {
              isSorted = false;
            }
          }
          prevStart = item.start;
          prevEnd = item.end;
          normalized.push(item);
        }
        idx += 1;
      }
    }

    if (normalized.length === 0) {
      return [];
    }

    if (normalized.length > 1 && !isSorted) {
      normalized.sort((a, b) =>
        a.start < b.start ? -1 : a.start > b.start ? 1 : a.end < b.end ? -1 : a.end > b.end ? 1 : 0
      );
    }

    const spans = [];
    let current = {
      start: normalized[0].start,
      end: normalized[0].end,
      rangeEnd: normalized[0].end - 1,
      spanBytes: normalized[0].length,
      payloadBytes: normalized[0].length,
      gapBytes: 0,
      entries: [normalized[0].entry],
    };

    for (let i = 1; i < normalized.length; i += 1) {
      const item = normalized[i];
      const gap = item.start > current.end ? item.start - current.end : 0;
      const proposedEnd = item.end > current.end ? item.end : current.end;
      const proposedSpan = proposedEnd - current.start;
      const isContained = item.start >= current.start && item.end <= current.end;

      if (gap <= maxGapBytes && (proposedSpan <= maxSpanBytes || isContained)) {
        current.end = proposedEnd;
        current.rangeEnd = proposedEnd - 1;
        current.spanBytes = proposedSpan;
        current.payloadBytes += item.length;
        current.gapBytes += gap;
        current.entries.push(item.entry);
      } else {
        spans.push(current);
        current = {
          start: item.start,
          end: item.end,
          rangeEnd: item.end - 1,
          spanBytes: item.length,
          payloadBytes: item.length,
          gapBytes: 0,
          entries: [item.entry],
        };
      }
    }
    spans.push(current);

    return spans;
  }

  // ---- Abort, Exponential Backoff, & HTTP 206 Range Fetch ----

  function createAbortError(signal) {
    if (signal && signal.reason instanceof Error) {
      return signal.reason;
    }
    const err = new Error('The operation was aborted.');
    err.name = 'AbortError';
    err.code = 'ABORT_ERR';
    return err;
  }

  function defaultSleep(ms, signal = null, secondarySignal = null) {
    if (signal && signal.aborted) {
      return Promise.reject(createAbortError(signal));
    }
    if (secondarySignal && secondarySignal.aborted) {
      return Promise.reject(createAbortError(secondarySignal));
    }
    if (ms <= 0) {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      let onAbortPrimary = null;
      let onAbortSecondary = null;
      const cleanup = () => {
        if (signal && onAbortPrimary && typeof signal.removeEventListener === 'function') {
          signal.removeEventListener('abort', onAbortPrimary);
        }
        if (
          secondarySignal &&
          onAbortSecondary &&
          typeof secondarySignal.removeEventListener === 'function'
        ) {
          secondarySignal.removeEventListener('abort', onAbortSecondary);
        }
        onAbortPrimary = null;
        onAbortSecondary = null;
      };
      const timer = setTimeout(() => {
        cleanup();
        resolve();
      }, ms);
      if (signal && typeof signal.addEventListener === 'function') {
        onAbortPrimary = () => {
          clearTimeout(timer);
          cleanup();
          reject(createAbortError(signal));
        };
        signal.addEventListener('abort', onAbortPrimary, { once: true });
      }
      if (
        secondarySignal &&
        secondarySignal !== signal &&
        typeof secondarySignal.addEventListener === 'function'
      ) {
        onAbortSecondary = () => {
          clearTimeout(timer);
          cleanup();
          reject(createAbortError(secondarySignal));
        };
        secondarySignal.addEventListener('abort', onAbortSecondary, { once: true });
      }
    });
  }

  function computeRangeRetryDelayMs(baseDelayMs, attemptIndex) {
    if (baseDelayMs <= 0) {
      return 0;
    }
    const factor = 1 << Math.min(attemptIndex, 4);
    return baseDelayMs * factor;
  }

  function cancelResponseBodyBestEffort(response) {
    if (response && response.body && typeof response.body.cancel === 'function') {
      try {
        const cancelResult = response.body.cancel();
        if (cancelResult && typeof cancelResult.catch === 'function') {
          cancelResult.catch(() => {});
        }
      } catch (_) {
        // Best-effort cancellation of response body.
      }
    }
  }

  function isRetryableRangeFetchError(err, fetchInit) {
    if (fetchInit && fetchInit.signal && fetchInit.signal.aborted) {
      return false;
    }
    if (!err) {
      return false;
    }
    if (err.code === 'WGPK_RANGE_FETCH_TIMEOUT') {
      return true;
    }
    if (err.name === 'AbortError' || err.code === 'ABORT_ERR') {
      return false;
    }
    if (
      err.code === 'WGPK_FULL_FALLBACK_REJECTED' ||
      err.code === 'WGPK_INVALID_CONTENT_RANGE'
    ) {
      return false;
    }
    if (err.name === 'AssertionError' || err.code === 'ERR_ASSERTION') {
      return false;
    }
    if (err instanceof RangeError) {
      return false;
    }
    if (typeof err.httpStatus === 'number') {
      const status = err.httpStatus;
      return status === 429 || status === 408 || (status >= 500 && status <= 599);
    }
    // Network / transport errors thrown by fetch() or response.arrayBuffer()
    // (e.g. TypeError: Failed to fetch, ECONNRESET, premature connection close).
    return true;
  }

  async function fetchRangeChunk(fetcher, url, start, end, fetchInit, rangeOptions = {}) {
    const safeStart = normalizeSafeOffset(start, 'HTTP range start');
    const safeEnd = normalizeSafeOffset(end, 'HTTP range end');
    if (safeEnd < safeStart) {
      throw new RangeError(`Invalid HTTP byte range: bytes=${safeStart}-${safeEnd}`);
    }
    const callerSignal = fetchInit && fetchInit.signal ? fetchInit.signal : null;
    const lifecycleSignal =
      rangeOptions && rangeOptions.lifecycleSignal ? rangeOptions.lifecycleSignal : null;
    if (callerSignal && callerSignal.aborted) {
      throw createAbortError(callerSignal);
    }
    if (lifecycleSignal && lifecycleSignal.aborted) {
      throw createAbortError(lifecycleSignal);
    }
    const rangeHeader = `bytes=${safeStart}-${safeEnd}`;
    const timeoutMs =
      rangeOptions &&
      typeof rangeOptions.timeoutMs === 'number' &&
      Number.isFinite(rangeOptions.timeoutMs) &&
      rangeOptions.timeoutMs > 0
        ? rangeOptions.timeoutMs
        : 0;

    let timeoutId = null;
    let guardController = null;
    let onCallerAbort = null;
    let onLifecycleAbort = null;
    let aborted = false;
    let timedOut = false;
    const requestInit = mergeRequestInit(fetchInit, {
      cache: 'no-store',
      headers: { Range: rangeHeader },
    });

    const runFetch = async () => {
      const response = await fetcher(url, requestInit);
      if (aborted) {
        cancelResponseBodyBestEffort(response);
        throw createAbortError(
          lifecycleSignal && lifecycleSignal.aborted ? lifecycleSignal : null
        );
      }
      if (!response || (!response.ok && response.status !== 206)) {
        cancelResponseBodyBestEffort(response);
        const status = response ? response.status : 'unknown';
        const statusText = response && response.statusText ? ` ${response.statusText}` : '';
        const err = new Error(
          `Failed to fetch WGSL pack range (${rangeHeader}) from "${url}": HTTP ${status}${statusText}`
        );
        err.httpStatus = response && typeof response.status === 'number' ? response.status : 0;
        err.etag = normalizeHeaderString(getResponseHeader(response, 'etag'));
        err.lastModified = normalizeHeaderString(getResponseHeader(response, 'last-modified'));
        err.contentRangeTotal = parseContentRangeTotal(
          getResponseHeader(response, 'content-range')
        );
        throw err;
      }

      const rawContentRange = normalizeHeaderString(getResponseHeader(response, 'content-range'));
      const contentRange = rawContentRange !== null ? parseContentRange(rawContentRange) : null;
      const contentLength = parseNonNegativeInt(getResponseHeader(response, 'content-length'));
      const etag = normalizeHeaderString(getResponseHeader(response, 'etag'));
      const lastModified = normalizeHeaderString(getResponseHeader(response, 'last-modified'));

      if (response.status === 206 && rawContentRange !== null && contentRange === null) {
        cancelResponseBodyBestEffort(response);
        const err = new Error(
          `WGSL pack range request (${rangeHeader}) from "${url}" received malformed Content-Range header: "${rawContentRange}"`
        );
        err.httpStatus = 206;
        err.code = 'WGPK_INVALID_CONTENT_RANGE';
        err.contentRangeHeader = rawContentRange;
        err.etag = etag;
        err.lastModified = lastModified;
        throw err;
      }

      if (response.status !== 206) {
        const requirePartial = Boolean(rangeOptions && rangeOptions.requirePartialContent === true);
        const maxFullFallbackBytes =
          rangeOptions && typeof rangeOptions.maxFullFallbackBytes === 'number'
            ? rangeOptions.maxFullFallbackBytes
            : DEFAULT_MAX_FULL_FALLBACK_BYTES;
        const exceedsCap =
          maxFullFallbackBytes > 0 &&
          contentLength !== null &&
          contentLength > maxFullFallbackBytes;
        if (requirePartial || exceedsCap) {
          cancelResponseBodyBestEffort(response);
          const sizeDetail = contentLength !== null ? `${contentLength} bytes` : 'unknown size';
          const err = new Error(
            `WGSL pack range request (${rangeHeader}) from "${url}" received HTTP ${response.status} (${sizeDetail}) instead of 206 Partial Content; refusing full-pack buffer fallback`
          );
          err.httpStatus = response.status;
          err.code = 'WGPK_FULL_FALLBACK_REJECTED';
          err.contentLength = contentLength;
          err.etag = etag;
          err.lastModified = lastModified;
          throw err;
        }
      }

      let bytes;
      if (
        response.status !== 206 &&
        contentLength === null &&
        response.body &&
        typeof response.body.getReader === 'function'
      ) {
        const maxFullFallbackBytes =
          rangeOptions && typeof rangeOptions.maxFullFallbackBytes === 'number'
            ? rangeOptions.maxFullFallbackBytes
            : DEFAULT_MAX_FULL_FALLBACK_BYTES;
        if (maxFullFallbackBytes > 0) {
          const reader = response.body.getReader();
          const chunks = [];
          let totalRead = 0;
          try {
            for (;;) {
              const step = await reader.read();
              if (!step || step.done) {
                break;
              }
              const chunkVal = step.value;
              if (!chunkVal || chunkVal.byteLength === 0) {
                continue;
              }
              const u8 =
                chunkVal instanceof Uint8Array
                  ? chunkVal
                  : new Uint8Array(chunkVal.buffer, chunkVal.byteOffset || 0, chunkVal.byteLength);
              totalRead += u8.byteLength;
              if (totalRead > maxFullFallbackBytes) {
                try {
                  const cancelRes = reader.cancel();
                  if (cancelRes && typeof cancelRes.catch === 'function') {
                    cancelRes.catch(() => {});
                  }
                } catch (_) {
                  // Best-effort cancellation of oversized chunked 200 OK body.
                }
                const err = new Error(
                  `WGSL pack range request (${rangeHeader}) from "${url}" received HTTP ${response.status} (> ${maxFullFallbackBytes} bytes streamed) instead of 206 Partial Content; refusing full-pack buffer fallback`
                );
                err.httpStatus = response.status;
                err.code = 'WGPK_FULL_FALLBACK_REJECTED';
                err.contentLength = null;
                err.etag = etag;
                err.lastModified = lastModified;
                throw err;
              }
              chunks.push(u8);
            }
          } finally {
            if (typeof reader.releaseLock === 'function') {
              try {
                reader.releaseLock();
              } catch (_) {
                // Ignore lock release errors after cancel.
              }
            }
          }
          if (chunks.length === 0) {
            bytes = new Uint8Array(0);
          } else if (chunks.length === 1) {
            bytes = chunks[0];
          } else {
            bytes = new Uint8Array(totalRead);
            let writeOff = 0;
            for (let i = 0; i < chunks.length; i += 1) {
              bytes.set(chunks[i], writeOff);
              writeOff += chunks[i].byteLength;
            }
          }
        } else {
          const buffer = await response.arrayBuffer();
          bytes = new Uint8Array(buffer);
        }
      } else {
        const buffer = await response.arrayBuffer();
        bytes = new Uint8Array(buffer);
      }
      const totalSize =
        contentRange && contentRange.total !== null
          ? contentRange.total
          : response.status === 200
            ? contentLength !== null
              ? contentLength
              : bytes.byteLength
            : null;

      return {
        status: response.status,
        bytes,
        contentRange,
        contentLength,
        etag,
        lastModified,
        totalSize,
      };
    };

    if (timeoutMs <= 0 && !lifecycleSignal) {
      return runFetch();
    }

    const needsCombinedController =
      typeof AbortController === 'function' &&
      (timeoutMs > 0 || (callerSignal && lifecycleSignal && lifecycleSignal !== callerSignal));

    if (needsCombinedController) {
      guardController = new AbortController();
      requestInit.signal = guardController.signal;
    } else if (lifecycleSignal && !callerSignal) {
      requestInit.signal = lifecycleSignal;
    }

    const guardPromise = new Promise((_, reject) => {
      if (guardController && callerSignal && typeof callerSignal.addEventListener === 'function') {
        onCallerAbort = () => {
          try {
            guardController.abort(callerSignal.reason);
          } catch (_) {
            guardController.abort();
          }
        };
        callerSignal.addEventListener('abort', onCallerAbort, { once: true });
      }
      if (
        lifecycleSignal &&
        lifecycleSignal !== callerSignal &&
        typeof lifecycleSignal.addEventListener === 'function'
      ) {
        onLifecycleAbort = () => {
          aborted = true;
          const abortErr = createAbortError(lifecycleSignal);
          if (guardController) {
            try {
              guardController.abort(lifecycleSignal.reason);
            } catch (_) {
              guardController.abort();
            }
          }
          reject(abortErr);
        };
        lifecycleSignal.addEventListener('abort', onLifecycleAbort, { once: true });
      }
      if (timeoutMs > 0) {
        timeoutId = setTimeout(() => {
          timedOut = true;
          aborted = true;
          const err = new Error(
            `WGSL pack range request (${rangeHeader}) from "${url}" timed out after ${timeoutMs}ms`
          );
          err.name = 'TimeoutError';
          err.code = 'WGPK_RANGE_FETCH_TIMEOUT';
          if (guardController) {
            try {
              guardController.abort(err);
            } catch (_) {
              // Ignore AbortController abort errors.
            }
          }
          reject(err);
        }, timeoutMs);
      }
    });
    // Suppress unhandled rejection if fetchExecution rejects synchronously before race settles.
    guardPromise.catch(() => {});

    const fetchExecution = runFetch();
    // Suppress unhandled rejection if timeout/abort fires before fetchExecution settles.
    fetchExecution.catch(() => {});

    try {
      return await Promise.race([fetchExecution, guardPromise]);
    } catch (err) {
      if (
        timedOut &&
        (!callerSignal || !callerSignal.aborted) &&
        (!lifecycleSignal || !lifecycleSignal.aborted)
      ) {
        const timeoutErr = new Error(
          `WGSL pack range request (${rangeHeader}) from "${url}" timed out after ${timeoutMs}ms`
        );
        timeoutErr.name = 'TimeoutError';
        timeoutErr.code = 'WGPK_RANGE_FETCH_TIMEOUT';
        throw timeoutErr;
      }
      throw err;
    } finally {
      if (timeoutId !== null) {
        clearTimeout(timeoutId);
        timeoutId = null;
      }
      if (callerSignal && onCallerAbort && typeof callerSignal.removeEventListener === 'function') {
        callerSignal.removeEventListener('abort', onCallerAbort);
      }
      if (
        lifecycleSignal &&
        onLifecycleAbort &&
        typeof lifecycleSignal.removeEventListener === 'function'
      ) {
        lifecycleSignal.removeEventListener('abort', onLifecycleAbort);
      }
      onCallerAbort = null;
      onLifecycleAbort = null;
      guardController = null;
    }
  }

  async function fetchRangeChunkWithRetry(fetcher, url, start, end, fetchInit, retryOptions = {}) {
    const maxRetries = validateMaxRangeFetchRetries(retryOptions.maxRangeFetchRetries);
    const baseDelayMs = validateRangeRetryDelayMs(retryOptions.rangeRetryDelayMs);
    const customSleep = validateSleepFn(retryOptions.sleepFn);
    const onAttempt = typeof retryOptions.onAttempt === 'function' ? retryOptions.onAttempt : null;
    const onRetry = typeof retryOptions.onRetry === 'function' ? retryOptions.onRetry : null;
    const rangeOptions = {
      maxFullFallbackBytes: validateMaxFullFallbackBytes(retryOptions.maxFullFallbackBytes),
      requirePartialContent: Boolean(retryOptions.requirePartialContent === true),
      timeoutMs: validateRangeFetchTimeoutMs(retryOptions.rangeFetchTimeoutMs),
    };
    const signal = fetchInit && fetchInit.signal ? fetchInit.signal : null;

    let attempt = 0;
    for (;;) {
      if (signal && signal.aborted) {
        throw createAbortError(signal);
      }
      if (onAttempt) {
        onAttempt();
      }
      try {
        return await fetchRangeChunk(fetcher, url, start, end, fetchInit, rangeOptions);
      } catch (err) {
        if (attempt >= maxRetries || !isRetryableRangeFetchError(err, fetchInit)) {
          throw err;
        }
        if (onRetry) {
          onRetry(err, attempt);
        }
        const delayMs = computeRangeRetryDelayMs(baseDelayMs, attempt);
        attempt += 1;
        if (customSleep) {
          await customSleep(delayMs, signal);
        } else {
          await defaultSleep(delayMs, signal);
        }
        if (signal && signal.aborted) {
          throw createAbortError(signal);
        }
      }
    }
  }

  // ---- Bounded FIFO Range-Fetch Semaphore (Pack-Bound + Standalone Class) ----

  /** Graphics stages (VERTEX=1, FRAGMENT=2) take the 'ahead' semaphore lane ahead of compute (3). */
  const SHADER_STAGE_VERTEX = binMod && binMod.SHADER_STAGE ? binMod.SHADER_STAGE.VERTEX : 1;
  const SHADER_STAGE_FRAGMENT = binMod && binMod.SHADER_STAGE ? binMod.SHADER_STAGE.FRAGMENT : 2;
  const AHEAD_LANE_FETCH_OPTS = Object.freeze({ ahead: true });

  function isGraphicsAheadStage(stageCode) {
    return stageCode === SHADER_STAGE_VERTEX || stageCode === SHADER_STAGE_FRAGMENT;
  }

  function acquireRangeFetchSlotOnPack(pack, priority = false, signal = null, ahead = false, demand = null) {
    if (signal && signal.aborted) {
      return Promise.reject(createAbortError(signal));
    }
    const limit = pack._maxConcurrentRangeFetches;
    if (limit === null || limit === 0 || pack._activeRangeFetches < limit) {
      pack._activeRangeFetches += 1;
      if (pack._activeRangeFetches > pack._peakConcurrentRangeFetches) {
        pack._peakConcurrentRangeFetches = pack._activeRangeFetches;
      }
      pack._statsVersion += 1;
      return null;
    }
    return new Promise((resolve, reject) => {
      let onAbort = null;
      const cleanup = () => {
        if (signal && onAbort && typeof signal.removeEventListener === 'function') {
          signal.removeEventListener('abort', onAbort);
        }
        onAbort = null;
      };
      const waiter = {
        priority: Boolean(priority),
        ahead: Boolean(priority || ahead),
        demand,
        resolve: (handoff) => {
          cleanup();
          resolve(handoff);
        },
        cancel: (err) => {
          cleanup();
          reject(err);
        },
      };
      if (signal && typeof signal.addEventListener === 'function') {
        onAbort = () => {
          const idx = pack._rangeFetchWaiters.indexOf(waiter);
          if (idx !== -1) {
            pack._rangeFetchWaiters.splice(idx, 1);
            cleanup();
            reject(createAbortError(signal));
          }
        };
        signal.addEventListener('abort', onAbort, { once: true });
      }
      if (priority) {
        pack._rangeFetchWaiters.unshift(waiter);
      } else if (ahead) {
        // Graphics (VS/FS) and demand-promoted payloads queue FIFO behind priority TOC reloads
        // and earlier ahead-lane fetches, strictly preempting compute shader fetches.
        const waiters = pack._rangeFetchWaiters;
        let idx = 0;
        while (idx < waiters.length && waiters[idx] && waiters[idx].ahead === true) {
          idx += 1;
        }
        waiters.splice(idx, 0, waiter);
      } else {
        pack._rangeFetchWaiters.push(waiter);
      }
      if (fetchStatsMod) {
        fetchStatsMod.noteSlotWaiters(fetchStatsMod.getSharedFetchStats(), pack._rangeFetchWaiters.length);
      }
    });
  }

  function abortQueuedRangeFetchesOnPack(pack, reason) {
    const waiters = pack && pack._rangeFetchWaiters;
    if (!Array.isArray(waiters) || waiters.length === 0) {
      return 0;
    }
    const err =
      reason instanceof Error
        ? reason
        : createAbortError(reason !== undefined ? { reason } : null);
    const snapshot = waiters.splice(0, waiters.length);
    for (let i = 0; i < snapshot.length; i += 1) {
      const w = snapshot[i];
      if (w && typeof w.cancel === 'function') {
        w.cancel(err);
      }
    }
    if (typeof pack._statsVersion === 'number') {
      pack._statsVersion += 1;
    }
    return snapshot.length;
  }

  function releaseRangeFetchSlotOnPack(pack) {
    const limit = pack._maxConcurrentRangeFetches;
    if (limit !== null && limit > 0 && pack._rangeFetchWaiters.length > 0) {
      // Transfer the slot directly to the next queued waiter so _activeRangeFetches never
      // exceeds the configured limit and new arrivals cannot jump ahead in the queue.
      const next = pack._rangeFetchWaiters.shift();
      if (typeof next === 'function') {
        next();
      } else if (next && typeof next.resolve === 'function') {
        next.resolve();
      }
      return;
    }
    if (pack._activeRangeFetches > 0) {
      pack._activeRangeFetches -= 1;
      pack._statsVersion += 1;
    }
  }

  async function withRangeFetchSlotOnPack(pack, fn, opts = null) {
    const priority = Boolean(opts && opts.priority === true);
    const ahead = Boolean(opts && opts.ahead === true);
    const signal = opts && opts.signal ? opts.signal : null;
    const demand = opts && opts.demand ? opts.demand : null;
    const resetGen = pack._resetGeneration || 0;
    const waitPromise = demand
      ? acquireRangeFetchSlotOnPack(pack, priority, signal, ahead, demand)
      : pack._acquireRangeFetchSlot(priority, signal, ahead);
    if (waitPromise !== null) {
      const handoff = await waitPromise;
      if (handoff && typeof handoff === 'object') {
        return handoff;
      }
    }
    try {
      if (signal && signal.aborted) {
        throw createAbortError(signal);
      }
      return await fn();
    } finally {
      if ((pack._resetGeneration || 0) === resetGen) {
        pack._releaseRangeFetchSlot();
      }
    }
  }

  /**
   * Standalone bounded FIFO concurrency semaphore with optional priority unshift,
   * AbortSignal cancellation, and clean reset()/destroy() teardown.
   */
  class WgpkRangeSemaphore {
    constructor(maxConcurrent = DEFAULT_MAX_CONCURRENT_RANGE_FETCHES) {
      this._maxConcurrentRangeFetches = validateMaxConcurrentRangeFetches(maxConcurrent);
      this._activeRangeFetches = 0;
      this._peakConcurrentRangeFetches = 0;
      this._rangeFetchWaiters = [];
      this._resetGeneration = 0;
      this._statsVersion = 0;
    }

    get limit() {
      return this._maxConcurrentRangeFetches;
    }

    get active() {
      return this._activeRangeFetches;
    }

    get peak() {
      return this._peakConcurrentRangeFetches;
    }

    get waiting() {
      return this._rangeFetchWaiters.length;
    }

    _acquireRangeFetchSlot(priority = false, signal = null, ahead = false) {
      return acquireRangeFetchSlotOnPack(this, priority, signal, ahead);
    }

    _releaseRangeFetchSlot() {
      return releaseRangeFetchSlotOnPack(this);
    }

    acquire(priority = false, signal = null) {
      return acquireRangeFetchSlotOnPack(this, priority, signal);
    }

    release() {
      return releaseRangeFetchSlotOnPack(this);
    }

    withSlot(fn, opts = null) {
      return withRangeFetchSlotOnPack(this, fn, opts);
    }

    /**
     * Cancel and reject all queued waiters cleanly (removing AbortSignal listeners)
     * and reset active/peak counters.
     *
     * @param {unknown} [reason]
     * @returns {number} Number of queued waiters cancelled
     */
    reset(reason) {
      this._resetGeneration = (this._resetGeneration || 0) + 1;
      const cancelled = abortQueuedRangeFetchesOnPack(this, reason);
      this._activeRangeFetches = 0;
      this._peakConcurrentRangeFetches = 0;
      this._statsVersion += 1;
      return cancelled;
    }

    destroy(reason) {
      return this.reset(reason);
    }
  }

  // ---- Hot-Hash WGSL LRU Cache & Pinning (Pack-Bound + Standalone Class) ----

  function touchWgslCacheOnPack(pack, key) {
    const pinned = pack._pinnedWgslCache.get(key);
    if (pinned !== undefined) {
      return pinned;
    }
    const cached = pack._wgslCache.get(key);
    if (cached === undefined) {
      return undefined;
    }
    if (pack._mruKey !== key && pack._wgslCache.size > 1) {
      pack._wgslCache.delete(key);
      pack._wgslCache.set(key, cached);
    }
    pack._mruKey = key;
    return cached;
  }

  function evictOldestUnpinnedOnPack(pack) {
    if (pack._wgslCache.size === 0) {
      pack._evictableWgslBytes = 0;
      pack._cachedWgslBytes = pack._pinnedWgslBytes;
      return;
    }
    const oldestKey = pack._wgslCache.keys().next().value;
    const oldest = pack._wgslCache.get(oldestKey);
    pack._wgslCache.delete(oldestKey);
    pack._evictableWgslBytes -= oldest ? oldest.byteLength : 0;
    if (pack._evictableWgslBytes < 0 || pack._wgslCache.size === 0) {
      pack._evictableWgslBytes = 0;
    }
    pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
    pack._wgslCacheEvictions += 1;
    pack._statsVersion += 1;
    if (pack._mruKey === oldestKey) {
      pack._mruKey = undefined;
    }
  }

  function enforceCacheLimitsOnPack(pack, extraBytes = 0, extraEntries = 0) {
    const maxBytes = pack._maxCachedWgslBytes;
    const maxEntries = pack._maxCacheEntries;
    while (pack._wgslCache.size > 0) {
      const overBytes = maxBytes !== null && pack._cachedWgslBytes + extraBytes > maxBytes;
      const overEntries =
        maxEntries !== null &&
        pack._pinnedWgslCache.size + pack._wgslCache.size + extraEntries > maxEntries;
      if (!overBytes && !overEntries) {
        break;
      }
      pack._evictOldestUnpinned();
    }
  }

  function putWgslCacheOnPack(pack, key, wgsl, byteLength) {
    const safeByteLength = sanitizeNonNegativeInt(byteLength, 0);
    const existingPinned = pack._pinnedWgslCache.get(key);
    if (existingPinned !== undefined) {
      pack._pinnedWgslCache.delete(key);
      pack._pinnedWgslBytes -= existingPinned.byteLength;
      if (pack._pinnedWgslBytes < 0 || pack._pinnedWgslCache.size === 0) {
        pack._pinnedWgslBytes = 0;
      }
      pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
      pack._statsVersion += 1;
    }
    const existing = pack._wgslCache.get(key);
    if (existing !== undefined) {
      pack._wgslCache.delete(key);
      pack._evictableWgslBytes -= existing.byteLength;
      if (pack._evictableWgslBytes < 0 || pack._wgslCache.size === 0) {
        pack._evictableWgslBytes = 0;
      }
      pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
      pack._statsVersion += 1;
      if (pack._mruKey === key) {
        pack._mruKey = undefined;
      }
    }

    // Pinned hashes stay resident in _pinnedWgslCache and are never evicted by LRU pressure.
    if (pack._pinnedHashes.has(key)) {
      pack._enforceCacheLimits(safeByteLength, 1);
      pack._pinnedWgslCache.set(key, { wgsl, byteLength: safeByteLength });
      pack._pinnedWgslBytes += safeByteLength;
      pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
      pack._statsVersion += 1;
      return true;
    }

    const maxBytes = pack._maxCachedWgslBytes;
    const maxEntries = pack._maxCacheEntries;
    if (maxBytes === null || maxBytes === 0 || pack._pinnedWgslBytes + safeByteLength > maxBytes) {
      return false;
    }
    if (maxEntries !== null && (maxEntries === 0 || pack._pinnedWgslCache.size + 1 > maxEntries)) {
      return false;
    }

    pack._enforceCacheLimits(safeByteLength, 1);

    pack._wgslCache.set(key, { wgsl, byteLength: safeByteLength });
    pack._evictableWgslBytes += safeByteLength;
    pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
    pack._mruKey = key;
    pack._statsVersion += 1;
    return true;
  }

  function pinHashesOnPack(pack, hashes) {
    const keys = normalizeHashIterable(hashes);
    let added = 0;
    let mutated = false;
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      if (!pack._pinnedHashes.has(key)) {
        pack._pinnedHashes.add(key);
        added += 1;
        mutated = true;
      }
      const cached = pack._wgslCache.get(key);
      if (cached !== undefined) {
        pack._wgslCache.delete(key);
        pack._evictableWgslBytes -= cached.byteLength;
        if (pack._mruKey === key) {
          pack._mruKey = undefined;
        }
        pack._pinnedWgslCache.set(key, cached);
        pack._pinnedWgslBytes += cached.byteLength;
        pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
        mutated = true;
      }
    }
    if (mutated) {
      pack._statsVersion += 1;
    }
    return added;
  }

  function unpinHashesOnPack(pack, hashes) {
    const keys = normalizeHashIterable(hashes);
    let removed = 0;
    let mutated = false;
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      if (pack._pinnedHashes.delete(key)) {
        removed += 1;
        mutated = true;
      }
      const pinned = pack._pinnedWgslCache.get(key);
      if (pinned !== undefined) {
        pack._pinnedWgslCache.delete(key);
        pack._pinnedWgslBytes -= pinned.byteLength;
        pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
        mutated = true;

        const maxBytes = pack._maxCachedWgslBytes;
        const maxEntries = pack._maxCacheEntries;
        const fitsBytes =
          maxBytes !== null &&
          maxBytes > 0 &&
          pack._pinnedWgslBytes + pinned.byteLength <= maxBytes;
        const fitsEntries =
          maxEntries === null ||
          (maxEntries > 0 && pack._pinnedWgslCache.size + 1 <= maxEntries);
        if (fitsBytes && fitsEntries) {
          pack._enforceCacheLimits(pinned.byteLength, 1);
          pack._wgslCache.set(key, pinned);
          pack._evictableWgslBytes += pinned.byteLength;
          pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
          pack._mruKey = key;
        } else {
          pack._wgslCacheEvictions += 1;
        }
      }
    }
    if (mutated) {
      pack._statsVersion += 1;
    }
    return removed;
  }

  function clearWgslCacheOnPack(pack, options = {}) {
    const keepPinned =
      options && options.keepPinned !== undefined
        ? Boolean(options.keepPinned)
        : options && options.includePinned !== undefined
          ? !options.includePinned
          : false;
    let count = pack._wgslCache.size;
    pack._wgslCache.clear();
    pack._evictableWgslBytes = 0;
    pack._mruKey = undefined;
    if (!keepPinned) {
      count += pack._pinnedWgslCache.size;
      pack._pinnedWgslCache.clear();
      pack._pinnedWgslBytes = 0;
    }
    pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
    if (count > 0) {
      pack._statsVersion += 1;
    }
    return count;
  }

  function releaseWgslTextOnPack(pack, hash, options = {}) {
    const key = pack._resolveHashKey(hash);
    if (pack.mode !== 'ranged') {
      if (!pack._bufferTextState) {
        return false;
      }
      const releasedBytes = pack._bufferTextState.release(key);
      if (releasedBytes < 0) {
        return false;
      }
      pack._statsVersion += 1;
      return true;
    }

    const includePinned = Boolean(options && options.includePinned);
    let releasedBytes = -1;
    const cached = pack._wgslCache.get(key);
    if (cached !== undefined) {
      pack._wgslCache.delete(key);
      pack._evictableWgslBytes -= cached.byteLength;
      pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
      if (pack._mruKey === key) {
        pack._mruKey = undefined;
      }
      releasedBytes = cached.byteLength;
    } else if (includePinned) {
      const pinned = pack._pinnedWgslCache.get(key);
      if (pinned !== undefined) {
        pack._pinnedWgslCache.delete(key);
        pack._pinnedWgslBytes -= pinned.byteLength;
        pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
        releasedBytes = pinned.byteLength;
      }
    }

    if (releasedBytes < 0) {
      return false;
    }

    const staticEntry = pack.entries.get(key);
    if (staticEntry) {
      staticEntry._wasTextReleased = true;
    }
    pack._wgslTextBytesReleased += releasedBytes;
    pack._wgslTextReleases += 1;
    pack._statsVersion += 1;
    return true;
  }

  function releaseAllWgslTextOnPack(pack, options = {}) {
    if (pack.mode !== 'ranged') {
      if (!pack._bufferTextState) {
        return { releasedCount: 0, bytesReleased: 0 };
      }
      const res = pack._bufferTextState.releaseAll();
      if (res.releasedCount > 0) {
        pack._statsVersion += 1;
      }
      return res;
    }

    const includePinned = Boolean(options && options.includePinned);
    let releasedCount = 0;
    let bytesReleased = 0;

    if (pack._wgslCache.size > 0) {
      for (const [key, entry] of pack._wgslCache.entries()) {
        releasedCount += 1;
        bytesReleased += entry.byteLength;
        const staticEntry = pack.entries.get(key);
        if (staticEntry) {
          staticEntry._wasTextReleased = true;
        }
      }
      pack._wgslCache.clear();
      pack._evictableWgslBytes = 0;
      pack._mruKey = undefined;
    }

    if (includePinned && pack._pinnedWgslCache.size > 0) {
      for (const [key, entry] of pack._pinnedWgslCache.entries()) {
        releasedCount += 1;
        bytesReleased += entry.byteLength;
        const staticEntry = pack.entries.get(key);
        if (staticEntry) {
          staticEntry._wasTextReleased = true;
        }
      }
      pack._pinnedWgslCache.clear();
      pack._pinnedWgslBytes = 0;
    }

    pack._cachedWgslBytes = pack._pinnedWgslBytes + pack._evictableWgslBytes;
    if (releasedCount > 0) {
      pack._wgslTextBytesReleased += bytesReleased;
      pack._wgslTextReleases += releasedCount;
      pack._statsVersion += 1;
    }
    return { releasedCount, bytesReleased };
  }

  /**
   * Standalone bounded hot-hash WGSL LRU cache with non-evictable pinning support
   * (matching WgslPack's ranged WGSL LRU cache semantics).
   */
  class WgpkHotLruCache {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxCachedWgslBytes = resolveMaxCacheBytes(opts);
      this._maxCacheEntries = validateMaxCacheEntries(opts.maxCacheEntries, null);
      this._pinnedHashes = new Set();
      this._pinnedWgslCache = new Map();
      this._pinnedWgslBytes = 0;
      this._wgslCache = new Map();
      this._evictableWgslBytes = 0;
      this._cachedWgslBytes = 0;
      this._mruKey = undefined;
      this._wgslCacheEvictions = 0;
      this._statsVersion = 0;
    }

    _evictOldestUnpinned() {
      return evictOldestUnpinnedOnPack(this);
    }

    _enforceCacheLimits(extraBytes = 0, extraEntries = 0) {
      return enforceCacheLimitsOnPack(this, extraBytes, extraEntries);
    }

    _key(hash) {
      return typeof hash === 'bigint' && hash >= 0n && hash <= U64_MAX ? hash : normalizeHash(hash);
    }

    get(hash) {
      const hit = touchWgslCacheOnPack(this, this._key(hash));
      return hit !== undefined ? hit.wgsl : undefined;
    }

    has(hash) {
      const key = this._key(hash);
      return this._pinnedWgslCache.has(key) || this._wgslCache.has(key);
    }

    put(hash, wgsl, byteLength) {
      const bytes =
        byteLength !== undefined
          ? sanitizeNonNegativeInt(byteLength, 0)
          : typeof wgsl === 'string'
            ? measureUtf8ByteLength(wgsl)
            : 0;
      return putWgslCacheOnPack(this, this._key(hash), wgsl, bytes);
    }

    pinHashes(hashes) { return pinHashesOnPack(this, hashes); }
    unpinHashes(hashes) { return unpinHashesOnPack(this, hashes); }
    isPinned(hash) { return this._pinnedHashes.has(this._key(hash)); }
    getPinnedHashes() { return Array.from(this._pinnedHashes); }
    clear(options = {}) { return clearWgslCacheOnPack(this, options); }

    /**
     * Clear all cached and pinned entries, release pin registrations, and reset eviction counters.
     */
    reset() {
      this._wgslCache.clear();
      this._pinnedWgslCache.clear();
      this._pinnedHashes.clear();
      this._evictableWgslBytes = 0;
      this._pinnedWgslBytes = 0;
      this._cachedWgslBytes = 0;
      this._mruKey = undefined;
      this._wgslCacheEvictions = 0;
      this._statsVersion += 1;
    }

    destroy() {
      this.reset();
    }

    get cachedBytes() {
      return this._cachedWgslBytes;
    }

    get pinnedBytes() {
      return this._pinnedWgslBytes;
    }

    get entryCount() {
      return this._pinnedWgslCache.size + this._wgslCache.size;
    }

    get evictions() {
      return this._wgslCacheEvictions;
    }
  }

  /**
   * Cleanly abort queued/in-flight range fetches and clear bounded LRU/pinned caches on a
   * ranged pack (e.g. during device-lost recovery, reset(), or worker teardown).
   * Bumps `pack._resetGeneration` so any late-settling network promise cannot repopulate
   * `_wgslCache` or leak `_inFlightFetches`.
   *
   * @param {object} pack
   * @param {unknown} [reason]
   * @returns {{ cancelledWaiters: number, clearedInFlight: number, clearedCacheEntries: number }}
   */
  function abortAndResetPackRangeState(pack, reason) {
    if (!pack || typeof pack !== 'object') {
      return { cancelledWaiters: 0, clearedInFlight: 0, clearedCacheEntries: 0 };
    }
    const abortErr =
      reason instanceof Error
        ? reason
        : createAbortError(reason !== undefined ? { reason } : null);
    pack._resetGeneration = (pack._resetGeneration || 0) + 1;
    pack._resetReason = abortErr;

    if (pack._abortController && typeof pack._abortController.abort === 'function') {
      try {
        pack._abortController.abort(abortErr);
      } catch (_) {
        // Best-effort abort.
      }
      pack._abortController = null;
    }

    const cancelledWaiters = abortQueuedRangeFetchesOnPack(pack, abortErr);
    let clearedInFlight = 0;
    if (pack._inFlightFetches && typeof pack._inFlightFetches.clear === 'function') {
      clearedInFlight = pack._inFlightFetches.size;
      pack._inFlightFetches.clear();
    }
    pack._indexReloadPromise = null;

    let clearedCacheEntries = 0;
    if (pack._wgslCache && pack._pinnedWgslCache) {
      clearedCacheEntries = clearWgslCacheOnPack(pack, { keepPinned: false });
    }
    if (pack._pinnedHashes && typeof pack._pinnedHashes.clear === 'function') {
      pack._pinnedHashes.clear();
    }
    if (typeof pack._activeRangeFetches === 'number') {
      pack._activeRangeFetches = 0;
    }
    if (typeof pack._statsVersion === 'number') {
      pack._statsVersion += 1;
    }
    return { cancelledWaiters, clearedInFlight, clearedCacheEntries };
  }

  // ---- Bounded Pack Range Fetch, Stale-Index Reload, getWgslAsync & prefetchHashes ----

  function getPackRangeAbortError(pack, resetGenBefore, signal, lifecycleSignal) {
    if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
      return pack._resetReason || createAbortError(null);
    }
    if (signal && signal.aborted) return createAbortError(signal);
    if (lifecycleSignal && lifecycleSignal.aborted) return createAbortError(lifecycleSignal);
    return null;
  }

  function throwIfPackRangeAborted(pack, resetGenBefore, signal, lifecycleSignal) {
    const err = getPackRangeAbortError(pack, resetGenBefore, signal, lifecycleSignal);
    if (err !== null) throw err;
  }

  function claimCoalescedDemandPeersOnPack(pack, leadDemand) {
    const waiters = pack._rangeFetchWaiters;
    if (!leadDemand || !Array.isArray(waiters) || waiters.length === 0) return null;
    let maxSpan = DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES;
    if (typeof pack._prefetchMaxSpanBytes === 'number' && pack._prefetchMaxSpanBytes > 0 && pack._prefetchMaxSpanBytes < maxSpan) {
      maxSpan = pack._prefetchMaxSpanBytes;
    }
    if (typeof pack._maxRangeChunkBytes === 'number' && pack._maxRangeChunkBytes > 0 && pack._maxRangeChunkBytes < maxSpan) {
      maxSpan = pack._maxRangeChunkBytes;
    }
    if (leadDemand.length > maxSpan) return null;
    let maxGap = DEFAULT_MAX_COALESCE_GAP_BYTES;
    if (typeof pack._prefetchMaxGapBytes === 'number' && pack._prefetchMaxGapBytes >= 0 && pack._prefetchMaxGapBytes < maxGap) {
      maxGap = pack._prefetchMaxGapBytes;
    }
    const minStart = leadDemand.end - maxSpan;
    const maxEnd = leadDemand.start + maxSpan;
    let items = null;
    for (let i = 0; i < waiters.length; i += 1) {
      const w = waiters[i];
      if (!w || w.ahead !== true) break;
      if (w.priority || !w.demand) continue;
      const d = w.demand;
      if (d.generation !== leadDemand.generation || d.resetGen !== leadDemand.resetGen || d.length > maxSpan || d.start < minStart || d.end > maxEnd) {
        continue;
      }
      if (items === null) items = [{ start: leadDemand.start, length: leadDemand.length, waiter: null }];
      items.push({ start: d.start, length: d.length, waiter: w });
    }
    if (items === null) return null;
    const spans = coalesceEntryRanges(items, { maxCoalesceGapBytes: maxGap, maxCoalesceSpanBytes: maxSpan });
    let span = null;
    for (let i = 0; i < spans.length && span === null; i += 1) {
      const es = spans[i].entries;
      for (let j = 0; j < es.length; j += 1) {
        if (es[j].waiter === null) { span = spans[i]; break; }
      }
    }
    if (span === null || span.entries.length <= 1) return null;
    let chosen = span.entries;
    let batchStart = span.start;
    let batchEnd = span.end;
    let gapBytes = span.gapBytes;
    if (chosen.length > DEFAULT_DEMAND_COALESCE_MAX_ENTRIES) {
      let leadIdx = 0;
      for (let i = 0; i < chosen.length; i += 1) {
        if (chosen[i].waiter === null) { leadIdx = i; break; }
      }
      const sliceStart = Math.max(0, Math.min(leadIdx, chosen.length - DEFAULT_DEMAND_COALESCE_MAX_ENTRIES));
      chosen = chosen.slice(sliceStart, sliceStart + DEFAULT_DEMAND_COALESCE_MAX_ENTRIES);
      batchStart = chosen[0].start;
      batchEnd = chosen[0].start + chosen[0].length;
      gapBytes = 0;
      for (let i = 1; i < chosen.length; i += 1) {
        const s = chosen[i].start;
        const e = s + chosen[i].length;
        if (s > batchEnd) gapBytes += s - batchEnd;
        if (e > batchEnd) batchEnd = e;
      }
    }
    const claimed = new Set();
    for (let i = 0; i < chosen.length; i += 1) {
      if (chosen[i].waiter !== null) claimed.add(chosen[i].waiter);
    }
    let writeIdx = 0;
    for (let i = 0; i < waiters.length; i += 1) {
      if (!claimed.has(waiters[i])) { waiters[writeIdx] = waiters[i]; writeIdx += 1; }
    }
    waiters.length = writeIdx;
    return { start: batchStart, end: batchEnd, rangeEnd: batchEnd - 1, gapBytes, entries: chosen };
  }

  function settleCoalescedPeers(batch, abortErr) {
    for (let i = 0; i < batch.entries.length; i += 1) {
      const w = batch.entries[i].waiter;
      if (w !== null) {
        if (abortErr) w.cancel(abortErr);
        else w.resolve({ _coalescedFallback: true });
      }
    }
  }

  async function fetchRangeChunkBoundedOnPack(pack, fetcher, start, end, opts = null) {
    if (pack._destroyed) {
      throw pack._resetReason || createAbortError(null);
    }
    const maxRetries = pack._maxRangeFetchRetries ?? 0;
    const baseDelayMs = pack._rangeRetryDelayMs ?? DEFAULT_RANGE_RETRY_DELAY_MS;
    const customSleep = pack._sleepFn || null;
    const priority = Boolean(opts && opts.priority === true);
    const ahead = Boolean(opts && opts.ahead === true);
    const demand = opts && opts.demand ? opts.demand : null;
    const signal = pack._fetchInit && pack._fetchInit.signal ? pack._fetchInit.signal : null;
    const lifecycleSignal =
      pack._abortController && pack._abortController.signal ? pack._abortController.signal : null;
    const resetGenBefore = pack._resetGeneration || 0;
    const maxFullFallbackBytes =
      typeof pack._maxFullFallbackBytes === 'number'
        ? pack._maxFullFallbackBytes
        : DEFAULT_MAX_FULL_FALLBACK_BYTES;
    const knownPackBytes =
      pack.totalSize !== null
        ? pack.totalSize
        : typeof pack.byteLength === 'number' && Number.isSafeInteger(pack.byteLength)
          ? pack.byteLength
          : null;
    const requirePartialContent = Boolean(
      knownPackBytes !== null &&
        maxFullFallbackBytes > 0 &&
        knownPackBytes > maxFullFallbackBytes
    );
    const rangeOptions = {
      maxFullFallbackBytes,
      requirePartialContent,
      lifecycleSignal,
      timeoutMs:
        typeof pack._rangeFetchTimeoutMs === 'number'
          ? pack._rangeFetchTimeoutMs
          : DEFAULT_RANGE_FETCH_TIMEOUT_MS,
    };

    let allowDemandCoalesce = Boolean(demand && ahead && !priority);
    let attempt = 0;
    for (;;) {
      throwIfPackRangeAborted(pack, resetGenBefore, signal, lifecycleSignal);
      const slotWaitStartMs = fetchStatsMod ? fetchStatsMod.nowMs() : 0;
      let batch = null;
      try {
        const result = await pack._withRangeFetchSlot(
          () => {
            throwIfPackRangeAborted(pack, resetGenBefore, signal, lifecycleSignal);
            batch = allowDemandCoalesce ? claimCoalescedDemandPeersOnPack(pack, demand) : null;
            const reqStart = batch ? batch.start : start;
            const reqEnd = batch ? batch.rangeEnd : end;
            pack._rangeFetches += 1;
            pack._statsVersion += 1;
            const request = fetchRangeChunk(fetcher, pack.url, reqStart, reqEnd, pack._fetchInit, rangeOptions);
            return fetchStatsMod ? fetchStatsMod.trackHttpRequest(request, slotWaitStartMs) : request;
          },
          { priority, ahead, signal, demand: allowDemandCoalesce ? demand : null }
        );

        if (result && result._coalescedFallback) {
          throwIfPackRangeAborted(pack, resetGenBefore, signal, lifecycleSignal);
          if (demand && pack._indexGeneration !== demand.generation) {
            return { status: 206, bytes: new Uint8Array(0), etag: null, lastModified: null, totalSize: null, _coalescedPeer: true };
          }
          allowDemandCoalesce = false;
          continue;
        }
        if (result && result._coalescedChunk) {
          return result._coalescedChunk;
        }
        if (batch === null) {
          return result;
        }

        const chunk = result;
        const postAbortErr = getPackRangeAbortError(pack, resetGenBefore, signal, lifecycleSignal);
        if (postAbortErr !== null) {
          settleCoalescedPeers(batch, postAbortErr);
          throw postAbortErr;
        }

        const stale =
          pack._detectChunkStaleReason(chunk) !== null ||
          pack._indexGeneration !== demand.generation;
        const badRangeStart =
          chunk.status === 206 && chunk.contentRange && chunk.contentRange.start !== batch.start;
        if (stale) {
          settleCoalescedPeers(batch, null);
          return chunk;
        }
        const wireBytes = sanitizeNonNegativeInt(chunk.bytes.byteLength, 0);
        if (badRangeStart) {
          pack._rangeBytesFetched += wireBytes;
          pack._statsVersion += 1;
          settleCoalescedPeers(batch, null);
          allowDemandCoalesce = false;
          continue;
        }

        const totalForChunk =
          chunk.totalSize !== undefined && chunk.totalSize !== null
            ? chunk.totalSize
            : chunk.contentRange
              ? chunk.contentRange.total
              : null;
        let leadChunk = null;
        let delivered = 0;
        for (let i = 0; i < batch.entries.length; i += 1) {
          const item = batch.entries[i];
          const relStart = chunk.status === 206 ? item.start - batch.start : item.start;
          const relEnd = relStart + item.length;
          if (relStart < 0 || relEnd > chunk.bytes.byteLength) {
            if (item.waiter !== null) item.waiter.resolve({ _coalescedFallback: true });
            continue;
          }
          delivered += 1;
          const entryChunk = {
            status: 206,
            bytes: chunk.bytes.subarray(relStart, relEnd),
            contentRange: { start: item.start, end: item.start + item.length - 1, total: totalForChunk },
            contentLength: item.length,
            etag: chunk.etag,
            lastModified: chunk.lastModified,
            totalSize: chunk.totalSize,
            _coalescedPeer: item.waiter !== null,
          };
          if (item.waiter !== null) {
            item.waiter.resolve({ _coalescedChunk: entryChunk });
          } else {
            leadChunk = entryChunk;
          }
        }
        if (delivered > 1) {
          pack._coalescedRangeFetches += 1;
          pack._coalescedEntriesFetched += delivered;
          pack._httpRequestsSavedByCoalescing += delivered - 1;
          pack._coalescedGapBytes += sanitizeNonNegativeInt(batch.gapBytes, 0);
          pack._statsVersion += 1;
        }
        if (leadChunk !== null) {
          leadChunk._wireBytes = wireBytes;
          return leadChunk;
        }
        pack._rangeBytesFetched += wireBytes;
        pack._statsVersion += 1;
        allowDemandCoalesce = false;
        continue;
      } catch (err) {
        if (batch !== null) {
          const catchAbortErr = getPackRangeAbortError(pack, resetGenBefore, signal, lifecycleSignal);
          if (catchAbortErr !== null) {
            settleCoalescedPeers(batch, pack._resetReason || err);
            throw pack._resetReason || err;
          }
          settleCoalescedPeers(batch, null);
          allowDemandCoalesce = false;
          continue;
        }
        if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
          throw pack._resetReason || err;
        }
        if (lifecycleSignal && lifecycleSignal.aborted) {
          throw createAbortError(lifecycleSignal);
        }
        if (attempt >= maxRetries || !isRetryableRangeFetchError(err, pack._fetchInit)) {
          throw err;
        }
        pack._rangeFetchRetries += 1;
        pack._statsVersion += 1;
        const delayMs = computeRangeRetryDelayMs(baseDelayMs, attempt);
        attempt += 1;
        if (customSleep) {
          await customSleep(delayMs, signal);
        } else {
          await defaultSleep(delayMs, signal, lifecycleSignal);
        }
        throwIfPackRangeAborted(pack, resetGenBefore, signal, lifecycleSignal);
      }
    }
  }

  /**
   * Fetch a complete byte range `[start..end]` (inclusive) on a ranged pack.
   *
   * Zero-copy fast path: when the server satisfies the entire span in a single HTTP 206
   * response (or falls back to 200 OK, hits EOF, or returns mismatched/stale headers),
   * returns that chunk directly without extra allocations.
   *
   * Continuation path: when a server or proxy validly caps an HTTP 206 response size below
   * a large shader (>256 KiB / >1–2 MiB WGSL) or coalesced span while the pack still has
   * remaining bytes (`contentRange.end < end` and `contentRange.end + 1 < total`, with
   * matching ETag/Last-Modified/totalSize and intact chunk length), seamlessly issues
   * bounded continuation Range requests until the full span is assembled.
   */
  async function fetchRangeSpanCompleteOnPack(pack, fetcher, start, end, opts = null) {
    const safeStart = normalizeSafeOffset(start, 'range start');
    const safeEnd = normalizeSafeOffset(end, 'range end');
    const expectedBytes = safeEnd - safeStart + 1;
    if (!Number.isSafeInteger(expectedBytes) || expectedBytes < 1) {
      throw new RangeError(`Invalid HTTP byte range span: bytes=${safeStart}-${safeEnd}`);
    }

    const chunkLimit =
      typeof pack._maxRangeChunkBytes === 'number' && pack._maxRangeChunkBytes > 0
        ? pack._maxRangeChunkBytes
        : 0;
    const maxContinuationChunks =
      typeof pack._maxContinuationChunks === 'number' && pack._maxContinuationChunks > 0
        ? pack._maxContinuationChunks
        : DEFAULT_MAX_CONTINUATION_CHUNKS;

    const resetGenBefore = pack._resetGeneration || 0;
    const firstReqEnd =
      chunkLimit > 0 && expectedBytes > chunkLimit ? safeStart + chunkLimit - 1 : safeEnd;
    const proactivelyChunked = firstReqEnd < safeEnd;
    const firstChunk = await pack._fetchRangeChunkBounded(fetcher, safeStart, firstReqEnd, opts);
    if (firstChunk.status !== 206 || firstChunk.bytes.byteLength >= expectedBytes) {
      return firstChunk;
    }

    const firstRange = firstChunk.contentRange;
    if (
      firstChunk.bytes.byteLength === 0 ||
      pack._detectChunkStaleReason(firstChunk) !== null ||
      (firstRange &&
        (firstRange.start !== safeStart ||
          firstChunk.bytes.byteLength !== firstRange.end - firstRange.start + 1 ||
          (firstRange.total !== null && firstRange.end + 1 >= firstRange.total))) ||
      (!proactivelyChunked && (!firstRange || firstRange.end >= safeEnd))
    ) {
      return firstChunk;
    }

    // Valid bounded/server-capped 206 prefix before EOF: assemble remaining chunks cleanly.
    const combined = new Uint8Array(expectedBytes);
    combined.set(firstChunk.bytes, 0);
    let filled = firstChunk.bytes.byteLength;
    let have = safeStart + filled;
    let etag = firstChunk.etag;
    let lastModified = firstChunk.lastModified;
    let totalSize = firstChunk.totalSize;
    let continuationChunks = 0;

    while (filled < expectedBytes) {
      if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
        throw pack._resetReason || createAbortError(null);
      }
      continuationChunks += 1;
      if (continuationChunks > maxContinuationChunks) {
        pack._rangeBytesFetched += sanitizeNonNegativeInt(filled, 0);
        pack._statsVersion += 1;
        throw new Error(
          `WGPK ranged continuation exceeded maximum chunk count (${maxContinuationChunks}) for bytes=${safeStart}-${safeEnd}`
        );
      }
      const nextReqEnd =
        chunkLimit > 0 ? Math.min(safeEnd, have + chunkLimit - 1) : safeEnd;
      const next = await pack._fetchRangeChunkBounded(fetcher, have, nextReqEnd, opts);
      if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
        throw pack._resetReason || createAbortError(null);
      }

      if (next.status !== 206) {
        return { ...next, _preContinuationBytes: filled };
      }

      const nextEtag = next.etag;
      const nextLastMod = next.lastModified;
      const nextTotal =
        next.totalSize !== undefined && next.totalSize !== null
          ? next.totalSize
          : next.contentRange && next.contentRange.total !== null
            ? next.contentRange.total
            : null;
      const midSpanChanged =
        (etag !== null && nextEtag !== null && nextEtag !== etag) ||
        (lastModified !== null && nextLastMod !== null && nextLastMod !== lastModified) ||
        (totalSize !== null && nextTotal !== null && nextTotal !== totalSize);
      if (midSpanChanged || pack._detectChunkStaleReason(next) !== null) {
        return { ...next, _preContinuationBytes: filled, _midSpanStale: midSpanChanged };
      }

      if (etag === null && nextEtag !== null) {
        etag = nextEtag;
      }
      if (lastModified === null && nextLastMod !== null) {
        lastModified = nextLastMod;
      }
      if (totalSize === null && nextTotal !== null) {
        totalSize = nextTotal;
      }

      if (next.contentRange && next.contentRange.start !== have) {
        pack._rangeBytesFetched += sanitizeNonNegativeInt(filled + next.bytes.byteLength, 0);
        pack._statsVersion += 1;
        throw new Error(
          `WGPK ranged continuation mismatch: expected start byte ${have}, got ${next.contentRange.start}`
        );
      }

      if (next.bytes.byteLength === 0) {
        break;
      }

      const copyLen = Math.min(next.bytes.byteLength, expectedBytes - filled);
      combined.set(next.bytes.subarray(0, copyLen), filled);
      filled += copyLen;
      have += copyLen;

      if (next.contentRange) {
        const declaredLen = next.contentRange.end - next.contentRange.start + 1;
        if (next.bytes.byteLength < declaredLen) {
          break;
        }
        if (
          next.contentRange.total !== null &&
          next.contentRange.end + 1 >= next.contentRange.total &&
          filled < expectedBytes
        ) {
          break;
        }
      }
    }

    return {
      status: 206,
      bytes: filled === expectedBytes ? combined : combined.subarray(0, filled),
      contentRange: {
        start: safeStart,
        end: safeStart + filled - 1,
        total: totalSize,
      },
      contentLength: filled,
      etag,
      lastModified,
      totalSize,
    };
  }

  function detectChunkStaleReasonOnPack(pack, chunk) {
    if (!chunk) {
      return null;
    }
    if (pack.etag !== null && chunk.etag !== null && chunk.etag !== pack.etag) {
      return `etag mismatch (baseline ${pack.etag}, got ${chunk.etag})`;
    }
    const respTotal =
      chunk.totalSize !== undefined && chunk.totalSize !== null
        ? chunk.totalSize
        : chunk.contentRange && chunk.contentRange.total !== null
          ? chunk.contentRange.total
          : null;
    if (pack.totalSize !== null && respTotal !== null && respTotal !== pack.totalSize) {
      return `total size mismatch (baseline ${pack.totalSize}, got ${respTotal})`;
    }
    if (
      pack.lastModified !== null &&
      chunk.lastModified !== null &&
      chunk.lastModified !== pack.lastModified
    ) {
      return `last-modified mismatch (baseline ${pack.lastModified}, got ${chunk.lastModified})`;
    }
    return null;
  }

  function detectErrorStaleReasonOnPack(pack, err) {
    if (!err || typeof err.httpStatus !== 'number') {
      return null;
    }
    if (err.httpStatus === 412) {
      return 'HTTP 412 Precondition Failed';
    }
    if (err.httpStatus === 416) {
      if (pack.etag !== null && err.etag !== null && err.etag !== pack.etag) {
        return `HTTP 416 with changed ETag (baseline ${pack.etag}, got ${err.etag})`;
      }
      if (
        pack.totalSize !== null &&
        err.contentRangeTotal !== null &&
        err.contentRangeTotal !== pack.totalSize
      ) {
        return `HTTP 416 with changed total size (baseline ${pack.totalSize}, got ${err.contentRangeTotal})`;
      }
      if (
        pack.lastModified !== null &&
        err.lastModified !== null &&
        err.lastModified !== pack.lastModified
      ) {
        return `HTTP 416 with changed Last-Modified (baseline ${pack.lastModified}, got ${err.lastModified})`;
      }
    }
    return null;
  }

  function applyTocContinuationChunk(remainder, state, have, tableEnd, indexBytes, url, phaseLabel, rangeLabel, truncLabel) {
    if (state.etag !== null && remainder.etag !== null && remainder.etag !== state.etag) {
      throw new Error(`WGPK pack ETag changed ${phaseLabel} from "${url}": expected ${state.etag}, got ${remainder.etag}`);
    }
    if (state.etag === null && remainder.etag !== null) state.etag = remainder.etag;
    if (state.lastModified !== null && remainder.lastModified !== null && remainder.lastModified !== state.lastModified) {
      throw new Error(`WGPK pack Last-Modified changed ${phaseLabel} from "${url}": expected ${state.lastModified}, got ${remainder.lastModified}`);
    }
    if (state.lastModified === null && remainder.lastModified !== null) state.lastModified = remainder.lastModified;
    if (remainder.contentRange) {
      if (remainder.contentRange.start !== have) {
        throw new Error(`WGPK table continuation ${rangeLabel} from "${url}" started at byte ${remainder.contentRange.start} (expected ${have})`);
      }
      if (remainder.contentRange.total !== null) {
        if (state.totalBytes !== null && remainder.contentRange.total !== state.totalBytes) {
          throw new Error(`WGPK pack total size changed ${phaseLabel} from "${url}": expected ${state.totalBytes}, got ${remainder.contentRange.total}`);
        }
        state.totalBytes = remainder.contentRange.total;
      }
    }
    if (remainder.bytes.byteLength === 0) {
      throw new Error(`WGPK pack truncated ${truncLabel} from "${url}": received 0 bytes at offset ${have}/${tableEnd}`);
    }
    const copyLen = Math.min(remainder.bytes.byteLength, tableEnd - have);
    indexBytes.set(remainder.bytes.subarray(0, copyLen), have);
    return have + copyLen;
  }

  async function reloadStaleIndexOnPack(pack, fetcher, observedGeneration) {
    if (pack._indexGeneration !== observedGeneration) {
      return;
    }
    if (pack._indexReloadPromise !== null) {
      await pack._indexReloadPromise;
      return;
    }
    if (!pack.url) {
      throw new Error('Cannot reload stale WGPK index: ranged pack has no URL');
    }

    const bin = getBinaryFormatOrThrow();
    const resetGenBefore = pack._resetGeneration || 0;

    const reloadPromise = (async () => {
      if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
        throw pack._resetReason || createAbortError(null);
      }
      // Immediately drop stale cached WGSL payloads (preserving _pinnedHashes so hot hashes
      // re-pin automatically once re-fetched from the refreshed offsets).
      pack.clearWgslCache({ keepPinned: false });

      const initialBytes = Math.max(
        WGPK_HEADER_BYTES,
        pack._initialRangeBytes || DEFAULT_INITIAL_RANGE_BYTES
      );
      const initialChunk = await pack._fetchRangeChunkBounded(fetcher, 0, initialBytes - 1, {
        priority: true,
      });
      pack._rangeBytesFetched += sanitizeNonNegativeInt(initialChunk.bytes.byteLength, 0);
      pack._statsVersion += 1;

      let etag = normalizeHeaderString(initialChunk.etag);
      let lastModified = normalizeHeaderString(initialChunk.lastModified);
      let totalBytes =
        initialChunk.totalSize !== undefined && initialChunk.totalSize !== null
          ? initialChunk.totalSize
          : initialChunk.contentRange
            ? initialChunk.contentRange.total
            : null;
      let indexBytes;

      if (initialChunk.status !== 206) {
        totalBytes = initialChunk.bytes.byteLength;
        const fullHeader = bin.parseWgpkHeader(initialChunk.bytes);
        indexBytes = initialChunk.bytes.subarray(0, fullHeader.dataStart);
      } else {
        if (initialChunk.contentRange && initialChunk.contentRange.start !== 0) {
          throw new Error(
            `WGPK stale index reload from "${pack.url}" started at byte ${initialChunk.contentRange.start} (expected 0)`
          );
        }
        const header = bin.parseWgpkHeader(initialChunk.bytes);
        const tableEnd = header.dataStart;
        if (totalBytes !== null && totalBytes < tableEnd) {
          throw new Error(
            `WGPK pack truncated on reload: ${totalBytes} total bytes (header + ${header.entryCount} entry table records require at least ${tableEnd} bytes)`
          );
        }
        const maxTocBytes = Math.max(
          DEFAULT_MAX_FULL_FALLBACK_BYTES,
          typeof pack._maxFullFallbackBytes === 'number' ? pack._maxFullFallbackBytes : 0
        );
        if (tableEnd > maxTocBytes) {
          throw new Error(
            `WGPK pack entry table on reload exceeds safety limit (${tableEnd} bytes > ${maxTocBytes} bytes for ${header.entryCount} entries)`
          );
        }
        if (initialChunk.bytes.byteLength >= tableEnd) {
          indexBytes = initialChunk.bytes.slice(0, tableEnd);
        } else {
          indexBytes = new Uint8Array(tableEnd);
          indexBytes.set(initialChunk.bytes, 0);
          let have = initialChunk.bytes.byteLength;
          let tocChunks = 0;

          while (have < tableEnd) {
            if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
              throw pack._resetReason || createAbortError(null);
            }
            tocChunks += 1;
            if (tocChunks > DEFAULT_MAX_CONTINUATION_CHUNKS) {
              throw new Error(
                `WGPK table continuation reload exceeded maximum chunk count (${DEFAULT_MAX_CONTINUATION_CHUNKS}) from "${pack.url}"`
              );
            }
            const remainder = await pack._fetchRangeChunkBounded(fetcher, have, tableEnd - 1, {
              priority: true,
            });
            if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
              throw pack._resetReason || createAbortError(null);
            }
            pack._rangeBytesFetched += sanitizeNonNegativeInt(remainder.bytes.byteLength, 0);
            pack._statsVersion += 1;

            if (remainder.status !== 206) {
              totalBytes = remainder.bytes.byteLength;
              const fullHeader = bin.parseWgpkHeader(remainder.bytes);
              indexBytes = remainder.bytes.subarray(0, fullHeader.dataStart);
              etag = normalizeHeaderString(remainder.etag) ?? etag;
              lastModified = normalizeHeaderString(remainder.lastModified) ?? lastModified;
              break;
            }

            const tocState = { etag, lastModified, totalBytes };
            have = applyTocContinuationChunk(
              remainder,
              tocState,
              have,
              tableEnd,
              indexBytes,
              pack.url,
              'mid-reload',
              'reload',
              'while reloading entry table'
            );
            etag = tocState.etag;
            lastModified = tocState.lastModified;
            totalBytes = tocState.totalBytes;
          }
        }
      }

      const header = bin.parseWgpkHeader(indexBytes);
      const { rawEntries, stageCounts, totalPayloadBytes, maxEnd } = bin.parseWgpkEntryTable(
        indexBytes,
        header,
        totalBytes
      );

      if (pack._destroyed || (pack._resetGeneration || 0) !== resetGenBefore) {
        throw pack._resetReason || createAbortError(null);
      }

      pack.version = header.version;
      pack.entryBytes = header.entryBytes;
      pack.flags = header.flags;
      pack.byteLength = totalBytes !== null ? totalBytes : Math.max(header.dataStart, maxEnd);
      pack.dataStart = header.dataStart;
      pack.payloadBytes = totalPayloadBytes;
      pack._stageCounts = stageCounts;
      pack.etag = etag;
      pack.lastModified = lastModified;
      pack.totalSize = totalBytes;
      pack._entryList = bin.populateRangedIndexEntries(
        rawEntries,
        pack._wgslCache,
        pack._pinnedWgslCache,
        pack.entries,
        pack._byHex
      );
      pack._indexGeneration += 1;
      pack._staleIndexReloads += 1;
      pack._statsVersion += 1;
      if (typeof pack._onIndexReloaded === 'function') {
        pack._onIndexReloaded(pack);
      }
    })();

    pack._indexReloadPromise = reloadPromise;
    try {
      await reloadPromise;
    } finally {
      if (pack._indexReloadPromise === reloadPromise) {
        pack._indexReloadPromise = null;
      }
    }
  }

  async function getWgslAsyncOnPack(pack, hash, opts = null) {
    if (pack._destroyed) {
      throw pack._resetReason || createAbortError(null);
    }
    if (pack._indexReloadPromise !== null) {
      await pack._indexReloadPromise;
      if (pack._destroyed) {
        throw pack._resetReason || createAbortError(null);
      }
    }

    let key;
    let staticEntry;
    if (pack._dynamicEntries.size === 0) {
      if (typeof hash === 'bigint' && hash >= 0n && hash <= U64_MAX) {
        key = hash;
        staticEntry = pack.entries.get(key);
      } else if (typeof hash === 'string') {
        staticEntry = pack._byHex.get(hash);
        if (staticEntry !== undefined) {
          key = staticEntry.hash;
        } else {
          key = normalizeHash(hash);
          staticEntry = pack.entries.get(key);
        }
      } else {
        key = pack._resolveHashKey(hash);
        staticEntry = pack.entries.get(key);
      }
    } else {
      key =
        typeof hash === 'bigint' && hash >= 0n && hash <= U64_MAX
          ? hash
          : pack._resolveHashKey(hash);
      const dynamicEntry = pack._dynamicEntries.get(key);
      if (dynamicEntry) {
        pack._dynamicHits += 1;
        pack._statsVersion += 1;
        return dynamicEntry.wgsl;
      }
      staticEntry = pack.entries.get(key);
    }

    if (!staticEntry) {
      return null;
    }

    if (pack.mode !== 'ranged') {
      pack._cacheHits += 1;
      pack._statsVersion += 1;
      return staticEntry.wgsl;
    }

    // Check bounded in-memory hot-hash LRU cache first.
    const cached = pack._touchWgslCache(key);
    if (cached !== undefined) {
      pack._cacheHits += 1;
      pack._lruHits += 1;
      pack._statsVersion += 1;
      return cached.wgsl;
    }

    // Zero-length payload needs no HTTP Range request.
    const length = staticEntry.length >>> 0;
    if (length === 0) {
      pack._cacheMisses += 1;
      pack._lruMisses += 1;
      pack._statsVersion += 1;
      pack._putWgslCache(key, '', 0);
      return '';
    }

    // Deduplicate concurrent in-flight fetches (including active coalesced prefetch batches)
    // before acquiring a range fetch slot.
    const existingPromise = pack._inFlightFetches.get(key);
    if (existingPromise !== undefined) {
      pack._inFlightCoalesced += 1;
      pack._statsVersion += 1;
      return existingPromise;
    }

    pack._cacheMisses += 1;
    pack._lruMisses += 1;
    pack._statsVersion += 1;
    const fetcher = pack._fetch ?? globalThis.fetch;
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for ranged getWgslAsync');
    }

    const bin = getBinaryFormatOrThrow();

    // Preserve full non-negative safe integer byte offsets (WGPK v1 u32 and WGPK v2 >4 GiB u64
    // offsets up to Number.MAX_SAFE_INTEGER) without 32-bit wraparound.
    const start = normalizeSafeOffset(staticEntry.offset);
    const end = computeInclusiveRangeEnd(start, length, 'shader payload');
    const generationBeforeFetch = pack._indexGeneration;
    const resetGenBeforeFetch = pack._resetGeneration || 0;

    let settled = false;
    let fetchPromise;
    fetchPromise = (async () => {
      try {
        let currentEntry = staticEntry;
        let currentStart = start;
        let currentLength = length;
        let currentEnd = end;
        let observedGeneration = generationBeforeFetch;
        let reloaded = false;

        for (;;) {
          if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
            throw pack._resetReason || createAbortError(null);
          }
          let chunk = null;
          let fetchErr = null;
          let staleReason = null;

          try {
            const explicitPriority = Boolean(opts && opts.priority === true);
            const explicitAhead = opts && typeof opts.ahead === 'boolean' ? opts.ahead : null;
            const isAhead =
              explicitPriority ||
              (explicitAhead !== null ? explicitAhead : isGraphicsAheadStage(currentEntry.stageCode));
            const fetchOpts =
              isAhead && !explicitPriority && currentLength <= DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES
                ? {
                    ahead: true,
                    demand: {
                      key,
                      start: currentStart,
                      end: currentStart + currentLength,
                      length: currentLength,
                      generation: observedGeneration,
                      resetGen: resetGenBeforeFetch,
                    },
                  }
                : explicitPriority
                  ? { priority: true, ahead: true }
                  : isAhead
                    ? AHEAD_LANE_FETCH_OPTS
                    : null;
            chunk = await fetchRangeSpanCompleteOnPack(
              pack,
              fetcher,
              currentStart,
              currentEnd,
              fetchOpts
            );
          } catch (err) {
            fetchErr = err;
            staleReason = pack._detectErrorStaleReason(err);
          }

          if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
            throw pack._resetReason || createAbortError(null);
          }

          if (fetchErr !== null) {
            if (staleReason === null || reloaded || !pack.url) {
              throw fetchErr;
            }
          } else {
            if (!chunk._coalescedPeer) {
              const fetchedBytes =
                chunk._wireBytes !== undefined ? chunk._wireBytes : chunk.bytes.byteLength;
              pack._rangeBytesFetched +=
                sanitizeNonNegativeInt(fetchedBytes, 0) +
                sanitizeNonNegativeInt(chunk._preContinuationBytes, 0);
              pack._statsVersion += 1;
            }

            staleReason = chunk._midSpanStale
              ? 'pack metadata changed mid-range continuation'
              : pack._detectChunkStaleReason(chunk);
            if (staleReason === null && !reloaded && pack._indexGeneration !== observedGeneration) {
              staleReason = 'index reloaded while range fetch was in flight';
            }

            if (staleReason === null) {
              let payloadBytes = null;
              if (chunk.status === 206) {
                if (chunk.contentRange && chunk.contentRange.start !== currentStart) {
                  throw new Error(
                    `WGPK ranged fetch mismatch for ${currentEntry.hashHex}: expected start byte ${currentStart}, got ${chunk.contentRange.start}`
                  );
                }
                if (chunk.bytes.byteLength < currentLength) {
                  if (
                    !reloaded &&
                    pack.url &&
                    (pack.etag !== null || pack.totalSize !== null || pack.lastModified !== null)
                  ) {
                    staleReason = `truncated ranged payload (expected ${currentLength}, got ${chunk.bytes.byteLength})`;
                  } else {
                    throw new Error(
                      `WGPK ranged payload truncated for ${currentEntry.hashHex}: expected ${currentLength} bytes, received ${chunk.bytes.byteLength}`
                    );
                  }
                } else {
                  payloadBytes = chunk.bytes.subarray(0, currentLength);
                }
              } else {
                const sliceEnd = currentStart + currentLength;
                if (chunk.bytes.byteLength < sliceEnd) {
                  throw new Error(
                    `WGPK full response truncated for ${currentEntry.hashHex}: need byte range [${currentStart}..${sliceEnd}), received ${chunk.bytes.byteLength} bytes`
                  );
                }
                payloadBytes = chunk.bytes.subarray(currentStart, sliceEnd);
              }

              if (staleReason === null) {
                const entryIdx =
                  currentEntry._index !== undefined ? currentEntry._index : currentEntry.hashHex;
                let wgsl = null;
                try {
                  wgsl = bin.decodeUtf8Strict(payloadBytes, entryIdx);
                } catch (decodeErr) {
                  if (!reloaded && pack.url) {
                    staleReason = 'invalid UTF-8 payload (possible shifted offsets)';
                  } else {
                    throw decodeErr;
                  }
                }
                if (staleReason === null) {
                  if (!reloaded && pack.url && bin.looksLikeMidShaderCorruption(wgsl)) {
                    staleReason = 'mid-shader offset corruption detected';
                  } else {
                    if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
                      throw pack._resetReason || createAbortError(null);
                    }
                    if (pack._rangedDecodeCounter) pack._rangedDecodeCounter.count += 1;
                    if (currentEntry._wasTextReleased) {
                      currentEntry._wasTextReleased = false;
                      pack._wgslTextLazyRedecodes += 1;
                    }
                    pack._putWgslCache(key, wgsl, currentLength);
                    return wgsl;
                  }
                }
              }
            }
          }

          if (!reloaded && pack.url) {
            reloaded = true;
            await pack._reloadStaleIndex(fetcher, observedGeneration);
            if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
              throw pack._resetReason || createAbortError(null);
            }
            observedGeneration = pack._indexGeneration;
            const refreshed = pack.entries.get(key);
            if (!refreshed) return null;
            currentEntry = refreshed;
            currentLength = refreshed.length >>> 0;
            if (currentLength === 0) {
              pack._putWgslCache(key, '', 0);
              return '';
            }
            currentStart = normalizeSafeOffset(refreshed.offset);
            currentEnd = computeInclusiveRangeEnd(currentStart, currentLength, 'shader payload');
            continue;
          }

          throw new Error(
            `WGPK stale pack mismatch (${staleReason}) persisted after index reload for ${currentEntry.hashHex}`
          );
        }
      } finally {
        settled = true;
        if (pack._inFlightFetches.get(key) === fetchPromise) {
          pack._inFlightFetches.delete(key);
          pack._statsVersion += 1;
        }
      }
    })();

    if (!settled) {
      pack._inFlightFetches.set(key, fetchPromise);
      pack._statsVersion += 1;
    }
    if (fetchStatsMod) {
      fetchStatsMod.trackShaderFetch(fetchPromise, staticEntry);
    }
    return fetchPromise;
  }

  async function prefetchHashesOnPack(pack, hashes, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const maxGapBytes = resolvePrefetchMaxGapBytes(
      opts,
      pack._prefetchMaxGapBytes !== null
        ? pack._prefetchMaxGapBytes
        : DEFAULT_MAX_COALESCE_GAP_BYTES
    );
    const maxSpanBytes = resolvePrefetchMaxSpanBytes(
      opts,
      pack._prefetchMaxSpanBytes !== null
        ? pack._prefetchMaxSpanBytes
        : DEFAULT_MAX_COALESCE_SPAN_BYTES
    );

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

    if (pack._destroyed) {
      throw pack._resetReason || createAbortError(null);
    }

    if (pack._indexReloadPromise !== null) {
      await pack._indexReloadPromise;
      if (pack._destroyed) {
        throw pack._resetReason || createAbortError(null);
      }
    }

    const seen = new Set();
    let requested = 0;
    let cached = 0;
    let inFlight = 0;
    let missing = 0;
    const toFetch = [];
    const inFlightPromises = [];

    for (const rawHash of hashes) {
      const key = pack._resolveHashKey(rawHash);
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      requested += 1;

      if (pack._dynamicEntries.has(key)) {
        cached += 1;
        continue;
      }

      const staticEntry = pack.entries.get(key);
      if (!staticEntry) {
        missing += 1;
        continue;
      }

      if (pack.mode !== 'ranged') {
        void staticEntry.wgsl;
        cached += 1;
        continue;
      }

      if (pack._touchWgslCache(key) !== undefined) {
        cached += 1;
        continue;
      }

      const length = staticEntry.length >>> 0;
      if (length === 0) {
        pack._putWgslCache(key, '', 0);
        cached += 1;
        continue;
      }

      const existingPromise = pack._inFlightFetches.get(key);
      if (existingPromise !== undefined) {
        pack._inFlightCoalesced += 1;
        pack._statsVersion += 1;
        inFlight += 1;
        inFlightPromises.push(existingPromise);
        continue;
      }

      const start = normalizeSafeOffset(staticEntry.offset);
      toFetch.push({
        key,
        entry: staticEntry,
        offset: start,
        start,
        length,
        end: start + length,
      });
    }

    if (toFetch.length === 0) {
      if (inFlightPromises.length > 0) {
        await Promise.all(inFlightPromises);
      }
      return {
        requested,
        prefetched: 0,
        cached,
        inFlight,
        missing,
        batches: 0,
        bytesFetched: 0,
      };
    }

    const fetcher = pack._fetch ?? globalThis.fetch;
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for ranged prefetchHashes');
    }

    const bin = getBinaryFormatOrThrow();

    // Sort by ascending byte offset and coalesce nearby ranges within maxGapBytes & maxSpanBytes.
    const batches = coalesceEntryRanges(toFetch, {
      maxCoalesceGapBytes: maxGapBytes,
      maxCoalesceSpanBytes: maxSpanBytes,
    });

    let prefetched = 0;
    let completedBatches = 0;
    let bytesFetched = 0;

    const generationBeforeFetch = pack._indexGeneration;
    const resetGenBeforeFetch = pack._resetGeneration || 0;

    const recordCoalescedSpanStats = (span) => {
      if (span.entries.length > 1) {
        pack._coalescedRangeFetches += 1;
        pack._coalescedEntriesFetched += span.entries.length;
        pack._httpRequestsSavedByCoalescing += span.entries.length - 1;
        pack._coalescedGapBytes += sanitizeNonNegativeInt(span.gapBytes, 0);
        pack._statsVersion += 1;
      }
    };

    // Register per-hash in-flight promises synchronously BEFORE awaiting any batch so concurrent
    // getWgslAsync() or prefetchHashes() calls deduplicate cleanly onto the coalesced batch.
    const batchPromises = new Array(batches.length);
    for (let bIdx = 0; bIdx < batches.length; bIdx += 1) {
      const batch = batches[bIdx];
      const bEntries = batch.entries;
      const deferreds = new Array(bEntries.length);
      for (let eIdx = 0; eIdx < bEntries.length; eIdx += 1) {
        const item = bEntries[eIdx];
        const deferred = {
          item,
          promise: null,
          resolve: null,
          reject: null,
          settled: false,
        };
        const promise = new Promise((res, rej) => {
          deferred.resolve = (val) => {
            if (!deferred.settled) {
              deferred.settled = true;
              res(val);
            }
          };
          deferred.reject = (err) => {
            if (!deferred.settled) {
              deferred.settled = true;
              rej(err);
            }
          };
        });
        // Prevent unhandled rejection noise if the batch fails and only prefetchHashes() catches.
        promise.catch(() => {});
        deferred.promise = promise;
        pack._inFlightFetches.set(item.key, promise);
        deferreds[eIdx] = deferred;
      }
      pack._statsVersion += 1;

      const clearInFlight = () => {
        let cleared = false;
        for (let i = 0; i < deferreds.length; i += 1) {
          const { item, promise } = deferreds[i];
          if (pack._inFlightFetches.get(item.key) === promise) {
            pack._inFlightFetches.delete(item.key);
            cleared = true;
          }
        }
        if (cleared) {
          pack._statsVersion += 1;
        }
      };

      const retryAfterStaleReload = async () => {
        await pack._reloadStaleIndex(fetcher, generationBeforeFetch);
        if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
          throw pack._resetReason || createAbortError(null);
        }
        const decodedResults = new Array(deferreds.length);
        let firstError = null;
        const refreshedItems = [];

        for (let i = 0; i < deferreds.length; i += 1) {
          const { item } = deferreds[i];
          const refreshed = pack.entries.get(item.key);
          if (!refreshed) {
            decodedResults[i] = { ok: true, wgsl: null };
            continue;
          }
          const refreshedLen = refreshed.length >>> 0;
          if (refreshedLen === 0) {
            pack._putWgslCache(item.key, '', 0);
            prefetched += 1;
            pack._prefetchShaders += 1;
            pack._statsVersion += 1;
            decodedResults[i] = { ok: true, wgsl: '' };
            continue;
          }
          const rStart = normalizeSafeOffset(refreshed.offset);
          refreshedItems.push({
            deferredIndex: i,
            key: item.key,
            entry: refreshed,
            offset: rStart,
            start: rStart,
            length: refreshedLen,
            end: rStart + refreshedLen,
          });
        }

        const refreshedSpans = coalesceEntryRanges(refreshedItems, {
          maxCoalesceGapBytes: maxGapBytes,
          maxCoalesceSpanBytes: maxSpanBytes,
        });

        await Promise.all(
          refreshedSpans.map(async (rSpan) => {
            let retryChunk;
            try {
              retryChunk = await fetchRangeSpanCompleteOnPack(
                pack,
                fetcher,
                rSpan.start,
                rSpan.rangeEnd
              );
            } catch (retryErr) {
              if (firstError === null) {
                firstError = retryErr;
              }
              for (let j = 0; j < rSpan.entries.length; j += 1) {
                decodedResults[rSpan.entries[j].deferredIndex] = { ok: false, err: retryErr };
              }
              return;
            }

            if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
              const abortErr = pack._resetReason || createAbortError(null);
              if (firstError === null) {
                firstError = abortErr;
              }
              for (let j = 0; j < rSpan.entries.length; j += 1) {
                decodedResults[rSpan.entries[j].deferredIndex] = { ok: false, err: abortErr };
              }
              return;
            }

            const retryChunkBytes =
              sanitizeNonNegativeInt(retryChunk.bytes.byteLength, 0) +
              sanitizeNonNegativeInt(retryChunk._preContinuationBytes, 0);
            pack._rangeBytesFetched += retryChunkBytes;
            pack._statsVersion += 1;
            bytesFetched += retryChunkBytes;

            const retryStale = retryChunk._midSpanStale
              ? 'pack metadata changed mid-range continuation'
              : pack._detectChunkStaleReason(retryChunk);
            if (retryStale !== null) {
              const staleErr = new Error(
                `WGPK stale pack mismatch (${retryStale}) persisted after index reload for ${rSpan.entries[0].entry.hashHex}`
              );
              if (firstError === null) {
                firstError = staleErr;
              }
              for (let j = 0; j < rSpan.entries.length; j += 1) {
                decodedResults[rSpan.entries[j].deferredIndex] = { ok: false, err: staleErr };
              }
              return;
            }

            try {
              if (retryChunk.status === 206) {
                if (retryChunk.contentRange && retryChunk.contentRange.start !== rSpan.start) {
                  throw new Error(
                    `WGPK ranged prefetch mismatch: expected start byte ${rSpan.start}, got ${retryChunk.contentRange.start}`
                  );
                }
                if (retryChunk.bytes.byteLength < rSpan.spanBytes) {
                  throw new Error(
                    `WGPK ranged prefetch truncated: expected ${rSpan.spanBytes} bytes for [${rSpan.start}..${rSpan.end}), received ${retryChunk.bytes.byteLength}`
                  );
                }
              } else if (retryChunk.bytes.byteLength < rSpan.end) {
                throw new Error(
                  `WGPK full prefetch response truncated: need byte range [${rSpan.start}..${rSpan.end}), received ${retryChunk.bytes.byteLength} bytes`
                );
              }
            } catch (boundsErr) {
              if (firstError === null) {
                firstError = boundsErr;
              }
              for (let j = 0; j < rSpan.entries.length; j += 1) {
                decodedResults[rSpan.entries[j].deferredIndex] = { ok: false, err: boundsErr };
              }
              return;
            }

            for (let j = 0; j < rSpan.entries.length; j += 1) {
              const rItem = rSpan.entries[j];
              const relStart = retryChunk.status === 206 ? rItem.start - rSpan.start : rItem.start;
              const payloadBytes = retryChunk.bytes.subarray(relStart, relStart + rItem.length);
              const entryIdx =
                rItem.entry._index !== undefined ? rItem.entry._index : rItem.entry.hashHex;
              try {
                const wgsl = bin.decodeUtf8Strict(payloadBytes, entryIdx);
                if (pack._rangedDecodeCounter) {
                  pack._rangedDecodeCounter.count += 1;
                }
                if (rItem.entry._wasTextReleased) {
                  rItem.entry._wasTextReleased = false;
                  pack._wgslTextLazyRedecodes += 1;
                }
                pack._putWgslCache(rItem.key, wgsl, rItem.length);
                prefetched += 1;
                pack._prefetchShaders += 1;
                decodedResults[rItem.deferredIndex] = { ok: true, wgsl };
              } catch (decodeErr) {
                if (firstError === null) {
                  firstError = decodeErr;
                }
                decodedResults[rItem.deferredIndex] = { ok: false, err: decodeErr };
              }
            }

            recordCoalescedSpanStats(rSpan);
            pack._prefetchBatches += 1;
            pack._statsVersion += 1;
            completedBatches += 1;
          })
        );

        clearInFlight();

        for (let i = 0; i < deferreds.length; i += 1) {
          const res = decodedResults[i];
          if (res && res.ok) {
            deferreds[i].resolve(res.wgsl);
          } else {
            deferreds[i].reject(res ? res.err : firstError);
          }
        }

        if (firstError !== null) {
          throw firstError;
        }
      };

      const runStaleReload = async () => {
        try {
          await retryAfterStaleReload();
        } catch (reloadErr) {
          clearInFlight();
          for (let i = 0; i < deferreds.length; i += 1) {
            deferreds[i].reject(reloadErr);
          }
          throw reloadErr;
        }
      };

      batchPromises[bIdx] = (async () => {
        try {
          let chunk;
          try {
            chunk = await fetchRangeSpanCompleteOnPack(pack, fetcher, batch.start, batch.rangeEnd);
          } catch (err) {
            if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
              throw pack._resetReason || createAbortError(null);
            }
            if (
              pack.url &&
              (pack._detectErrorStaleReason(err) !== null ||
                pack._indexGeneration !== generationBeforeFetch)
            ) {
              await runStaleReload();
              return;
            }
            clearInFlight();
            for (let i = 0; i < deferreds.length; i += 1) {
              deferreds[i].reject(err);
            }
            throw err;
          }

          if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
            throw pack._resetReason || createAbortError(null);
          }

          const chunkBytes =
            sanitizeNonNegativeInt(chunk.bytes.byteLength, 0) +
            sanitizeNonNegativeInt(chunk._preContinuationBytes, 0);
          pack._rangeBytesFetched += chunkBytes;
          pack._statsVersion += 1;
          bytesFetched += chunkBytes;

          if (
            pack.url &&
            (chunk._midSpanStale ||
              pack._detectChunkStaleReason(chunk) !== null ||
              pack._indexGeneration !== generationBeforeFetch)
          ) {
            await runStaleReload();
            return;
          }

          const expectedSpan = batch.spanBytes;
          let truncatedStale = false;
          try {
            if (chunk.status === 206) {
              if (chunk.contentRange && chunk.contentRange.start !== batch.start) {
                throw new Error(
                  `WGPK ranged prefetch mismatch: expected start byte ${batch.start}, got ${chunk.contentRange.start}`
                );
              }
              if (chunk.bytes.byteLength < expectedSpan) {
                if (
                  pack.url &&
                  (pack.etag !== null || pack.totalSize !== null || pack.lastModified !== null)
                ) {
                  truncatedStale = true;
                } else {
                  throw new Error(
                    `WGPK ranged prefetch truncated: expected ${expectedSpan} bytes for [${batch.start}..${batch.end}), received ${chunk.bytes.byteLength}`
                  );
                }
              }
            } else if (chunk.bytes.byteLength < batch.end) {
              throw new Error(
                `WGPK full prefetch response truncated: need byte range [${batch.start}..${batch.end}), received ${chunk.bytes.byteLength} bytes`
              );
            }
          } catch (err) {
            clearInFlight();
            for (let i = 0; i < deferreds.length; i += 1) {
              deferreds[i].reject(err);
            }
            throw err;
          }

          if (truncatedStale) {
            await runStaleReload();
            return;
          }

          const decodedResults = new Array(deferreds.length);
          let firstDecodeError = null;
          let detectedMidShaderCorruption = false;
          for (let i = 0; i < deferreds.length; i += 1) {
            const { item } = deferreds[i];
            const relStart = chunk.status === 206 ? item.start - batch.start : item.start;
            const payloadBytes = chunk.bytes.subarray(relStart, relStart + item.length);
            const entryIdx =
              item.entry._index !== undefined ? item.entry._index : item.entry.hashHex;
            try {
              const wgsl = bin.decodeUtf8Strict(payloadBytes, entryIdx);
              if (pack.url && bin.looksLikeMidShaderCorruption(wgsl)) {
                detectedMidShaderCorruption = true;
                break;
              }
              decodedResults[i] = { ok: true, wgsl };
            } catch (decodeErr) {
              if (firstDecodeError === null) {
                firstDecodeError = decodeErr;
              }
              decodedResults[i] = { ok: false, err: decodeErr };
            }
          }

          if (detectedMidShaderCorruption) {
            await runStaleReload();
            return;
          }

          if ((pack._resetGeneration || 0) !== resetGenBeforeFetch) {
            throw pack._resetReason || createAbortError(null);
          }

          for (let i = 0; i < deferreds.length; i += 1) {
            const res = decodedResults[i];
            if (res.ok) {
              const { item } = deferreds[i];
              if (pack._rangedDecodeCounter) {
                pack._rangedDecodeCounter.count += 1;
              }
              if (item.entry._wasTextReleased) {
                item.entry._wasTextReleased = false;
                pack._wgslTextLazyRedecodes += 1;
              }
              pack._putWgslCache(item.key, res.wgsl, item.length);
              prefetched += 1;
              pack._prefetchShaders += 1;
            }
          }

          recordCoalescedSpanStats(batch);
          pack._prefetchBatches += 1;
          pack._statsVersion += 1;
          completedBatches += 1;
          clearInFlight();

          for (let i = 0; i < deferreds.length; i += 1) {
            const res = decodedResults[i];
            if (res.ok) {
              deferreds[i].resolve(res.wgsl);
            } else {
              deferreds[i].reject(res.err);
            }
          }

          if (firstDecodeError !== null) {
            throw firstDecodeError;
          }
        } catch (unexpectedErr) {
          clearInFlight();
          for (let i = 0; i < deferreds.length; i += 1) {
            if (!deferreds[i].settled) {
              deferreds[i].reject(unexpectedErr);
            }
          }
          throw unexpectedErr;
        } finally {
          clearInFlight();
          for (let i = 0; i < deferreds.length; i += 1) {
            if (!deferreds[i].settled) {
              deferreds[i].reject(
                new Error('WGPK prefetch batch exited without settling shader promise')
              );
            }
          }
        }
      })();
    }

    if (inFlightPromises.length > 0) {
      for (let i = 0; i < inFlightPromises.length; i += 1) {
        batchPromises.push(inFlightPromises[i]);
      }
    }
    await Promise.all(batchPromises);

    return {
      requested,
      prefetched,
      cached,
      inFlight,
      missing,
      batches: completedBatches,
      bytesFetched,
    };
  }

  // ---- Pack Stats Snapshot Builder (O(1) steady-state cached) ----

  function computePackStats(pack) {
    const decodedCount = pack._getDecodedCount();
    if (
      pack._cachedStats !== null &&
      pack._cachedStatsVersion === pack._statsVersion &&
      pack._cachedStatsDecodedCount === decodedCount
    ) {
      const c = pack._cachedStats;
      return {
        ...c,
        stageCounts: { ...c.stageCounts },
        dynamicStageCounts: { ...c.dynamicStageCounts },
      };
    }

    const entryCount = pack._entryList.length;
    let dynamicOverrideCount = 0;
    let dynamicPayloadBytes = 0;
    const dynamicStageCounts = { vertex: 0, fragment: 0, compute: 0 };

    for (const entry of pack._dynamicEntries.values()) {
      if (pack.entries.has(entry.hash)) {
        dynamicOverrideCount += 1;
      }
      dynamicPayloadBytes += entry.length;
      dynamicStageCounts[entry.stage] += 1;
    }

    const rangeFetchCount = sanitizeNonNegativeInt(pack._rangeFetches, 0);
    const rangeBytesFetched = sanitizeNonNegativeInt(pack._rangeBytesFetched, 0);
    const rangeFetchRetries = sanitizeNonNegativeInt(pack._rangeFetchRetries, 0);
    const staleIndexReloads = sanitizeNonNegativeInt(pack._staleIndexReloads, 0);
    const activeRangeFetches = sanitizeNonNegativeInt(pack._activeRangeFetches, 0);
    const peakConcurrentRangeFetches = sanitizeNonNegativeInt(
      pack._peakConcurrentRangeFetches,
      0
    );
    const cacheHits = sanitizeNonNegativeInt(pack._cacheHits, 0);
    const cacheMisses = sanitizeNonNegativeInt(pack._cacheMisses, 0);
    const lruHits = sanitizeNonNegativeInt(pack._lruHits, 0);
    const lruMisses = sanitizeNonNegativeInt(pack._lruMisses, 0);
    const cachedWgslBytes = sanitizeNonNegativeInt(pack._cachedWgslBytes, 0);
    const lruBytes = cachedWgslBytes;
    const pinnedBytes = sanitizeNonNegativeInt(pack._pinnedWgslBytes, 0);
    const pinnedCount = sanitizeNonNegativeInt(pack._pinnedHashes.size, 0);
    const pinnedCachedEntries = sanitizeNonNegativeInt(pack._pinnedWgslCache.size, 0);
    const cachedWgslEntries = sanitizeNonNegativeInt(
      pack._pinnedWgslCache.size + pack._wgslCache.size,
      0
    );
    const lruEvictions = sanitizeNonNegativeInt(pack._wgslCacheEvictions, 0);
    const prefetchBatches = sanitizeNonNegativeInt(pack._prefetchBatches, 0);
    const prefetchShaders = sanitizeNonNegativeInt(pack._prefetchShaders, 0);
    const coalescedRangeFetches = sanitizeNonNegativeInt(pack._coalescedRangeFetches, 0);
    const coalescedEntriesFetched = sanitizeNonNegativeInt(pack._coalescedEntriesFetched, 0);
    const httpRequestsSavedByCoalescing = sanitizeNonNegativeInt(
      pack._httpRequestsSavedByCoalescing,
      0
    );
    const coalescedGapBytes = sanitizeNonNegativeInt(pack._coalescedGapBytes, 0);
    const inFlightCoalesced = sanitizeNonNegativeInt(pack._inFlightCoalesced, 0);
    const inFlightCount = sanitizeNonNegativeInt(pack._inFlightFetches.size, 0);
    const wgslTextBytesRetained = sanitizeNonNegativeInt(
      pack.mode === 'ranged'
        ? cachedWgslBytes
        : pack._bufferTextState
          ? pack._bufferTextState.retainedBytes
          : 0,
      0
    );
    const wgslTextEntriesRetained = sanitizeNonNegativeInt(
      pack.mode === 'ranged'
        ? cachedWgslEntries
        : pack._bufferTextState
          ? pack._bufferTextState.retainedEntries
          : 0,
      0
    );
    const wgslTextBytesReleased = sanitizeNonNegativeInt(
      pack.mode === 'ranged'
        ? pack._wgslTextBytesReleased
        : pack._bufferTextState
          ? pack._bufferTextState.bytesReleased
          : 0,
      0
    );
    const wgslTextReleases = sanitizeNonNegativeInt(
      pack.mode === 'ranged'
        ? pack._wgslTextReleases
        : pack._bufferTextState
          ? pack._bufferTextState.releases
          : 0,
      0
    );
    const wgslTextLazyRedecodes = sanitizeNonNegativeInt(
      pack.mode === 'ranged'
        ? pack._wgslTextLazyRedecodes
        : pack._bufferTextState
          ? pack._bufferTextState.lazyRedecodes
          : 0,
      0
    );

    const computed = {
      version: pack.version,
      entryBytes: pack.entryBytes,
      flags: pack.flags,
      mode: pack.mode,
      etag: pack.etag,
      lastModified: pack.lastModified,
      totalSize: pack.totalSize,
      entryCount,
      byteLength: pack.byteLength,
      headerBytes: WGPK_HEADER_BYTES,
      tableBytes: entryCount * pack.entryBytes,
      payloadBytes: pack.payloadBytes,
      decodedCount,
      lazyDecode: pack.lazyDecode,
      wgslTextBytesRetained,
      wgslTextEntriesRetained,
      wgslTextBytesReleased,
      wgslTextReleases,
      wgslTextLazyRedecodes,
      stageCounts: { ...pack._stageCounts },
      dynamicCount: pack._dynamicEntries.size,
      dynamicOverrideCount,
      dynamicPayloadBytes,
      dynamicHits: pack._dynamicHits,
      dynamicStageCounts,
      rangeFetches: rangeFetchCount,
      rangeFetchCount,
      rangeBytesFetched,
      rangeFetchRetries,
      staleIndexReloads,
      activeRangeFetches,
      peakConcurrentRangeFetches,
      maxConcurrentRangeFetches: pack._maxConcurrentRangeFetches,
      maxRangeFetchRetries: pack._maxRangeFetchRetries,
      cacheHits,
      cacheMisses,
      cacheEvictions: lruEvictions,
      cacheEntries: cachedWgslEntries,
      cacheBytes: cachedWgslBytes,
      pinnedCount,
      pinnedBytes,
      pinnedCachedEntries,
      lruHits,
      lruMisses,
      lruBytes,
      cachedWgslBytes,
      cachedWgslEntries,
      maxCacheBytes: pack._maxCachedWgslBytes,
      maxCachedWgslBytes: pack._maxCachedWgslBytes,
      maxCacheEntries: pack._maxCacheEntries,
      wgslCacheEvictions: lruEvictions,
      lruEvictions,
      prefetchBatches,
      prefetchCoalescedRanges: prefetchBatches,
      prefetchShaders,
      coalescedRangeFetches,
      coalescedEntriesFetched,
      httpRequestsSavedByCoalescing,
      coalescedGapBytes,
      prefetchMaxGapBytes: pack._prefetchMaxGapBytes,
      prefetchMaxSpanBytes: pack._prefetchMaxSpanBytes,
      maxCoalesceGapBytes: pack._prefetchMaxGapBytes,
      maxCoalesceSpanBytes: pack._prefetchMaxSpanBytes,
      inFlightDeduplications: inFlightCoalesced,
      inFlightCoalesced,
      inFlightCount,
    };
    pack._cachedStats = computed;
    pack._cachedStatsVersion = pack._statsVersion;
    pack._cachedStatsDecodedCount = decodedCount;
    return {
      ...computed,
      stageCounts: { ...computed.stageCounts },
      dynamicStageCounts: { ...computed.dynamicStageCounts },
    };
  }

  // ---- HTTP Range Index & Stream-Threshold Pack Loaders ----

  function validateRangedPackOptions(options) {
    const o = options && typeof options === 'object' ? options : {};
    return {
      lazyDecode: o.lazyDecode !== undefined ? Boolean(o.lazyDecode) : true,
      maxCachedWgslBytes: resolveMaxCacheBytes(o),
      maxCacheEntries: validateMaxCacheEntries(o.maxCacheEntries, null),
      maxConcurrentRangeFetches: validateMaxConcurrentRangeFetches(o.maxConcurrentRangeFetches),
      maxRangeFetchRetries: validateMaxRangeFetchRetries(o.maxRangeFetchRetries),
      rangeRetryDelayMs: validateRangeRetryDelayMs(o.rangeRetryDelayMs),
      rangeFetchTimeoutMs: validateRangeFetchTimeoutMs(o.rangeFetchTimeoutMs),
      sleepFn: validateSleepFn(o.sleepFn),
      prefetchMaxGapBytes: resolvePrefetchMaxGapBytes(o),
      prefetchMaxSpanBytes: resolvePrefetchMaxSpanBytes(o),
      initialRangeBytes: validateInitialRangeBytes(o.initialRangeBytes),
      maxFullFallbackBytes: validateMaxFullFallbackBytes(o.maxFullFallbackBytes),
      maxRangeChunkBytes: validateMaxRangeChunkBytes(o.maxRangeChunkBytes),
    };
  }

  async function finishPackIndexFromInitialChunk(
    url,
    fetcher,
    initialChunk,
    options = {},
    callbacks = {}
  ) {
    const parseBufferPack = callbacks.parseBufferPack;
    const parseIndexPack = callbacks.parseIndexPack;
    const bin = getBinaryFormatOrThrow();

    const cfg = validateRangedPackOptions(options);
    const { lazyDecode, maxRangeFetchRetries, rangeRetryDelayMs, rangeFetchTimeoutMs, sleepFn, maxFullFallbackBytes } = cfg;

    // If the server returned 200 OK instead of 206 Partial Content, fall back seamlessly to buffer mode.
    if (initialChunk.status !== 206) {
      return parseBufferPack(initialChunk.bytes, { lazyDecode });
    }

    if (initialChunk.contentRange && initialChunk.contentRange.start !== 0) {
      throw new Error(
        `WGPK initial range response from "${url}" started at byte ${initialChunk.contentRange.start} (expected 0)`
      );
    }

    let totalBytes =
      initialChunk.totalSize !== undefined && initialChunk.totalSize !== null
        ? initialChunk.totalSize
        : initialChunk.contentRange
          ? initialChunk.contentRange.total
          : null;
    let etag = normalizeHeaderString(initialChunk.etag);
    let lastModified = normalizeHeaderString(initialChunk.lastModified);
    let rangeFetches = sanitizeNonNegativeInt(
      options && options.initialRangeFetches !== undefined ? options.initialRangeFetches : 1,
      1
    );
    let rangeFetchRetries = sanitizeNonNegativeInt(
      options && options.initialRangeFetchRetries !== undefined
        ? options.initialRangeFetchRetries
        : 0,
      0
    );
    let rangeBytesFetched = sanitizeNonNegativeInt(initialChunk.bytes.byteLength, 0);

    const header = bin.parseWgpkHeader(initialChunk.bytes);
    const tableEnd = header.dataStart;

    if (totalBytes !== null && totalBytes < tableEnd) {
      throw new Error(
        `WGPK pack truncated: ${totalBytes} total bytes (header + ${header.entryCount} entry table records require at least ${tableEnd} bytes)`
      );
    }

    const maxTocBytes = Math.max(DEFAULT_MAX_FULL_FALLBACK_BYTES, maxFullFallbackBytes);
    if (tableEnd > maxTocBytes) {
      throw new Error(
        `WGPK pack entry table exceeds safety limit (${tableEnd} bytes > ${maxTocBytes} bytes for ${header.entryCount} entries)`
      );
    }

    let indexBytes;
    if (initialChunk.bytes.byteLength >= tableEnd) {
      // Entire header + entry table fit in the initial range chunk (single roundtrip!).
      // Copy only the exact index prefix so any trailing bytes are not retained in memory.
      indexBytes = initialChunk.bytes.slice(0, tableEnd);
    } else {
      // Table extends beyond the initial range chunk: fetch only the remaining table bytes.
      indexBytes = new Uint8Array(tableEnd);
      indexBytes.set(initialChunk.bytes, 0);
      let have = initialChunk.bytes.byteLength;
      let tocChunks = 0;

      while (have < tableEnd) {
        tocChunks += 1;
        if (tocChunks > DEFAULT_MAX_CONTINUATION_CHUNKS) {
          throw new Error(
            `WGPK table continuation exceeded maximum chunk count (${DEFAULT_MAX_CONTINUATION_CHUNKS}) from "${url}"`
          );
        }
        const remainder = await fetchRangeChunkWithRetry(
          fetcher,
          url,
          have,
          tableEnd - 1,
          options.fetchInit,
          {
            maxRangeFetchRetries,
            rangeRetryDelayMs,
            rangeFetchTimeoutMs,
            sleepFn,
            maxFullFallbackBytes,
            requirePartialContent: Boolean(
              totalBytes !== null &&
                maxFullFallbackBytes > 0 &&
                totalBytes > maxFullFallbackBytes
            ),
            onAttempt: () => {
              rangeFetches += 1;
            },
            onRetry: () => {
              rangeFetchRetries += 1;
            },
          }
        );

        // Server fell back to 200 OK on the continuation request: switch seamlessly to full buffer mode.
        if (remainder.status !== 206) {
          return parseBufferPack(remainder.bytes, { lazyDecode });
        }

        rangeBytesFetched += sanitizeNonNegativeInt(remainder.bytes.byteLength, 0);

        const tocState = { etag, lastModified, totalBytes };
        have = applyTocContinuationChunk(
          remainder,
          tocState,
          have,
          tableEnd,
          indexBytes,
          url,
          'while fetching entry table',
          'range',
          'while fetching entry table'
        );
        etag = tocState.etag;
        lastModified = tocState.lastModified;
        totalBytes = tocState.totalBytes;
      }
    }

    return parseIndexPack(indexBytes, {
      ...cfg,
      url,
      totalBytes,
      totalSize: totalBytes,
      etag,
      lastModified,
      fetch: fetcher,
      fetchInit: options.fetchInit,
      initialRangeFetches: rangeFetches,
      initialRangeBytesFetched: rangeBytesFetched,
      initialRangeFetchRetries: rangeFetchRetries,
    });
  }

  async function loadIndexFromUrlImpl(url, fetchImplOrOptions, maybeOptions, callbacks) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new TypeError('url must be a non-empty string');
    }
    const { fetcher, options } = resolveFetchAndOptions(fetchImplOrOptions, maybeOptions, null);
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for loadIndexFromUrl');
    }

    const {
      initialRangeBytes,
      maxFullFallbackBytes,
      maxRangeFetchRetries,
      rangeRetryDelayMs,
      rangeFetchTimeoutMs,
      sleepFn,
    } = validateRangedPackOptions(options);

    let initialRangeFetches = 0;
    let initialRangeFetchRetries = 0;
    const initialChunk = await fetchRangeChunkWithRetry(
      fetcher,
      url,
      0,
      initialRangeBytes - 1,
      options.fetchInit,
      {
        maxRangeFetchRetries,
        rangeRetryDelayMs,
        rangeFetchTimeoutMs,
        sleepFn,
        maxFullFallbackBytes,
        requirePartialContent: Boolean(options.requirePartialContent === true),
        onAttempt: () => {
          initialRangeFetches += 1;
        },
        onRetry: () => {
          initialRangeFetchRetries += 1;
        },
      }
    );
    return finishPackIndexFromInitialChunk(
      url,
      fetcher,
      initialChunk,
      {
        ...options,
        initialRangeFetches,
        initialRangeFetchRetries,
      },
      callbacks
    );
  }

  async function loadFromUrlImpl(url, fetchImplOrOptions, maybeOptions, callbacks) {
    if (typeof url !== 'string' || url.length === 0) {
      throw new TypeError('url must be a non-empty string');
    }
    const { fetcher, options } = resolveFetchAndOptions(fetchImplOrOptions, maybeOptions, null);
    if (typeof fetcher !== 'function') {
      throw new Error('No fetch implementation available for loadFromUrl');
    }

    const parseBufferPack = callbacks.parseBufferPack;
    const lazyDecode = options.lazyDecode !== undefined ? Boolean(options.lazyDecode) : true;
    const streamThresholdBytes = validateStreamThresholdBytes(options.streamThresholdBytes, 0);

    if (streamThresholdBytes > 0) {
      const {
        initialRangeBytes,
        maxFullFallbackBytes,
        maxRangeFetchRetries,
        rangeRetryDelayMs,
        rangeFetchTimeoutMs,
        sleepFn,
      } = validateRangedPackOptions(options);

      // 1. Prefer lightweight HEAD probe for Content-Length & Accept-Ranges.
      let headResolved = false;
      let useFullGet = false;
      let useRanged = false;

      const headResponse = await fetcher(
        url,
        mergeRequestInit(options.fetchInit, { method: 'HEAD', cache: 'no-store' })
      );
      cancelResponseBodyBestEffort(headResponse);
      if (headResponse && headResponse.ok) {
        const acceptRanges = getResponseHeader(headResponse, 'accept-ranges');
        const contentLength = parseNonNegativeInt(
          getResponseHeader(headResponse, 'content-length')
        );
        const rangeDisabled = Boolean(acceptRanges && acceptRanges.trim().toLowerCase() === 'none');
        if (rangeDisabled) {
          if (
            contentLength !== null &&
            contentLength > streamThresholdBytes &&
            maxFullFallbackBytes > 0 &&
            contentLength > maxFullFallbackBytes
          ) {
            const err = new Error(
              `WGSL pack "${url}" is ${contentLength} bytes (> ${maxFullFallbackBytes} byte full-buffer cap) and server returned Accept-Ranges: none; refusing full-pack download`
            );
            err.code = 'WGPK_FULL_FALLBACK_REJECTED';
            err.contentLength = contentLength;
            throw err;
          }
          headResolved = true;
          useFullGet = true;
        } else if (contentLength !== null) {
          headResolved = true;
          if (contentLength > streamThresholdBytes) {
            useRanged = true;
          } else {
            useFullGet = true;
          }
        }
      } else if (headResponse && headResponse.status !== 405 && headResponse.status !== 501) {
        const status = headResponse.status;
        const statusText = headResponse.statusText ? ` ${headResponse.statusText}` : '';
        throw new Error(`Failed to fetch WGSL pack from "${url}": HTTP ${status}${statusText}`);
      }

      if (headResolved && useRanged) {
        return loadIndexFromUrlImpl(url, fetcher, options, callbacks);
      }

      if (!headResolved && !useFullGet) {
        // 2. Fallback probe when HEAD is unsupported or lacks Content-Length: initial byte range.
        let probeFetches = 0;
        let probeRetries = 0;
        const probe = await fetchRangeChunkWithRetry(
          fetcher,
          url,
          0,
          initialRangeBytes - 1,
          options.fetchInit,
          {
            maxRangeFetchRetries,
            rangeRetryDelayMs,
            rangeFetchTimeoutMs,
            sleepFn,
            maxFullFallbackBytes,
            onAttempt: () => {
              probeFetches += 1;
            },
            onRetry: () => {
              probeRetries += 1;
            },
          }
        );
        if (probe.status !== 206) {
          return parseBufferPack(probe.bytes, { lazyDecode });
        }
        const probeTotal = probe.contentRange ? probe.contentRange.total : null;
        if (probeTotal !== null && probeTotal <= streamThresholdBytes) {
          if (
            probe.bytes.byteLength >= probeTotal &&
            (!probe.contentRange || probe.contentRange.start === 0)
          ) {
            return parseBufferPack(probe.bytes.subarray(0, probeTotal), { lazyDecode });
          }
          // Small pack larger than initialRangeBytes: fall through to full GET below.
        } else {
          return finishPackIndexFromInitialChunk(
            url,
            fetcher,
            probe,
            {
              ...options,
              initialRangeFetches: probeFetches,
              initialRangeFetchRetries: probeRetries,
            },
            callbacks
          );
        }
      }
    }

    const response = await fetcher(url, options.fetchInit);
    if (!response || !response.ok) {
      const status = response ? response.status : 'unknown';
      const statusText = response && response.statusText ? ` ${response.statusText}` : '';
      throw new Error(`Failed to fetch WGSL pack from "${url}": HTTP ${status}${statusText}`);
    }

    const buffer = await response.arrayBuffer();
    return parseBufferPack(buffer, { lazyDecode });
  }

  const api = Object.freeze({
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
    DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES,
    DEFAULT_DEMAND_COALESCE_MAX_ENTRIES,
    DEFAULT_MAX_RANGE_CHUNK_BYTES,
    DEFAULT_MAX_CONTINUATION_CHUNKS,
    getResponseHeader,
    normalizeHeaderString,
    parseNonNegativeInt,
    parseContentRange,
    parseContentRangeTotal,
    mergeRequestInit,
    resolveFetchAndOptions,
    validateMaxCachedWgslBytes,
    resolveMaxCacheBytes,
    validateMaxCacheEntries,
    validateMaxCompiledModules,
    validateReleaseSourceAfterCompile,
    validateInitialRangeBytes,
    validateStreamThresholdBytes,
    validateMaxFullFallbackBytes,
    validateMaxRangeChunkBytes,
    validateMaxConcurrentRangeFetches,
    validateMaxRangeFetchRetries,
    validateRangeRetryDelayMs,
    validateRangeFetchTimeoutMs,
    validateSleepFn,
    validatePrefetchMaxGapBytes,
    resolvePrefetchMaxGapBytes,
    validatePrefetchMaxSpanBytes,
    resolvePrefetchMaxSpanBytes,
    coalesceEntryRanges,
    createAbortError,
    defaultSleep,
    computeRangeRetryDelayMs,
    isRetryableRangeFetchError,
    fetchRangeChunk,
    fetchRangeChunkWithRetry,
    acquireRangeFetchSlotOnPack,
    abortQueuedRangeFetchesOnPack,
    releaseRangeFetchSlotOnPack,
    withRangeFetchSlotOnPack,
    WgpkRangeSemaphore,
    touchWgslCacheOnPack,
    evictOldestUnpinnedOnPack,
    enforceCacheLimitsOnPack,
    putWgslCacheOnPack,
    pinHashesOnPack,
    unpinHashesOnPack,
    clearWgslCacheOnPack,
    releaseWgslTextOnPack,
    releaseAllWgslTextOnPack,
    WgpkHotLruCache,
    abortAndResetPackRangeState,
    fetchRangeChunkBoundedOnPack,
    fetchRangeSpanCompleteOnPack,
    detectChunkStaleReasonOnPack,
    detectErrorStaleReasonOnPack,
    reloadStaleIndexOnPack,
    getWgslAsyncOnPack,
    prefetchHashesOnPack,
    computePackStats,
    finishPackIndexFromInitialChunk,
    loadIndexFromUrlImpl,
    loadFromUrlImpl,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpkRangeFetcher = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
