'use strict';

// Persistent OPFS L2 warm-cache storage, deterministic file fingerprinting, key/metadata
// validation, O(1) directory indexing, bounded write-through queue, and corruption-resilient
// fallback helpers extracted from web/workers/io_worker.js.
// Dual classic Web Worker (globalThis.PlayGta6IoOpfsStore) + Node CommonJS (module.exports).
(function initPlayGta6IoOpfsStore(globalScope) {
  const utf8Encoder = new TextEncoder();

  const DEFAULT_HOT_OPFS_RPF_ALLOWLIST = Object.freeze(['shaders.rpf', 'core_bvh4.rpf']);
  const DEFAULT_HOT_ALLOWLIST_BASES = new Set(['shaders.rpf', 'core_bvh4.rpf']);
  const OPFS_L2_STREAMING_RPF_RE = /\.rpf$/i;
  const OPFS_L2_EXCLUDE_VIDEO_RE = /(?:^|\/)movies?[^/]*\.rpf$|\.(?:bk2|bik)$/i;
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITES = 64;
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES = 16 * 1024 * 1024; // 16 MiB strict RAM cap on queued OPFS L2 write-through payloads
  const DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY = 4;
  const DEFAULT_OPFS_L2_BUSY_WRITE_YIELD_MS = 8; // Retained constant for backwards-compatible exports
  const DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS = 250; // Idle debounce before resuming OPFS L2 writes after live reads drop to 0
  const DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES = 512 * 1024; // 512 KiB: bypass small OPFS L2 IPC on loopback/localhost origins
  const DEFAULT_OPFS_L2_MAX_BYTES = 2 * 1024 * 1024 * 1024; // 2 GiB bounded OPFS L2 SSD cap (quota-clamped <= 25%)
  const DEFAULT_OPFS_L2_FALLBACK_MAX_BYTES = 512 * 1024 * 1024; // 512 MiB conservative cap when storage.estimate() is unavailable
  const DEFAULT_OPFS_L2_QUOTA_RATIO = 0.25; // Never exceed 25% of reported origin storage quota
  const DEFAULT_OPFS_L2_PRESSURE_WARN_RATIO = 0.75;
  const DEFAULT_OPFS_L2_PRESSURE_CRITICAL_RATIO = 0.9;
  const OPFS_L2_QUOTA_REFRESH_WRITE_INTERVAL = 64;
  const MAX_OPFS_L2_TRACKED_ENTRIES = 65536;
  const OPFS_L2_CHUNK_READ_CONCURRENCY = 4;
  const MAX_FILE_FINGERPRINTS = 4096;
  const MAX_OPFS_PATH_CACHE_ENTRIES = 2048;
  const MAX_OPFS_FILE_HANDLE_CACHE = 512;

  const HEX_LUT = new Array(256);
  for (let i = 0; i < 256; i += 1) {
    HEX_LUT[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
  }

  function isLoopbackHostname(hostname) {
    if (typeof hostname !== 'string' || hostname.length === 0) {
      return false;
    }
    const h = hostname.trim().toLowerCase();
    if (h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '[::1]') {
      return true;
    }
    if (h.startsWith('127.')) {
      return /^127(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$/.test(h);
    }
    return false;
  }

  function extractHostnameFromHttpUrl(url) {
    if (typeof url !== 'string' || url.length < 8) {
      return null;
    }
    const match = /^https?:\/\/(\[[^\]]+\]|[^/?#:]+)/i.exec(url);
    return match ? match[1] : null;
  }

  function detectOriginHostname(scope) {
    try {
      const loc =
        (scope && scope.location) ||
        (typeof globalThis !== 'undefined' && globalThis && globalThis.location) ||
        (typeof location !== 'undefined' ? location : null);
      if (!loc || typeof loc !== 'object') {
        return '';
      }
      if (typeof loc.hostname === 'string' && loc.hostname.length > 0) {
        return loc.hostname;
      }
      if (typeof loc.origin === 'string' && loc.origin.length > 0) {
        const extracted = extractHostnameFromHttpUrl(loc.origin);
        if (extracted) {
          return extracted;
        }
      }
      if (typeof loc.href === 'string' && loc.href.length > 0) {
        const extracted = extractHostnameFromHttpUrl(loc.href);
        if (extracted) {
          return extracted;
        }
      }
    } catch {
      // Ignore restricted location accessors in sandboxed environments.
    }
    return '';
  }

  function basenameOfPath(posixPath) {
    const slash = posixPath.lastIndexOf('/');
    return slash < 0 ? posixPath : posixPath.slice(slash + 1);
  }

  function hasTraversalOrNulSegment(pathStr) {
    if (pathStr.includes('\0')) {
      return true;
    }
    if (!pathStr.includes('..') && !pathStr.includes('%')) {
      return false;
    }
    const parts = pathStr.replace(/\\/g, '/').split('/');
    for (let i = 0; i < parts.length; i += 1) {
      const seg = parts[i];
      if (seg === '..') {
        return true;
      }
      if (seg.includes('%')) {
        try {
          const decoded = decodeURIComponent(seg);
          if (
            decoded === '..' ||
            decoded.includes('\0') ||
            decoded.includes('/') ||
            decoded.includes('\\')
          ) {
            return true;
          }
        } catch {
          // Ignore malformed percent-escape sequences.
        }
      }
    }
    return false;
  }

  function getResponseHeader(headers, name) {
    if (!headers) {
      return null;
    }
    const lower = name.toLowerCase();
    if (typeof headers.get === 'function') {
      return headers.get(name) || headers.get(lower) || null;
    }
    if (typeof headers === 'object') {
      if (typeof headers[name] === 'string') return headers[name];
      if (typeof headers[lower] === 'string') return headers[lower];
    }
    return null;
  }

  function isQuotaExceededError(err) {
    return Boolean(
      err &&
        (err.name === 'QuotaExceededError' ||
          err.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
          err.code === 'QUOTA_EXCEEDED' ||
          err.code === 22 ||
          err.code === 1014 ||
          /quota/i.test(String(err.message || ''))),
    );
  }

  function isOpfsL2RangeFileName(fileName) {
    return typeof fileName === 'string' && /^r_\d+_\d+_.*\.bin$/.test(fileName);
  }

  function isNotFoundError(err) {
    return Boolean(
      err &&
        (err.name === 'NotFoundError' ||
          err.code === 'ENOENT' ||
          err.code === 8 ||
          /not\s*found/i.test(String(err.message || ''))),
    );
  }

  function isOpfsLockError(err) {
    return Boolean(
      err &&
        (err.name === 'NoModificationAllowedError' ||
          err.name === 'InvalidStateError' ||
          err.code === 'EBUSY' ||
          /access\s*handle|already\s*open|locked|no\s*modification\s*allowed/i.test(
            String(err.message || ''),
          )),
    );
  }

  function isValidOffsetLength(offset, unitLength) {
    return (
      typeof offset === 'number' &&
      typeof unitLength === 'number' &&
      Number.isSafeInteger(offset) &&
      Number.isSafeInteger(unitLength) &&
      offset >= 0 &&
      unitLength > 0 &&
      offset <= Number.MAX_SAFE_INTEGER - unitLength
    );
  }

  function isDetachedArrayBuffer(buf) {
    if (!buf || typeof buf !== 'object') {
      return true;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) {
      return false;
    }
    if (typeof buf.detached === 'boolean') {
      return buf.detached === true;
    }
    if (buf.byteLength !== 0) {
      return false;
    }
    try {
      new DataView(buf);
      return false;
    } catch {
      return true;
    }
  }

  function isDetachedUint8Array(bytes) {
    return Boolean(!(bytes instanceof Uint8Array) || isDetachedArrayBuffer(bytes.buffer));
  }

  function setBoundedMapEntry(map, key, value, maxSize) {
    if (map.has(key)) {
      map.delete(key);
    } else if (map.size >= maxSize) {
      const oldest = map.keys().next().value;
      if (oldest !== undefined) {
        map.delete(oldest);
      }
    }
    map.set(key, value);
  }

  function utf8ToHex(str) {
    const bytes = utf8Encoder.encode(str);
    let hex = '';
    for (let i = 0; i < bytes.length; i += 1) {
      hex += HEX_LUT[bytes[i]];
    }
    return hex;
  }

  function fnv1a128Hex(str) {
    // Deterministic 128-bit four-lane FNV-1a hash matching web/workers/range_cache.js & web/storage/opfs_cache.js.
    const bytes = utf8Encoder.encode(str);
    let h1 = 0x811c9dc5;
    let h2 = 0x811c9dc5 ^ 0x9e3779b9;
    let h3 = 0x811c9dc5 ^ 0x85ebca6b;
    let h4 = 0x811c9dc5 ^ 0xc2b2ae35;
    for (let i = 0; i < bytes.length; i += 1) {
      const b = bytes[i];
      h1 = Math.imul(h1 ^ b, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ ((b + i) & 0xff), 0x01000193) >>> 0;
      h3 = Math.imul(h3 ^ (b ^ 0xa5), 0x01000193) >>> 0;
      h4 = Math.imul(h4 ^ ((b + i * 31) & 0xff), 0x01000193) >>> 0;
    }
    return (
      h1.toString(16).padStart(8, '0') +
      h2.toString(16).padStart(8, '0') +
      h3.toString(16).padStart(8, '0') +
      h4.toString(16).padStart(8, '0')
    );
  }

  /**
   * Builds a deterministic, OPFS-filename-safe version fingerprint (`<size>_<etagHash16>`,
   * `<size>`, `e_<etagHash16>`, or sanitized token) matching W262 (`range_cache.js` / `opfs_cache.js`).
   */
  function buildFileFingerprint(sizeOrMeta, etag = null) {
    if (sizeOrMeta === null || sizeOrMeta === undefined) {
      if (typeof etag === 'string' && etag.trim().length > 0) {
        return `e_${fnv1a128Hex(etag.trim()).slice(0, 16)}`;
      }
      return null;
    }
    if (typeof sizeOrMeta === 'string') {
      const trimmed = sizeOrMeta.trim();
      if (!trimmed) return null;
      if (/^[0-9a-zA-Z_-]{1,64}$/.test(trimmed)) {
        return trimmed;
      }
      return `h_${fnv1a128Hex(trimmed).slice(0, 16)}`;
    }

    let size = null;
    let tag = etag;
    if (typeof sizeOrMeta === 'object') {
      if (typeof sizeOrMeta.fileFingerprint === 'string' && sizeOrMeta.fileFingerprint.trim()) {
        return buildFileFingerprint(sizeOrMeta.fileFingerprint);
      }
      if (sizeOrMeta.fileSize !== undefined) {
        size = sizeOrMeta.fileSize;
      } else if (sizeOrMeta.size !== undefined) {
        size = sizeOrMeta.size;
      }
      if (tag === null && sizeOrMeta.etag !== undefined) {
        tag = sizeOrMeta.etag;
      }
    } else {
      size = sizeOrMeta;
    }

    const validSize = Number.isSafeInteger(size) && size >= 0 ? size : null;
    const validTag = typeof tag === 'string' && tag.trim().length > 0 ? tag.trim() : null;

    if (validSize !== null && validTag !== null) {
      return `${validSize}_${fnv1a128Hex(validTag).slice(0, 16)}`;
    }
    if (validSize !== null) {
      return `${validSize}`;
    }
    if (validTag !== null) {
      return `e_${fnv1a128Hex(validTag).slice(0, 16)}`;
    }
    return null;
  }

  function parseSizeFromFingerprint(fileFingerprint) {
    if (typeof fileFingerprint !== 'string') {
      return null;
    }
    const match = /^(\d+)(?:_[0-9a-f]{16})?$/.exec(fileFingerprint);
    if (!match) {
      return null;
    }
    const parsed = Number(match[1]);
    return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null;
  }

  /**
   * Normalizes a URL or Xbox/Win32/POSIX path into a clean relative POSIX path for OPFS L2 keying
   * (e.g. `http://127.0.0.1:8080/game/shaders.rpf` -> `game/shaders.rpf`).
   */
  function normalizeOpfsL2Path(urlOrPath) {
    if (typeof urlOrPath !== 'string' || urlOrPath.length === 0) {
      return null;
    }
    if (urlOrPath.includes('\0')) {
      return null;
    }
    let s = urlOrPath.trim();
    if (!s) {
      return null;
    }
    s = s.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/]*/, '');
    s = s.replace(/[?#].*$/, '');
    s = s.replace(/\\/g, '/');
    if (/^\/\/[?.]\//.test(s)) {
      s = s.slice(4);
    }
    if (/^[A-Za-z]:/.test(s)) {
      s = s.slice(2);
    }
    while (s.startsWith('/') || s.startsWith('./')) {
      s = s.startsWith('/') ? s.slice(1) : s.slice(2);
    }
    if (!s || hasTraversalOrNulSegment(s)) {
      return null;
    }
    const parts = s.split('/');
    const clean = [];
    for (let i = 0; i < parts.length; i += 1) {
      const seg = parts[i];
      if (!seg || seg === '.') {
        continue;
      }
      if (seg === '..') {
        return null;
      }
      clean.push(seg);
    }
    return clean.length > 0 ? clean.join('/') : null;
  }

  function isHotNormalizedOpfsL2Path(normPath, allowlist, rawPathOrUrl) {
    if (!normPath || allowlist === false || allowlist === null) {
      return false;
    }
    if (allowlist === true || allowlist === '*') {
      return true;
    }
    if (allowlist === DEFAULT_HOT_OPFS_RPF_ALLOWLIST) {
      const slash = normPath.lastIndexOf('/');
      const base = slash < 0 ? normPath : normPath.slice(slash + 1);
      return DEFAULT_HOT_ALLOWLIST_BASES.has(base.toLowerCase());
    }
    if (typeof allowlist === 'function') {
      try {
        return Boolean(allowlist(normPath, rawPathOrUrl));
      } catch {
        return false;
      }
    }
    const items =
      allowlist instanceof Set
        ? Array.from(allowlist)
        : Array.isArray(allowlist)
          ? allowlist
          : null;
    if (!items || items.length === 0) {
      return false;
    }
    const pathLower = normPath.toLowerCase();
    const baseLower = basenameOfPath(pathLower);
    for (let i = 0; i < items.length; i += 1) {
      const entry = items[i];
      if (entry === '*') {
        return true;
      }
      if (entry instanceof RegExp) {
        if (entry.test(normPath)) {
          return true;
        }
        continue;
      }
      if (typeof entry !== 'string') {
        continue;
      }
      const cleanEntry = entry.trim().replace(/\\/g, '/').replace(/^\/+/, '').toLowerCase();
      if (!cleanEntry) {
        continue;
      }
      if (cleanEntry.includes('/')) {
        if (pathLower === cleanEntry || pathLower.endsWith(`/${cleanEntry}`)) {
          return true;
        }
      } else if (baseLower === cleanEntry) {
        return true;
      }
    }
    return false;
  }

  function isHotOpfsL2Path(pathOrUrl, allowlist = DEFAULT_HOT_OPFS_RPF_ALLOWLIST) {
    if (allowlist === false || allowlist === null) {
      return false;
    }
    const normPath = normalizeOpfsL2Path(pathOrUrl);
    if (!normPath) {
      return false;
    }
    return isHotNormalizedOpfsL2Path(normPath, allowlist, pathOrUrl);
  }

  /**
   * Broad world-streaming OPFS L2 allowlist predicate: caches all non-video `.rpf` archives
   * (excluding linear cutscenes `movies*.rpf` and `.bk2`/`.bik` streams) so multi-GB world
   * streaming and repeat boots utilize the bounded SSD OPFS budget while hot boot archives
   * (`shaders.rpf`, `core_bvh4.rpf`) remain eviction-protected.
   */
  function isWorldStreamingOpfsL2Path(pathOrUrl) {
    const normPath = normalizeOpfsL2Path(pathOrUrl);
    if (!normPath) {
      return false;
    }
    if (OPFS_L2_EXCLUDE_VIDEO_RE.test(normPath)) {
      return false;
    }
    return OPFS_L2_STREAMING_RPF_RE.test(normPath);
  }

  const HOT_OPFS_HEX_EXACT = new Set([
    utf8ToHex('shaders.rpf'),
    utf8ToHex('core_bvh4.rpf'),
  ]);
  const HOT_OPFS_HEX_SUFFIXES = [
    utf8ToHex('/shaders.rpf'),
    utf8ToHex('/core_bvh4.rpf'),
  ];

  function isHotOpfsPathToken(pathToken) {
    if (typeof pathToken !== 'string' || pathToken.length === 0) {
      return false;
    }
    if (HOT_OPFS_HEX_EXACT.has(pathToken)) {
      return true;
    }
    for (let i = 0; i < HOT_OPFS_HEX_SUFFIXES.length; i += 1) {
      if (pathToken.endsWith(HOT_OPFS_HEX_SUFFIXES[i])) {
        return true;
      }
    }
    return false;
  }

  function isHotEntryMeta(meta) {
    if (!meta) return false;
    if (meta.isHot === true) return true;
    if (meta.isHot === false) return false;
    if (typeof meta.normalizedPath === 'string' && meta.normalizedPath.length > 0) {
      return isHotNormalizedOpfsL2Path(meta.normalizedPath, DEFAULT_HOT_OPFS_RPF_ALLOWLIST);
    }
    if (typeof meta.pathToken === 'string' && meta.pathToken.length > 0) {
      return isHotOpfsPathToken(meta.pathToken);
    }
    return false;
  }

  /**
   * Compute a conservative, bounded SSD OPFS L2 byte budget from a `navigator.storage.estimate()`
   * result: scales up to `maxBudgetBytes` (default 2 GiB) when ample quota exists, stays <= 25%
   * of reported origin quota, and shrinks gracefully under storage pressure (>= 75% warn / >= 90%
   * critical) without growing RAM usage.
   */
  function computeOpfsL2BudgetFromQuota(estimate, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const ceiling =
      Number.isFinite(opts.maxBudgetBytes) && opts.maxBudgetBytes >= 0
        ? Math.floor(opts.maxBudgetBytes)
        : DEFAULT_OPFS_L2_MAX_BYTES;
    const fallback = Math.min(
      ceiling,
      Number.isFinite(opts.fallbackMaxBytes) && opts.fallbackMaxBytes >= 0
        ? Math.floor(opts.fallbackMaxBytes)
        : DEFAULT_OPFS_L2_FALLBACK_MAX_BYTES,
    );
    const quotaRatio =
      Number.isFinite(opts.quotaRatio) && opts.quotaRatio > 0 && opts.quotaRatio <= 0.5
        ? opts.quotaRatio
        : DEFAULT_OPFS_L2_QUOTA_RATIO;
    const warnRatio =
      Number.isFinite(opts.warnRatio) && opts.warnRatio > 0 && opts.warnRatio < 1
        ? opts.warnRatio
        : DEFAULT_OPFS_L2_PRESSURE_WARN_RATIO;
    const criticalRatio =
      Number.isFinite(opts.criticalRatio) && opts.criticalRatio > warnRatio && opts.criticalRatio <= 1
        ? opts.criticalRatio
        : DEFAULT_OPFS_L2_PRESSURE_CRITICAL_RATIO;

    if (!estimate || typeof estimate !== 'object') {
      return {
        maxBytes: fallback,
        quotaBytes: null,
        usageBytes: null,
        usageRatio: null,
        pressure: 'unknown',
        source: 'fallback',
      };
    }

    const rawQuota = estimate.quota !== undefined ? estimate.quota : estimate.quotaBytes;
    const rawUsage = estimate.usage !== undefined ? estimate.usage : estimate.usageBytes;
    if (typeof rawQuota !== 'number' || !Number.isFinite(rawQuota) || rawQuota <= 0) {
      return {
        maxBytes: fallback,
        quotaBytes: null,
        usageBytes: null,
        usageRatio: null,
        pressure: 'unknown',
        source: 'fallback',
      };
    }

    const quota = Math.floor(rawQuota);
    const usage =
      typeof rawUsage === 'number' && Number.isFinite(rawUsage) && rawUsage >= 0
        ? Math.floor(rawUsage)
        : 0;
    const currentOpfs =
      Number.isFinite(opts.currentOpfsBytes) && opts.currentOpfsBytes >= 0
        ? Math.floor(opts.currentOpfsBytes)
        : 0;
    const otherUsage = Math.max(0, usage - currentOpfs);
    const usageRatio = Math.min(1, usage / quota);
    const ratioCap = Math.floor(quota * quotaRatio);
    const headroomCap = Math.max(0, Math.floor(quota * 0.85) - otherUsage);

    let pressure = 'ok';
    let budget;
    if (usageRatio >= criticalRatio) {
      pressure = 'critical';
      const criticalHeadroom = Math.max(0, Math.floor(quota * 0.8) - otherUsage);
      budget = Math.min(ceiling, Math.floor(ratioCap * 0.25), criticalHeadroom);
    } else if (usageRatio >= warnRatio) {
      pressure = 'warn';
      budget = Math.min(ceiling, Math.floor(ratioCap * 0.5), headroomCap);
    } else {
      budget = Math.min(ceiling, ratioCap, headroomCap);
    }

    return {
      maxBytes: Math.max(0, Math.floor(budget)),
      quotaBytes: quota,
      usageBytes: usage,
      usageRatio,
      pressure,
      source: 'quota',
    };
  }

  function opfsL2PathToken(normalizedPath) {
    const canonical =
      typeof normalizedPath === 'string' ? normalizedPath.toLowerCase() : String(normalizedPath || '');
    const encoded = utf8ToHex(canonical);
    return encoded.length <= 128
      ? encoded
      : `${encoded.slice(0, 64)}_${fnv1a128Hex(canonical)}`;
  }

  function opfsL2RangeFilePrefix(normalizedPath, offset, length) {
    return `r_${offset}_${length}_${opfsL2PathToken(normalizedPath)}`;
  }

  function opfsL2RangeFileName(normalizedPath, offset, length, fileFingerprint = null) {
    const prefix = opfsL2RangeFilePrefix(normalizedPath, offset, length);
    const fp = buildFileFingerprint(fileFingerprint);
    return fp ? `${prefix}_fp_${fp}.bin` : `${prefix}.bin`;
  }

  function parseOpfsL2RangeFileMeta(fileName) {
    if (typeof fileName !== 'string' || !fileName.startsWith('r_') || !fileName.endsWith('.bin')) {
      return null;
    }
    const match = /^r_(\d+)_(\d+)_(.+)_fp_([0-9a-zA-Z_-]{1,64})\.bin$/.exec(fileName);
    if (!match) {
      return null;
    }
    const offset = Number(match[1]);
    const unitLength = Number(match[2]);
    if (!isValidOffsetLength(offset, unitLength)) {
      return null;
    }
    return {
      offset,
      unitLength,
      pathToken: match[3],
      fp: match[4],
    };
  }

  function extractInvalidatedCount(res) {
    if (typeof res === 'number' && Number.isFinite(res) && res > 0) {
      return Math.floor(res);
    }
    if (res === true) {
      return 1;
    }
    if (res && typeof res === 'object') {
      const raw =
        res.invalidatedCount !== undefined
          ? res.invalidatedCount
          : res.invalidated !== undefined
            ? res.invalidated
            : res.removedCount !== undefined
              ? res.removedCount
              : 0;
      if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
        return Math.floor(raw);
      }
      if (raw === true) {
        return 1;
      }
    }
    return 0;
  }

  function detectOpfsL2Backend(config) {
    if (!config || config.opfsL2Enabled === false) {
      return null;
    }
    const opfsL2 = config.opfsL2 || null;
    const opfsCache = config.opfsCache || null;
    const opfsDir = config.opfsDir || null;
    if (opfsL2) {
      if (typeof opfsL2.readRange === 'function' || typeof opfsL2.writeRange === 'function') {
        return { kind: 'range', store: opfsL2 };
      }
      if (typeof opfsL2.getEntry === 'function' && typeof opfsL2.put === 'function') {
        return { kind: 'opfsCache', store: opfsL2 };
      }
      if (typeof opfsL2.getFileHandle === 'function' || typeof opfsL2.get === 'function') {
        return { kind: 'opfsDir', store: opfsL2 };
      }
    }
    if (opfsCache && typeof opfsCache.getEntry === 'function' && typeof opfsCache.put === 'function') {
      return { kind: 'opfsCache', store: opfsCache };
    }
    if (opfsDir && (typeof opfsDir.getFileHandle === 'function' || typeof opfsDir.get === 'function')) {
      return { kind: 'opfsDir', store: opfsDir };
    }
    return null;
  }

  function supportsOpfsDirIndex(store) {
    return Boolean(
      store &&
        typeof store.getFileHandle === 'function' &&
        (typeof store.entries === 'function' || typeof store.keys === 'function'),
    );
  }

  function createDefaultOpfsStats() {
    return {
      opfsL2Hits: 0,
      opfsL2Misses: 0,
      opfsL2Writes: 0,
      opfsL2WriteErrors: 0,
      opfsL2WriteDrops: 0,
      opfsL2ProactiveEvictions: 0,
      opfsL2Invalidations: 0,
      opfsL2NegFilterHits: 0,
      opfsL2WritePacedYields: 0,
      opfsL2WriteCoalescedSkips: 0,
      opfsL2WriteIdleDefers: 0,
      opfsL2LoopbackBypasses: 0,
    };
  }

  /**
   * Persistent OPFS L2 warm-cache store supporting raw FileSystemDirectoryHandle (`opfsDir` with
   * SyncAccessHandle + FileSystemWritableFileStream fallback), `OpfsChunkCache` (`opfsCache`),
   * and custom range stores (`opfsL2`). Provides O(1) directory indexing on cold misses,
   * bounded write-through queuing, corruption/length-mismatch rejection with automatic stale
   * invalidation, and serialized quota eviction.
   */
  class IoOpfsStore {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this.opfsL2 = opts.opfsL2 || null;
      this.opfsCache = opts.opfsCache || null;
      this.opfsDir = opts.opfsDir || null;
      this.opfsL2Enabled = opts.opfsL2Enabled !== false;
      this.opfsL2Allowlist =
        opts.opfsL2Allowlist !== undefined
          ? opts.opfsL2Allowlist
          : opts.hotOpfsAllowlist !== undefined
            ? opts.hotOpfsAllowlist
            : opts.opfsHotRpfAllowlist !== undefined
              ? opts.opfsHotRpfAllowlist
              : DEFAULT_HOT_OPFS_RPF_ALLOWLIST;
      this.opfsL2RequireEtag = Boolean(opts.opfsL2RequireEtag);

      const rawMaxPending =
        opts.maxPendingOpfsL2Writes !== undefined
          ? opts.maxPendingOpfsL2Writes
          : opts.maxPendingWrites;
      this.maxPendingOpfsL2Writes =
        Number.isInteger(rawMaxPending) && rawMaxPending > 0
          ? rawMaxPending
          : DEFAULT_OPFS_L2_MAX_PENDING_WRITES;

      const rawMaxPendingBytes =
        opts.maxPendingOpfsL2WriteBytes !== undefined
          ? opts.maxPendingOpfsL2WriteBytes
          : opts.maxPendingWriteBytes;
      this.maxPendingOpfsL2WriteBytes =
        Number.isFinite(rawMaxPendingBytes) && rawMaxPendingBytes > 0
          ? Math.floor(rawMaxPendingBytes)
          : DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES;

      const rawMaxConc =
        opts.maxOpfsL2WriteConcurrency !== undefined
          ? opts.maxOpfsL2WriteConcurrency
          : opts.maxWriteConcurrency;
      this.maxOpfsL2WriteConcurrency =
        Number.isInteger(rawMaxConc) && rawMaxConc > 0
          ? rawMaxConc
          : DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY;

      const rawMaxBytes =
        opts.opfsL2MaxBytes !== undefined ? opts.opfsL2MaxBytes : opts.maxBytes;
      this._explicitOpfsL2MaxBytes = rawMaxBytes !== undefined;
      this.opfsL2MaxBytes =
        Number.isFinite(rawMaxBytes) && rawMaxBytes >= 0
          ? Math.floor(rawMaxBytes)
          : DEFAULT_OPFS_L2_MAX_BYTES;
      this._opfsL2CeilingBytes = this.opfsL2MaxBytes;
      this._storageEstimateFn =
        typeof opts.storageEstimate === 'function' ? opts.storageEstimate : null;
      this._lastQuotaBudget = null;
      this._quotaRefreshInFlight = null;
      this._writesSinceQuotaRefresh = 0;

      this._stats =
        opts.stats && typeof opts.stats === 'object' ? opts.stats : createDefaultOpfsStats();
      if (this._stats.opfsL2NegFilterHits === undefined) this._stats.opfsL2NegFilterHits = 0;
      if (this._stats.opfsL2WritePacedYields === undefined) this._stats.opfsL2WritePacedYields = 0;
      if (this._stats.opfsL2WriteCoalescedSkips === undefined) {
        this._stats.opfsL2WriteCoalescedSkips = 0;
      }
      if (this._stats.opfsL2WriteIdleDefers === undefined) {
        this._stats.opfsL2WriteIdleDefers = 0;
      }
      if (this._stats.opfsL2LoopbackBypasses === undefined) {
        this._stats.opfsL2LoopbackBypasses = 0;
      }
      this._hitBuffers = opts.hitBuffers instanceof WeakSet ? opts.hitBuffers : new WeakSet();

      this.syncHandleFlushOnWrite = opts.syncHandleFlushOnWrite === true;
      this._originHostname =
        typeof opts.originHostname === 'string'
          ? opts.originHostname
          : detectOriginHostname(globalScope);
      this._isLoopbackOrigin =
        typeof opts.isLoopbackOrigin === 'boolean'
          ? opts.isLoopbackOrigin
          : isLoopbackHostname(this._originHostname);
      this.allowLoopbackOpfsL2 = opts.allowLoopbackOpfsL2 === true;
      // Default true on loopback origins (127.0.0.1 / localhost / ::1) where local HTTP Range
      // fetches serve from OS page cache (<0.3 ms) 20-100x faster than Chrome OPFS IPC;
      // default false on remote origins, Node tests without a browser location, or when allowLoopbackOpfsL2: true.
      this.bypassSmallL2OnLoopback = this.allowLoopbackOpfsL2
        ? false
        : opts.bypassSmallL2OnLoopback !== undefined
          ? Boolean(opts.bypassSmallL2OnLoopback)
          : this._isLoopbackOrigin;
      // P1.1: On loopback origins, bypass OPFS L2 for ALL /game/ archive unit sizes by default
      // (not just < 512 KiB) to avoid SyncAccessHandle IPC hops and SSD write amplification.
      this.bypassGameArchiveL2OnLoopback = this.allowLoopbackOpfsL2
        ? false
        : opts.bypassGameArchiveL2OnLoopback !== undefined
          ? Boolean(opts.bypassGameArchiveL2OnLoopback)
          : opts.bypassSmallL2OnLoopback === false
            ? false
            : this._isLoopbackOrigin;
      const rawLoopbackMinBytes =
        opts.loopbackMinUnitBytes !== undefined
          ? opts.loopbackMinUnitBytes
          : opts.opfsL2LoopbackMinUnitBytes;
      this.loopbackMinUnitBytes =
        Number.isFinite(rawLoopbackMinBytes) && rawLoopbackMinBytes >= 0
          ? Math.floor(rawLoopbackMinBytes)
          : DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES;

      this._getFetchImpl =
        typeof opts.getFetchImpl === 'function'
          ? opts.getFetchImpl
          : typeof opts.fetchImpl === 'function'
            ? () => opts.fetchImpl
            : () => null;
      this._getFileFingerprint =
        typeof opts.getFileFingerprint === 'function' ? opts.getFileFingerprint : () => null;
      this._getFileSize =
        typeof opts.getFileSize === 'function' ? opts.getFileSize : () => null;
      this._setFileMetadata =
        typeof opts.setFileMetadata === 'function' ? opts.setFileMetadata : null;
      this._recordObservedHttpMeta =
        typeof opts.recordObservedHttpMeta === 'function' ? opts.recordObservedHttpMeta : null;
      this._isDemandReadActive =
        typeof opts.isDemandReadActive === 'function' ? opts.isDemandReadActive : () => false;
      this._isReadBusyFn = typeof opts.isReadBusy === 'function' ? opts.isReadBusy : null;
      this._activeReadCount = 0;
      this._busyWriteYieldMs =
        Number.isFinite(opts.busyWriteYieldMs) && opts.busyWriteYieldMs >= 0
          ? Math.floor(opts.busyWriteYieldMs)
          : DEFAULT_OPFS_L2_BUSY_WRITE_YIELD_MS;
      const rawIdleDebounceMs =
        opts.writeIdleDebounceMs !== undefined
          ? opts.writeIdleDebounceMs
          : opts.opfsL2WriteIdleDebounceMs;
      this._writeIdleDebounceMs =
        Number.isFinite(rawIdleDebounceMs) && rawIdleDebounceMs >= 0
          ? Math.floor(rawIdleDebounceMs)
          : DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS;
      this._idleDebounceTimer = null;
      this._idleDebouncePending = false;
      this._pumpYieldTimer = null;
      this._pumpYieldPending = false;
      this._getDefaultUnitBytes =
        typeof opts.getDefaultUnitBytes === 'function'
          ? opts.getDefaultUnitBytes
          : () =>
              Number.isInteger(opts.defaultUnitBytes) && opts.defaultUnitBytes > 0
                ? opts.defaultUnitBytes
                : 64 * 1024;
      this._getCoveringSlabSize =
        typeof opts.getCoveringSlabSize === 'function'
          ? opts.getCoveringSlabSize
          : () =>
              Number.isInteger(opts.coveringSlabSize) && opts.coveringSlabSize > 0
                ? opts.coveringSlabSize
                : 0;
      this._getQuotaScaleBytes =
        typeof opts.getQuotaScaleBytes === 'function'
          ? opts.getQuotaScaleBytes
          : () =>
              Number.isFinite(opts.quotaScaleBytes) && opts.quotaScaleBytes > 0
                ? Math.floor(opts.quotaScaleBytes)
                : 0;

      this._opfsL2WriteQueue = new Map(); // writeKey -> { pathKey, normalizedPath, offset, unitLength, bytes, fileFingerprint, isHot }
      this._opfsL2QueuedBytes = 0;
      this._activeOpfsL2Writes = new Set(); // Set<Promise>
      this._inFlightOpfsL2WriteKeys = new Set(); // Set<writeKey> preventing concurrent SyncAccessHandle lock collisions
      this._inFlightOpfsL2FileNames = new Map(); // fileName -> refcount preventing eviction of actively written files
      this._inFlightOpfsL2ReadFileNames = new Map(); // fileName -> refcount preventing eviction/deletion of actively read files
      this._inFlightOpfsL2WritePayloads = new Map(); // writeKey -> Uint8Array (serves hot RAM-evicted reads before disk flush)
      this._lifecycleGen = 0;
      this._destroyed = false;
      this._quotaBudgetExhausted = false;
      this._opfsL2WriteWaiters = [];
      this._opfsL2Entries = new Map(); // fileName -> { normalizedPath, offset, unitLength, byteLength }
      this._opfsL2TotalBytes = 0;
      this._opfsL2ValidatedFingerprints = new Map(); // normalizedPath.toLowerCase() -> last validated fp
      this._opfsDirKnownFiles = null; // lazily-populated Set<string> of filenames in current opfsDir
      this._opfsDirHasUnfingerprintedFiles = false; // tracks legacy r_<off>_<len>_<path>.bin without _fp_
      this._opfsDirPathFingerprints = new Map(); // pathToken -> Set<fp> discovered in current opfsDir
      this._opfsDirPathFpCounts = new Map(); // pathToken -> Map<fp, number> O(1) refcounts for _removeDirFileName
      this._opfsDirIndexPromise = null; // coalesced in-flight directory enumeration promise
      this._opfsDirIndexedStore = null; // opfsDir store reference owning _opfsDirKnownFiles
      this._normPathCache = new Map(); // raw url/path -> normalizedPath (bounded LRU)
      this._pathTokenCache = new Map(); // lowercase normalizedPath -> opfsL2PathToken (bounded LRU)
      this._fileHandleCache = new Map(); // fileName -> FileSystemFileHandle (bounded LRU)
      this._fileHandleCacheStore = null; // opfsDir store owning _fileHandleCache
      this._inFlightFingerprintProbes = new Map(); // url -> Promise<string|null> coalesced warm-boot HEAD validation
      this._opfsL2CheckedFingerprints = new Map(); // normalizedPath.toLowerCase() -> last fp checked for stale OPFS dir entries
      this._opfsL2QuotaEvictChain = Promise.resolve();
    }

    _normalizePathCached(urlOrPath) {
      if (typeof urlOrPath !== 'string' || urlOrPath.length === 0) {
        return null;
      }
      const cached = this._normPathCache.get(urlOrPath);
      if (cached !== undefined) {
        return cached;
      }
      const norm = normalizeOpfsL2Path(urlOrPath);
      if (norm !== null) {
        if (this._normPathCache.size >= MAX_OPFS_PATH_CACHE_ENTRIES) {
          const oldest = this._normPathCache.keys().next().value;
          if (oldest !== undefined) {
            this._normPathCache.delete(oldest);
          }
        }
        this._normPathCache.set(urlOrPath, norm);
      }
      return norm;
    }

    _getPathTokenCached(pathKey) {
      let token = this._pathTokenCache.get(pathKey);
      if (token !== undefined) {
        return token;
      }
      token = opfsL2PathToken(pathKey);
      if (this._pathTokenCache.size >= MAX_OPFS_PATH_CACHE_ENTRIES) {
        const oldest = this._pathTokenCache.keys().next().value;
        if (oldest !== undefined) {
          this._pathTokenCache.delete(oldest);
        }
      }
      this._pathTokenCache.set(pathKey, token);
      return token;
    }

    _getCachedFileHandle(store, fileName) {
      if (this._fileHandleCacheStore !== store) {
        this._fileHandleCache.clear();
        this._fileHandleCacheStore = store;
        return null;
      }
      const handle = this._fileHandleCache.get(fileName);
      if (handle === undefined) {
        return null;
      }
      this._fileHandleCache.delete(fileName);
      this._fileHandleCache.set(fileName, handle);
      return handle;
    }

    _setCachedFileHandle(store, fileName, handle) {
      if (!store || !fileName || !handle) {
        return;
      }
      if (this._fileHandleCacheStore !== store) {
        this._fileHandleCache.clear();
        this._fileHandleCacheStore = store;
      }
      if (this._fileHandleCache.has(fileName)) {
        this._fileHandleCache.delete(fileName);
      } else if (this._fileHandleCache.size >= MAX_OPFS_FILE_HANDLE_CACHE) {
        const oldest = this._fileHandleCache.keys().next().value;
        if (oldest !== undefined) {
          this._fileHandleCache.delete(oldest);
        }
      }
      this._fileHandleCache.set(fileName, handle);
    }

    _evictCachedFileHandle(store, fileName) {
      if (this._fileHandleCacheStore === store) {
        this._fileHandleCache.delete(fileName);
      }
    }

    get queuedBytes() {
      return this._opfsL2QueuedBytes;
    }

    get totalTrackedBytes() {
      return this._opfsL2TotalBytes;
    }

    get pendingWriteCount() {
      return this._opfsL2WriteQueue.size;
    }

    get activeWriteCount() {
      return this._activeOpfsL2Writes.size;
    }

    get activeReadCount() {
      return this._activeReadCount;
    }

    get dirIndexReady() {
      return this._opfsDirKnownFiles !== null;
    }

    get _dirIndex() {
      return this._opfsDirKnownFiles;
    }

    setActiveReadCount(count) {
      const next = Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
      const prev = this._activeReadCount;
      this._activeReadCount = next;
      if (next > 0) {
        this._cancelIdleDebounce();
        this._cancelBusyPumpYield();
        return;
      }
      if (prev > 0 && next === 0 && !this.isReadBusy()) {
        this._cancelBusyPumpYield();
        if (this._opfsL2WriteQueue.size > 0) {
          if (this._writeIdleDebounceMs > 0 && this._opfsL2WriteWaiters.length === 0) {
            this._scheduleIdleDebounce();
          } else {
            this._cancelIdleDebounce();
            this.pumpWriteQueue();
          }
        } else {
          this._cancelIdleDebounce();
        }
      }
    }

    setReadBusyCallback(fn) {
      this._isReadBusyFn = typeof fn === 'function' ? fn : null;
    }

    isReadBusy() {
      return Boolean(
        this._activeReadCount > 0 ||
          (this._isReadBusyFn && this._isReadBusyFn()) ||
          (this._isDemandReadActive && this._isDemandReadActive()),
      );
    }

    notifyReadsIdle() {
      if (this.isReadBusy()) {
        return;
      }
      this._cancelBusyPumpYield();
      if (this._opfsL2WriteQueue.size > 0) {
        if (this._writeIdleDebounceMs > 0 && this._opfsL2WriteWaiters.length === 0) {
          this._scheduleIdleDebounce();
        } else {
          this._cancelIdleDebounce();
          this.pumpWriteQueue();
        }
      } else {
        this._cancelIdleDebounce();
      }
    }

    _cancelIdleDebounce() {
      this._idleDebouncePending = false;
      if (this._idleDebounceTimer !== null) {
        if (typeof clearTimeout === 'function') {
          clearTimeout(this._idleDebounceTimer);
        }
        this._idleDebounceTimer = null;
      }
    }

    _scheduleIdleDebounce() {
      if (this._opfsL2WriteQueue.size === 0) {
        this._cancelIdleDebounce();
        return;
      }
      this._cancelIdleDebounce();
      this._idleDebouncePending = true;
      this._stats.opfsL2WriteIdleDefers = (this._stats.opfsL2WriteIdleDefers || 0) + 1;
      const resume = () => {
        this._idleDebounceTimer = null;
        this._idleDebouncePending = false;
        if (this._opfsL2WriteQueue.size > 0 && !this.isReadBusy()) {
          this.pumpWriteQueue();
        }
      };
      if (typeof setTimeout === 'function') {
        const timer = setTimeout(resume, this._writeIdleDebounceMs);
        // Never keep Node 20/24 test event loops alive for background idle OPFS write-through;
        // explicit flushWrites() cancels this timer and pumps synchronously with force=true.
        if (timer && typeof timer.unref === 'function') {
          timer.unref();
        }
        this._idleDebounceTimer = timer;
      } else {
        Promise.resolve().then(resume);
      }
    }

    _cancelBusyPumpYield() {
      this._pumpYieldPending = false;
      if (this._pumpYieldTimer !== null) {
        if (typeof clearTimeout === 'function') {
          clearTimeout(this._pumpYieldTimer);
        }
        this._pumpYieldTimer = null;
      }
    }

    _scheduleBusyPumpYield() {
      if (this._pumpYieldPending || this._opfsL2WriteQueue.size === 0) {
        return;
      }
      this._pumpYieldPending = true;
      this._stats.opfsL2WritePacedYields = (this._stats.opfsL2WritePacedYields || 0) + 1;
      const resume = () => {
        this._pumpYieldTimer = null;
        this._pumpYieldPending = false;
        if (this._opfsL2WriteQueue.size > 0) {
          this.pumpWriteQueue();
        }
      };
      if (typeof setTimeout === 'function') {
        const timer = setTimeout(resume, this._busyWriteYieldMs);
        if (timer && typeof timer.unref === 'function') {
          timer.unref();
        }
        this._pumpYieldTimer = timer;
      } else {
        Promise.resolve().then(resume);
      }
    }

    _isLoopbackGameArchiveUrl(url) {
      if (typeof url !== 'string' || url.length === 0) {
        return false;
      }
      if (url.startsWith('http://') || url.startsWith('https://')) {
        const host = extractHostnameFromHttpUrl(url);
        if (host !== null && !isLoopbackHostname(host)) {
          return false;
        }
      }
      const normPath = this._normalizePathCached(url);
      if (!normPath) {
        return false;
      }
      return normPath.toLowerCase().startsWith('game/');
    }

    _shouldBypassSmallLoopbackEntry(url, unitLength) {
      if (this.allowLoopbackOpfsL2) {
        return false;
      }
      if (this.bypassGameArchiveL2OnLoopback && this._isLoopbackGameArchiveUrl(url)) {
        return true;
      }
      if (!this.bypassSmallL2OnLoopback || this.loopbackMinUnitBytes <= 0) {
        return false;
      }
      if (!Number.isFinite(unitLength) || unitLength >= this.loopbackMinUnitBytes) {
        return false;
      }
      if (typeof url === 'string' && (url.startsWith('http://') || url.startsWith('https://'))) {
        const host = extractHostnameFromHttpUrl(url);
        if (host !== null && !isLoopbackHostname(host)) {
          return false;
        }
      }
      return true;
    }

    isHitBuffer(buf) {
      return Boolean(buf && this._hitBuffers.has(buf));
    }

    getValidatedFingerprint(pathKey) {
      return this._opfsL2ValidatedFingerprints.get(pathKey);
    }

    markValidatedFingerprint(pathKey, fp) {
      setBoundedMapEntry(this._opfsL2ValidatedFingerprints, pathKey, fp, MAX_FILE_FINGERPRINTS);
    }

    _clearWriteQueue() {
      this._cancelIdleDebounce();
      this._cancelBusyPumpYield();
      this._opfsL2WriteQueue.clear();
      this._opfsL2QueuedBytes = 0;
    }

    dropQueuedWrites() {
      if (this._opfsL2WriteQueue.size === 0) {
        return { dropped: 0, bytesFreed: 0 };
      }
      const dropped = this._opfsL2WriteQueue.size;
      const bytesFreed = this._opfsL2QueuedBytes;
      this._stats.opfsL2WriteDrops += dropped;
      this._clearWriteQueue();
      return { dropped, bytesFreed };
    }

    evictQueuedForNormalizedPath(normalizedPath) {
      const targetLower = typeof normalizedPath === 'string' ? normalizedPath.toLowerCase() : '';
      let removed = 0;
      for (const [wKey, task] of this._opfsL2WriteQueue.entries()) {
        const taskLower = task && task.normalizedPath ? task.normalizedPath.toLowerCase() : '';
        if (
          taskLower === targetLower ||
          (taskLower && basenameOfPath(taskLower) === targetLower)
        ) {
          this._opfsL2WriteQueue.delete(wKey);
          if (task && task.bytes instanceof Uint8Array) {
            this._opfsL2QueuedBytes = Math.max(0, this._opfsL2QueuedBytes - task.bytes.byteLength);
          }
          removed += 1;
        }
      }
      return removed;
    }

    _trackEntry(fileName, meta) {
      const normalizedMeta =
        meta && meta.isHot === undefined
          ? Object.assign({}, meta, { isHot: isHotEntryMeta(meta) })
          : meta;
      const prev = this._opfsL2Entries.get(fileName);
      if (prev) {
        const prevLen = Number.isFinite(prev.byteLength) && prev.byteLength > 0 ? prev.byteLength : 0;
        this._opfsL2TotalBytes = Math.max(0, this._opfsL2TotalBytes - prevLen);
        this._opfsL2Entries.delete(fileName);
      } else {
        while (this._opfsL2Entries.size >= MAX_OPFS_L2_TRACKED_ENTRIES) {
          const oldestKey = this._opfsL2Entries.keys().next().value;
          if (oldestKey === undefined) break;
          const oldestMeta = this._opfsL2Entries.get(oldestKey);
          this._opfsL2Entries.delete(oldestKey);
          if (oldestMeta && Number.isFinite(oldestMeta.byteLength) && oldestMeta.byteLength > 0) {
            this._opfsL2TotalBytes = Math.max(0, this._opfsL2TotalBytes - oldestMeta.byteLength);
          }
        }
      }
      this._opfsL2Entries.set(fileName, normalizedMeta);
      const nextLen =
        normalizedMeta && Number.isFinite(normalizedMeta.byteLength) && normalizedMeta.byteLength > 0
          ? normalizedMeta.byteLength
          : 0;
      this._opfsL2TotalBytes += nextLen;
    }

    _untrackEntry(fileName) {
      const prev = this._opfsL2Entries.get(fileName);
      if (!prev) return false;
      this._opfsL2Entries.delete(fileName);
      const prevLen = Number.isFinite(prev.byteLength) && prev.byteLength > 0 ? prev.byteLength : 0;
      this._opfsL2TotalBytes = Math.max(0, this._opfsL2TotalBytes - prevLen);
      return true;
    }

    _resetDirIndex() {
      this._opfsDirKnownFiles = null;
      this._opfsDirHasUnfingerprintedFiles = false;
      this._opfsDirPathFingerprints.clear();
      this._opfsDirPathFpCounts.clear();
      this._opfsDirIndexPromise = null;
      this._opfsDirIndexedStore = null;
      this._fileHandleCache.clear();
      this._fileHandleCacheStore = null;
      this._inFlightFingerprintProbes.clear();
      this._opfsL2CheckedFingerprints.clear();
      this._quotaBudgetExhausted = false;
      if (this._opfsL2Entries.size === 0) {
        this._opfsL2TotalBytes = 0;
      }
    }

    _recordDirFileName(fileName) {
      if (typeof fileName !== 'string' || fileName.length === 0) {
        return;
      }
      let wasPresent = false;
      if (this._opfsDirKnownFiles !== null) {
        wasPresent = this._opfsDirKnownFiles.has(fileName);
        if (!wasPresent) {
          this._opfsDirKnownFiles.add(fileName);
        }
      }
      const parsed = parseOpfsL2RangeFileMeta(fileName);
      if (parsed && parsed.pathToken && parsed.fp) {
        let fps = this._opfsDirPathFingerprints.get(parsed.pathToken);
        if (!fps) {
          fps = new Set();
          this._opfsDirPathFingerprints.set(parsed.pathToken, fps);
        }
        fps.add(parsed.fp);
        if (!wasPresent) {
          let counts = this._opfsDirPathFpCounts.get(parsed.pathToken);
          if (!counts) {
            counts = new Map();
            this._opfsDirPathFpCounts.set(parsed.pathToken, counts);
          }
          counts.set(parsed.fp, (counts.get(parsed.fp) || 0) + 1);
        }
      }
    }

    _removeDirFileName(fileName) {
      if (typeof fileName !== 'string' || fileName.length === 0) {
        return;
      }
      let wasPresent = true;
      if (this._opfsDirKnownFiles !== null) {
        wasPresent = this._opfsDirKnownFiles.delete(fileName);
      }
      if (!wasPresent) {
        return;
      }
      const parsed = parseOpfsL2RangeFileMeta(fileName);
      if (parsed && parsed.pathToken && parsed.fp) {
        const counts = this._opfsDirPathFpCounts.get(parsed.pathToken);
        if (counts) {
          const prevCount = counts.get(parsed.fp) || 0;
          if (prevCount <= 1) {
            counts.delete(parsed.fp);
            if (counts.size === 0) {
              this._opfsDirPathFpCounts.delete(parsed.pathToken);
            }
            const fps = this._opfsDirPathFingerprints.get(parsed.pathToken);
            if (fps) {
              fps.delete(parsed.fp);
              if (fps.size === 0) {
                this._opfsDirPathFingerprints.delete(parsed.pathToken);
              }
            }
          } else {
            counts.set(parsed.fp, prevCount - 1);
          }
        } else {
          const fps = this._opfsDirPathFingerprints.get(parsed.pathToken);
          if (fps && this._opfsDirKnownFiles !== null) {
            let stillHasFp = false;
            const needle = `_${parsed.pathToken}_fp_${parsed.fp}.bin`;
            for (const existing of this._opfsDirKnownFiles) {
              if (existing.endsWith(needle)) {
                stillHasFp = true;
                break;
              }
            }
            if (!stillHasFp) {
              fps.delete(parsed.fp);
              if (fps.size === 0) {
                this._opfsDirPathFingerprints.delete(parsed.pathToken);
              }
            }
          }
        }
      }
    }

    getBackend() {
      return detectOpfsL2Backend(this);
    }

    hasBackendForUrl(url) {
      if (!this.getBackend()) {
        return false;
      }
      const normPath = this._normalizePathCached(url);
      return Boolean(normPath && isHotNormalizedOpfsL2Path(normPath, this.opfsL2Allowlist, url));
    }

    supportsDirIndex(store) {
      return supportsOpfsDirIndex(store);
    }

    warmIndex() {
      if (this._destroyed) {
        return Promise.resolve(null);
      }
      const backend = this.getBackend();
      if (!backend || backend.kind !== 'opfsDir' || !this.supportsDirIndex(backend.store)) {
        return Promise.resolve(null);
      }
      return this.ensureDirIndex(backend.store);
    }

    setOpfsL2(store) {
      const next = store || null;
      if (next !== this.opfsL2) {
        this._lifecycleGen += 1;
        this._clearWriteQueue();
        this._opfsL2Entries.clear();
        this._opfsL2TotalBytes = 0;
        this._opfsL2ValidatedFingerprints.clear();
        this._resetDirIndex();
      }
      this.opfsL2 = next;
    }

    setOpfsCache(opfsCache) {
      const next = opfsCache || null;
      if (next !== this.opfsCache) {
        this._lifecycleGen += 1;
        this._clearWriteQueue();
        this._opfsL2ValidatedFingerprints.clear();
        this._resetDirIndex();
      }
      this.opfsCache = next;
    }

    setOpfsDir(opfsDir) {
      const next = opfsDir || null;
      if (next !== this.opfsDir) {
        this._lifecycleGen += 1;
        this._clearWriteQueue();
        this._opfsL2Entries.clear();
        this._opfsL2TotalBytes = 0;
        this._opfsL2ValidatedFingerprints.clear();
        this._resetDirIndex();
      }
      this.opfsDir = next;
    }

    ensureDirIndex(store) {
      if (!this.supportsDirIndex(store)) {
        return Promise.resolve(null);
      }
      if (this._opfsDirIndexedStore !== store) {
        this._opfsDirKnownFiles = null;
        this._opfsDirPathFingerprints.clear();
        this._opfsDirPathFpCounts.clear();
        this._opfsDirIndexPromise = null;
        this._opfsDirIndexedStore = store;
        this._opfsL2CheckedFingerprints.clear();
      }
      if (this._opfsDirKnownFiles !== null) {
        return Promise.resolve(this._opfsDirKnownFiles);
      }
      if (this._opfsDirIndexPromise !== null) {
        return this._opfsDirIndexPromise;
      }
      const targetStore = store;
      const promise = (async () => {
        const known = new Set();
        const pathFps = new Map();
        const pathFpCounts = new Map();
        let hasUnfingerprinted = false;
        const indexName = (name) => {
          if (known.has(name)) {
            return;
          }
          known.add(name);
          const parsed = parseOpfsL2RangeFileMeta(name);
          if (parsed && parsed.pathToken && parsed.fp) {
            let fps = pathFps.get(parsed.pathToken);
            if (!fps) {
              fps = new Set();
              pathFps.set(parsed.pathToken, fps);
            }
            fps.add(parsed.fp);
            let counts = pathFpCounts.get(parsed.pathToken);
            if (!counts) {
              counts = new Map();
              pathFpCounts.set(parsed.pathToken, counts);
            }
            counts.set(parsed.fp, (counts.get(parsed.fp) || 0) + 1);
          } else if (name.startsWith('r_') && name.endsWith('.bin')) {
            hasUnfingerprinted = true;
          }
        };
        try {
          if (typeof targetStore.keys === 'function') {
            for await (const name of targetStore.keys()) {
              if (typeof name === 'string') {
                indexName(name);
              }
            }
          } else if (typeof targetStore.entries === 'function') {
            for await (const pair of targetStore.entries()) {
              if (Array.isArray(pair) && typeof pair[0] === 'string') {
                indexName(pair[0]);
              }
            }
          }
        } catch {
          if (this._opfsDirIndexPromise === promise) {
            this._opfsDirIndexPromise = null;
          }
          return null;
        }
        if (this._opfsDirIndexedStore === targetStore && this._opfsDirIndexPromise === promise) {
          for (const fileName of this._opfsL2Entries.keys()) {
            indexName(fileName);
          }
          // Seed tracked OPFS L2 entries & byte accounting from parsed `r_<off>_<unitLength>_...`
          // filenames without touching `handle.getFile()` on warm boot, preventing double-counting
          // when warm reads promote existing entries in LRU order.
          let indexedBytes = 0;
          for (const fileName of known) {
            const existing = this._opfsL2Entries.get(fileName);
            if (existing && Number.isFinite(existing.byteLength) && existing.byteLength > 0) {
              indexedBytes += existing.byteLength;
            } else {
              const parsed = parseOpfsL2RangeFileMeta(fileName);
              if (parsed && Number.isFinite(parsed.unitLength) && parsed.unitLength > 0) {
                indexedBytes += parsed.unitLength;
                if (this._opfsL2Entries.size < MAX_OPFS_L2_TRACKED_ENTRIES) {
                  this._opfsL2Entries.set(fileName, {
                    normalizedPath: null,
                    pathToken: parsed.pathToken,
                    offset: parsed.offset,
                    unitLength: parsed.unitLength,
                    byteLength: parsed.unitLength,
                    isHot: isHotOpfsPathToken(parsed.pathToken),
                  });
                }
              }
            }
          }
          this._opfsL2TotalBytes = indexedBytes;
          this._opfsDirKnownFiles = known;
          this._opfsDirHasUnfingerprintedFiles = hasUnfingerprinted;
          this._opfsDirPathFingerprints = pathFps;
          this._opfsDirPathFpCounts = pathFpCounts;
          this._opfsDirIndexPromise = null;
          return known;
        }
        return this._opfsDirKnownFiles;
      })();
      this._opfsDirIndexPromise = promise;
      return promise;
    }

    async deleteDirEntry(store, fileName) {
      if (!store || !fileName) return false;
      this._evictCachedFileHandle(store, fileName);
      if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === store) {
        this._removeDirFileName(fileName);
      }
      try {
        if (typeof store.removeEntry === 'function') {
          await store.removeEntry(fileName);
          return true;
        }
        if (typeof store.delete === 'function') {
          return Boolean(await store.delete(fileName));
        }
        if (typeof store.remove === 'function') {
          await store.remove(fileName);
          return true;
        }
      } catch {
        // Ignore NotFoundError or unsupported delete failures.
      }
      return false;
    }

    async listDirEntryNames(store) {
      if (!store) return [];
      const names = [];
      try {
        if (typeof store.keys === 'function') {
          for await (const name of store.keys()) {
            if (typeof name === 'string') {
              names.push(name);
            }
          }
          return names;
        }
        if (typeof store.entries === 'function') {
          for await (const pair of store.entries()) {
            if (Array.isArray(pair) && typeof pair[0] === 'string') {
              names.push(pair[0]);
            }
          }
          return names;
        }
      } catch {
        // Ignore directory enumeration errors.
      }
      return names;
    }

    async invalidateStaleDirPath(store, normalizedPath, expectedFp, specificPrefix = null) {
      if (!store || !normalizedPath) return 0;
      const pathToken = this._getPathTokenCached(normalizedPath.toLowerCase());
      const expectedSuffix = expectedFp ? `_fp_${expectedFp}.bin` : '.bin';
      const isStaleMatch = (name) => {
        if (!isOpfsL2RangeFileName(name)) {
          return false;
        }
        if (specificPrefix !== null) {
          const activeName = expectedFp
            ? `${specificPrefix}_fp_${expectedFp}.bin`
            : `${specificPrefix}.bin`;
          if (name === activeName) return false;
          return name === `${specificPrefix}.bin` || name.startsWith(`${specificPrefix}_fp_`);
        }
        const belongsToPath =
          name.includes(`_${pathToken}.bin`) || name.includes(`_${pathToken}_fp_`);
        if (!belongsToPath) return false;
        if (expectedFp && name.endsWith(expectedSuffix)) {
          return false;
        }
        return true;
      };

      const staleNames = new Set();
      if (this.supportsDirIndex(store)) {
        const knownFiles = await this.ensureDirIndex(store);
        if (knownFiles !== null) {
          if (specificPrefix === null && expectedFp) {
            setBoundedMapEntry(
              this._opfsL2CheckedFingerprints,
              normalizedPath.toLowerCase(),
              expectedFp,
              MAX_FILE_FINGERPRINTS,
            );
          }
          for (const fileName of this._opfsL2Entries.keys()) {
            if (isStaleMatch(fileName)) {
              staleNames.add(fileName);
            }
          }
          for (const fileName of knownFiles) {
            if (isStaleMatch(fileName)) {
              staleNames.add(fileName);
            }
          }
          for (const staleName of staleNames) {
            this._removeDirFileName(staleName);
            this._untrackEntry(staleName);
          }
          let invalidated = 0;
          for (const staleName of staleNames) {
            const deleted = await this.deleteDirEntry(store, staleName);
            if (deleted) {
              invalidated += 1;
            }
          }
          return invalidated;
        }
      }

      for (const fileName of this._opfsL2Entries.keys()) {
        if (isStaleMatch(fileName)) {
          staleNames.add(fileName);
        }
      }
      const dirNames = await this.listDirEntryNames(store);
      for (let i = 0; i < dirNames.length; i += 1) {
        if (isStaleMatch(dirNames[i])) {
          staleNames.add(dirNames[i]);
        }
      }

      let invalidated = 0;
      for (const staleName of staleNames) {
        this._untrackEntry(staleName);
        const deleted = await this.deleteDirEntry(store, staleName);
        if (deleted) {
          invalidated += 1;
        }
      }
      return invalidated;
    }

    async evictDirForQuota(store, excludeFileName, targetBytes) {
      if (!store || !Number.isFinite(targetBytes) || targetBytes <= 0) {
        return 0;
      }
      let freedBytes = 0;
      const evicted = new Set();
      if (excludeFileName) {
        evicted.add(excludeFileName);
      }
      const fallbackUnitBytes = this._getDefaultUnitBytes() || 64 * 1024;
      // Pass 1: evict oldest non-hot streaming range-cache entries before touching protected hot
      // boot archives (`shaders.rpf`, `core_bvh4.rpf`). Strictly confined to `r_<off>_<len>_*.bin`
      // cache files so userdata files (`*.pgud`, `playgta6-userdata`, etc.) can NEVER be touched.
      const trackedSnapshot = Array.from(this._opfsL2Entries.entries());
      for (let pass = 0; pass < 2 && freedBytes < targetBytes; pass += 1) {
        const allowHot = pass === 1;
        for (let i = 0; i < trackedSnapshot.length; i += 1) {
          const [fileName, meta] = trackedSnapshot[i];
          if (freedBytes >= targetBytes) break;
          if (evicted.has(fileName)) continue;
          if (!isOpfsL2RangeFileName(fileName)) continue;
          if (
            this._inFlightOpfsL2FileNames.has(fileName) ||
            this._inFlightOpfsL2ReadFileNames.has(fileName)
          ) {
            continue;
          }
          if (!allowHot && isHotEntryMeta(meta)) continue;
          this._untrackEntry(fileName);
          evicted.add(fileName);
          const deleted = await this.deleteDirEntry(store, fileName);
          if (deleted) {
            freedBytes +=
              meta && Number.isFinite(meta.byteLength) && meta.byteLength > 0
                ? meta.byteLength
                : fallbackUnitBytes;
          }
        }
      }
      if (freedBytes < targetBytes) {
        const knownFiles = this.supportsDirIndex(store) ? await this.ensureDirIndex(store) : null;
        const dirNames =
          knownFiles !== null ? Array.from(knownFiles) : await this.listDirEntryNames(store);
        for (let pass = 0; pass < 2 && freedBytes < targetBytes; pass += 1) {
          const allowHot = pass === 1;
          for (let i = 0; i < dirNames.length && freedBytes < targetBytes; i += 1) {
            const name = dirNames[i];
            if (evicted.has(name) || !isOpfsL2RangeFileName(name)) continue;
            if (
              this._inFlightOpfsL2FileNames.has(name) ||
              this._inFlightOpfsL2ReadFileNames.has(name)
            ) {
              continue;
            }
            const parsed = parseOpfsL2RangeFileMeta(name);
            if (!allowHot && parsed && isHotOpfsPathToken(parsed.pathToken)) continue;
            evicted.add(name);
            const wasTracked = this._untrackEntry(name);
            const deleted = await this.deleteDirEntry(store, name);
            const estBytes =
              parsed && Number.isFinite(parsed.unitLength) && parsed.unitLength > 0
                ? parsed.unitLength
                : fallbackUnitBytes;
            if (!wasTracked) {
              this._opfsL2TotalBytes = Math.max(0, this._opfsL2TotalBytes - estBytes);
            }
            if (deleted) {
              freedBytes += estBytes;
            }
          }
        }
      }
      return freedBytes;
    }

    evictDirForQuotaSerialized(store, excludeFileName, targetBytes) {
      const run = () => this.evictDirForQuota(store, excludeFileName, targetBytes);
      const next = this._opfsL2QuotaEvictChain.then(run, run);
      this._opfsL2QuotaEvictChain = next.then(
        () => {},
        () => {},
      );
      return next;
    }

    async writeDirOnce(store, fileName, bytes) {
      if (isDetachedUint8Array(bytes) || bytes.byteLength === 0) {
        throw new TypeError('Invalid or detached OPFS write payload');
      }
      const startGen = this._lifecycleGen;
      const writeBuf =
        typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer
          ? bytes.slice()
          : bytes;
      const isStoreStillCurrent = () =>
        !this._destroyed && this._lifecycleGen === startGen;
      if (typeof store.getFileHandle === 'function') {
        const handle = await store.getFileHandle(fileName, { create: true });
        if (typeof handle.createSyncAccessHandle === 'function') {
          let fileModified = false;
          try {
            const syncHandle = await handle.createSyncAccessHandle();
            let writeCompleted = false;
            let primaryErr = null;
            try {
              if (typeof syncHandle.truncate === 'function') {
                fileModified = true;
                await syncHandle.truncate(0);
              }
              let pos = 0;
              let sawNonNumericWrite = false;
              while (pos < writeBuf.byteLength) {
                const view = pos === 0 ? writeBuf : writeBuf.subarray(pos);
                fileModified = true;
                const step = await syncHandle.write(view, { at: pos });
                if (typeof step !== 'number') {
                  sawNonNumericWrite = true;
                  break;
                }
                if (!Number.isFinite(step) || step <= 0 || step > view.byteLength) {
                  throw new Error(`Short OPFS sync write (${pos}/${writeBuf.byteLength})`);
                }
                pos += step;
              }
              if (sawNonNumericWrite) {
                if (typeof syncHandle.getSize === 'function') {
                  const writtenSize = await syncHandle.getSize();
                  if (
                    typeof writtenSize === 'number' &&
                    Number.isFinite(writtenSize) &&
                    writtenSize !== writeBuf.byteLength
                  ) {
                    throw new Error(`Partial OPFS sync write (${writtenSize}/${writeBuf.byteLength})`);
                  }
                }
              } else if (pos !== writeBuf.byteLength) {
                throw new Error(`Partial OPFS sync write (${pos}/${writeBuf.byteLength})`);
              }
              // OPFS L2 is a rebuildable read-only cache validated by exact length + ETag
              // fingerprint on read. Skip syncHandle.flush() by default to avoid a synchronous
              // Windows NTFS FlushFileBuffers() fsync barrier per chunk/slab; syncHandle.close()
              // flushes buffered bytes to the OS file cache cleanly.
              if (this.syncHandleFlushOnWrite && typeof syncHandle.flush === 'function') {
                await syncHandle.flush();
              }
              writeCompleted = true;
            } catch (writeErr) {
              primaryErr = writeErr;
              throw writeErr;
            } finally {
              if (!writeCompleted && fileModified && typeof syncHandle.truncate === 'function') {
                try {
                  await syncHandle.truncate(0);
                } catch {
                  // Ignore truncate cleanup errors so primaryErr (e.g. QuotaExceededError) is preserved.
                }
              }
              if (typeof syncHandle.close === 'function') {
                try {
                  await syncHandle.close();
                } catch (closeErr) {
                  if (primaryErr === null) {
                    throw closeErr;
                  }
                }
              }
            }
            if (isStoreStillCurrent()) {
              this._setCachedFileHandle(store, fileName, handle);
              if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === store) {
                this._recordDirFileName(fileName);
              }
            }
            return true;
          } catch (err) {
            this._evictCachedFileHandle(store, fileName);
            if (err && typeof err === 'object') {
              try {
                err._opfsFileModified = fileModified;
              } catch {
                // Ignore non-extensible error objects.
              }
            }
            if (isQuotaExceededError(err) || typeof handle.createWritable !== 'function') {
              throw err;
            }
            // Fall back cleanly to async FileSystemWritableFileStream when SyncAccessHandle fails or is locked.
          }
        }
        if (typeof handle.createWritable === 'function') {
          let writableModified = false;
          const writable = await handle.createWritable();
          try {
            writableModified = true;
            await writable.write(writeBuf);
            await writable.close();
          } catch (err) {
            this._evictCachedFileHandle(store, fileName);
            if (err && typeof err === 'object') {
              try {
                err._opfsFileModified = writableModified;
              } catch {
                // Ignore non-extensible error objects.
              }
            }
            if (typeof writable.abort === 'function') {
              try {
                await writable.abort();
              } catch {
                // Ignore abort failures during cleanup.
              }
            }
            throw err;
          }
          if (isStoreStillCurrent()) {
            this._setCachedFileHandle(store, fileName, handle);
            if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === store) {
              this._recordDirFileName(fileName);
            }
          }
          return true;
        }
        return false;
      }
      if (typeof store.set === 'function') {
        await store.set(fileName, writeBuf.slice());
        return true;
      }
      return false;
    }

    async runInvalidation(normalizedPath, expectedFp, countIfNoReport) {
      const backend = this.getBackend();
      if (!backend || !normalizedPath) {
        return 0;
      }
      let count = 0;
      try {
        if (backend.kind === 'range') {
          if (typeof backend.store.invalidateFingerprint === 'function') {
            const res = await backend.store.invalidateFingerprint(normalizedPath, expectedFp);
            count = extractInvalidatedCount(res);
          }
        } else if (backend.kind === 'opfsCache') {
          if (typeof backend.store.invalidateStaleFingerprint === 'function') {
            const res = await backend.store.invalidateStaleFingerprint(
              { path: normalizedPath },
              expectedFp,
            );
            count = extractInvalidatedCount(res);
          }
        } else if (backend.kind === 'opfsDir') {
          count = await this.invalidateStaleDirPath(
            backend.store,
            normalizedPath,
            expectedFp,
            null,
          );
        }
      } catch {
        // Degrade gracefully on OPFS invalidation failures.
      }
      if (count > 0) {
        this._stats.opfsL2Invalidations += count;
      } else if (countIfNoReport) {
        this._stats.opfsL2Invalidations += 1;
      }
      return count;
    }

    enqueueInvalidation(normalizedPath, expectedFp, options = {}) {
      const countIfNoReport = Boolean(options && options.countIfNoReport);
      const taskPromise = this.runInvalidation(normalizedPath, expectedFp, countIfNoReport);
      this._activeOpfsL2Writes.add(taskPromise);
      taskPromise.finally(() => {
        this._activeOpfsL2Writes.delete(taskPromise);
        if (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0) {
          const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
          for (let i = 0; i < waiters.length; i += 1) {
            waiters[i]();
          }
        }
      });
    }

    probeFingerprint(url, normPath) {
      const alreadyKnown = this._getFileFingerprint(url);
      if (alreadyKnown) {
        return Promise.resolve(alreadyKnown);
      }
      const fetchFn = this._getFetchImpl();
      if (typeof fetchFn !== 'function') {
        return Promise.resolve(null);
      }
      const existingProbe = this._inFlightFingerprintProbes.get(url);
      if (existingProbe) {
        return existingProbe;
      }
      const probePromise = (async () => {
        try {
          const res = await fetchFn(url, { method: 'HEAD' });
          if (res && res.body && typeof res.body.cancel === 'function') {
            try {
              await res.body.cancel();
            } catch {
              // Ignore body cancel errors on HEAD responses.
            }
          }
          if (!res || !res.ok) {
            return null;
          }
          let etag = getResponseHeader(res.headers, 'ETag');
          const clRaw = getResponseHeader(res.headers, 'Content-Length');
          let headSize = null;
          if (typeof clRaw === 'string' && /^\d+$/.test(clRaw.trim())) {
            const parsed = Number(clRaw.trim());
            if (Number.isSafeInteger(parsed) && parsed >= 0) {
              headSize = parsed;
            }
          }
          // If HEAD returned Content-Length without an ETag while OPFS already holds
          // `<size>_<etagHash16>` entries for this path, do NOT emit a size-only fingerprint
          // that would self-invalidate warm OPFS slabs; probe `GET Range: bytes=0-0` to retrieve ETag.
          if (etag === null && headSize !== null && normPath) {
            const cachedFps = this._opfsDirPathFingerprints.get(
              this._getPathTokenCached(normPath.toLowerCase()),
            );
            let hasTaggedForSize = false;
            if (cachedFps) {
              const sizePrefix = `${headSize}_`;
              for (const existingFp of cachedFps) {
                if (typeof existingFp === 'string' && existingFp.startsWith(sizePrefix)) {
                  hasTaggedForSize = true;
                  break;
                }
              }
            }
            if (hasTaggedForSize) {
              try {
                const probeRes = await fetchFn(url, {
                  headers: { Range: 'bytes=0-0' },
                });
                if (probeRes && probeRes.body && typeof probeRes.body.cancel === 'function') {
                  try {
                    await probeRes.body.cancel();
                  } catch {
                    // Ignore body cancel errors on Range probe.
                  }
                }
                if (probeRes && (probeRes.ok || probeRes.status === 206)) {
                  const rangeEtag = getResponseHeader(probeRes.headers, 'ETag');
                  if (typeof rangeEtag === 'string' && rangeEtag.trim().length > 0) {
                    etag = rangeEtag.trim();
                  }
                }
              } catch {
                // Fall back to returning null so the first real Range GET supplies ETag without
                // prematurely invalidating warm OPFS files.
              }
              if (etag === null) {
                return null;
              }
            }
          }
          if (etag === null && headSize === null) {
            return null;
          }
          if (this._recordObservedHttpMeta) {
            const resolvedFp = this._recordObservedHttpMeta(url, headSize, etag);
            return resolvedFp || this._getFileFingerprint(url) || null;
          }
          return buildFileFingerprint(headSize, etag);
        } catch {
          // Degrade gracefully when HEAD is unsupported or fails; Range GET will populate metadata.
          return null;
        }
      })();
      this._inFlightFingerprintProbes.set(url, probePromise);
      probePromise.finally(() => {
        if (this._inFlightFingerprintProbes.get(url) === probePromise) {
          this._inFlightFingerprintProbes.delete(url);
        }
      });
      return probePromise;
    }

    async tryRead(url, offset, unitLength, knownSize = null, overrideFp = null) {
      if (this._destroyed) {
        return null;
      }
      const backend = this.getBackend();
      if (!backend) {
        return null;
      }
      if (!isValidOffsetLength(offset, unitLength)) {
        return null;
      }
      const validKnownSize =
        knownSize === null || knownSize === undefined
          ? null
          : Number.isSafeInteger(knownSize) && knownSize >= 0
            ? knownSize
            : null;
      if (knownSize !== null && knownSize !== undefined && validKnownSize === null) {
        return null;
      }
      if (validKnownSize !== null && offset >= validKnownSize) {
        return null;
      }
      const readGen = this._lifecycleGen;
      if (this._shouldBypassSmallLoopbackEntry(url, unitLength)) {
        this._stats.opfsL2LoopbackBypasses = (this._stats.opfsL2LoopbackBypasses || 0) + 1;
        return null;
      }
      const normPath = this._normalizePathCached(url);
      if (!normPath || !isHotNormalizedOpfsL2Path(normPath, this.opfsL2Allowlist, url)) {
        return null;
      }
      const pathKey = normPath.toLowerCase();
      let fp =
        overrideFp !== null && overrideFp !== undefined
          ? buildFileFingerprint(overrideFp)
          : this._getFileFingerprint(url);
      if (!fp) {
        if (backend.kind === 'opfsDir') {
          let knownFilesForFp = null;
          if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === backend.store) {
            knownFilesForFp = this._opfsDirKnownFiles;
          } else if (this.supportsDirIndex(backend.store)) {
            knownFilesForFp = await this.ensureDirIndex(backend.store);
          }
          if (knownFilesForFp !== null) {
            if (knownFilesForFp.size === 0) {
              this._stats.opfsL2NegFilterHits = (this._stats.opfsL2NegFilterHits || 0) + 1;
              this._stats.opfsL2Misses += 1;
              return null;
            }
            const cachedFps = this._opfsDirPathFingerprints.get(this._getPathTokenCached(pathKey));
            if (cachedFps && cachedFps.size > 0) {
              fp = await this.probeFingerprint(url, normPath);
            } else {
              this._stats.opfsL2NegFilterHits = (this._stats.opfsL2NegFilterHits || 0) + 1;
            }
          }
        }
        if (!fp) {
          this._stats.opfsL2Misses += 1;
          return null;
        }
      }

      let rawBytes = null;
      let reportedSize = null;
      let reportedEtag = null;
      let staleInvalidated = false;

      const writeKey = `${pathKey}::${offset}::${unitLength}::${fp}`;
      const queuedTask = this._opfsL2WriteQueue.get(writeKey);
      const pendingBytes =
        queuedTask && queuedTask.bytes instanceof Uint8Array
          ? queuedTask.bytes
          : this._inFlightOpfsL2WritePayloads.get(writeKey) || null;
      if (pendingBytes instanceof Uint8Array && pendingBytes.byteLength > 0) {
        rawBytes = pendingBytes.slice();
      } else {
        const coveringSlabSize = this._getCoveringSlabSize();
        if (
          coveringSlabSize > unitLength &&
          unitLength > 0 &&
          (offset % coveringSlabSize) + unitLength <= coveringSlabSize
        ) {
          const slabStart = Math.floor(offset / coveringSlabSize) * coveringSlabSize;
          const slabWriteKey = `${pathKey}::${slabStart}::${coveringSlabSize}::${fp}`;
          const queuedSlabTask = this._opfsL2WriteQueue.get(slabWriteKey);
          const pendingSlabBytes =
            queuedSlabTask && queuedSlabTask.bytes instanceof Uint8Array
              ? queuedSlabTask.bytes
              : this._inFlightOpfsL2WritePayloads.get(slabWriteKey) || null;
          if (pendingSlabBytes instanceof Uint8Array && pendingSlabBytes.byteLength > 0) {
            const relStart = offset - slabStart;
            if (relStart < pendingSlabBytes.byteLength) {
              const relEnd = Math.min(pendingSlabBytes.byteLength, relStart + unitLength);
              if (relEnd > relStart) {
                rawBytes = pendingSlabBytes.slice(relStart, relEnd);
              }
            }
          }
        }
      }

      try {
        if (rawBytes !== null) {
          // Served directly from pending/in-flight OPFS write-through buffer.
        } else if (backend.kind === 'range') {
          if (typeof backend.store.readRange !== 'function') {
            this._stats.opfsL2Misses += 1;
            return null;
          }
          const res = await backend.store.readRange(normPath, offset, unitLength, fp);
          if (res instanceof Uint8Array) {
            rawBytes = res.slice();
          } else if (res instanceof ArrayBuffer) {
            rawBytes = new Uint8Array(res.slice(0));
          } else if (res && typeof res === 'object') {
            if (res.invalidated === true || res.stale === true) {
              staleInvalidated = true;
            } else if (res.hit !== false) {
              const payload = res.bytes !== undefined ? res.bytes : res.data;
              if (payload instanceof Uint8Array) {
                rawBytes = payload.slice();
              } else if (payload instanceof ArrayBuffer) {
                rawBytes = new Uint8Array(payload.slice(0));
              }
              if (Number.isSafeInteger(res.size) && res.size >= 0) {
                reportedSize = res.size;
              }
              if (typeof res.etag === 'string' && res.etag.trim()) {
                reportedEtag = res.etag.trim();
              }
            }
          }
        } else if (backend.kind === 'opfsCache') {
          const entry = await backend.store.getEntry(
            { path: normPath, offset, length: unitLength },
            { fileFingerprint: fp },
          );
          if (entry && entry.invalidated) {
            staleInvalidated = true;
          } else if (entry && entry.hit && entry.data instanceof Uint8Array) {
            rawBytes = entry.data.slice();
          }
        } else if (backend.kind === 'opfsDir') {
          if (typeof backend.store.getFileHandle === 'function') {
            // Exact in-memory negative-lookup filter: once _opfsDirKnownFiles is initialized,
            // short-circuit cold misses synchronously with 0 getFileHandle() / NTFS syscalls.
            let knownFiles = null;
            if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === backend.store) {
              knownFiles = this._opfsDirKnownFiles;
            } else if (this.supportsDirIndex(backend.store)) {
              knownFiles = await this.ensureDirIndex(backend.store);
            }
            if (knownFiles !== null && knownFiles.size === 0) {
              setBoundedMapEntry(
                this._opfsL2CheckedFingerprints,
                pathKey,
                fp,
                MAX_FILE_FINGERPRINTS,
              );
              this._stats.opfsL2NegFilterHits = (this._stats.opfsL2NegFilterHits || 0) + 1;
              this._stats.opfsL2Misses += 1;
              return null;
            }
            const pathToken = this._getPathTokenCached(pathKey);
            const prefix = `r_${offset}_${unitLength}_${pathToken}`;
            let fileName = fp ? `${prefix}_fp_${fp}.bin` : `${prefix}.bin`;
            let readSliceOffset = 0;
            let readSliceLength = 0;
            let expectedSlabFileSize = null;
            let isCoveringSlabRead = false;
            if (knownFiles !== null && !knownFiles.has(fileName)) {
              // Adaptive cross-unit OPFS hit: if a 64 KiB chunk misses, check whether a
              // persisted covering 2 MiB slab for the exact same fingerprint already exists on disk!
              const coveringSlabSize = this._getCoveringSlabSize();
              let foundCoveringSlab = false;
              if (
                coveringSlabSize > unitLength &&
                unitLength > 0 &&
                (offset % coveringSlabSize) + unitLength <= coveringSlabSize
              ) {
                const slabStart = Math.floor(offset / coveringSlabSize) * coveringSlabSize;
                const slabPrefix = `r_${slabStart}_${coveringSlabSize}_${pathToken}`;
                const slabFileName = fp ? `${slabPrefix}_fp_${fp}.bin` : `${slabPrefix}.bin`;
                if (knownFiles.has(slabFileName)) {
                  const fileTotal =
                    validKnownSize !== null ? validKnownSize : parseSizeFromFingerprint(fp);
                  fileName = slabFileName;
                  readSliceOffset = offset - slabStart;
                  readSliceLength = unitLength;
                  expectedSlabFileSize =
                    fileTotal !== null
                      ? Math.max(0, Math.min(coveringSlabSize, fileTotal - slabStart))
                      : null;
                  isCoveringSlabRead = true;
                  foundCoveringSlab = true;
                }
              }
              if (!foundCoveringSlab) {
                this._evictCachedFileHandle(backend.store, fileName);
                if (this._opfsL2CheckedFingerprints.get(pathKey) !== fp) {
                  const cachedFps = this._opfsDirPathFingerprints.get(pathToken);
                  const hasOtherFp = Boolean(
                    cachedFps &&
                      cachedFps.size > 0 &&
                      !(cachedFps.size === 1 && cachedFps.has(fp)),
                  );
                  if (hasOtherFp || this._opfsDirHasUnfingerprintedFiles) {
                    const inv = await this.invalidateStaleDirPath(
                      backend.store,
                      normPath,
                      fp,
                      null,
                    );
                    if (inv > 0) {
                      this._stats.opfsL2Invalidations += inv;
                    }
                  } else {
                    setBoundedMapEntry(
                      this._opfsL2CheckedFingerprints,
                      pathKey,
                      fp,
                      MAX_FILE_FINGERPRINTS,
                    );
                  }
                }
                this._stats.opfsL2NegFilterHits = (this._stats.opfsL2NegFilterHits || 0) + 1;
                this._stats.opfsL2Misses += 1;
                return null;
              }
            }
            const readFromHandle = async (h) => {
              let outBytes = null;
              let corruptSize = false;
              let syncLockedOrFailed = false;
              const prevReadRef = this._inFlightOpfsL2ReadFileNames.get(fileName) || 0;
              this._inFlightOpfsL2ReadFileNames.set(fileName, prevReadRef + 1);
              try {
                // Prefer FileSystemSyncAccessHandle in DedicatedWorker contexts before getFile()
                // to avoid Blob/File allocation and IPC overhead on warm slab/chunk reads.
                if (typeof h.createSyncAccessHandle === 'function') {
                  try {
                    const syncHandle = await h.createSyncAccessHandle();
                    try {
                      const canSyncRead =
                        typeof syncHandle.getSize === 'function' &&
                        typeof syncHandle.read === 'function';
                      if (canSyncRead) {
                        const sz = await syncHandle.getSize();
                        const readSyncSlice = async (targetLen, baseOffset) => {
                          const out = new Uint8Array(targetLen);
                          let pos = 0;
                          while (pos < targetLen) {
                            const view = pos === 0 ? out : out.subarray(pos);
                            const step = await syncHandle.read(view, { at: baseOffset + pos });
                            if (
                              typeof step !== 'number' ||
                              !Number.isFinite(step) ||
                              step <= 0 ||
                              step > view.byteLength
                            ) {
                              break;
                            }
                            pos += step;
                          }
                          return pos === targetLen ? out : null;
                        };
                        if (!Number.isSafeInteger(sz) || sz <= 0) {
                          corruptSize = true;
                        } else if (isCoveringSlabRead) {
                          if (
                            (expectedSlabFileSize !== null && sz !== expectedSlabFileSize) ||
                            readSliceOffset >= sz
                          ) {
                            corruptSize = true;
                          } else {
                            const take = Math.min(readSliceLength, sz - readSliceOffset);
                            if (take > 0) {
                              outBytes = await readSyncSlice(take, readSliceOffset);
                              if (outBytes === null) {
                                corruptSize = true;
                              }
                            }
                          }
                        } else if (sz > unitLength) {
                          // Guard against allocating an oversized buffer on a corrupt/oversized file.
                          corruptSize = true;
                        } else {
                          outBytes = await readSyncSlice(sz, 0);
                          if (outBytes === null) {
                            corruptSize = true;
                          }
                        }
                      }
                    } finally {
                      if (typeof syncHandle.close === 'function') {
                        try {
                          await syncHandle.close();
                        } catch {
                          // Ignore close errors after read completion or error.
                        }
                      }
                    }
                  } catch {
                    syncLockedOrFailed = true;
                    // Fall back to handle.getFile() when SyncAccessHandle is locked or unsupported.
                  }
                }
                if (outBytes === null && !corruptSize && typeof h.getFile === 'function') {
                  const file = await h.getFile();
                  const fileSize =
                    typeof file.size === 'number' && Number.isFinite(file.size) ? file.size : null;
                  if (isCoveringSlabRead) {
                    if (
                      fileSize !== null &&
                      (fileSize <= 0 ||
                        (expectedSlabFileSize !== null && fileSize !== expectedSlabFileSize) ||
                        readSliceOffset >= fileSize)
                    ) {
                      corruptSize = true;
                    } else if (fileSize !== null && typeof file.slice === 'function') {
                      const take = Math.min(readSliceLength, fileSize - readSliceOffset);
                      if (take > 0) {
                        const buf = await file
                          .slice(readSliceOffset, readSliceOffset + take)
                          .arrayBuffer();
                        outBytes = new Uint8Array(buf);
                        if (outBytes.byteLength !== take) {
                          outBytes = null;
                          corruptSize = true;
                        }
                      }
                    } else {
                      const buf = await file.arrayBuffer();
                      const full = new Uint8Array(buf);
                      if (
                        full.byteLength <= 0 ||
                        (expectedSlabFileSize !== null && full.byteLength !== expectedSlabFileSize) ||
                        readSliceOffset >= full.byteLength
                      ) {
                        corruptSize = true;
                      } else {
                        const take = Math.min(readSliceLength, full.byteLength - readSliceOffset);
                        outBytes = take > 0 ? full.slice(readSliceOffset, readSliceOffset + take) : null;
                      }
                    }
                  } else if (fileSize !== null && (fileSize <= 0 || fileSize > unitLength)) {
                    corruptSize = true;
                  } else {
                    const buf = await file.arrayBuffer();
                    outBytes = new Uint8Array(buf);
                  }
                }
                return { bytes: outBytes, corrupt: corruptSize, transientError: syncLockedOrFailed && outBytes === null && !corruptSize };
              } finally {
                const curReadRef = this._inFlightOpfsL2ReadFileNames.get(fileName) || 0;
                if (curReadRef <= 1) {
                  this._inFlightOpfsL2ReadFileNames.delete(fileName);
                } else {
                  this._inFlightOpfsL2ReadFileNames.set(fileName, curReadRef - 1);
                }
              }
            };
            let handle = this._getCachedFileHandle(backend.store, fileName);
            const usedCachedHandle = handle !== null;
            let cachedReadCorrupt = false;
            if (usedCachedHandle) {
              try {
                const readRes = await readFromHandle(handle);
                rawBytes = readRes.bytes;
                cachedReadCorrupt = readRes.corrupt;
              } catch {
                rawBytes = null;
                cachedReadCorrupt = false;
              }
              if (rawBytes === null || rawBytes.byteLength === 0) {
                this._evictCachedFileHandle(backend.store, fileName);
                if (isCoveringSlabRead && cachedReadCorrupt) {
                  this._removeDirFileName(fileName);
                  this._untrackEntry(fileName);
                  await this.deleteDirEntry(backend.store, fileName);
                  this._stats.opfsL2Invalidations += 1;
                }
                handle = null;
                rawBytes = null;
              }
            }
            if (handle === null && !(isCoveringSlabRead && usedCachedHandle && cachedReadCorrupt)) {
              try {
                handle = await backend.store.getFileHandle(fileName, { create: false });
              } catch (err) {
                if (isNotFoundError(err)) {
                  if (knownFiles !== null) {
                    this._removeDirFileName(fileName);
                    this._untrackEntry(fileName);
                    if (this._opfsL2CheckedFingerprints.get(pathKey) !== fp) {
                      const inv = await this.invalidateStaleDirPath(
                        backend.store,
                        normPath,
                        fp,
                        null,
                      );
                      if (inv > 0) {
                        this._stats.opfsL2Invalidations += inv;
                      }
                    }
                  } else {
                    const inv = await this.invalidateStaleDirPath(
                      backend.store,
                      normPath,
                      fp,
                      prefix,
                    );
                    if (inv > 0) {
                      this._stats.opfsL2Invalidations += inv;
                    }
                  }
                  this._stats.opfsL2Misses += 1;
                  return null;
                }
                throw err;
              }
              const freshReadRes = await readFromHandle(handle);
              rawBytes = freshReadRes.bytes;
              if (rawBytes instanceof Uint8Array && rawBytes.byteLength > 0) {
                if (!this._destroyed && this._lifecycleGen === readGen) {
                  this._setCachedFileHandle(backend.store, fileName, handle);
                }
              } else if (isCoveringSlabRead && freshReadRes.corrupt) {
                this._evictCachedFileHandle(backend.store, fileName);
                this._removeDirFileName(fileName);
                this._untrackEntry(fileName);
                await this.deleteDirEntry(backend.store, fileName);
                this._stats.opfsL2Invalidations += 1;
                this._stats.opfsL2Misses += 1;
                return null;
              }
            } else if (isCoveringSlabRead && (!(rawBytes instanceof Uint8Array) || rawBytes.byteLength === 0)) {
              this._stats.opfsL2Misses += 1;
              return null;
            }
            if (!this._destroyed && this._lifecycleGen === readGen) {
              if (knownFiles !== null) {
                this._recordDirFileName(fileName);
              }
              if (this._opfsL2Entries.has(fileName)) {
                const meta = this._opfsL2Entries.get(fileName);
                this._opfsL2Entries.delete(fileName);
                this._opfsL2Entries.set(fileName, meta);
              } else if (!isCoveringSlabRead && rawBytes instanceof Uint8Array) {
                this._trackEntry(fileName, {
                  normalizedPath: normPath,
                  offset,
                  unitLength,
                  byteLength: rawBytes.byteLength,
                  isHot: isHotNormalizedOpfsL2Path(normPath, DEFAULT_HOT_OPFS_RPF_ALLOWLIST),
                });
              }
            }
          } else if (typeof backend.store.get === 'function') {
            const pathToken = this._getPathTokenCached(pathKey);
            const prefix = `r_${offset}_${unitLength}_${pathToken}`;
            const fileName = fp ? `${prefix}_fp_${fp}.bin` : `${prefix}.bin`;
            const val = await backend.store.get(fileName);
            if (val === undefined || val === null) {
              const inv = await this.invalidateStaleDirPath(
                backend.store,
                normPath,
                fp,
                prefix,
              );
              if (inv > 0) {
                this._stats.opfsL2Invalidations += inv;
              }
              this._stats.opfsL2Misses += 1;
              return null;
            }
            if (val instanceof Uint8Array) {
              rawBytes = val.slice();
            } else if (val instanceof ArrayBuffer) {
              rawBytes = new Uint8Array(val.slice(0));
            }
          }
        }
      } catch {
        // Degrade gracefully on OPFS L2 read errors and fall back to HTTP.
        this._stats.opfsL2Misses += 1;
        return null;
      }

      if (staleInvalidated) {
        this._stats.opfsL2Invalidations += 1;
        this._stats.opfsL2Misses += 1;
        return null;
      }

      if (!(rawBytes instanceof Uint8Array) || rawBytes.byteLength === 0 || rawBytes.byteLength > unitLength) {
        this._stats.opfsL2Misses += 1;
        return null;
      }

      const expectedSize =
        validKnownSize !== null
          ? validKnownSize
          : reportedSize !== null
            ? reportedSize
            : parseSizeFromFingerprint(fp);
      if (expectedSize !== null) {
        const expectedLen = Math.max(0, Math.min(unitLength, expectedSize - offset));
        if (rawBytes.byteLength !== expectedLen) {
          this._stats.opfsL2Misses += 1;
          this.enqueueInvalidation(normPath, fp, { countIfNoReport: true });
          return null;
        }
      }

      this._stats.opfsL2Hits += 1;
      if (!this._destroyed && this._lifecycleGen === readGen) {
        setBoundedMapEntry(
          this._opfsL2ValidatedFingerprints,
          pathKey,
          fp,
          MAX_FILE_FINGERPRINTS,
        );
      }
      this._hitBuffers.add(rawBytes);

      if (this._setFileMetadata && this._getFileSize(url) === null) {
        if (expectedSize !== null) {
          this._setFileMetadata(url, expectedSize, reportedEtag !== null ? reportedEtag : undefined);
        } else if (offset === 0 && rawBytes.byteLength < unitLength) {
          this._setFileMetadata(
            url,
            rawBytes.byteLength,
            reportedEtag !== null ? reportedEtag : undefined,
          );
        }
      }

      return rawBytes;
    }

    async writeTask(task) {
      if (this._destroyed) {
        return false;
      }
      const backend = this.getBackend();
      if (!backend) {
        return false;
      }
      const startGen = this._lifecycleGen;
      const { normalizedPath, offset, unitLength, bytes, fileFingerprint } = task;
      if (!isValidOffsetLength(offset, unitLength) || isDetachedUint8Array(bytes) || bytes.byteLength === 0 || bytes.byteLength > unitLength) {
        this._stats.opfsL2WriteErrors += 1;
        return false;
      }
      try {
        if (backend.kind === 'range') {
          if (typeof backend.store.writeRange !== 'function') {
            return false;
          }
          const res = await backend.store.writeRange(
            normalizedPath,
            offset,
            unitLength,
            bytes,
            fileFingerprint,
          );
          if (
            res === false ||
            (res &&
              typeof res === 'object' &&
              (res.stored === false || res.ok === false || res.written === false))
          ) {
            this._stats.opfsL2WriteErrors += 1;
            return false;
          }
          this._stats.opfsL2Writes += 1;
          return true;
        }

        if (backend.kind === 'opfsCache') {
          const res = await backend.store.put(
            { path: normalizedPath, offset, length: unitLength },
            bytes,
            { fileFingerprint },
          );
          if (res && res.stored) {
            this._stats.opfsL2Writes += 1;
            return true;
          }
          this._stats.opfsL2WriteErrors += 1;
          return false;
        }

        if (backend.kind === 'opfsDir') {
          const pathToken = this._getPathTokenCached(
            typeof normalizedPath === 'string' ? normalizedPath.toLowerCase() : String(normalizedPath || ''),
          );
          const fpToken = buildFileFingerprint(fileFingerprint);
          const fileName = fpToken
            ? `r_${offset}_${unitLength}_${pathToken}_fp_${fpToken}.bin`
            : `r_${offset}_${unitLength}_${pathToken}.bin`;
          const isSameStoreActive = () => {
            if (this._destroyed || this._lifecycleGen !== startGen) {
              return false;
            }
            const cur = this.getBackend();
            return Boolean(cur && cur.kind === 'opfsDir' && cur.store === backend.store);
          };
          const enforceProactiveDiskBudget = async () => {
            if (!isSameStoreActive()) {
              return;
            }
            if (this.opfsL2MaxBytes > 0 && this._opfsL2TotalBytes > this.opfsL2MaxBytes) {
              const excess = this._opfsL2TotalBytes - this.opfsL2MaxBytes;
              const freed = await this.evictDirForQuotaSerialized(backend.store, fileName, excess);
              if (freed > 0) {
                this._stats.opfsL2ProactiveEvictions += 1;
              }
            }
          };
          const maybeTriggerPeriodicQuotaRefresh = () => {
            this._writesSinceQuotaRefresh += 1;
            if (
              this._writesSinceQuotaRefresh >= OPFS_L2_QUOTA_REFRESH_WRITE_INTERVAL &&
              !this._quotaRefreshInFlight &&
              this._hasStorageEstimator()
            ) {
              this._writesSinceQuotaRefresh = 0;
              this.refreshQuotaBudget().catch(() => {});
            }
          };
          const recordSuccess = async () => {
            if (isSameStoreActive()) {
              this._trackEntry(fileName, {
                normalizedPath,
                offset,
                unitLength,
                byteLength: bytes.byteLength,
                isHot: isHotNormalizedOpfsL2Path(normalizedPath, DEFAULT_HOT_OPFS_RPF_ALLOWLIST),
              });
            }
            this._stats.opfsL2Writes += 1;
            await enforceProactiveDiskBudget();
            maybeTriggerPeriodicQuotaRefresh();
          };
          const prevRef = this._inFlightOpfsL2FileNames.get(fileName) || 0;
          this._inFlightOpfsL2FileNames.set(fileName, prevRef + 1);
          try {
            const wrote = await this.writeDirOnce(backend.store, fileName, bytes);
            if (wrote) {
              await recordSuccess();
              return true;
            }
            this._stats.opfsL2WriteErrors += 1;
            return false;
          } catch (err) {
            const lockWithoutModify =
              isOpfsLockError(err) &&
              (!err || err._opfsFileModified !== true) &&
              (this._opfsL2Entries.has(fileName) ||
                this._inFlightOpfsL2ReadFileNames.has(fileName));
            if (!lockWithoutModify) {
              this._untrackEntry(fileName);
              await this.deleteDirEntry(backend.store, fileName);
            }
            if (!isQuotaExceededError(err)) {
              this._stats.opfsL2WriteErrors += 1;
              return false;
            }
            if (this._destroyed || this._lifecycleGen !== startGen) {
              this._stats.opfsL2WriteErrors += 1;
              return false;
            }
            if (this._hasStorageEstimator() && !this._quotaRefreshInFlight) {
              this.refreshQuotaBudget().catch(() => {});
            }
            const scaleBytes = this._getQuotaScaleBytes();
            const round1Target = Math.max(
              bytes.byteLength,
              Math.ceil(Math.max(scaleBytes || bytes.byteLength, 1) * 0.25),
            );
            const freed1 = await this.evictDirForQuotaSerialized(
              backend.store,
              fileName,
              round1Target,
            );
            try {
              const retryWrote = await this.writeDirOnce(backend.store, fileName, bytes);
              if (retryWrote) {
                await recordSuccess();
                return true;
              }
              this._stats.opfsL2WriteErrors += 1;
              return false;
            } catch (retryErr) {
              this._untrackEntry(fileName);
              await this.deleteDirEntry(backend.store, fileName);
              // Bounded Round-2 escalation: if Round 1 made progress but origin quota is still
              // tight (e.g. userdata saves also occupy origin quota), evict up to 50% of remaining
              // L2 cache to reclaim headroom and retry once more.
              if (isQuotaExceededError(retryErr) && freed1 > 0) {
                const round2Target = Math.max(
                  round1Target * 2,
                  Math.ceil(this._opfsL2TotalBytes * 0.5),
                );
                const freed2 = await this.evictDirForQuotaSerialized(
                  backend.store,
                  fileName,
                  round2Target,
                );
                if (freed2 > 0) {
                  try {
                    const retry2Wrote = await this.writeDirOnce(backend.store, fileName, bytes);
                    if (retry2Wrote) {
                      await recordSuccess();
                      return true;
                    }
                  } catch {
                    this._untrackEntry(fileName);
                    await this.deleteDirEntry(backend.store, fileName);
                  }
                }
              }
              this._stats.opfsL2WriteErrors += 1;
              return false;
            }
          } finally {
            const curRef = this._inFlightOpfsL2FileNames.get(fileName) || 0;
            if (curRef <= 1) {
              this._inFlightOpfsL2FileNames.delete(fileName);
            } else {
              this._inFlightOpfsL2FileNames.set(fileName, curRef - 1);
            }
          }
        }
      } catch {
        this._stats.opfsL2WriteErrors += 1;
        return false;
      }
      return false;
    }

    _hasStorageEstimator() {
      return Boolean(
        typeof this._storageEstimateFn === 'function' ||
          (typeof navigator !== 'undefined' &&
            navigator &&
            navigator.storage &&
            typeof navigator.storage.estimate === 'function'),
      );
    }

    async refreshQuotaBudget(estimateOverride = null) {
      if (this._destroyed || !this.opfsL2Enabled) {
        return null;
      }
      const backend = this.getBackend();
      if (!backend && !estimateOverride) {
        return null;
      }
      if (!estimateOverride && this._quotaRefreshInFlight) {
        return this._quotaRefreshInFlight;
      }
      const startGen = this._lifecycleGen;
      const run = async () => {
        let estimate = estimateOverride;
        if (!estimate) {
          try {
            if (typeof this._storageEstimateFn === 'function') {
              estimate = await this._storageEstimateFn();
            } else if (
              typeof navigator !== 'undefined' &&
              navigator &&
              navigator.storage &&
              typeof navigator.storage.estimate === 'function'
            ) {
              estimate = await navigator.storage.estimate();
            }
          } catch {
            estimate = null;
          }
        }
        if (this._destroyed || this._lifecycleGen !== startGen) {
          return null;
        }
        const computed = computeOpfsL2BudgetFromQuota(estimate, {
          maxBudgetBytes: this._opfsL2CeilingBytes,
          currentOpfsBytes: this._opfsL2TotalBytes,
        });
        const nextBudget = this._explicitOpfsL2MaxBytes
          ? computed.source === 'quota'
            ? Math.min(this._opfsL2CeilingBytes, computed.maxBytes)
            : this._opfsL2CeilingBytes
          : computed.maxBytes;
        this.opfsL2MaxBytes = nextBudget;
        const quotaExhausted = Boolean(
          computed.source === 'quota' &&
            nextBudget === 0 &&
            (this._opfsL2CeilingBytes > 0 || !this._explicitOpfsL2MaxBytes),
        );
        this._quotaBudgetExhausted = quotaExhausted;
        this._lastQuotaBudget = Object.assign({}, computed, { appliedMaxBytes: nextBudget });
        if (
          backend &&
          backend.kind === 'opfsDir' &&
          this._opfsL2TotalBytes > nextBudget &&
          (nextBudget > 0 || computed.pressure === 'critical' || quotaExhausted)
        ) {
          const excess = this._opfsL2TotalBytes - nextBudget;
          if (excess > 0) {
            const freed = await this.evictDirForQuotaSerialized(backend.store, null, excess);
            if (freed > 0) {
              this._stats.opfsL2ProactiveEvictions += 1;
            }
          }
        }
        return this._lastQuotaBudget;
      };
      if (estimateOverride) {
        return run();
      }
      const p = run();
      this._quotaRefreshInFlight = p;
      p.finally(() => {
        if (this._quotaRefreshInFlight === p) {
          this._quotaRefreshInFlight = null;
        }
      });
      return p;
    }

    _isRedundantOrCoveredQueuedTask(task) {
      if (
        !task ||
        typeof task.normalizedPath !== 'string' ||
        !task.normalizedPath ||
        !task.fileFingerprint ||
        !(task.bytes instanceof Uint8Array)
      ) {
        return false;
      }
      const pathKey = task.pathKey || task.normalizedPath.toLowerCase();
      const fp = task.fileFingerprint;
      const offset = task.offset;
      const unitLength = task.unitLength;
      const coveringSlabSize = this._getCoveringSlabSize();
      const isSubSlabChunk =
        coveringSlabSize > unitLength &&
        unitLength > 0 &&
        (offset % coveringSlabSize) + unitLength <= coveringSlabSize;
      let slabStart = 0;
      if (isSubSlabChunk) {
        slabStart = Math.floor(offset / coveringSlabSize) * coveringSlabSize;
        const slabWriteKey = `${pathKey}::${slabStart}::${coveringSlabSize}::${fp}`;
        if (
          this._opfsL2WriteQueue.has(slabWriteKey) ||
          this._inFlightOpfsL2WriteKeys.has(slabWriteKey)
        ) {
          return true;
        }
      }
      const backend = this.getBackend();
      if (backend && backend.kind === 'opfsDir') {
        const pathToken = this._getPathTokenCached(pathKey);
        const fileName = `r_${offset}_${unitLength}_${pathToken}_fp_${fp}.bin`;
        const tracked = this._opfsL2Entries.get(fileName);
        const dirIndexed =
          this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === backend.store;
        if (dirIndexed && this._opfsDirKnownFiles.has(fileName)) {
          if (!tracked || tracked.byteLength === task.bytes.byteLength) {
            return true;
          }
        } else if (!dirIndexed && tracked && tracked.byteLength === task.bytes.byteLength) {
          return true;
        }
        if (isSubSlabChunk) {
          const slabFileName = `r_${slabStart}_${coveringSlabSize}_${pathToken}_fp_${fp}.bin`;
          if (
            (dirIndexed && this._opfsDirKnownFiles.has(slabFileName)) ||
            this._opfsL2Entries.has(slabFileName)
          ) {
            return true;
          }
        }
      }
      return false;
    }

    _evictQueuedWritesForCapacity(incomingBytes, incomingIsHot) {
      const capBytes = this.maxPendingOpfsL2WriteBytes;
      const capCount = this.maxPendingOpfsL2Writes;
      const fits = () =>
        this._opfsL2WriteQueue.size < capCount &&
        (capBytes <= 0 || this._opfsL2QueuedBytes + incomingBytes <= capBytes);
      if (fits()) {
        return true;
      }

      // If the incoming write is a cold world-streaming entry, never evict protected hot boot
      // writes (shaders.rpf, core_bvh4.rpf); check first whether dropping non-hot entries alone
      // is sufficient, and otherwise drop/skip the incoming cold write cleanly.
      if (!incomingIsHot) {
        let nonHotCount = 0;
        let nonHotBytes = 0;
        for (const qTask of this._opfsL2WriteQueue.values()) {
          if (!qTask || !qTask.isHot) {
            nonHotCount += 1;
            if (qTask && qTask.bytes instanceof Uint8Array) {
              nonHotBytes += qTask.bytes.byteLength;
            }
          }
        }
        const canFitByCount = this._opfsL2WriteQueue.size - nonHotCount < capCount;
        const canFitByBytes =
          capBytes <= 0 || this._opfsL2QueuedBytes - nonHotBytes + incomingBytes <= capBytes;
        if (!canFitByCount || !canFitByBytes) {
          this._stats.opfsL2WriteDrops += 1;
          return false;
        }
      }

      // Pass 1: evict oldest non-hot entries first.
      for (const [qKey, qTask] of this._opfsL2WriteQueue) {
        if (fits()) {
          return true;
        }
        if (qTask && qTask.isHot) {
          continue;
        }
        this._opfsL2WriteQueue.delete(qKey);
        if (qTask && qTask.bytes instanceof Uint8Array) {
          this._opfsL2QueuedBytes = Math.max(0, this._opfsL2QueuedBytes - qTask.bytes.byteLength);
        }
        this._stats.opfsL2WriteDrops += 1;
      }

      // Pass 2 (incoming is hot): evict oldest hot entries if still over cap.
      if (incomingIsHot) {
        while (!fits() && this._opfsL2WriteQueue.size > 0) {
          const oldestEntry = this._opfsL2WriteQueue.entries().next().value;
          if (!oldestEntry) break;
          const [oldestKey, oldestTask] = oldestEntry;
          this._opfsL2WriteQueue.delete(oldestKey);
          if (oldestTask && oldestTask.bytes instanceof Uint8Array) {
            this._opfsL2QueuedBytes = Math.max(
              0,
              this._opfsL2QueuedBytes - oldestTask.bytes.byteLength,
            );
          }
          this._stats.opfsL2WriteDrops += 1;
        }
      }

      if (!fits()) {
        this._stats.opfsL2WriteDrops += 1;
        return false;
      }
      return true;
    }

    pumpWriteQueue(options = {}) {
      if (this._destroyed) {
        this._clearWriteQueue();
        return;
      }
      const force = Boolean((options && options.force) || this._opfsL2WriteWaiters.length > 0);
      // Strict read-priority gating: never start new background OPFS L2 writes while live
      // HTTPFS / demand reads are active (or during the post-read idle debounce window).
      // Queue overflow is handled cleanly via drop/coalesce in maybeWriteThrough() so NTFS
      // writes never contend with active boot or world streaming.
      const readBusy = !force && this.isReadBusy();
      if (force) {
        this._cancelIdleDebounce();
        this._cancelBusyPumpYield();
      } else if (readBusy) {
        this._cancelIdleDebounce();
        this._cancelBusyPumpYield();
        return;
      } else if (this._idleDebouncePending) {
        return;
      }
      const effectiveConcurrency = this.maxOpfsL2WriteConcurrency;
      if (effectiveConcurrency <= 0) {
        return;
      }
      let startedInCall = 0;
      const maxStartsThisCall = effectiveConcurrency;
      while (
        startedInCall < maxStartsThisCall &&
        this._activeOpfsL2Writes.size < effectiveConcurrency &&
        this._opfsL2WriteQueue.size > 0
      ) {
        const nextEntry = this._opfsL2WriteQueue.entries().next().value;
        if (!nextEntry) break;
        const [writeKey, task] = nextEntry;
        this._opfsL2WriteQueue.delete(writeKey);
        if (task && task.bytes instanceof Uint8Array) {
          this._opfsL2QueuedBytes = Math.max(0, this._opfsL2QueuedBytes - task.bytes.byteLength);
        }
        if (this._inFlightOpfsL2WriteKeys.has(writeKey)) {
          continue;
        }
        if (this._isRedundantOrCoveredQueuedTask(task)) {
          this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
          continue;
        }
        this._inFlightOpfsL2WriteKeys.add(writeKey);
        if (task && task.bytes instanceof Uint8Array) {
          this._inFlightOpfsL2WritePayloads.set(writeKey, task.bytes);
        }
        startedInCall += 1;

        const writePromise = (async () => {
          try {
            await this.writeTask(task);
          } catch {
            this._stats.opfsL2WriteErrors += 1;
          }
        })();

        this._activeOpfsL2Writes.add(writePromise);
        writePromise.finally(() => {
          this._inFlightOpfsL2WriteKeys.delete(writeKey);
          this._inFlightOpfsL2WritePayloads.delete(writeKey);
          this._activeOpfsL2Writes.delete(writePromise);
          const shouldForce = force || this._opfsL2WriteWaiters.length > 0;
          if (this._opfsL2WriteQueue.size > 0) {
            if (!shouldForce && (this.isReadBusy() || this._idleDebouncePending)) {
              if (this.isReadBusy()) {
                this._cancelIdleDebounce();
                this._cancelBusyPumpYield();
              }
            } else {
              this.pumpWriteQueue({ force: shouldForce });
            }
          }
          if (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0) {
            const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
            for (let i = 0; i < waiters.length; i += 1) {
              waiters[i]();
            }
          }
        });
      }
      if (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0) {
        const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
        for (let i = 0; i < waiters.length; i += 1) {
          waiters[i]();
        }
      }
    }

    maybeWriteThrough(url, offset, unitLength, bytes, overrideFp = null) {
      if (this._destroyed) {
        return false;
      }
      const backend = this.getBackend();
      if (
        !backend ||
        isDetachedUint8Array(bytes) ||
        bytes.byteLength === 0 ||
        !isValidOffsetLength(offset, unitLength) ||
        bytes.byteLength > unitLength
      ) {
        return false;
      }
      if (this._shouldBypassSmallLoopbackEntry(url, unitLength)) {
        this._stats.opfsL2LoopbackBypasses = (this._stats.opfsL2LoopbackBypasses || 0) + 1;
        return false;
      }
      if (this._quotaBudgetExhausted) {
        this._stats.opfsL2WriteDrops += 1;
        return false;
      }
      const normPath = this._normalizePathCached(url);
      if (!normPath || !isHotNormalizedOpfsL2Path(normPath, this.opfsL2Allowlist, url)) {
        return false;
      }
      const fp =
        overrideFp !== null && overrideFp !== undefined
          ? buildFileFingerprint(overrideFp)
          : this._getFileFingerprint(url);
      if (!fp) {
        return false;
      }
      const pathKey = normPath.toLowerCase();
      const writeKey = `${pathKey}::${offset}::${unitLength}::${fp}`;
      if (this._inFlightOpfsL2WriteKeys.has(writeKey)) {
        this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
        return false;
      }
      const existingTask = this._opfsL2WriteQueue.get(writeKey);
      if (
        existingTask &&
        existingTask.bytes instanceof Uint8Array &&
        existingTask.bytes.byteLength === bytes.byteLength
      ) {
        this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
        return false;
      }

      const coveringSlabSize = this._getCoveringSlabSize();
      const isSubSlabChunk =
        coveringSlabSize > unitLength &&
        unitLength > 0 &&
        (offset % coveringSlabSize) + unitLength <= coveringSlabSize;
      let slabStart = 0;
      if (isSubSlabChunk) {
        slabStart = Math.floor(offset / coveringSlabSize) * coveringSlabSize;
        const slabWriteKey = `${pathKey}::${slabStart}::${coveringSlabSize}::${fp}`;
        if (
          this._opfsL2WriteQueue.has(slabWriteKey) ||
          this._inFlightOpfsL2WriteKeys.has(slabWriteKey)
        ) {
          this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
          return false;
        }
      }

      if (backend.kind === 'opfsDir') {
        const pathToken = this._getPathTokenCached(pathKey);
        const fileName = `r_${offset}_${unitLength}_${pathToken}_fp_${fp}.bin`;
        const tracked = this._opfsL2Entries.get(fileName);
        const dirIndexed =
          this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === backend.store;
        if (dirIndexed && this._opfsDirKnownFiles.has(fileName)) {
          if (!tracked || tracked.byteLength === bytes.byteLength) {
            this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
            return false;
          }
        } else if (!dirIndexed && tracked && tracked.byteLength === bytes.byteLength) {
          this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
          return false;
        }
        if (isSubSlabChunk) {
          const slabFileName = `r_${slabStart}_${coveringSlabSize}_${pathToken}_fp_${fp}.bin`;
          if (
            (dirIndexed && this._opfsDirKnownFiles.has(slabFileName)) ||
            this._opfsL2Entries.has(slabFileName)
          ) {
            this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
            return false;
          }
        }
      }

      if (
        this.maxPendingOpfsL2WriteBytes > 0 &&
        bytes.byteLength > this.maxPendingOpfsL2WriteBytes
      ) {
        this._stats.opfsL2WriteDrops += 1;
        return false;
      }

      // Reverse coalescing: when enqueueing a covering 2 MiB slab write, drop any smaller pending
      // chunk writes for the same (pathKey, fp) that fall completely inside [offset, offset + unitLength].
      if (coveringSlabSize > 0 && unitLength >= coveringSlabSize && this._opfsL2WriteQueue.size > 0) {
        const slabEnd = offset + unitLength;
        for (const [qKey, qTask] of this._opfsL2WriteQueue) {
          if (
            qTask &&
            qTask.unitLength < unitLength &&
            qTask.fileFingerprint === fp &&
            (qTask.pathKey || (qTask.normalizedPath && qTask.normalizedPath.toLowerCase())) === pathKey &&
            qTask.offset >= offset &&
            qTask.offset + qTask.unitLength <= slabEnd
          ) {
            this._opfsL2WriteQueue.delete(qKey);
            if (qTask.bytes instanceof Uint8Array) {
              this._opfsL2QueuedBytes = Math.max(0, this._opfsL2QueuedBytes - qTask.bytes.byteLength);
            }
            this._stats.opfsL2WriteCoalescedSkips = (this._stats.opfsL2WriteCoalescedSkips || 0) + 1;
          }
        }
      }

      const incomingIsHot = isHotNormalizedOpfsL2Path(normPath, DEFAULT_HOT_OPFS_RPF_ALLOWLIST);
      if (existingTask) {
        this._opfsL2WriteQueue.delete(writeKey);
        if (existingTask.bytes instanceof Uint8Array) {
          this._opfsL2QueuedBytes = Math.max(
            0,
            this._opfsL2QueuedBytes - existingTask.bytes.byteLength,
          );
        }
      }
      if (!this._evictQueuedWritesForCapacity(bytes.byteLength, incomingIsHot)) {
        return false;
      }
      // `bytes` is an immutable owned Uint8Array stored in RAM LRU; avoid a redundant 2 MiB slice copy,
      // EXCEPT when backed by SharedArrayBuffer where concurrent Wasm64 writes could tear queued data.
      const queuedBytes =
        typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer
          ? bytes.slice()
          : bytes;
      this._opfsL2WriteQueue.set(writeKey, {
        pathKey,
        normalizedPath: normPath,
        offset,
        unitLength,
        bytes: queuedBytes,
        fileFingerprint: fp,
        isHot: incomingIsHot,
      });
      this._opfsL2QueuedBytes += queuedBytes.byteLength;
      this.pumpWriteQueue();
      return true;
    }

    async flushWrites() {
      this._cancelIdleDebounce();
      while (
        !this._destroyed &&
        (this._activeOpfsL2Writes.size > 0 || this._opfsL2WriteQueue.size > 0)
      ) {
        this.pumpWriteQueue({ force: true });
        await new Promise((resolve) => {
          if (
            this._destroyed ||
            (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0)
          ) {
            resolve();
            return;
          }
          this._opfsL2WriteWaiters.push(resolve);
        });
      }
      if (this._destroyed) {
        return;
      }
      const backend = this.getBackend();
      if (backend && backend.store) {
        if (typeof backend.store.flushBackgroundWrites === 'function') {
          await backend.store.flushBackgroundWrites();
        } else if (typeof backend.store.flushWrites === 'function') {
          await backend.store.flushWrites();
        } else if (typeof backend.store.flush === 'function') {
          await backend.store.flush();
        }
      }
    }

    flushPendingWrites() {
      return this.flushWrites();
    }

    clear() {
      this._lifecycleGen += 1;
      this._clearWriteQueue();
      // Preserve _inFlightOpfsL2WriteKeys so active SyncAccessHandle writes cannot be collided
      // with if a concurrent write for the same key arrives immediately after clear().
      this._inFlightOpfsL2WritePayloads.clear();
      this._opfsL2Entries.clear();
      this._opfsL2TotalBytes = 0;
      this._opfsL2ValidatedFingerprints.clear();
      this._normPathCache.clear();
      this._pathTokenCache.clear();
      this._resetDirIndex();
    }

    close() {
      this.clear();
      this._activeReadCount = 0;
      this._quotaRefreshInFlight = null;
      this._writesSinceQuotaRefresh = 0;
      if (this._opfsL2WriteWaiters.length > 0) {
        const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
        for (let i = 0; i < waiters.length; i += 1) {
          waiters[i]();
        }
      }
    }

    destroy() {
      this._destroyed = true;
      this.close();
      this._lastQuotaBudget = null;
      this.opfsL2 = null;
      this.opfsCache = null;
      this.opfsDir = null;
    }

    getStats() {
      return {
        opfsL2Hits: this._stats.opfsL2Hits,
        opfsL2Misses: this._stats.opfsL2Misses,
        opfsL2Writes: this._stats.opfsL2Writes,
        opfsL2WriteErrors: this._stats.opfsL2WriteErrors,
        opfsL2WriteDrops: this._stats.opfsL2WriteDrops,
        opfsL2ProactiveEvictions: this._stats.opfsL2ProactiveEvictions,
        opfsL2Invalidations: this._stats.opfsL2Invalidations,
        opfsL2NegFilterHits: this._stats.opfsL2NegFilterHits || 0,
        opfsL2WritePacedYields: this._stats.opfsL2WritePacedYields || 0,
        opfsL2WriteCoalescedSkips: this._stats.opfsL2WriteCoalescedSkips || 0,
        opfsL2WriteIdleDefers: this._stats.opfsL2WriteIdleDefers || 0,
        opfsL2LoopbackBypasses: this._stats.opfsL2LoopbackBypasses || 0,
        opfsL2QueuedBytes: this._opfsL2QueuedBytes,
        opfsL2TotalBytes: this._opfsL2TotalBytes,
        opfsL2MaxBytes: this.opfsL2MaxBytes,
        opfsL2TrackedEntries: this._opfsL2Entries.size,
        opfsL2QuotaPressure: this._lastQuotaBudget ? this._lastQuotaBudget.pressure : 'unknown',
      };
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_HOT_OPFS_RPF_ALLOWLIST,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITES,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES,
    DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY,
    DEFAULT_OPFS_L2_BUSY_WRITE_YIELD_MS,
    DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS,
    DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES,
    DEFAULT_OPFS_L2_MAX_BYTES,
    DEFAULT_OPFS_L2_FALLBACK_MAX_BYTES,
    DEFAULT_OPFS_L2_QUOTA_RATIO,
    MAX_OPFS_L2_TRACKED_ENTRIES,
    OPFS_L2_CHUNK_READ_CONCURRENCY,
    MAX_FILE_FINGERPRINTS,
    isLoopbackHostname,
    isQuotaExceededError,
    isNotFoundError,
    isOpfsLockError,
    isValidOffsetLength,
    isOpfsL2RangeFileName,
    utf8ToHex,
    fnv1a128Hex,
    buildFileFingerprint,
    parseSizeFromFingerprint,
    normalizeOpfsL2Path,
    isHotOpfsL2Path,
    isWorldStreamingOpfsL2Path,
    computeOpfsL2BudgetFromQuota,
    opfsL2PathToken,
    opfsL2RangeFilePrefix,
    opfsL2RangeFileName,
    parseOpfsL2RangeFileMeta,
    extractInvalidatedCount,
    detectOpfsL2Backend,
    supportsOpfsDirIndex,
    IoOpfsStore,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IoOpfsStore = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6IoOpfsStore = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
