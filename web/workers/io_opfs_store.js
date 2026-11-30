'use strict';

// Persistent OPFS L2 warm-cache storage, deterministic file fingerprinting, key/metadata
// validation, O(1) directory indexing, bounded write-through queue, and corruption-resilient
// fallback helpers extracted from web/workers/io_worker.js.
// Dual classic Web Worker (globalThis.PlayGta6IoOpfsStore) + Node CommonJS (module.exports).
(function initPlayGta6IoOpfsStore(globalScope) {
  const utf8Encoder = new TextEncoder();

  const DEFAULT_HOT_OPFS_RPF_ALLOWLIST = Object.freeze(['shaders.rpf', 'core_bvh4.rpf']);
  const DEFAULT_HOT_ALLOWLIST_BASES = new Set(['shaders.rpf', 'core_bvh4.rpf']);
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITES = 64;
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES = 32 * 1024 * 1024; // 32 MiB byte cap on queued OPFS L2 write-through payloads
  const DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY = 4;
  const DEFAULT_OPFS_L2_MAX_BYTES = 512 * 1024 * 1024; // 512 MiB bounded OPFS L2 cap
  const MAX_OPFS_L2_TRACKED_ENTRIES = 16384;
  const OPFS_L2_CHUNK_READ_CONCURRENCY = 4;
  const MAX_FILE_FINGERPRINTS = 4096;
  const MAX_OPFS_PATH_CACHE_ENTRIES = 2048;
  const MAX_OPFS_FILE_HANDLE_CACHE = 512;

  const HEX_LUT = new Array(256);
  for (let i = 0; i < 256; i += 1) {
    HEX_LUT[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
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
          err.code === 22 ||
          err.code === 1014 ||
          /quota/i.test(String(err.message || ''))),
    );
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
    return {
      offset: Number(match[1]),
      unitLength: Number(match[2]),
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
      this.opfsL2MaxBytes =
        Number.isFinite(rawMaxBytes) && rawMaxBytes >= 0
          ? Math.floor(rawMaxBytes)
          : DEFAULT_OPFS_L2_MAX_BYTES;

      this._stats =
        opts.stats && typeof opts.stats === 'object' ? opts.stats : createDefaultOpfsStats();
      this._hitBuffers = opts.hitBuffers instanceof WeakSet ? opts.hitBuffers : new WeakSet();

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
      this._getDefaultUnitBytes =
        typeof opts.getDefaultUnitBytes === 'function'
          ? opts.getDefaultUnitBytes
          : () =>
              Number.isInteger(opts.defaultUnitBytes) && opts.defaultUnitBytes > 0
                ? opts.defaultUnitBytes
                : 64 * 1024;
      this._getQuotaScaleBytes =
        typeof opts.getQuotaScaleBytes === 'function'
          ? opts.getQuotaScaleBytes
          : () =>
              Number.isFinite(opts.quotaScaleBytes) && opts.quotaScaleBytes > 0
                ? Math.floor(opts.quotaScaleBytes)
                : 0;

      this._opfsL2WriteQueue = new Map(); // writeKey -> { normalizedPath, offset, unitLength, bytes, fileFingerprint }
      this._opfsL2QueuedBytes = 0;
      this._activeOpfsL2Writes = new Set(); // Set<Promise>
      this._inFlightOpfsL2WriteKeys = new Set(); // Set<writeKey> preventing concurrent SyncAccessHandle lock collisions
      this._inFlightOpfsL2WritePayloads = new Map(); // writeKey -> Uint8Array (serves hot RAM-evicted reads before disk flush)
      this._opfsL2WriteWaiters = [];
      this._opfsL2Entries = new Map(); // fileName -> { normalizedPath, offset, unitLength, byteLength }
      this._opfsL2TotalBytes = 0;
      this._opfsL2ValidatedFingerprints = new Map(); // normalizedPath.toLowerCase() -> last validated fp
      this._opfsDirKnownFiles = null; // lazily-populated Set<string> of filenames in current opfsDir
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

    isHitBuffer(buf) {
      return Boolean(buf && this._hitBuffers.has(buf));
    }

    getValidatedFingerprint(pathKey) {
      return this._opfsL2ValidatedFingerprints.get(pathKey);
    }

    markValidatedFingerprint(pathKey, fp) {
      this._opfsL2ValidatedFingerprints.set(pathKey, fp);
    }

    _clearWriteQueue() {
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
      this._opfsL2Entries.set(fileName, meta);
      const nextLen = meta && Number.isFinite(meta.byteLength) && meta.byteLength > 0 ? meta.byteLength : 0;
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
      this._opfsDirPathFingerprints.clear();
      this._opfsDirPathFpCounts.clear();
      this._opfsDirIndexPromise = null;
      this._opfsDirIndexedStore = null;
      this._fileHandleCache.clear();
      this._fileHandleCacheStore = null;
      this._inFlightFingerprintProbes.clear();
      this._opfsL2CheckedFingerprints.clear();
      this._opfsL2TotalBytes = 0;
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
      const backend = this.getBackend();
      if (!backend || backend.kind !== 'opfsDir' || !this.supportsDirIndex(backend.store)) {
        return Promise.resolve(null);
      }
      return this.ensureDirIndex(backend.store);
    }

    setOpfsL2(store) {
      const next = store || null;
      if (next !== this.opfsL2) {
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
        this._clearWriteQueue();
        this._opfsL2ValidatedFingerprints.clear();
        this._resetDirIndex();
      }
      this.opfsCache = next;
    }

    setOpfsDir(opfsDir) {
      const next = opfsDir || null;
      if (next !== this.opfsDir) {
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
          // Seed tracked OPFS L2 byte accounting from parsed `r_<off>_<unitLength>_...` filenames
          // without touching `handle.getFile()` on warm boot.
          let indexedBytes = 0;
          for (const fileName of known) {
            const existing = this._opfsL2Entries.get(fileName);
            if (existing && Number.isFinite(existing.byteLength) && existing.byteLength > 0) {
              indexedBytes += existing.byteLength;
            } else {
              const parsed = parseOpfsL2RangeFileMeta(fileName);
              if (parsed && Number.isFinite(parsed.unitLength) && parsed.unitLength > 0) {
                indexedBytes += parsed.unitLength;
              }
            }
          }
          this._opfsL2TotalBytes = indexedBytes;
          this._opfsDirKnownFiles = known;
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
        if (typeof name !== 'string' || !name.endsWith('.bin')) {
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
            this._opfsL2CheckedFingerprints.set(normalizedPath.toLowerCase(), expectedFp);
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
      let freedBytes = 0;
      const evicted = new Set();
      if (excludeFileName) {
        evicted.add(excludeFileName);
      }
      const fallbackUnitBytes = this._getDefaultUnitBytes() || 64 * 1024;
      for (const [fileName, meta] of this._opfsL2Entries) {
        if (freedBytes >= targetBytes) break;
        if (evicted.has(fileName)) continue;
        this._untrackEntry(fileName);
        evicted.add(fileName);
        await this.deleteDirEntry(store, fileName);
        freedBytes +=
          meta && Number.isFinite(meta.byteLength) && meta.byteLength > 0
            ? meta.byteLength
            : fallbackUnitBytes;
      }
      if (freedBytes < targetBytes) {
        const knownFiles = this.supportsDirIndex(store) ? await this.ensureDirIndex(store) : null;
        const dirNames =
          knownFiles !== null ? Array.from(knownFiles) : await this.listDirEntryNames(store);
        for (let i = 0; i < dirNames.length && freedBytes < targetBytes; i += 1) {
          const name = dirNames[i];
          if (evicted.has(name) || !/^r_\d+_\d+_.*\.bin$/.test(name)) continue;
          evicted.add(name);
          const wasTracked = this._untrackEntry(name);
          await this.deleteDirEntry(store, name);
          const parsed = parseOpfsL2RangeFileMeta(name);
          const estBytes =
            parsed && Number.isFinite(parsed.unitLength) && parsed.unitLength > 0
              ? parsed.unitLength
              : fallbackUnitBytes;
          if (!wasTracked) {
            this._opfsL2TotalBytes = Math.max(0, this._opfsL2TotalBytes - estBytes);
          }
          freedBytes += estBytes;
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
      if (typeof store.getFileHandle === 'function') {
        const handle = await store.getFileHandle(fileName, { create: true });
        if (typeof handle.createSyncAccessHandle === 'function') {
          try {
            const syncHandle = await handle.createSyncAccessHandle();
            try {
              if (typeof syncHandle.truncate === 'function') {
                syncHandle.truncate(0);
              }
              const written = syncHandle.write(bytes, { at: 0 });
              if (typeof written === 'number' && written < bytes.byteLength) {
                let pos = written;
                while (pos < bytes.byteLength) {
                  const step = syncHandle.write(bytes.subarray(pos), { at: pos });
                  if (typeof step !== 'number' || step <= 0) {
                    throw new Error(`Short OPFS sync write (${pos}/${bytes.byteLength})`);
                  }
                  pos += step;
                }
              }
              if (typeof syncHandle.flush === 'function') {
                syncHandle.flush();
              }
            } finally {
              if (typeof syncHandle.close === 'function') {
                syncHandle.close();
              }
            }
            this._setCachedFileHandle(store, fileName, handle);
            if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === store) {
              this._recordDirFileName(fileName);
            }
            return true;
          } catch (err) {
            this._evictCachedFileHandle(store, fileName);
            if (isQuotaExceededError(err) || typeof handle.createWritable !== 'function') {
              throw err;
            }
            // Fall back cleanly to async FileSystemWritableFileStream when SyncAccessHandle fails or is locked.
          }
        }
        if (typeof handle.createWritable === 'function') {
          const writable = await handle.createWritable();
          try {
            await writable.write(bytes);
            await writable.close();
          } catch (err) {
            this._evictCachedFileHandle(store, fileName);
            if (typeof writable.abort === 'function') {
              try {
                await writable.abort();
              } catch {
                // Ignore abort failures during cleanup.
              }
            }
            throw err;
          }
          this._setCachedFileHandle(store, fileName, handle);
          if (this._opfsDirKnownFiles !== null && this._opfsDirIndexedStore === store) {
            this._recordDirFileName(fileName);
          }
          return true;
        }
        return false;
      }
      if (typeof store.set === 'function') {
        await store.set(fileName, bytes.slice());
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
      const backend = this.getBackend();
      if (!backend) {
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
        if (backend.kind === 'opfsDir' && this.supportsDirIndex(backend.store)) {
          await this.ensureDirIndex(backend.store);
          const cachedFps = this._opfsDirPathFingerprints.get(this._getPathTokenCached(pathKey));
          if (cachedFps && cachedFps.size > 0) {
            fp = await this.probeFingerprint(url, normPath);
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
          const pathToken = this._getPathTokenCached(pathKey);
          const prefix = `r_${offset}_${unitLength}_${pathToken}`;
          const fileName = fp ? `${prefix}_fp_${fp}.bin` : `${prefix}.bin`;
          if (typeof backend.store.getFileHandle === 'function') {
            const knownFiles = this.supportsDirIndex(backend.store)
              ? await this.ensureDirIndex(backend.store)
              : null;
            if (knownFiles !== null && !knownFiles.has(fileName)) {
              this._evictCachedFileHandle(backend.store, fileName);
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
              this._stats.opfsL2Misses += 1;
              return null;
            }
            const readFromHandle = async (h) => {
              let outBytes = null;
              // Prefer FileSystemSyncAccessHandle in DedicatedWorker contexts before getFile()
              // to avoid Blob/File allocation and IPC overhead on warm 2 MiB slab reads.
              if (typeof h.createSyncAccessHandle === 'function') {
                try {
                  const syncHandle = await h.createSyncAccessHandle();
                  try {
                    const sz = typeof syncHandle.getSize === 'function' ? syncHandle.getSize() : 0;
                    if (sz > 0) {
                      const out = new Uint8Array(sz);
                      const readLen = syncHandle.read(out, { at: 0 });
                      outBytes = readLen === sz ? out : out.slice(0, Math.max(0, readLen));
                    }
                  } finally {
                    if (typeof syncHandle.close === 'function') {
                      syncHandle.close();
                    }
                  }
                } catch {
                  // Fall back to handle.getFile() when SyncAccessHandle is locked or unsupported.
                }
              }
              if (outBytes === null && typeof h.getFile === 'function') {
                const file = await h.getFile();
                const buf = await file.arrayBuffer();
                outBytes = new Uint8Array(buf);
              }
              return outBytes;
            };
            let handle = this._getCachedFileHandle(backend.store, fileName);
            const usedCachedHandle = handle !== null;
            if (usedCachedHandle) {
              try {
                rawBytes = await readFromHandle(handle);
              } catch {
                rawBytes = null;
              }
              if (rawBytes === null || rawBytes.byteLength === 0) {
                this._evictCachedFileHandle(backend.store, fileName);
                handle = null;
                rawBytes = null;
              }
            }
            if (handle === null) {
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
              rawBytes = await readFromHandle(handle);
              if (rawBytes instanceof Uint8Array && rawBytes.byteLength > 0) {
                this._setCachedFileHandle(backend.store, fileName, handle);
              }
            }
            if (knownFiles !== null) {
              this._recordDirFileName(fileName);
            }
            if (this._opfsL2Entries.has(fileName)) {
              const meta = this._opfsL2Entries.get(fileName);
              this._opfsL2Entries.delete(fileName);
              this._opfsL2Entries.set(fileName, meta);
            } else if (rawBytes instanceof Uint8Array) {
              this._trackEntry(fileName, {
                normalizedPath: normPath,
                offset,
                unitLength,
                byteLength: rawBytes.byteLength,
              });
            }
          } else if (typeof backend.store.get === 'function') {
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
        knownSize !== null
          ? knownSize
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
      this._opfsL2ValidatedFingerprints.set(pathKey, fp);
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
      const backend = this.getBackend();
      if (!backend) {
        return false;
      }
      const { normalizedPath, offset, unitLength, bytes, fileFingerprint } = task;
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
          const enforceProactiveDiskBudget = async () => {
            if (this.opfsL2MaxBytes > 0 && this._opfsL2TotalBytes > this.opfsL2MaxBytes) {
              const excess = this._opfsL2TotalBytes - this.opfsL2MaxBytes;
              const freed = await this.evictDirForQuotaSerialized(backend.store, fileName, excess);
              if (freed > 0) {
                this._stats.opfsL2ProactiveEvictions += 1;
              }
            }
          };
          try {
            const wrote = await this.writeDirOnce(backend.store, fileName, bytes);
            if (wrote) {
              this._trackEntry(fileName, {
                normalizedPath,
                offset,
                unitLength,
                byteLength: bytes.byteLength,
              });
              this._stats.opfsL2Writes += 1;
              await enforceProactiveDiskBudget();
              return true;
            }
            this._stats.opfsL2WriteErrors += 1;
            return false;
          } catch (err) {
            this._untrackEntry(fileName);
            await this.deleteDirEntry(backend.store, fileName);
            if (!isQuotaExceededError(err)) {
              this._stats.opfsL2WriteErrors += 1;
              return false;
            }
            const scaleBytes = this._getQuotaScaleBytes();
            const targetBytes = Math.max(
              bytes.byteLength,
              Math.ceil(Math.max(scaleBytes || bytes.byteLength, 1) * 0.25),
            );
            await this.evictDirForQuotaSerialized(backend.store, fileName, targetBytes);
            try {
              const retryWrote = await this.writeDirOnce(backend.store, fileName, bytes);
              if (retryWrote) {
                this._trackEntry(fileName, {
                  normalizedPath,
                  offset,
                  unitLength,
                  byteLength: bytes.byteLength,
                });
                this._stats.opfsL2Writes += 1;
                await enforceProactiveDiskBudget();
                return true;
              }
              this._stats.opfsL2WriteErrors += 1;
              return false;
            } catch {
              this._untrackEntry(fileName);
              await this.deleteDirEntry(backend.store, fileName);
              this._stats.opfsL2WriteErrors += 1;
              return false;
            }
          }
        }
      } catch {
        this._stats.opfsL2WriteErrors += 1;
        return false;
      }
      return false;
    }

    pumpWriteQueue(options = {}) {
      const force = Boolean(options && options.force);
      // Read-priority gating: defer background OPFS L2 write-through while demand slab fetches
      // are active, EXCEPT once the pending write queue reaches half capacity (sustained boot
      // streaming) where trickling 1 concurrent write prevents queue-drop starvation.
      const queuePressureThreshold = Math.max(4, Math.floor(this.maxPendingOpfsL2Writes / 2));
      const effectiveConcurrency =
        !force && this._isDemandReadActive()
          ? this._opfsL2WriteQueue.size >= queuePressureThreshold
            ? 1
            : 0
          : this.maxOpfsL2WriteConcurrency;
      if (effectiveConcurrency <= 0) {
        return;
      }
      while (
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
        this._inFlightOpfsL2WriteKeys.add(writeKey);
        if (task && task.bytes instanceof Uint8Array) {
          this._inFlightOpfsL2WritePayloads.set(writeKey, task.bytes);
        }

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
          this.pumpWriteQueue({ force });
          if (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0) {
            const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
            for (let i = 0; i < waiters.length; i += 1) {
              waiters[i]();
            }
          }
        });
      }
    }

    maybeWriteThrough(url, offset, unitLength, bytes, overrideFp = null) {
      const backend = this.getBackend();
      if (!backend || !(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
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
        return false;
      }
      if (
        backend.kind === 'opfsDir' &&
        this._opfsDirKnownFiles !== null &&
        this._opfsDirIndexedStore === backend.store
      ) {
        const pathToken = this._getPathTokenCached(pathKey);
        const fileName = `r_${offset}_${unitLength}_${pathToken}_fp_${fp}.bin`;
        if (this._opfsDirKnownFiles.has(fileName)) {
          return false;
        }
      }
      if (
        this.maxPendingOpfsL2WriteBytes > 0 &&
        bytes.byteLength > this.maxPendingOpfsL2WriteBytes
      ) {
        this._stats.opfsL2WriteDrops += 1;
        return false;
      }
      const existingTask = this._opfsL2WriteQueue.get(writeKey);
      if (existingTask) {
        this._opfsL2WriteQueue.delete(writeKey);
        if (existingTask.bytes instanceof Uint8Array) {
          this._opfsL2QueuedBytes = Math.max(
            0,
            this._opfsL2QueuedBytes - existingTask.bytes.byteLength,
          );
        }
      } else {
        while (
          this._opfsL2WriteQueue.size >= this.maxPendingOpfsL2Writes ||
          (this.maxPendingOpfsL2WriteBytes > 0 &&
            this._opfsL2QueuedBytes + bytes.byteLength > this.maxPendingOpfsL2WriteBytes &&
            this._opfsL2WriteQueue.size > 0)
        ) {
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
      // `bytes` is an immutable owned Uint8Array stored in RAM LRU; avoid a redundant 2 MiB slice copy.
      this._opfsL2WriteQueue.set(writeKey, {
        normalizedPath: normPath,
        offset,
        unitLength,
        bytes,
        fileFingerprint: fp,
      });
      this._opfsL2QueuedBytes += bytes.byteLength;
      this.pumpWriteQueue();
      return true;
    }

    async flushWrites() {
      while (this._activeOpfsL2Writes.size > 0 || this._opfsL2WriteQueue.size > 0) {
        this.pumpWriteQueue({ force: true });
        await new Promise((resolve) => {
          if (this._activeOpfsL2Writes.size === 0 && this._opfsL2WriteQueue.size === 0) {
            resolve();
            return;
          }
          this._opfsL2WriteWaiters.push(resolve);
        });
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

    clear() {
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
      if (this._opfsL2WriteWaiters.length > 0) {
        const waiters = this._opfsL2WriteWaiters.splice(0, this._opfsL2WriteWaiters.length);
        for (let i = 0; i < waiters.length; i += 1) {
          waiters[i]();
        }
      }
    }

    destroy() {
      this.close();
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
        opfsL2QueuedBytes: this._opfsL2QueuedBytes,
        opfsL2TotalBytes: this._opfsL2TotalBytes,
        opfsL2TrackedEntries: this._opfsL2Entries.size,
      };
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_HOT_OPFS_RPF_ALLOWLIST,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITES,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES,
    DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY,
    DEFAULT_OPFS_L2_MAX_BYTES,
    MAX_OPFS_L2_TRACKED_ENTRIES,
    OPFS_L2_CHUNK_READ_CONCURRENCY,
    MAX_FILE_FINGERPRINTS,
    isQuotaExceededError,
    isNotFoundError,
    utf8ToHex,
    fnv1a128Hex,
    buildFileFingerprint,
    parseSizeFromFingerprint,
    normalizeOpfsL2Path,
    isHotOpfsL2Path,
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
