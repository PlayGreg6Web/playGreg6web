'use strict';

// Bounded LRU chunk + scan-resistant 2-segment SLRU slab cache, range-coalescing planner,
// Content-Range parsing, slab tuning profiles, and transferable byte-slice bookkeeping
// extracted from web/workers/io_worker.js.
// Dual classic Web Worker (globalThis.PlayGta6IoRangeCache) + Node CommonJS (module.exports).
(function initPlayGta6IoRangeCache(globalScope) {
  const RPF_URI_PREFIX = 'rpf://';

  const FALLBACK_IO_PRIORITY = Object.freeze({
    CRITICAL: 0,
    HIGH: 1,
    NORMAL: 2,
    PREFETCH: 3,
  });

  const FALLBACK_IO_PERF_PROFILES = Object.freeze({
    low: Object.freeze({
      name: 'low',
      ioSlabCacheBytes: 64 * 1024 * 1024,
      ioMaxConcurrentLanes: 4,
    }),
    balanced: Object.freeze({
      name: 'balanced',
      ioSlabCacheBytes: 128 * 1024 * 1024,
      ioMaxConcurrentLanes: 6,
    }),
    high: Object.freeze({
      name: 'high',
      ioSlabCacheBytes: 192 * 1024 * 1024,
      ioMaxConcurrentLanes: 8,
    }),
  });

  function loadScriptIsolated(url) {
    if (typeof XMLHttpRequest !== 'function') {
      return false;
    }
    try {
      const xhr = new XMLHttpRequest();
      xhr.open('GET', url, false);
      xhr.send(null);
      if (xhr.status >= 200 && xhr.status < 300 && typeof xhr.responseText === 'string') {
        const exec = new Function(xhr.responseText);
        exec();
        return true;
      }
    } catch {
      // Optional sibling unavailable in isolated worker mock.
    }
    return false;
  }

  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (globalScope && globalScope[globalKey]) {
      return globalScope[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
      } catch {
        loadScriptIsolated(relPath);
      }
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
      if (globalScope && globalScope[globalKey]) {
        return globalScope[globalKey];
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch {
        // Optional sibling unavailable in Node context.
      }
    }
    return null;
  }

  function getOpfsStoreModule() {
    return (
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6IoOpfsStore) ||
      (globalScope && globalScope.PlayGta6IoOpfsStore) ||
      initialOpfsStoreMod
    );
  }

  function resolvePerfProfileModule(override) {
    return (
      override ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6PerfProfile) ||
      (globalScope && globalScope.PlayGta6PerfProfile) ||
      (typeof require === 'function'
        ? (() => {
            try {
              return require('./perf_profile.js');
            } catch {
              return null;
            }
          })()
        : null)
    );
  }

  const initialOpfsStoreMod = resolveSiblingModule('PlayGta6IoOpfsStore', './io_opfs_store.js');
  const defaultIoSchedulerMod = resolveSiblingModule('PlayGta6IoScheduler', './io_scheduler.js');
  const defaultAdaptiveSlabMod = resolveSiblingModule(
    'PlayGta6IoAdaptiveSlab',
    './io_adaptive_slab.js',
  );
  const initialRangeBatchMod = resolveSiblingModule(
    'PlayGta6IoRangeBatchClient',
    './io_range_batch_client.js',
  );
  function getRangeBatchModule() {
    return (
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6IoRangeBatchClient) ||
      (globalScope && globalScope.PlayGta6IoRangeBatchClient) ||
      initialRangeBatchMod
    );
  }
  const IO_PRIORITY =
    (defaultIoSchedulerMod && defaultIoSchedulerMod.IO_PRIORITY) || FALLBACK_IO_PRIORITY;

  const GAME_PACKAGE_EXT_RE = /\.(?:rpf|ttpf|dll|png|xvd|xvc|bin|pri|bk2|bik)$/i;
  const IMMUTABLE_HTTPFS_EXT_RE = /\.(?:rpf|pgim|dll|ttpf|pack|reflect\.json|bk2|bik)$/i;
  const VIDEO_STREAM_EXT_RE = /\.(?:bk2|bik)$/i;
  const RPF_ARCHIVE_URL_RE = /\.rpf(?:[?#]|$)/i;

  const DEFAULT_IMMUTABLE_CHUNK_SIZE = 64 * 1024; // 64 KiB aligned chunks
  const DEFAULT_IMMUTABLE_MAX_BYTES = 128 * 1024 * 1024; // 128 MiB RAM cap
  const DEFAULT_SLAB_SIZE = 2 * 1024 * 1024; // 2 MiB aligned read-ahead slabs
  const DEFAULT_SLAB_MAX_BYTES = 256 * 1024 * 1024; // 256 MiB bounded LRU cap (128 x 2 MiB slabs; low-ram stays 64 MiB)
  const LOW_RAM_SLAB_MAX_BYTES = 64 * 1024 * 1024; // 64 MiB cap preserved for low-ram profile
  const RPF_HEADER_PROTECT_BYTES = 4 * 1024 * 1024; // Protect first-4 MiB RPF header/TOC ranges in SLRU Protected tier
  const MAX_SLAB_SIZE = 16 * 1024 * 1024; // 16 MiB upper safety cap per slab
  const MAX_SLAB_CACHE_BYTES = 256 * 1024 * 1024; // 256 MiB upper safety cap for worker slab RAM
  const DEFAULT_SLAB_PREFETCH_AHEAD = 1; // Lightweight +1 sequential read-ahead slab (opt-out via prefetchAheadSlabs: 0)
  const DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE = 512 * 1024; // Enable default +1 sequential prefetch for production >=512 KiB aligned slabs
  const MAX_SLAB_PREFETCH_AHEAD = 8;
  // Default 8 concurrent slab fetches (P0.3/P2.1: feeds 16 SAB lanes + binary range batcher while prefetch is capped <= 1 under demand).
  const DEFAULT_MAX_CONCURRENT_SLAB_FETCHES = 8;
  const MAX_CONCURRENT_SLAB_FETCHES = 16;
  const DEFAULT_SEQUENTIAL_THRESHOLD_READS = 3;
  const MAX_STREAM_TRACKER_ENTRIES = 64;
  const DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES = 256 * 1024; // 256 KiB minimum adapted slab for random small reads
  const DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES = 512 * 1024; // 512 KiB intermediate adapted slab
  const DEFAULT_LOCALITY_RANDOM_DOWNGRADE_STREAK = 2; // 2 random seeks -> step down 2 MiB -> 512 KiB (3rd -> 256 KiB)
  const DEFAULT_LOCALITY_SEQ_UPGRADE_STREAK = 3; // 3 sequential reads -> recover back to full slabSize (2 MiB)
  const DEFAULT_LOCALITY_MAX_TRACKED_URLS = 256; // Bounded LRU cap for per-URL locality counters
  const LOCALITY_EWMA_SCALE = 1024; // Fixed-point [0..1024] EWMA of sequential locality (1024 = 100% sequential)
  const SLRU_MIN_SLABS = 4; // Enable 2-segment scan-resistant SLRU when budget fits >= 4 slabs
  const DEFAULT_NEGATIVE_CACHE_TTL_MS = 30 * 1000; // 30s bounded TTL for missing optional files
  const DEFAULT_NEGATIVE_CACHE_MAX_ENTRIES = 512;
  const DEFAULT_METADATA_MAX_ENTRIES = 4096;
  const MAX_FILE_FINGERPRINTS =
    (initialOpfsStoreMod && initialOpfsStoreMod.MAX_FILE_FINGERPRINTS) || 4096;
  const MAX_COALESCED_FETCH_BYTES = 4 * 1024 * 1024; // 4 MiB cap per single HTTP 206 fetch
  const DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES = 64 * 1024; // 64 KiB max gap merged between same-asset batch ranges
  const DEFAULT_BATCH_COALESCE_MAX_BYTES = 2 * 1024 * 1024; // 2 MiB default cap per coalesced batch span
  const OPFS_L2_CHUNK_READ_CONCURRENCY =
    (initialOpfsStoreMod && initialOpfsStoreMod.OPFS_L2_CHUNK_READ_CONCURRENCY) || 4;
  const FALLBACK_HOT_OPFS_RPF_ALLOWLIST =
    (initialOpfsStoreMod && initialOpfsStoreMod.DEFAULT_HOT_OPFS_RPF_ALLOWLIST) ||
    Object.freeze(['shaders.rpf', 'core_bvh4.rpf']);

  const SLAB_TUNING_PROFILES = Object.freeze({
    default: Object.freeze({
      slabSize: DEFAULT_SLAB_SIZE,
      slabMaxBytes: DEFAULT_SLAB_MAX_BYTES,
      prefetchAheadSlabs: DEFAULT_SLAB_PREFETCH_AHEAD,
      maxConcurrentSlabFetches: DEFAULT_MAX_CONCURRENT_SLAB_FETCHES,
      sequentialThresholdReads: DEFAULT_SEQUENTIAL_THRESHOLD_READS,
    }),
    'fast-boot': Object.freeze({
      slabSize: DEFAULT_SLAB_SIZE,
      slabMaxBytes: MAX_SLAB_CACHE_BYTES, // 256 MiB bounded RAM LRU cap for heavy .rpf asset-loading phases
      prefetchAheadSlabs: 1,
      maxConcurrentSlabFetches: DEFAULT_MAX_CONCURRENT_SLAB_FETCHES,
      sequentialThresholdReads: 2,
    }),
    video4k: Object.freeze({
      slabSize: 4 * 1024 * 1024, // 4 MiB slabs for smooth 4K Bink2 sequential reads
      slabMaxBytes: 192 * 1024 * 1024, // 192 MiB bounded LRU cap (48 slabs; keeps shader/asset working set warm during 4K video playback)
      prefetchAheadSlabs: 2, // Bounded 2-slab sequential read-ahead
      maxConcurrentSlabFetches: 3, // Leaves HTTP/1.1 connection headroom for live dump POSTs
      sequentialThresholdReads: 2,
    }),
    'low-memory': Object.freeze({
      slabSize: 1024 * 1024, // 1 MiB slabs
      slabMaxBytes: 16 * 1024 * 1024, // 16 MiB cap
      prefetchAheadSlabs: 1,
      maxConcurrentSlabFetches: 2,
      sequentialThresholdReads: 2,
    }),
  });

  const VIDEO_STREAM_SLAB_PRESET = SLAB_TUNING_PROFILES.video4k;

  function coerceIoPerfProfile(profileOrName, overrideMod) {
    const mod = resolvePerfProfileModule(overrideMod);
    if (mod && typeof mod.coercePerfProfile === 'function') {
      return mod.coercePerfProfile(profileOrName);
    }
    if (typeof profileOrName === 'string') {
      const key = profileOrName.trim().toLowerCase();
      if (key === 'auto') {
        return FALLBACK_IO_PERF_PROFILES.balanced;
      }
      if (Object.prototype.hasOwnProperty.call(FALLBACK_IO_PERF_PROFILES, key)) {
        return FALLBACK_IO_PERF_PROFILES[key];
      }
      throw new RangeError(`Unknown performance profile "${profileOrName}"`);
    }
    if (profileOrName && typeof profileOrName === 'object') {
      const name =
        typeof profileOrName.name === 'string'
          ? profileOrName.name.trim().toLowerCase()
          : typeof profileOrName.preset === 'string'
            ? profileOrName.preset.trim().toLowerCase()
            : 'balanced';
      const base = Object.prototype.hasOwnProperty.call(FALLBACK_IO_PERF_PROFILES, name)
        ? FALLBACK_IO_PERF_PROFILES[name]
        : FALLBACK_IO_PERF_PROFILES.balanced;
      return Object.freeze({
        name: base.name,
        ioSlabCacheBytes:
          profileOrName.ioSlabCacheBytes !== undefined
            ? profileOrName.ioSlabCacheBytes
            : profileOrName.slabCacheBytes !== undefined
              ? profileOrName.slabCacheBytes
              : profileOrName.slabMaxBytes !== undefined
                ? profileOrName.slabMaxBytes
                : base.ioSlabCacheBytes,
        ioMaxConcurrentLanes:
          profileOrName.ioMaxConcurrentLanes !== undefined
            ? profileOrName.ioMaxConcurrentLanes
            : profileOrName.maxConcurrentLanes !== undefined
              ? profileOrName.maxConcurrentLanes
              : profileOrName.maxConcurrentSlabFetches !== undefined
                ? profileOrName.maxConcurrentSlabFetches
                : base.ioMaxConcurrentLanes,
      });
    }
    throw new TypeError('perfProfile must be a preset name or profile object');
  }

  function normalizeDataBase(base) {
    const raw = typeof base === 'string' && base.length > 0 ? base : '/data/';
    return raw.endsWith('/') ? raw : `${raw}/`;
  }

  function normalizeOptionalBase(base) {
    if (typeof base !== 'string') {
      return null;
    }
    const trimmed = base.trim();
    if (!trimmed) {
      return null;
    }
    return trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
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

  function isDataPinnedPath(cleanPath) {
    const base = basenameOfPath(cleanPath).toLowerCase();
    return base === 'data-manifest.json' || base === 'bootset.json';
  }

  function isImplicitBootPath(cleanPath) {
    const lower = cleanPath.toLowerCase();
    return basenameOfPath(lower) === 'program-manifest.json' || lower.endsWith('.pgim');
  }

  function isGamePackagePath(cleanPath) {
    const base = basenameOfPath(cleanPath).toLowerCase();
    if (base === 'microsoftgame.config') {
      return true;
    }
    return GAME_PACKAGE_EXT_RE.test(cleanPath);
  }

  function isVideoStreamPath(cleanPath) {
    if (typeof cleanPath !== 'string' || cleanPath.length === 0) {
      return false;
    }
    return VIDEO_STREAM_EXT_RE.test(cleanPath);
  }

  function isImmutableHttpfsPath(cleanPath) {
    if (typeof cleanPath !== 'string' || cleanPath.length === 0) {
      return false;
    }
    const base = basenameOfPath(cleanPath).toLowerCase();
    if (base === 'microsoftgame.config') {
      return true;
    }
    return IMMUTABLE_HTTPFS_EXT_RE.test(cleanPath);
  }

  function isRpfVirtualPath(pathStr) {
    return (
      typeof pathStr === 'string' &&
      pathStr.length >= RPF_URI_PREFIX.length &&
      pathStr.slice(0, RPF_URI_PREFIX.length).toLowerCase() === RPF_URI_PREFIX
    );
  }

  function createErrnoError(errno, message) {
    const err = new Error(message);
    err.errno = errno;
    return err;
  }

  function mapErrorToErrno(err, defaultErrno = -2) {
    if (!err || typeof err !== 'object') {
      return defaultErrno;
    }
    if (typeof err.errno === 'number' && Number.isInteger(err.errno) && err.errno < 0) {
      return err.errno;
    }
    if (err.code === 'ENCRYPTED_ARCHIVE' || err.name === 'EncryptedArchiveError') {
      return -13; // EACCES
    }
    if (err.code === 'PATH_NOT_FOUND') {
      return -2; // ENOENT
    }
    if (err.code === 'NOT_A_FILE') {
      return -21; // EISDIR
    }
    if (err.code === 'NOT_A_DIRECTORY') {
      return -20; // ENOTDIR
    }
    if (err.code === 'INVALID_PATH') {
      return -22; // EINVAL
    }
    if (err.status === 403 || err.statusCode === 403) {
      return -13; // EACCES
    }
    if (err.status === 404 || err.statusCode === 404) {
      return -2; // ENOENT
    }
    const msg = typeof err.message === 'string' ? err.message : '';
    if (/\bHTTP\s+403\b/i.test(msg)) {
      return -13; // EACCES
    }
    if (/\bHTTP\s+404\b/i.test(msg) || /\bnot found\b/i.test(msg)) {
      return -2; // ENOENT
    }
    if (err.name === 'RpfFormatError') {
      return -5; // EIO
    }
    return defaultErrno;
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

  function parseContentRangeHeader(header) {
    if (typeof header !== 'string') {
      return null;
    }
    const trimmed = header.trim();
    const unsatisfied = /^bytes\s+\*\/(\d+)$/i.exec(trimmed);
    if (unsatisfied) {
      const total = Number(unsatisfied[1]);
      if (!Number.isSafeInteger(total) || total < 0) {
        return null;
      }
      return { start: null, end: null, total, unsatisfied: true };
    }
    const match = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(trimmed);
    if (!match) {
      return null;
    }
    const start = Number(match[1]);
    const end = Number(match[2]);
    const total = match[3] === '*' ? null : Number(match[3]);
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end < start ||
      (total !== null && (!Number.isSafeInteger(total) || total < 0))
    ) {
      return null;
    }
    return { start, end, total, unsatisfied: false };
  }

  /**
   * Normalize Xbox/Win32/POSIX HTTPFS paths and route them against `bootBase`, `gameBase`,
   * `shadersBase`, or `dataBase` while preserving `rpf://...` virtual URIs and blocking
   * `..` / NUL traversal.
   */
  function resolveHttpfsRoute(rawPath, options = {}) {
    if (typeof rawPath !== 'string' || rawPath.length === 0) {
      return { ok: false, error: 'HTTPFS path must be a non-empty string' };
    }
    if (rawPath.includes('\0')) {
      return { ok: false, error: 'path traversal blocked' };
    }

    const opts = options && typeof options === 'object' ? options : {};
    const dataBase = normalizeDataBase(opts.dataBase);
    const bootBase = normalizeOptionalBase(opts.bootBase);
    const gameBase = normalizeOptionalBase(opts.gameBase);
    const shadersBase = normalizeOptionalBase(opts.shadersBase);

    if (isRpfVirtualPath(rawPath)) {
      const rest = rawPath.slice(RPF_URI_PREFIX.length);
      if (hasTraversalOrNulSegment(rest)) {
        return { ok: false, error: 'path traversal blocked' };
      }
      return {
        ok: true,
        isRpf: true,
        mount: 'rpf',
        base: null,
        relPath: rawPath,
        url: rawPath,
      };
    }

    let s = rawPath.replace(/\\/g, '/');

    // Strip Win32 extended-length / device prefixes (e.g. `\\?\G:\...` or `\\.\G:\...`).
    if (/^\/\/[?.]\//.test(s)) {
      s = s.slice(4);
    }

    // Strip Xbox/Win32 single-letter drive prefixes (e.g. `G:/`, `T:/`, `D:/`, `C:/`, `G:`).
    let hadDrivePrefix = false;
    if (/^[A-Za-z]:/.test(s)) {
      hadDrivePrefix = true;
      s = s.slice(2);
    }

    // Strip leading `/` and `./` prefixes.
    while (s.startsWith('/') || s.startsWith('./')) {
      if (s.startsWith('/')) {
        s = s.slice(1);
      } else {
        s = s.slice(2);
      }
    }

    if (hasTraversalOrNulSegment(s)) {
      return { ok: false, error: 'path traversal blocked' };
    }

    const rawSegments = s.split('/');
    const cleanSegments = [];
    for (let i = 0; i < rawSegments.length; i += 1) {
      const seg = rawSegments[i];
      if (!seg || seg === '.') {
        continue;
      }
      cleanSegments.push(seg);
    }

    if (cleanSegments.length === 0) {
      return { ok: false, error: 'invalid HTTPFS path' };
    }

    const cleanPath = cleanSegments.join('/');
    const lower = cleanPath.toLowerCase();

    // 1. Data-pinned manifests always resolve against dataBase.
    if (isDataPinnedPath(cleanPath)) {
      return {
        ok: true,
        isRpf: false,
        mount: 'data',
        base: dataBase,
        relPath: cleanPath,
        url: `${dataBase}${cleanPath}`,
      };
    }

    // 2. Explicit `boot/...` prefix routes against bootBase (stripping `boot/`) when configured.
    if (bootBase && lower.startsWith('boot/')) {
      const stripped = cleanPath.slice('boot/'.length);
      if (!stripped) {
        return { ok: false, error: 'invalid HTTPFS path' };
      }
      return {
        ok: true,
        isRpf: false,
        mount: 'boot',
        base: bootBase,
        relPath: stripped,
        url: `${bootBase}${stripped}`,
      };
    }

    // 3. Explicit `game/...` mount prefix (without an Xbox/Win32 drive prefix) routes against
    //    gameBase (stripping leading `game/`) when configured.
    if (gameBase && !hadDrivePrefix && lower.startsWith('game/')) {
      const stripped = cleanPath.slice('game/'.length);
      if (!stripped) {
        return { ok: false, error: 'invalid HTTPFS path' };
      }
      return {
        ok: true,
        isRpf: false,
        mount: 'game',
        base: gameBase,
        relPath: stripped,
        url: `${gameBase}${stripped}`,
      };
    }

    // 3b. Explicit `shaders/...` mount prefix (without an Xbox/Win32 drive prefix) routes against
    //     shadersBase (stripping leading `shaders/`) when configured.
    if (shadersBase && !hadDrivePrefix && lower.startsWith('shaders/')) {
      const stripped = cleanPath.slice('shaders/'.length);
      if (!stripped) {
        return { ok: false, error: 'invalid HTTPFS path' };
      }
      return {
        ok: true,
        isRpf: false,
        mount: 'shaders',
        base: shadersBase,
        relPath: stripped,
        url: `${shadersBase}${stripped}`,
      };
    }

    // 4. Implicit boot files (`program-manifest.json`, `*.pgim`) route against bootBase when configured.
    if (bootBase && isImplicitBootPath(cleanPath)) {
      return {
        ok: true,
        isRpf: false,
        mount: 'boot',
        base: bootBase,
        relPath: cleanPath,
        url: `${bootBase}${cleanPath}`,
      };
    }

    // 5. Game package files route against gameBase when configured (falling back to dataBase otherwise).
    if (gameBase && isGamePackagePath(cleanPath)) {
      return {
        ok: true,
        isRpf: false,
        mount: 'game',
        base: gameBase,
        relPath: cleanPath,
        url: `${gameBase}${cleanPath}`,
      };
    }

    // 6. Default: resolve against dataBase.
    return {
      ok: true,
      isRpf: false,
      mount: 'data',
      base: dataBase,
      relPath: cleanPath,
      url: `${dataBase}${cleanPath}`,
    };
  }

  function createSlabCacheTuningProfile(profileOrOptions = 'video4k') {
    const opts =
      typeof profileOrOptions === 'string'
        ? { profile: profileOrOptions }
        : profileOrOptions && typeof profileOrOptions === 'object'
          ? profileOrOptions
          : {};

    const rawProfile =
      typeof opts.profile === 'string'
        ? opts.profile.trim().toLowerCase()
        : typeof opts.slabProfile === 'string'
          ? opts.slabProfile.trim().toLowerCase()
          : null;

    let base = SLAB_TUNING_PROFILES.default;
    if (
      rawProfile === 'fast-boot' ||
      rawProfile === 'fast_boot' ||
      rawProfile === 'high-throughput'
    ) {
      base = SLAB_TUNING_PROFILES['fast-boot'];
    } else if (
      rawProfile === 'video4k' ||
      rawProfile === 'bink2_4k' ||
      rawProfile === 'bink2' ||
      rawProfile === 'video-streaming'
    ) {
      base = SLAB_TUNING_PROFILES.video4k;
    } else if (rawProfile === 'low-memory' || rawProfile === 'low_memory') {
      base = SLAB_TUNING_PROFILES['low-memory'];
    } else if (rawProfile === 'low-ram' || rawProfile === 'low_ram' || rawProfile === '16gb') {
      base = Object.assign({}, SLAB_TUNING_PROFILES.default, { slabMaxBytes: LOW_RAM_SLAB_MAX_BYTES });
    }

    const rawSlabSize =
      opts.slabSize !== undefined
        ? opts.slabSize
        : opts.blockSize !== undefined
          ? opts.blockSize
          : base.slabSize;
    const slabSize =
      Number.isInteger(rawSlabSize) && rawSlabSize >= 0
        ? Math.min(rawSlabSize, MAX_SLAB_SIZE)
        : base.slabSize;

    const rawSlabMaxBytes =
      opts.slabMaxBytes !== undefined
        ? opts.slabMaxBytes
        : opts.maxRamCacheBytes !== undefined
          ? opts.maxRamCacheBytes
          : base.slabMaxBytes;
    const slabMaxBytes =
      Number.isFinite(rawSlabMaxBytes) && rawSlabMaxBytes >= 0
        ? Math.min(Math.floor(rawSlabMaxBytes), MAX_SLAB_CACHE_BYTES)
        : base.slabMaxBytes;

    const rawPrefetch =
      opts.prefetchAheadSlabs !== undefined
        ? opts.prefetchAheadSlabs
        : base.prefetchAheadSlabs;
    const maxSafePrefetch =
      slabSize > 0 && slabMaxBytes >= slabSize * 2
        ? Math.min(MAX_SLAB_PREFETCH_AHEAD, Math.floor(slabMaxBytes / slabSize) - 1)
        : 0;
    const prefetchAheadSlabs =
      Number.isInteger(rawPrefetch) && rawPrefetch >= 0
        ? Math.min(rawPrefetch, maxSafePrefetch)
        : Math.min(base.prefetchAheadSlabs, maxSafePrefetch);

    const rawConc =
      opts.maxConcurrentSlabFetches !== undefined
        ? opts.maxConcurrentSlabFetches
        : base.maxConcurrentSlabFetches;
    const maxConcurrentSlabFetches =
      Number.isInteger(rawConc) && rawConc >= 1
        ? Math.min(rawConc, MAX_CONCURRENT_SLAB_FETCHES)
        : base.maxConcurrentSlabFetches;

    const rawSeqThresh =
      opts.sequentialThresholdReads !== undefined
        ? opts.sequentialThresholdReads
        : base.sequentialThresholdReads;
    const sequentialThresholdReads =
      Number.isInteger(rawSeqThresh) && rawSeqThresh >= 1
        ? Math.min(rawSeqThresh, 32)
        : base.sequentialThresholdReads;

    return {
      slabSize,
      slabMaxBytes,
      prefetchAheadSlabs,
      maxConcurrentSlabFetches,
      sequentialThresholdReads,
    };
  }

  function resolveSlabConfig(options = {}) {
    const hasProfile =
      typeof options.slabProfile === 'string' && options.slabProfile.trim().length > 0;
    const profileDefaults = hasProfile
      ? createSlabCacheTuningProfile({ profile: options.slabProfile })
      : null;

    const hasValidRecommendedMax =
      Number.isFinite(options.recommendedSlabMaxBytes) && options.recommendedSlabMaxBytes > 0;
    const explicitChunkOrMax =
      options.chunkSize !== undefined || options.maxBytes !== undefined;
    const slabExplicitlyConfigured =
      hasProfile ||
      options.slabSize !== undefined ||
      options.blockSize !== undefined ||
      options.slabMaxBytes !== undefined ||
      options.maxRamCacheBytes !== undefined ||
      hasValidRecommendedMax ||
      options.slabCacheEnabled === true ||
      options.prefetchAheadSlabs !== undefined;

    const slabEnabled =
      options.slabCacheEnabled === false
        ? false
        : slabExplicitlyConfigured
          ? true
          : !explicitChunkOrMax;

    const rawSlabSize =
      options.slabSize !== undefined
        ? options.slabSize
        : options.blockSize !== undefined
          ? options.blockSize
          : profileDefaults
            ? profileDefaults.slabSize
            : DEFAULT_SLAB_SIZE;
    const slabSize = !slabEnabled
      ? 0
      : Number.isInteger(rawSlabSize) && rawSlabSize >= 0
        ? Math.min(rawSlabSize, MAX_SLAB_SIZE)
        : DEFAULT_SLAB_SIZE;

    const isLowRamProfile =
      typeof options.memoryProfile === 'string' &&
      /^(?:low|low-ram|low_ram|16gb)$/i.test(options.memoryProfile.trim());
    const rawSlabMaxBytes =
      options.slabMaxBytes !== undefined
        ? options.slabMaxBytes
        : options.maxRamCacheBytes !== undefined
          ? options.maxRamCacheBytes
          : hasValidRecommendedMax
            ? options.recommendedSlabMaxBytes
            : profileDefaults
              ? profileDefaults.slabMaxBytes
              : isLowRamProfile
                ? LOW_RAM_SLAB_MAX_BYTES
                : DEFAULT_SLAB_MAX_BYTES;
    const slabMaxBytes = !slabEnabled
      ? 0
      : Number.isFinite(rawSlabMaxBytes) && rawSlabMaxBytes >= 0
        ? Math.min(Math.floor(rawSlabMaxBytes), MAX_SLAB_CACHE_BYTES)
        : DEFAULT_SLAB_MAX_BYTES;

    const maxSafePrefetch =
      slabEnabled && slabSize > 0 && slabMaxBytes >= slabSize * 2
        ? Math.min(MAX_SLAB_PREFETCH_AHEAD, Math.floor(slabMaxBytes / slabSize) - 1)
        : 0;
    const rawPrefetch =
      options.prefetchAheadSlabs !== undefined
        ? options.prefetchAheadSlabs
        : profileDefaults
          ? profileDefaults.prefetchAheadSlabs
          : slabSize >= DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE
            ? DEFAULT_SLAB_PREFETCH_AHEAD
            : 0;
    const prefetchAheadSlabs = !slabEnabled
      ? 0
      : Number.isInteger(rawPrefetch) && rawPrefetch >= 0
        ? Math.min(rawPrefetch, maxSafePrefetch)
        : 0;

    const rawConc =
      options.maxConcurrentSlabFetches !== undefined
        ? options.maxConcurrentSlabFetches
        : profileDefaults
          ? profileDefaults.maxConcurrentSlabFetches
          : DEFAULT_MAX_CONCURRENT_SLAB_FETCHES;
    const maxConcurrentSlabFetches =
      Number.isInteger(rawConc) && rawConc >= 1
        ? Math.min(rawConc, MAX_CONCURRENT_SLAB_FETCHES)
        : DEFAULT_MAX_CONCURRENT_SLAB_FETCHES;

    const rawSeqThresh =
      options.sequentialThresholdReads !== undefined
        ? options.sequentialThresholdReads
        : profileDefaults
          ? profileDefaults.sequentialThresholdReads
          : DEFAULT_SEQUENTIAL_THRESHOLD_READS;
    const sequentialThresholdReads =
      Number.isInteger(rawSeqThresh) && rawSeqThresh >= 1
        ? Math.min(rawSeqThresh, 32)
        : DEFAULT_SEQUENTIAL_THRESHOLD_READS;

    return {
      slabSize,
      slabMaxBytes,
      prefetchAheadSlabs,
      maxConcurrentSlabFetches,
      sequentialThresholdReads,
    };
  }

  function emptyRangeCacheStats() {
    return {
      hits: 0,
      misses: 0,
      opfsHits: 0,
      evictions: 0,
      bytesCached: 0,
      entries: 0,
    };
  }

  function emptyImmutableCacheStats(options = {}) {
    const {
      slabSize,
      slabMaxBytes,
      prefetchAheadSlabs,
      maxConcurrentSlabFetches,
    } = resolveSlabConfig(options);
    return {
      hits: 0,
      misses: 0,
      cacheHits: 0,
      cacheMisses: 0,
      slabCacheHits: 0,
      slabCacheMisses: 0,
      slabEvictions: 0,
      slabNetworkFetches: 0,
      slabBytesCached: 0,
      slabMaxBytes,
      slabSize,
      slabEntries: 0,
      slabPrefetchesScheduled: 0,
      slabPrefetchesCompleted: 0,
      slabPrefetchErrors: 0,
      slabPrefetchWasted: 0,
      slabPrefetchCancelled: 0,
      slabProtectedEntries: 0,
      slabProbationEntries: 0,
      slabProtectedPromotions: 0,
      subSlabEntries: 0,
      subSlabFetches: 0,
      adaptiveSlabDowngrades: 0,
      adaptiveSlabUpgrades: 0,
      prefetchHits: 0,
      prefetchAheadSlabs,
      maxConcurrentSlabFetches,
      activeSlabFetches: 0,
      peakConcurrentSlabFetches: 0,
      metaHits: 0,
      metaMisses: 0,
      negativeHits: 0,
      negativeEntries: 0,
      inFlightCoalesced: 0,
      inflightCoalesced: 0,
      networkFetches: 0,
      bytesFetched: 0,
      bytesServedFromCache: 0,
      evictions: 0,
      opfsL2Hits: 0,
      opfsL2Misses: 0,
      opfsL2Writes: 0,
      opfsL2WriteErrors: 0,
      opfsL2WriteDrops: 0,
      opfsL2ProactiveEvictions: 0,
      opfsL2Invalidations: 0,
      opfsL2QueuedBytes: 0,
      memoryReclaims: 0,
      bytesReclaimed: 0,
      bytesCached: 0,
      maxBytes:
        Number.isFinite(options.maxBytes) && options.maxBytes >= 0
          ? Math.floor(options.maxBytes)
          : DEFAULT_IMMUTABLE_MAX_BYTES,
      chunkSize:
        Number.isInteger(options.chunkSize) && options.chunkSize > 0
          ? options.chunkSize
          : DEFAULT_IMMUTABLE_CHUNK_SIZE,
      entries: 0,
      filesIndexed: 0,
    };
  }

  function isTransferableArrayBuffer(buf) {
    if (!buf || !(buf instanceof ArrayBuffer)) {
      return false;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) {
      return false;
    }
    if (buf.detached === true) {
      return false;
    }
    return true;
  }

  function ensureTransferableBytes(bytes) {
    if (!(bytes instanceof Uint8Array)) {
      return new Uint8Array(0);
    }
    if (
      bytes.byteOffset === 0 &&
      bytes.byteLength === bytes.buffer.byteLength &&
      isTransferableArrayBuffer(bytes.buffer)
    ) {
      return bytes;
    }
    return bytes.slice();
  }

  function collectTransferableBuffers(results) {
    if (!Array.isArray(results) || results.length === 0) {
      return [];
    }
    const seen = new Set();
    const transfer = [];
    for (let i = 0; i < results.length; i += 1) {
      const item = results[i];
      if (!item || !item.ok || !(item.bytes instanceof Uint8Array)) {
        continue;
      }
      const buf = item.bytes.buffer;
      if (isTransferableArrayBuffer(buf) && buf.byteLength > 0 && !seen.has(buf)) {
        seen.add(buf);
        transfer.push(buf);
      }
    }
    return transfer;
  }

  function isValidIoPriorityValue(priority) {
    return (
      priority === IO_PRIORITY.CRITICAL ||
      priority === IO_PRIORITY.HIGH ||
      priority === IO_PRIORITY.NORMAL ||
      priority === IO_PRIORITY.PREFETCH
    );
  }

  /**
   * Validate, route, group by canonical asset, and coalesce adjacent/overlapping/near-adjacent
   * ranges for a batched multi-range read while preserving each caller's original index and id.
   */
  function coalesceBatchReadRequests(requests, options = {}) {
    if (!Array.isArray(requests)) {
      throw createErrnoError(-22, 'readBatch requests must be an array');
    }

    const opts = options && typeof options === 'object' ? options : {};
    const routeBases = {
      dataBase: opts.dataBase,
      bootBase: opts.bootBase,
      gameBase: opts.gameBase,
      shadersBase: opts.shadersBase,
    };
    const defaultPath = typeof opts.path === 'string' && opts.path.length > 0 ? opts.path : null;
    const defaultPriority =
      opts.priority !== undefined ? opts.priority : IO_PRIORITY.NORMAL;
    const maxGapBytes =
      Number.isFinite(opts.maxGapBytes) && opts.maxGapBytes >= 0
        ? Math.floor(opts.maxGapBytes)
        : DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES;
    const rawMaxCoalesced =
      Number.isFinite(opts.maxCoalescedBytes) && opts.maxCoalescedBytes > 0
        ? Math.floor(opts.maxCoalescedBytes)
        : DEFAULT_BATCH_COALESCE_MAX_BYTES;
    const maxCoalescedBytes = Math.max(1, Math.min(rawMaxCoalesced, MAX_COALESCED_FETCH_BYTES));

    const byAsset = new Map();
    const zeroItems = [];
    const invalidItems = [];

    for (let i = 0; i < requests.length; i += 1) {
      const req = requests[i];
      const itemId = req && typeof req === 'object' ? req.id : undefined;

      if (!req || typeof req !== 'object') {
        invalidItems.push({
          index: i,
          id: itemId,
          errno: -22,
          error: `Batch read entry at index ${i} must be an object`,
        });
        continue;
      }

      const rawPath =
        typeof req.path === 'string' && req.path.length > 0 ? req.path : defaultPath;
      const route = resolveHttpfsRoute(rawPath, routeBases);
      if (!route.ok) {
        invalidItems.push({
          index: i,
          id: itemId,
          errno: -22,
          error: route.error || `Invalid path in batch read entry at index ${i}`,
        });
        continue;
      }

      const offset = req.offset !== undefined ? req.offset : req.start;
      if (!Number.isInteger(offset) || offset < 0) {
        invalidItems.push({
          index: i,
          id: itemId,
          errno: -22,
          error: `Invalid read offset at index ${i}: ${offset}`,
        });
        continue;
      }

      const length =
        req.length !== undefined
          ? req.length
          : Number.isInteger(req.end)
            ? req.end - offset
            : undefined;
      if (!Number.isInteger(length) || length < 0) {
        invalidItems.push({
          index: i,
          id: itemId,
          errno: -22,
          error: `Invalid read length at index ${i}: ${length}`,
        });
        continue;
      }

      const priority = req.priority !== undefined ? req.priority : defaultPriority;
      if (!isValidIoPriorityValue(priority)) {
        invalidItems.push({
          index: i,
          id: itemId,
          errno: -22,
          error: `Invalid IO priority at index ${i}: ${priority}`,
        });
        continue;
      }

      const normalizedItem = {
        index: i,
        id: itemId,
        rawPath,
        route,
        offset,
        length,
        priority,
      };

      if (length === 0) {
        zeroItems.push(normalizedItem);
        continue;
      }

      const assetKey = route.isRpf ? `rpf:${route.url.toLowerCase()}` : `http:${route.url}`;
      let list = byAsset.get(assetKey);
      if (!list) {
        list = [];
        byAsset.set(assetKey, list);
      }
      list.push(normalizedItem);
    }

    const groups = [];
    for (const [assetKey, list] of byAsset.entries()) {
      list.sort((a, b) =>
        a.offset !== b.offset
          ? a.offset - b.offset
          : a.length !== b.length
            ? a.length - b.length
            : a.index - b.index,
      );

      let current = {
        assetKey,
        route: list[0].route,
        rawPath: list[0].rawPath,
        offset: list[0].offset,
        end: list[0].offset + list[0].length,
        length: list[0].length,
        priority: list[0].priority,
        gapBytes: 0,
        items: [list[0]],
      };

      const finalize = () => {
        groups.push({
          assetKey: current.assetKey,
          route: current.route,
          rawPath: current.rawPath,
          offset: current.offset,
          length: current.end - current.offset,
          end: current.end,
          priority: current.priority,
          gapBytes: current.gapBytes,
          coalesced: current.items.length > 1,
          items: current.items,
        });
      };

      for (let i = 1; i < list.length; i += 1) {
        const item = list[i];
        const itemEnd = item.offset + item.length;
        const gap = item.offset > current.end ? item.offset - current.end : 0;
        const candidateEnd = Math.max(current.end, itemEnd);
        const candidateSpan = candidateEnd - current.offset;
        const isContained = item.offset >= current.offset && itemEnd <= current.end;

        if (gap <= maxGapBytes && (candidateSpan <= maxCoalescedBytes || isContained)) {
          current.end = candidateEnd;
          current.length = candidateSpan;
          current.gapBytes += gap;
          if (item.priority < current.priority) {
            current.priority = item.priority;
          }
          current.items.push(item);
        } else {
          finalize();
          current = {
            assetKey,
            route: item.route,
            rawPath: item.rawPath,
            offset: item.offset,
            end: itemEnd,
            length: item.length,
            priority: item.priority,
            gapBytes: 0,
            items: [item],
          };
        }
      }

      finalize();
    }

    return {
      groups,
      zeroItems,
      invalidItems,
    };
  }

  function fallbackNormalizeOpfsPath(urlOrPath) {
    if (typeof urlOrPath !== 'string' || urlOrPath.length === 0 || urlOrPath.includes('\0')) {
      return null;
    }
    let s = urlOrPath.trim();
    if (!s) return null;
    s = s.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/]*/, '').replace(/[?#].*$/, '').replace(/\\/g, '/');
    if (/^\/\/[?.]\//.test(s)) s = s.slice(4);
    if (/^[A-Za-z]:/.test(s)) s = s.slice(2);
    while (s.startsWith('/') || s.startsWith('./')) {
      s = s.startsWith('/') ? s.slice(1) : s.slice(2);
    }
    if (!s || hasTraversalOrNulSegment(s)) return null;
    const parts = s.split('/');
    const clean = [];
    for (let i = 0; i < parts.length; i += 1) {
      const seg = parts[i];
      if (!seg || seg === '.') continue;
      if (seg === '..') return null;
      clean.push(seg);
    }
    return clean.length > 0 ? clean.join('/') : null;
  }

  function callNormalizeOpfsPath(urlOrPath) {
    const mod = getOpfsStoreModule();
    if (mod && typeof mod.normalizeOpfsL2Path === 'function') {
      return mod.normalizeOpfsL2Path(urlOrPath);
    }
    return fallbackNormalizeOpfsPath(urlOrPath);
  }

  function callBuildFileFingerprint(sizeOrMeta, etag = null) {
    const mod = getOpfsStoreModule();
    if (mod && typeof mod.buildFileFingerprint === 'function') {
      return mod.buildFileFingerprint(sizeOrMeta, etag);
    }
    if (typeof sizeOrMeta === 'string') {
      const trimmed = sizeOrMeta.trim();
      return trimmed && /^[0-9a-zA-Z_-]{1,64}$/.test(trimmed) ? trimmed : null;
    }
    if (Number.isSafeInteger(sizeOrMeta) && sizeOrMeta >= 0) {
      return `${sizeOrMeta}`;
    }
    return null;
  }

  function callParseSizeFromFingerprint(fp) {
    const mod = getOpfsStoreModule();
    if (mod && typeof mod.parseSizeFromFingerprint === 'function') {
      return mod.parseSizeFromFingerprint(fp);
    }
    if (typeof fp !== 'string') return null;
    const match = /^(\d+)(?:_[0-9a-f]{16})?$/.exec(fp);
    if (!match) return null;
    const parsed = Number(match[1]);
    return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null;
  }

  // Intrusive O(1) doubly-linked FIFO queue for slab concurrency waiters.
  class SlabWaitQueue {
    constructor() {
      this.head = null;
      this.tail = null;
      this.length = 0;
    }

    push(waiter) {
      const prevTail = this.tail;
      waiter._prev = prevTail;
      waiter._next = null;
      waiter._queue = this;
      if (prevTail !== null) {
        prevTail._next = waiter;
      } else {
        this.head = waiter;
      }
      this.tail = waiter;
      this.length += 1;
    }

    shift() {
      const node = this.head;
      if (node === null) {
        return null;
      }
      const next = node._next;
      this.head = next;
      if (next !== null) {
        next._prev = null;
      } else {
        this.tail = null;
      }
      node._prev = null;
      node._next = null;
      node._queue = null;
      this.length -= 1;
      return node;
    }

    remove(waiter) {
      if (!waiter || waiter._queue !== this) {
        return false;
      }
      const prev = waiter._prev;
      const next = waiter._next;
      if (prev !== null) {
        prev._next = next;
      } else {
        this.head = next;
      }
      if (next !== null) {
        next._prev = prev;
      } else {
        this.tail = prev;
      }
      waiter._prev = null;
      waiter._next = null;
      waiter._queue = null;
      this.length -= 1;
      return true;
    }

    drainAll(visitor) {
      let node = this.head;
      this.head = null;
      this.tail = null;
      this.length = 0;
      while (node !== null) {
        const next = node._next;
        node._prev = null;
        node._next = null;
        node._queue = null;
        visitor(node);
        node = next;
      }
    }
  }

  function computeAdaptiveSubSlabGeometry(
    slabSize,
    slabMaxBytes,
    chunkSize,
    adaptiveSubSlabOption,
    minSlabOpt,
    midSlabOpt,
  ) {
    const enabled =
      adaptiveSubSlabOption === true ||
      (adaptiveSubSlabOption === null && slabSize >= DEFAULT_SLAB_SIZE);
    if (
      !enabled ||
      !(slabSize > 0 && slabMaxBytes >= slabSize) ||
      !Number.isInteger(chunkSize) ||
      chunkSize <= 0
    ) {
      return { small: 0, mid: 0 };
    }
    const rawSmall =
      Number.isInteger(minSlabOpt) && minSlabOpt > 0
        ? minSlabOpt
        : DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES;
    const rawMid =
      Number.isInteger(midSlabOpt) && midSlabOpt > 0
        ? midSlabOpt
        : DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES;
    const validSub = (sz) =>
      sz >= chunkSize && sz < slabSize && sz % chunkSize === 0 && slabSize % sz === 0;
    const small = validSub(rawSmall) ? rawSmall : 0;
    const mid =
      validSub(rawMid) && rawMid > small && (small === 0 || rawMid % small === 0) ? rawMid : 0;
    return { small, mid };
  }

  /**
   * Bounded in-memory chunked LRU + sequential read-ahead slab SLRU + file-length metadata
   * + short negative cache for immutable HTTPFS files (`*.rpf`, `*.pgim`, `*.dll`, `*.ttpf`,
   * `*.pack`, `*.reflect.json`, `*.bk2`, `*.bik`, `MicrosoftGame.Config`). Eliminates redundant
   * HTTP 206 round-trips across guest worker threads while keeping RAM strictly bounded and
   * returning 100% exact byte slices.
   */
  class ImmutableHttpfsCache {
    constructor(options = {}) {
      const resolvedPerfProfile =
        options.perfProfile !== undefined && options.perfProfile !== null
          ? coerceIoPerfProfile(options.perfProfile)
          : null;
      this._perfProfile = resolvedPerfProfile;
      this._perfProfileName = resolvedPerfProfile ? resolvedPerfProfile.name || null : null;

      this.chunkSize =
        Number.isInteger(options.chunkSize) && options.chunkSize > 0
          ? options.chunkSize
          : DEFAULT_IMMUTABLE_CHUNK_SIZE;
      this._explicitChunkMaxBytes = options.maxBytes !== undefined;
      this.maxBytes =
        Number.isFinite(options.maxBytes) && options.maxBytes >= 0
          ? Math.floor(options.maxBytes)
          : DEFAULT_IMMUTABLE_MAX_BYTES;
      const slabResolveOptions = resolvedPerfProfile
        ? Object.assign({}, options, {
            slabMaxBytes:
              options.slabMaxBytes !== undefined
                ? options.slabMaxBytes
                : options.maxRamCacheBytes !== undefined
                  ? options.maxRamCacheBytes
                  : resolvedPerfProfile.ioSlabCacheBytes,
            maxConcurrentSlabFetches:
              options.maxConcurrentSlabFetches !== undefined
                ? options.maxConcurrentSlabFetches
                : resolvedPerfProfile.ioMaxConcurrentLanes,
          })
        : options;
      const slabCfg = resolveSlabConfig(slabResolveOptions);
      this.slabSize = slabCfg.slabSize;
      this.slabMaxBytes = slabCfg.slabMaxBytes;
      this.prefetchAheadSlabs = slabCfg.prefetchAheadSlabs;
      this.maxConcurrentSlabFetches = slabCfg.maxConcurrentSlabFetches;
      this.sequentialThresholdReads = slabCfg.sequentialThresholdReads;
      this._adaptiveSubSlabOption =
        options.adaptiveSubSlabSizing !== undefined
          ? Boolean(options.adaptiveSubSlabSizing)
          : null; // auto: enabled by default for >= 2 MiB slabs
      this._adaptiveMinSlabOption = options.adaptiveMinSlabBytes;
      this._adaptiveMidSlabOption = options.adaptiveMidSlabBytes;
      const subSlabGeom = computeAdaptiveSubSlabGeometry(
        this.slabSize,
        this.slabMaxBytes,
        this.chunkSize,
        this._adaptiveSubSlabOption,
        this._adaptiveMinSlabOption,
        this._adaptiveMidSlabOption,
      );
      this._subSlabSmallSize = subSlabGeom.small;
      this._subSlabMidSize = subSlabGeom.mid;
      this.adaptiveSlabSizing = Boolean(options.adaptiveSlabSizing === true);
      const AdaptivePolicyCtor =
        (defaultAdaptiveSlabMod && defaultAdaptiveSlabMod.AdaptiveSlabPolicy) ||
        (typeof globalThis !== 'undefined' &&
          globalThis.PlayGta6IoAdaptiveSlab &&
          globalThis.PlayGta6IoAdaptiveSlab.AdaptiveSlabPolicy) ||
        null;
      this._adaptiveSlabPolicy =
        this.adaptiveSlabSizing && typeof AdaptivePolicyCtor === 'function'
          ? new AdaptivePolicyCtor({
              promoteSequentialReads: this.sequentialThresholdReads,
              promoteSequentialBytes: options.adaptivePromoteSequentialBytes,
              largeReadSlabBytes: options.adaptiveLargeReadBytes,
              demoteRandomReads: options.adaptiveDemoteRandomReads,
            })
          : null;
      if (this._adaptiveSlabPolicy && this._isSlabModeEnabled() && !this._explicitChunkMaxBytes) {
        // Compute nominal per-tier floors within the shared total RAM budget (maxBytes + slabMaxBytes).
        // Both tiers dynamically borrow unused headroom from each other up to the combined budget.
        this._applyAdaptiveTierBudgets(this.slabMaxBytes);
      }
      this._explicitOpfsL2WriteChunks =
        options.opfsL2WriteChunks !== undefined ? Boolean(options.opfsL2WriteChunks) : null;
      this.negativeCacheTtlMs =
        Number.isFinite(options.negativeCacheTtlMs) && options.negativeCacheTtlMs >= 0
          ? Math.floor(options.negativeCacheTtlMs)
          : DEFAULT_NEGATIVE_CACHE_TTL_MS;
      this.negativeCacheMaxEntries =
        Number.isInteger(options.negativeCacheMaxEntries) && options.negativeCacheMaxEntries >= 0
          ? options.negativeCacheMaxEntries
          : DEFAULT_NEGATIVE_CACHE_MAX_ENTRIES;
      this.metadataMaxEntries =
        Number.isInteger(options.metadataMaxEntries) && options.metadataMaxEntries > 0
          ? options.metadataMaxEntries
          : DEFAULT_METADATA_MAX_ENTRIES;
      this.fetchImpl =
        typeof options.fetchImpl === 'function'
          ? options.fetchImpl
          : typeof fetch === 'function'
            ? fetch.bind(globalThis)
            : null;
      this._now = typeof options.now === 'function' ? options.now : () => Date.now();

      this._chunks = new Map(); // key (`${url}::${chunkIndex}`) -> owned Uint8Array (LRU order)
      this._slabs = new Map(); // key (`${url}::slab::${slabIndex}`) -> owned Uint8Array (master map)
      this._urlChunkKeys = new Map(); // url -> Map<chunkIndex, key> (resident chunk key intern cache)
      this._urlSlabKeys = new Map(); // url -> Map<slabIndex, key> (resident full slab key intern cache)
      this._urlSubSlabKeys = new Map(); // url -> { mid: Map<idx, key> | null, small: Map<idx, key> | null }
      this._subSlabCount = 0;
      this._urlLocality = new Map(); // url -> fixed-shape per-handle locality counters (LRU bounded)
      this._urlLocalityMruUrl = null;
      this._probationSlabs = new Map(); // SLRU probation segment (~25%)
      this._protectedSlabs = new Map(); // SLRU protected segment (~75%)
      this._probationSlabBytes = 0;
      this._protectedSlabBytes = 0;
      this._fileMetaMruUrl = null;
      this._chunkMruKey = null;
      this._slabMruKey = null;
      this._probationSlabMruKey = null;
      this._protectedSlabMruKey = null;
      this._streamTrackerMruUrl = null;
      this._scratchKeys = [];
      this._scratchBufs = [];
      this._slabLastSwitch = new Map(); // slabKey -> slabSwitchCount at last access (reuse-distance guard)
      this._lastAccessedSlabKey = null;
      this._slabSwitchCount = 0;
      this._fileMeta = new Map(); // normalized url -> { size: number | null, etag: string | null, fileFingerprint: string | null } (LRU order)
      this._fileFingerprints = new Map(); // normalizedPath -> { fp: string, explicit: boolean, size: number | null, etag: string | null }
      this._negativeCache = new Map(); // normalized url -> { errno, status, expiresAt } (LRU order)
      this._inFlightChunks = new Map(); // chunkKey -> Promise<Uint8Array>
      this._inFlightSlabs = new Map(); // slabKey -> Promise<Uint8Array>
      this._inFlightSlabMeta = new Map(); // slabKey -> { isPrefetch, prefetchHitCounted, waiter, url }
      this._prefetchedSlabKeys = new Set(); // slabKey set for unconsumed prefetched slabs in RAM LRU
      this._urlPrefetchBackoff = new Map(); // url -> { consecutiveWastes, suppressReads }
      this._opfsL2HitBuffers = new WeakSet(); // WeakSet<Uint8Array> tagging OPFS L2 hit buffers for bytesServedFromCache
      this._inFlightOpen = new Map(); // url -> Promise<{ ok, size, errno, status }>
      this._streamTrackers = new Map(); // url -> { lastOffset, lastEndOffset, lastSlabIndex, frontierEndOffset, frontierSlabIndex, sequentialCount }
      this._activeSlabFetches = 0;
      this._activeDemandSlabFetches = 0;
      this._activePrefetchSlabFetches = 0;
      this.rpfHeaderProtectBytes =
        Number.isFinite(options.rpfHeaderProtectBytes) && options.rpfHeaderProtectBytes >= 0
          ? Math.floor(options.rpfHeaderProtectBytes)
          : this.slabMaxBytes >= RPF_HEADER_PROTECT_BYTES * 2
            ? RPF_HEADER_PROTECT_BYTES
            : 0;
      const rbMod = getRangeBatchModule();
      const rbInit =
        rbMod && typeof rbMod.createAutoRangeBatchClient === 'function'
          ? rbMod.createAutoRangeBatchClient(options, globalScope, () => this.fetchImpl)
          : { client: options.rangeBatchClient || null, owned: false };
      this._rangeBatchClient = rbInit.client;
      this._ownsRangeBatchClient = rbInit.owned;
      this._rangeBatchHooks = {
        onMeta: (u, sz, tag) => this._recordObservedHttpMeta(u, sz, tag),
        onNegative: (u, errno, st) => this._putNegative(u, errno, st),
        onBytes: (n) => { this._stats.bytesFetched += n; },
        getFileSize: (u) => this.getFileSize(u),
        makeHttpError: (st, u, lbl) => this._makeHttpError(st, u, lbl),
      };
      this._demandWaitQueue = new SlabWaitQueue(); // O(1) demand slab waiters (priority 0)
      this._prefetchWaitQueue = new SlabWaitQueue(); // O(1) background prefetch slab waiters (priority 1)
      this._pendingPrefetches = new Set();
      this._bytesCached = 0;
      this._slabBytesCached = 0;

      this._stats = {
        chunkHits: 0,
        chunkMisses: 0,
        slabHits: 0,
        slabMisses: 0,
        slabEvictions: 0,
        slabNetworkFetches: 0,
        slabPrefetchesScheduled: 0,
        slabPrefetchesCompleted: 0,
        slabPrefetchErrors: 0,
        slabPrefetchWasted: 0,
        slabPrefetchCancelled: 0,
        slabProtectedPromotions: 0,
        subSlabFetches: 0,
        adaptiveSlabDowngrades: 0,
        adaptiveSlabUpgrades: 0,
        prefetchHits: 0,
        peakConcurrentSlabFetches: 0,
        metaHits: 0,
        metaMisses: 0,
        negativeHits: 0,
        inFlightCoalesced: 0,
        networkFetches: 0,
        bytesFetched: 0,
        bytesServedFromCache: 0,
        evictions: 0,
        opfsL2Hits: 0,
        opfsL2Misses: 0,
        opfsL2Writes: 0,
        opfsL2WriteErrors: 0,
        opfsL2WriteDrops: 0,
        opfsL2ProactiveEvictions: 0,
        opfsL2Invalidations: 0,
        memoryReclaims: 0,
        bytesReclaimed: 0,
      };

      // Optional versioned OPFS L2 write-through persistence delegated to IoOpfsStore (W298 / W262 / W331).
      const opfsStoreMod = getOpfsStoreModule();
      const IoOpfsStoreCtor =
        options.opfsStoreCtor || (opfsStoreMod && opfsStoreMod.IoOpfsStore) || null;
      const explicitOpfsAllowlist =
        options.opfsL2Allowlist !== undefined
          ? options.opfsL2Allowlist
          : options.hotOpfsAllowlist !== undefined
            ? options.hotOpfsAllowlist
            : options.opfsHotRpfAllowlist;
      // In adaptive world-streaming mode (default in live browser boots), allow all non-video
      // `.rpf` archives into the quota-bounded SSD OPFS L2 cache (with hot boot archives
      // `shaders.rpf`/`core_bvh4.rpf` eviction-protected) unless caller specifies an allowlist.
      const resolvedOpfsAllowlist =
        explicitOpfsAllowlist !== undefined
          ? explicitOpfsAllowlist
          : this.adaptiveSlabSizing &&
              opfsStoreMod &&
              typeof opfsStoreMod.isWorldStreamingOpfsL2Path === 'function'
            ? opfsStoreMod.isWorldStreamingOpfsL2Path
            : undefined;
      this._opfsStore =
        typeof IoOpfsStoreCtor === 'function'
          ? new IoOpfsStoreCtor({
              opfsL2: options.opfsL2,
              opfsCache: options.opfsCache,
              opfsDir: options.opfsDir,
              opfsL2Enabled: options.opfsL2Enabled,
              opfsL2Allowlist: resolvedOpfsAllowlist,
              opfsL2RequireEtag: options.opfsL2RequireEtag,
              maxPendingOpfsL2Writes: options.maxPendingOpfsL2Writes,
              maxPendingOpfsL2WriteBytes: options.maxPendingOpfsL2WriteBytes,
              maxOpfsL2WriteConcurrency: options.maxOpfsL2WriteConcurrency,
              opfsL2MaxBytes: options.opfsL2MaxBytes,
              allowLoopbackOpfsL2: options.allowLoopbackOpfsL2,
              bypassSmallL2OnLoopback: options.bypassSmallL2OnLoopback,
              bypassGameArchiveL2OnLoopback: options.bypassGameArchiveL2OnLoopback,
              storageEstimate: options.storageEstimate,
              stats: this._stats,
              hitBuffers: this._opfsL2HitBuffers,
              getFetchImpl: () => this.fetchImpl,
              getFileFingerprint: (u) => this.getFileFingerprint(u),
              getFileSize: (u) => this.getFileSize(u),
              setFileMetadata: (u, sz, etag) => this.setFileMetadata(u, sz, etag),
              recordObservedHttpMeta: (u, sz, etag) => this._recordObservedHttpMeta(u, sz, etag),
              isDemandReadActive: () => this._activeDemandSlabFetches > 0,
              getDefaultUnitBytes: () => this.slabSize || this.chunkSize,
              getCoveringSlabSize: () => (this._isSlabModeEnabled() ? this.slabSize : 0),
              getQuotaScaleBytes: () =>
                this._isSharedBudgetActive()
                  ? this._getSharedRamBudgetBytes()
                  : this.slabMaxBytes || this.maxBytes,
            })
          : null;

      this.opfsL2RequireEtag = Boolean(options.opfsL2RequireEtag);
      this.opfsL2Allowlist = this._opfsStore
        ? this._opfsStore.opfsL2Allowlist
        : resolvedOpfsAllowlist !== undefined
          ? resolvedOpfsAllowlist
          : FALLBACK_HOT_OPFS_RPF_ALLOWLIST;
      this.maxPendingOpfsL2Writes = this._opfsStore
        ? this._opfsStore.maxPendingOpfsL2Writes
        : 64;
      this.maxPendingOpfsL2WriteBytes = this._opfsStore
        ? this._opfsStore.maxPendingOpfsL2WriteBytes
        : 32 * 1024 * 1024;
      this.maxOpfsL2WriteConcurrency = this._opfsStore
        ? this._opfsStore.maxOpfsL2WriteConcurrency
        : 4;
      this._fallbackOpfsL2MaxBytes = this._opfsStore
        ? this._opfsStore.opfsL2MaxBytes
        : (opfsStoreMod && opfsStoreMod.DEFAULT_OPFS_L2_MAX_BYTES) || 2 * 1024 * 1024 * 1024;

      if (options.fileFingerprints instanceof Map) {
        for (const [p, fp] of options.fileFingerprints.entries()) {
          this.setFileFingerprint(p, fp);
        }
      } else if (options.fileFingerprints && typeof options.fileFingerprints === 'object') {
        for (const [p, fp] of Object.entries(options.fileFingerprints)) {
          this.setFileFingerprint(p, fp);
        }
      }
    }

    get opfsL2() {
      return this._opfsStore ? this._opfsStore.opfsL2 : null;
    }

    set opfsL2(val) {
      if (this._opfsStore) {
        this._opfsStore.opfsL2 = val || null;
      }
    }

    get opfsCache() {
      return this._opfsStore ? this._opfsStore.opfsCache : null;
    }

    set opfsCache(val) {
      if (this._opfsStore) {
        this._opfsStore.opfsCache = val || null;
      }
    }

    get opfsDir() {
      return this._opfsStore ? this._opfsStore.opfsDir : null;
    }

    set opfsDir(val) {
      if (this._opfsStore) {
        this._opfsStore.opfsDir = val || null;
      }
    }

    get opfsL2Enabled() {
      return this._opfsStore ? this._opfsStore.opfsL2Enabled : false;
    }

    set opfsL2Enabled(val) {
      if (this._opfsStore) {
        this._opfsStore.opfsL2Enabled = Boolean(val);
      }
    }

    get opfsL2MaxBytes() {
      return this._opfsStore ? this._opfsStore.opfsL2MaxBytes : this._fallbackOpfsL2MaxBytes;
    }

    set opfsL2MaxBytes(val) {
      const next = Number.isFinite(val) && val >= 0 ? Math.floor(val) : this._fallbackOpfsL2MaxBytes;
      this._fallbackOpfsL2MaxBytes = next;
      if (this._opfsStore) {
        this._opfsStore.opfsL2MaxBytes = next;
      }
    }

    refreshOpfsQuotaBudget(estimateOverride = null) {
      if (this._opfsStore && typeof this._opfsStore.refreshQuotaBudget === 'function') {
        return this._opfsStore.refreshQuotaBudget(estimateOverride);
      }
      return Promise.resolve(null);
    }

    get _opfsDirKnownFiles() {
      return this._opfsStore ? this._opfsStore._opfsDirKnownFiles : null;
    }

    set _opfsDirKnownFiles(val) {
      if (this._opfsStore) {
        this._opfsStore._opfsDirKnownFiles = val;
      }
    }

    _chunkKey(url, chunkIndex) {
      const urlKeys = this._urlChunkKeys.get(url);
      if (urlKeys !== undefined) {
        const cached = urlKeys.get(chunkIndex);
        if (cached !== undefined) {
          return cached;
        }
      }
      return `${url}::${chunkIndex}`;
    }

    _slabKey(url, slabIndex) {
      const urlKeys = this._urlSlabKeys.get(url);
      if (urlKeys !== undefined) {
        const cached = urlKeys.get(slabIndex);
        if (cached !== undefined) {
          return cached;
        }
      }
      return `${url}::slab::${slabIndex}`;
    }

    _subSlabKey(url, unitSize, subIndex) {
      const subEntry = this._urlSubSlabKeys.get(url);
      if (subEntry !== undefined) {
        const map = unitSize === this._subSlabMidSize ? subEntry.mid : subEntry.small;
        if (map !== null) {
          const cached = map.get(subIndex);
          if (cached !== undefined) {
            return cached;
          }
        }
      }
      return `${url}::sub::${unitSize}::${subIndex}`;
    }

    _syncAdaptiveSubSlabGeometry() {
      const geom = computeAdaptiveSubSlabGeometry(
        this.slabSize,
        this.slabMaxBytes,
        this.chunkSize,
        this._adaptiveSubSlabOption,
        this._adaptiveMinSlabOption,
        this._adaptiveMidSlabOption,
      );
      this._subSlabSmallSize = geom.small;
      this._subSlabMidSize = geom.mid;
    }

    _isAdaptiveSubSlabEnabled() {
      return (
        this._adaptiveSubSlabOption !== false &&
        this._isSlabModeEnabled() &&
        (this._subSlabSmallSize > 0 || this._subSlabMidSize > 0)
      );
    }

    _getOrCreateLocality(url) {
      let loc = this._urlLocality.get(url);
      if (loc !== undefined) {
        if (url !== this._urlLocalityMruUrl) {
          this._urlLocality.delete(url);
          this._urlLocality.set(url, loc);
          this._urlLocalityMruUrl = url;
        }
        return loc;
      }
      while (this._urlLocality.size >= DEFAULT_LOCALITY_MAX_TRACKED_URLS) {
        const oldest = this._urlLocality.keys().next().value;
        if (oldest === undefined) break;
        this._urlLocality.delete(oldest);
        if (this._urlLocalityMruUrl === oldest) {
          this._urlLocalityMruUrl = null;
        }
      }
      loc = {
        lastOffset: -1,
        lastEndOffset: -1,
        frontierEndOffset: -1,
        seqStreak: 0,
        randStreak: 0,
        seqHits: 0,
        randMisses: 0,
        localityEwma: LOCALITY_EWMA_SCALE,
        slabTierSize: this.slabSize,
      };
      this._urlLocality.set(url, loc);
      this._urlLocalityMruUrl = url;
      return loc;
    }

    _observeLocality(url, offset, length) {
      if (
        !this._isAdaptiveSubSlabEnabled() ||
        typeof url !== 'string' ||
        url.length === 0 ||
        length <= 0 ||
        isVideoStreamPath(url)
      ) {
        return this.slabSize;
      }
      const loc = this._getOrCreateLocality(url);
      const endOffset = offset + length;
      if (loc.lastEndOffset < 0) {
        loc.lastOffset = offset;
        loc.lastEndOffset = endOffset;
        loc.frontierEndOffset = endOffset;
        loc.slabTierSize = this.slabSize;
        return loc.slabTierSize;
      }

      const frontier = loc.frontierEndOffset >= 0 ? loc.frontierEndOffset : loc.lastEndOffset;
      const maxBackwardJitter = Math.min(256 * 1024, this.slabSize);
      const maxForwardGap = Math.min(256 * 1024, this.slabSize);
      const minOff = frontier > maxBackwardJitter ? frontier - maxBackwardJitter : 0;
      const maxOff =
        frontier <= Number.MAX_SAFE_INTEGER - maxForwardGap
          ? frontier + maxForwardGap
          : Number.MAX_SAFE_INTEGER;
      const isSequential = offset >= minOff && offset <= maxOff;

      if (isSequential) {
        if (endOffset > frontier || offset !== loc.lastOffset) {
          loc.seqStreak = Math.min(loc.seqStreak + 1, 1024);
        }
        loc.randStreak = 0;
        loc.seqHits += 1;
        loc.localityEwma = loc.localityEwma + ((LOCALITY_EWMA_SCALE - loc.localityEwma) >> 2);
        if (endOffset > frontier) {
          loc.frontierEndOffset = endOffset;
        }
        if (loc.slabTierSize < this.slabSize) {
          if (
            loc.seqStreak >= DEFAULT_LOCALITY_SEQ_UPGRADE_STREAK &&
            (loc.localityEwma >= 512 || loc.seqStreak >= 4)
          ) {
            loc.slabTierSize = this.slabSize;
            this._stats.adaptiveSlabUpgrades += 1;
          } else if (
            this._subSlabMidSize > 0 &&
            loc.slabTierSize < this._subSlabMidSize &&
            loc.seqStreak >= 2
          ) {
            loc.slabTierSize = this._subSlabMidSize;
            this._stats.adaptiveSlabUpgrades += 1;
          }
        }
      } else {
        loc.randStreak = Math.min(loc.randStreak + 1, 1024);
        loc.seqStreak = 0;
        loc.randMisses += 1;
        loc.localityEwma = loc.localityEwma - (loc.localityEwma >> 2);
        loc.frontierEndOffset = endOffset;
        const prevTier = loc.slabTierSize;
        const smallStreakThreshold =
          this._subSlabMidSize > 0
            ? DEFAULT_LOCALITY_RANDOM_DOWNGRADE_STREAK + 1
            : DEFAULT_LOCALITY_RANDOM_DOWNGRADE_STREAK;
        if (
          this._subSlabMidSize > 0 &&
          loc.slabTierSize > this._subSlabMidSize &&
          (loc.randStreak >= DEFAULT_LOCALITY_RANDOM_DOWNGRADE_STREAK || loc.localityEwma < 640)
        ) {
          loc.slabTierSize = this._subSlabMidSize;
        } else if (
          this._subSlabSmallSize > 0 &&
          loc.slabTierSize > this._subSlabSmallSize &&
          (loc.randStreak >= smallStreakThreshold || loc.localityEwma < 450)
        ) {
          loc.slabTierSize = this._subSlabSmallSize;
        }
        if (loc.slabTierSize < prevTier) {
          this._stats.adaptiveSlabDowngrades += 1;
          if (this._prefetchWaitQueue.length > 0) {
            this._cancelQueuedPrefetchesForUrl(url);
          }
        }
      }

      loc.lastOffset = offset;
      loc.lastEndOffset = endOffset;
      return loc.slabTierSize;
    }

    _resolveEffectiveSlabSizeForRead(url, offset, effectiveLen) {
      const tierSize = this._observeLocality(url, offset, effectiveLen);
      if (
        !this._isAdaptiveSubSlabEnabled() ||
        isVideoStreamPath(url) ||
        tierSize >= this.slabSize
      ) {
        return this.slabSize;
      }
      // Never fetch smaller than the requested read (clamped to max slabSize), aligned to valid slab tiers.
      if (effectiveLen <= tierSize) {
        return tierSize;
      }
      if (this._subSlabMidSize > 0 && effectiveLen <= this._subSlabMidSize) {
        return this._subSlabMidSize;
      }
      return this.slabSize;
    }

    getUrlLocality(url) {
      const loc = this._urlLocality.get(url);
      if (!loc) {
        return null;
      }
      return {
        slabTierSize: loc.slabTierSize,
        seqStreak: loc.seqStreak,
        randStreak: loc.randStreak,
        seqHits: loc.seqHits,
        randMisses: loc.randMisses,
        localityEwma: loc.localityEwma,
      };
    }

    _indexChunkKey(key) {
      const sep = key.lastIndexOf('::');
      if (sep <= 0) return;
      const idx = Number(key.slice(sep + 2));
      if (!Number.isInteger(idx) || idx < 0) return;
      const url = key.slice(0, sep);
      let urlKeys = this._urlChunkKeys.get(url);
      if (urlKeys === undefined) {
        urlKeys = new Map();
        this._urlChunkKeys.set(url, urlKeys);
      }
      urlKeys.set(idx, key);
    }

    _unindexChunkKey(key) {
      const sep = key.lastIndexOf('::');
      if (sep <= 0) return;
      const url = key.slice(0, sep);
      const urlKeys = this._urlChunkKeys.get(url);
      if (urlKeys === undefined) return;
      const idx = Number(key.slice(sep + 2));
      if (Number.isInteger(idx)) {
        urlKeys.delete(idx);
        if (urlKeys.size === 0) {
          this._urlChunkKeys.delete(url);
        }
      }
    }

    _indexSlabKey(key) {
      const subSep = key.lastIndexOf('::sub::');
      if (subSep > 0) {
        const rest = key.slice(subSep + 7);
        const midSep = rest.indexOf('::');
        if (midSep <= 0) return;
        const unitSize = Number(rest.slice(0, midSep));
        const idx = Number(rest.slice(midSep + 2));
        if (!Number.isInteger(unitSize) || unitSize <= 0 || !Number.isInteger(idx) || idx < 0) {
          return;
        }
        const url = key.slice(0, subSep);
        let subEntry = this._urlSubSlabKeys.get(url);
        if (subEntry === undefined) {
          subEntry = { mid: null, small: null };
          this._urlSubSlabKeys.set(url, subEntry);
        }
        const isMid = unitSize === this._subSlabMidSize && this._subSlabMidSize > 0;
        let map = isMid ? subEntry.mid : subEntry.small;
        if (map === null) {
          map = new Map();
          if (isMid) {
            subEntry.mid = map;
          } else {
            subEntry.small = map;
          }
        }
        if (!map.has(idx)) {
          this._subSlabCount += 1;
        }
        map.set(idx, key);
        return;
      }
      const sep = key.lastIndexOf('::slab::');
      if (sep <= 0) return;
      const idx = Number(key.slice(sep + 8));
      if (!Number.isInteger(idx) || idx < 0) return;
      const url = key.slice(0, sep);
      let urlKeys = this._urlSlabKeys.get(url);
      if (urlKeys === undefined) {
        urlKeys = new Map();
        this._urlSlabKeys.set(url, urlKeys);
      }
      urlKeys.set(idx, key);
    }

    _unindexSlabKey(key) {
      const subSep = key.lastIndexOf('::sub::');
      if (subSep > 0) {
        const rest = key.slice(subSep + 7);
        const midSep = rest.indexOf('::');
        if (midSep <= 0) return;
        const unitSize = Number(rest.slice(0, midSep));
        const idx = Number(rest.slice(midSep + 2));
        if (!Number.isInteger(unitSize) || !Number.isInteger(idx)) return;
        const url = key.slice(0, subSep);
        const subEntry = this._urlSubSlabKeys.get(url);
        if (subEntry === undefined) return;
        const isMid = unitSize === this._subSlabMidSize && this._subSlabMidSize > 0;
        const map = isMid ? subEntry.mid : subEntry.small;
        if (map !== null && map.delete(idx)) {
          this._subSlabCount = Math.max(0, this._subSlabCount - 1);
          if (map.size === 0) {
            if (isMid) {
              subEntry.mid = null;
            } else {
              subEntry.small = null;
            }
          }
          if (subEntry.mid === null && subEntry.small === null) {
            this._urlSubSlabKeys.delete(url);
          }
        }
        return;
      }
      const sep = key.lastIndexOf('::slab::');
      if (sep <= 0) return;
      const url = key.slice(0, sep);
      const urlKeys = this._urlSlabKeys.get(url);
      if (urlKeys === undefined) return;
      const idx = Number(key.slice(sep + 8));
      if (Number.isInteger(idx)) {
        urlKeys.delete(idx);
        if (urlKeys.size === 0) {
          this._urlSlabKeys.delete(url);
        }
      }
    }

    _evictCoveredSubSlabs(url, slabStart, unitSize) {
      if (this._urlSubSlabKeys.size === 0) {
        return;
      }
      const subEntry = this._urlSubSlabKeys.get(url);
      if (subEntry === undefined) {
        return;
      }
      const midSize = this._subSlabMidSize;
      if (unitSize === this.slabSize && midSize > 0 && subEntry.mid !== null && subEntry.mid.size > 0) {
        const firstMid = Math.floor(slabStart / midSize);
        const lastMid = Math.floor((slabStart + unitSize - 1) / midSize);
        for (let m = firstMid; m <= lastMid; m += 1) {
          const k = subEntry.mid ? subEntry.mid.get(m) : undefined;
          if (k !== undefined) {
            this._deleteSlabInternal(k, false);
          }
        }
      }
      const smallSize = this._subSlabSmallSize;
      if (
        (unitSize === this.slabSize || (midSize > 0 && unitSize === midSize)) &&
        smallSize > 0 &&
        subEntry.small !== null &&
        subEntry.small.size > 0
      ) {
        const firstSmall = Math.floor(slabStart / smallSize);
        const lastSmall = Math.floor((slabStart + unitSize - 1) / smallSize);
        for (let s = firstSmall; s <= lastSmall; s += 1) {
          const k = subEntry.small ? subEntry.small.get(s) : undefined;
          if (k !== undefined) {
            this._deleteSlabInternal(k, false);
          }
        }
      }
    }

    _isSlabModeEnabled() {
      return this.slabSize > 0 && this.slabMaxBytes >= this.slabSize;
    }

    _applyAdaptiveTierBudgets(rawTotalCap) {
      const totalCap = Math.max(this.chunkSize * 4, rawTotalCap);
      const minSlabReserve = Math.min(
        totalCap,
        totalCap >= this.slabSize * 4 ? this.slabSize * 2 : this.slabSize,
      );
      const maxChunkShare = Math.max(0, totalCap - minSlabReserve);
      const desiredChunkShare = Math.min(
        64 * 1024 * 1024,
        Math.max(this.chunkSize * 4, Math.floor(totalCap / 3)),
      );
      const chunkShare =
        maxChunkShare >= this.chunkSize * 4
          ? Math.min(maxChunkShare, desiredChunkShare)
          : maxChunkShare;
      this.maxBytes = chunkShare;
      this.slabMaxBytes = Math.max(this.slabSize, totalCap - chunkShare);
    }

    _isSharedBudgetActive() {
      return Boolean(
        this._adaptiveSlabPolicy &&
          this._isSlabModeEnabled() &&
          this.maxBytes > 0 &&
          this.slabMaxBytes >= this.slabSize,
      );
    }

    _getSharedRamBudgetBytes() {
      return this.maxBytes + this.slabMaxBytes;
    }

    _shouldWriteThroughChunkOpfsL2() {
      if (this._explicitOpfsL2WriteChunks !== null) {
        return this._explicitOpfsL2WriteChunks;
      }
      // When slab mode is active (including adaptiveSlabSizing), only persist coarse slabs
      // (e.g. 2 MiB) to OPFS L2 so random 64 KiB chunk reads do not create thousands of tiny
      // NTFS files with per-file FlushFileBuffers(). Warm 64 KiB reads still hit persisted
      // covering 2 MiB slabs via _tryReadOpfsL2. Chunk-only caches (slabCacheEnabled: false)
      // continue persisting chunks normally.
      return !this._isSlabModeEnabled();
    }

    _isSlruEnabled() {
      const minSlabs = Math.max(SLRU_MIN_SLABS, (this.prefetchAheadSlabs || 0) + 2);
      return this.slabSize > 0 && Math.floor(this.slabMaxBytes / this.slabSize) >= minSlabs;
    }

    _protectedSlabBudgetBytes() {
      const probationReserve = Math.max(1, (this.prefetchAheadSlabs || 0) + 1) * this.slabSize;
      const maxProtected = Math.max(this.slabSize, this.slabMaxBytes - probationReserve);
      return Math.min(maxProtected, Math.max(this.slabSize, Math.floor(this.slabMaxBytes * 0.75)));
    }

    _setFileFingerprintBounded(pathKey, record) {
      if (this._fileFingerprints.has(pathKey)) {
        this._fileFingerprints.delete(pathKey);
      } else {
        while (this._fileFingerprints.size >= MAX_FILE_FINGERPRINTS) {
          const oldest = this._fileFingerprints.keys().next().value;
          if (oldest === undefined) break;
          this._fileFingerprints.delete(oldest);
        }
      }
      this._fileFingerprints.set(pathKey, record);
    }

    warmOpfsIndex() {
      return this._opfsStore ? this._opfsStore.warmIndex() : Promise.resolve(null);
    }

    setOpfsL2(store) {
      if (this._opfsStore) {
        this._opfsStore.setOpfsL2(store);
      }
    }

    setOpfsCache(opfsCache) {
      if (this._opfsStore) {
        this._opfsStore.setOpfsCache(opfsCache);
      }
    }

    setOpfsDir(opfsDir) {
      if (this._opfsStore) {
        this._opfsStore.setOpfsDir(opfsDir);
      }
    }

    _getOpfsL2Backend() {
      return this._opfsStore ? this._opfsStore.getBackend() : null;
    }

    _hasOpfsL2ForUrl(url) {
      if (!this._opfsStore) return false;
      this._opfsStore.opfsL2Allowlist = this.opfsL2Allowlist;
      return this._opfsStore.hasBackendForUrl(url);
    }

    _tryReadOpfsL2(url, offset, unitLength, knownSize) {
      if (!this._opfsStore) return Promise.resolve(null);
      this._opfsStore.opfsL2Allowlist = this.opfsL2Allowlist;
      return this._opfsStore.tryRead(url, offset, unitLength, knownSize);
    }

    _maybeWriteThroughOpfsL2(url, offset, unitLength, bytes) {
      if (!this._opfsStore) return false;
      this._opfsStore.opfsL2Allowlist = this.opfsL2Allowlist;
      return this._opfsStore.maybeWriteThrough(url, offset, unitLength, bytes);
    }

    _writeOpfsDirOnce(store, fileName, bytes) {
      return this._opfsStore ? this._opfsStore.writeDirOnce(store, fileName, bytes) : Promise.resolve(false);
    }

    flushOpfsL2Writes() {
      return this._opfsStore ? this._opfsStore.flushWrites() : Promise.resolve();
    }

    _evictUrlFromMemory(url) {
      const slabKeys = this._urlSlabKeys.get(url);
      if (slabKeys !== undefined && slabKeys.size > 0) {
        for (const key of slabKeys.values()) {
          this._deleteSlabInternal(key, false);
        }
      }
      const subEntry = this._urlSubSlabKeys.get(url);
      if (subEntry !== undefined) {
        if (subEntry.mid !== null && subEntry.mid.size > 0) {
          for (const key of Array.from(subEntry.mid.values())) {
            this._deleteSlabInternal(key, false);
          }
        }
        if (subEntry.small !== null && subEntry.small.size > 0) {
          for (const key of Array.from(subEntry.small.values())) {
            this._deleteSlabInternal(key, false);
          }
        }
      }
      const chunkKeys = this._urlChunkKeys.get(url);
      if (chunkKeys !== undefined && chunkKeys.size > 0) {
        for (const key of chunkKeys.values()) {
          const bytes = this._chunks.get(key);
          if (bytes !== undefined) {
            this._chunks.delete(key);
            if (this._chunkMruKey === key) {
              this._chunkMruKey = null;
            }
            this._unindexChunkKey(key);
            this._bytesCached = Math.max(0, this._bytesCached - bytes.byteLength);
          }
        }
      }
    }

    _evictNormalizedPathFromMemory(normalizedPath) {
      const targetLower = typeof normalizedPath === 'string' ? normalizedPath.toLowerCase() : '';
      for (const key of this._slabs.keys()) {
        const sep = key.indexOf('::');
        const keyUrl = sep >= 0 ? key.slice(0, sep) : key;
        const keyNorm = callNormalizeOpfsPath(keyUrl);
        const keyLower = keyNorm ? keyNorm.toLowerCase() : '';
        if (
          keyLower === targetLower ||
          (keyLower && basenameOfPath(keyLower) === targetLower)
        ) {
          this._deleteSlabInternal(key, false);
        }
      }
      for (const [key, bytes] of this._chunks.entries()) {
        const sep = key.indexOf('::');
        const keyUrl = sep >= 0 ? key.slice(0, sep) : key;
        const keyNorm = callNormalizeOpfsPath(keyUrl);
        const keyLower = keyNorm ? keyNorm.toLowerCase() : '';
        if (
          keyLower === targetLower ||
          (keyLower && basenameOfPath(keyLower) === targetLower)
        ) {
          this._chunks.delete(key);
          if (this._chunkMruKey === key) {
            this._chunkMruKey = null;
          }
          this._unindexChunkKey(key);
          this._bytesCached = Math.max(0, this._bytesCached - bytes.byteLength);
        }
      }
      if (this._opfsStore) {
        this._opfsStore.evictQueuedForNormalizedPath(normalizedPath);
      }
    }

    setFileFingerprint(urlOrPath, fingerprintOrMeta) {
      const normPath = callNormalizeOpfsPath(urlOrPath);
      if (!normPath) {
        return null;
      }
      const pathKey = normPath.toLowerCase();
      const nextFp = callBuildFileFingerprint(fingerprintOrMeta);
      const prevRec = this._fileFingerprints.get(pathKey) || null;
      let metaSize = null;
      let metaEtag = null;
      if (fingerprintOrMeta && typeof fingerprintOrMeta === 'object') {
        const rawSize =
          fingerprintOrMeta.fileSize !== undefined
            ? fingerprintOrMeta.fileSize
            : fingerprintOrMeta.size;
        if (Number.isSafeInteger(rawSize) && rawSize >= 0) {
          metaSize = rawSize;
        }
        if (typeof fingerprintOrMeta.etag === 'string' && fingerprintOrMeta.etag.trim()) {
          metaEtag = fingerprintOrMeta.etag.trim();
        }
      }
      if (metaSize === null && nextFp !== null) {
        metaSize = callParseSizeFromFingerprint(nextFp);
      }

      if (nextFp === null) {
        this._fileFingerprints.delete(pathKey);
      } else {
        this._setFileFingerprintBounded(pathKey, {
          fp: nextFp,
          explicit: true,
          size: metaSize,
          etag: metaEtag,
        });
      }

      if (prevRec && prevRec.fp && prevRec.fp !== nextFp) {
        this._evictNormalizedPathFromMemory(normPath);
        for (const [metaUrl, meta] of Array.from(this._fileMeta.entries())) {
          const metaNorm = callNormalizeOpfsPath(metaUrl);
          if (metaNorm && metaNorm.toLowerCase() === pathKey) {
            this._fileMeta.set(metaUrl, {
              size: metaSize !== null ? metaSize : meta.size,
              etag: metaEtag !== null ? metaEtag : null,
              fileFingerprint: nextFp,
            });
          }
        }
        if (nextFp !== null && this._opfsStore && this._opfsStore.getBackend()) {
          this._opfsStore.enqueueInvalidation(normPath, nextFp, { countIfNoReport: true });
        }
      }
      return nextFp;
    }

    getFileFingerprint(urlOrPath) {
      if (typeof urlOrPath !== 'string' || urlOrPath.length === 0) {
        return null;
      }
      const meta = this._fileMeta.get(urlOrPath);
      if (meta && meta.fileFingerprint) {
        return meta.fileFingerprint;
      }
      const normPath = callNormalizeOpfsPath(urlOrPath);
      if (!normPath) {
        return null;
      }
      const pathKey = normPath.toLowerCase();
      const direct = this._fileFingerprints.get(pathKey);
      if (direct && direct.fp) {
        return direct.fp;
      }
      const base = basenameOfPath(pathKey);
      if (base !== pathKey) {
        const byBase = this._fileFingerprints.get(base);
        if (byBase && byBase.fp) {
          return byBase.fp;
        }
      }
      return null;
    }

    _lookupSeededFingerprintRecord(url) {
      const normPath = callNormalizeOpfsPath(url);
      if (!normPath) {
        return null;
      }
      const pathKey = normPath.toLowerCase();
      const direct = this._fileFingerprints.get(pathKey);
      if (direct) {
        return { normPath, pathKey, record: direct };
      }
      const base = basenameOfPath(pathKey);
      if (base !== pathKey) {
        const byBase = this._fileFingerprints.get(base);
        if (byBase) {
          return { normPath, pathKey, record: byBase };
        }
      }
      return { normPath, pathKey, record: null };
    }

    _touchMeta(url) {
      const meta = this._fileMeta.get(url);
      if (meta === undefined) {
        return null;
      }
      if (url !== this._fileMetaMruUrl) {
        this._fileMeta.delete(url);
        this._fileMeta.set(url, meta);
        this._fileMetaMruUrl = url;
      }
      return meta;
    }

    setFileMetadata(url, size, etag = undefined) {
      if (typeof url !== 'string' || url.length === 0) {
        return;
      }
      const cleanSize = Number.isSafeInteger(size) && size >= 0 ? size : null;
      const cleanEtag =
        typeof etag === 'string' && etag.trim().length > 0 ? etag.trim() : null;
      const existing = this._fileMeta.get(url);
      const nextSize = cleanSize !== null ? cleanSize : existing ? existing.size : null;
      const nextEtag =
        etag !== undefined ? cleanEtag : existing ? existing.etag || null : null;
      const seeded = this._lookupSeededFingerprintRecord(url);
      const seededFp = seeded && seeded.record ? seeded.record.fp : null;
      const derivedFp =
        nextEtag !== null
          ? callBuildFileFingerprint(nextSize, nextEtag)
          : existing && existing.fileFingerprint
            ? existing.fileFingerprint
            : seededFp;

      if (existing) {
        if (url !== this._fileMetaMruUrl) {
          this._fileMeta.delete(url);
        }
      } else if (this._fileMeta.size >= this.metadataMaxEntries) {
        const oldestUrl = this._fileMeta.keys().next().value;
        if (oldestUrl !== undefined) {
          this._fileMeta.delete(oldestUrl);
          if (this._fileMetaMruUrl === oldestUrl) {
            this._fileMetaMruUrl = null;
          }
        }
      }
      this._fileMeta.set(url, {
        size: nextSize,
        etag: nextEtag,
        fileFingerprint: derivedFp || null,
      });
      this._fileMetaMruUrl = url;
      // A confirmed existing file clears any stale negative entry.
      this._negativeCache.delete(url);
    }

    _recordObservedHttpMeta(url, totalSize, etag) {
      if (typeof url !== 'string' || url.length === 0) {
        return null;
      }
      const validSize = Number.isSafeInteger(totalSize) && totalSize >= 0 ? totalSize : null;
      const validTag = typeof etag === 'string' && etag.trim().length > 0 ? etag.trim() : null;
      const existing = this._fileMeta.get(url) || null;
      const seededLookup = this._lookupSeededFingerprintRecord(url);
      const normPath = seededLookup ? seededLookup.normPath : null;
      const pathKey = seededLookup ? seededLookup.pathKey : null;
      const seededRec = seededLookup ? seededLookup.record : null;

      const prevSize = existing ? existing.size : seededRec ? seededRec.size : null;
      const prevEtag = existing ? existing.etag : seededRec ? seededRec.etag : null;
      const prevFp = existing
        ? existing.fileFingerprint
        : seededRec
          ? seededRec.fp
          : null;
      const hadExplicitFp = Boolean(seededRec && seededRec.explicit);

      const nextSize = validSize !== null ? validSize : prevSize;
      const nextEtag = validTag !== null ? validTag : prevEtag;

      let nextFp = null;
      if (this.opfsL2RequireEtag) {
        nextFp = nextEtag !== null ? callBuildFileFingerprint(nextSize, nextEtag) : null;
      } else {
        nextFp = callBuildFileFingerprint(nextSize, nextEtag);
      }

      const sizeChanged = prevSize !== null && validSize !== null && prevSize !== validSize;
      const etagChanged = prevEtag !== null && validTag !== null && prevEtag !== validTag;
      const explicitFpMismatch =
        hadExplicitFp && prevFp !== null && nextFp !== null && prevFp !== nextFp;

      if (existing) {
        if (url !== this._fileMetaMruUrl) {
          this._fileMeta.delete(url);
        }
      } else if (this._fileMeta.size >= this.metadataMaxEntries) {
        const oldestUrl = this._fileMeta.keys().next().value;
        if (oldestUrl !== undefined) {
          this._fileMeta.delete(oldestUrl);
          if (this._fileMetaMruUrl === oldestUrl) {
            this._fileMetaMruUrl = null;
          }
        }
      }
      this._fileMeta.set(url, {
        size: nextSize,
        etag: nextEtag,
        fileFingerprint: nextFp,
      });
      this._fileMetaMruUrl = url;
      this._negativeCache.delete(url);

      if (pathKey && nextFp !== null) {
        this._setFileFingerprintBounded(pathKey, {
          fp: nextFp,
          explicit: hadExplicitFp && !explicitFpMismatch,
          size: nextSize,
          etag: nextEtag,
        });
      }

      if (sizeChanged || etagChanged || explicitFpMismatch) {
        this._evictUrlFromMemory(url);
        if (normPath && pathKey && nextFp !== null && this._hasOpfsL2ForUrl(url)) {
          this._opfsStore.markValidatedFingerprint(pathKey, nextFp);
          this._opfsStore.enqueueInvalidation(normPath, nextFp, { countIfNoReport: true });
        }
      } else if (
        normPath &&
        pathKey &&
        nextFp !== null &&
        this._hasOpfsL2ForUrl(url) &&
        this._opfsStore.getValidatedFingerprint(pathKey) !== nextFp
      ) {
        this._opfsStore.markValidatedFingerprint(pathKey, nextFp);
        this._opfsStore.enqueueInvalidation(normPath, nextFp, { countIfNoReport: false });
      }

      return nextFp;
    }

    getFileMetadata(url) {
      const meta = this._touchMeta(url);
      return meta
        ? {
            size: meta.size,
            etag: meta.etag || null,
            fileFingerprint: meta.fileFingerprint || null,
          }
        : null;
    }

    getFileSize(url) {
      const meta = this._fileMeta.get(url);
      return meta && Number.isSafeInteger(meta.size) ? meta.size : null;
    }

    _getNegative(url) {
      const entry = this._negativeCache.get(url);
      if (!entry) {
        return null;
      }
      if (this.negativeCacheTtlMs <= 0 || this._now() >= entry.expiresAt) {
        this._negativeCache.delete(url);
        return null;
      }
      // Refresh LRU position on active negative hit.
      this._negativeCache.delete(url);
      this._negativeCache.set(url, entry);
      return entry;
    }

    _putNegative(url, errno, status) {
      if (this.negativeCacheTtlMs <= 0 || this.negativeCacheMaxEntries <= 0) {
        return;
      }
      if (this._negativeCache.has(url)) {
        this._negativeCache.delete(url);
      } else if (this._negativeCache.size >= this.negativeCacheMaxEntries) {
        const oldestUrl = this._negativeCache.keys().next().value;
        if (oldestUrl !== undefined) {
          this._negativeCache.delete(oldestUrl);
        }
      }
      this._negativeCache.set(url, {
        errno,
        status,
        expiresAt: this._now() + this.negativeCacheTtlMs,
      });
    }

    _touchChunkHit(key, bytes) {
      if (key !== this._chunkMruKey) {
        this._chunks.delete(key);
        this._chunks.set(key, bytes);
        this._chunkMruKey = key;
      }
      return bytes;
    }

    _touchChunk(key) {
      const bytes = this._chunks.get(key);
      if (bytes === undefined) {
        return null;
      }
      return this._touchChunkHit(key, bytes);
    }

    _evictOneChunk() {
      const oldestKey = this._chunks.keys().next().value;
      if (oldestKey === undefined) {
        return 0;
      }
      const oldestBytes = this._chunks.get(oldestKey);
      this._chunks.delete(oldestKey);
      if (this._chunkMruKey === oldestKey) {
        this._chunkMruKey = null;
      }
      this._unindexChunkKey(oldestKey);
      const len = oldestBytes ? oldestBytes.byteLength : 0;
      this._bytesCached = Math.max(0, this._bytesCached - len);
      this._stats.evictions += 1;
      return len;
    }

    _putChunk(key, bytes) {
      if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
        return;
      }
      // Always store a tightly-sized owned Uint8Array so evicting one chunk
      // never leaves a larger coalesced ArrayBuffer pinned in memory.
      const owned =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes
          : bytes.slice();

      const existing = this._chunks.get(key);
      if (existing !== undefined) {
        this._bytesCached -= existing.byteLength;
        this._chunks.delete(key);
        if (this._chunkMruKey === key) {
          this._chunkMruKey = null;
        }
        this._unindexChunkKey(key);
      }

      const sharedBudget = this._isSharedBudgetActive() ? this._getSharedRamBudgetBytes() : 0;
      const effectiveChunkCap = sharedBudget > 0 ? sharedBudget : this.maxBytes;
      if (this.maxBytes <= 0 || owned.byteLength > effectiveChunkCap) {
        return;
      }

      if (sharedBudget > 0) {
        while (this._bytesCached + this._slabBytesCached + owned.byteLength > sharedBudget) {
          if (this._slabBytesCached > this.slabMaxBytes && this._slabs.size > 0) {
            const freed = this._evictOneSlab();
            if (freed <= 0) break;
          } else if (this._chunks.size > 0) {
            const freed = this._evictOneChunk();
            if (freed <= 0) break;
          } else if (this._slabs.size > 0) {
            const freed = this._evictOneSlab();
            if (freed <= 0) break;
          } else {
            break;
          }
        }
      } else {
        while (this._bytesCached + owned.byteLength > this.maxBytes && this._chunks.size > 0) {
          const freed = this._evictOneChunk();
          if (freed <= 0) break;
        }
      }

      this._chunks.set(key, owned);
      this._chunkMruKey = key;
      this._indexChunkKey(key);
      this._bytesCached += owned.byteLength;
    }

    _recordPrefetchWaste(slabKey) {
      const sep = slabKey.indexOf('::slab::');
      if (sep <= 0) return;
      const url = slabKey.slice(0, sep);
      const rec = this._urlPrefetchBackoff.get(url) || { consecutiveWastes: 0, suppressReads: 0 };
      rec.consecutiveWastes = Math.min(rec.consecutiveWastes + 1, 16);
      // After 2 consecutive wasted prefetches on the same URL, back off speculative prefetch briefly.
      if (rec.consecutiveWastes >= 2) {
        rec.suppressReads = Math.min(64, 1 << Math.min(rec.consecutiveWastes, 6));
      }
      this._urlPrefetchBackoff.delete(url);
      if (this._urlPrefetchBackoff.size >= MAX_STREAM_TRACKER_ENTRIES) {
        const oldest = this._urlPrefetchBackoff.keys().next().value;
        if (oldest !== undefined) {
          this._urlPrefetchBackoff.delete(oldest);
        }
      }
      this._urlPrefetchBackoff.set(url, rec);
    }

    _recordPrefetchConsumed(slabKey) {
      const sep = slabKey.indexOf('::slab::');
      if (sep <= 0) return;
      const url = slabKey.slice(0, sep);
      if (this._urlPrefetchBackoff.has(url)) {
        this._urlPrefetchBackoff.delete(url);
      }
    }

    _deleteSlabInternal(key, countEviction = false) {
      const bytes = this._slabs.get(key);
      if (!bytes) {
        return 0;
      }
      const len = bytes.byteLength;
      this._slabs.delete(key);
      if (this._slabMruKey === key) {
        this._slabMruKey = null;
      }
      this._unindexSlabKey(key);
      this._slabBytesCached = Math.max(0, this._slabBytesCached - len);
      if (this._probationSlabs.delete(key)) {
        if (this._probationSlabMruKey === key) {
          this._probationSlabMruKey = null;
        }
        this._probationSlabBytes = Math.max(0, this._probationSlabBytes - len);
      }
      if (this._protectedSlabs.delete(key)) {
        if (this._protectedSlabMruKey === key) {
          this._protectedSlabMruKey = null;
        }
        this._protectedSlabBytes = Math.max(0, this._protectedSlabBytes - len);
      }
      this._slabLastSwitch.delete(key);
      if (this._prefetchedSlabKeys.delete(key) && countEviction) {
        this._stats.slabPrefetchWasted += 1;
        this._recordPrefetchWaste(key);
      }
      if (countEviction) {
        this._stats.slabEvictions += 1;
      }
      return len;
    }

    _evictOneSlab() {
      let victimKey;
      if (this._isSlruEnabled()) {
        if (this._probationSlabs.size > 0) {
          victimKey = this._probationSlabs.keys().next().value;
        } else if (this._protectedSlabs.size > 0) {
          victimKey = this._protectedSlabs.keys().next().value;
        } else {
          victimKey = this._slabs.keys().next().value;
        }
      } else {
        victimKey = this._slabs.keys().next().value;
      }
      if (victimKey === undefined) {
        return 0;
      }
      return this._deleteSlabInternal(victimKey, true);
    }

    _touchSlabHit(key, bytes) {
      if (key !== this._slabMruKey) {
        this._slabs.delete(key);
        this._slabs.set(key, bytes);
        this._slabMruKey = key;
      }

      const switched = key !== this._lastAccessedSlabKey;
      if (switched) {
        this._slabSwitchCount += 1;
        this._lastAccessedSlabKey = key;
      }

      if (!this._isSlruEnabled()) {
        if (switched) {
          this._slabLastSwitch.set(key, this._slabSwitchCount);
        }
        return bytes;
      }

      if (this._protectedSlabs.has(key)) {
        if (key !== this._protectedSlabMruKey) {
          this._protectedSlabs.delete(key);
          this._protectedSlabs.set(key, bytes);
          this._protectedSlabMruKey = key;
        }
        if (switched) {
          this._slabLastSwitch.set(key, this._slabSwitchCount);
        }
        return bytes;
      }

      if (this._probationSlabs.has(key)) {
        const prevSwitch = this._slabLastSwitch.get(key);
        const isFirstDemandConsume = this._prefetchedSlabKeys.has(key) || prevSwitch === undefined;
        // Require a genuine second demand use with reuse distance >= 2 slab switches before
        // promoting Probation -> Protected. Unconsumed prefetched slabs (first demand hit) and
        // consecutive 64 KiB reads inside the same 2 MiB slab never promote, preventing
        // sequential level/video scans from polluting Protected hot shader slabs.
        if (!isFirstDemandConsume && switched && this._slabSwitchCount - prevSwitch >= 2) {
          this._probationSlabs.delete(key);
          if (this._probationSlabMruKey === key) {
            this._probationSlabMruKey = null;
          }
          this._probationSlabBytes = Math.max(0, this._probationSlabBytes - bytes.byteLength);
          this._protectedSlabs.set(key, bytes);
          this._protectedSlabMruKey = key;
          this._protectedSlabBytes += bytes.byteLength;
          this._slabLastSwitch.set(key, this._slabSwitchCount);
          this._stats.slabProtectedPromotions += 1;

          const protectedBudget = this._protectedSlabBudgetBytes();
          while (this._protectedSlabBytes > protectedBudget && this._protectedSlabs.size > 1) {
            const demotedKey = this._protectedSlabs.keys().next().value;
            if (demotedKey === undefined) break;
            const demotedBytes = this._protectedSlabs.get(demotedKey);
            this._protectedSlabs.delete(demotedKey);
            if (this._protectedSlabMruKey === demotedKey) {
              this._protectedSlabMruKey = null;
            }
            this._protectedSlabBytes = Math.max(
              0,
              this._protectedSlabBytes - demotedBytes.byteLength,
            );
            this._probationSlabs.set(demotedKey, demotedBytes);
            this._probationSlabMruKey = demotedKey;
            this._probationSlabBytes += demotedBytes.byteLength;
            this._slabLastSwitch.set(demotedKey, this._slabSwitchCount);
          }
        } else {
          if (key !== this._probationSlabMruKey) {
            this._probationSlabs.delete(key);
            this._probationSlabs.set(key, bytes);
            this._probationSlabMruKey = key;
          }
          if (switched || isFirstDemandConsume) {
            this._slabLastSwitch.set(key, this._slabSwitchCount);
          }
        }
      } else {
        // Entry was inserted before SLRU became active; place in Probation.
        this._probationSlabs.set(key, bytes);
        this._probationSlabMruKey = key;
        this._probationSlabBytes += bytes.byteLength;
        this._slabLastSwitch.set(key, this._slabSwitchCount);
      }

      return bytes;
    }

    _touchSlab(key) {
      const bytes = this._slabs.get(key);
      if (bytes === undefined) {
        return null;
      }
      return this._touchSlabHit(key, bytes);
    }

    _putSlab(key, bytes, options = {}) {
      if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
        return;
      }
      const isPrefetch = Boolean(options && options.isPrefetch);
      const owned =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes
          : bytes.slice();

      if (this._slabs.has(key)) {
        this._deleteSlabInternal(key, false);
      }

      const sharedBudget = this._isSharedBudgetActive() ? this._getSharedRamBudgetBytes() : 0;
      const effectiveSlabCap = sharedBudget > 0 ? sharedBudget : this.slabMaxBytes;
      if (this.slabMaxBytes <= 0 || owned.byteLength > effectiveSlabCap) {
        return;
      }

      if (sharedBudget > 0) {
        while (this._bytesCached + this._slabBytesCached + owned.byteLength > sharedBudget) {
          if (this._bytesCached > this.maxBytes && this._chunks.size > 0) {
            const freed = this._evictOneChunk();
            if (freed <= 0) break;
          } else if (this._slabs.size > 0) {
            const freed = this._evictOneSlab();
            if (freed <= 0) break;
          } else if (this._chunks.size > 0) {
            const freed = this._evictOneChunk();
            if (freed <= 0) break;
          } else {
            break;
          }
        }
      } else {
        while (
          this._slabBytesCached + owned.byteLength > this.slabMaxBytes &&
          this._slabs.size > 0
        ) {
          const freed = this._evictOneSlab();
          if (freed <= 0) break;
        }
      }

      if (!isPrefetch && key !== this._lastAccessedSlabKey) {
        this._slabSwitchCount += 1;
        this._lastAccessedSlabKey = key;
      }

      this._slabs.set(key, owned);
      this._slabMruKey = key;
      this._indexSlabKey(key);
      this._slabBytesCached += owned.byteLength;
      if (this._isSlruEnabled()) {
        const protectHeader = Boolean(options && options.protectHeader);
        if (
          !isPrefetch &&
          protectHeader &&
          this._protectedSlabBytes + owned.byteLength <= this._protectedSlabBudgetBytes()
        ) {
          this._protectedSlabs.set(key, owned);
          this._protectedSlabMruKey = key;
          this._protectedSlabBytes += owned.byteLength;
          this._stats.slabProtectedPromotions += 1;
        } else {
          this._probationSlabs.set(key, owned);
          this._probationSlabMruKey = key;
          this._probationSlabBytes += owned.byteLength;
        }
      }
      // Only demand-inserted slabs record an initial demand switch epoch; prefetched slabs wait
      // until their first demand read before becoming eligible for Protected promotion.
      if (isPrefetch) {
        this._slabLastSwitch.delete(key);
      } else {
        this._slabLastSwitch.set(key, this._slabSwitchCount);
      }
    }

    trimToBytes(targetSlabBytes, options = {}) {
      const target =
        Number.isFinite(targetSlabBytes) && targetSlabBytes >= 0
          ? Math.floor(targetSlabBytes)
          : 0;
      const dropQueuedOpfsWrites = Boolean(options && options.dropQueuedOpfsWrites);
      const trimChunks = options && options.trimChunks !== false;
      let bytesFreed = 0;
      let slabsEvicted = 0;
      let chunksEvicted = 0;
      let queuedWritesDropped = 0;

      // 1. Evict unconsumed prefetched slabs first (zero cost to active working set).
      if (this._slabBytesCached > target && this._prefetchedSlabKeys.size > 0) {
        for (const key of this._prefetchedSlabKeys) {
          if (this._slabBytesCached <= target) break;
          if (!this._slabs.has(key)) {
            this._prefetchedSlabKeys.delete(key);
            continue;
          }
          const freed = this._deleteSlabInternal(key, true);
          if (freed > 0) {
            bytesFreed += freed;
            slabsEvicted += 1;
          }
        }
      }

      // 2. Evict Probation slabs before Protected slabs (or oldest LRU when SLRU is inactive).
      while (this._slabBytesCached > target && this._slabs.size > 0) {
        const freed = this._evictOneSlab();
        if (freed <= 0) break;
        bytesFreed += freed;
        slabsEvicted += 1;
      }

      // 3. Optionally trim legacy / adaptive chunk cache when present.
      if (trimChunks && this._chunks.size > 0) {
        const chunkTarget = target === 0 ? 0 : Math.min(this._bytesCached, target);
        while (this._bytesCached > chunkTarget && this._chunks.size > 0) {
          const len = this._evictOneChunk();
          if (len <= 0) break;
          bytesFreed += len;
          chunksEvicted += 1;
        }
      }

      // 4. Optionally drop queued (not yet active) OPFS L2 write payloads under severe pressure.
      if (dropQueuedOpfsWrites && this._opfsStore && this._opfsStore.pendingWriteCount > 0) {
        const dropped = this._opfsStore.dropQueuedWrites();
        queuedWritesDropped = dropped.dropped;
        bytesFreed += dropped.bytesFreed;
      }

      if (bytesFreed > 0 || slabsEvicted > 0 || chunksEvicted > 0 || queuedWritesDropped > 0) {
        this._stats.memoryReclaims += 1;
        this._stats.bytesReclaimed += bytesFreed;
      }

      return {
        bytesFreed,
        slabsEvicted,
        chunksEvicted,
        queuedWritesDropped,
        slabBytesCached: this._slabBytesCached,
        bytesCached: this._bytesCached,
        slabSize: this.slabSize,
      };
    }

    reclaimMemory(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const fraction =
        Number.isFinite(opts.fraction) && opts.fraction >= 0 && opts.fraction <= 1
          ? opts.fraction
          : 0.5;
      const baseReclaimBytes =
        this._slabBytesCached > 0 ? this._slabBytesCached : this._bytesCached;
      const targetSlabBytes =
        Number.isFinite(opts.targetSlabBytes) && opts.targetSlabBytes >= 0
          ? Math.floor(opts.targetSlabBytes)
          : Number.isFinite(opts.targetBytes) && opts.targetBytes >= 0
            ? Math.floor(opts.targetBytes)
            : Math.floor(baseReclaimBytes * (1 - fraction));
      return this.trimToBytes(targetSlabBytes, {
        dropQueuedOpfsWrites: Boolean(opts.dropQueuedOpfsWrites || targetSlabBytes === 0),
        trimChunks: opts.trimChunks !== false,
      });
    }

    _makeHttpError(status, url, rangeLabel) {
      const errno = status === 403 ? -13 : status === 404 ? -2 : -5;
      const err = createErrnoError(errno, `HTTP ${status} reading ${url}[${rangeLabel}]`);
      err.status = status;
      return err;
    }

    async _fetchRangeBytes(url, reqStart, reqEnd) {
      if (typeof this.fetchImpl !== 'function') {
        throw createErrnoError(-19, 'ImmutableHttpfsCache has no fetch implementation available');
      }

      this._stats.networkFetches += 1;
      if (this._rangeBatchClient && this._rangeBatchClient.isAvailableForUrl(url)) {
        return this._rangeBatchClient.fetchRangeNormalized(url, reqStart, reqEnd, this._rangeBatchHooks);
      }
      // no-store: Chrome's HTTP cache serializes concurrent requests to one URL behind its cache
      // entry lock, so random range reads of one big archive ran one at a time (~700 req/s at any
      // concurrency); the bytes are cached here and in OPFS anyway (#2419).
      const res = await this.fetchImpl(url, {
        cache: 'no-store',
        headers: { Range: `bytes=${reqStart}-${reqEnd}` },
      });

      const status = res && typeof res.status === 'number' ? res.status : 0;
      const etag = res ? getResponseHeader(res.headers, 'ETag') : null;

      if (status === 416) {
        const cr = parseContentRangeHeader(getResponseHeader(res.headers, 'Content-Range'));
        if (cr && Number.isSafeInteger(cr.total)) {
          this._recordObservedHttpMeta(url, cr.total, etag);
        } else if (etag) {
          this._recordObservedHttpMeta(url, null, etag);
        }
        return {
          bytes: new Uint8Array(0),
          actualStart: reqStart,
          actualEnd: reqStart - 1,
          knownTotal: cr && Number.isSafeInteger(cr.total) ? cr.total : this.getFileSize(url),
          etag,
          reachedEof: true,
        };
      }

      if (status === 404 || status === 403) {
        const errno = status === 403 ? -13 : -2;
        this._putNegative(url, errno, status);
        throw this._makeHttpError(status, url, `${reqStart}..${reqEnd}`);
      }

      if (!res || (!res.ok && status !== 206)) {
        throw this._makeHttpError(status || 500, url, `${reqStart}..${reqEnd}`);
      }

      const raw = new Uint8Array(await res.arrayBuffer());
      this._stats.bytesFetched += raw.byteLength;

      if (status === 206) {
        const cr = parseContentRangeHeader(getResponseHeader(res.headers, 'Content-Range'));
        if (cr && !cr.unsatisfied) {
          if (cr.total !== null) {
            this._recordObservedHttpMeta(url, cr.total, etag);
          } else {
            this._recordObservedHttpMeta(url, null, etag);
          }
          const expectedLen = cr.end - cr.start + 1;
          const availLen = Math.min(raw.byteLength, expectedLen);
          const actualEnd = cr.start + availLen - 1;
          const reachedEof =
            (cr.total !== null && actualEnd + 1 >= cr.total) || availLen === 0;
          return {
            bytes: availLen === raw.byteLength ? raw : raw.subarray(0, availLen),
            actualStart: cr.start,
            actualEnd,
            knownTotal: cr.total !== null ? cr.total : this.getFileSize(url),
            etag,
            reachedEof,
          };
        }

        // 206 without parseable Content-Range header.
        const requestedLen = reqEnd - reqStart + 1;
        const reachedEof = raw.byteLength < requestedLen;
        if (reachedEof) {
          this._recordObservedHttpMeta(url, reqStart + raw.byteLength, etag);
        } else {
          this._recordObservedHttpMeta(url, null, etag);
        }
        return {
          bytes: raw,
          actualStart: reqStart,
          actualEnd: reqStart + raw.byteLength - 1,
          knownTotal: reachedEof ? reqStart + raw.byteLength : this.getFileSize(url),
          etag,
          reachedEof,
        };
      }

      // 200 OK fallback (server returned full resource instead of 206 Partial Content).
      this._recordObservedHttpMeta(url, raw.byteLength, etag);
      return {
        bytes: raw,
        actualStart: 0,
        actualEnd: raw.byteLength - 1,
        knownTotal: raw.byteLength,
        etag,
        reachedEof: true,
      };
    }

    _fetchChunkRun(url, runStartIdx, runEndIdx) {
      const deferreds = [];
      for (let idx = runStartIdx; idx <= runEndIdx; idx += 1) {
        let resolve;
        let reject;
        const promise = new Promise((res, rej) => {
          resolve = res;
          reject = rej;
        });
        const key = this._chunkKey(url, idx);
        this._inFlightChunks.set(key, promise);
        deferreds.push({ idx, key, promise, resolve, reject });
      }

      const executeRun = async () => {
        try {
          let pending = deferreds;
          if (this._hasOpfsL2ForUrl(url)) {
            const afterL2 = new Array(deferreds.length).fill(null);
            let nextIdx = 0;
            const workerCount = Math.min(OPFS_L2_CHUNK_READ_CONCURRENCY, deferreds.length);
            const runL2Worker = async () => {
              while (nextIdx < deferreds.length) {
                const pos = nextIdx;
                nextIdx += 1;
                const item = deferreds[pos];
                const knownNow = this.getFileSize(url);
                const cStart = item.idx * this.chunkSize;
                if (knownNow !== null && cStart >= knownNow) {
                  item.resolve(new Uint8Array(0));
                  continue;
                }
                const l2Bytes = await this._tryReadOpfsL2(url, cStart, this.chunkSize, knownNow);
                if (l2Bytes !== null) {
                  if (l2Bytes.byteLength > 0) {
                    this._putChunk(item.key, l2Bytes);
                  }
                  item.resolve(l2Bytes);
                } else {
                  afterL2[pos] = item;
                }
              }
            };
            const l2Workers = [];
            for (let w = 0; w < workerCount; w += 1) {
              l2Workers.push(runL2Worker());
            }
            await Promise.all(l2Workers);
            pending = afterL2.filter(Boolean);
            if (pending.length === 0) {
              return;
            }
          }

          // Group remaining missing chunks into contiguous runs for coalesced HTTP 206 fetches.
          const subRuns = [];
          let curSub = [pending[0]];
          for (let i = 1; i < pending.length; i += 1) {
            if (pending[i].idx === pending[i - 1].idx + 1) {
              curSub.push(pending[i]);
            } else {
              subRuns.push(curSub);
              curSub = [pending[i]];
            }
          }
          subRuns.push(curSub);

          for (let r = 0; r < subRuns.length; r += 1) {
            const runItems = subRuns[r];
            const subStartIdx = runItems[0].idx;
            const subEndIdx = runItems[runItems.length - 1].idx;
            const knownSize = this.getFileSize(url);
            const runStart = subStartIdx * this.chunkSize;
            if (knownSize !== null && runStart >= knownSize) {
              for (let i = 0; i < runItems.length; i += 1) {
                runItems[i].resolve(new Uint8Array(0));
              }
              continue;
            }

            const naturalEnd = (subEndIdx + 1) * this.chunkSize - 1;
            const reqEnd =
              knownSize !== null && knownSize > 0
                ? Math.min(naturalEnd, knownSize - 1)
                : naturalEnd;

            const fetched = await this._fetchRangeBytes(url, runStart, reqEnd);
            const totalAfter =
              fetched.knownTotal !== null ? fetched.knownTotal : this.getFileSize(url);
            const uncovered = [];

            for (let i = 0; i < runItems.length; i += 1) {
              const item = runItems[i];
              const cStart = item.idx * this.chunkSize;
              const cMaxEnd = (item.idx + 1) * this.chunkSize - 1;

              if (totalAfter !== null && cStart >= totalAfter) {
                item.resolve(new Uint8Array(0));
                continue;
              }

              const expectedEnd =
                totalAfter !== null ? Math.min(cMaxEnd, totalAfter - 1) : cMaxEnd;

              const startsInResponse =
                fetched.bytes.byteLength > 0 &&
                cStart >= fetched.actualStart &&
                cStart <= fetched.actualEnd;

              if (startsInResponse) {
                const relStart = cStart - fetched.actualStart;
                const availFromChunkStart = fetched.bytes.byteLength - relStart;
                const neededLen = expectedEnd - cStart + 1;
                const coversCompleteChunk =
                  fetched.actualEnd >= expectedEnd ||
                  (fetched.reachedEof && availFromChunkStart > 0);

                if (coversCompleteChunk) {
                  const takeLen = Math.min(this.chunkSize, neededLen, availFromChunkStart);
                  const chunkBytes =
                    runItems.length === 1 &&
                    relStart === 0 &&
                    takeLen === fetched.bytes.byteLength &&
                    fetched.bytes.byteOffset === 0 &&
                    fetched.bytes.byteLength === fetched.bytes.buffer.byteLength
                      ? fetched.bytes
                      : fetched.bytes.slice(relStart, relStart + takeLen);
                  if (chunkBytes.byteLength > 0) {
                    this._putChunk(item.key, chunkBytes);
                    if (this._shouldWriteThroughChunkOpfsL2()) {
                      this._maybeWriteThroughOpfsL2(url, cStart, this.chunkSize, chunkBytes);
                    }
                  }
                  item.resolve(chunkBytes);
                  continue;
                }
              } else if (fetched.reachedEof && cStart > fetched.actualEnd) {
                item.resolve(new Uint8Array(0));
                continue;
              }

              uncovered.push(item);
            }

            // If the server returned a truncated 206 covering only a prefix of the
            // coalesced run, fetch each remaining uncovered chunk individually.
            for (let i = 0; i < uncovered.length; i += 1) {
              const item = uncovered[i];
              const latestSize = this.getFileSize(url);
              const cStart = item.idx * this.chunkSize;
              if (latestSize !== null && cStart >= latestSize) {
                item.resolve(new Uint8Array(0));
                continue;
              }
              const cNaturalEnd = (item.idx + 1) * this.chunkSize - 1;
              const cReqEnd =
                latestSize !== null && latestSize > 0
                  ? Math.min(cNaturalEnd, latestSize - 1)
                  : cNaturalEnd;
              try {
                const single = await this._fetchRangeBytes(url, cStart, cReqEnd);
                if (
                  single.bytes.byteLength === 0 ||
                  cStart < single.actualStart ||
                  cStart > single.actualEnd
                ) {
                  item.resolve(new Uint8Array(0));
                } else {
                  const relStart = cStart - single.actualStart;
                  const takeLen = Math.min(this.chunkSize, single.bytes.byteLength - relStart);
                  const chunkBytes =
                    relStart === 0 &&
                    takeLen === single.bytes.byteLength &&
                    single.bytes.byteOffset === 0 &&
                    single.bytes.byteLength === single.bytes.buffer.byteLength
                      ? single.bytes
                      : single.bytes.slice(relStart, relStart + takeLen);
                  if (chunkBytes.byteLength > 0) {
                    this._putChunk(item.key, chunkBytes);
                    if (this._shouldWriteThroughChunkOpfsL2()) {
                      this._maybeWriteThroughOpfsL2(url, cStart, this.chunkSize, chunkBytes);
                    }
                  }
                  item.resolve(chunkBytes);
                }
              } catch (err) {
                item.reject(err);
              }
            }
          }
        } catch (err) {
          for (let i = 0; i < deferreds.length; i += 1) {
            deferreds[i].reject(err);
          }
        } finally {
          for (let i = 0; i < deferreds.length; i += 1) {
            const item = deferreds[i];
            if (this._inFlightChunks.get(item.key) === item.promise) {
              this._inFlightChunks.delete(item.key);
            }
          }
        }
      };

      executeRun();
      return deferreds.map((d) => d.promise);
    }

    _getChunkRange(url, firstChunk, lastChunk) {
      const totalChunks = lastChunk - firstChunk + 1;
      const chunkPromises = new Array(totalChunks);
      const maxRunChunks = Math.max(1, Math.floor(MAX_COALESCED_FETCH_BYTES / this.chunkSize));

      let runStartPos = -1;
      const flushMissingRun = (endPosExclusive) => {
        if (runStartPos < 0) {
          return;
        }
        let curPos = runStartPos;
        while (curPos < endPosExclusive) {
          const batchEndExclusive = Math.min(endPosExclusive, curPos + maxRunChunks);
          const runStartIdx = firstChunk + curPos;
          const runEndIdx = firstChunk + batchEndExclusive - 1;
          const promises = this._fetchChunkRun(url, runStartIdx, runEndIdx);
          for (let k = 0; k < promises.length; k += 1) {
            chunkPromises[curPos + k] = promises[k];
          }
          curPos = batchEndExclusive;
        }
        runStartPos = -1;
      };

      for (let i = 0; i < totalChunks; i += 1) {
        const chunkIndex = firstChunk + i;
        const key = this._chunkKey(url, chunkIndex);

        const memHit = this._touchChunk(key);
        if (memHit !== null) {
          flushMissingRun(i);
          this._stats.chunkHits += 1;
          chunkPromises[i] = Promise.resolve(memHit);
          continue;
        }

        // Cross-tier RAM & in-flight slab reuse: if a covering slab is already resident in
        // `_slabs` or currently in-flight in `_inFlightSlabs`, satisfy this aligned chunk from it
        // instead of issuing a duplicate HTTP fetch across lanes.
        if (
          this._isSlabModeEnabled() &&
          (this._slabs.size > 0 || this._inFlightSlabs.size > 0) &&
          this.slabSize >= this.chunkSize
        ) {
          const chunkStart = chunkIndex * this.chunkSize;
          const parentSlabIdx = Math.floor(chunkStart / this.slabSize);
          const parentSlabStart = parentSlabIdx * this.slabSize;
          const relStart = chunkStart - parentSlabStart;
          if (relStart + this.chunkSize <= this.slabSize) {
            const parentKey = this._slabKey(url, parentSlabIdx);
            const parentSlab = this._slabs.get(parentKey);
            if (
              parentSlab !== undefined &&
              parentSlab.byteLength > relStart &&
              (parentSlab.byteLength >= relStart + this.chunkSize ||
                parentSlab.byteLength < this.slabSize)
            ) {
              this._touchSlabHit(parentKey, parentSlab);
              this._stats.slabHits += 1;
              flushMissingRun(i);
              const sliceEnd = Math.min(parentSlab.byteLength, relStart + this.chunkSize);
              chunkPromises[i] = Promise.resolve(parentSlab.subarray(relStart, sliceEnd));
              continue;
            }
            const inFlightSlab = this._inFlightSlabs.get(parentKey);
            if (inFlightSlab) {
              flushMissingRun(i);
              this._stats.inFlightCoalesced += 1;
              const slabMeta = this._inFlightSlabMeta.get(parentKey);
              if (slabMeta && slabMeta.isPrefetch) {
                if (!slabMeta.prefetchHitCounted) {
                  slabMeta.prefetchHitCounted = true;
                  this._stats.prefetchHits += 1;
                  this._recordPrefetchConsumed(parentKey);
                }
                if (slabMeta.waiter) {
                  slabMeta.promoted = true;
                  this._promoteSlabWaiter(slabMeta.waiter);
                }
              }
              const chunkSize = this.chunkSize;
              chunkPromises[i] = inFlightSlab.then((slabBytes) => {
                if (!slabBytes || slabBytes.byteLength <= relStart) {
                  return new Uint8Array(0);
                }
                const sliceEnd = Math.min(slabBytes.byteLength, relStart + chunkSize);
                return relStart === 0 && sliceEnd === slabBytes.byteLength
                  ? slabBytes
                  : slabBytes.subarray(relStart, sliceEnd);
              });
              continue;
            }
          }
        }

        const inFlight = this._inFlightChunks.get(key);
        if (inFlight) {
          flushMissingRun(i);
          this._stats.inFlightCoalesced += 1;
          chunkPromises[i] = inFlight;
          continue;
        }

        this._stats.chunkMisses += 1;
        if (runStartPos < 0) {
          runStartPos = i;
        }
      }
      flushMissingRun(totalChunks);

      return Promise.all(chunkPromises);
    }

    async open(url) {
      const existingMeta = this._touchMeta(url);
      if (existingMeta !== null) {
        this._stats.metaHits += 1;
        return { ok: true, size: existingMeta.size };
      }

      const neg = this._getNegative(url);
      if (neg !== null) {
        this._stats.negativeHits += 1;
        return { ok: false, errno: neg.errno, status: neg.status };
      }

      const existingOpen = this._inFlightOpen.get(url);
      if (existingOpen) {
        this._stats.inFlightCoalesced += 1;
        return existingOpen;
      }

      this._stats.metaMisses += 1;
      const openPromise = (async () => {
        try {
          if (
            this._isSlabModeEnabled() &&
            (!this._adaptiveSlabPolicy || this._adaptiveSlabPolicy.shouldUseSlabForOpen(url))
          ) {
            await this._getSlabRange(url, 0, 0);
          } else {
            await this._getChunkRange(url, 0, 0);
          }
          const meta = this._fileMeta.get(url);
          if (!meta) {
            this.setFileMetadata(url, null);
          }
          const finalMeta = this._fileMeta.get(url);
          return { ok: true, size: finalMeta ? finalMeta.size : null };
        } catch (err) {
          return {
            ok: false,
            errno: mapErrorToErrno(err, -2),
            status: err && typeof err.status === 'number' ? err.status : null,
          };
        }
      })();

      this._inFlightOpen.set(url, openPromise);
      try {
        return await openPromise;
      } finally {
        if (this._inFlightOpen.get(url) === openPromise) {
          this._inFlightOpen.delete(url);
        }
      }
    }

    _canStartPrefetchSlot(limit) {
      if (this._activeSlabFetches >= limit || this._demandWaitQueue.length > 0) return false;
      // Cap background prefetch occupancy to <= 1 slot whenever demand reads are active/queued.
      return !(this._activeDemandSlabFetches > 0 && this._activePrefetchSlabFetches >= 1);
    }

    _acquireSlabSlot(isPrefetch = false, meta = null) {
      const limit = Math.max(1, this.maxConcurrentSlabFetches || DEFAULT_MAX_CONCURRENT_SLAB_FETCHES);
      if (isPrefetch ? this._canStartPrefetchSlot(limit) : this._activeSlabFetches < limit) {
        this._activeSlabFetches += 1;
        if (isPrefetch) {
          this._activePrefetchSlabFetches += 1;
          if (meta) meta.countedPrefetchSlot = true;
        } else {
          this._activeDemandSlabFetches += 1;
          if (meta) meta.countedDemandSlot = true;
        }
        if (this._activeSlabFetches > this._stats.peakConcurrentSlabFetches) {
          this._stats.peakConcurrentSlabFetches = this._activeSlabFetches;
        }
        return Promise.resolve(true);
      }
      return new Promise((resolve) => {
        const waiter = {
          resolve, priority: isPrefetch ? 1 : 0, meta: meta || null,
          url: meta ? meta.url : null, key: meta ? meta.key : null,
          cancelled: false, _prev: null, _next: null, _queue: null,
        };
        if (meta) meta.waiter = waiter;
        if (waiter.priority === 0) this._demandWaitQueue.push(waiter);
        else this._prefetchWaitQueue.push(waiter);
      });
    }

    _countQueuedPrefetchWaiters() {
      return this._prefetchWaitQueue.length;
    }

    _cancelQueuedPrefetchesForUrl(url) {
      if (!url || this._prefetchWaitQueue.length === 0) return 0;
      let cancelled = 0;
      let node = this._prefetchWaitQueue.head;
      while (node !== null) {
        const next = node._next;
        if (node.url === url) {
          this._prefetchWaitQueue.remove(node);
          node.cancelled = true;
          cancelled += 1;
          this._stats.slabPrefetchCancelled += 1;
          node.resolve(false);
        }
        node = next;
      }
      return cancelled;
    }

    _promoteSlabWaiter(waiter) {
      if (!waiter || waiter.priority === 0 || waiter.cancelled) return;
      if (!this._prefetchWaitQueue.remove(waiter)) return;
      waiter.priority = 0;
      const limit = Math.max(1, this.maxConcurrentSlabFetches || DEFAULT_MAX_CONCURRENT_SLAB_FETCHES);
      if (this._activeSlabFetches < limit) {
        this._activeSlabFetches += 1;
        this._activeDemandSlabFetches += 1;
        if (this._activeSlabFetches > this._stats.peakConcurrentSlabFetches) {
          this._stats.peakConcurrentSlabFetches = this._activeSlabFetches;
        }
        if (waiter.meta) {
          waiter.meta.countedPrefetchSlot = false;
          waiter.meta.countedDemandSlot = true;
        }
        waiter.resolve(true);
        return;
      }
      this._demandWaitQueue.push(waiter);
    }

    _releaseSlabSlot(wasPrefetchSlot = false, wasDemandSlot = false) {
      const limit = Math.max(1, this.maxConcurrentSlabFetches || DEFAULT_MAX_CONCURRENT_SLAB_FETCHES);
      if (this._activeSlabFetches > 0) this._activeSlabFetches -= 1;
      if (wasPrefetchSlot && this._activePrefetchSlabFetches > 0) this._activePrefetchSlabFetches -= 1;
      if (wasDemandSlot && this._activeDemandSlabFetches > 0) this._activeDemandSlabFetches -= 1;
      while (this._activeSlabFetches < limit) {
        if (this._demandWaitQueue.length > 0) {
          const next = this._demandWaitQueue.shift();
          if (next !== null) {
            this._activeSlabFetches += 1;
            this._activeDemandSlabFetches += 1;
            if (this._activeSlabFetches > this._stats.peakConcurrentSlabFetches) {
              this._stats.peakConcurrentSlabFetches = this._activeSlabFetches;
            }
            if (next.meta) {
              next.meta.countedPrefetchSlot = false;
              next.meta.countedDemandSlot = true;
            }
            next.resolve(true);
            continue;
          }
        }
        if (this._prefetchWaitQueue.length > 0 && this._canStartPrefetchSlot(limit)) {
          const next = this._prefetchWaitQueue.shift();
          if (next !== null) {
            this._activeSlabFetches += 1;
            this._activePrefetchSlabFetches += 1;
            if (this._activeSlabFetches > this._stats.peakConcurrentSlabFetches) {
              this._stats.peakConcurrentSlabFetches = this._activeSlabFetches;
            }
            if (next.meta) {
              next.meta.countedPrefetchSlot = true;
              next.meta.countedDemandSlot = false;
            }
            next.resolve(true);
            continue;
          }
        }
        break;
      }
    }

    _fetchSlab(url, slabIndex, options = {}) {
      const isPrefetch = Boolean(options && options.isPrefetch);
      const unitSize =
        options && Number.isInteger(options.unitSize) && options.unitSize > 0
          ? options.unitSize
          : this.slabSize;
      const isSubSlab = unitSize < this.slabSize;
      const key = isSubSlab
        ? this._subSlabKey(url, unitSize, slabIndex)
        : this._slabKey(url, slabIndex);
      const existing = this._inFlightSlabs.get(key);
      if (existing) {
        this._stats.inFlightCoalesced += 1;
        if (!isPrefetch) {
          const existingMeta = this._inFlightSlabMeta.get(key);
          if (existingMeta && existingMeta.isPrefetch) {
            if (!existingMeta.prefetchHitCounted) {
              existingMeta.prefetchHitCounted = true;
              this._stats.prefetchHits += 1;
              this._recordPrefetchConsumed(key);
            }
            if (existingMeta.waiter) {
              existingMeta.promoted = true;
              this._promoteSlabWaiter(existingMeta.waiter);
            }
          }
        }
        return existing;
      }

      const meta = { isPrefetch, prefetchHitCounted: false, promoted: false, countedPrefetchSlot: false, countedDemandSlot: false, waiter: null, url, key };

      const promise = (async () => {
        const slabStart = slabIndex * unitSize;
        const protectHeader =
          this.rpfHeaderProtectBytes > 0 &&
          slabStart < this.rpfHeaderProtectBytes &&
          RPF_ARCHIVE_URL_RE.test(url);
        const knownSizeBefore = this.getFileSize(url);
        if (knownSizeBefore !== null && slabStart >= knownSizeBefore) {
          return new Uint8Array(0);
        }

        if (this._hasOpfsL2ForUrl(url)) {
          const l2Hit = await this._tryReadOpfsL2(url, slabStart, unitSize, knownSizeBefore);
          if (l2Hit !== null) {
            this._evictCoveredSubSlabs(url, slabStart, unitSize);
            this._putSlab(key, l2Hit, { isPrefetch: meta.isPrefetch && !meta.prefetchHitCounted, protectHeader });
            if (!isSubSlab && meta.isPrefetch && !meta.prefetchHitCounted && this._slabs.has(key)) {
              this._prefetchedSlabKeys.add(key);
            }
            return l2Hit;
          }
        }

        const acquired = await this._acquireSlabSlot(isPrefetch, meta);
        meta.waiter = null;
        if (!acquired) {
          // Prefetch waiter was cancelled before obtaining a network slot (e.g. distant random seek).
          return new Uint8Array(0);
        }
        try {
          const knownSize = this.getFileSize(url);
          if (knownSize !== null && slabStart >= knownSize) {
            return new Uint8Array(0);
          }

          const naturalEnd = (slabIndex + 1) * unitSize - 1;
          const reqEnd =
            knownSize !== null && knownSize > 0
              ? Math.min(naturalEnd, knownSize - 1)
              : naturalEnd;

          this._stats.slabNetworkFetches += 1;
          if (isSubSlab) {
            this._stats.subSlabFetches += 1;
          }
          const first = await this._fetchRangeBytes(url, slabStart, reqEnd);
          const totalAfter =
            first.knownTotal !== null ? first.knownTotal : this.getFileSize(url);

          if (totalAfter !== null && slabStart >= totalAfter) {
            return new Uint8Array(0);
          }

          const expectedEnd =
            totalAfter !== null ? Math.min(naturalEnd, totalAfter - 1) : naturalEnd;
          const expectedLen = expectedEnd - slabStart + 1;

          if (
            first.bytes.byteLength > 0 &&
            slabStart >= first.actualStart &&
            slabStart <= first.actualEnd
          ) {
            const relStart = slabStart - first.actualStart;
            const avail = first.bytes.byteLength - relStart;
            const coversComplete =
              first.actualEnd >= expectedEnd || (first.reachedEof && avail > 0);
            if (coversComplete) {
              const takeLen = Math.min(unitSize, expectedLen, avail);
              const slabBytes =
                relStart === 0 &&
                takeLen === first.bytes.byteLength &&
                first.bytes.byteOffset === 0 &&
                first.bytes.byteLength === first.bytes.buffer.byteLength
                  ? first.bytes
                  : first.bytes.slice(relStart, relStart + takeLen);
              if (slabBytes.byteLength > 0) {
                this._evictCoveredSubSlabs(url, slabStart, unitSize);
                this._putSlab(key, slabBytes, {
                  isPrefetch: meta.isPrefetch && !meta.prefetchHitCounted,
                  protectHeader,
                });
                if (!isSubSlab && meta.isPrefetch && !meta.prefetchHitCounted && this._slabs.has(key)) {
                  this._prefetchedSlabKeys.add(key);
                }
                if (!isSubSlab) {
                  this._maybeWriteThroughOpfsL2(url, slabStart, this.slabSize, slabBytes);
                }
              }
              return slabBytes;
            }

            // Server returned a truncated 206 prefix of the slab; continue fetching remaining tail.
            const parts = [first.bytes.subarray(relStart, relStart + avail)];
            let filled = avail;
            let cursor = slabStart + avail;
            const maxContinuations = 64;
            for (let step = 0; step < maxContinuations && cursor <= expectedEnd; step += 1) {
              const latestSize = this.getFileSize(url);
              const curTargetEnd =
                latestSize !== null ? Math.min(naturalEnd, latestSize - 1) : expectedEnd;
              if (cursor > curTargetEnd) {
                break;
              }
              this._stats.slabNetworkFetches += 1;
              const next = await this._fetchRangeBytes(url, cursor, curTargetEnd);
              if (
                next.bytes.byteLength === 0 ||
                cursor < next.actualStart ||
                cursor > next.actualEnd
              ) {
                break;
              }
              const nRel = cursor - next.actualStart;
              const nAvail = Math.min(curTargetEnd - cursor + 1, next.bytes.byteLength - nRel);
              if (nAvail <= 0) {
                break;
              }
              parts.push(next.bytes.subarray(nRel, nRel + nAvail));
              filled += nAvail;
              cursor += nAvail;
              if (next.reachedEof) {
                break;
              }
            }

            const combined = new Uint8Array(filled);
            let pos = 0;
            for (let i = 0; i < parts.length; i += 1) {
              combined.set(parts[i], pos);
              pos += parts[i].byteLength;
            }
            if (combined.byteLength > 0) {
              this._evictCoveredSubSlabs(url, slabStart, unitSize);
              this._putSlab(key, combined, {
                isPrefetch: meta.isPrefetch && !meta.prefetchHitCounted,
                protectHeader,
              });
              if (!isSubSlab && meta.isPrefetch && !meta.prefetchHitCounted && this._slabs.has(key)) {
                this._prefetchedSlabKeys.add(key);
              }
              if (!isSubSlab) {
                this._maybeWriteThroughOpfsL2(url, slabStart, this.slabSize, combined);
              }
            }
            return combined;
          }

          return new Uint8Array(0);
        } finally {
          meta.waiter = null;
          this._releaseSlabSlot(Boolean(meta.countedPrefetchSlot), Boolean(meta.countedDemandSlot));
          if (
            this._activeDemandSlabFetches === 0 &&
            this._opfsStore &&
            this._opfsStore.pendingWriteCount > 0
          ) {
            this._opfsStore.pumpWriteQueue();
          }
        }
      })();

      this._inFlightSlabs.set(key, promise);
      this._inFlightSlabMeta.set(key, meta);
      const cleanup = () => {
        if (this._inFlightSlabs.get(key) === promise) {
          this._inFlightSlabs.delete(key);
        }
        if (this._inFlightSlabMeta.get(key) === meta) {
          this._inFlightSlabMeta.delete(key);
        }
      };
      promise.then(cleanup, cleanup);
      return promise;
    }

    _recordSequentialAccess(url, offset, length, lastSlab) {
      if (this.prefetchAheadSlabs <= 0 || this.slabSize <= 0 || this.slabMaxBytes < this.slabSize * 2) {
        return 0;
      }
      const endOffset = offset + length;
      const maxBackwardJitter = Math.min(8 * 64 * 1024, this.slabSize);
      const maxForwardGap = Math.min(256 * 1024, this.slabSize);
      let tracker = this._streamTrackers.get(url);
      if (tracker) {
        if (url !== this._streamTrackerMruUrl) {
          this._streamTrackers.delete(url);
          this._streamTrackers.set(url, tracker);
          this._streamTrackerMruUrl = url;
        }
        const frontierEnd = tracker.frontierEndOffset;
        const withinFrontierWindow =
          offset >= Math.max(0, frontierEnd - maxBackwardJitter) &&
          offset <= frontierEnd + maxForwardGap;
        const advancesFrontier = endOffset > frontierEnd || lastSlab > tracker.frontierSlabIndex;
        if (withinFrontierWindow) {
          if (advancesFrontier || (offset !== tracker.lastOffset && offset >= frontierEnd - maxBackwardJitter)) {
            tracker.sequentialCount = Math.min(tracker.sequentialCount + 1, 1024);
          }
          if (endOffset > tracker.frontierEndOffset) {
            tracker.frontierEndOffset = endOffset;
          }
          if (lastSlab > tracker.frontierSlabIndex) {
            tracker.frontierSlabIndex = lastSlab;
          }
        } else {
          // Distant random seek: reset sequential streak and cancel still-queued prefetch waiters
          // for this URL so they do not consume network slots or evict hot slabs.
          tracker.sequentialCount = 1;
          tracker.frontierEndOffset = endOffset;
          tracker.frontierSlabIndex = lastSlab;
          tracker.firstSequentialSlab = lastSlab;
          this._cancelQueuedPrefetchesForUrl(url);
        }
        tracker.lastOffset = offset;
        tracker.lastEndOffset = endOffset;
        tracker.lastSlabIndex = lastSlab;
      } else {
        if (this._streamTrackers.size >= MAX_STREAM_TRACKER_ENTRIES) {
          const oldest = this._streamTrackers.keys().next().value;
          if (oldest !== undefined) {
            this._streamTrackers.delete(oldest);
            if (this._streamTrackerMruUrl === oldest) {
              this._streamTrackerMruUrl = null;
            }
          }
        }
        tracker = {
          lastOffset: offset,
          lastEndOffset: endOffset,
          lastSlabIndex: lastSlab,
          frontierEndOffset: endOffset,
          frontierSlabIndex: lastSlab,
          firstSequentialSlab: lastSlab,
          sequentialCount: 1,
        };
        this._streamTrackers.set(url, tracker);
        this._streamTrackerMruUrl = url;
      }

      if (tracker.sequentialCount >= this.sequentialThresholdReads) {
        if (this._adaptiveSlabPolicy) {
          // In adaptive mode, do not speculatively prefetch the next 2 MiB slab until the URL
          // is in sequential slab tier AND the stream has either crossed a slab boundary or
          // consumed at least half of the current slab (eliminates wasted +2 MiB prefetches on
          // short sequential reads inside the first half of a slab).
          if (!this._adaptiveSlabPolicy.isUrlInSlabTier(url)) {
            return 0;
          }
          const frontierSlab = Math.max(lastSlab, tracker.frontierSlabIndex);
          const progressedIntoSlab = tracker.frontierEndOffset - frontierSlab * this.slabSize;
          if (
            frontierSlab <= tracker.firstSequentialSlab &&
            progressedIntoSlab < Math.floor(this.slabSize / 2)
          ) {
            return 0;
          }
        }
        const backoff = this._urlPrefetchBackoff.get(url);
        if (backoff && backoff.suppressReads > 0) {
          backoff.suppressReads -= 1;
          return 0;
        }
        const targetNextSlab = Math.max(lastSlab, tracker.frontierSlabIndex) + 1;
        return this._scheduleSlabPrefetch(url, targetNextSlab, this.prefetchAheadSlabs);
      }
      return 0;
    }

    _scheduleSlabPrefetch(url, startSlabIndex, requestedCount) {
      if (
        this.slabSize <= 0 ||
        this.slabMaxBytes < this.slabSize * 2 ||
        !Number.isInteger(startSlabIndex) ||
        startSlabIndex < 0 ||
        !Number.isInteger(requestedCount) ||
        requestedCount <= 0
      ) {
        return 0;
      }
      if (this._getNegative(url) !== null) {
        return 0;
      }

      const maxFitSlabs = Math.floor(this.slabMaxBytes / this.slabSize);
      const boundedCount = Math.min(requestedCount, MAX_SLAB_PREFETCH_AHEAD, Math.max(0, maxFitSlabs - 1));
      if (boundedCount <= 0) {
        return 0;
      }

      const maxQueuedPrefetches = Math.max(4, this.maxConcurrentSlabFetches * 2);
      const knownSize = this.getFileSize(url);
      let scheduled = 0;

      for (let i = 0; i < boundedCount; i += 1) {
        if (this._countQueuedPrefetchWaiters() >= maxQueuedPrefetches) {
          break;
        }
        const slabIdx = startSlabIndex + i;
        const slabStart = slabIdx * this.slabSize;
        if (knownSize !== null && slabStart >= knownSize) {
          break;
        }
        const key = this._slabKey(url, slabIdx);
        if (this._slabs.has(key) || this._inFlightSlabs.has(key)) {
          continue;
        }

        this._stats.slabPrefetchesScheduled += 1;
        scheduled += 1;
        const p = this._fetchSlab(url, slabIdx, { isPrefetch: true }).then(
          (bytes) => {
            if (bytes && bytes.byteLength > 0) {
              this._stats.slabPrefetchesCompleted += 1;
            }
          },
          () => {
            this._stats.slabPrefetchErrors += 1;
          },
        );
        this._pendingPrefetches.add(p);
        p.finally(() => {
          this._pendingPrefetches.delete(p);
        });
      }

      return scheduled;
    }

    async prefetchSlabs(url, startOffset = 0, count) {
      if (typeof url !== 'string' || url.length === 0) {
        return { scheduled: 0, alreadyCached: 0, skipped: 0, completed: 0, failed: 0 };
      }
      if (this.slabSize <= 0 || this.slabMaxBytes < this.slabSize) {
        return { scheduled: 0, alreadyCached: 0, skipped: 0, completed: 0, failed: 0 };
      }
      if (!Number.isInteger(startOffset) || startOffset < 0) {
        throw createErrnoError(-22, `Invalid prefetch startOffset: ${startOffset}`);
      }
      const reqCount =
        Number.isInteger(count) && count >= 0
          ? count
          : Math.max(1, this.prefetchAheadSlabs || 1);
      const maxFitSlabs = Math.floor(this.slabMaxBytes / this.slabSize);
      const boundedCount = Math.min(reqCount, MAX_SLAB_PREFETCH_AHEAD, Math.max(1, maxFitSlabs));
      const firstSlab = Math.floor(startOffset / this.slabSize);
      const knownSize = this.getFileSize(url);

      let scheduled = 0;
      let alreadyCached = 0;
      let skipped = 0;
      let completed = 0;
      let failed = 0;
      const tasks = [];

      for (let i = 0; i < boundedCount; i += 1) {
        const slabIdx = firstSlab + i;
        if (knownSize !== null && slabIdx * this.slabSize >= knownSize) {
          skipped += 1;
          break;
        }
        const key = this._slabKey(url, slabIdx);
        if (this._slabs.has(key)) {
          this._touchSlab(key);
          alreadyCached += 1;
          continue;
        }
        this._stats.slabPrefetchesScheduled += 1;
        scheduled += 1;
        const p = this._fetchSlab(url, slabIdx, { isPrefetch: true }).then(
          (bytes) => {
            if (bytes && bytes.byteLength > 0) {
              this._stats.slabPrefetchesCompleted += 1;
              completed += 1;
            }
          },
          () => {
            this._stats.slabPrefetchErrors += 1;
            failed += 1;
          },
        );
        this._pendingPrefetches.add(p);
        p.finally(() => {
          this._pendingPrefetches.delete(p);
        });
        tasks.push(p);
      }

      if (tasks.length > 0) {
        await Promise.all(tasks);
      }
      return { scheduled, alreadyCached, skipped, completed, failed };
    }

    async waitForPrefetches() {
      while (this._pendingPrefetches.size > 0) {
        await Promise.all(Array.from(this._pendingPrefetches));
      }
    }

    tuneSlabCache(profileOrOptions = 'video4k') {
      const currentSlabBudgetDefault =
        this._isSharedBudgetActive() && !this._explicitChunkMaxBytes
          ? this._getSharedRamBudgetBytes()
          : this.slabMaxBytes;
      const merged =
        typeof profileOrOptions === 'string'
          ? createSlabCacheTuningProfile({ profile: profileOrOptions })
          : createSlabCacheTuningProfile(
              Object.assign(
                {
                  slabSize: this.slabSize || DEFAULT_SLAB_SIZE,
                  slabMaxBytes: currentSlabBudgetDefault || DEFAULT_SLAB_MAX_BYTES,
                  prefetchAheadSlabs: this.prefetchAheadSlabs,
                  maxConcurrentSlabFetches: this.maxConcurrentSlabFetches,
                  sequentialThresholdReads: this.sequentialThresholdReads,
                },
                profileOrOptions && typeof profileOrOptions === 'object' ? profileOrOptions : {},
              ),
            );

      const prevSlabSize = this.slabSize;
      this.slabSize = merged.slabSize;
      this.slabMaxBytes = merged.slabMaxBytes;
      this.prefetchAheadSlabs = merged.prefetchAheadSlabs;
      this.maxConcurrentSlabFetches = merged.maxConcurrentSlabFetches;
      this.sequentialThresholdReads = merged.sequentialThresholdReads;

      // Preserve combined RAM budget (chunks + slabs <= totalCap) in adaptive mode across
      // perf-profile / slab-tuning updates so total worker RAM never grows above budget (#1077).
      if (this._adaptiveSlabPolicy && this._isSlabModeEnabled() && !this._explicitChunkMaxBytes) {
        this._applyAdaptiveTierBudgets(merged.slabMaxBytes);
      }

      if (prevSlabSize !== this.slabSize || !this._isSlabModeEnabled()) {
        this._slabs.clear();
        this._urlSlabKeys.clear();
        this._urlSubSlabKeys.clear();
        this._subSlabCount = 0;
        this._urlLocality.clear();
        this._urlLocalityMruUrl = null;
        this._probationSlabs.clear();
        this._protectedSlabs.clear();
        this._slabMruKey = null;
        this._probationSlabMruKey = null;
        this._protectedSlabMruKey = null;
        this._probationSlabBytes = 0;
        this._protectedSlabBytes = 0;
        this._slabLastSwitch.clear();
        this._lastAccessedSlabKey = null;
        this._prefetchedSlabKeys.clear();
        this._slabBytesCached = 0;
        this._streamTrackers.clear();
        this._streamTrackerMruUrl = null;
        this._urlPrefetchBackoff.clear();
        this._syncAdaptiveSubSlabGeometry();
        const chunkCap = this._isSharedBudgetActive()
          ? this._getSharedRamBudgetBytes()
          : this.maxBytes;
        while (this._bytesCached > chunkCap && this._chunks.size > 0) {
          if (this._evictOneChunk() <= 0) break;
        }
      } else if (this._isSharedBudgetActive()) {
        const sharedBudget = this._getSharedRamBudgetBytes();
        while (this._bytesCached + this._slabBytesCached > sharedBudget) {
          if (this._slabBytesCached > this.slabMaxBytes && this._slabs.size > 0) {
            if (this._evictOneSlab() <= 0) break;
          } else if (this._bytesCached > this.maxBytes && this._chunks.size > 0) {
            if (this._evictOneChunk() <= 0) break;
          } else if (this._slabs.size > 0) {
            if (this._evictOneSlab() <= 0) break;
          } else if (this._chunks.size > 0) {
            if (this._evictOneChunk() <= 0) break;
          } else {
            break;
          }
        }
      } else {
        while (this._slabBytesCached > this.slabMaxBytes && this._slabs.size > 0) {
          const freed = this._evictOneSlab();
          if (freed <= 0) break;
        }
        if (this._adaptiveSlabPolicy && this._chunks.size > 0) {
          while (this._bytesCached > this.maxBytes && this._chunks.size > 0) {
            if (this._evictOneChunk() <= 0) break;
          }
        }
      }
      // Clear dormant legacy chunk pool when fixed slab mode is active to prevent dual-pool RAM bloat.
      if (this._isSlabModeEnabled() && !this._adaptiveSlabPolicy && this._chunks.size > 0) {
        this._chunks.clear();
        this._urlChunkKeys.clear();
        this._chunkMruKey = null;
        this._bytesCached = 0;
      }

      return {
        slabSize: this.slabSize,
        slabMaxBytes: this.slabMaxBytes,
        prefetchAheadSlabs: this.prefetchAheadSlabs,
        maxConcurrentSlabFetches: this.maxConcurrentSlabFetches,
        sequentialThresholdReads: this.sequentialThresholdReads,
      };
    }

    applyPerfProfile(profileOrName) {
      const profile = coerceIoPerfProfile(profileOrName);
      this._perfProfile = profile;
      this._perfProfileName = profile.name || null;
      const tuned = this.tuneSlabCache({
        slabMaxBytes: profile.ioSlabCacheBytes,
        maxConcurrentSlabFetches: profile.ioMaxConcurrentLanes,
      });
      return Object.assign({ profile: this._perfProfileName }, tuned);
    }

    _getSlabRange(url, firstSlab, lastSlab, cacheFlagsOut = null) {
      const resolveSingleSlab = (slabIndex, slotIdx) => {
        const key = this._slabKey(url, slabIndex);

        const memHit = this._touchSlab(key);
        if (memHit !== null) {
          this._stats.slabHits += 1;
          if (this._prefetchedSlabKeys.delete(key)) {
            this._stats.prefetchHits += 1;
            this._recordPrefetchConsumed(key);
          }
          if (cacheFlagsOut) {
            cacheFlagsOut[slotIdx] = true;
          }
          return Promise.resolve(memHit);
        }

        const inFlight = this._inFlightSlabs.get(key);
        if (inFlight) {
          this._stats.inFlightCoalesced += 1;
          const meta = this._inFlightSlabMeta.get(key);
          if (meta && meta.isPrefetch) {
            if (!meta.prefetchHitCounted) {
              meta.prefetchHitCounted = true;
              this._stats.prefetchHits += 1;
              this._recordPrefetchConsumed(key);
            }
            if (meta.waiter) {
              meta.promoted = true;
              this._promoteSlabWaiter(meta.waiter);
            }
          }
          return inFlight;
        }

        this._stats.slabMisses += 1;
        return this._fetchSlab(url, slabIndex);
      };

      const totalSlabs = lastSlab - firstSlab + 1;
      if (totalSlabs > 1 && this.getFileSize(url) === null) {
        return (async () => {
          const firstBytes = await resolveSingleSlab(firstSlab, 0);
          const results = [firstBytes];
          if (!firstBytes || firstBytes.byteLength < this.slabSize) {
            return results;
          }
          const knownSize = this.getFileSize(url);
          const clampedLast =
            knownSize !== null
              ? knownSize === 0
                ? firstSlab
                : Math.min(lastSlab, Math.floor((knownSize - 1) / this.slabSize))
              : lastSlab;
          if (clampedLast > firstSlab) {
            const rest = [];
            for (let s = firstSlab + 1; s <= clampedLast; s += 1) {
              rest.push(resolveSingleSlab(s, s - firstSlab));
            }
            const restBytes = await Promise.all(rest);
            for (let i = 0; i < restBytes.length; i += 1) {
              results.push(restBytes[i]);
            }
          }
          return results;
        })();
      }

      const slabPromises = new Array(totalSlabs);
      for (let i = 0; i < totalSlabs; i += 1) {
        slabPromises[i] = resolveSingleSlab(firstSlab + i, i);
      }
      return Promise.all(slabPromises);
    }

    _getSubSlabRange(url, firstSub, lastSub, unitSize, cacheFlagsOut = null) {
      const resolveCoveringLargerSlab = (subStart, slotIdx) => {
        // 1. Check resident full slab (e.g. 2 MiB) covering this sub-slab range.
        const fullSlabSize = this.slabSize;
        const parentSlabIdx = Math.floor(subStart / fullSlabSize);
        const parentKey = this._slabKey(url, parentSlabIdx);
        const parentSlab = this._slabs.get(parentKey);
        if (parentSlab !== undefined) {
          const relStart = subStart - parentSlabIdx * fullSlabSize;
          if (parentSlab.byteLength < fullSlabSize && relStart >= parentSlab.byteLength) {
            this._touchSlabHit(parentKey, parentSlab);
            this._stats.slabHits += 1;
            if (cacheFlagsOut) {
              cacheFlagsOut[slotIdx] = true;
            }
            return Promise.resolve(new Uint8Array(0));
          }
          if (
            parentSlab.byteLength > relStart &&
            (parentSlab.byteLength >= relStart + unitSize || parentSlab.byteLength < fullSlabSize)
          ) {
            this._touchSlabHit(parentKey, parentSlab);
            this._stats.slabHits += 1;
            if (this._prefetchedSlabKeys.delete(parentKey)) {
              this._stats.prefetchHits += 1;
              this._recordPrefetchConsumed(parentKey);
            }
            if (cacheFlagsOut) {
              cacheFlagsOut[slotIdx] = true;
            }
            const sliceEnd = Math.min(parentSlab.byteLength, relStart + unitSize);
            return Promise.resolve(parentSlab.subarray(relStart, sliceEnd));
          }
        }
        // 2. If fetching a small (256 KiB) sub-slab, also check a resident mid (512 KiB) sub-slab.
        const midSize = this._subSlabMidSize;
        if (midSize > unitSize) {
          const midIdx = Math.floor(subStart / midSize);
          const midKey = this._subSlabKey(url, midSize, midIdx);
          const midSlab = this._slabs.get(midKey);
          if (midSlab !== undefined) {
            const relStart = subStart - midIdx * midSize;
            if (midSlab.byteLength < midSize && relStart >= midSlab.byteLength) {
              this._touchSlabHit(midKey, midSlab);
              this._stats.slabHits += 1;
              if (cacheFlagsOut) {
                cacheFlagsOut[slotIdx] = true;
              }
              return Promise.resolve(new Uint8Array(0));
            }
            if (
              midSlab.byteLength > relStart &&
              (midSlab.byteLength >= relStart + unitSize || midSlab.byteLength < midSize)
            ) {
              this._touchSlabHit(midKey, midSlab);
              this._stats.slabHits += 1;
              if (cacheFlagsOut) {
                cacheFlagsOut[slotIdx] = true;
              }
              const sliceEnd = Math.min(midSlab.byteLength, relStart + unitSize);
              return Promise.resolve(midSlab.subarray(relStart, sliceEnd));
            }
          }
        }
        // 3. Coalesce onto an already in-flight full slab or mid sub-slab covering this range.
        const inFlightFull = this._inFlightSlabs.get(parentKey);
        if (inFlightFull) {
          this._stats.inFlightCoalesced += 1;
          const relStart = subStart - parentSlabIdx * fullSlabSize;
          const meta = this._inFlightSlabMeta.get(parentKey);
          if (meta && meta.isPrefetch) {
            if (!meta.prefetchHitCounted) {
              meta.prefetchHitCounted = true;
              this._stats.prefetchHits += 1;
              this._recordPrefetchConsumed(parentKey);
            }
            if (meta.waiter) {
              meta.promoted = true;
              this._promoteSlabWaiter(meta.waiter);
            }
          }
          return inFlightFull.then((slabBytes) => {
            if (!slabBytes || slabBytes.byteLength <= relStart) {
              return new Uint8Array(0);
            }
            const sliceEnd = Math.min(slabBytes.byteLength, relStart + unitSize);
            return relStart === 0 && sliceEnd === slabBytes.byteLength
              ? slabBytes
              : slabBytes.subarray(relStart, sliceEnd);
          });
        }
        if (midSize > unitSize) {
          const midIdx = Math.floor(subStart / midSize);
          const midKey = this._subSlabKey(url, midSize, midIdx);
          const inFlightMid = this._inFlightSlabs.get(midKey);
          if (inFlightMid) {
            this._stats.inFlightCoalesced += 1;
            const relStart = subStart - midIdx * midSize;
            return inFlightMid.then((slabBytes) => {
              if (!slabBytes || slabBytes.byteLength <= relStart) {
                return new Uint8Array(0);
              }
              const sliceEnd = Math.min(slabBytes.byteLength, relStart + unitSize);
              return relStart === 0 && sliceEnd === slabBytes.byteLength
                ? slabBytes
                : slabBytes.subarray(relStart, sliceEnd);
            });
          }
        }
        return null;
      };

      const resolveSingleSub = (subIndex, slotIdx) => {
        const key = this._subSlabKey(url, unitSize, subIndex);
        const memHit = this._touchSlab(key);
        if (memHit !== null) {
          this._stats.slabHits += 1;
          if (cacheFlagsOut) {
            cacheFlagsOut[slotIdx] = true;
          }
          return Promise.resolve(memHit);
        }

        const inFlight = this._inFlightSlabs.get(key);
        if (inFlight) {
          this._stats.inFlightCoalesced += 1;
          return inFlight;
        }

        const covering = resolveCoveringLargerSlab(subIndex * unitSize, slotIdx);
        if (covering !== null) {
          return covering;
        }

        this._stats.slabMisses += 1;
        return this._fetchSlab(url, subIndex, { unitSize });
      };

      const totalSubs = lastSub - firstSub + 1;
      if (totalSubs > 1 && this.getFileSize(url) === null) {
        return (async () => {
          const firstBytes = await resolveSingleSub(firstSub, 0);
          const results = [firstBytes];
          if (!firstBytes || firstBytes.byteLength < unitSize) {
            return results;
          }
          const knownSize = this.getFileSize(url);
          const clampedLast =
            knownSize !== null
              ? knownSize === 0
                ? firstSub
                : Math.min(lastSub, Math.floor((knownSize - 1) / unitSize))
              : lastSub;
          if (clampedLast > firstSub) {
            const rest = [];
            for (let s = firstSub + 1; s <= clampedLast; s += 1) {
              rest.push(resolveSingleSub(s, s - firstSub));
            }
            const restBytes = await Promise.all(rest);
            for (let i = 0; i < restBytes.length; i += 1) {
              results.push(restBytes[i]);
            }
          }
          return results;
        })();
      }

      const promises = new Array(totalSubs);
      for (let i = 0; i < totalSubs; i += 1) {
        promises[i] = resolveSingleSub(firstSub + i, i);
      }
      return Promise.all(promises);
    }

    hasInFlightOverlap(url, offset, length) {
      if (
        typeof url !== 'string' ||
        url.length === 0 ||
        !Number.isInteger(offset) ||
        offset < 0 ||
        !Number.isInteger(length) ||
        length <= 0
      ) {
        return false;
      }
      if (this._inFlightOpen.has(url)) {
        return true;
      }
      if (this._isSlabModeEnabled() && this._inFlightSlabs.size > 0) {
        const firstSlab = Math.floor(offset / this.slabSize);
        const lastSlab = Math.floor((offset + length - 1) / this.slabSize);
        for (let s = firstSlab; s <= lastSlab; s += 1) {
          if (this._inFlightSlabs.has(this._slabKey(url, s))) {
            return true;
          }
        }
        if (this._subSlabMidSize > 0) {
          const fMid = Math.floor(offset / this._subSlabMidSize);
          const lMid = Math.floor((offset + length - 1) / this._subSlabMidSize);
          for (let m = fMid; m <= lMid; m += 1) {
            if (this._inFlightSlabs.has(this._subSlabKey(url, this._subSlabMidSize, m))) {
              return true;
            }
          }
        }
        if (this._subSlabSmallSize > 0) {
          const fSmall = Math.floor(offset / this._subSlabSmallSize);
          const lSmall = Math.floor((offset + length - 1) / this._subSlabSmallSize);
          for (let s = fSmall; s <= lSmall; s += 1) {
            if (this._inFlightSlabs.has(this._subSlabKey(url, this._subSlabSmallSize, s))) {
              return true;
            }
          }
        }
      }
      if (this._inFlightChunks.size > 0) {
        const firstChunk = Math.floor(offset / this.chunkSize);
        const lastChunk = Math.floor((offset + length - 1) / this.chunkSize);
        for (let c = firstChunk; c <= lastChunk; c += 1) {
          if (this._inFlightChunks.has(this._chunkKey(url, c))) {
            return true;
          }
        }
      }
      return false;
    }

    _tryReadIntoSyncFromSubSlabMap(url, offset, effectiveLen, dst, dstOffset, subMap, unitSize) {
      const firstSub = Math.floor(offset / unitSize);
      const lastSub = Math.floor((offset + effectiveLen - 1) / unitSize);
      if (firstSub === lastSub) {
        const key = subMap.get(firstSub);
        const slab = key !== undefined ? this._touchSlab(key) : null;
        if (slab === null) {
          return -1;
        }
        this._stats.slabHits += 1;
        const slabStart = firstSub * unitSize;
        const sliceStart = offset - slabStart;
        const sliceEnd = Math.min(slab.byteLength, sliceStart + effectiveLen);
        const written = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
        if (written > 0) {
          if (sliceStart === 0 && sliceEnd === slab.byteLength) {
            dst.set(slab, dstOffset);
          } else if (written <= 64) {
            for (let j = 0; j < written; j += 1) {
              dst[dstOffset + j] = slab[sliceStart + j];
            }
          } else {
            dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset);
          }
          this._stats.bytesServedFromCache += written;
        }
        this._observeLocality(url, offset, effectiveLen);
        if (this._adaptiveSlabPolicy) {
          this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, this.slabSize);
        }
        return written;
      }

      const keysBuf = this._scratchKeys;
      const bufsBuf = this._scratchBufs;
      keysBuf.length = 0;
      bufsBuf.length = 0;
      try {
        for (let s = firstSub; s <= lastSub; s += 1) {
          const key = subMap.get(s);
          const slab = key !== undefined ? this._slabs.get(key) : undefined;
          if (slab === undefined) {
            return -1;
          }
          keysBuf.push(key);
          bufsBuf.push(slab);
        }
        let totalWritten = 0;
        const count = bufsBuf.length;
        for (let i = 0; i < count; i += 1) {
          const s = firstSub + i;
          const slab = this._touchSlabHit(keysBuf[i], bufsBuf[i]);
          this._stats.slabHits += 1;
          if (!slab || slab.byteLength === 0) {
            break;
          }
          const slabStart = s * unitSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          if (sliceEnd > sliceStart) {
            const len = sliceEnd - sliceStart;
            if (sliceStart === 0 && sliceEnd === slab.byteLength) {
              dst.set(slab, dstOffset + totalWritten);
            } else if (len <= 64) {
              for (let j = 0; j < len; j += 1) {
                dst[dstOffset + totalWritten + j] = slab[sliceStart + j];
              }
            } else {
              dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
            }
            totalWritten += len;
          }
          if (slab.byteLength < unitSize) {
            break;
          }
        }
        if (totalWritten > 0) {
          this._stats.bytesServedFromCache += totalWritten;
        }
        this._observeLocality(url, offset, effectiveLen);
        if (this._adaptiveSlabPolicy) {
          this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, this.slabSize);
        }
        return totalWritten;
      } finally {
        keysBuf.length = 0;
        bufsBuf.length = 0;
      }
    }

    _tryReadIntoSyncResolved(url, offset, effectiveLen, dst, dstOffset) {
      if (this._isSlabModeEnabled() && this._slabs.size > 0) {
        const urlSlabKeys = this._urlSlabKeys.get(url);
        if (urlSlabKeys !== undefined) {
          const slabSize = this.slabSize;
          const firstSlab = Math.floor(offset / slabSize);
          const lastSlab = Math.floor((offset + effectiveLen - 1) / slabSize);
          if (firstSlab === lastSlab) {
            const key = urlSlabKeys.get(firstSlab);
            const slab = key !== undefined ? this._touchSlab(key) : null;
            if (slab !== null) {
              this._stats.slabHits += 1;
              if (this._prefetchedSlabKeys.delete(key)) {
                this._stats.prefetchHits += 1;
                this._recordPrefetchConsumed(key);
              }
              const slabStart = firstSlab * slabSize;
              const sliceStart = offset - slabStart;
              const sliceEnd = Math.min(slab.byteLength, sliceStart + effectiveLen);
              const written = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
              if (written > 0) {
                if (sliceStart === 0 && sliceEnd === slab.byteLength) {
                  dst.set(slab, dstOffset);
                } else if (written <= 64) {
                  for (let j = 0; j < written; j += 1) {
                    dst[dstOffset + j] = slab[sliceStart + j];
                  }
                } else {
                  dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset);
                }
                this._stats.bytesServedFromCache += written;
              }
              this._observeLocality(url, offset, effectiveLen);
              if (this._adaptiveSlabPolicy) {
                this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, slabSize);
              }
              if (this.prefetchAheadSlabs > 0) {
                this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
              }
              return written;
            }
          } else {
            const keysBuf = this._scratchKeys;
            const bufsBuf = this._scratchBufs;
            keysBuf.length = 0;
            bufsBuf.length = 0;
            try {
              let allSlabsPresent = true;
              for (let s = firstSlab; s <= lastSlab; s += 1) {
                const key = urlSlabKeys.get(s);
                const slab = key !== undefined ? this._slabs.get(key) : undefined;
                if (slab === undefined) {
                  allSlabsPresent = false;
                  break;
                }
                keysBuf.push(key);
                bufsBuf.push(slab);
              }
              if (allSlabsPresent) {
                let totalWritten = 0;
                const count = bufsBuf.length;
                for (let i = 0; i < count; i += 1) {
                  const s = firstSlab + i;
                  const key = keysBuf[i];
                  const slab = this._touchSlabHit(key, bufsBuf[i]);
                  this._stats.slabHits += 1;
                  if (this._prefetchedSlabKeys.delete(key)) {
                    this._stats.prefetchHits += 1;
                    this._recordPrefetchConsumed(key);
                  }
                  if (!slab || slab.byteLength === 0) {
                    break;
                  }
                  const slabStart = s * slabSize;
                  const sliceStart = Math.max(0, offset - slabStart);
                  const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
                  if (sliceEnd > sliceStart) {
                    const len = sliceEnd - sliceStart;
                    if (sliceStart === 0 && sliceEnd === slab.byteLength) {
                      dst.set(slab, dstOffset + totalWritten);
                    } else if (len <= 64) {
                      for (let j = 0; j < len; j += 1) {
                        dst[dstOffset + totalWritten + j] = slab[sliceStart + j];
                      }
                    } else {
                      dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
                    }
                    totalWritten += len;
                  }
                  if (slab.byteLength < slabSize) {
                    break;
                  }
                }
                if (totalWritten > 0) {
                  this._stats.bytesServedFromCache += totalWritten;
                }
                this._observeLocality(url, offset, effectiveLen);
                if (this._adaptiveSlabPolicy) {
                  this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, slabSize);
                }
                if (this.prefetchAheadSlabs > 0) {
                  this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
                }
                return totalWritten;
              }
            } finally {
              keysBuf.length = 0;
              bufsBuf.length = 0;
            }
          }
        }
        if (this._urlSubSlabKeys.size > 0) {
          const subEntry = this._urlSubSlabKeys.get(url);
          if (subEntry !== undefined) {
            if (subEntry.mid !== null && this._subSlabMidSize > 0) {
              const hitMid = this._tryReadIntoSyncFromSubSlabMap(
                url,
                offset,
                effectiveLen,
                dst,
                dstOffset,
                subEntry.mid,
                this._subSlabMidSize,
              );
              if (hitMid >= 0) {
                return hitMid;
              }
            }
            if (subEntry.small !== null && this._subSlabSmallSize > 0) {
              const hitSmall = this._tryReadIntoSyncFromSubSlabMap(
                url,
                offset,
                effectiveLen,
                dst,
                dstOffset,
                subEntry.small,
                this._subSlabSmallSize,
              );
              if (hitSmall >= 0) {
                return hitSmall;
              }
            }
          }
        }
      }

      if (this._chunks.size > 0) {
        const urlChunkKeys = this._urlChunkKeys.get(url);
        if (urlChunkKeys !== undefined) {
          const chunkSize = this.chunkSize;
          const firstChunk = Math.floor(offset / chunkSize);
          const lastChunk = Math.floor((offset + effectiveLen - 1) / chunkSize);
          if (firstChunk === lastChunk) {
            const key = urlChunkKeys.get(firstChunk);
            const chunk = key !== undefined ? this._touchChunk(key) : null;
            if (chunk === null) {
              return -1;
            }
            this._stats.chunkHits += 1;
            const chunkStart = firstChunk * chunkSize;
            const sliceStart = offset - chunkStart;
            const sliceEnd = Math.min(chunk.byteLength, sliceStart + effectiveLen);
            const written = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
            if (written > 0) {
              if (sliceStart === 0 && sliceEnd === chunk.byteLength) {
                dst.set(chunk, dstOffset);
              } else if (written <= 64) {
                for (let j = 0; j < written; j += 1) {
                  dst[dstOffset + j] = chunk[sliceStart + j];
                }
              } else {
                dst.set(chunk.subarray(sliceStart, sliceEnd), dstOffset);
              }
              this._stats.bytesServedFromCache += written;
            }
            this._observeLocality(url, offset, effectiveLen);
            if (this._adaptiveSlabPolicy) {
              this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, chunkSize, this.slabSize);
            }
            return written;
          }
          const keysBuf = this._scratchKeys;
          const bufsBuf = this._scratchBufs;
          keysBuf.length = 0;
          bufsBuf.length = 0;
          try {
            for (let c = firstChunk; c <= lastChunk; c += 1) {
              const key = urlChunkKeys.get(c);
              const chunk = key !== undefined ? this._chunks.get(key) : undefined;
              if (chunk === undefined) {
                return -1;
              }
              keysBuf.push(key);
              bufsBuf.push(chunk);
            }
            let totalWritten = 0;
            const count = bufsBuf.length;
            for (let i = 0; i < count; i += 1) {
              const c = firstChunk + i;
              const chunk = this._touchChunkHit(keysBuf[i], bufsBuf[i]);
              this._stats.chunkHits += 1;
              if (!chunk || chunk.byteLength === 0) {
                break;
              }
              const chunkStart = c * chunkSize;
              const sliceStart = Math.max(0, offset - chunkStart);
              const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
              if (sliceEnd > sliceStart) {
                const len = sliceEnd - sliceStart;
                if (sliceStart === 0 && sliceEnd === chunk.byteLength) {
                  dst.set(chunk, dstOffset + totalWritten);
                } else if (len <= 64) {
                  for (let j = 0; j < len; j += 1) {
                    dst[dstOffset + totalWritten + j] = chunk[sliceStart + j];
                  }
                } else {
                  dst.set(chunk.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
                }
                totalWritten += len;
              }
              if (chunk.byteLength < chunkSize) {
                break;
              }
            }
            if (totalWritten > 0) {
              this._stats.bytesServedFromCache += totalWritten;
            }
            this._observeLocality(url, offset, effectiveLen);
            if (this._adaptiveSlabPolicy) {
              this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, chunkSize, this.slabSize);
            }
            return totalWritten;
          } finally {
            keysBuf.length = 0;
            bufsBuf.length = 0;
          }
        }
      }

      return -1;
    }

    tryReadIntoSync(url, offset, length, dst, dstOffset = 0) {
      if (
        !Number.isInteger(offset) ||
        offset < 0 ||
        !Number.isInteger(length) ||
        length < 0 ||
        !(dst instanceof Uint8Array) ||
        !Number.isInteger(dstOffset) ||
        dstOffset < 0 ||
        dstOffset > dst.byteLength
      ) {
        return -1;
      }
      if (length === 0) {
        return 0;
      }
      if (this._getNegative(url) !== null) {
        return -1;
      }

      let effectiveLen = Math.min(length, dst.byteLength - dstOffset);
      if (effectiveLen <= 0) {
        return 0;
      }
      const meta = this._touchMeta(url);
      if (meta && Number.isSafeInteger(meta.size)) {
        if (offset >= meta.size) {
          return 0;
        }
        effectiveLen = Math.min(effectiveLen, meta.size - offset);
        if (effectiveLen <= 0) {
          return 0;
        }
      }

      return this._tryReadIntoSyncResolved(url, offset, effectiveLen, dst, dstOffset);
    }

    async readInto(url, offset, length, dst, dstOffset = 0) {
      if (!Number.isInteger(offset) || offset < 0) {
        throw createErrnoError(-22, `Invalid read offset: ${offset}`);
      }
      if (!Number.isInteger(length) || length < 0) {
        throw createErrnoError(-22, `Invalid read length: ${length}`);
      }
      if (
        !(dst instanceof Uint8Array) ||
        !Number.isInteger(dstOffset) ||
        dstOffset < 0 ||
        dstOffset > dst.byteLength
      ) {
        throw createErrnoError(-22, 'Invalid destination buffer for readInto');
      }
      if (length === 0) {
        return 0;
      }

      const neg = this._getNegative(url);
      if (neg !== null) {
        this._stats.negativeHits += 1;
        throw this._makeHttpError(neg.status || 404, url, `${offset}..${offset + length - 1}`);
      }

      let effectiveLen = Math.min(length, dst.byteLength - dstOffset);
      if (effectiveLen <= 0) {
        return 0;
      }
      const meta = this._touchMeta(url);
      if (meta && Number.isSafeInteger(meta.size)) {
        if (offset >= meta.size) {
          return 0;
        }
        effectiveLen = Math.min(effectiveLen, meta.size - offset);
        if (effectiveLen <= 0) {
          return 0;
        }
      }

      const syncWritten = this._tryReadIntoSyncResolved(url, offset, effectiveLen, dst, dstOffset);
      if (syncWritten >= 0) {
        return syncWritten;
      }

      const useSlabForRead =
        this._isSlabModeEnabled() &&
        (!this._adaptiveSlabPolicy ||
          this._adaptiveSlabPolicy.classifyRead(
            url,
            offset,
            effectiveLen,
            this.slabSize,
            this.chunkSize,
          ) === 'slab');
      if (useSlabForRead) {
        const effectiveSlabSize = this._resolveEffectiveSlabSizeForRead(url, offset, effectiveLen);
        if (effectiveSlabSize < this.slabSize) {
          const firstSub = Math.floor(offset / effectiveSlabSize);
          const lastSub = Math.floor((offset + effectiveLen - 1) / effectiveSlabSize);
          const cacheFlags = new Array(lastSub - firstSub + 1).fill(false);
          const subSlabs = await this._getSubSlabRange(
            url,
            firstSub,
            lastSub,
            effectiveSlabSize,
            cacheFlags,
          );
          let totalWritten = 0;
          for (let i = 0; i < subSlabs.length; i += 1) {
            const subIndex = firstSub + i;
            const slab = subSlabs[i];
            if (!slab || slab.byteLength === 0) {
              break;
            }
            const slabStart = subIndex * effectiveSlabSize;
            const sliceStart = Math.max(0, offset - slabStart);
            const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
            if (sliceEnd > sliceStart) {
              const len = sliceEnd - sliceStart;
              if (sliceStart === 0 && sliceEnd === slab.byteLength) {
                dst.set(slab, dstOffset + totalWritten);
              } else if (len <= 64) {
                for (let j = 0; j < len; j += 1) {
                  dst[dstOffset + totalWritten + j] = slab[sliceStart + j];
                }
              } else {
                dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
              }
              totalWritten += len;
              if (cacheFlags[i] || this._opfsL2HitBuffers.has(slab)) {
                this._stats.bytesServedFromCache += len;
              }
            }
            if (slab.byteLength < effectiveSlabSize) {
              break;
            }
          }
          return totalWritten;
        }

        const slabSize = this.slabSize;
        const firstSlab = Math.floor(offset / slabSize);
        const lastSlab = Math.floor((offset + effectiveLen - 1) / slabSize);

        // Single-slab fast path: avoid cacheFlags/slabPromises arrays, closure, and Promise.all.
        if (firstSlab === lastSlab) {
          const key = this._slabKey(url, firstSlab);
          let fromMemCache = false;
          let slab = this._touchSlab(key);
          if (slab !== null) {
            this._stats.slabHits += 1;
            fromMemCache = true;
            if (this._prefetchedSlabKeys.delete(key)) {
              this._stats.prefetchHits += 1;
              this._recordPrefetchConsumed(key);
            }
          } else {
            const inFlight = this._inFlightSlabs.get(key);
            if (inFlight) {
              this._stats.inFlightCoalesced += 1;
              const inFlightMeta = this._inFlightSlabMeta.get(key);
              if (inFlightMeta && inFlightMeta.isPrefetch) {
                if (!inFlightMeta.prefetchHitCounted) {
                  inFlightMeta.prefetchHitCounted = true;
                  this._stats.prefetchHits += 1;
                  this._recordPrefetchConsumed(key);
                }
                if (inFlightMeta.waiter) {
                  inFlightMeta.promoted = true;
                  this._promoteSlabWaiter(inFlightMeta.waiter);
                }
              }
              slab = await inFlight;
            } else {
              this._stats.slabMisses += 1;
              slab = await this._fetchSlab(url, firstSlab);
            }
          }

          let totalWritten = 0;
          if (slab && slab.byteLength > 0) {
            const slabStart = firstSlab * slabSize;
            const sliceStart = offset - slabStart;
            const sliceEnd = Math.min(slab.byteLength, sliceStart + effectiveLen);
            if (sliceEnd > sliceStart) {
              const len = sliceEnd - sliceStart;
              if (sliceStart === 0 && sliceEnd === slab.byteLength) {
                dst.set(slab, dstOffset);
              } else if (len <= 64) {
                for (let j = 0; j < len; j += 1) {
                  dst[dstOffset + j] = slab[sliceStart + j];
                }
              } else {
                dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset);
              }
              totalWritten = len;
              if (fromMemCache || this._opfsL2HitBuffers.has(slab)) {
                this._stats.bytesServedFromCache += len;
              }
            }
          }
          if (this.prefetchAheadSlabs > 0) {
            this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
          }
          return totalWritten;
        }

        const cacheFlags = new Array(lastSlab - firstSlab + 1).fill(false);
        const slabs = await this._getSlabRange(url, firstSlab, lastSlab, cacheFlags);

        let totalWritten = 0;
        for (let i = 0; i < slabs.length; i += 1) {
          const slabIndex = firstSlab + i;
          const slab = slabs[i];
          if (!slab || slab.byteLength === 0) {
            break;
          }
          const slabStart = slabIndex * slabSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          if (sliceEnd > sliceStart) {
            const len = sliceEnd - sliceStart;
            if (sliceStart === 0 && sliceEnd === slab.byteLength) {
              dst.set(slab, dstOffset + totalWritten);
            } else if (len <= 64) {
              for (let j = 0; j < len; j += 1) {
                dst[dstOffset + totalWritten + j] = slab[sliceStart + j];
              }
            } else {
              dst.set(slab.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
            }
            totalWritten += len;
            if (cacheFlags[i] || this._opfsL2HitBuffers.has(slab)) {
              this._stats.bytesServedFromCache += len;
            }
          }
          if (slab.byteLength < slabSize) {
            break;
          }
        }
        if (this.prefetchAheadSlabs > 0) {
          this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
        }
        return totalWritten;
      }

      if (this._adaptiveSlabPolicy) {
        if (this._prefetchWaitQueue.length > 0) {
          this._cancelQueuedPrefetchesForUrl(url);
        }
        const tracker = this._streamTrackers.get(url);
        if (tracker && !this._adaptiveSlabPolicy.isUrlInSlabTier(url)) {
          tracker.sequentialCount = 0;
        }
      }
      this._observeLocality(url, offset, effectiveLen);

      const chunkSize = this.chunkSize;
      const firstChunk = Math.floor(offset / chunkSize);
      const lastChunk = Math.floor((offset + effectiveLen - 1) / chunkSize);
      const chunks = await this._getChunkRange(url, firstChunk, lastChunk);

      let totalWritten = 0;
      for (let i = 0; i < chunks.length; i += 1) {
        const chunkIndex = firstChunk + i;
        const chunk = chunks[i];
        if (!chunk || chunk.byteLength === 0) {
          break;
        }
        const chunkStart = chunkIndex * chunkSize;
        const sliceStart = Math.max(0, offset - chunkStart);
        const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
        if (sliceEnd > sliceStart) {
          const len = sliceEnd - sliceStart;
          if (sliceStart === 0 && sliceEnd === chunk.byteLength) {
            dst.set(chunk, dstOffset + totalWritten);
          } else if (len <= 64) {
            for (let j = 0; j < len; j += 1) {
              dst[dstOffset + totalWritten + j] = chunk[sliceStart + j];
            }
          } else {
            dst.set(chunk.subarray(sliceStart, sliceEnd), dstOffset + totalWritten);
          }
          totalWritten += len;
          if (this._opfsL2HitBuffers.has(chunk)) {
            this._stats.bytesServedFromCache += len;
          }
        }
        if (chunk.byteLength < chunkSize) {
          break;
        }
      }
      return totalWritten;
    }

    _tryReadSyncFromSubSlabMap(url, offset, effectiveLen, copy, subMap, unitSize) {
      const firstSub = Math.floor(offset / unitSize);
      const lastSub = Math.floor((offset + effectiveLen - 1) / unitSize);
      if (firstSub === lastSub) {
        const key = subMap.get(firstSub);
        const slab = key !== undefined ? this._touchSlab(key) : null;
        if (slab === null) {
          return null;
        }
        this._stats.slabHits += 1;
        const slabStart = firstSub * unitSize;
        const sliceStart = offset - slabStart;
        const sliceEnd = Math.min(slab.byteLength, sliceStart + effectiveLen);
        const byteLen = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
        if (byteLen > 0) {
          this._stats.bytesServedFromCache += byteLen;
        }
        this._observeLocality(url, offset, effectiveLen);
        if (this._adaptiveSlabPolicy) {
          this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, this.slabSize);
        }
        if (byteLen === 0) {
          return new Uint8Array(0);
        }
        return copy ? slab.slice(sliceStart, sliceEnd) : slab.subarray(sliceStart, sliceEnd);
      }

      const keysBuf = this._scratchKeys;
      const bufsBuf = this._scratchBufs;
      keysBuf.length = 0;
      bufsBuf.length = 0;
      try {
        for (let s = firstSub; s <= lastSub; s += 1) {
          const key = subMap.get(s);
          const slab = key !== undefined ? this._slabs.get(key) : undefined;
          if (slab === undefined) {
            return null;
          }
          keysBuf.push(key);
          bufsBuf.push(slab);
        }
        let totalBytes = 0;
        let usedCount = 0;
        const count = bufsBuf.length;
        for (let i = 0; i < count; i += 1) {
          const s = firstSub + i;
          const slab = this._touchSlabHit(keysBuf[i], bufsBuf[i]);
          this._stats.slabHits += 1;
          if (!slab || slab.byteLength === 0) {
            break;
          }
          const slabStart = s * unitSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          if (sliceEnd > sliceStart) {
            totalBytes += sliceEnd - sliceStart;
          }
          usedCount = i + 1;
          if (slab.byteLength < unitSize) {
            break;
          }
        }
        if (totalBytes > 0) {
          this._stats.bytesServedFromCache += totalBytes;
        }
        this._observeLocality(url, offset, effectiveLen);
        if (this._adaptiveSlabPolicy) {
          this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, this.slabSize);
        }
        if (!copy && usedCount === 1) {
          const slab = bufsBuf[0];
          const slabStart = firstSub * unitSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          return sliceEnd > sliceStart ? slab.subarray(sliceStart, sliceEnd) : new Uint8Array(0);
        }
        const out = new Uint8Array(totalBytes);
        let cursor = 0;
        for (let i = 0; i < usedCount; i += 1) {
          const slab = bufsBuf[i];
          const slabStart = (firstSub + i) * unitSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          const len = sliceEnd - sliceStart;
          if (len > 0) {
            if (sliceStart === 0 && sliceEnd === slab.byteLength) {
              out.set(slab, cursor);
            } else {
              out.set(slab.subarray(sliceStart, sliceEnd), cursor);
            }
            cursor += len;
          }
        }
        return out;
      } finally {
        keysBuf.length = 0;
        bufsBuf.length = 0;
      }
    }

    _tryReadSyncResolved(url, offset, effectiveLen, copy) {
      if (this._isSlabModeEnabled() && this._slabs.size > 0) {
        const urlSlabKeys = this._urlSlabKeys.get(url);
        if (urlSlabKeys !== undefined) {
          const slabSize = this.slabSize;
          const firstSlab = Math.floor(offset / slabSize);
          const lastSlab = Math.floor((offset + effectiveLen - 1) / slabSize);
          if (firstSlab === lastSlab) {
            const key = urlSlabKeys.get(firstSlab);
            const slab = key !== undefined ? this._touchSlab(key) : null;
            if (slab !== null) {
              this._stats.slabHits += 1;
              if (this._prefetchedSlabKeys.delete(key)) {
                this._stats.prefetchHits += 1;
                this._recordPrefetchConsumed(key);
              }
              const slabStart = firstSlab * slabSize;
              const sliceStart = offset - slabStart;
              const sliceEnd = Math.min(slab.byteLength, sliceStart + effectiveLen);
              const byteLen = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
              if (byteLen > 0) {
                this._stats.bytesServedFromCache += byteLen;
              }
              this._observeLocality(url, offset, effectiveLen);
              if (this._adaptiveSlabPolicy) {
                this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, slabSize);
              }
              if (this.prefetchAheadSlabs > 0) {
                this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
              }
              if (byteLen === 0) {
                return new Uint8Array(0);
              }
              return copy ? slab.slice(sliceStart, sliceEnd) : slab.subarray(sliceStart, sliceEnd);
            }
          } else {
            const keysBuf = this._scratchKeys;
            const bufsBuf = this._scratchBufs;
            keysBuf.length = 0;
            bufsBuf.length = 0;
            try {
              let allSlabsPresent = true;
              for (let s = firstSlab; s <= lastSlab; s += 1) {
                const key = urlSlabKeys.get(s);
                const slab = key !== undefined ? this._slabs.get(key) : undefined;
                if (slab === undefined) {
                  allSlabsPresent = false;
                  break;
                }
                keysBuf.push(key);
                bufsBuf.push(slab);
              }
              if (allSlabsPresent) {
                let totalBytes = 0;
                let usedCount = 0;
                const count = bufsBuf.length;
                for (let i = 0; i < count; i += 1) {
                  const s = firstSlab + i;
                  const key = keysBuf[i];
                  const slab = this._touchSlabHit(key, bufsBuf[i]);
                  this._stats.slabHits += 1;
                  if (this._prefetchedSlabKeys.delete(key)) {
                    this._stats.prefetchHits += 1;
                    this._recordPrefetchConsumed(key);
                  }
                  if (!slab || slab.byteLength === 0) {
                    break;
                  }
                  const slabStart = s * slabSize;
                  const sliceStart = Math.max(0, offset - slabStart);
                  const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
                  if (sliceEnd > sliceStart) {
                    totalBytes += sliceEnd - sliceStart;
                  }
                  usedCount = i + 1;
                  if (slab.byteLength < slabSize) {
                    break;
                  }
                }
                if (totalBytes > 0) {
                  this._stats.bytesServedFromCache += totalBytes;
                }
                this._observeLocality(url, offset, effectiveLen);
                if (this._adaptiveSlabPolicy) {
                  this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, this.chunkSize, slabSize);
                }
                if (this.prefetchAheadSlabs > 0) {
                  this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
                }
                if (!copy && usedCount === 1) {
                  const slab = bufsBuf[0];
                  const slabStart = firstSlab * slabSize;
                  const sliceStart = Math.max(0, offset - slabStart);
                  const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
                  return sliceEnd > sliceStart ? slab.subarray(sliceStart, sliceEnd) : new Uint8Array(0);
                }
                const out = new Uint8Array(totalBytes);
                let cursor = 0;
                for (let i = 0; i < usedCount; i += 1) {
                  const slab = bufsBuf[i];
                  const slabStart = (firstSlab + i) * slabSize;
                  const sliceStart = Math.max(0, offset - slabStart);
                  const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
                  const len = sliceEnd - sliceStart;
                  if (len > 0) {
                    if (sliceStart === 0 && sliceEnd === slab.byteLength) {
                      out.set(slab, cursor);
                    } else {
                      out.set(slab.subarray(sliceStart, sliceEnd), cursor);
                    }
                    cursor += len;
                  }
                }
                return out;
              }
            } finally {
              keysBuf.length = 0;
              bufsBuf.length = 0;
            }
          }
        }
        if (this._urlSubSlabKeys.size > 0) {
          const subEntry = this._urlSubSlabKeys.get(url);
          if (subEntry !== undefined) {
            if (subEntry.mid !== null && this._subSlabMidSize > 0) {
              const hitMid = this._tryReadSyncFromSubSlabMap(
                url,
                offset,
                effectiveLen,
                copy,
                subEntry.mid,
                this._subSlabMidSize,
              );
              if (hitMid !== null) {
                return hitMid;
              }
            }
            if (subEntry.small !== null && this._subSlabSmallSize > 0) {
              const hitSmall = this._tryReadSyncFromSubSlabMap(
                url,
                offset,
                effectiveLen,
                copy,
                subEntry.small,
                this._subSlabSmallSize,
              );
              if (hitSmall !== null) {
                return hitSmall;
              }
            }
          }
        }
      }

      if (this._chunks.size > 0) {
        const urlChunkKeys = this._urlChunkKeys.get(url);
        if (urlChunkKeys !== undefined) {
          const chunkSize = this.chunkSize;
          const firstChunk = Math.floor(offset / chunkSize);
          const lastChunk = Math.floor((offset + effectiveLen - 1) / chunkSize);
          if (firstChunk === lastChunk) {
            const key = urlChunkKeys.get(firstChunk);
            const chunk = key !== undefined ? this._touchChunk(key) : null;
            if (chunk === null) {
              return null;
            }
            this._stats.chunkHits += 1;
            const chunkStart = firstChunk * chunkSize;
            const sliceStart = offset - chunkStart;
            const sliceEnd = Math.min(chunk.byteLength, sliceStart + effectiveLen);
            const byteLen = sliceEnd > sliceStart ? sliceEnd - sliceStart : 0;
            if (byteLen > 0) {
              this._stats.bytesServedFromCache += byteLen;
            }
            this._observeLocality(url, offset, effectiveLen);
            if (this._adaptiveSlabPolicy) {
              this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, chunkSize, this.slabSize);
            }
            if (byteLen === 0) {
              return new Uint8Array(0);
            }
            return copy ? chunk.slice(sliceStart, sliceEnd) : chunk.subarray(sliceStart, sliceEnd);
          }
          const keysBuf = this._scratchKeys;
          const bufsBuf = this._scratchBufs;
          keysBuf.length = 0;
          bufsBuf.length = 0;
          try {
            let allChunksPresent = true;
            for (let c = firstChunk; c <= lastChunk; c += 1) {
              const key = urlChunkKeys.get(c);
              const chunk = key !== undefined ? this._chunks.get(key) : undefined;
              if (chunk === undefined) {
                allChunksPresent = false;
                break;
              }
              keysBuf.push(key);
              bufsBuf.push(chunk);
            }
            if (allChunksPresent) {
              let totalBytes = 0;
              let usedCount = 0;
              const count = bufsBuf.length;
              for (let i = 0; i < count; i += 1) {
                const c = firstChunk + i;
                const chunk = this._touchChunkHit(keysBuf[i], bufsBuf[i]);
                this._stats.chunkHits += 1;
                if (!chunk || chunk.byteLength === 0) {
                  break;
                }
                const chunkStart = c * chunkSize;
                const sliceStart = Math.max(0, offset - chunkStart);
                const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
                if (sliceEnd > sliceStart) {
                  totalBytes += sliceEnd - sliceStart;
                }
                usedCount = i + 1;
                if (chunk.byteLength < chunkSize) {
                  break;
                }
              }
              if (totalBytes > 0) {
                this._stats.bytesServedFromCache += totalBytes;
              }
              this._observeLocality(url, offset, effectiveLen);
              if (this._adaptiveSlabPolicy) {
                this._adaptiveSlabPolicy.observeHit(url, offset, effectiveLen, chunkSize, this.slabSize);
              }
              if (!copy && usedCount === 1) {
                const chunk = bufsBuf[0];
                const chunkStart = firstChunk * chunkSize;
                const sliceStart = Math.max(0, offset - chunkStart);
                const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
                return sliceEnd > sliceStart ? chunk.subarray(sliceStart, sliceEnd) : new Uint8Array(0);
              }
              const out = new Uint8Array(totalBytes);
              let cursor = 0;
              for (let i = 0; i < usedCount; i += 1) {
                const chunk = bufsBuf[i];
                const chunkStart = (firstChunk + i) * chunkSize;
                const sliceStart = Math.max(0, offset - chunkStart);
                const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
                const len = sliceEnd - sliceStart;
                if (len > 0) {
                  if (sliceStart === 0 && sliceEnd === chunk.byteLength) {
                    out.set(chunk, cursor);
                  } else {
                    out.set(chunk.subarray(sliceStart, sliceEnd), cursor);
                  }
                  cursor += len;
                }
              }
              return out;
            }
          } finally {
            keysBuf.length = 0;
            bufsBuf.length = 0;
          }
        }
      }

      return null;
    }

    tryReadSync(url, offset, length, options = {}) {
      if (!Number.isInteger(offset) || offset < 0) {
        return null;
      }
      if (!Number.isInteger(length) || length < 0) {
        return null;
      }
      if (length === 0) {
        return new Uint8Array(0);
      }
      if (this._getNegative(url) !== null) {
        return null;
      }

      let effectiveLen = length;
      const meta = this._touchMeta(url);
      if (meta && Number.isSafeInteger(meta.size)) {
        if (offset >= meta.size) {
          return new Uint8Array(0);
        }
        effectiveLen = Math.min(length, meta.size - offset);
        if (effectiveLen <= 0) {
          return new Uint8Array(0);
        }
      }

      const copy = !options || options.copy !== false;
      return this._tryReadSyncResolved(url, offset, effectiveLen, copy);
    }

    async read(url, offset, length) {
      if (!Number.isInteger(offset) || offset < 0) {
        throw createErrnoError(-22, `Invalid read offset: ${offset}`);
      }
      if (!Number.isInteger(length) || length < 0) {
        throw createErrnoError(-22, `Invalid read length: ${length}`);
      }
      if (length === 0) {
        return new Uint8Array(0);
      }

      const neg = this._getNegative(url);
      if (neg !== null) {
        this._stats.negativeHits += 1;
        throw this._makeHttpError(neg.status || 404, url, `${offset}..${offset + length - 1}`);
      }

      let effectiveLen = length;
      const meta = this._touchMeta(url);
      if (meta && Number.isSafeInteger(meta.size)) {
        if (offset >= meta.size) {
          return new Uint8Array(0);
        }
        effectiveLen = Math.min(length, meta.size - offset);
        if (effectiveLen <= 0) {
          return new Uint8Array(0);
        }
      }

      const syncHit = this._tryReadSyncResolved(url, offset, effectiveLen, true);
      if (syncHit !== null) {
        return syncHit;
      }

      const useSlabForRead =
        this._isSlabModeEnabled() &&
        (!this._adaptiveSlabPolicy ||
          this._adaptiveSlabPolicy.classifyRead(
            url,
            offset,
            effectiveLen,
            this.slabSize,
            this.chunkSize,
          ) === 'slab');
      if (useSlabForRead) {
        const effectiveSlabSize = this._resolveEffectiveSlabSizeForRead(url, offset, effectiveLen);
        if (effectiveSlabSize < this.slabSize) {
          const firstSub = Math.floor(offset / effectiveSlabSize);
          const lastSub = Math.floor((offset + effectiveLen - 1) / effectiveSlabSize);
          const cacheFlags = new Array(lastSub - firstSub + 1).fill(false);
          const subSlabs = await this._getSubSlabRange(
            url,
            firstSub,
            lastSub,
            effectiveSlabSize,
            cacheFlags,
          );
          if (subSlabs.length === 1) {
            const slab = subSlabs[0];
            if (!slab || slab.byteLength === 0) {
              return new Uint8Array(0);
            }
            const slabStart = firstSub * effectiveSlabSize;
            const sliceStart = Math.max(0, offset - slabStart);
            const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
            if (sliceEnd <= sliceStart) {
              return new Uint8Array(0);
            }
            const out = slab.slice(sliceStart, sliceEnd);
            if (cacheFlags[0] || this._opfsL2HitBuffers.has(slab)) {
              this._stats.bytesServedFromCache += out.byteLength;
            }
            return out;
          }

          const slices = [];
          let totalBytes = 0;
          for (let i = 0; i < subSlabs.length; i += 1) {
            const subIndex = firstSub + i;
            const slab = subSlabs[i];
            if (!slab || slab.byteLength === 0) {
              break;
            }
            const slabStart = subIndex * effectiveSlabSize;
            const sliceStart = Math.max(0, offset - slabStart);
            const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
            if (sliceEnd > sliceStart) {
              const part = slab.subarray(sliceStart, sliceEnd);
              slices.push(part);
              totalBytes += part.byteLength;
              if (cacheFlags[i] || this._opfsL2HitBuffers.has(slab)) {
                this._stats.bytesServedFromCache += part.byteLength;
              }
            }
            if (slab.byteLength < effectiveSlabSize) {
              break;
            }
          }
          const out = new Uint8Array(totalBytes);
          let cursor = 0;
          for (let i = 0; i < slices.length; i += 1) {
            const part = slices[i];
            out.set(part, cursor);
            cursor += part.byteLength;
          }
          return out;
        }

        const firstSlab = Math.floor(offset / this.slabSize);
        const lastSlab = Math.floor((offset + effectiveLen - 1) / this.slabSize);
        const cacheFlags = new Array(lastSlab - firstSlab + 1).fill(false);
        const slabs = await this._getSlabRange(url, firstSlab, lastSlab, cacheFlags);

        if (slabs.length === 1) {
          const slab = slabs[0];
          let out;
          if (!slab || slab.byteLength === 0) {
            out = new Uint8Array(0);
          } else {
            const slabStart = firstSlab * this.slabSize;
            const sliceStart = Math.max(0, offset - slabStart);
            const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
            if (sliceEnd > sliceStart) {
              out = slab.slice(sliceStart, sliceEnd);
              if (cacheFlags[0] || this._opfsL2HitBuffers.has(slab)) {
                this._stats.bytesServedFromCache += out.byteLength;
              }
            } else {
              out = new Uint8Array(0);
            }
          }
          if (this.prefetchAheadSlabs > 0) {
            this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
          }
          return out;
        }

        const slices = [];
        let totalBytes = 0;
        for (let i = 0; i < slabs.length; i += 1) {
          const slabIndex = firstSlab + i;
          const slab = slabs[i];
          if (!slab || slab.byteLength === 0) {
            break;
          }
          const slabStart = slabIndex * this.slabSize;
          const sliceStart = Math.max(0, offset - slabStart);
          const sliceEnd = Math.min(slab.byteLength, offset + effectiveLen - slabStart);
          if (sliceEnd > sliceStart) {
            const part = slab.subarray(sliceStart, sliceEnd);
            slices.push(part);
            totalBytes += part.byteLength;
            if (cacheFlags[i] || this._opfsL2HitBuffers.has(slab)) {
              this._stats.bytesServedFromCache += part.byteLength;
            }
          }
          if (slab.byteLength < this.slabSize) {
            break;
          }
        }

        const out = new Uint8Array(totalBytes);
        let cursor = 0;
        for (let i = 0; i < slices.length; i += 1) {
          const part = slices[i];
          out.set(part, cursor);
          cursor += part.byteLength;
        }
        if (this.prefetchAheadSlabs > 0) {
          this._recordSequentialAccess(url, offset, effectiveLen, lastSlab);
        }
        return out;
      }

      if (this._adaptiveSlabPolicy) {
        if (this._prefetchWaitQueue.length > 0) {
          this._cancelQueuedPrefetchesForUrl(url);
        }
        const tracker = this._streamTrackers.get(url);
        if (tracker && !this._adaptiveSlabPolicy.isUrlInSlabTier(url)) {
          tracker.sequentialCount = 0;
        }
      }
      this._observeLocality(url, offset, effectiveLen);

      const firstChunk = Math.floor(offset / this.chunkSize);
      const lastChunk = Math.floor((offset + effectiveLen - 1) / this.chunkSize);
      const chunks = await this._getChunkRange(url, firstChunk, lastChunk);

      if (chunks.length === 1) {
        const chunk = chunks[0];
        if (!chunk || chunk.byteLength === 0) {
          return new Uint8Array(0);
        }
        const chunkStart = firstChunk * this.chunkSize;
        const sliceStart = Math.max(0, offset - chunkStart);
        const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
        if (sliceEnd <= sliceStart) {
          return new Uint8Array(0);
        }
        const out = chunk.slice(sliceStart, sliceEnd);
        if (this._opfsL2HitBuffers.has(chunk)) {
          this._stats.bytesServedFromCache += out.byteLength;
        }
        return out;
      }

      const slices = [];
      let totalBytes = 0;

      for (let i = 0; i < chunks.length; i += 1) {
        const chunkIndex = firstChunk + i;
        const chunk = chunks[i];
        if (!chunk || chunk.byteLength === 0) {
          break;
        }
        const chunkStart = chunkIndex * this.chunkSize;
        const sliceStart = Math.max(0, offset - chunkStart);
        const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLen - chunkStart);
        if (sliceEnd > sliceStart) {
          const part = chunk.subarray(sliceStart, sliceEnd);
          slices.push(part);
          totalBytes += part.byteLength;
          if (this._opfsL2HitBuffers.has(chunk)) {
            this._stats.bytesServedFromCache += part.byteLength;
          }
        }
        if (chunk.byteLength < this.chunkSize) {
          break;
        }
      }

      // Always return a fresh owned buffer so callers cannot mutate cached chunks.
      const out = new Uint8Array(totalBytes);
      let cursor = 0;
      for (let i = 0; i < slices.length; i += 1) {
        const part = slices[i];
        out.set(part, cursor);
        cursor += part.byteLength;
      }
      return out;
    }

    clear() {
      this._chunks.clear();
      this._slabs.clear();
      this._urlChunkKeys.clear();
      this._urlSlabKeys.clear();
      this._urlSubSlabKeys.clear();
      this._subSlabCount = 0;
      this._urlLocality.clear();
      this._urlLocalityMruUrl = null;
      this._probationSlabs.clear();
      this._protectedSlabs.clear();
      this._probationSlabBytes = 0;
      this._protectedSlabBytes = 0;
      this._fileMetaMruUrl = null;
      this._chunkMruKey = null;
      this._slabMruKey = null;
      this._probationSlabMruKey = null;
      this._protectedSlabMruKey = null;
      this._streamTrackerMruUrl = null;
      this._slabLastSwitch.clear();
      this._lastAccessedSlabKey = null;
      this._prefetchedSlabKeys.clear();
      this._urlPrefetchBackoff.clear();
      this._fileMeta.clear();
      this._fileFingerprints.clear();
      this._negativeCache.clear();
      this._streamTrackers.clear();
      if (this._adaptiveSlabPolicy) {
        this._adaptiveSlabPolicy.clear();
      }
      if (this._opfsStore) {
        this._opfsStore.clear();
      }
      this._bytesCached = 0;
      this._slabBytesCached = 0;
    }

    resetStats() {
      this._stats.chunkHits = 0;
      this._stats.chunkMisses = 0;
      this._stats.slabHits = 0;
      this._stats.slabMisses = 0;
      this._stats.slabEvictions = 0;
      this._stats.slabNetworkFetches = 0;
      this._stats.slabPrefetchesScheduled = 0;
      this._stats.slabPrefetchesCompleted = 0;
      this._stats.slabPrefetchErrors = 0;
      this._stats.slabPrefetchWasted = 0;
      this._stats.slabPrefetchCancelled = 0;
      this._stats.slabProtectedPromotions = 0;
      this._stats.subSlabFetches = 0;
      this._stats.adaptiveSlabDowngrades = 0;
      this._stats.adaptiveSlabUpgrades = 0;
      this._stats.prefetchHits = 0;
      this._stats.peakConcurrentSlabFetches = 0;
      this._stats.metaHits = 0;
      this._stats.metaMisses = 0;
      this._stats.negativeHits = 0;
      this._stats.inFlightCoalesced = 0;
      this._stats.networkFetches = 0;
      this._stats.bytesFetched = 0;
      this._stats.bytesServedFromCache = 0;
      this._stats.evictions = 0;
      this._stats.opfsL2Hits = 0;
      this._stats.opfsL2Misses = 0;
      this._stats.opfsL2Writes = 0;
      this._stats.opfsL2WriteErrors = 0;
      this._stats.opfsL2WriteDrops = 0;
      this._stats.opfsL2ProactiveEvictions = 0;
      this._stats.opfsL2Invalidations = 0;
      this._stats.memoryReclaims = 0;
      this._stats.bytesReclaimed = 0;
    }

    reset() {
      this.clear();
      this.resetStats();
    }

    destroy() {
      const cancelWaiter = (w) => {
        w.cancelled = true;
        w.resolve(false);
      };
      this._demandWaitQueue.drainAll(cancelWaiter);
      this._prefetchWaitQueue.drainAll(cancelWaiter);
      this._inFlightChunks.clear();
      this._inFlightSlabs.clear();
      this._inFlightSlabMeta.clear();
      this._inFlightOpen.clear();
      this._pendingPrefetches.clear();
      this.clear();
      this._activePrefetchSlabFetches = 0;
      if (this._ownsRangeBatchClient && this._rangeBatchClient && typeof this._rangeBatchClient.destroy === 'function') {
        this._rangeBatchClient.destroy();
      }
      if (this._opfsStore && typeof this._opfsStore.destroy === 'function') {
        this._opfsStore.destroy();
      }
      this.resetStats();
    }

    getStats() {
      const cacheHits =
        this._stats.chunkHits + this._stats.slabHits + this._stats.opfsL2Hits;
      const cacheMisses = this._stats.chunkMisses + this._stats.slabMisses;
      return {
        hits: this._stats.chunkHits,
        misses: this._stats.chunkMisses,
        cacheHits,
        cacheMisses,
        slabCacheHits: this._stats.slabHits,
        slabCacheMisses: this._stats.slabMisses,
        slabEvictions: this._stats.slabEvictions,
        slabNetworkFetches: this._stats.slabNetworkFetches,
        slabBytesCached: this._slabBytesCached,
        slabMaxBytes: this.slabMaxBytes,
        slabSize: this.slabSize,
        slabEntries: this._slabs.size,
        slabPrefetchesScheduled: this._stats.slabPrefetchesScheduled,
        slabPrefetchesCompleted: this._stats.slabPrefetchesCompleted,
        slabPrefetchErrors: this._stats.slabPrefetchErrors,
        slabPrefetchWasted: this._stats.slabPrefetchWasted,
        slabPrefetchCancelled: this._stats.slabPrefetchCancelled,
        slabProtectedEntries: this._protectedSlabs.size,
        slabProbationEntries: this._probationSlabs.size,
        slabProtectedPromotions: this._stats.slabProtectedPromotions,
        subSlabEntries: this._subSlabCount,
        subSlabFetches: this._stats.subSlabFetches,
        adaptiveSlabDowngrades: this._stats.adaptiveSlabDowngrades,
        adaptiveSlabUpgrades: this._stats.adaptiveSlabUpgrades,
        prefetchHits: this._stats.prefetchHits,
        prefetchAheadSlabs: this.prefetchAheadSlabs,
        maxConcurrentSlabFetches: this.maxConcurrentSlabFetches,
        activeSlabFetches: this._activeSlabFetches,
        peakConcurrentSlabFetches: this._stats.peakConcurrentSlabFetches,
        metaHits: this._stats.metaHits,
        metaMisses: this._stats.metaMisses,
        negativeHits: this._stats.negativeHits,
        negativeEntries: this._negativeCache.size,
        inFlightCoalesced: this._stats.inFlightCoalesced,
        inflightCoalesced: this._stats.inFlightCoalesced,
        networkFetches: this._stats.networkFetches,
        bytesFetched: this._stats.bytesFetched,
        bytesServedFromCache: this._stats.bytesServedFromCache,
        evictions: this._stats.evictions,
        opfsL2Hits: this._stats.opfsL2Hits,
        opfsL2Misses: this._stats.opfsL2Misses,
        opfsL2Writes: this._stats.opfsL2Writes,
        opfsL2WriteErrors: this._stats.opfsL2WriteErrors,
        opfsL2WriteDrops: this._stats.opfsL2WriteDrops,
        opfsL2ProactiveEvictions: this._stats.opfsL2ProactiveEvictions,
        opfsL2Invalidations: this._stats.opfsL2Invalidations,
        opfsL2QueuedBytes: this._opfsStore ? this._opfsStore.queuedBytes : 0,
        opfsL2TotalBytes: this._opfsStore ? this._opfsStore.totalTrackedBytes : 0,
        opfsL2MaxBytes: this.opfsL2MaxBytes,
        opfsL2TrackedEntries: this._opfsStore ? this._opfsStore._opfsL2Entries.size : 0,
        opfsL2QuotaPressure:
          this._opfsStore && this._opfsStore._lastQuotaBudget
            ? this._opfsStore._lastQuotaBudget.pressure
            : 'unknown',
        memoryReclaims: this._stats.memoryReclaims,
        bytesReclaimed: this._stats.bytesReclaimed,
        bytesCached: this._bytesCached,
        maxBytes: this.maxBytes,
        sharedRamBudgetBytes: this._isSharedBudgetActive() ? this._getSharedRamBudgetBytes() : 0,
        totalBytesCached: this._bytesCached + this._slabBytesCached,
        chunkSize: this.chunkSize,
        entries: this._chunks.size,
        filesIndexed: this._fileMeta.size,
        perfProfile: this._perfProfileName,
        adaptiveSlabSizing: this.adaptiveSlabSizing,
        adaptiveSubSlabSizing: this._isAdaptiveSubSlabEnabled(),
        adaptiveSlabMinBytes: this._subSlabSmallSize,
        adaptiveSlabMidBytes: this._subSlabMidSize,
        ...(this._adaptiveSlabPolicy ? { adaptiveSlab: this._adaptiveSlabPolicy.getStats() } : {}),
        ...(this._rangeBatchClient ? { rangeBatch: this._rangeBatchClient.getStats() } : {}),
      };
    }
  }

  const exportedApi = Object.freeze({
    RPF_URI_PREFIX,
    FALLBACK_IO_PERF_PROFILES,
    DEFAULT_IMMUTABLE_CHUNK_SIZE,
    DEFAULT_IMMUTABLE_MAX_BYTES,
    DEFAULT_SLAB_SIZE,
    DEFAULT_SLAB_MAX_BYTES,
    LOW_RAM_SLAB_MAX_BYTES,
    RPF_HEADER_PROTECT_BYTES,
    MAX_SLAB_SIZE,
    MAX_SLAB_CACHE_BYTES,
    DEFAULT_SLAB_PREFETCH_AHEAD,
    DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE,
    MAX_SLAB_PREFETCH_AHEAD,
    DEFAULT_MAX_CONCURRENT_SLAB_FETCHES,
    MAX_CONCURRENT_SLAB_FETCHES,
    DEFAULT_SEQUENTIAL_THRESHOLD_READS,
    MAX_STREAM_TRACKER_ENTRIES,
    DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES,
    DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES,
    DEFAULT_LOCALITY_RANDOM_DOWNGRADE_STREAK,
    DEFAULT_LOCALITY_SEQ_UPGRADE_STREAK,
    SLRU_MIN_SLABS,
    DEFAULT_NEGATIVE_CACHE_TTL_MS,
    DEFAULT_NEGATIVE_CACHE_MAX_ENTRIES,
    DEFAULT_METADATA_MAX_ENTRIES,
    MAX_COALESCED_FETCH_BYTES,
    DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES,
    DEFAULT_BATCH_COALESCE_MAX_BYTES,
    SLAB_TUNING_PROFILES,
    VIDEO_STREAM_SLAB_PRESET,
    coerceIoPerfProfile,
    isVideoStreamPath,
    isImmutableHttpfsPath,
    isRpfVirtualPath,
    resolveHttpfsRoute,
    createErrnoError,
    mapErrorToErrno,
    getResponseHeader,
    parseContentRangeHeader,
    createSlabCacheTuningProfile,
    resolveSlabConfig,
    emptyRangeCacheStats,
    emptyImmutableCacheStats,
    isTransferableArrayBuffer,
    ensureTransferableBytes,
    collectTransferableBuffers,
    coalesceBatchReadRequests,
    ImmutableHttpfsCache,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IoRangeCache = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6IoRangeCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
