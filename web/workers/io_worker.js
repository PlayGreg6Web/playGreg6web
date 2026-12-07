'use strict';

// HTTP Range (206 Partial Content) VFS worker + OPFS/LRU RangeCache + IoPriorityScheduler
// + lazy Rpf9Vfs / RpfVfsMountTable (rpf://<archivePath>/<innerPath>) + SAB HttpfsMailbox.
(function initPlayGta6IoWorker() {
  const RPF_URI_PREFIX = 'rpf://';

  const FALLBACK_IO_PRIORITY = Object.freeze({
    CRITICAL: 0,
    HIGH: 1,
    NORMAL: 2,
    PREFETCH: 3,
  });

  function loadScriptIsolated(url) {
    // Classic Web Worker fallback when two sibling UMD scripts share a top-level lexical binding
    // (e.g. `const exportedApi` in range_cache.js and rpf9_vfs.js). Evaluating in a Function scope
    // isolates top-level const bindings while still attaching the global PlayGta6* namespace.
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
      // Ignore; module remains optional or can be injected programmatically.
    }
    return false;
  }

  function importWorkerScript(url, globalKey, required) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return;
    }
    if (typeof importScripts !== 'function') {
      return;
    }
    try {
      importScripts(url);
    } catch (err) {
      if (!loadScriptIsolated(url) && required) {
        throw err;
      }
    }
  }

  if (typeof importScripts === 'function') {
    importWorkerScript('./range_cache.js', 'PlayGta6RangeCache', true);
    importWorkerScript('./httpfs_mailbox.js', 'PlayGta6HttpfsMailbox', true);
    importWorkerScript('./io_scheduler.js', 'PlayGta6IoScheduler', false);
    importWorkerScript('./rpf9_vfs.js', 'PlayGta6Rpf9Vfs', false);
    importWorkerScript('./perf_profile.js', 'PlayGta6PerfProfile', false);
    importWorkerScript('./io_adaptive_slab.js', 'PlayGta6IoAdaptiveSlab', false);
    importWorkerScript('./io_opfs_store.js', 'PlayGta6IoOpfsStore', false);
    importWorkerScript('./io_range_batch_client.js', 'PlayGta6IoRangeBatchClient', false);
    importWorkerScript('./io_range_cache.js', 'PlayGta6IoRangeCache', false);
    importWorkerScript('./io_pgim_handoff.js', 'PlayGta6IoPgimHandoff', false);
  }

  function tryRequire(modPath) {
    if (typeof require !== 'function') {
      return null;
    }
    try {
      return require(modPath);
    } catch {
      return null;
    }
  }

  function resolveSiblingModule(globalKey, modPath) {
    return (
      (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
      tryRequire(modPath) ||
      null
    );
  }

  function bindExtractedFn(mod, globalKey, fnName) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function deferredExtractedHelper() {
      const live = typeof globalThis !== 'undefined' ? globalThis[globalKey] : null;
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(live, arguments);
      }
      throw new Error(`${globalKey}.${fnName} is unavailable; load sibling worker helper scripts`);
    };
  }

  function bindExtractedClass(mod, globalKey, className) {
    if (mod && typeof mod[className] === 'function') {
      return mod[className];
    }
    return function DeferredExtractedClass() {
      const live = typeof globalThis !== 'undefined' ? globalThis[globalKey] : null;
      if (live && typeof live[className] === 'function') {
        return Reflect.construct(live[className], arguments, new.target || live[className]);
      }
      throw new Error(`${globalKey}.${className} is unavailable; load sibling worker helper scripts`);
    };
  }

  const ioOpfsStoreMod = resolveSiblingModule('PlayGta6IoOpfsStore', './io_opfs_store.js') || {};
  const ioRangeCacheMod = resolveSiblingModule('PlayGta6IoRangeCache', './io_range_cache.js') || {};
  const ioPgimHandoffMod =
    resolveSiblingModule('PlayGta6IoPgimHandoff', './io_pgim_handoff.js') || {};

  function resolveRangeCacheModule(override) {
    return (
      override ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6RangeCache) ||
      tryRequire('./range_cache.js')
    );
  }

  function resolveHttpfsMailboxModule(override) {
    return (
      override ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6HttpfsMailbox) ||
      tryRequire('./httpfs_mailbox.js')
    );
  }

  function resolveIoSchedulerModule(override) {
    return (
      override ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6IoScheduler) ||
      tryRequire('./io_scheduler.js')
    );
  }

  function resolveRpf9VfsModule(override) {
    return (
      override ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6Rpf9Vfs) ||
      tryRequire('./rpf9_vfs.js')
    );
  }

  const coerceIoPerfProfile = bindExtractedFn(
    ioRangeCacheMod,
    'PlayGta6IoRangeCache',
    'coerceIoPerfProfile',
  );

  const defaultIoSchedulerMod = resolveIoSchedulerModule();
  const IO_PRIORITY =
    (defaultIoSchedulerMod && defaultIoSchedulerMod.IO_PRIORITY) || FALLBACK_IO_PRIORITY;

  const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
  const utf8Encoder = new TextEncoder();

  const MOUNT_CACHE_PREFIX = '__pg6_mount__/';
  const DUMP_VIRTUAL_PREFIX = '/pg6_dump/';
  const DEFAULT_DUMP_ENDPOINT = '/__pg6_dump/';
  const DEFAULT_DUMP_MAX_BUFFER_BYTES = 16 * 1024 * 1024; // 16 MiB bounded per-handle dump buffer cap
  const DEFAULT_DUMP_FLUSH_CHUNK_BYTES = 1024 * 1024; // 1 MiB chunk size for sequential dump POSTs
  const HTTPFS_OP_WRITE = 4;
  const HTTPFS_OPEN_FLAG_WRITE = 1n;
  const HTTPFS_OPEN_FLAG_APPEND = 2n;

  const DEFAULT_WHOLE_FILE_MAX_BYTES = 256 * 1024 * 1024; // 256 MiB safe cap for eager .pgim / manifest buffering
  const DEFAULT_WHOLE_FILE_TOTAL_MAX_BYTES = 256 * 1024 * 1024; // 256 MiB aggregate cap across all active whole-file buffers
  const DEFAULT_MAX_OPEN_HANDLES = 4096; // Bounded open-handle table cap (prevents unbounded Map growth & int32 wrap)
  const MAX_INT32_HANDLE = 0x7fffffff;
  const DEFAULT_MAX_MOUNTED_ARCHIVES = 512; // Bounded mounted RPF archive cache cap
  const DEFAULT_STAT_CACHE_MAX_ENTRIES = 1024; // Bounded positive stat metadata cache cap
  const DEFAULT_NEGATIVE_STAT_CACHE_MAX_ENTRIES = 512; // Bounded negative stat lookup cache cap

  // Pre-allocated frozen hot-path option objects (zero per-request object allocations).
  const SYNC_NO_COPY_OPTS = Object.freeze({ copy: false });
  const SYNC_COPY_OPTS = Object.freeze({ copy: true });
  const CRITICAL_PRIORITY_OPTS = Object.freeze({ priority: IO_PRIORITY.CRITICAL });
  const WRITE_APPEND_OPTS = Object.freeze({ append: true });
  const WRITE_NO_APPEND_OPTS = Object.freeze({ append: false });

  // Re-exported range/slab cache constants from web/workers/io_range_cache.js (exact reference identity when loaded).
  const DEFAULT_IMMUTABLE_CHUNK_SIZE = ioRangeCacheMod.DEFAULT_IMMUTABLE_CHUNK_SIZE ?? 64 * 1024;
  const DEFAULT_IMMUTABLE_MAX_BYTES = ioRangeCacheMod.DEFAULT_IMMUTABLE_MAX_BYTES ?? 128 * 1024 * 1024;
  const DEFAULT_SLAB_SIZE = ioRangeCacheMod.DEFAULT_SLAB_SIZE ?? 2 * 1024 * 1024;
  const DEFAULT_SLAB_MAX_BYTES = ioRangeCacheMod.DEFAULT_SLAB_MAX_BYTES ?? 256 * 1024 * 1024;
  const MAX_SLAB_SIZE = ioRangeCacheMod.MAX_SLAB_SIZE ?? 16 * 1024 * 1024;
  const MAX_SLAB_CACHE_BYTES = ioRangeCacheMod.MAX_SLAB_CACHE_BYTES ?? 256 * 1024 * 1024;
  const DEFAULT_SLAB_PREFETCH_AHEAD = ioRangeCacheMod.DEFAULT_SLAB_PREFETCH_AHEAD ?? 1;
  const DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE = ioRangeCacheMod.DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE ?? 512 * 1024;
  const DEFAULT_MAX_CONCURRENT_SLAB_FETCHES = ioRangeCacheMod.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES ?? 8;
  const DEFAULT_SEQUENTIAL_THRESHOLD_READS = ioRangeCacheMod.DEFAULT_SEQUENTIAL_THRESHOLD_READS ?? 3;
  const DEFAULT_NEGATIVE_CACHE_TTL_MS = ioRangeCacheMod.DEFAULT_NEGATIVE_CACHE_TTL_MS ?? 30 * 1000;
  const MAX_COALESCED_FETCH_BYTES = ioRangeCacheMod.MAX_COALESCED_FETCH_BYTES ?? 4 * 1024 * 1024;
  const DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES = ioRangeCacheMod.DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES ?? 64 * 1024;
  const DEFAULT_BATCH_COALESCE_MAX_BYTES = ioRangeCacheMod.DEFAULT_BATCH_COALESCE_MAX_BYTES ?? 2 * 1024 * 1024;
  const SLAB_TUNING_PROFILES = ioRangeCacheMod.SLAB_TUNING_PROFILES || Object.freeze({});
  const VIDEO_STREAM_SLAB_PRESET = ioRangeCacheMod.VIDEO_STREAM_SLAB_PRESET || SLAB_TUNING_PROFILES.video4k;

  // Re-exported OPFS L2 store constants from web/workers/io_opfs_store.js (exact reference identity when loaded).
  const DEFAULT_HOT_OPFS_RPF_ALLOWLIST =
    ioOpfsStoreMod.DEFAULT_HOT_OPFS_RPF_ALLOWLIST || Object.freeze(['shaders.rpf', 'core_bvh4.rpf']);
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITES = ioOpfsStoreMod.DEFAULT_OPFS_L2_MAX_PENDING_WRITES ?? 64;
  const DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES = ioOpfsStoreMod.DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES ?? 16 * 1024 * 1024;
  const DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY = ioOpfsStoreMod.DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY ?? 4;
  const DEFAULT_OPFS_L2_MAX_BYTES = ioOpfsStoreMod.DEFAULT_OPFS_L2_MAX_BYTES ?? 2 * 1024 * 1024 * 1024;

  // Extracted OPFS L2 helpers & store class (exact === identity with PlayGta6IoOpfsStore).
  const buildFileFingerprint = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'buildFileFingerprint');
  const normalizeOpfsL2Path = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'normalizeOpfsL2Path');
  const isHotOpfsL2Path = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'isHotOpfsL2Path');
  const isWorldStreamingOpfsL2Path = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'isWorldStreamingOpfsL2Path');
  const computeOpfsL2BudgetFromQuota = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'computeOpfsL2BudgetFromQuota');
  const opfsL2RangeFileName = bindExtractedFn(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'opfsL2RangeFileName');
  const IoOpfsStore = bindExtractedClass(ioOpfsStoreMod, 'PlayGta6IoOpfsStore', 'IoOpfsStore');

  // Extracted range/slab cache helpers & class (exact === identity with PlayGta6IoRangeCache).
  const isVideoStreamPath = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'isVideoStreamPath');
  const isImmutableHttpfsPath = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'isImmutableHttpfsPath');
  const isRpfVirtualPath = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'isRpfVirtualPath');
  const resolveHttpfsRoute = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'resolveHttpfsRoute');
  const createSlabCacheTuningProfile = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'createSlabCacheTuningProfile');
  const createErrnoError = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'createErrnoError');
  const mapErrorToErrno = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'mapErrorToErrno');
  const getResponseHeader = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'getResponseHeader');
  const parseContentRangeHeader = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'parseContentRangeHeader');
  const emptyRangeCacheStats = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'emptyRangeCacheStats');
  const emptyImmutableCacheStats = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'emptyImmutableCacheStats');
  const ensureTransferableBytes = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'ensureTransferableBytes');
  const collectTransferableBuffers = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'collectTransferableBuffers');
  const coalesceBatchReadRequests = bindExtractedFn(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'coalesceBatchReadRequests');
  const ImmutableHttpfsCache = bindExtractedClass(ioRangeCacheMod, 'PlayGta6IoRangeCache', 'ImmutableHttpfsCache');
  const PreloadedPgimHandoffStore =
    typeof ioPgimHandoffMod.PreloadedPgimHandoffStore === 'function'
      ? ioPgimHandoffMod.PreloadedPgimHandoffStore
      : null;

  function isBcpackTablesPath(cleanPath) {
    return typeof cleanPath === 'string' && cleanPath.toLowerCase().endsWith('.pg6bcpak');
  }

  function sanitizeBcpackTablesPath(raw) {
    if (typeof raw !== 'string') return null;
    const s = raw.trim();
    if (
      !s ||
      s.includes('\0') ||
      s.includes('\\') ||
      /[?#\x00-\x1f\x7f]/.test(s) ||
      hasMalformedPercentEscape(s) ||
      /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(s) ||
      s.startsWith('//') ||
      hasTraversalOrNulSegment(s) ||
      !isBcpackTablesPath(s)
    ) {
      return null;
    }
    return s;
  }

  function setBoundedMapEntry(map, key, value, maxEntries) {
    if (maxEntries <= 0) return;
    if (map.has(key)) {
      map.delete(key);
    } else if (map.size >= maxEntries) {
      const oldest = map.keys().next().value;
      if (oldest !== undefined) map.delete(oldest);
    }
    map.set(key, value);
  }

  function isSharedArrayBufferBacking(buf) {
    if (!buf || typeof buf !== 'object') return false;
    return (
      (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) ||
      Object.prototype.toString.call(buf) === '[object SharedArrayBuffer]'
    );
  }

  function isPlainArrayBuffer(buf) {
    return (
      Boolean(buf) &&
      typeof buf === 'object' &&
      !isSharedArrayBufferBacking(buf) &&
      (buf instanceof ArrayBuffer || Object.prototype.toString.call(buf) === '[object ArrayBuffer]')
    );
  }

  function isWholeFileBufferedPath(cleanPath) {
    if (typeof cleanPath !== 'string' || cleanPath.length === 0) {
      return false;
    }
    const lower = cleanPath.toLowerCase();
    const base = basenameOfPath(lower);
    return (
      base === 'program-manifest.json' ||
      base === 'boot-options.json' ||
      lower.endsWith('.pgim') ||
      lower.endsWith('.reflect.json') ||
      lower.endsWith('.pg6bcpak')
    );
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

  function hasMalformedPercentEscape(str) {
    if (typeof str !== 'string' || !str.includes('%')) {
      return false;
    }
    for (let i = 0; i < str.length; i += 1) {
      if (str[i] === '%') {
        const hex = str.slice(i + 1, i + 3);
        if (hex.length < 2 || !/^[0-9A-Fa-f]{2}$/.test(hex)) {
          return true;
        }
        i += 2;
      }
    }
    return false;
  }

  function normalizeDumpEndpoint(endpoint) {
    if (typeof endpoint !== 'string') {
      return null;
    }
    const trimmed = endpoint.trim();
    if (!trimmed || trimmed.includes('\0') || /[\x00-\x1f\x7f]/.test(trimmed)) {
      return null;
    }
    // Strip scheme + authority when validating path segments so URLs like
    // `http://127.0.0.1:8080/__pg6_dump/` pass cleanly while `..` segments are rejected.
    const pathPart = trimmed.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/]*/, '');
    if (hasTraversalOrNulSegment(pathPart)) {
      return null;
    }
    return trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
  }

  function resolveDumpConfig(options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    if (opts.allowDumpWrites === false) {
      return { allowDumpWrites: false, dumpEndpoint: null };
    }
    if (opts.dumpEndpoint !== undefined && opts.dumpEndpoint !== null) {
      const normalized = normalizeDumpEndpoint(opts.dumpEndpoint);
      if (!normalized) {
        return { allowDumpWrites: false, dumpEndpoint: null };
      }
      return { allowDumpWrites: true, dumpEndpoint: normalized };
    }
    if (opts.allowDumpWrites === true) {
      return { allowDumpWrites: true, dumpEndpoint: DEFAULT_DUMP_ENDPOINT };
    }
    return { allowDumpWrites: false, dumpEndpoint: null };
  }

  function parseDumpVirtualPath(rawPath) {
    if (typeof rawPath !== 'string' || rawPath.length === 0) {
      return {
        ok: false,
        errno: -22,
        code: 'INVALID_PATH',
        error: 'Dump path must be a non-empty string',
      };
    }
    if (
      rawPath.includes('\0') ||
      hasTraversalOrNulSegment(rawPath) ||
      hasMalformedPercentEscape(rawPath)
    ) {
      return {
        ok: false,
        errno: -22,
        code: 'PATH_TRAVERSAL',
        error: 'path traversal blocked',
      };
    }

    // Reject URI schemes (e.g. rpf://, http://), Win32 device prefixes (\\?\), and drive prefixes (G:\).
    const slashNormalized = rawPath.replace(/\\/g, '/');
    if (
      /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(slashNormalized) ||
      /^\/\/[?.]\//.test(slashNormalized) ||
      /^[A-Za-z]:/.test(slashNormalized)
    ) {
      return {
        ok: false,
        errno: -30,
        code: 'READ_ONLY',
        error: 'path is read-only (outside /pg6_dump/)',
      };
    }

    let s = slashNormalized;
    while (s.startsWith('/') || s.startsWith('./')) {
      if (s.startsWith('/')) {
        s = s.slice(1);
      } else {
        s = s.slice(2);
      }
    }

    const rawSegments = s.split('/');
    const cleanSegments = [];
    for (let i = 0; i < rawSegments.length; i += 1) {
      const seg = rawSegments[i];
      if (!seg || seg === '.') {
        continue;
      }
      if (seg === '..') {
        return {
          ok: false,
          errno: -22,
          code: 'PATH_TRAVERSAL',
          error: 'path traversal blocked',
        };
      }
      cleanSegments.push(seg);
    }

    if (cleanSegments.length === 0) {
      return {
        ok: false,
        errno: -22,
        code: 'INVALID_PATH',
        error: 'invalid dump path',
      };
    }

    if (cleanSegments[0].toLowerCase() !== 'pg6_dump') {
      return {
        ok: false,
        errno: -30,
        code: 'READ_ONLY',
        error: 'path is read-only (outside /pg6_dump/)',
      };
    }

    const relSegments = cleanSegments.slice(1);
    if (relSegments.length === 0) {
      return {
        ok: false,
        errno: -22,
        code: 'INVALID_PATH',
        error: 'Dump path must include a relative filename under /pg6_dump/',
      };
    }

    for (let i = 0; i < relSegments.length; i += 1) {
      const seg = relSegments[i];
      if (/[\x00-\x1f\x7f:*?"<>|]/.test(seg)) {
        return {
          ok: false,
          errno: -22,
          code: 'INVALID_PATH',
          error: `Invalid character in dump path segment: ${seg}`,
        };
      }
    }

    const relPath = relSegments.join('/');
    const encodedRelPath = relSegments.map((seg) => encodeURIComponent(seg)).join('/');
    return {
      ok: true,
      relPath,
      encodedRelPath,
    };
  }

  function isDumpVirtualPath(rawPath) {
    return parseDumpVirtualPath(rawPath).ok;
  }

  /**
   * Strictly validate a virtual `/pg6_dump/<relpath>` write target against opt-in dump config.
   * Rejects path traversal (`-22`), paths outside `/pg6_dump/` (`-30` EROFS), and disabled writes (`-30`).
   */
  function resolveDumpWriteRoute(rawPath, options = {}) {
    const parsed = parseDumpVirtualPath(rawPath);
    if (!parsed.ok) {
      return parsed;
    }

    const cfg = resolveDumpConfig(options);
    if (!cfg.allowDumpWrites || !cfg.dumpEndpoint) {
      return {
        ok: false,
        errno: -30,
        code: 'DUMP_WRITES_DISABLED',
        error: 'dump writes are disabled (opt-in required)',
      };
    }

    const url = `${cfg.dumpEndpoint}${parsed.encodedRelPath}`;
    return {
      ok: true,
      mount: 'dump',
      base: cfg.dumpEndpoint,
      relPath: parsed.relPath,
      encodedRelPath: parsed.encodedRelPath,
      url,
      appendUrl: `${url}?append=1`,
    };
  }

  function toUint8ArrayPayload(data) {
    if (data instanceof Uint8Array) {
      if (isSharedArrayBufferBacking(data.buffer)) {
        const copy = new Uint8Array(data.byteLength);
        copy.set(data);
        return copy;
      }
      return data.byteOffset === 0 && data.byteLength === data.buffer.byteLength
        ? data
        : data.slice();
    }
    if (isPlainArrayBuffer(data)) {
      return new Uint8Array(data).slice();
    }
    if (ArrayBuffer.isView(data)) {
      const view = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      if (isSharedArrayBufferBacking(data.buffer)) {
        const copy = new Uint8Array(view.byteLength);
        copy.set(view);
        return copy;
      }
      return view.slice();
    }
    if (typeof data === 'string') {
      return utf8Encoder.encode(data);
    }
    return null;
  }

  function normalizeRelPath(relPath) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      throw new Error('HTTPFS path must be a non-empty string');
    }
    if (relPath.includes('\\') || relPath.includes('\0')) {
      throw new Error(`Invalid HTTPFS path: ${relPath}`);
    }
    const stripped = relPath.replace(/^\/+/, '');
    if (!stripped) {
      throw new Error(`Invalid HTTPFS path: ${relPath}`);
    }
    const parts = stripped.split('/');
    for (let i = 0; i < parts.length; i += 1) {
      const part = parts[i];
      if (!part || part === '.' || part === '..') {
        throw new Error(`Invalid HTTPFS path segment in: ${relPath}`);
      }
    }
    return stripped;
  }

  function parseRpfVirtualPath(rawPath, options = {}) {
    if (!isRpfVirtualPath(rawPath)) {
      return null;
    }
    if (rawPath.includes('\0')) {
      throw createErrnoError(-22, `Invalid RPF virtual path (NUL byte): ${rawPath}`);
    }

    const rest = rawPath.slice(RPF_URI_PREFIX.length);
    if (!rest || rest.startsWith('/')) {
      throw createErrnoError(-22, `Invalid RPF virtual path: ${rawPath}`);
    }

    const rawSegments = rest.split('/');
    const allowEmptyInner = Boolean(options.allowEmptyInner);

    // Prefer the first segment ending in ".rpf" (case-insensitive) so both
    // `rpf://appdata0.rpf/config/settings.xml` and `rpf://update/update.rpf/common/data.xml`
    // split cleanly on the archive boundary.
    let archiveEndIdx = -1;
    for (let i = 0; i < rawSegments.length; i += 1) {
      if (/\.rpf$/i.test(rawSegments[i])) {
        archiveEndIdx = i;
        break;
      }
    }

    // Fallback: match against manifest paths if provided and no ".rpf" segment was found.
    const manifest = options.manifest || null;
    if (archiveEndIdx === -1 && manifest && Array.isArray(manifest.files)) {
      const manifestSet = new Set();
      for (let i = 0; i < manifest.files.length; i += 1) {
        const entry = manifest.files[i];
        if (entry && typeof entry.path === 'string') {
          try {
            manifestSet.add(normalizeRelPath(entry.path));
          } catch {
            // Ignore malformed manifest entries.
          }
        }
      }
      for (let i = rawSegments.length - 1; i >= 0; i -= 1) {
        const candidate = rawSegments.slice(0, i + 1).join('/');
        if (manifestSet.has(candidate)) {
          archiveEndIdx = i;
          break;
        }
      }
    }

    // Final fallback: first segment is archive path, remaining segments are inner path.
    if (archiveEndIdx === -1) {
      if (rawSegments.length >= 2) {
        archiveEndIdx = 0;
      } else if (allowEmptyInner && rawSegments.length === 1 && rawSegments[0]) {
        archiveEndIdx = 0;
      } else {
        throw createErrnoError(-22, `RPF virtual path missing inner path: ${rawPath}`);
      }
    }

    const archiveRaw = rawSegments.slice(0, archiveEndIdx + 1).join('/');
    let archivePath;
    try {
      archivePath = normalizeRelPath(archiveRaw);
    } catch {
      throw createErrnoError(-22, `Invalid RPF archive path in URI: ${rawPath}`);
    }

    const innerRaw = rawSegments.slice(archiveEndIdx + 1).join('/');
    const rpfMod = resolveRpf9VfsModule(options.rpf9VfsModule);
    let innerPath = '';
    if (innerRaw.length > 0) {
      if (rpfMod && typeof rpfMod.normalizeVirtualPath === 'function') {
        try {
          innerPath = rpfMod.normalizeVirtualPath(innerRaw).path;
        } catch {
          throw createErrnoError(-22, `Invalid RPF inner path in URI: ${rawPath}`);
        }
      } else {
        const parts = innerRaw.replace(/\\/g, '/').split('/');
        const clean = [];
        for (let i = 0; i < parts.length; i += 1) {
          const seg = parts[i];
          if (!seg || seg === '.') continue;
          if (seg === '..') {
            throw createErrnoError(-22, `Path traversal in RPF inner path: ${rawPath}`);
          }
          clean.push(seg);
        }
        innerPath = clean.join('/');
      }
    }

    if (!innerPath && !allowEmptyInner) {
      throw createErrnoError(-22, `RPF virtual path missing inner file path: ${rawPath}`);
    }

    const mountPath = innerPath ? `${archivePath}/${innerPath}` : archivePath;
    return {
      archivePath,
      innerPath,
      mountPath,
    };
  }

  function emptySchedulerStats() {
    const mk = (priority) => ({
      priority,
      queued: 0,
      inFlight: 0,
      completed: 0,
      failed: 0,
      cancelled: 0,
      retries: 0,
    });
    return {
      queued: 0,
      inFlight: 0,
      completed: 0,
      failed: 0,
      cancelled: 0,
      retries: 0,
      byPriority: {
        CRITICAL: mk(IO_PRIORITY.CRITICAL),
        HIGH: mk(IO_PRIORITY.HIGH),
        NORMAL: mk(IO_PRIORITY.NORMAL),
        PREFETCH: mk(IO_PRIORITY.PREFETCH),
      },
    };
  }

  function emptyWholeFileCacheStats(maxBytes = DEFAULT_WHOLE_FILE_MAX_BYTES) {
    return {
      pgimFullFetches: 0,
      wholeFileFetches: 0,
      hits: 0,
      fallbacks: 0,
      releases: 0,
      bytesFetched: 0,
      bytesServedFromCache: 0,
      activeEntries: 0,
      activeBytes: 0,
      maxBytes:
        Number.isFinite(maxBytes) && maxBytes >= 0
          ? Math.floor(maxBytes)
          : DEFAULT_WHOLE_FILE_MAX_BYTES,
    };
  }

  function emptyMailboxStats() {
    return {
      requests: 0,
      syncFastPathHits: 0,
      asyncPathHits: 0,
    };
  }

  function emptyDumpWriteStats(enabled = false) {
    return {
      enabled: Boolean(enabled),
      dumpWritesCompleted: 0,
      dumpBytesWritten: 0,
      dumpWriteErrors: 0,
      dumpHandlesOpened: 0,
      dumpFlushesCompleted: 0,
      openDumpHandles: 0,
      bufferedBytes: 0,
    };
  }

  function defaultNowMs() {
    if (typeof performance !== 'undefined' && performance && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function emptyStreamingStats() {
    return {
      readsCompleted: 0,
      bytesTransferred: 0,
      batchedRequests: 0,
      coalescedFetches: 0,
      rangesCoalesced: 0,
      cacheHits: 0,
      errorCount: 0,
      avgReadMs: 0,
      totalReadMs: 0,
      maxReadMs: 0,
      rangeCacheSyncZeroCopyHits: 0,
      rangeCacheReadIntoHits: 0,
    };
  }

  function emptyStats() {
    const cacheStats = emptyRangeCacheStats();
    const immStats = emptyImmutableCacheStats();
    const wholeStats = emptyWholeFileCacheStats();
    const mailboxStats = emptyMailboxStats();
    const dumpWriteStats = emptyDumpWriteStats(false);
    const streamingStats = emptyStreamingStats();
    return {
      hits: cacheStats.hits,
      misses: cacheStats.misses,
      opfsHits: cacheStats.opfsHits,
      opfsMisses: 0,
      opfsWrites: 0,
      opfsErrors: 0,
      evictions: cacheStats.evictions,
      bytesCached: cacheStats.bytesCached,
      entries: cacheStats.entries,
      pgimFullFetches: wholeStats.pgimFullFetches,
      slabCacheHits: immStats.slabCacheHits,
      slabCacheMisses: immStats.slabCacheMisses,
      opfsL2Hits: immStats.opfsL2Hits,
      opfsL2Misses: immStats.opfsL2Misses,
      opfsL2Writes: immStats.opfsL2Writes,
      opfsL2WriteErrors: immStats.opfsL2WriteErrors,
      opfsL2Invalidations: immStats.opfsL2Invalidations,
      syncFastPathHits: mailboxStats.syncFastPathHits,
      rangeCacheSyncZeroCopyHits: streamingStats.rangeCacheSyncZeroCopyHits,
      rangeCacheReadIntoHits: streamingStats.rangeCacheReadIntoHits,
      dumpWritesCompleted: dumpWriteStats.dumpWritesCompleted,
      dumpBytesWritten: dumpWriteStats.dumpBytesWritten,
      dumpWriteErrors: dumpWriteStats.dumpWriteErrors,
      readsCompleted: streamingStats.readsCompleted,
      bytesTransferred: streamingStats.bytesTransferred,
      batchedRequests: streamingStats.batchedRequests,
      coalescedFetches: streamingStats.coalescedFetches,
      cacheHits: streamingStats.cacheHits,
      cacheMisses: 0,
      inflightCoalesced: immStats.inflightCoalesced,
      prefetchHits: immStats.prefetchHits,
      bytesFetched: 0,
      bytesServedFromCache: 0,
      errorCount: streamingStats.errorCount,
      avgReadMs: streamingStats.avgReadMs,
      rangeCache: cacheStats,
      immutableCache: immStats,
      wholeFileCache: wholeStats,
      mailbox: mailboxStats,
      dumpWrites: dumpWriteStats,
      streaming: streamingStats,
      scheduler: emptySchedulerStats(),
      rpf: {
        mountedCount: 0,
        archives: [],
        mountErrors: 0,
      },
      mountedRpfCount: 0,
      openHandles: 0,
      mailboxLanes: 0,
    };
  }

  class IoWorkerController {
    constructor(options = {}) {
      this._rangeCacheModule = options.rangeCacheModule || null;
      this._httpfsMailboxModule = options.httpfsMailboxModule || null;
      this._ioSchedulerModule = options.ioSchedulerModule || null;
      this._rpf9VfsModule = options.rpf9VfsModule || null;
      this._perfProfileModule = options.perfProfileModule || null;

      const resolvedPerfProfile =
        options.perfProfile !== undefined && options.perfProfile !== null
          ? coerceIoPerfProfile(options.perfProfile, this._perfProfileModule)
          : null;
      this._perfProfile = resolvedPerfProfile;
      this._perfProfileName = resolvedPerfProfile ? resolvedPerfProfile.name || null : null;
      this._maxMailboxLanes =
        resolvedPerfProfile &&
        Number.isInteger(resolvedPerfProfile.ioMaxConcurrentLanes) &&
        resolvedPerfProfile.ioMaxConcurrentLanes > 0
          ? resolvedPerfProfile.ioMaxConcurrentLanes
          : null;

      this.dataBase = normalizeDataBase(options.dataBase);
      this.bootBase = normalizeOptionalBase(options.bootBase);
      this.gameBase = normalizeOptionalBase(options.gameBase);
      this.shadersBase =
        options.shadersBase !== undefined
          ? normalizeOptionalBase(options.shadersBase)
          : '/shaders/';
      const dumpCfg = resolveDumpConfig({
        allowDumpWrites: options.allowDumpWrites,
        dumpEndpoint: options.dumpEndpoint,
      });
      this.allowDumpWrites = dumpCfg.allowDumpWrites;
      this.dumpEndpoint = dumpCfg.dumpEndpoint;
      this._dumpMaxBufferBytes =
        Number.isFinite(options.dumpMaxBufferBytes) && options.dumpMaxBufferBytes > 0
          ? Math.floor(options.dumpMaxBufferBytes)
          : DEFAULT_DUMP_MAX_BUFFER_BYTES;
      this._dumpFlushChunkBytes =
        Number.isFinite(options.dumpFlushChunkBytes) && options.dumpFlushChunkBytes > 0
          ? Math.min(Math.floor(options.dumpFlushChunkBytes), this._dumpMaxBufferBytes)
          : Math.min(DEFAULT_DUMP_FLUSH_CHUNK_BYTES, this._dumpMaxBufferBytes);
      this.manifest = options.manifest || null;
      this._manifestIndexRef = null;
      this._manifestIndexLen = -1;
      this._manifestIndexExact = null;
      this._manifestIndexLower = null;
      this.rangeCache = options.rangeCache || null;
      this._customRangeCacheProvided = Boolean(options.rangeCache);
      this._hasRoutedRangeCache = !options.rangeCache;
      this.immutableCache = options.immutableCache || null;
      this._ownsImmutableCache = !options.immutableCache;
      this._immutableCacheEnabled = options.immutableCacheEnabled !== false;
      this.scheduler = options.scheduler || null;
      this._ownsScheduler = !options.scheduler;
      this.rpfMountTable = options.rpfMountTable || null;
      this._ownsRpfMountTable = !options.rpfMountTable;
      this.fetchImpl = typeof options.fetchImpl === 'function' ? options.fetchImpl : null;
      this.postMessage = typeof options.postMessage === 'function' ? options.postMessage : null;
      this.decryptBlock = typeof options.decryptBlock === 'function' ? options.decryptBlock : null;
      this.decompressEntry =
        typeof options.decompressEntry === 'function' ? options.decompressEntry : null;

      this._cacheOptions = {
        chunkSize: options.chunkSize,
        maxBytes: options.maxBytes,
        maxPrefetchConcurrency:
          options.maxPrefetchConcurrency !== undefined
            ? options.maxPrefetchConcurrency
            : resolvedPerfProfile
              ? resolvedPerfProfile.ioMaxConcurrentLanes
              : undefined,
        opfsDir: options.opfsDir !== undefined ? options.opfsDir : undefined,
        coalesceAdjacent: options.coalesceAdjacent,
        coalesceMaxGapBytes: options.coalesceMaxGapBytes,
        coalesceMaxMergedBytes: options.coalesceMaxMergedBytes,
      };
      this._now =
        typeof options.now === 'function'
          ? options.now
          : typeof options.nowFn === 'function'
            ? options.nowFn
            : defaultNowMs;
      this._batchCoalesceMaxGapBytes =
        Number.isFinite(options.batchCoalesceMaxGapBytes) && options.batchCoalesceMaxGapBytes >= 0
          ? Math.floor(options.batchCoalesceMaxGapBytes)
          : DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES;
      this._batchCoalesceMaxBytes =
        Number.isFinite(options.batchCoalesceMaxBytes) && options.batchCoalesceMaxBytes > 0
          ? Math.min(Math.floor(options.batchCoalesceMaxBytes), MAX_COALESCED_FETCH_BYTES)
          : DEFAULT_BATCH_COALESCE_MAX_BYTES;
      this._immutableCacheOptions = {
        chunkSize: options.immutableCacheChunkSize,
        maxBytes: options.immutableCacheMaxBytes,
        slabSize:
          options.slabSize !== undefined
            ? options.slabSize
            : options.immutableSlabSize !== undefined
              ? options.immutableSlabSize
              : options.blockSize,
        slabMaxBytes:
          options.slabMaxBytes !== undefined
            ? options.slabMaxBytes
            : options.immutableSlabMaxBytes !== undefined
              ? options.immutableSlabMaxBytes
              : options.maxRamCacheBytes !== undefined
                ? options.maxRamCacheBytes
                : Number.isFinite(options.recommendedSlabMaxBytes) &&
                    options.recommendedSlabMaxBytes > 0
                  ? options.recommendedSlabMaxBytes
                  : resolvedPerfProfile
                    ? resolvedPerfProfile.ioSlabCacheBytes
                    : undefined,
        slabCacheEnabled: options.slabCacheEnabled,
        slabProfile: options.slabProfile,
        adaptiveSlabSizing: options.adaptiveSlabSizing,
        prefetchAheadSlabs: options.prefetchAheadSlabs,
        maxConcurrentSlabFetches:
          options.maxConcurrentSlabFetches !== undefined
            ? options.maxConcurrentSlabFetches
            : resolvedPerfProfile
              ? resolvedPerfProfile.ioMaxConcurrentLanes
              : undefined,
        sequentialThresholdReads: options.sequentialThresholdReads,
        negativeCacheTtlMs: options.negativeCacheTtlMs,
        negativeCacheMaxEntries: options.negativeCacheMaxEntries,
        metadataMaxEntries: options.metadataMaxEntries,
        opfsL2: options.opfsL2,
        opfsCache: options.opfsCache,
        opfsDir: options.opfsDir,
        opfsL2Enabled: options.opfsL2Enabled,
        opfsL2Allowlist:
          options.opfsL2Allowlist !== undefined
            ? options.opfsL2Allowlist
            : options.hotOpfsAllowlist !== undefined
              ? options.hotOpfsAllowlist
              : options.opfsHotRpfAllowlist,
        opfsL2RequireEtag: options.opfsL2RequireEtag,
        fileFingerprints: options.fileFingerprints,
        maxPendingOpfsL2Writes: options.maxPendingOpfsL2Writes,
        maxPendingOpfsL2WriteBytes: options.maxPendingOpfsL2WriteBytes,
        maxOpfsL2WriteConcurrency: options.maxOpfsL2WriteConcurrency,
        opfsL2MaxBytes: options.opfsL2MaxBytes,
        allowLoopbackOpfsL2: options.allowLoopbackOpfsL2,
        bypassSmallL2OnLoopback: options.bypassSmallL2OnLoopback,
        bypassGameArchiveL2OnLoopback: options.bypassGameArchiveL2OnLoopback,
        memoryProfile: options.memoryProfile,
        rpfHeaderProtectBytes: options.rpfHeaderProtectBytes,
        rangeBatchClient: options.rangeBatchClient,
        rangeBatchEnabled: options.rangeBatchEnabled,
        rangeBatchEndpoint: options.rangeBatchEndpoint,
        rangeBatchMaxSize: options.rangeBatchMaxSize,
        rangeBatchMinSize: options.rangeBatchMinSize,
        storageEstimate: typeof options.storageEstimate === 'function' ? options.storageEstimate : undefined,
        now: typeof options.now === 'function' ? options.now : undefined,
      };
      this._wholeFileBufferEnabled = options.wholeFileBufferEnabled !== false;
      this.bcpackTables =
        options.bcpackTables === false
          ? false
          : typeof options.bcpackTables === 'string' && options.bcpackTables.trim().length > 0
            ? options.bcpackTables.trim()
            : null;
      const rawWholeFileMax =
        options.wholeFileMaxBytes !== undefined
          ? options.wholeFileMaxBytes
          : options.pgimMaxBytes;
      this._wholeFileMaxBytes =
        Number.isFinite(rawWholeFileMax) && rawWholeFileMax >= 0
          ? Math.floor(rawWholeFileMax)
          : DEFAULT_WHOLE_FILE_MAX_BYTES;
      const rawWholeFileTotalMax = options.wholeFileTotalMaxBytes;
      this._wholeFileTotalMaxBytes =
        Number.isFinite(rawWholeFileTotalMax) && rawWholeFileTotalMax >= 0
          ? Math.floor(rawWholeFileTotalMax)
          : Math.max(this._wholeFileMaxBytes, DEFAULT_WHOLE_FILE_TOTAL_MAX_BYTES);
      this._explicitMaxConcurrency = options.maxConcurrency !== undefined;
      this._schedulerOptions = {
        maxConcurrency:
          options.maxConcurrency !== undefined
            ? options.maxConcurrency
            : resolvedPerfProfile
              ? resolvedPerfProfile.ioMaxConcurrentLanes
              : undefined,
        maxRetries: options.maxRetries,
        baseRetryDelayMs: options.baseRetryDelayMs,
        sleep: options.sleep,
      };

      this._mailboxHost = null;
      this._mailboxLanes = 0;
      this._mailboxAttachGen = 0;
      this._handles = new Map();
      this._nextHandle = 1;
      this._maxOpenHandles =
        Number.isFinite(options.maxOpenHandles) && options.maxOpenHandles > 0
          ? Math.min(Math.floor(options.maxOpenHandles), MAX_INT32_HANDLE)
          : DEFAULT_MAX_OPEN_HANDLES;
      this._maxMountedArchives =
        Number.isFinite(options.maxMountedArchives) && options.maxMountedArchives > 0
          ? Math.floor(options.maxMountedArchives)
          : DEFAULT_MAX_MOUNTED_ARCHIVES;
      this._statCacheMaxEntries =
        Number.isFinite(options.statCacheMaxEntries) && options.statCacheMaxEntries >= 0
          ? Math.floor(options.statCacheMaxEntries)
          : DEFAULT_STAT_CACHE_MAX_ENTRIES;
      this._negativeStatCacheMaxEntries =
        Number.isFinite(options.negativeStatCacheMaxEntries) && options.negativeStatCacheMaxEntries >= 0
          ? Math.floor(options.negativeStatCacheMaxEntries)
          : Number.isFinite(options.negativeCacheMaxEntries) && options.negativeCacheMaxEntries >= 0
            ? Math.floor(options.negativeCacheMaxEntries)
            : DEFAULT_NEGATIVE_STAT_CACHE_MAX_ENTRIES;
      this._negativeStatCacheTtlMs =
        Number.isFinite(options.negativeCacheTtlMs) && options.negativeCacheTtlMs >= 0
          ? Math.floor(options.negativeCacheTtlMs)
          : DEFAULT_NEGATIVE_CACHE_TTL_MS;
      this._statCache = new Map(); // url -> size
      this._negativeStatCache = new Map(); // url -> { errno, expiresAt }
      this._inFlightStats = new Map(); // url -> Promise<number>
      this._activeWholeFiles = new Map(); // url -> { bytes, size, refCount }
      this._inFlightWholeFiles = new Map(); // url -> Promise<...>
      this._pgimHandoffStore = PreloadedPgimHandoffStore
        ? new PreloadedPgimHandoffStore({
            maxEntryBytes: this._wholeFileMaxBytes,
            maxTotalBytes: this._wholeFileTotalMaxBytes,
            ttlMs: options.pgimHandoffTtlMs,
            nowFn: this._now,
          })
        : null;
      this._wholeFileStats = {
        pgimFullFetches: 0,
        wholeFileFetches: 0,
        hits: 0,
        fallbacks: 0,
        releases: 0,
        bytesFetched: 0,
        bytesServedFromCache: 0,
      };
      this._dumpWriteStats = {
        dumpWritesCompleted: 0,
        dumpBytesWritten: 0,
        dumpWriteErrors: 0,
        dumpHandlesOpened: 0,
        dumpFlushesCompleted: 0,
      };
      this._streamingStats = emptyStreamingStats();
      this._countedErrors = new WeakSet();
      this._mountedArchives = new Map();
      this._inFlightMounts = new Map();
      this._rpfMountErrors = 0;
      this._prefetchPromise = null;
      this._prefetchAbortController = null;
      this._initPromise = null;
      this._activeLiveReads = 0;
      this._liveReadEpoch = 0;
      this._lifecycleEpoch = 0;
      this._destroyed = false;
      if (this.immutableCache) {
        this._bindOpfsReadPriority(this.immutableCache);
      }
    }

    get activeLiveReads() {
      return this._activeLiveReads;
    }

    get destroyed() {
      return this._destroyed;
    }

    _isLiveReadBusy() {
      if (this._activeLiveReads > 0) {
        return true;
      }
      if (this._mailboxHost) {
        const shared = this._mailboxHost._shared;
        if (shared && shared.stats && shared.stats.activeLanes > 0) {
          return true;
        }
        if (this._mailboxHost._inFlight === true) {
          return true;
        }
      }
      if (
        this.scheduler &&
        typeof this.scheduler._inFlight === 'number' &&
        this.scheduler._inFlight > 0
      ) {
        return true;
      }
      return false;
    }

    _bindOpfsReadPriority(immCache) {
      const store = immCache && immCache._opfsStore;
      if (!store) {
        return;
      }
      if (typeof store.setReadBusyCallback === 'function') {
        store.setReadBusyCallback(() => this._isLiveReadBusy());
      }
      if (typeof store.setActiveReadCount === 'function') {
        store.setActiveReadCount(this._activeLiveReads);
      }
    }

    _unbindOpfsReadPriority(immCache) {
      const store = immCache && immCache._opfsStore;
      if (!store) return;
      if (typeof store.setReadBusyCallback === 'function') store.setReadBusyCallback(null);
      if (typeof store.setActiveReadCount === 'function') store.setActiveReadCount(0);
    }

    _resetLiveReads() {
      this._liveReadEpoch += 1;
      this._activeLiveReads = 0;
      const store = this.immutableCache && this.immutableCache._opfsStore;
      if (!store) return;
      if (typeof store.setActiveReadCount === 'function') store.setActiveReadCount(0);
      else if (typeof store.notifyReadsIdle === 'function' && !this._isLiveReadBusy()) store.notifyReadsIdle();
    }

    _beginLiveRead() {
      this._activeLiveReads += 1;
      const store = this.immutableCache && this.immutableCache._opfsStore;
      if (store && typeof store.setActiveReadCount === 'function') {
        store.setActiveReadCount(this._activeLiveReads);
      }
      return this._liveReadEpoch;
    }

    _endLiveRead(epoch) {
      if (epoch !== undefined && epoch !== this._liveReadEpoch) return;
      if (this._activeLiveReads > 0) this._activeLiveReads -= 1;
      const store = this.immutableCache && this.immutableCache._opfsStore;
      if (!store) return;
      if (typeof store.setActiveReadCount === 'function') {
        store.setActiveReadCount(this._activeLiveReads);
      } else if (
        this._activeLiveReads === 0 &&
        typeof store.notifyReadsIdle === 'function' &&
        !this._isLiveReadBusy()
      ) {
        store.notifyReadsIdle();
      }
    }

    _allocateHandleId() {
      if (this._handles.size >= this._maxOpenHandles) return -24; // EMFILE
      let candidate = this._nextHandle;
      if (!Number.isInteger(candidate) || candidate < 1 || candidate > MAX_INT32_HANDLE) candidate = 1;
      if (this._handles.has(candidate)) {
        let found = -1;
        for (let i = 0; i <= this._maxOpenHandles; i += 1) {
          candidate = candidate >= MAX_INT32_HANDLE ? 1 : candidate + 1;
          if (!this._handles.has(candidate)) {
            found = candidate;
            break;
          }
        }
        if (found < 0) return -24;
        candidate = found;
      }
      this._nextHandle = candidate >= MAX_INT32_HANDLE ? 1 : candidate + 1;
      return candidate;
    }

    _putStatCache(url, size) {
      if (!url || this._statCacheMaxEntries <= 0 || !Number.isSafeInteger(size) || size < 0) return;
      this._negativeStatCache.delete(url);
      setBoundedMapEntry(this._statCache, url, size, this._statCacheMaxEntries);
    }

    _getNegativeStatCache(url) {
      if (this._negativeStatCache.size === 0) return null;
      const entry = this._negativeStatCache.get(url);
      if (!entry) return null;
      if (this._negativeStatCacheTtlMs > 0 && this._now() >= entry.expiresAt) {
        this._negativeStatCache.delete(url);
        return null;
      }
      return entry;
    }

    _putNegativeStatCache(url, errno) {
      if (
        !url ||
        this._negativeStatCacheMaxEntries <= 0 ||
        this._negativeStatCacheTtlMs <= 0 ||
        typeof errno !== 'number' ||
        errno >= 0
      ) {
        return;
      }
      setBoundedMapEntry(
        this._negativeStatCache,
        url,
        { errno: Math.trunc(errno), expiresAt: this._now() + this._negativeStatCacheTtlMs },
        this._negativeStatCacheMaxEntries,
      );
    }

    get prefetchPromise() {
      return this._prefetchPromise;
    }

    get mailboxHost() {
      return this._mailboxHost;
    }

    get mailboxLanes() {
      return this._mailboxLanes;
    }

    get perfProfile() {
      return this._perfProfile;
    }

    get maxConcurrentLanes() {
      if (this._maxMailboxLanes !== null) {
        return this._maxMailboxLanes;
      }
      if (
        this.immutableCache &&
        Number.isInteger(this.immutableCache.maxConcurrentSlabFetches) &&
        this.immutableCache.maxConcurrentSlabFetches > 0
      ) {
        return this.immutableCache.maxConcurrentSlabFetches;
      }
      if (
        Number.isInteger(this._immutableCacheOptions.maxConcurrentSlabFetches) &&
        this._immutableCacheOptions.maxConcurrentSlabFetches > 0
      ) {
        return this._immutableCacheOptions.maxConcurrentSlabFetches;
      }
      return DEFAULT_MAX_CONCURRENT_SLAB_FETCHES;
    }

    _getRangeCacheModule() {
      return resolveRangeCacheModule(this._rangeCacheModule);
    }

    _getHttpfsMailboxModule() {
      return resolveHttpfsMailboxModule(this._httpfsMailboxModule);
    }

    _getIoSchedulerModule() {
      return resolveIoSchedulerModule(this._ioSchedulerModule);
    }

    _getRpf9VfsModule() {
      return resolveRpf9VfsModule(this._rpf9VfsModule);
    }

    _getFetchImpl(override) {
      if (typeof override === 'function') return override;
      if (typeof this.fetchImpl === 'function') return this.fetchImpl;
      if (typeof fetch === 'function') return fetch.bind(globalThis);
      return null;
    }

    _getRouteBases() {
      return {
        dataBase: this.dataBase,
        bootBase: this.bootBase,
        gameBase: this.gameBase,
        shadersBase: this.shadersBase,
      };
    }

    _resolveRouteCore(rawPath, stripDataPrefix = false) {
      const route = resolveHttpfsRoute(rawPath, this._getRouteBases());
      if (!route || !route.ok || route.isRpf) {
        return route;
      }
      const hasDrivePrefix =
        typeof rawPath === 'string' && /^(?:\\\\[?.]\\|\/\/[?.]\/)?[A-Za-z]:/.test(rawPath);
      if (
        !hasDrivePrefix &&
        route.mount === 'data' &&
        (stripDataPrefix || isBcpackTablesPath(route.relPath)) &&
        route.relPath.toLowerCase().startsWith('data/')
      ) {
        const stripped = route.relPath.slice('data/'.length);
        if (!stripped) {
          return { ok: false, error: 'invalid HTTPFS path' };
        }
        return {
          ok: true,
          isRpf: false,
          mount: 'data',
          base: route.base,
          relPath: stripped,
          url: `${route.base}${stripped}`,
        };
      }
      return route;
    }

    _resolveRoute(rawPath) {
      const route = this._resolveRouteCore(rawPath);
      if (!route || !route.ok || route.isRpf || !isBcpackTablesPath(route.relPath)) {
        return route;
      }
      if (this.bcpackTables === false) {
        return Object.assign({}, route, { bcpackDisabled: true });
      }
      if (
        typeof this.bcpackTables === 'string' &&
        route.mount === 'data' &&
        route.relPath.toLowerCase() === 'bcpack.pg6bcpak'
      ) {
        const sanitized = sanitizeBcpackTablesPath(this.bcpackTables);
        if (!sanitized) {
          return { ok: false, error: 'invalid BCPack tables path' };
        }
        const redirected = this._resolveRouteCore(sanitized, true);
        if (
          redirected &&
          redirected.ok &&
          !redirected.isRpf &&
          isBcpackTablesPath(redirected.relPath)
        ) {
          return Object.assign({}, redirected, { bcpackBypassManifest: true });
        }
        return { ok: false, error: 'invalid BCPack tables path' };
      }
      return route;
    }

    _routeToCachePath(route) {
      if (
        this._hasRoutedRangeCache &&
        (route.mount === 'boot' || route.mount === 'game' || route.mount === 'shaders')
      ) {
        return `${MOUNT_CACHE_PREFIX}${route.mount}/${route.relPath}`;
      }
      return route.relPath;
    }

    _createRoutedFetch(baseFetch) {
      if (typeof baseFetch !== 'function') {
        return null;
      }
      const controller = this;
      return function routedFetch(url, init) {
        if (typeof url === 'string') {
          const dataPrefix = controller.dataBase;
          const bootMarker = `${dataPrefix}${MOUNT_CACHE_PREFIX}boot/`;
          if (controller.bootBase && url.startsWith(bootMarker)) {
            const rel = url.slice(bootMarker.length);
            return baseFetch(`${controller.bootBase}${rel}`, init);
          }
          const gameMarker = `${dataPrefix}${MOUNT_CACHE_PREFIX}game/`;
          if (controller.gameBase && url.startsWith(gameMarker)) {
            const rel = url.slice(gameMarker.length);
            return baseFetch(`${controller.gameBase}${rel}`, init);
          }
          const shadersMarker = `${dataPrefix}${MOUNT_CACHE_PREFIX}shaders/`;
          if (controller.shadersBase && url.startsWith(shadersMarker)) {
            const rel = url.slice(shadersMarker.length);
            return baseFetch(`${controller.shadersBase}${rel}`, init);
          }
        }
        return baseFetch(url, init);
      };
    }

    ensureRangeCache() {
      if (!this.rangeCache) {
        const mod = this._getRangeCacheModule();
        if (!mod || typeof mod.RangeCache !== 'function') {
          throw new Error('PlayGta6RangeCache unavailable in io_worker');
        }
        this._hasRoutedRangeCache = true;
        const rangeCacheOpts = {
          dataBase: this.dataBase,
          chunkSize: this._cacheOptions.chunkSize,
          maxBytes: this._cacheOptions.maxBytes,
          maxPrefetchConcurrency: this._cacheOptions.maxPrefetchConcurrency,
          opfsDir: this._cacheOptions.opfsDir || null,
          fetchImpl: this._createRoutedFetch(this._getFetchImpl()),
        };
        if (typeof this._cacheOptions.coalesceAdjacent === 'boolean') {
          rangeCacheOpts.coalesceAdjacent = this._cacheOptions.coalesceAdjacent;
        }
        if (this._cacheOptions.coalesceMaxGapBytes !== undefined) {
          rangeCacheOpts.coalesceMaxGapBytes = this._cacheOptions.coalesceMaxGapBytes;
        }
        if (this._cacheOptions.coalesceMaxMergedBytes !== undefined) {
          rangeCacheOpts.coalesceMaxMergedBytes = this._cacheOptions.coalesceMaxMergedBytes;
        }
        this.rangeCache = new mod.RangeCache(rangeCacheOpts);
        this._customRangeCacheProvided = false;
      }
      return this.rangeCache;
    }

    _resolveAutoRangeBatchEnabled(explicitOpt, customFetchProvided) {
      if (explicitOpt !== undefined) return Boolean(explicitOpt);
      if (customFetchProvided) return false;
      const loc = typeof globalThis !== 'undefined' && globalThis.location;
      return Boolean(loc && typeof loc.origin === 'string' && /^https?:/i.test(loc.origin));
    }

    ensureImmutableCache() {
      if (!this.immutableCache) {
        const rbEnabled = this._resolveAutoRangeBatchEnabled(
          this._immutableCacheOptions.rangeBatchEnabled,
          typeof this.fetchImpl === 'function',
        );
        this.immutableCache = new ImmutableHttpfsCache({
          chunkSize: this._immutableCacheOptions.chunkSize,
          maxBytes: this._immutableCacheOptions.maxBytes,
          slabSize: this._immutableCacheOptions.slabSize,
          slabMaxBytes: this._immutableCacheOptions.slabMaxBytes,
          slabCacheEnabled: this._immutableCacheOptions.slabCacheEnabled,
          slabProfile: this._immutableCacheOptions.slabProfile,
          adaptiveSlabSizing: this._immutableCacheOptions.adaptiveSlabSizing,
          prefetchAheadSlabs: this._immutableCacheOptions.prefetchAheadSlabs,
          maxConcurrentSlabFetches: this._immutableCacheOptions.maxConcurrentSlabFetches,
          sequentialThresholdReads: this._immutableCacheOptions.sequentialThresholdReads,
          negativeCacheTtlMs: this._immutableCacheOptions.negativeCacheTtlMs,
          negativeCacheMaxEntries: this._immutableCacheOptions.negativeCacheMaxEntries,
          metadataMaxEntries: this._immutableCacheOptions.metadataMaxEntries,
          opfsL2: this._immutableCacheOptions.opfsL2,
          opfsCache: this._immutableCacheOptions.opfsCache,
          opfsDir: this._immutableCacheOptions.opfsDir,
          opfsL2Enabled: this._immutableCacheOptions.opfsL2Enabled,
          opfsL2Allowlist: this._immutableCacheOptions.opfsL2Allowlist,
          opfsL2RequireEtag: this._immutableCacheOptions.opfsL2RequireEtag,
          fileFingerprints: this._immutableCacheOptions.fileFingerprints,
          maxPendingOpfsL2Writes: this._immutableCacheOptions.maxPendingOpfsL2Writes,
          maxPendingOpfsL2WriteBytes: this._immutableCacheOptions.maxPendingOpfsL2WriteBytes,
          maxOpfsL2WriteConcurrency: this._immutableCacheOptions.maxOpfsL2WriteConcurrency,
          opfsL2MaxBytes: this._immutableCacheOptions.opfsL2MaxBytes,
          allowLoopbackOpfsL2: this._immutableCacheOptions.allowLoopbackOpfsL2,
          bypassSmallL2OnLoopback: this._immutableCacheOptions.bypassSmallL2OnLoopback,
          bypassGameArchiveL2OnLoopback: this._immutableCacheOptions.bypassGameArchiveL2OnLoopback,
          memoryProfile: this._immutableCacheOptions.memoryProfile,
          rpfHeaderProtectBytes: this._immutableCacheOptions.rpfHeaderProtectBytes,
          rangeBatchClient: this._immutableCacheOptions.rangeBatchClient,
          rangeBatchEnabled: rbEnabled,
          rangeBatchEndpoint: this._immutableCacheOptions.rangeBatchEndpoint,
          rangeBatchMaxSize: this._immutableCacheOptions.rangeBatchMaxSize,
          rangeBatchMinSize: this._immutableCacheOptions.rangeBatchMinSize,
          storageEstimate: this._immutableCacheOptions.storageEstimate,
          perfProfile: this._perfProfile,
          now: this._immutableCacheOptions.now,
          fetchImpl: this._getFetchImpl(),
        });
        this._ownsImmutableCache = true;
        this._bindOpfsReadPriority(this.immutableCache);
      }
      return this.immutableCache;
    }

    async flushOpfsL2Writes() {
      if (this.immutableCache && typeof this.immutableCache.flushOpfsL2Writes === 'function') {
        await this.immutableCache.flushOpfsL2Writes();
      }
      if (this.rangeCache && typeof this.rangeCache.flushOpfsWrites === 'function') {
        await this.rangeCache.flushOpfsWrites();
      }
    }

    reclaimMemory(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      let bytesFreed = 0;
      let immutableResult = null;
      let rangeResult = null;

      if (this.immutableCache && typeof this.immutableCache.reclaimMemory === 'function') {
        immutableResult = this.immutableCache.reclaimMemory(opts);
        bytesFreed += immutableResult.bytesFreed || 0;
      }
      if (this.rangeCache && typeof this.rangeCache.reclaimMemory === 'function') {
        rangeResult = this.rangeCache.reclaimMemory(opts);
        bytesFreed += rangeResult.bytesFreed || 0;
      }
      if (this._pgimHandoffStore) {
        bytesFreed += this._pgimHandoffStore.clear();
      }
      this._statCache.clear();
      this._negativeStatCache.clear();

      return {
        ok: true,
        bytesFreed,
        immutableCache: immutableResult,
        rangeCache: rangeResult,
      };
    }

    trimCache(options = {}) {
      return this.reclaimMemory(options);
    }

    tuneSlabCache(profileOrOptions = 'video4k') {
      const immCache = this.ensureImmutableCache();
      const tuned = immCache.tuneSlabCache(profileOrOptions);
      this._immutableCacheOptions.slabSize = tuned.slabSize;
      this._immutableCacheOptions.slabMaxBytes = tuned.slabMaxBytes;
      this._immutableCacheOptions.slabCacheEnabled =
        tuned.slabSize > 0 && tuned.slabMaxBytes >= tuned.slabSize;
      this._immutableCacheOptions.prefetchAheadSlabs = tuned.prefetchAheadSlabs;
      this._immutableCacheOptions.maxConcurrentSlabFetches = tuned.maxConcurrentSlabFetches;
      this._immutableCacheOptions.sequentialThresholdReads = tuned.sequentialThresholdReads;
      return tuned;
    }

    applyPerfProfile(profileOrName) {
      const profile = coerceIoPerfProfile(profileOrName, this._perfProfileModule);
      this._perfProfile = profile;
      this._perfProfileName = profile.name || null;

      const slabMaxBytes = profile.ioSlabCacheBytes;
      const maxLanes = profile.ioMaxConcurrentLanes;

      this._maxMailboxLanes =
        Number.isInteger(maxLanes) && maxLanes > 0 ? maxLanes : this._maxMailboxLanes;
      this._immutableCacheOptions.slabMaxBytes = slabMaxBytes;
      this._immutableCacheOptions.maxConcurrentSlabFetches = maxLanes;
      this._cacheOptions.maxPrefetchConcurrency = maxLanes;
      this._schedulerOptions.maxConcurrency = maxLanes;

      let slabConfig = {
        slabSize: this._immutableCacheOptions.slabSize || DEFAULT_SLAB_SIZE,
        slabMaxBytes,
        prefetchAheadSlabs:
          this._immutableCacheOptions.prefetchAheadSlabs !== undefined
            ? this._immutableCacheOptions.prefetchAheadSlabs
            : DEFAULT_SLAB_PREFETCH_AHEAD,
        maxConcurrentSlabFetches: maxLanes,
        sequentialThresholdReads:
          this._immutableCacheOptions.sequentialThresholdReads !== undefined
            ? this._immutableCacheOptions.sequentialThresholdReads
            : DEFAULT_SEQUENTIAL_THRESHOLD_READS,
      };
      if (this.immutableCache && typeof this.immutableCache.applyPerfProfile === 'function') {
        slabConfig = this.immutableCache.applyPerfProfile(profile);
        this._immutableCacheOptions.slabSize = slabConfig.slabSize;
        this._immutableCacheOptions.slabMaxBytes = slabConfig.slabMaxBytes;
        this._immutableCacheOptions.prefetchAheadSlabs = slabConfig.prefetchAheadSlabs;
        this._immutableCacheOptions.maxConcurrentSlabFetches = slabConfig.maxConcurrentSlabFetches;
        this._immutableCacheOptions.sequentialThresholdReads = slabConfig.sequentialThresholdReads;
      }
      if (this.rangeCache && typeof this.rangeCache === 'object') {
        this.rangeCache.maxPrefetchConcurrency = maxLanes;
      }
      if (this.scheduler && typeof this.scheduler === 'object') {
        this.scheduler.maxConcurrency = maxLanes;
      }

      return {
        profile: this._perfProfileName,
        slabMaxBytes: slabConfig.slabMaxBytes,
        slabSize: slabConfig.slabSize,
        prefetchAheadSlabs: slabConfig.prefetchAheadSlabs,
        maxConcurrentSlabFetches: slabConfig.maxConcurrentSlabFetches,
        maxConcurrentLanes: this._maxMailboxLanes,
        maxPrefetchConcurrency: maxLanes,
      };
    }

    async prefetchVideoSlabs(rawPath, startOffset = 0, count) {
      const route = this._resolveRoute(rawPath);
      if (!route.ok || route.isRpf) {
        throw createErrnoError(-22, route.error || 'Invalid prefetch path');
      }
      const immCache = this.ensureImmutableCache();
      return immCache.prefetchSlabs(route.url, startOffset, count);
    }

    _shouldUseWholeFileBuffer(route) {
      if (
        !this._wholeFileBufferEnabled ||
        this._wholeFileMaxBytes <= 0 ||
        !route ||
        !route.ok ||
        route.isRpf
      ) {
        return false;
      }
      if (!isWholeFileBufferedPath(route.relPath)) {
        return false;
      }
      if (this._customRangeCacheProvided && !this.fetchImpl) {
        return false;
      }
      return Boolean(this._getFetchImpl());
    }

    _getActiveWholeFileBytes() {
      let total = 0;
      for (const rec of this._activeWholeFiles.values()) {
        if (rec && rec.bytes) {
          total += rec.bytes.byteLength;
        }
      }
      return total;
    }

    _retainWholeFile(url, bytes, size) {
      let rec = this._activeWholeFiles.get(url);
      if (!rec) {
        rec = { bytes, size, refCount: 0 };
        this._activeWholeFiles.set(url, rec);
      }
      rec.refCount += 1;
      return rec;
    }

    _tryRetainWholeFile(url, bytes, size) {
      const existing = this._activeWholeFiles.get(url);
      if (existing) {
        existing.refCount += 1;
        return existing;
      }
      const byteLen = bytes ? bytes.byteLength : 0;
      if (
        byteLen > this._wholeFileMaxBytes ||
        this._getActiveWholeFileBytes() + byteLen > this._wholeFileTotalMaxBytes
      ) {
        this._wholeFileStats.fallbacks += 1;
        return null;
      }
      return this._retainWholeFile(url, bytes, size);
    }

    _releaseWholeFile(url) {
      const rec = this._activeWholeFiles.get(url);
      if (!rec) {
        return false;
      }
      rec.refCount -= 1;
      if (rec.refCount <= 0) {
        this._activeWholeFiles.delete(url);
        this._wholeFileStats.releases += 1;
        return true;
      }
      return false;
    }

    async _fetchWholeFile(url, cleanPath, knownSize) {
      const existing = this._activeWholeFiles.get(url);
      if (existing) {
        return {
          ok: true,
          buffered: true,
          bytes: existing.bytes,
          size: existing.size,
          reused: true,
        };
      }

      const activeTotal = this._getActiveWholeFileBytes();
      const remainingTotal = Math.max(0, this._wholeFileTotalMaxBytes - activeTotal);
      const cap = Math.min(this._wholeFileMaxBytes, remainingTotal);
      if (!this._wholeFileBufferEnabled || cap <= 0) {
        if (this._wholeFileBufferEnabled && this._wholeFileMaxBytes > 0 && remainingTotal <= 0) {
          this._wholeFileStats.fallbacks += 1;
        }
        return { ok: true, buffered: false, size: knownSize, probed: false };
      }

      const immCache =
        this._immutableCacheEnabled && isImmutableHttpfsPath(cleanPath)
          ? this.ensureImmutableCache()
          : null;

      if (immCache) {
        const neg = immCache._getNegative(url);
        if (neg !== null) {
          immCache._stats.negativeHits += 1;
          return { ok: false, buffered: false, errno: neg.errno, status: neg.status };
        }
        if (!Number.isSafeInteger(knownSize)) {
          const cachedSize = immCache.getFileSize(url);
          if (Number.isSafeInteger(cachedSize)) {
            knownSize = cachedSize;
          }
        }
      }

      if (Number.isSafeInteger(knownSize) && knownSize > cap) {
        this._wholeFileStats.fallbacks += 1;
        return { ok: true, buffered: false, size: knownSize, probed: false };
      }

      const inFlight = this._inFlightWholeFiles.get(url);
      if (inFlight) {
        return inFlight;
      }

      const fetchFn = this._getFetchImpl();
      if (typeof fetchFn !== 'function') {
        return { ok: true, buffered: false, size: knownSize, probed: false };
      }

      const isPgim = cleanPath.toLowerCase().endsWith('.pgim');
      const rangeEnd =
        Number.isSafeInteger(knownSize) && knownSize > 0
          ? Math.min(knownSize - 1, cap - 1)
          : cap - 1;

      const promise = (async () => {
        try {
          const res = await fetchFn(url, {
            headers: { Range: `bytes=0-${rangeEnd}` },
          });
          const status = res && typeof res.status === 'number' ? res.status : 0;

          if (status === 416) {
            const cr = parseContentRangeHeader(getResponseHeader(res.headers, 'Content-Range'));
            if (cr && cr.total === 0) {
              if (immCache) {
                immCache.setFileMetadata(url, 0);
              }
              this._wholeFileStats.wholeFileFetches += 1;
              if (isPgim) {
                this._wholeFileStats.pgimFullFetches += 1;
              }
              return {
                ok: true,
                buffered: true,
                bytes: new Uint8Array(0),
                size: 0,
                reused: false,
                probed: true,
              };
            }
            return { ok: false, buffered: false, errno: -5, status: 416 };
          }

          if (status === 404 || status === 403) {
            const errno = status === 403 ? -13 : -2;
            if (immCache) {
              immCache._putNegative(url, errno, status);
            }
            return { ok: false, buffered: false, errno, status };
          }

          if (!res || (!res.ok && status !== 206)) {
            return { ok: false, buffered: false, errno: -5, status: status || 500 };
          }

          if (status === 206) {
            const cr = parseContentRangeHeader(getResponseHeader(res.headers, 'Content-Range'));
            if (cr && !cr.unsatisfied) {
              if (cr.total !== null && immCache) {
                immCache.setFileMetadata(url, cr.total);
              }
              if (cr.total !== null && cr.total > cap) {
                if (res.body && typeof res.body.cancel === 'function') {
                  try {
                    await res.body.cancel();
                  } catch {
                    // Ignore stream cancel errors.
                  }
                }
                this._wholeFileStats.fallbacks += 1;
                return { ok: true, buffered: false, size: cr.total, probed: true };
              }
            }

            const raw = new Uint8Array(await res.arrayBuffer());
            if (cr && !cr.unsatisfied) {
              const total = cr.total;
              const gotComplete =
                cr.start === 0 &&
                (total !== null
                  ? cr.end + 1 >= total && raw.byteLength >= total
                  : cr.end < rangeEnd && raw.byteLength <= cap);
              if (gotComplete) {
                const finalBytes =
                  total !== null && raw.byteLength > total ? raw.slice(0, total) : raw;
                const finalSize = total !== null ? total : finalBytes.byteLength;
                if (immCache) {
                  immCache.setFileMetadata(url, finalSize);
                }
                this._wholeFileStats.wholeFileFetches += 1;
                if (isPgim) {
                  this._wholeFileStats.pgimFullFetches += 1;
                }
                this._wholeFileStats.bytesFetched += finalBytes.byteLength;
                return {
                  ok: true,
                  buffered: true,
                  bytes: finalBytes,
                  size: finalSize,
                  reused: false,
                  probed: true,
                };
              }
              this._wholeFileStats.fallbacks += 1;
              return { ok: true, buffered: false, size: total, probed: true };
            }

            if (raw.byteLength < rangeEnd + 1 && raw.byteLength <= cap) {
              if (immCache) {
                immCache.setFileMetadata(url, raw.byteLength);
              }
              this._wholeFileStats.wholeFileFetches += 1;
              if (isPgim) {
                this._wholeFileStats.pgimFullFetches += 1;
              }
              this._wholeFileStats.bytesFetched += raw.byteLength;
              return {
                ok: true,
                buffered: true,
                bytes: raw,
                size: raw.byteLength,
                reused: false,
                probed: true,
              };
            }
            this._wholeFileStats.fallbacks += 1;
            return { ok: true, buffered: false, size: null, probed: true };
          }

          // 200 OK fallback (server ignored Range and sent full resource).
          const contentLenHeader = getResponseHeader(res.headers, 'Content-Length');
          const declaredLen = contentLenHeader !== null ? Number(contentLenHeader) : null;
          if (Number.isSafeInteger(declaredLen) && declaredLen > cap) {
            if (res.body && typeof res.body.cancel === 'function') {
              try {
                await res.body.cancel();
              } catch {
                // Ignore stream cancel errors.
              }
            }
            if (immCache) {
              immCache.setFileMetadata(url, declaredLen);
            }
            this._wholeFileStats.fallbacks += 1;
            return { ok: true, buffered: false, size: declaredLen, probed: true };
          }

          const raw = new Uint8Array(await res.arrayBuffer());
          if (immCache) {
            immCache.setFileMetadata(url, raw.byteLength);
          }
          if (raw.byteLength <= cap) {
            this._wholeFileStats.wholeFileFetches += 1;
            if (isPgim) {
              this._wholeFileStats.pgimFullFetches += 1;
            }
            this._wholeFileStats.bytesFetched += raw.byteLength;
            return {
              ok: true,
              buffered: true,
              bytes: raw,
              size: raw.byteLength,
              reused: false,
              probed: true,
            };
          }
          this._wholeFileStats.fallbacks += 1;
          return { ok: true, buffered: false, size: raw.byteLength, probed: true };
        } catch (err) {
          return {
            ok: false,
            buffered: false,
            errno: mapErrorToErrno(err, -2),
            status: err && typeof err.status === 'number' ? err.status : null,
          };
        }
      })();

      this._inFlightWholeFiles.set(url, promise);
      try {
        return await promise;
      } finally {
        if (this._inFlightWholeFiles.get(url) === promise) {
          this._inFlightWholeFiles.delete(url);
        }
      }
    }

    _shouldUseImmutableCache(route) {
      if (!this._immutableCacheEnabled || !route || !route.ok || route.isRpf) {
        return false;
      }
      if (!isImmutableHttpfsPath(route.relPath)) {
        return false;
      }
      if (this._customRangeCacheProvided && !this.immutableCache && !this.fetchImpl) {
        return false;
      }
      return Boolean(this.immutableCache || this._getFetchImpl());
    }

    ensureScheduler() {
      const cache = this.ensureRangeCache();
      if (!this.scheduler) {
        const mod = this._getIoSchedulerModule();
        if (mod && typeof mod.IoPriorityScheduler === 'function') {
          const sleepFn =
            typeof this._schedulerOptions.sleep === 'function'
              ? this._schedulerOptions.sleep
              : typeof setTimeout === 'function'
                ? undefined
                : () => Promise.resolve();
          this.scheduler = new mod.IoPriorityScheduler({
            rangeCache: cache,
            maxConcurrency: this._schedulerOptions.maxConcurrency,
            maxRetries: this._schedulerOptions.maxRetries,
            baseRetryDelayMs: this._schedulerOptions.baseRetryDelayMs,
            sleep: sleepFn,
          });
          this._ownsScheduler = true;
        }
      }
      return this.scheduler;
    }

    ensureRpfMountTable() {
      if (!this.rpfMountTable) {
        const mod = this._getRpf9VfsModule();
        if (mod && typeof mod.RpfVfsMountTable === 'function') {
          this.rpfMountTable = new mod.RpfVfsMountTable();
          this._ownsRpfMountTable = true;
        }
      }
      return this.rpfMountTable;
    }

    _ensureManifestIndex() {
      if (!this.manifest || !Array.isArray(this.manifest.files)) {
        this._manifestIndexRef = null;
        this._manifestIndexLen = -1;
        this._manifestIndexExact = null;
        this._manifestIndexLower = null;
        return null;
      }
      const files = this.manifest.files;
      if (
        this._manifestIndexRef === files &&
        this._manifestIndexLen === files.length &&
        this._manifestIndexExact
      ) {
        return {
          exact: this._manifestIndexExact,
          lower: this._manifestIndexLower,
        };
      }
      const exact = new Map();
      const lower = new Map();
      for (let i = 0; i < files.length; i += 1) {
        const entry = files[i];
        if (!entry || typeof entry.path !== 'string') continue;
        try {
          const norm = normalizeRelPath(entry.path);
          if (!exact.has(norm)) {
            exact.set(norm, entry);
          }
          const lowerKey = norm.toLowerCase();
          if (!lower.has(lowerKey)) {
            lower.set(lowerKey, entry);
          }
        } catch {
          // Ignore malformed manifest entries.
        }
      }
      this._manifestIndexRef = files;
      this._manifestIndexLen = files.length;
      this._manifestIndexExact = exact;
      this._manifestIndexLower = lower;
      return { exact, lower };
    }

    _findManifestEntry(cleanPath) {
      const idx = this._ensureManifestIndex();
      if (!idx) {
        return { known: null, entry: null };
      }
      const exactHit = idx.exact.get(cleanPath);
      if (exactHit) {
        return { known: true, entry: exactHit };
      }
      const lowerKey = cleanPath.toLowerCase();
      const lowerHit = idx.lower.get(lowerKey);
      if (lowerHit) {
        return { known: true, entry: lowerHit };
      }
      return { known: false, entry: null };
    }

    _scheduledRead(cleanPath, offset, length, options = {}) {
      const scheduler = this.ensureScheduler();
      const priority = options.priority === undefined ? IO_PRIORITY.NORMAL : options.priority;
      if (scheduler) {
        return scheduler.scheduleRead(cleanPath, offset, length, {
          priority,
          signal: options.signal || null,
        });
      }
      const cache = this.ensureRangeCache();
      return cache.read(cleanPath, offset, length);
    }

    prefetchBootset(entries, options = {}) {
      const rawList = Array.isArray(entries)
        ? entries
        : entries && Array.isArray(entries.entries)
          ? entries.entries
          : [];

      if (rawList.length === 0) {
        return Promise.resolve({
          requested: 0,
          scheduled: 0,
          completed: 0,
          cancelled: 0,
          failed: 0,
        });
      }

      const routedEntries = [];
      for (let i = 0; i < rawList.length; i += 1) {
        const entry = rawList[i];
        if (!entry || typeof entry.path !== 'string') {
          continue;
        }
        const route = this._resolveRoute(entry.path);
        if (!route.ok || route.isRpf) {
          continue;
        }
        routedEntries.push(
          Object.assign({}, entry, { path: this._routeToCachePath(route) }),
        );
      }

      if (routedEntries.length === 0) {
        return Promise.resolve({
          requested: rawList.length,
          scheduled: 0,
          completed: 0,
          cancelled: 0,
          failed: 0,
        });
      }

      const scheduler = this.ensureScheduler();
      if (scheduler && typeof scheduler.schedulePrefetchList === 'function') {
        let signal = options.signal || null;
        if (!signal && typeof AbortController === 'function') {
          this._prefetchAbortController = new AbortController();
          signal = this._prefetchAbortController.signal;
        }
        const p = scheduler.schedulePrefetchList(routedEntries, { signal });
        this._prefetchPromise = p;
        return p;
      }

      const cache = this.ensureRangeCache();
      const p = cache.prefetchBootset(routedEntries, options);
      this._prefetchPromise = p;
      return p;
    }

    cancelPrefetch(options = {}) {
      let cancelled = 0;
      if (this.scheduler && typeof this.scheduler.cancelPrefetch === 'function') {
        cancelled = this.scheduler.cancelPrefetch();
      }
      if (options.abortInFlight && this._prefetchAbortController) {
        try {
          this._prefetchAbortController.abort(options.reason || 'Prefetch cancelled');
        } catch {
          // Ignore already-aborted controller errors.
        }
      }
      return cancelled;
    }

    async ensureRpfMounted(archivePath, options = {}) {
      const route = this._resolveRoute(archivePath);
      if (!route.ok || route.isRpf) {
        throw createErrnoError(-22, route.error || `Invalid RPF archive path: ${archivePath}`);
      }
      const cleanArchive = route.relPath;
      const cacheArchivePath = this._routeToCachePath(route);
      const archiveKey = cleanArchive.toLowerCase();

      const existing = this._mountedArchives.get(archiveKey);
      if (existing) {
        return existing;
      }

      const inFlight = this._inFlightMounts.get(archiveKey);
      if (inFlight) {
        return inFlight;
      }

      if (this._mountedArchives.size + this._inFlightMounts.size >= this._maxMountedArchives) {
        throw createErrnoError(-24, `Mounted RPF archive limit reached (${this._maxMountedArchives})`);
      }

      const rpfMod = this._getRpf9VfsModule();
      if (!rpfMod || typeof rpfMod.RpfArchiveVfs !== 'function') {
        throw createErrnoError(-38, 'PlayGta6Rpf9Vfs unavailable in io_worker');
      }

      const manifestLookup =
        route.mount === 'data'
          ? this._findManifestEntry(cleanArchive)
          : { known: null, entry: null };
      if (manifestLookup.known === false) {
        throw createErrnoError(-2, `RPF archive not found in manifest: ${cleanArchive}`);
      }

      const totalSize =
        options.totalSize !== undefined && options.totalSize !== null
          ? options.totalSize
          : manifestLookup.entry && Number.isSafeInteger(manifestLookup.entry.size)
            ? manifestLookup.entry.size
            : null;

      const mountPriority =
        options.priority === undefined ? IO_PRIORITY.NORMAL : options.priority;

      const mountEpoch = this._lifecycleEpoch;
      const mountPromise = (async () => {
        const record = {
          archivePath: cleanArchive,
          archiveKey,
          vfs: null,
          mountInfo: null,
          mounting: true,
          openPriority: mountPriority,
          pendingPriority: null,
        };

        const rangeReader = (offset, length) => {
          const prio = record.mounting
            ? record.openPriority
            : record.pendingPriority !== null
              ? record.pendingPriority
              : IO_PRIORITY.NORMAL;
          return this._scheduledRead(cacheArchivePath, offset, length, { priority: prio });
        };

        try {
          const vfs = await rpfMod.RpfArchiveVfs.open(rangeReader, totalSize, {
            archivePath: cleanArchive,
            decryptBlock: options.decryptBlock || this.decryptBlock || undefined,
            decompressEntry: options.decompressEntry || this.decompressEntry || undefined,
          });
          record.mounting = false;
          record.vfs = vfs;

          if (this._destroyed || this._lifecycleEpoch !== mountEpoch) {
            return record;
          }

          const mountTable = this.ensureRpfMountTable();
          if (mountTable) {
            const mountPrefix =
              typeof options.mountPrefix === 'string' ? options.mountPrefix : cleanArchive;
            record.mountInfo = mountTable.mount(mountPrefix, vfs, {
              priority: options.mountPriority,
            });
          }

          this._mountedArchives.set(archiveKey, record);
          return record;
        } catch (err) {
          this._rpfMountErrors += 1;
          throw err;
        } finally {
          if (this._inFlightMounts.get(archiveKey) === mountPromise) {
            this._inFlightMounts.delete(archiveKey);
          }
        }
      })();

      this._inFlightMounts.set(archiveKey, mountPromise);
      return mountPromise;
    }

    _readFromMountedRpf(record, innerPath, offset, length, priority) {
      // RpfArchiveVfs.readFileRange invokes its _readRange callback synchronously before
      // awaiting, so scoping `pendingPriority` around the call attaches the exact caller
      // priority to the scheduled IoPriorityScheduler task without cross-request races.
      record.pendingPriority = priority === undefined ? IO_PRIORITY.NORMAL : priority;
      try {
        return record.vfs.readFileRange(innerPath, offset, length);
      } finally {
        record.pendingPriority = null;
      }
    }

    _recordReadSuccess(byteLength, elapsedMs) {
      const bytes = Number.isFinite(byteLength) && byteLength > 0 ? Math.floor(byteLength) : 0;
      const dur = Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : 0;
      this._streamingStats.readsCompleted += 1;
      this._streamingStats.bytesTransferred += bytes;
      this._streamingStats.totalReadMs += dur;
      if (dur > this._streamingStats.maxReadMs) {
        this._streamingStats.maxReadMs = dur;
      }
    }

    _recordReadError(err, forceCount = false) {
      if (err && typeof err === 'object') {
        if (!forceCount && this._countedErrors.has(err)) {
          return;
        }
        this._countedErrors.add(err);
      }
      this._streamingStats.errorCount += 1;
    }

    async _readRpfRange(pathStr, offset, length, priority) {
      const parsed = parseRpfVirtualPath(pathStr, {
        manifest: this.manifest,
        rpf9VfsModule: this._getRpf9VfsModule(),
      });
      const record = await this.ensureRpfMounted(parsed.archivePath, { priority });
      const mountTable = this.ensureRpfMountTable();
      const resolved = mountTable ? mountTable.resolve(parsed.mountPath) : null;
      if (resolved) {
        if (!resolved.stat.isFile) {
          throw createErrnoError(-21, `Path is a directory, not a file: ${pathStr}`);
        }
        const targetRec =
          (resolved.vfs.archivePath &&
            this._mountedArchives.get(resolved.vfs.archivePath.toLowerCase())) ||
          record;
        return this._readFromMountedRpf(
          targetRec,
          resolved.archivePath,
          offset,
          length,
          priority,
        );
      }
      return this._readFromMountedRpf(record, parsed.innerPath, offset, length, priority);
    }

    async _readCoalescedRangeCacheSpan(cache, relPath, offset, length, maxMergedBytes, signal) {
      if (signal && signal.aborted) {
        const abortErr = createErrnoError(-4, 'The operation was aborted');
        abortErr.name = 'AbortError';
        abortErr.code = 'ABORT_ERR';
        throw abortErr;
      }
      if (length === 0) {
        return new Uint8Array(0);
      }
      const cleanPath = normalizeRelPath(relPath);
      let effectiveLength = length;
      if (cache._fileSizes && cache._fileSizes.has(cleanPath)) {
        const knownTotal = cache._fileSizes.get(cleanPath);
        if (offset >= knownTotal) {
          return new Uint8Array(0);
        }
        effectiveLength = Math.min(length, knownTotal - offset);
      }
      const firstChunk = Math.floor(offset / cache.chunkSize);
      const lastChunk = Math.floor((offset + effectiveLength - 1) / cache.chunkSize);
      const specs = [];
      for (let idx = firstChunk; idx <= lastChunk; idx += 1) {
        const chunkStart = idx * cache.chunkSize;
        const requiredEndInChunk = Math.min(
          cache.chunkSize,
          offset + effectiveLength - chunkStart,
        );
        specs.push({ chunkIndex: idx, requiredEndInChunk });
      }
      const chunks = await cache._getChunksCoalesced(cleanPath, specs, {
        isPrefetch: false,
        countMiss: true,
        countCoalesce: true,
        maxMergedBytes,
      });
      if (signal && signal.aborted) {
        const abortErr = createErrnoError(-4, 'The operation was aborted');
        abortErr.name = 'AbortError';
        abortErr.code = 'ABORT_ERR';
        throw abortErr;
      }
      const slices = [];
      let totalBytes = 0;
      for (let i = 0; i < chunks.length; i += 1) {
        const chunkIndex = firstChunk + i;
        const chunk = chunks[i];
        if (!chunk || chunk.byteLength === 0) {
          break;
        }
        const chunkStart = chunkIndex * cache.chunkSize;
        const sliceStart = Math.max(0, offset - chunkStart);
        const sliceEnd = Math.min(chunk.byteLength, offset + effectiveLength - chunkStart);
        if (sliceEnd > sliceStart) {
          const part = chunk.subarray(sliceStart, sliceEnd);
          slices.push(part);
          totalBytes += part.byteLength;
        }
        if (chunk.byteLength < cache.chunkSize) {
          break;
        }
      }
      const out = new Uint8Array(totalBytes);
      let cursor = 0;
      for (let i = 0; i < slices.length; i += 1) {
        out.set(slices[i], cursor);
        cursor += slices[i].byteLength;
      }
      return out;
    }

    async _fetchBatchGroupSpan(group, options, maxCoalescedBytes) {
      const signal = options && options.signal ? options.signal : null;
      if (signal && signal.aborted) {
        const abortErr = createErrnoError(-4, 'The operation was aborted');
        abortErr.name = 'AbortError';
        abortErr.code = 'ABORT_ERR';
        throw abortErr;
      }
      if (group.route.isRpf) {
        return this._readRpfRange(group.route.url, group.offset, group.length, group.priority);
      }
      if (this.immutableCache && this._shouldUseImmutableCache(group.route)) {
        const hotImmutableBytes = this.immutableCache.tryReadSync(
          group.route.url,
          group.offset,
          group.length,
          SYNC_COPY_OPTS,
        );
        if (hotImmutableBytes !== null) {
          return hotImmutableBytes;
        }
        if (
          this.immutableCache.hasInFlightOverlap(group.route.url, group.offset, group.length) ||
          (this.immutableCache._rangeBatchClient &&
            this.immutableCache._rangeBatchClient.isAvailableForUrl(group.route.url))
        ) {
          return this.immutableCache.read(group.route.url, group.offset, group.length);
        }
      }
      const cachePath = this._routeToCachePath(group.route);
      const cache = this.ensureRangeCache();
      if (
        group.coalesced &&
        !this._customRangeCacheProvided &&
        cache &&
        !cache.coalesceAdjacent &&
        typeof cache._getChunksCoalesced === 'function' &&
        Number.isInteger(cache.chunkSize) &&
        cache.chunkSize > 0
      ) {
        const firstChunk = Math.floor(group.offset / cache.chunkSize);
        const lastChunk = Math.floor((group.offset + group.length - 1) / cache.chunkSize);
        if (lastChunk > firstChunk) {
          return this._readCoalescedRangeCacheSpan(
            cache,
            cachePath,
            group.offset,
            group.length,
            maxCoalescedBytes,
            signal,
          );
        }
      }
      return this._scheduledRead(cachePath, group.offset, group.length, {
        priority: group.priority,
        signal,
      });
    }

    async read(pathStr, offset, length, options = {}) {
      const priority = options.priority === undefined ? IO_PRIORITY.NORMAL : options.priority;
      const startMs = this._now();
      let liveReadEpoch = -1;

      try {
        let bytes;
        if (isRpfVirtualPath(pathStr)) {
          liveReadEpoch = this._beginLiveRead();
          bytes = await this._readRpfRange(pathStr, offset, length, priority);
        } else {
          const route = this._resolveRoute(pathStr);
          if (!route.ok) {
            throw createErrnoError(-22, route.error);
          }
          if (options.signal && options.signal.aborted) {
            const abortErr = createErrnoError(-4, 'The operation was aborted');
            abortErr.name = 'AbortError';
            abortErr.code = 'ABORT_ERR';
            throw abortErr;
          }
          const hotImmutableBytes =
            this.immutableCache && this._shouldUseImmutableCache(route)
              ? this.immutableCache.tryReadSync(route.url, offset, length, SYNC_COPY_OPTS)
              : null;
          if (hotImmutableBytes !== null) {
            bytes = hotImmutableBytes;
          } else if (
            this.immutableCache &&
            this._shouldUseImmutableCache(route) &&
            this.immutableCache.hasInFlightOverlap(route.url, offset, length)
          ) {
            liveReadEpoch = this._beginLiveRead();
            bytes = await this.immutableCache.read(route.url, offset, length);
          } else {
            liveReadEpoch = this._beginLiveRead();
            bytes = await this._scheduledRead(this._routeToCachePath(route), offset, length, {
              priority,
              signal: options.signal || null,
            });
          }
        }
        const elapsedMs = Math.max(0, this._now() - startMs);
        this._recordReadSuccess(bytes ? bytes.byteLength : 0, elapsedMs);
        return bytes;
      } catch (err) {
        this._recordReadError(err);
        throw err;
      } finally {
        if (liveReadEpoch !== -1) {
          this._endLiveRead(liveReadEpoch);
        }
      }
    }

    async readBatch(requests, options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      if (!Array.isArray(requests)) {
        const err = createErrnoError(-22, 'readBatch requests must be an array');
        this._recordReadError(err);
        throw err;
      }

      this._streamingStats.batchedRequests += 1;

      if (requests.length === 0) {
        return {
          ok: true,
          results: [],
          requested: 0,
          succeeded: 0,
          failed: 0,
          fetches: 0,
          coalescedFetches: 0,
          bytesTransferred: 0,
          transferList: [],
        };
      }

      const failFast = Boolean(opts.failFast);
      const isolateBuffers = Boolean(opts.isolateBuffers);
      const maxGapBytes =
        Number.isFinite(opts.maxGapBytes) && opts.maxGapBytes >= 0
          ? Math.floor(opts.maxGapBytes)
          : this._batchCoalesceMaxGapBytes;
      const rawMaxCoalesced =
        Number.isFinite(opts.maxCoalescedBytes) && opts.maxCoalescedBytes > 0
          ? Math.floor(opts.maxCoalescedBytes)
          : this._batchCoalesceMaxBytes;
      const maxCoalescedBytes = Math.max(1, Math.min(rawMaxCoalesced, MAX_COALESCED_FETCH_BYTES));

      const plan = coalesceBatchReadRequests(
        requests,
        Object.assign({}, this._getRouteBases(), {
          path: opts.path,
          priority: opts.priority,
          maxGapBytes,
          maxCoalescedBytes,
        }),
      );

      if (failFast && plan.invalidItems.length > 0) {
        const firstInvalid = plan.invalidItems[0];
        const err = createErrnoError(firstInvalid.errno, firstInvalid.error);
        this._recordReadError(err);
        throw err;
      }

      const results = new Array(requests.length);
      let succeeded = 0;
      let failed = 0;
      let batchCoalescedFetches = 0;
      let batchBytesTransferred = 0;

      const makeSuccessResult = (index, id, bytes, coalesced) => {
        const out = {
          index,
          ok: true,
          bytes,
          byteOffset: bytes.byteOffset,
          byteLength: bytes.byteLength,
          coalesced: Boolean(coalesced),
        };
        if (id !== undefined) {
          out.id = id;
        }
        return out;
      };

      const makeErrorResult = (index, id, errorMsg, errno) => {
        const out = {
          index,
          ok: false,
          bytes: null,
          error: errorMsg,
          errno,
        };
        if (id !== undefined) {
          out.id = id;
        }
        return out;
      };

      for (let i = 0; i < plan.invalidItems.length; i += 1) {
        const inv = plan.invalidItems[i];
        this._streamingStats.errorCount += 1;
        failed += 1;
        results[inv.index] = makeErrorResult(inv.index, inv.id, inv.error, inv.errno);
      }

      for (let i = 0; i < plan.zeroItems.length; i += 1) {
        const z = plan.zeroItems[i];
        const empty = new Uint8Array(0);
        this._recordReadSuccess(0, 0);
        succeeded += 1;
        results[z.index] = makeSuccessResult(z.index, z.id, empty, false);
      }

      const groupTasks = plan.groups.map(async (group) => {
        if (group.coalesced) {
          batchCoalescedFetches += 1;
          this._streamingStats.coalescedFetches += 1;
          this._streamingStats.rangesCoalesced += group.items.length;
        }
        const groupStartMs = this._now();
        try {
          const rawSpan = await this._fetchBatchGroupSpan(group, opts, maxCoalescedBytes);
          const groupElapsedMs = Math.max(0, this._now() - groupStartMs);
          const ownedSpan = ensureTransferableBytes(rawSpan);

          let sharedHighWaterRelEnd = 0;
          for (let i = 0; i < group.items.length; i += 1) {
            const item = group.items[i];
            const relStart = item.offset - group.offset;
            let itemBytes;
            if (relStart >= ownedSpan.byteLength) {
              itemBytes = new Uint8Array(0);
            } else {
              const relEnd = Math.min(ownedSpan.byteLength, relStart + item.length);
              if (
                group.items.length === 1 &&
                relStart === 0 &&
                relEnd === ownedSpan.byteLength
              ) {
                itemBytes = ownedSpan;
                sharedHighWaterRelEnd = relEnd;
              } else if (!isolateBuffers && relStart >= sharedHighWaterRelEnd) {
                // Zero-copy subarray view sharing the coalesced transferable ArrayBuffer.
                itemBytes = ownedSpan.subarray(relStart, relEnd);
                sharedHighWaterRelEnd = relEnd;
              } else {
                // Isolated copy for overlapping ranges or explicit isolateBuffers mode.
                itemBytes = ownedSpan.slice(relStart, relEnd);
              }
            }

            this._recordReadSuccess(itemBytes.byteLength, groupElapsedMs);
            batchBytesTransferred += itemBytes.byteLength;
            succeeded += 1;
            results[item.index] = makeSuccessResult(
              item.index,
              item.id,
              itemBytes,
              group.coalesced,
            );
          }
        } catch (err) {
          if (failFast) {
            this._recordReadError(err);
            throw err;
          }
          const errno = mapErrorToErrno(err, -5);
          const errStr = err && err.message ? err.message : String(err);
          if (err && typeof err === 'object') {
            this._countedErrors.add(err);
          }
          for (let i = 0; i < group.items.length; i += 1) {
            const item = group.items[i];
            this._streamingStats.errorCount += 1;
            failed += 1;
            results[item.index] = makeErrorResult(item.index, item.id, errStr, errno);
          }
        }
      });

      if (plan.groups.length > 0) {
        const liveReadEpoch = this._beginLiveRead();
        try {
          await Promise.all(groupTasks);
        } finally {
          this._endLiveRead(liveReadEpoch);
        }
      }

      const transferList = collectTransferableBuffers(results);
      return {
        ok: failed === 0,
        results,
        requested: requests.length,
        succeeded,
        failed,
        fetches: plan.groups.length,
        coalescedFetches: batchCoalescedFetches,
        bytesTransferred: batchBytesTransferred,
        transferList,
      };
    }

    async stat(pathStr, options = {}) {
      const priority = options.priority === undefined ? IO_PRIORITY.NORMAL : options.priority;
      if (isRpfVirtualPath(pathStr)) {
        const parsed = parseRpfVirtualPath(pathStr, {
          manifest: this.manifest,
          rpf9VfsModule: this._getRpf9VfsModule(),
          allowEmptyInner: true,
        });
        const record = await this.ensureRpfMounted(parsed.archivePath, { priority });
        const mountTable = this.ensureRpfMountTable();
        const st = mountTable
          ? mountTable.stat(parsed.mountPath)
          : record.vfs.stat(parsed.innerPath);
        if (!st) {
          return null;
        }
        return Object.assign({}, st, {
          archivePath: parsed.archivePath,
          innerPath: parsed.innerPath,
        });
      }

      const route = this._resolveRoute(pathStr);
      if (!route.ok) {
        throw createErrnoError(-22, route.error);
      }
      if (route.bcpackDisabled) {
        return null;
      }
      const cleanPath = route.relPath;
      const skipManifest = isBcpackTablesPath(cleanPath) || route.bcpackBypassManifest === true;
      let manifestLookup =
        (route.mount === 'data' || route.mount === 'game') && !skipManifest
          ? this._findManifestEntry(cleanPath)
          : { known: null, entry: null };
      if (route.mount === 'game' && manifestLookup.known === false) {
        const prefixed = this._findManifestEntry(`game/${cleanPath}`);
        manifestLookup = prefixed.known === true ? prefixed : { known: null, entry: null };
      }
      if (manifestLookup.known === true) {
        return {
          path: cleanPath,
          kind: 'file',
          isFile: true,
          isDirectory: false,
          size: manifestLookup.entry.size ?? null,
        };
      }
      if (this.immutableCache && this._shouldUseImmutableCache(route)) {
        const cachedMeta = this.immutableCache.getFileMetadata(route.url);
        if (cachedMeta) {
          return {
            path: cleanPath,
            kind: 'file',
            isFile: true,
            isDirectory: false,
            size: cachedMeta.size,
          };
        }
      }
      return null;
    }

    /**
     * Fast 1-roundtrip HTTPFS Stat resolver for `HttpfsOp.Stat` (opcode 5).
     * Returns an exact non-negative integer byte size synchronously (zero network fetches)
     * whenever the file size is cached in `manifest.files`, `_activeWholeFiles`,
     * `immutableCache`, or an open handle; returns `-2` (ENOENT) synchronously when the
     * manifest proves absence on the `/data/` mount; otherwise falls back to a single
     * `HEAD` / `Range: bytes=0-0` probe (never 40-60 binary-search probes).
     */
    statHandle(rawPath) {
      if (typeof rawPath !== 'string' || rawPath.length === 0) {
        return -22; // EINVAL
      }
      if (isRpfVirtualPath(rawPath)) {
        const liveReadEpoch = this._beginLiveRead();
        return this.stat(rawPath, CRITICAL_PRIORITY_OPTS).then(
          (info) => {
            this._endLiveRead(liveReadEpoch);
            if (!info) return -2;
            if (!info.isFile) return -21;
            return Number.isSafeInteger(info.size) && info.size >= 0 ? info.size : -2;
          },
          (err) => {
            this._endLiveRead(liveReadEpoch);
            return mapErrorToErrno(err, -2);
          },
        );
      }

      const route = this._resolveRoute(rawPath);
      if (!route.ok) {
        return -22; // EINVAL
      }
      if (route.bcpackDisabled) {
        return -2; // ENOENT
      }

      const cleanPath = route.relPath;
      const skipManifest = isBcpackTablesPath(cleanPath) || route.bcpackBypassManifest === true;
      // 1. In-memory manifest lookup (0 network fetches).
      // User-supplied *.pg6bcpak tables live under /data/ without requiring a manifest entry.
      if ((route.mount === 'data' || route.mount === 'game') && !skipManifest) {
        let manifestLookup = this._findManifestEntry(cleanPath);
        if (route.mount === 'game' && manifestLookup.known === false) {
          const prefixed = this._findManifestEntry(`game/${cleanPath}`);
          manifestLookup = prefixed.known === true ? prefixed : { known: null, entry: null };
        }
        if (
          manifestLookup.known === true &&
          manifestLookup.entry &&
          Number.isSafeInteger(manifestLookup.entry.size) &&
          manifestLookup.entry.size >= 0
        ) {
          if (this._streamingStats) {
            this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          }
          return manifestLookup.entry.size;
        }
        if (route.mount === 'data' && manifestLookup.known === false) {
          if (this._streamingStats) {
            this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          }
          return -2; // ENOENT
        }
      }

      // 2. Active whole-file buffer hit (0 network fetches).
      const existingWhole = this._activeWholeFiles.get(route.url);
      if (existingWhole) {
        const size = Number.isSafeInteger(existingWhole.size)
          ? existingWhole.size
          : existingWhole.bytes
            ? existingWhole.bytes.byteLength
            : null;
        if (Number.isSafeInteger(size) && size >= 0) {
          if (this._streamingStats) {
            this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          }
          return size;
        }
      }

      // 2b. Preloaded PGIM handoff store hit (0 network fetches, #2076).
      if (this._pgimHandoffStore && isWholeFileBufferedPath(cleanPath)) {
        const handoffSize = this._pgimHandoffStore.peekSize(route.url);
        if (Number.isSafeInteger(handoffSize) && handoffSize >= 0) {
          if (this._streamingStats) {
            this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          }
          return handoffSize;
        }
      }

      // 3. ImmutableHttpfsCache metadata / negative cache hit (0 network fetches).
      if (this.immutableCache) {
        const cachedMeta = this.immutableCache.getFileMetadata(route.url);
        if (cachedMeta && Number.isSafeInteger(cachedMeta.size) && cachedMeta.size >= 0) {
          if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          return cachedMeta.size;
        }
        const neg =
          typeof this.immutableCache._getNegative === 'function'
            ? this.immutableCache._getNegative(route.url)
            : null;
        if (neg !== null) {
          if (this.immutableCache._stats) this.immutableCache._stats.negativeHits += 1;
          if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          return typeof neg.errno === 'number' && neg.errno < 0 ? neg.errno : -2;
        }
      }

      // 3b. Bounded positive/negative stat cache hit & RangeCache file-size hit (0 network fetches).
      const cachedStatSize = this._statCache.get(route.url);
      if (cachedStatSize !== undefined) {
        if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
        return cachedStatSize;
      }
      const cachedNegStat = this._getNegativeStatCache(route.url);
      if (cachedNegStat !== null) {
        if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
        return cachedNegStat.errno;
      }
      if (this.rangeCache) {
        const rangeKnownSize = this._getRangeCacheFileSize(
          this.rangeCache,
          this._routeToCachePath(route),
        );
        if (rangeKnownSize !== null) {
          if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          return rangeKnownSize;
        }
      }

      // 4. Already-open handle size hit (0 network fetches).
      for (const entry of this._handles.values()) {
        if (
          entry &&
          entry.kind === 'direct' &&
          entry.url === route.url &&
          Number.isSafeInteger(entry.size) &&
          entry.size >= 0
        ) {
          if (this._streamingStats) this._streamingStats.statHits = (this._streamingStats.statHits || 0) + 1;
          return entry.size;
        }
      }

      // 5. Fallback: 1-request probe (ImmutableHttpfsCache.open or single HEAD/Range probe).
      if (this._streamingStats) {
        this._streamingStats.statMisses = (this._streamingStats.statMisses || 0) + 1;
      }
      if (this._shouldUseImmutableCache(route)) {
        const immCache = this.ensureImmutableCache();
        const liveReadEpoch = this._beginLiveRead();
        return immCache.open(route.url).then(
          (openRes) => {
            this._endLiveRead(liveReadEpoch);
            if (!openRes || !openRes.ok) {
              return openRes && typeof openRes.errno === 'number' && openRes.errno < 0 ? openRes.errno : -2;
            }
            return Number.isSafeInteger(openRes.size) && openRes.size >= 0 ? openRes.size : -38;
          },
          (err) => {
            this._endLiveRead(liveReadEpoch);
            return mapErrorToErrno(err, -2);
          },
        );
      }

      const fetchFn = this._getFetchImpl();
      if (typeof fetchFn !== 'function') return -38; // ENOSYS
      const existingStatPromise = this._inFlightStats.get(route.url);
      if (existingStatPromise) return existingStatPromise;

      const statEpoch = this._lifecycleEpoch;
      const cacheable = !isDumpVirtualPath(rawPath);
      const recordStat = (val) => {
        if (cacheable && this._lifecycleEpoch === statEpoch) {
          if (val >= 0) this._putStatCache(route.url, val);
          else if (val === -2 || val === -13) this._putNegativeStatCache(route.url, val);
        }
        return val;
      };
      const cancelBody = async (res) => {
        if (res && res.body && typeof res.body.cancel === 'function') {
          try {
            await res.body.cancel();
          } catch {
            // Ignore stream cancel errors.
          }
        }
      };
      const liveReadEpoch = this._beginLiveRead();
      const probePromise = (async () => {
        try {
          const headRes = await fetchFn(route.url, { method: 'HEAD' });
          if (headRes.status === 404) return recordStat(-2);
          if (headRes.status === 403) return recordStat(-13);
          if (headRes.ok) {
            const cl = getResponseHeader(headRes.headers, 'Content-Length');
            if (cl !== null && /^\d+$/.test(cl.trim())) {
              const parsed = Number(cl.trim());
              if (Number.isSafeInteger(parsed) && parsed >= 0) return recordStat(parsed);
            }
          }
          const rangeRes = await fetchFn(route.url, { method: 'GET', headers: { Range: 'bytes=0-0' } });
          if (rangeRes.status === 404 || rangeRes.status === 403) {
            await cancelBody(rangeRes);
            return recordStat(rangeRes.status === 403 ? -13 : -2);
          }
          if (rangeRes.status === 416 || rangeRes.status === 206) {
            const cr = parseContentRangeHeader(getResponseHeader(rangeRes.headers, 'Content-Range'));
            await cancelBody(rangeRes);
            if (cr && Number.isSafeInteger(cr.total) && cr.total >= 0) return recordStat(cr.total);
          }
          if (rangeRes.status === 200) {
            const cl = getResponseHeader(rangeRes.headers, 'Content-Length');
            if (cl !== null && /^\d+$/.test(cl.trim())) {
              const parsed = Number(cl.trim());
              if (Number.isSafeInteger(parsed) && parsed >= 0) {
                await cancelBody(rangeRes);
                return recordStat(parsed);
              }
            }
            const buf = await rangeRes.arrayBuffer();
            return recordStat(buf.byteLength);
          }
          await cancelBody(rangeRes);
          return -38;
        } catch (err) {
          return mapErrorToErrno(err, -5);
        } finally {
          this._endLiveRead(liveReadEpoch);
          if (this._inFlightStats.get(route.url) === probePromise) this._inFlightStats.delete(route.url);
        }
      })();
      this._inFlightStats.set(route.url, probePromise);
      return probePromise;
    }

    async listDir(pathStr, options = {}) {
      const priority = options.priority === undefined ? IO_PRIORITY.NORMAL : options.priority;
      if (!isRpfVirtualPath(pathStr)) {
        throw createErrnoError(-22, `listDir requires an rpf:// virtual path: ${pathStr}`);
      }
      const parsed = parseRpfVirtualPath(pathStr, {
        manifest: this.manifest,
        rpf9VfsModule: this._getRpf9VfsModule(),
        allowEmptyInner: true,
      });
      const record = await this.ensureRpfMounted(parsed.archivePath, { priority });
      const mountTable = this.ensureRpfMountTable();
      if (mountTable) {
        return mountTable.listDir(parsed.mountPath);
      }
      return record.vfs.listDir(parsed.innerPath);
    }

    _commitRpfHandle(rawPath, parsed, record) {
      const mountTable = this.ensureRpfMountTable();
      const resolved = mountTable ? mountTable.resolve(parsed.mountPath) : null;
      const stat = resolved ? resolved.stat : record.vfs.stat(parsed.innerPath);

      if (!stat) {
        return -2; // ENOENT
      }
      if (!stat.isFile) {
        return -21; // EISDIR
      }

      const handle = this._allocateHandleId();
      if (handle < 0) {
        return handle;
      }

      const vfs = resolved ? resolved.vfs : record.vfs;
      const innerPath = resolved ? resolved.archivePath : stat.path;
      const mountRecord =
        (vfs.archivePath && this._mountedArchives.get(vfs.archivePath.toLowerCase())) || record;

      this._handles.set(handle, {
        kind: 'rpf',
        rawPath,
        archivePath: parsed.archivePath,
        innerPath,
        mountPath: parsed.mountPath,
        vfs,
        mountRecord,
        size: stat.size,
      });
      return handle;
    }

    async _openHandleRpfAsync(rawPath, parsed) {
      const openEpoch = this._lifecycleEpoch;
      const liveReadEpoch = this._beginLiveRead();
      try {
        let record;
        try {
          record = await this.ensureRpfMounted(parsed.archivePath, CRITICAL_PRIORITY_OPTS);
        } catch (err) {
          return mapErrorToErrno(err, -2);
        }
        if (this._destroyed || this._lifecycleEpoch !== openEpoch) {
          return -1;
        }
        return this._commitRpfHandle(rawPath, parsed, record);
      } finally {
        this._endLiveRead(liveReadEpoch);
      }
    }

    _commitDirectHandle(
      route,
      cleanPath,
      cachePath,
      useImmutableCache,
      wholeFileBytes,
      wholeFilePending,
      resolvedSize,
      retainedWholeUrl,
    ) {
      const handle = this._allocateHandleId();
      if (handle < 0) {
        if (retainedWholeUrl !== null) this._releaseWholeFile(retainedWholeUrl);
        return handle;
      }
      this._handles.set(handle, {
        kind: 'direct',
        path: cleanPath,
        cachePath,
        mount: route.mount,
        url: route.url,
        useImmutableCache,
        wholeFileBytes,
        wholeFilePending,
        size: resolvedSize,
      });
      return handle;
    }

    async _openHandleDirectAsync(
      route,
      cleanPath,
      cachePath,
      manifestLookup,
      useImmutableCache,
      probeOnOpen,
      resolvedSize,
      wholeFileBytes,
      wholeFilePending,
      alreadyProbed,
      needWholeFileFetch,
    ) {
      const openEpoch = this._lifecycleEpoch;
      const liveReadEpoch = this._beginLiveRead();
      let retainedWholeUrl = null;
      try {
        if (needWholeFileFetch) {
          const wfRes = await this._fetchWholeFile(route.url, cleanPath, resolvedSize);
          if (this._destroyed || this._lifecycleEpoch !== openEpoch) return -1;
          if (!wfRes.ok) return typeof wfRes.errno === 'number' && wfRes.errno < 0 ? wfRes.errno : -2;
          if (wfRes.buffered) {
            const rec = this._tryRetainWholeFile(route.url, wfRes.bytes, wfRes.size);
            if (rec) {
              wholeFileBytes = rec.bytes;
              resolvedSize = rec.size;
              alreadyProbed = true;
              retainedWholeUrl = route.url;
            } else {
              if (Number.isSafeInteger(wfRes.size)) resolvedSize = wfRes.size;
              alreadyProbed = Boolean(wfRes.probed);
            }
          } else {
            if (Number.isSafeInteger(wfRes.size)) resolvedSize = wfRes.size;
            alreadyProbed = Boolean(wfRes.probed);
          }
        }
        if (wholeFileBytes === null && !wholeFilePending) {
          if (useImmutableCache) {
            const immCache = this.ensureImmutableCache();
            if (manifestLookup.known === true) {
              immCache.setFileMetadata(route.url, resolvedSize);
            } else if (probeOnOpen && !alreadyProbed) {
              const openRes = await immCache.open(route.url);
              if (this._destroyed || this._lifecycleEpoch !== openEpoch) return -1;
              if (!openRes.ok) return typeof openRes.errno === 'number' && openRes.errno < 0 ? openRes.errno : -2;
              if (Number.isSafeInteger(openRes.size)) resolvedSize = openRes.size;
            } else if (resolvedSize === null) {
              const cachedSize = immCache.getFileSize(route.url);
              if (Number.isSafeInteger(cachedSize)) resolvedSize = cachedSize;
            }
          } else {
            try {
              this.ensureRangeCache();
            } catch {
              return -19; // ENODEV
            }
            if (manifestLookup.known === null && probeOnOpen && !alreadyProbed) {
              try {
                await this._scheduledRead(cachePath, 0, 1, CRITICAL_PRIORITY_OPTS);
              } catch (err) {
                return mapErrorToErrno(err, -2);
              }
              if (this._destroyed || this._lifecycleEpoch !== openEpoch) return -1;
            }
          }
        }
        if (this._destroyed || this._lifecycleEpoch !== openEpoch) {
          if (retainedWholeUrl !== null) this._releaseWholeFile(retainedWholeUrl);
          return -1;
        }
        return this._commitDirectHandle(
          route,
          cleanPath,
          cachePath,
          useImmutableCache,
          wholeFileBytes,
          wholeFilePending,
          resolvedSize,
          retainedWholeUrl,
        );
      } finally {
        this._endLiveRead(liveReadEpoch);
      }
    }

    _openHandleFast(rawPath, probeOnOpen, wantsWrite, appendMode, bufferedMode) {
      if (wantsWrite) {
        const dumpRoute = resolveDumpWriteRoute(rawPath, {
          allowDumpWrites: this.allowDumpWrites,
          dumpEndpoint: this.dumpEndpoint,
        });
        if (!dumpRoute.ok) {
          this._dumpWriteStats.dumpWriteErrors += 1;
          return dumpRoute.errno;
        }
        const handle = this._allocateHandleId();
        if (handle < 0) {
          this._dumpWriteStats.dumpWriteErrors += 1;
          return handle;
        }
        this._handles.set(handle, {
          kind: 'dump_write',
          path: dumpRoute.relPath,
          mount: 'dump',
          url: dumpRoute.url,
          appendUrl: dumpRoute.appendUrl,
          writable: true,
          buffered: Boolean(bufferedMode),
          appendOnFirstFlush: Boolean(appendMode),
          hasFlushed: false,
          bytesWritten: 0,
          pendingChunks: [],
          pendingBytes: 0,
          writeQueue: Promise.resolve(),
        });
        this._dumpWriteStats.dumpHandlesOpened += 1;
        return handle;
      }

      if (isRpfVirtualPath(rawPath)) {
        let parsed;
        try {
          parsed = parseRpfVirtualPath(rawPath, {
            manifest: this.manifest,
            rpf9VfsModule: this._getRpf9VfsModule(),
          });
        } catch (err) {
          return mapErrorToErrno(err, -22);
        }
        if (this._handles.size >= this._maxOpenHandles) return -24; // EMFILE
        const existingArchive = this._mountedArchives.get(parsed.archivePath.toLowerCase());
        if (existingArchive && existingArchive.vfs) {
          return this._commitRpfHandle(rawPath, parsed, existingArchive);
        }
        return this._openHandleRpfAsync(rawPath, parsed);
      }

      const route = this._resolveRoute(rawPath);
      if (!route.ok) return -22; // EINVAL
      if (route.bcpackDisabled) return -2; // ENOENT

      const cleanPath = route.relPath;
      const cachePath = this._routeToCachePath(route);
      const skipManifest = isBcpackTablesPath(cleanPath) || route.bcpackBypassManifest === true;
      // User-supplied *.pg6bcpak tables under /data/ never require a data-manifest.json entry.
      const manifestLookup =
        route.mount === 'data' && !skipManifest
          ? this._findManifestEntry(cleanPath)
          : { known: null, entry: null };
      if (manifestLookup.known === false) return -2; // ENOENT
      if (this._handles.size >= this._maxOpenHandles) return -24; // EMFILE

      const useImmutableCache = this._shouldUseImmutableCache(route);
      const useWholeFileBuffer = this._shouldUseWholeFileBuffer(route);
      let resolvedSize =
        manifestLookup.entry && Number.isSafeInteger(manifestLookup.entry.size)
          ? manifestLookup.entry.size
          : null;
      let wholeFileBytes = null;
      let wholeFilePending = false;
      let alreadyProbed = false;
      let retainedWholeUrl = null;

      if (
        useWholeFileBuffer ||
        (this._pgimHandoffStore &&
          this._wholeFileBufferEnabled &&
          this._wholeFileMaxBytes > 0 &&
          !route.isRpf &&
          isWholeFileBufferedPath(cleanPath))
      ) {
        const existingWhole = this._activeWholeFiles.get(route.url);
        if (existingWhole) {
          const rec = this._retainWholeFile(route.url, existingWhole.bytes, existingWhole.size);
          wholeFileBytes = rec.bytes;
          resolvedSize = rec.size;
          alreadyProbed = true;
          retainedWholeUrl = route.url;
        } else if (this._pgimHandoffStore && isWholeFileBufferedPath(cleanPath)) {
          const handoff = this._pgimHandoffStore.consume(route.url);
          if (handoff) {
            const activeTotal = this._getActiveWholeFileBytes();
            if (
              handoff.size <= this._wholeFileMaxBytes &&
              activeTotal + handoff.size <= this._wholeFileTotalMaxBytes
            ) {
              const rec = this._retainWholeFile(route.url, handoff.bytes, handoff.size);
              wholeFileBytes = rec.bytes;
              resolvedSize = rec.size;
              alreadyProbed = true;
              retainedWholeUrl = route.url;
              if (this.immutableCache) this.immutableCache.setFileMetadata(route.url, handoff.size);
            }
          }
        }
        if (wholeFileBytes === null && useWholeFileBuffer) {
          if (probeOnOpen) {
            return this._openHandleDirectAsync(
              route, cleanPath, cachePath, manifestLookup, useImmutableCache, probeOnOpen,
              resolvedSize, wholeFileBytes, wholeFilePending, alreadyProbed, true,
            );
          }
          wholeFilePending = true;
        }
      }

      if (wholeFileBytes === null && !wholeFilePending) {
        if (useImmutableCache) {
          const immCache = this.ensureImmutableCache();
          if (manifestLookup.known === true) {
            immCache.setFileMetadata(route.url, resolvedSize);
          } else if (probeOnOpen && !alreadyProbed) {
            const existingMeta =
              typeof immCache._touchMeta === 'function'
                ? immCache._touchMeta(route.url)
                : immCache.getFileMetadata(route.url);
            if (existingMeta !== null && existingMeta !== undefined) {
              if (immCache._stats) immCache._stats.metaHits += 1;
              if (Number.isSafeInteger(existingMeta.size)) resolvedSize = existingMeta.size;
            } else {
              const neg =
                typeof immCache._getNegative === 'function' ? immCache._getNegative(route.url) : null;
              if (neg !== null) {
                if (immCache._stats) immCache._stats.negativeHits += 1;
                return typeof neg.errno === 'number' && neg.errno < 0 ? neg.errno : -2;
              }
              return this._openHandleDirectAsync(
                route, cleanPath, cachePath, manifestLookup, useImmutableCache, probeOnOpen,
                resolvedSize, wholeFileBytes, wholeFilePending, alreadyProbed, false,
              );
            }
          } else if (resolvedSize === null) {
            const cachedSize = immCache.getFileSize(route.url);
            if (Number.isSafeInteger(cachedSize)) resolvedSize = cachedSize;
          }
        } else {
          try {
            this.ensureRangeCache();
          } catch {
            if (retainedWholeUrl !== null) this._releaseWholeFile(retainedWholeUrl);
            return -19; // ENODEV
          }
          if (manifestLookup.known === null && probeOnOpen && !alreadyProbed) {
            return this._openHandleDirectAsync(
              route, cleanPath, cachePath, manifestLookup, useImmutableCache, probeOnOpen,
              resolvedSize, wholeFileBytes, wholeFilePending, alreadyProbed, false,
            );
          }
        }
      }

      return this._commitDirectHandle(
        route, cleanPath, cachePath, useImmutableCache, wholeFileBytes, wholeFilePending, resolvedSize, retainedWholeUrl,
      );
    }

    async openHandle(rawPath, options = {}) {
      const probeOnOpen = options.probeOnOpen !== false;
      const modeStr = typeof options.mode === 'string' ? options.mode.trim().toLowerCase() : '';
      const wantsWrite = Boolean(
        options.write ||
        options.create ||
        options.append ||
        modeStr === 'w' ||
        modeStr === 'wb' ||
        modeStr === 'a' ||
        modeStr === 'ab' ||
        modeStr === 'write' ||
        modeStr === 'create' ||
        modeStr === 'append' ||
        modeStr === 'w+' ||
        modeStr === 'r+' ||
        modeStr === 'a+',
      );
      const appendMode = Boolean(
        options.append ||
        modeStr === 'a' ||
        modeStr === 'ab' ||
        modeStr === 'a+' ||
        modeStr === 'append',
      );
      return this._openHandleFast(
        rawPath,
        probeOnOpen,
        wantsWrite,
        appendMode,
        Boolean(options.buffered),
      );
    }

    _getRangeCacheFileSize(cache, cacheKey) {
      if (!cache) {
        return null;
      }
      if (typeof cache.getFileSize === 'function') {
        const size = cache.getFileSize(cacheKey);
        if (Number.isSafeInteger(size) && size >= 0) {
          return size;
        }
      }
      if (cache._fileSizes && typeof cache._fileSizes.get === 'function') {
        let key = cacheKey;
        if (typeof cache._normalizePathOrUrl === 'function') {
          try {
            key = cache._normalizePathOrUrl(cacheKey);
          } catch {
            key = cacheKey;
          }
        }
        const size = cache._fileSizes.get(key);
        if (Number.isSafeInteger(size) && size >= 0) {
          return size;
        }
      }
      return null;
    }

    _isSchedulerContended() {
      const sched = this.scheduler;
      if (!sched) {
        return false;
      }
      if (typeof sched._inFlight !== 'number') {
        // Custom scheduler mock without internal queue inspection: preserve scheduled dispatch.
        return true;
      }
      if (sched._inFlight > 0) {
        return true;
      }
      if (Array.isArray(sched._queues)) {
        for (let i = 0; i < sched._queues.length; i += 1) {
          if (sched._queues[i] && sched._queues[i].length > 0) {
            return true;
          }
        }
      }
      return false;
    }

    _tryRangeCacheReadIntoSync(rangeCache, cacheKey, offset, reqLen, dst, dstOffset = 0) {
      if (!rangeCache) {
        return -1;
      }
      const hasSlice = typeof rangeCache.getCachedSlice === 'function';
      const hasRangeInto = typeof rangeCache.readCachedRangeInto === 'function';
      if (!hasSlice && !hasRangeInto) {
        return -1;
      }
      const chunkSize = rangeCache.chunkSize;
      const isSingleChunk =
        Number.isInteger(chunkSize) &&
        chunkSize > 0 &&
        Math.floor(offset / chunkSize) === Math.floor((offset + reqLen - 1) / chunkSize);

      if (hasSlice && (isSingleChunk || !hasRangeInto)) {
        const slice = rangeCache.getCachedSlice(cacheKey, offset, reqLen);
        if (slice instanceof Uint8Array) {
          const avail = dst.byteLength - dstOffset;
          const copyLen = Math.min(slice.byteLength, reqLen, avail);
          if (copyLen > 0) {
            if (copyLen <= 64) {
              for (let j = 0; j < copyLen; j += 1) {
                dst[dstOffset + j] = slice[j];
              }
            } else if (copyLen === slice.byteLength) {
              dst.set(slice, dstOffset);
            } else {
              dst.set(slice.subarray(0, copyLen), dstOffset);
            }
          }
          return copyLen;
        }
        // Single-chunk miss on real RangeCache: avoid redundant readCachedRangeInto Map lookup.
        if (isSingleChunk) {
          return -1;
        }
      }

      if (hasRangeInto) {
        const written =
          dstOffset === 0
            ? rangeCache.readCachedRangeInto(cacheKey, offset, reqLen, dst)
            : rangeCache.readCachedRangeInto(cacheKey, offset, reqLen, dst, {
                targetOffset: dstOffset,
              });
        return typeof written === 'number' && written >= 0 ? written : -1;
      }

      return -1;
    }

    _readHandleFast(handle, offset, reqLen) {
      const entry = this._handles.get(handle);
      if (!entry) {
        this._streamingStats.errorCount += 1;
        return null;
      }
      if (entry.kind === 'dump_write') {
        this._streamingStats.errorCount += 1;
        return null;
      }
      if (reqLen === 0) {
        this._recordReadSuccess(0, 0);
        return new Uint8Array(0);
      }
      const startMs = this._now();
      if (entry.wholeFileBytes !== null && entry.wholeFileBytes !== undefined) {
        this._wholeFileStats.hits += 1;
        const buf = entry.wholeFileBytes;
        const out =
          offset >= buf.byteLength
            ? new Uint8Array(0)
            : buf.subarray(offset, Math.min(buf.byteLength, offset + reqLen));
        this._wholeFileStats.bytesServedFromCache += out.byteLength;
        this._recordReadSuccess(out.byteLength, Math.max(0, this._now() - startMs));
        return out;
      }
      if (
        entry.kind === 'direct' &&
        entry.useImmutableCache &&
        !entry.wholeFilePending &&
        this.immutableCache
      ) {
        const syncBytes = this.immutableCache.tryReadSync(
          entry.url,
          offset,
          reqLen,
          SYNC_NO_COPY_OPTS,
        );
        if (syncBytes !== null) {
          if (entry.size === null) {
            const learnedSize = this.immutableCache.getFileSize(entry.url);
            if (Number.isSafeInteger(learnedSize)) {
              entry.size = learnedSize;
            }
          }
          this._recordReadSuccess(syncBytes.byteLength, Math.max(0, this._now() - startMs));
          return syncBytes;
        }
      }
      if (
        entry.kind === 'direct' &&
        !entry.useImmutableCache &&
        !entry.wholeFilePending &&
        this.rangeCache &&
        typeof this.rangeCache.getCachedSlice === 'function'
      ) {
        const cacheKey = entry.cachePath || entry.path;
        const slice = this.rangeCache.getCachedSlice(cacheKey, offset, reqLen);
        if (slice instanceof Uint8Array) {
          if (entry.size === null) {
            const learnedSize = this._getRangeCacheFileSize(this.rangeCache, cacheKey);
            if (Number.isSafeInteger(learnedSize)) {
              entry.size = learnedSize;
            }
          }
          this._streamingStats.rangeCacheSyncZeroCopyHits += 1;
          this._recordReadSuccess(slice.byteLength, Math.max(0, this._now() - startMs));
          return slice;
        }
      }
      return this.readHandle(handle, offset, reqLen);
    }

    async readHandle(handle, offset, reqLen) {
      const entry = this._handles.get(handle);
      if (!entry) {
        this._streamingStats.errorCount += 1;
        return null;
      }
      if (entry.kind === 'dump_write') {
        const err = createErrnoError(-9, 'Cannot read from write-only /pg6_dump/ handle');
        this._recordReadError(err);
        throw err;
      }
      if (reqLen === 0) {
        this._recordReadSuccess(0, 0);
        return new Uint8Array(0);
      }
      const startMs = this._now();
      let liveReadEpoch = -1;
      try {
        let bytes;
        if (entry.kind === 'rpf') {
          liveReadEpoch = this._beginLiveRead();
          bytes = await this._readFromMountedRpf(
            entry.mountRecord,
            entry.innerPath,
            offset,
            reqLen,
            IO_PRIORITY.CRITICAL,
          );
        } else {
          if (entry.wholeFilePending) {
            entry.wholeFilePending = false;
            liveReadEpoch = this._beginLiveRead();
            const wfRes = await this._fetchWholeFile(entry.url, entry.path, entry.size);
            if (!wfRes.ok) {
              throw createErrnoError(
                typeof wfRes.errno === 'number' && wfRes.errno < 0 ? wfRes.errno : -5,
                `Failed to fetch ${entry.url}`,
              );
            }
            if (wfRes.buffered) {
              const rec = this._tryRetainWholeFile(entry.url, wfRes.bytes, wfRes.size);
              if (rec) {
                entry.wholeFileBytes = rec.bytes;
                entry.size = rec.size;
              } else if (Number.isSafeInteger(wfRes.size)) {
                entry.size = wfRes.size;
              }
            } else if (Number.isSafeInteger(wfRes.size)) {
              entry.size = wfRes.size;
            }
          }
          if (entry.wholeFileBytes !== null && entry.wholeFileBytes !== undefined) {
            this._wholeFileStats.hits += 1;
            const buf = entry.wholeFileBytes;
            if (offset >= buf.byteLength) {
              bytes = new Uint8Array(0);
            } else {
              const end = Math.min(buf.byteLength, offset + reqLen);
              bytes = buf.slice(offset, end);
            }
            this._wholeFileStats.bytesServedFromCache += bytes.byteLength;
          } else if (entry.useImmutableCache) {
            if (liveReadEpoch === -1) {
              liveReadEpoch = this._beginLiveRead();
            }
            const immCache = this.ensureImmutableCache();
            bytes = await immCache.read(entry.url, offset, reqLen);
            if (entry.size === null) {
              const learnedSize = immCache.getFileSize(entry.url);
              if (Number.isSafeInteger(learnedSize)) {
                entry.size = learnedSize;
              }
            }
          } else {
            if (liveReadEpoch === -1) {
              liveReadEpoch = this._beginLiveRead();
            }
            bytes = await this._scheduledRead(
              entry.cachePath || entry.path,
              offset,
              reqLen,
              CRITICAL_PRIORITY_OPTS,
            );
          }
        }
        this._recordReadSuccess(bytes ? bytes.byteLength : 0, Math.max(0, this._now() - startMs));
        return bytes;
      } catch (err) {
        this._recordReadError(err);
        throw err;
      } finally {
        if (liveReadEpoch !== -1) {
          this._endLiveRead(liveReadEpoch);
        }
      }
    }

    openWriteHandle(rawPath, options = {}) {
      return this.openHandle(rawPath, Object.assign({}, options, { write: true }));
    }

    async _postDumpBytes(url, appendUrl, bytes, useAppend) {
      const fetchFn = this._getFetchImpl();
      if (typeof fetchFn !== 'function') {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-19, 'No fetch implementation available for dump write');
      }
      const targetUrl = useAppend ? appendUrl : url;
      const body =
        !isSharedArrayBufferBacking(bytes.buffer) &&
        bytes.byteOffset === 0 &&
        bytes.byteLength === bytes.buffer.byteLength
          ? bytes
          : (() => {
              const copy = new Uint8Array(bytes.byteLength);
              copy.set(bytes);
              return copy;
            })();
      let res;
      try {
        res = await fetchFn(targetUrl, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream',
          },
          body,
        });
      } catch (err) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(mapErrorToErrno(err, -5), `Dump POST failed: ${err && err.message ? err.message : err}`);
      }

      const status = res && typeof res.status === 'number' ? res.status : 0;
      if (!res || (!res.ok && (status < 200 || status >= 300))) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        const errno =
          status === 400
            ? -22
            : status === 403 || status === 405
              ? -13
              : status === 404
                ? -2
                : status === 413
                  ? -27
                  : -5;
        const err = createErrnoError(errno, `HTTP ${status || 500} posting dump chunk`);
        err.status = status || 500;
        throw err;
      }

      this._dumpWriteStats.dumpWritesCompleted += 1;
      this._dumpWriteStats.dumpBytesWritten += body.byteLength;
      return {
        ok: true,
        status: status || 200,
        bytesWritten: body.byteLength,
        append: Boolean(useAppend),
        url: targetUrl,
      };
    }

    async _flushDumpBytesChunked(entry, payload, forceAppend = false) {
      const chunkLimit = Math.max(1, this._dumpFlushChunkBytes || DEFAULT_DUMP_FLUSH_CHUNK_BYTES);
      if (payload.byteLength === 0) {
        const useAppend = Boolean(forceAppend || entry.hasFlushed || entry.appendOnFirstFlush);
        const res = await this._postDumpBytes(entry.url, entry.appendUrl, payload, useAppend);
        entry.hasFlushed = true;
        return {
          ok: true,
          bytesWritten: 0,
          totalBytesWritten: entry.bytesWritten,
          chunks: 1,
          append: useAppend,
          url: res.url,
          status: res.status,
        };
      }

      let offset = 0;
      let chunks = 0;
      let firstAppend = false;
      let lastUrl = entry.url;
      let lastStatus = 200;

      while (offset < payload.byteLength) {
        const end = Math.min(payload.byteLength, offset + chunkLimit);
        const slice = payload.subarray(offset, end);
        const useAppend = Boolean(
          forceAppend || chunks > 0 || entry.hasFlushed || entry.appendOnFirstFlush,
        );
        if (chunks === 0) {
          firstAppend = useAppend;
        }
        const res = await this._postDumpBytes(entry.url, entry.appendUrl, slice, useAppend);
        entry.hasFlushed = true;
        entry.bytesWritten += slice.byteLength;
        lastUrl = res.url;
        lastStatus = res.status;
        offset = end;
        chunks += 1;
      }

      return {
        ok: true,
        bytesWritten: payload.byteLength,
        totalBytesWritten: entry.bytesWritten,
        chunks,
        append: firstAppend,
        url: lastUrl,
        status: lastStatus,
      };
    }

    _drainPendingChunks(entry) {
      if (!entry.pendingChunks || entry.pendingChunks.length === 0) {
        entry.pendingBytes = 0;
        return new Uint8Array(0);
      }
      if (entry.pendingChunks.length === 1) {
        const single = entry.pendingChunks[0];
        entry.pendingChunks = [];
        entry.pendingBytes = 0;
        return single;
      }
      const combined = new Uint8Array(entry.pendingBytes);
      let cursor = 0;
      for (let i = 0; i < entry.pendingChunks.length; i += 1) {
        combined.set(entry.pendingChunks[i], cursor);
        cursor += entry.pendingChunks[i].byteLength;
      }
      entry.pendingChunks = [];
      entry.pendingBytes = 0;
      return combined;
    }

    _enqueueDumpOp(entry, fn) {
      const next = entry.writeQueue.then(fn, fn);
      entry.writeQueue = next.then(
        () => {},
        () => {},
      );
      return next;
    }

    async writeHandle(handle, data, options = {}) {
      const entry = this._handles.get(handle);
      if (!entry) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-9, `Invalid file handle: ${handle}`);
      }
      if (entry.kind !== 'dump_write' || !entry.writable) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-30, 'Read-only handle: writes are only permitted under /pg6_dump/');
      }
      if (!this.allowDumpWrites || !this.dumpEndpoint) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-30, 'dump writes are disabled (opt-in required)');
      }

      const payload = toUint8ArrayPayload(data);
      if (payload === null) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-22, 'Dump write data must be a Uint8Array, ArrayBuffer, typed array, or string');
      }

      const shouldBuffer =
        options.flush === false || (entry.buffered && options.flush !== true);
      const forceAppend = Boolean(options.append);

      return this._enqueueDumpOp(entry, async () => {
        if (shouldBuffer) {
          if (payload.byteLength > 0) {
            entry.pendingChunks.push(payload);
            entry.pendingBytes += payload.byteLength;
          }
          if (
            entry.pendingBytes >= this._dumpFlushChunkBytes ||
            entry.pendingBytes >= this._dumpMaxBufferBytes
          ) {
            const drained = this._drainPendingChunks(entry);
            const flushed = await this._flushDumpBytesChunked(entry, drained, forceAppend);
            this._dumpWriteStats.dumpFlushesCompleted += 1;
            return Object.assign({ buffered: false, autoFlushed: true }, flushed);
          }
          return {
            ok: true,
            buffered: true,
            bytesQueued: payload.byteLength,
            pendingBytes: entry.pendingBytes,
            bytesWritten: 0,
            totalBytesWritten: entry.bytesWritten,
          };
        }

        let toSend = payload;
        if (entry.pendingBytes > 0) {
          const prior = this._drainPendingChunks(entry);
          toSend = new Uint8Array(prior.byteLength + payload.byteLength);
          toSend.set(prior, 0);
          toSend.set(payload, prior.byteLength);
        }
        return this._flushDumpBytesChunked(entry, toSend, forceAppend);
      });
    }

    async flushHandle(handle) {
      const entry = this._handles.get(handle);
      if (!entry) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-9, `Invalid file handle: ${handle}`);
      }
      if (entry.kind !== 'dump_write' || !entry.writable) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-30, 'Read-only handle: flush is only permitted on /pg6_dump/ handles');
      }
      return this._enqueueDumpOp(entry, async () => {
        if (entry.pendingBytes === 0 && entry.pendingChunks.length === 0) {
          return {
            ok: true,
            bytesWritten: 0,
            totalBytesWritten: entry.bytesWritten,
            chunks: 0,
          };
        }
        const drained = this._drainPendingChunks(entry);
        const flushed = await this._flushDumpBytesChunked(entry, drained, false);
        this._dumpWriteStats.dumpFlushesCompleted += 1;
        return flushed;
      });
    }

    async closeDumpHandle(handle) {
      const entry = this._handles.get(handle);
      if (!entry) {
        return false;
      }
      if (entry.kind !== 'dump_write') {
        return this.closeHandle(handle);
      }
      try {
        await this.flushHandle(handle);
      } finally {
        this._handles.delete(handle);
      }
      return true;
    }

    async writeDump(rawPath, data, options = {}) {
      const dumpRoute = resolveDumpWriteRoute(rawPath, {
        allowDumpWrites: this.allowDumpWrites,
        dumpEndpoint: this.dumpEndpoint,
      });
      if (!dumpRoute.ok) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(dumpRoute.errno, dumpRoute.error);
      }
      const payload = toUint8ArrayPayload(data);
      if (payload === null) {
        this._dumpWriteStats.dumpWriteErrors += 1;
        throw createErrnoError(-22, 'Dump write data must be a Uint8Array, ArrayBuffer, typed array, or string');
      }
      const tempEntry = {
        url: dumpRoute.url,
        appendUrl: dumpRoute.appendUrl,
        appendOnFirstFlush: Boolean(options.append),
        hasFlushed: false,
        bytesWritten: 0,
      };
      const res = await this._flushDumpBytesChunked(tempEntry, payload, Boolean(options.append));
      return Object.assign({ relPath: dumpRoute.relPath }, res);
    }

    closeHandle(handle) {
      const entry = this._handles.get(handle);
      if (!entry) {
        return false;
      }
      if (entry.kind === 'dump_write' && entry.pendingBytes > 0) {
        const drained = this._drainPendingChunks(entry);
        this._handles.delete(handle);
        this._enqueueDumpOp(entry, () => this._flushDumpBytesChunked(entry, drained, false)).catch(
          () => {},
        );
        return true;
      }
      this._handles.delete(handle);
      if (entry.wholeFileBytes !== null && entry.wholeFileBytes !== undefined) {
        entry.wholeFileBytes = null;
        if (entry.url) {
          this._releaseWholeFile(entry.url);
        }
      }
      return true;
    }

    getHandleInfo(handle) {
      const entry = this._handles.get(handle);
      if (!entry) return null;
      if (entry.kind === 'rpf') {
        return {
          kind: 'rpf',
          archivePath: entry.archivePath,
          innerPath: entry.innerPath,
          size: entry.size,
        };
      }
      if (entry.kind === 'dump_write') {
        return {
          kind: 'dump_write',
          path: entry.path,
          mount: 'dump',
          url: entry.url,
          writable: true,
          bytesWritten: entry.bytesWritten,
          pendingBytes: entry.pendingBytes,
          hasFlushed: entry.hasFlushed,
        };
      }
      return {
        kind: 'direct',
        path: entry.path,
        mount: entry.mount || 'data',
        url: entry.url || null,
        size: entry.size,
        wholeFileBuffered: Boolean(entry.wholeFileBytes),
      };
    }

    _clearHandlesAndWholeFiles() {
      for (const entry of this._handles.values()) {
        if (entry && entry.wholeFileBytes) {
          entry.wholeFileBytes = null;
        }
      }
      this._handles.clear();
      this._activeWholeFiles.clear();
      this._inFlightWholeFiles.clear();
      this._inFlightStats.clear();
      if (this._pgimHandoffStore) {
        this._pgimHandoffStore.clear();
      }
    }

    _resetTelemetryCounters() {
      this._wholeFileStats = {
        pgimFullFetches: 0,
        wholeFileFetches: 0,
        hits: 0,
        fallbacks: 0,
        releases: 0,
        bytesFetched: 0,
        bytesServedFromCache: 0,
      };
      this._dumpWriteStats = {
        dumpWritesCompleted: 0,
        dumpBytesWritten: 0,
        dumpWriteErrors: 0,
        dumpHandlesOpened: 0,
        dumpFlushesCompleted: 0,
      };
      this._streamingStats = emptyStreamingStats();
      this._countedErrors = new WeakSet();
      this._rpfMountErrors = 0;
      if (this._pgimHandoffStore) {
        this._pgimHandoffStore.resetStats();
      }
    }

    async detachMailbox() {
      this._mailboxAttachGen += 1;
      this._lifecycleEpoch += 1;
      if (this._mailboxHost) {
        const prev = this._mailboxHost;
        this._mailboxHost = null;
        this._mailboxLanes = 0;
        if (typeof prev.destroy === 'function') {
          await prev.destroy();
        } else if (typeof prev.stop === 'function') {
          await prev.stop();
        }
      } else {
        this._mailboxLanes = 0;
      }
      this._clearHandlesAndWholeFiles();
      this._resetLiveReads();
    }

    _clearTransientState() {
      this._clearHandlesAndWholeFiles();
      this._statCache.clear();
      this._negativeStatCache.clear();
      this._mountedArchives.clear();
      this._inFlightMounts.clear();
      this._manifestIndexRef = null;
      this._manifestIndexLen = -1;
      this._manifestIndexExact = null;
      this._manifestIndexLower = null;
    }

    reset() {
      this._destroyed = false;
      this._lifecycleEpoch += 1;
      this.cancelPrefetch({ abortInFlight: true });
      this._prefetchPromise = null;
      this._prefetchAbortController = null;
      this._clearTransientState();
      this._nextHandle = 1;
      this._resetLiveReads();
      this._resetTelemetryCounters();

      for (const sub of [this.immutableCache, this.rangeCache, this.scheduler]) {
        if (!sub) continue;
        if (typeof sub.reset === 'function') sub.reset();
        else if (typeof sub.clear === 'function') sub.clear();
      }
      if (this.immutableCache) this._bindOpfsReadPriority(this.immutableCache);
      if (this.rpfMountTable) {
        if (typeof this.rpfMountTable.clear === 'function') {
          this.rpfMountTable.clear();
        } else if (this._ownsRpfMountTable) {
          const rpfMod = this._getRpf9VfsModule();
          this.rpfMountTable =
            rpfMod && typeof rpfMod.RpfVfsMountTable === 'function' ? new rpfMod.RpfVfsMountTable() : null;
        }
      }
      if (this._mailboxHost && typeof this._mailboxHost.resetStats === 'function') {
        this._mailboxHost.resetStats();
      }
    }

    async destroy() {
      this._destroyed = true;
      this._lifecycleEpoch += 1;
      this._mailboxAttachGen += 1;
      this.cancelPrefetch({ abortInFlight: true });
      this._prefetchPromise = null;
      this._prefetchAbortController = null;
      await this.detachMailbox();
      this._clearTransientState();
      this.manifest = null;

      if (this.immutableCache) {
        this._unbindOpfsReadPriority(this.immutableCache);
        if (this._ownsImmutableCache && typeof this.immutableCache.destroy === 'function') {
          this.immutableCache.destroy();
        }
        this.immutableCache = null;
      }
      if (this.rangeCache) {
        if (!this._customRangeCacheProvided && typeof this.rangeCache.destroy === 'function') {
          this.rangeCache.destroy();
        }
        this.rangeCache = null;
      }
      if (this.scheduler) {
        if (this._ownsScheduler && typeof this.scheduler.destroy === 'function') {
          this.scheduler.destroy();
        }
        this.scheduler = null;
      }
      if (this.rpfMountTable && typeof this.rpfMountTable.clear === 'function') {
        this.rpfMountTable.clear();
      }
      this.rpfMountTable = null;
      this._resetLiveReads();
      this._resetTelemetryCounters();
    }

    _createMailboxHostBinding(mailboxMod, options = {}) {
      const probeOnOpen = options.probeOnOpen !== false;
      const BaseHost = mailboxMod.HttpfsMailboxHost;
      const HttpfsStatus = mailboxMod.HttpfsStatus;
      const controller = this;

      class IoWorkerMailboxHost extends BaseHost {
        constructor(sab, opts) {
          super(sab, opts);
          this._hostDestroyed = false;
          this._ioLiveReadEpoch = -1;
          this._ioReadEntry = null;
          this._ioReadStartMs = 0;
          this._ioReadReqLen = 0;
          this._ioReadImmCache = null;
          this._ioReadRangeCache = null;
          this._ioReadCacheKey = null;
          this._ioOpenPath = null;
          this._ioWriteLen = 0;

          this._onOpenAsyncDone = (handle) => this._finishAsyncOpen(handle);
          this._onOpenAsyncErr = (err) => this._finishAsyncOpenErr(err);
          this._onStatAsyncDone = (res) => {
            if (this._isShutdownOrDestroyed()) this._finalizeTiming();
            else this._finishStatResult(res);
          };
          this._onStatAsyncErr = (err) => {
            if (this._isShutdownOrDestroyed()) this._finalizeTiming();
            else this.completeResponse(mapErrorToErrno(err, -2), HttpfsStatus.Error);
          };
          this._onImmReadOk = (written) => this._finishAsyncReadOk(written, false);
          this._onImmReadErr = (err) => this._finishAsyncReadErr(err);
          this._onRangeReadOk = (written) => this._finishAsyncReadOk(written, true);
          this._onRangeReadErr = (err) => this._finishAsyncReadErr(err);
          this._onWriteOk = (res) => this._finishAsyncWriteOk(res);
          this._onWriteErr = (err) => this._finishAsyncWriteErr(err);
        }

        _isShutdownOrDestroyed() {
          return this._hostDestroyed || Atomics.load(this._statusView, 0) === HttpfsStatus.Shutdown;
        }

        _releaseLiveRead() {
          const epoch = this._ioLiveReadEpoch;
          if (epoch !== -1) {
            this._ioLiveReadEpoch = -1;
            controller._endLiveRead(epoch);
          }
        }

        _finishAsyncOpen(handle) {
          const openPath = this._ioOpenPath;
          this._ioOpenPath = null;
          if (this._isShutdownOrDestroyed()) {
            if (typeof handle === 'number' && Number.isInteger(handle) && handle >= 0) {
              controller.closeHandle(handle);
            }
            this._finalizeTiming();
            return;
          }
          this._finishOpenResult(handle, openPath);
        }

        _finishAsyncOpenErr(err) {
          this._ioOpenPath = null;
          if (this._isShutdownOrDestroyed()) this._finalizeTiming();
          else this.completeResponse(mapErrorToErrno(err, -2), HttpfsStatus.Error);
        }

        _finishAsyncReadOk(written, isRange) {
          const entry = this._ioReadEntry;
          const immCache = this._ioReadImmCache;
          const rangeCache = this._ioReadRangeCache;
          const cacheKey = this._ioReadCacheKey;
          const startMs = this._ioReadStartMs;
          const reqLen = this._ioReadReqLen;
          this._ioReadEntry = null;
          this._ioReadImmCache = null;
          this._ioReadRangeCache = null;
          this._ioReadCacheKey = null;
          this._ioReadReqLen = 0;
          try {
            if (this._isShutdownOrDestroyed()) {
              this._finalizeTiming();
              return;
            }
            if (typeof written === 'number' && Number.isFinite(written) && written < 0) {
              this.completeResponse(Math.trunc(written), HttpfsStatus.Error);
              return;
            }
            const n =
              typeof written === 'number' && Number.isFinite(written) && written >= 0
                ? Math.min(Math.trunc(written), reqLen)
                : 0;
            if (entry && entry.size === null) {
              const learnedSize = isRange
                ? rangeCache && controller._getRangeCacheFileSize(rangeCache, cacheKey)
                : immCache && immCache.getFileSize(entry.url);
              if (Number.isSafeInteger(learnedSize)) entry.size = learnedSize;
            }
            if (isRange) controller._streamingStats.rangeCacheReadIntoHits += 1;
            controller._recordReadSuccess(n, Math.max(0, controller._now() - startMs));
            this.completeResponse(n, HttpfsStatus.ResponseReady);
          } finally {
            this._releaseLiveRead();
          }
        }

        _finishAsyncReadErr(err) {
          this._ioReadEntry = null;
          this._ioReadImmCache = null;
          this._ioReadRangeCache = null;
          this._ioReadCacheKey = null;
          this._ioReadReqLen = 0;
          try {
            controller._recordReadError(err);
            if (this._isShutdownOrDestroyed()) {
              this._finalizeTiming();
              return;
            }
            this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
          } finally {
            this._releaseLiveRead();
          }
        }

        _finishAsyncWriteOk(res) {
          const writeLen = this._ioWriteLen;
          this._ioWriteLen = 0;
          if (this._isShutdownOrDestroyed()) {
            this._finalizeTiming();
            return true;
          }
          const written = res && typeof res.bytesWritten === 'number' ? res.bytesWritten : writeLen;
          this.completeResponse(written, HttpfsStatus.ResponseReady);
          return true;
        }

        _finishAsyncWriteErr(err) {
          this._ioWriteLen = 0;
          if (this._isShutdownOrDestroyed()) {
            this._finalizeTiming();
            return true;
          }
          this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
          return true;
        }

        _failSyncWrite(errno) {
          controller._dumpWriteStats.dumpWriteErrors += 1;
          this.completeResponse(errno, HttpfsStatus.Error);
          this._stats.syncFastPathHits += 1;
          if (typeof this._slotSyncFastPathHits === 'number') this._slotSyncFastPathHits += 1;
          return true;
        }

        completeResponse(result, status) {
          if (this._isShutdownOrDestroyed()) {
            this._finalizeTiming();
            return;
          }
          return super.completeResponse(result, status);
        }

        stop() {
          this._hostDestroyed = true;
          this._releaseLiveRead();
          const hadInFlight = Boolean(this._inFlight);
          const stopPromise = super.stop();
          if (hadInFlight && stopPromise && typeof stopPromise.catch === 'function') {
            stopPromise.catch(() => {});
            return Promise.resolve();
          }
          return stopPromise;
        }

        destroy() {
          this._hostDestroyed = true;
          this._releaseLiveRead();
          this._ioReadEntry = null;
          this._ioReadImmCache = null;
          this._ioReadRangeCache = null;
          this._ioReadCacheKey = null;
          this._ioReadReqLen = 0;
          this._ioOpenPath = null;
          this._ioWriteLen = 0;
          return super.destroy();
        }

        _decodeSabPath(pathLen) {
          if (pathLen <= 0) {
            return '';
          }
          const payload = this._payloadView;
          // Pure-ASCII fast path: zero scratch copy, zero subarray(), zero TextDecoder overhead.
          let allAscii = true;
          for (let i = 0; i < pathLen; i += 1) {
            if (payload[i] >= 0x80) {
              allAscii = false;
              break;
            }
          }
          if (allAscii) {
            let out = '';
            let i = 0;
            const limit8 = pathLen - 7;
            for (; i < limit8; i += 8) {
              out += String.fromCharCode(
                payload[i],
                payload[i + 1],
                payload[i + 2],
                payload[i + 3],
                payload[i + 4],
                payload[i + 5],
                payload[i + 6],
                payload[i + 7],
              );
            }
            for (; i < pathLen; i += 1) {
              out += String.fromCharCode(payload[i]);
            }
            return out;
          }

          let scratch = this._pathDecodeScratch;
          if (!scratch || scratch.byteLength < pathLen) {
            scratch = new Uint8Array(Math.max(256, pathLen));
            this._pathDecodeScratch = scratch;
          }
          if (pathLen <= 64) {
            for (let i = 0; i < pathLen; i += 1) {
              scratch[i] = payload[i];
            }
          } else {
            scratch.set(payload.subarray(0, pathLen), 0);
          }
          return utf8Decoder.decode(
            pathLen === scratch.byteLength ? scratch : scratch.subarray(0, pathLen),
          );
        }

        _handleOpenValidated(pathLen) {
          const rawPath = this._decodeSabPath(pathLen);
          const openFlagsLo = this._headerView.getUint32(mailboxMod.HttpfsOffsets.OFFSET, true);
          const writeFlag = (openFlagsLo & 1) !== 0;
          const appendFlag = (openFlagsLo & 2) !== 0;

          const pending = controller._openHandleFast(
            rawPath,
            probeOnOpen,
            writeFlag,
            appendFlag,
            false,
          );
          if (pending && typeof pending.then === 'function') {
            this._ioOpenPath = rawPath;
            return pending.then(this._onOpenAsyncDone, this._onOpenAsyncErr);
          }
          this._finishOpenResult(pending, rawPath);
        }

        _handleStatValidated(pathLen) {
          const rawPath = this._decodeSabPath(pathLen);

          const pending = controller.statHandle(rawPath);
          if (pending && typeof pending.then === 'function') {
            return pending.then(this._onStatAsyncDone, this._onStatAsyncErr);
          }
          this._finishStatResult(pending);
        }

        _handleReadValidated(handle, offset, reqLen) {
          // If host-side read-ahead was explicitly opted in, preserve base class path verbatim.
          if (this._shared && this._shared.readAhead && this._shared.readAhead.enabled) {
            return super._handleReadValidated(handle, offset, reqLen);
          }
          const entry = controller._handles.get(handle);
          if (!entry || entry.kind === 'dump_write') {
            controller._streamingStats.errorCount += 1;
            this.completeResponse(-9, HttpfsStatus.Error);
            return;
          }
          if (typeof this._getOrCreateHandleRecord === 'function') {
            const rec = this._getOrCreateHandleRecord(handle, false);
            if (rec) {
              rec.reads += 1;
              rec.lastOffset = offset;
            }
          }
          if (reqLen === 0) {
            controller._recordReadSuccess(0, 0);
            this.completeResponse(0, HttpfsStatus.ResponseReady);
            return;
          }

          const startMs = controller._now();

          // Direct zero-copy write into SAB payload view for whole-file buffered assets (.pgim / manifests).
          if (entry.wholeFileBytes !== null && entry.wholeFileBytes !== undefined) {
            controller._wholeFileStats.hits += 1;
            const buf = entry.wholeFileBytes;
            let copied = 0;
            if (offset < buf.byteLength) {
              const end = Math.min(buf.byteLength, offset + reqLen);
              copied = end - offset;
              if (copied > 0) {
                if (offset === 0 && end === buf.byteLength) {
                  this._payloadView.set(buf, 0);
                } else if (copied <= 64) {
                  for (let j = 0; j < copied; j += 1) {
                    this._payloadView[j] = buf[offset + j];
                  }
                } else {
                  this._payloadView.set(buf.subarray(offset, end), 0);
                }
              }
            }
            controller._wholeFileStats.bytesServedFromCache += copied;
            controller._recordReadSuccess(copied, Math.max(0, controller._now() - startMs));
            this.completeResponse(copied, HttpfsStatus.ResponseReady);
            return;
          }

          // Direct zero-copy write into SAB payload view for ImmutableHttpfsCache handles (zero slice/Uint8Array allocs).
          if (entry.kind === 'direct' && entry.useImmutableCache && !entry.wholeFilePending) {
            const immCache = controller.immutableCache;
            if (immCache && typeof immCache.tryReadIntoSync === 'function') {
              let syncWritten;
              try {
                syncWritten = immCache.tryReadIntoSync(
                  entry.url,
                  offset,
                  reqLen,
                  this._payloadView,
                  0,
                );
              } catch (err) {
                controller._recordReadError(err);
                this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
                return;
              }
              if (syncWritten >= 0) {
                if (entry.size === null) {
                  const learnedSize = immCache.getFileSize(entry.url);
                  if (Number.isSafeInteger(learnedSize)) {
                    entry.size = learnedSize;
                  }
                }
                controller._recordReadSuccess(syncWritten, Math.max(0, controller._now() - startMs));
                this.completeResponse(syncWritten, HttpfsStatus.ResponseReady);
                return;
              }
            }

            const ensuredImm = controller.ensureImmutableCache();
            if (ensuredImm && typeof ensuredImm.readInto === 'function') {
              this._ioLiveReadEpoch = controller._beginLiveRead();
              let immReadResult;
              try {
                immReadResult = ensuredImm.readInto(entry.url, offset, reqLen, this._payloadView, 0);
              } catch (err) {
                controller._recordReadError(err);
                this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
                this._releaseLiveRead();
                return;
              }
              this._ioReadEntry = entry;
              this._ioReadStartMs = startMs;
              this._ioReadReqLen = reqLen;
              this._ioReadImmCache = ensuredImm;
              if (immReadResult && typeof immReadResult.then === 'function') {
                return immReadResult.then(this._onImmReadOk, this._onImmReadErr);
              }
              this._onImmReadOk(immReadResult);
              return;
            }
          }

          // Direct zero-copy write into SAB payload view for RangeCache-backed handles
          // (sync L1 getCachedSlice / readCachedRangeInto, and direct async readInto on miss).
          if (entry.kind === 'direct' && !entry.useImmutableCache && !entry.wholeFilePending) {
            const cacheKey = entry.cachePath || entry.path;
            const rangeCache = controller.rangeCache;
            if (rangeCache) {
              let syncWritten;
              try {
                syncWritten = controller._tryRangeCacheReadIntoSync(
                  rangeCache,
                  cacheKey,
                  offset,
                  reqLen,
                  this._payloadView,
                  0,
                );
              } catch (err) {
                controller._recordReadError(err);
                this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
                return;
              }
              if (syncWritten >= 0) {
                if (entry.size === null) {
                  const learnedSize = controller._getRangeCacheFileSize(rangeCache, cacheKey);
                  if (Number.isSafeInteger(learnedSize)) {
                    entry.size = learnedSize;
                  }
                }
                controller._streamingStats.rangeCacheSyncZeroCopyHits += 1;
                controller._recordReadSuccess(syncWritten, Math.max(0, controller._now() - startMs));
                this.completeResponse(syncWritten, HttpfsStatus.ResponseReady);
                return;
              }
            }

            const contended = controller._isSchedulerContended();
            if (!contended || (controller.scheduler && typeof controller.scheduler.scheduleReadInto === 'function')) {
              let ensuredCache = rangeCache;
              if (!ensuredCache) {
                try {
                  ensuredCache = controller.ensureRangeCache();
                } catch (err) {
                  controller._recordReadError(err);
                  this.completeResponse(mapErrorToErrno(err, -19), HttpfsStatus.Error);
                  return;
                }
              }
              if (ensuredCache && typeof ensuredCache.readInto === 'function') {
                this._ioLiveReadEpoch = controller._beginLiveRead();
                let readIntoResult;
                try {
                  readIntoResult = contended
                    ? controller.scheduler.scheduleReadInto(
                        cacheKey,
                        offset,
                        reqLen,
                        this._payloadView,
                        0,
                        CRITICAL_PRIORITY_OPTS,
                      )
                    : ensuredCache.readInto(cacheKey, offset, reqLen, this._payloadView, 0);
                } catch (err) {
                  controller._recordReadError(err);
                  this.completeResponse(mapErrorToErrno(err, -5), HttpfsStatus.Error);
                  this._releaseLiveRead();
                  return;
                }
                this._ioReadEntry = entry;
                this._ioReadStartMs = startMs;
                this._ioReadReqLen = reqLen;
                this._ioReadRangeCache = ensuredCache;
                this._ioReadCacheKey = cacheKey;
                if (readIntoResult && typeof readIntoResult.then === 'function') {
                  return readIntoResult.then(this._onRangeReadOk, this._onRangeReadErr);
                }
                this._onRangeReadOk(readIntoResult);
                return;
              }
            }
          }

          return super._handleReadValidated(handle, offset, reqLen);
        }

        _dispatchOnce() {
          if (this._inFlight) {
            return false;
          }
          const status = Atomics.load(this._statusView, 0);
          if (status !== HttpfsStatus.RequestReady) {
            return false;
          }
          const op = this._headerView.getUint32(mailboxMod.HttpfsOffsets.OP, true);
          if (op === HTTPFS_OP_WRITE) {
            this._inFlight = true;
            this._slotActive = true;
            this._stats.requests += 1;
            if (typeof this._slotRequests === 'number') {
              this._slotRequests += 1;
            }
            this._stats.activePendingSlots += 1;
            if (this._stats.activePendingSlots > this._stats.peakPendingSlots) {
              this._stats.peakPendingSlots = this._stats.activePendingSlots;
            }
            this._stats.activeLanes += 1;
            if (this._stats.activeLanes > this._stats.peakActiveLanes) {
              this._stats.peakActiveLanes = this._stats.activeLanes;
            }
            this._reqStartMs = this._now();
            this._reqHandleRec = null;
            this._hasPendingFinalize = true;

            const handle = this._headerView.getInt32(mailboxMod.HttpfsOffsets.HANDLE, true);
            const offsetLo = this._headerView.getUint32(mailboxMod.HttpfsOffsets.OFFSET, true);
            const lengthLo = this._headerView.getUint32(mailboxMod.HttpfsOffsets.LENGTH, true);
            const lengthHi = this._headerView.getUint32(mailboxMod.HttpfsOffsets.LENGTH + 4, true);
            const cap = this.payloadCapacity;
            if (lengthHi !== 0 || lengthLo > cap) return this._failSyncWrite(-22);
            const entry = controller._handles.get(handle);
            if (!entry) return this._failSyncWrite(-9);
            if (
              entry.kind !== 'dump_write' ||
              !entry.writable ||
              !controller.allowDumpWrites ||
              !controller.dumpEndpoint
            ) {
              return this._failSyncWrite(-30);
            }
            const writeLen = lengthLo;
            const copy = new Uint8Array(writeLen);
            if (writeLen > 0) {
              copy.set(
                writeLen === this._payloadView.byteLength
                  ? this._payloadView
                  : this._payloadView.subarray(0, writeLen),
              );
            }
            const appendFlag = (offsetLo & 2) !== 0;
            this._stats.asyncPathHits += 1;
            if (typeof this._slotAsyncPathHits === 'number') {
              this._slotAsyncPathHits += 1;
            }
            this._ioWriteLen = writeLen;
            const tracked = controller
              .writeHandle(handle, copy, appendFlag ? WRITE_APPEND_OPTS : WRITE_NO_APPEND_OPTS)
              .then(this._onWriteOk, this._onWriteErr);
            this._inFlightPromise = tracked;
            return tracked;
          }
          return super._dispatchOnce();
        }
      }

      const hostOptions = {
        getRangeCache: () => this.ensureRangeCache(),
        getManifest: () => this.manifest,
        probeOnOpen,
        forcePoll: options.forcePoll,
        fallbackPollMs: options.fallbackPollMs,
        open: (relPath) => this._openHandleFast(relPath, probeOnOpen, false, false, false),
        read: (handle, offset, reqLen) => this._readHandleFast(handle, offset, reqLen),
        close: (handle) => {
          const entry = this._handles.get(handle);
          if (entry && entry.kind === 'dump_write') {
            return this.closeDumpHandle(handle);
          }
          return this.closeHandle(handle);
        },
        stat: (relPath) => this.statHandle(relPath),
      };
      if (options.readAhead !== undefined) {
        hostOptions.readAhead = options.readAhead;
      } else if (options.enableReadAhead !== undefined) {
        hostOptions.enableReadAhead = options.enableReadAhead;
      } else {
        // IoWorkerController performs slab/range caching and coalescing directly; disable
        // redundant host-side read-ahead amplification unless explicitly opted in.
        hostOptions.readAhead = false;
      }

      return { IoWorkerMailboxHost, hostOptions };
    }

    async attachMailboxPool(sabs, options = {}) {
      if (!Array.isArray(sabs) || sabs.length < 1) {
        throw new RangeError('attachMailboxPool requires a non-empty array of SharedArrayBuffers');
      }
      const mailboxMod = this._getHttpfsMailboxModule();
      if (
        !mailboxMod ||
        typeof mailboxMod.HttpfsMailboxHost !== 'function' ||
        typeof mailboxMod.HttpfsMailboxPoolHost !== 'function'
      ) {
        throw new Error('PlayGta6HttpfsMailbox.HttpfsMailboxPoolHost unavailable in io_worker');
      }
      await this.detachMailbox();
      const attachGen = this._mailboxAttachGen;
      if (this._destroyed) {
        return null;
      }

      const { IoWorkerMailboxHost, hostOptions } = this._createMailboxHostBinding(
        mailboxMod,
        options,
      );
      const PoolHost = mailboxMod.HttpfsMailboxPoolHost;

      class IoWorkerMailboxPoolHost extends PoolHost {
        constructor(slotBuffers, poolOptions) {
          super(slotBuffers, Object.assign({}, poolOptions, { _slotHostCtor: IoWorkerMailboxHost }));
          // Fallback for custom PoolHost mocks that ignore `_slotHostCtor`.
          if (!Array.isArray(this._slots) || !(this._slots[0] instanceof IoWorkerMailboxHost)) {
            this._slots = slotBuffers.map(
              (slotSab, idx) =>
                new IoWorkerMailboxHost(
                  slotSab,
                  Object.assign({}, poolOptions, {
                    _sharedState: this._shared,
                    _laneIndex: idx,
                    _pool: this,
                  }),
                ),
            );
          }
        }
      }

      if (this._destroyed || this._mailboxAttachGen !== attachGen) {
        return null;
      }

      this._mailboxHost = new IoWorkerMailboxPoolHost(sabs, hostOptions);
      this._mailboxLanes = sabs.length;

      // Scale default scheduler concurrency to match an attached multi-lane pool (e.g. 8 lanes)
      // unless caller explicitly configured `maxConcurrency` or a `perfProfile`.
      if (!this._explicitMaxConcurrency && !this._perfProfile && sabs.length > 6) {
        const targetConcurrency = Math.min(sabs.length, 16);
        if (
          this._schedulerOptions.maxConcurrency === undefined ||
          this._schedulerOptions.maxConcurrency < targetConcurrency
        ) {
          this._schedulerOptions.maxConcurrency = targetConcurrency;
        }
        if (
          this.scheduler &&
          typeof this.scheduler.maxConcurrency === 'number' &&
          this.scheduler.maxConcurrency < targetConcurrency
        ) {
          this.scheduler.maxConcurrency = targetConcurrency;
        }
      }

      this._mailboxHost.start().catch((err) => {
        if (this.postMessage) {
          this.postMessage({ error: `httpfs_mailbox: ${err}` });
        }
      });

      return this._mailboxHost;
    }

    async attachMailbox(sabOrSabs, options = {}) {
      if (Array.isArray(sabOrSabs)) {
        if (sabOrSabs.length === 0) {
          throw new RangeError('attachMailbox requires at least one SharedArrayBuffer');
        }
        if (sabOrSabs.length > 1) {
          return this.attachMailboxPool(sabOrSabs, options);
        }
        sabOrSabs = sabOrSabs[0];
      }

      const mailboxMod = this._getHttpfsMailboxModule();
      if (!mailboxMod || typeof mailboxMod.HttpfsMailboxHost !== 'function') {
        throw new Error('PlayGta6HttpfsMailbox unavailable in io_worker');
      }
      await this.detachMailbox();
      const attachGen = this._mailboxAttachGen;
      if (this._destroyed) {
        return null;
      }

      const { IoWorkerMailboxHost, hostOptions } = this._createMailboxHostBinding(
        mailboxMod,
        options,
      );

      if (this._destroyed || this._mailboxAttachGen !== attachGen) {
        return null;
      }

      this._mailboxHost = new IoWorkerMailboxHost(sabOrSabs, hostOptions);
      this._mailboxLanes = 1;

      this._mailboxHost.start().catch((err) => {
        if (this.postMessage) {
          this.postMessage({ error: `httpfs_mailbox: ${err}` });
        }
      });

      return this._mailboxHost;
    }

    getStats() {
      const cacheStats = this.rangeCache ? this.rangeCache.getStats() : emptyRangeCacheStats();
      const immutableCacheStats = this.immutableCache
        ? this.immutableCache.getStats()
        : emptyImmutableCacheStats({
            chunkSize: this._immutableCacheOptions.chunkSize,
            maxBytes: this._immutableCacheOptions.maxBytes,
            slabSize: this._immutableCacheOptions.slabSize,
            slabMaxBytes: this._immutableCacheOptions.slabMaxBytes,
            slabCacheEnabled: this._immutableCacheOptions.slabCacheEnabled,
            slabProfile: this._immutableCacheOptions.slabProfile,
            prefetchAheadSlabs: this._immutableCacheOptions.prefetchAheadSlabs,
            maxConcurrentSlabFetches: this._immutableCacheOptions.maxConcurrentSlabFetches,
            sequentialThresholdReads: this._immutableCacheOptions.sequentialThresholdReads,
          });
      const mailboxStats =
        this._mailboxHost && typeof this._mailboxHost.getStats === 'function'
          ? this._mailboxHost.getStats()
          : emptyMailboxStats();
      let openDumpHandles = 0;
      let dumpBufferedBytes = 0;
      for (const entry of this._handles.values()) {
        if (entry && entry.kind === 'dump_write') {
          openDumpHandles += 1;
          dumpBufferedBytes += entry.pendingBytes || 0;
        }
      }
      const dumpWriteStats = {
        enabled: Boolean(this.allowDumpWrites && this.dumpEndpoint),
        dumpWritesCompleted: this._dumpWriteStats.dumpWritesCompleted,
        dumpBytesWritten: this._dumpWriteStats.dumpBytesWritten,
        dumpWriteErrors: this._dumpWriteStats.dumpWriteErrors,
        dumpHandlesOpened: this._dumpWriteStats.dumpHandlesOpened,
        dumpFlushesCompleted: this._dumpWriteStats.dumpFlushesCompleted,
        openDumpHandles,
        bufferedBytes: dumpBufferedBytes,
      };
      let activeWholeFileBytes = 0;
      for (const rec of this._activeWholeFiles.values()) {
        if (rec && rec.bytes) {
          activeWholeFileBytes += rec.bytes.byteLength;
        }
      }
      const pgimHandoffStats = this._pgimHandoffStore ? this._pgimHandoffStore.getStats() : null;
      const wholeFileStats = {
        pgimFullFetches: this._wholeFileStats.pgimFullFetches,
        wholeFileFetches: this._wholeFileStats.wholeFileFetches,
        hits: this._wholeFileStats.hits,
        fallbacks: this._wholeFileStats.fallbacks,
        releases: this._wholeFileStats.releases,
        bytesFetched: this._wholeFileStats.bytesFetched,
        bytesServedFromCache: this._wholeFileStats.bytesServedFromCache || 0,
        activeEntries: this._activeWholeFiles.size,
        activeBytes: activeWholeFileBytes,
        maxBytes: this._wholeFileMaxBytes,
        handoffSeeded: pgimHandoffStats ? pgimHandoffStats.seeded : 0,
        handoffHits: pgimHandoffStats ? pgimHandoffStats.hits : 0,
        handoffMisses: pgimHandoffStats ? pgimHandoffStats.misses : 0,
        handoffRejected: pgimHandoffStats ? pgimHandoffStats.rejected : 0,
        handoffExpired: pgimHandoffStats ? pgimHandoffStats.expired : 0,
        handoffActiveEntries: pgimHandoffStats ? pgimHandoffStats.activeEntries : 0,
        handoffActiveBytes: pgimHandoffStats ? pgimHandoffStats.activeBytes : 0,
        handoffBytesServed: pgimHandoffStats ? pgimHandoffStats.bytesServed : 0,
      };
      const schedulerStats = this.scheduler ? this.scheduler.getStats() : emptySchedulerStats();
      const mounts = this.rpfMountTable ? this.rpfMountTable.listMounts() : [];
      const mountedArchives = mounts.map((m) => {
        const rec = m.archivePath ? this._mountedArchives.get(m.archivePath.toLowerCase()) : null;
        const header = rec && rec.vfs && rec.vfs.header ? rec.vfs.header : null;
        return {
          id: m.id,
          prefix: m.prefix,
          archivePath: m.archivePath,
          priority: m.priority,
          order: m.order,
          magic: header ? header.magic : null,
          rawMagic: header ? header.rawMagic : null,
          magicEndian: header ? header.magicEndian : null,
          entryCount: header ? header.entryCount : null,
        };
      });

      const totalCacheHits =
        (Number.isFinite(cacheStats.hits) ? cacheStats.hits : 0) +
        (Number.isFinite(immutableCacheStats.hits) ? immutableCacheStats.hits : 0) +
        (Number.isFinite(immutableCacheStats.slabCacheHits) ? immutableCacheStats.slabCacheHits : 0) +
        (Number.isFinite(immutableCacheStats.opfsL2Hits) ? immutableCacheStats.opfsL2Hits : 0) +
        (Number.isFinite(wholeFileStats.hits) ? wholeFileStats.hits : 0);
      const totalCacheMisses =
        (Number.isFinite(cacheStats.misses) ? cacheStats.misses : 0) +
        (Number.isFinite(immutableCacheStats.misses) ? immutableCacheStats.misses : 0) +
        (Number.isFinite(immutableCacheStats.slabCacheMisses)
          ? immutableCacheStats.slabCacheMisses
          : 0);
      const totalInflightCoalesced = Number.isFinite(immutableCacheStats.inFlightCoalesced)
        ? immutableCacheStats.inFlightCoalesced
        : 0;
      const totalPrefetchHits = Number.isFinite(immutableCacheStats.prefetchHits)
        ? immutableCacheStats.prefetchHits
        : 0;
      const totalBytesFetched =
        (Number.isFinite(immutableCacheStats.bytesFetched) ? immutableCacheStats.bytesFetched : 0) +
        (Number.isFinite(wholeFileStats.bytesFetched) ? wholeFileStats.bytesFetched : 0);
      const totalBytesServedFromCache =
        (Number.isFinite(immutableCacheStats.bytesServedFromCache)
          ? immutableCacheStats.bytesServedFromCache
          : 0) +
        (Number.isFinite(wholeFileStats.bytesServedFromCache)
          ? wholeFileStats.bytesServedFromCache
          : 0);
      const readsCompleted = this._streamingStats.readsCompleted;
      const avgReadMs =
        readsCompleted > 0 ? this._streamingStats.totalReadMs / readsCompleted : 0;
      const streamingStats = {
        readsCompleted,
        bytesTransferred: this._streamingStats.bytesTransferred,
        batchedRequests: this._streamingStats.batchedRequests,
        coalescedFetches: this._streamingStats.coalescedFetches,
        rangesCoalesced: this._streamingStats.rangesCoalesced,
        cacheHits: totalCacheHits,
        errorCount: this._streamingStats.errorCount,
        avgReadMs,
        totalReadMs: this._streamingStats.totalReadMs,
        maxReadMs: this._streamingStats.maxReadMs,
        rangeCacheSyncZeroCopyHits: this._streamingStats.rangeCacheSyncZeroCopyHits,
        rangeCacheReadIntoHits: this._streamingStats.rangeCacheReadIntoHits,
      };

      const totalOpfsHits =
        (Number.isFinite(cacheStats.opfsHits) ? cacheStats.opfsHits : 0) +
        (Number.isFinite(immutableCacheStats.opfsL2Hits) ? immutableCacheStats.opfsL2Hits : 0);
      const totalOpfsMisses =
        (Number.isFinite(cacheStats.opfsMisses) ? cacheStats.opfsMisses : 0) +
        (Number.isFinite(immutableCacheStats.opfsL2Misses) ? immutableCacheStats.opfsL2Misses : 0);
      const totalOpfsWrites =
        (Number.isFinite(cacheStats.opfsWrites) ? cacheStats.opfsWrites : 0) +
        (Number.isFinite(immutableCacheStats.opfsL2Writes) ? immutableCacheStats.opfsL2Writes : 0);
      const totalOpfsErrors =
        (Number.isFinite(cacheStats.opfsWriteErrors) ? cacheStats.opfsWriteErrors : 0) +
        (Number.isFinite(immutableCacheStats.opfsL2WriteErrors)
          ? immutableCacheStats.opfsL2WriteErrors
          : 0);

      return {
        // Backwards-compatible top-level RangeCache + aggregate OPFS fields
        hits: cacheStats.hits,
        misses: cacheStats.misses,
        opfsHits: totalOpfsHits,
        opfsMisses: totalOpfsMisses,
        opfsWrites: totalOpfsWrites,
        opfsErrors: totalOpfsErrors,
        evictions: cacheStats.evictions,
        bytesCached: cacheStats.bytesCached,
        entries: cacheStats.entries,
        // Top-level HTTPFS acceleration counters
        pgimFullFetches: wholeFileStats.pgimFullFetches,
        slabCacheHits: immutableCacheStats.slabCacheHits,
        slabCacheMisses: immutableCacheStats.slabCacheMisses,
        opfsL2Hits: immutableCacheStats.opfsL2Hits,
        opfsL2Misses: immutableCacheStats.opfsL2Misses,
        opfsL2Writes: immutableCacheStats.opfsL2Writes,
        opfsL2WriteErrors: immutableCacheStats.opfsL2WriteErrors,
        opfsL2Invalidations: immutableCacheStats.opfsL2Invalidations,
        syncFastPathHits: mailboxStats.syncFastPathHits,
        rangeCacheSyncZeroCopyHits: streamingStats.rangeCacheSyncZeroCopyHits,
        rangeCacheReadIntoHits: streamingStats.rangeCacheReadIntoHits,
        // Top-level opt-in /pg6_dump/* write forwarding telemetry
        dumpWritesCompleted: dumpWriteStats.dumpWritesCompleted,
        dumpBytesWritten: dumpWriteStats.dumpBytesWritten,
        dumpWriteErrors: dumpWriteStats.dumpWriteErrors,
        // Top-level streaming & batched range dispatch telemetry (W219 / W356)
        readsCompleted: streamingStats.readsCompleted,
        bytesTransferred: streamingStats.bytesTransferred,
        batchedRequests: streamingStats.batchedRequests,
        coalescedFetches: streamingStats.coalescedFetches,
        cacheHits: streamingStats.cacheHits,
        cacheMisses: totalCacheMisses,
        inflightCoalesced: totalInflightCoalesced,
        prefetchHits: totalPrefetchHits,
        bytesFetched: totalBytesFetched,
        bytesServedFromCache: totalBytesServedFromCache,
        errorCount: streamingStats.errorCount,
        avgReadMs: streamingStats.avgReadMs,
        // Detailed subsystem telemetry
        rangeCache: cacheStats,
        immutableCache: immutableCacheStats,
        wholeFileCache: wholeFileStats,
        pgimHandoff: pgimHandoffStats,
        mailbox: mailboxStats,
        dumpWrites: dumpWriteStats,
        streaming: streamingStats,
        scheduler: schedulerStats,
        rpf: {
          mountedCount: mountedArchives.length,
          archives: mountedArchives,
          mountErrors: this._rpfMountErrors,
        },
        mountedRpfCount: mountedArchives.length,
        openHandles: this._handles.size,
        mailboxAttached: Boolean(this._mailboxHost),
        mailboxLanes: this._mailboxLanes,
        maxConcurrentLanes: this.maxConcurrentLanes,
        perfProfile: this._perfProfileName,
        statHits: this._streamingStats.statHits || 0,
        statMisses: this._streamingStats.statMisses || 0,
      };
    }

    init(options = {}) {
      const initPromise = this._initInternal(options);
      this._initPromise = initPromise;
      initPromise.finally(() => {
        if (this._initPromise === initPromise) {
          this._initPromise = null;
        }
      });
      return initPromise;
    }

    async _initInternal(options = {}) {
      const opts = typeof options === 'string' ? { dataBase: options } : options || {};
      this._destroyed = false;
      this._lifecycleEpoch += 1;
      this.cancelPrefetch({ abortInFlight: true });
      this._clearHandlesAndWholeFiles();
      this._statCache.clear();
      this._negativeStatCache.clear();
      this._manifestIndexRef = null;
      this._manifestIndexLen = -1;
      this._manifestIndexExact = null;
      this._manifestIndexLower = null;
      this._resetTelemetryCounters();
      if (typeof opts.now === 'function') {
        this._now = opts.now;
      } else if (typeof opts.nowFn === 'function') {
        this._now = opts.nowFn;
      }
      if (Number.isFinite(opts.maxOpenHandles) && opts.maxOpenHandles > 0) {
        this._maxOpenHandles = Math.min(Math.floor(opts.maxOpenHandles), MAX_INT32_HANDLE);
      }
      if (Number.isFinite(opts.maxMountedArchives) && opts.maxMountedArchives > 0) {
        this._maxMountedArchives = Math.floor(opts.maxMountedArchives);
      }
      if (Number.isFinite(opts.statCacheMaxEntries) && opts.statCacheMaxEntries >= 0) {
        this._statCacheMaxEntries = Math.floor(opts.statCacheMaxEntries);
      }
      if (Number.isFinite(opts.negativeStatCacheMaxEntries) && opts.negativeStatCacheMaxEntries >= 0) {
        this._negativeStatCacheMaxEntries = Math.floor(opts.negativeStatCacheMaxEntries);
      } else if (Number.isFinite(opts.negativeCacheMaxEntries) && opts.negativeCacheMaxEntries >= 0) {
        this._negativeStatCacheMaxEntries = Math.floor(opts.negativeCacheMaxEntries);
      }
      if (Number.isFinite(opts.negativeCacheTtlMs) && opts.negativeCacheTtlMs >= 0) {
        this._negativeStatCacheTtlMs = Math.floor(opts.negativeCacheTtlMs);
      }
      if (Number.isFinite(opts.batchCoalesceMaxGapBytes) && opts.batchCoalesceMaxGapBytes >= 0) {
        this._batchCoalesceMaxGapBytes = Math.floor(opts.batchCoalesceMaxGapBytes);
      }
      if (Number.isFinite(opts.batchCoalesceMaxBytes) && opts.batchCoalesceMaxBytes > 0) {
        this._batchCoalesceMaxBytes = Math.min(
          Math.floor(opts.batchCoalesceMaxBytes),
          MAX_COALESCED_FETCH_BYTES,
        );
      }
      this._mountedArchives.clear();
      this._inFlightMounts.clear();
      this._prefetchPromise = null;
      this._prefetchAbortController = null;

      this.dataBase = normalizeDataBase(opts.dataBase !== undefined ? opts.dataBase : this.dataBase);
      if (opts.bootBase !== undefined) {
        this.bootBase = normalizeOptionalBase(opts.bootBase);
      }
      if (opts.gameBase !== undefined) {
        this.gameBase = normalizeOptionalBase(opts.gameBase);
      }
      if (opts.shadersBase !== undefined) {
        this.shadersBase = normalizeOptionalBase(opts.shadersBase);
      }
      if (opts.allowDumpWrites !== undefined || opts.dumpEndpoint !== undefined) {
        const dumpCfg = resolveDumpConfig({
          allowDumpWrites: opts.allowDumpWrites,
          dumpEndpoint: opts.dumpEndpoint,
        });
        this.allowDumpWrites = dumpCfg.allowDumpWrites;
        this.dumpEndpoint = dumpCfg.dumpEndpoint;
      }
      if (Number.isFinite(opts.dumpMaxBufferBytes) && opts.dumpMaxBufferBytes > 0) {
        this._dumpMaxBufferBytes = Math.floor(opts.dumpMaxBufferBytes);
      }
      if (Number.isFinite(opts.dumpFlushChunkBytes) && opts.dumpFlushChunkBytes > 0) {
        this._dumpFlushChunkBytes = Math.min(
          Math.floor(opts.dumpFlushChunkBytes),
          this._dumpMaxBufferBytes,
        );
      }
      if (opts.wholeFileBufferEnabled !== undefined) {
        this._wholeFileBufferEnabled = opts.wholeFileBufferEnabled !== false;
      }
      if (opts.bcpackTables !== undefined) {
        if (opts.bcpackTables === false) {
          this.bcpackTables = false;
        } else if (typeof opts.bcpackTables === 'string' && opts.bcpackTables.trim().length > 0) {
          this.bcpackTables = opts.bcpackTables.trim();
        } else {
          this.bcpackTables = null;
        }
      }
      const nextWholeMax =
        opts.wholeFileMaxBytes !== undefined ? opts.wholeFileMaxBytes : opts.pgimMaxBytes;
      if (Number.isFinite(nextWholeMax) && nextWholeMax >= 0) {
        this._wholeFileMaxBytes = Math.floor(nextWholeMax);
      }
      if (Number.isFinite(opts.wholeFileTotalMaxBytes) && opts.wholeFileTotalMaxBytes >= 0) {
        this._wholeFileTotalMaxBytes = Math.floor(opts.wholeFileTotalMaxBytes);
      } else if (Number.isFinite(nextWholeMax) && nextWholeMax >= 0) {
        this._wholeFileTotalMaxBytes = Math.max(
          this._wholeFileTotalMaxBytes,
          this._wholeFileMaxBytes,
        );
      }
      if (typeof opts.fetchImpl === 'function') {
        this.fetchImpl = opts.fetchImpl;
      }
      if (typeof opts.decryptBlock === 'function') {
        this.decryptBlock = opts.decryptBlock;
      }
      if (typeof opts.decompressEntry === 'function') {
        this.decompressEntry = opts.decompressEntry;
      }

      // Seed bounded, exact-URL-keyed preloaded PGIM handoff entries (#2076) before any
      // async init awaits so immediate HTTPFS open/stat hits RAM without duplicate fetches.
      if (this._pgimHandoffStore) {
        this._pgimHandoffStore.configure({
          maxEntryBytes: this._wholeFileMaxBytes,
          maxTotalBytes: this._wholeFileTotalMaxBytes,
          ttlMs: opts.pgimHandoffTtlMs,
          nowFn: this._now,
        });
        if (this._wholeFileBufferEnabled && this._wholeFileMaxBytes > 0) {
          const handoffBaseHref =
            typeof opts.pgimHandoffBaseHref === 'string' ? opts.pgimHandoffBaseHref : null;
          if (Array.isArray(opts.preloadedPgimEntries) && opts.preloadedPgimEntries.length > 0) {
            this._pgimHandoffStore.seedEntries(opts.preloadedPgimEntries, {
              baseHref: handoffBaseHref,
              requireVersionVerified: true,
            });
          } else if (opts.pgimBuffer !== undefined && opts.pgimBuffer !== null && typeof opts.pgimUrl === 'string' && opts.pgimUrl.length > 0) {
            this._pgimHandoffStore.seedExplicitBuffer(
              {
                url: opts.pgimUrl,
                buffer: opts.pgimBuffer,
                etag: opts.pgimEtag ?? null,
                lastModified: opts.pgimLastModified ?? null,
              },
              { baseHref: handoffBaseHref },
            );
          }
        }
      }

      this.manifest = opts.manifest || null;

      const rangeCacheMod = this._getRangeCacheModule();
      if (!rangeCacheMod || typeof rangeCacheMod.RangeCache !== 'function') {
        throw new Error('PlayGta6RangeCache unavailable in io_worker');
      }

      const resolvedOpfsL2Enabled =
        opts.opfsL2Enabled !== undefined
          ? opts.opfsL2Enabled
          : this._immutableCacheOptions.opfsL2Enabled;

      let opfsDir = null;
      if (resolvedOpfsL2Enabled === false) {
        opfsDir = null;
      } else if (opts.opfsDir !== undefined) {
        opfsDir = opts.opfsDir;
      } else if (this._cacheOptions.opfsDir !== undefined) {
        opfsDir = this._cacheOptions.opfsDir;
      } else if (typeof rangeCacheMod.openOpfsCacheDir === 'function') {
        opfsDir = await rangeCacheMod.openOpfsCacheDir('playgta6-cache');
      }

      const fetchFn = this._getFetchImpl(opts.fetchImpl);
      const routedFetchFn = this._createRoutedFetch(fetchFn);

      if (opts.immutableCacheEnabled !== undefined) {
        this._immutableCacheEnabled = opts.immutableCacheEnabled !== false;
      }
      const prevCustomRangeCache = this._customRangeCacheProvided;
      this._customRangeCacheProvided = Boolean(opts.rangeCache);
      this._hasRoutedRangeCache = !opts.rangeCache;
      const initPerfProfile =
        opts.perfProfile !== undefined && opts.perfProfile !== null
          ? coerceIoPerfProfile(opts.perfProfile, this._perfProfileModule)
          : null;
      if (opts.maxConcurrency !== undefined) {
        this._explicitMaxConcurrency = true;
      }
      if (initPerfProfile) {
        this._perfProfile = initPerfProfile;
        this._perfProfileName = initPerfProfile.name || null;
        if (
          Number.isInteger(initPerfProfile.ioMaxConcurrentLanes) &&
          initPerfProfile.ioMaxConcurrentLanes > 0
        ) {
          this._maxMailboxLanes = initPerfProfile.ioMaxConcurrentLanes;
        }
      }

      const resolvedSlabSize =
        opts.slabSize !== undefined
          ? opts.slabSize
          : opts.immutableSlabSize !== undefined
            ? opts.immutableSlabSize
            : opts.blockSize !== undefined
              ? opts.blockSize
              : this._immutableCacheOptions.slabSize;
      const resolvedSlabMaxBytes =
        opts.slabMaxBytes !== undefined
          ? opts.slabMaxBytes
          : opts.immutableSlabMaxBytes !== undefined
            ? opts.immutableSlabMaxBytes
            : opts.maxRamCacheBytes !== undefined
              ? opts.maxRamCacheBytes
              : Number.isFinite(opts.recommendedSlabMaxBytes) &&
                  opts.recommendedSlabMaxBytes > 0
                ? opts.recommendedSlabMaxBytes
                : initPerfProfile
                  ? initPerfProfile.ioSlabCacheBytes
                  : this._immutableCacheOptions.slabMaxBytes;
      const resolvedSlabEnabled =
        opts.slabCacheEnabled !== undefined
          ? opts.slabCacheEnabled
          : this._immutableCacheOptions.slabCacheEnabled;
      const resolvedSlabProfile =
        opts.slabProfile !== undefined
          ? opts.slabProfile
          : this._immutableCacheOptions.slabProfile;
      const resolvedPrefetchAhead =
        opts.prefetchAheadSlabs !== undefined
          ? opts.prefetchAheadSlabs
          : this._immutableCacheOptions.prefetchAheadSlabs;
      const resolvedMaxConcurrentSlabFetches =
        opts.maxConcurrentSlabFetches !== undefined
          ? opts.maxConcurrentSlabFetches
          : initPerfProfile
            ? initPerfProfile.ioMaxConcurrentLanes
            : this._immutableCacheOptions.maxConcurrentSlabFetches;
      const resolvedSequentialThreshold =
        opts.sequentialThresholdReads !== undefined
          ? opts.sequentialThresholdReads
          : this._immutableCacheOptions.sequentialThresholdReads;

      if (initPerfProfile) {
        this._immutableCacheOptions.slabMaxBytes = resolvedSlabMaxBytes;
        this._immutableCacheOptions.maxConcurrentSlabFetches = resolvedMaxConcurrentSlabFetches;
        if (opts.maxPrefetchConcurrency === undefined) {
          this._cacheOptions.maxPrefetchConcurrency = initPerfProfile.ioMaxConcurrentLanes;
        }
        if (opts.maxConcurrency === undefined) {
          this._schedulerOptions.maxConcurrency = initPerfProfile.ioMaxConcurrentLanes;
        }
      }

      const resolvedOpfsL2 =
        opts.opfsL2 !== undefined ? opts.opfsL2 : this._immutableCacheOptions.opfsL2;
      const resolvedOpfsCache =
        opts.opfsCache !== undefined ? opts.opfsCache : this._immutableCacheOptions.opfsCache;
      const resolvedOpfsL2Allowlist =
        opts.opfsL2Allowlist !== undefined
          ? opts.opfsL2Allowlist
          : opts.hotOpfsAllowlist !== undefined
            ? opts.hotOpfsAllowlist
            : opts.opfsHotRpfAllowlist !== undefined
              ? opts.opfsHotRpfAllowlist
              : this._immutableCacheOptions.opfsL2Allowlist;
      const resolvedOpfsL2RequireEtag =
        opts.opfsL2RequireEtag !== undefined
          ? opts.opfsL2RequireEtag
          : this._immutableCacheOptions.opfsL2RequireEtag;
      const resolvedFileFingerprints =
        opts.fileFingerprints !== undefined
          ? opts.fileFingerprints
          : this._immutableCacheOptions.fileFingerprints;
      const resolvedMaxPendingOpfsL2Writes =
        opts.maxPendingOpfsL2Writes !== undefined
          ? opts.maxPendingOpfsL2Writes
          : this._immutableCacheOptions.maxPendingOpfsL2Writes;
      const resolvedMaxPendingOpfsL2WriteBytes =
        opts.maxPendingOpfsL2WriteBytes !== undefined
          ? opts.maxPendingOpfsL2WriteBytes
          : this._immutableCacheOptions.maxPendingOpfsL2WriteBytes;
      const resolvedMaxOpfsL2WriteConcurrency =
        opts.maxOpfsL2WriteConcurrency !== undefined
          ? opts.maxOpfsL2WriteConcurrency
          : this._immutableCacheOptions.maxOpfsL2WriteConcurrency;
      const resolvedOpfsL2MaxBytes =
        opts.opfsL2MaxBytes !== undefined
          ? opts.opfsL2MaxBytes
          : this._immutableCacheOptions.opfsL2MaxBytes;
      const resolvedStorageEstimate =
        typeof opts.storageEstimate === 'function'
          ? opts.storageEstimate
          : this._immutableCacheOptions.storageEstimate;

      this._cacheOptions.opfsDir = opfsDir;
      this._immutableCacheOptions.opfsDir = opfsDir;
      this._immutableCacheOptions.opfsL2 = resolvedOpfsL2;
      this._immutableCacheOptions.opfsCache = resolvedOpfsCache;
      this._immutableCacheOptions.opfsL2Enabled = resolvedOpfsL2Enabled;
      this._immutableCacheOptions.opfsL2Allowlist = resolvedOpfsL2Allowlist;
      this._immutableCacheOptions.opfsL2RequireEtag = resolvedOpfsL2RequireEtag;
      this._immutableCacheOptions.fileFingerprints = resolvedFileFingerprints;
      this._immutableCacheOptions.maxPendingOpfsL2Writes = resolvedMaxPendingOpfsL2Writes;
      this._immutableCacheOptions.maxPendingOpfsL2WriteBytes = resolvedMaxPendingOpfsL2WriteBytes;
      this._immutableCacheOptions.maxOpfsL2WriteConcurrency = resolvedMaxOpfsL2WriteConcurrency;
      this._immutableCacheOptions.opfsL2MaxBytes = resolvedOpfsL2MaxBytes;
      this._immutableCacheOptions.storageEstimate = resolvedStorageEstimate;

      const prevImmutableCache = this.immutableCache;
      const prevOwnsImmutableCache = this._ownsImmutableCache;
      if (prevImmutableCache && prevImmutableCache !== opts.immutableCache) {
        this._unbindOpfsReadPriority(prevImmutableCache);
        if (prevOwnsImmutableCache && typeof prevImmutableCache.destroy === 'function') {
          prevImmutableCache.destroy();
        }
      }

      this._ownsImmutableCache = !opts.immutableCache;
      this.immutableCache =
        opts.immutableCache ||
        new ImmutableHttpfsCache({
          chunkSize:
            opts.immutableCacheChunkSize !== undefined
              ? opts.immutableCacheChunkSize
              : this._immutableCacheOptions.chunkSize,
          maxBytes:
            opts.immutableCacheMaxBytes !== undefined
              ? opts.immutableCacheMaxBytes
              : this._immutableCacheOptions.maxBytes,
          slabSize: resolvedSlabSize,
          slabMaxBytes: resolvedSlabMaxBytes,
          slabCacheEnabled: resolvedSlabEnabled,
          slabProfile: resolvedSlabProfile,
          adaptiveSlabSizing:
            opts.adaptiveSlabSizing !== undefined
              ? Boolean(opts.adaptiveSlabSizing)
              : Boolean(this._immutableCacheOptions.adaptiveSlabSizing),
          prefetchAheadSlabs: resolvedPrefetchAhead,
          maxConcurrentSlabFetches: resolvedMaxConcurrentSlabFetches,
          sequentialThresholdReads: resolvedSequentialThreshold,
          negativeCacheTtlMs:
            opts.negativeCacheTtlMs !== undefined
              ? opts.negativeCacheTtlMs
              : this._immutableCacheOptions.negativeCacheTtlMs,
          negativeCacheMaxEntries:
            opts.negativeCacheMaxEntries !== undefined
              ? opts.negativeCacheMaxEntries
              : this._immutableCacheOptions.negativeCacheMaxEntries,
          metadataMaxEntries:
            opts.metadataMaxEntries !== undefined
              ? opts.metadataMaxEntries
              : this._immutableCacheOptions.metadataMaxEntries,
          opfsL2: resolvedOpfsL2,
          opfsCache: resolvedOpfsCache,
          opfsDir,
          opfsL2Enabled: resolvedOpfsL2Enabled,
          opfsL2Allowlist: resolvedOpfsL2Allowlist,
          opfsL2RequireEtag: resolvedOpfsL2RequireEtag,
          fileFingerprints: resolvedFileFingerprints,
          maxPendingOpfsL2Writes: resolvedMaxPendingOpfsL2Writes,
          maxPendingOpfsL2WriteBytes: resolvedMaxPendingOpfsL2WriteBytes,
          maxOpfsL2WriteConcurrency: resolvedMaxOpfsL2WriteConcurrency,
          opfsL2MaxBytes: resolvedOpfsL2MaxBytes,
          allowLoopbackOpfsL2:
            opts.allowLoopbackOpfsL2 !== undefined ? opts.allowLoopbackOpfsL2 : this._immutableCacheOptions.allowLoopbackOpfsL2,
          bypassSmallL2OnLoopback:
            opts.bypassSmallL2OnLoopback !== undefined ? opts.bypassSmallL2OnLoopback : this._immutableCacheOptions.bypassSmallL2OnLoopback,
          bypassGameArchiveL2OnLoopback:
            opts.bypassGameArchiveL2OnLoopback !== undefined ? opts.bypassGameArchiveL2OnLoopback : this._immutableCacheOptions.bypassGameArchiveL2OnLoopback,
          memoryProfile: opts.memoryProfile !== undefined ? opts.memoryProfile : this._immutableCacheOptions.memoryProfile,
          rpfHeaderProtectBytes:
            opts.rpfHeaderProtectBytes !== undefined ? opts.rpfHeaderProtectBytes : this._immutableCacheOptions.rpfHeaderProtectBytes,
          rangeBatchClient: opts.rangeBatchClient !== undefined ? opts.rangeBatchClient : this._immutableCacheOptions.rangeBatchClient,
          rangeBatchEnabled: this._resolveAutoRangeBatchEnabled(
            opts.rangeBatchEnabled !== undefined ? opts.rangeBatchEnabled : this._immutableCacheOptions.rangeBatchEnabled,
            typeof opts.fetchImpl === 'function' || typeof this.fetchImpl === 'function',
          ),
          rangeBatchEndpoint: opts.rangeBatchEndpoint !== undefined ? opts.rangeBatchEndpoint : this._immutableCacheOptions.rangeBatchEndpoint,
          rangeBatchMaxSize: opts.rangeBatchMaxSize !== undefined ? opts.rangeBatchMaxSize : this._immutableCacheOptions.rangeBatchMaxSize,
          rangeBatchMinSize: opts.rangeBatchMinSize !== undefined ? opts.rangeBatchMinSize : this._immutableCacheOptions.rangeBatchMinSize,
          storageEstimate: resolvedStorageEstimate,
          perfProfile: this._perfProfile,
          now:
            typeof opts.now === 'function' ? opts.now : this._immutableCacheOptions.now,
          fetchImpl: fetchFn,
        });
      this._resetLiveReads();
      this._bindOpfsReadPriority(this.immutableCache);
      if (
        resolvedOpfsL2Enabled !== false &&
        opfsDir &&
        this.immutableCache
      ) {
        if (typeof this.immutableCache.warmOpfsIndex === 'function') {
          // Hydrate the O(1) OPFS directory index in the background so warm-boot reads
          // immediately recognize persisted slabs without adding cold-boot startup latency.
          this.immutableCache.warmOpfsIndex().catch(() => {});
        }
        if (typeof this.immutableCache.refreshOpfsQuotaBudget === 'function') {
          // Scale the SSD OPFS L2 disk cap conservatively from navigator.storage.estimate()
          // (<= 25% of quota, up to 2 GiB) without blocking worker readiness.
          this.immutableCache.refreshOpfsQuotaBudget().catch(() => {});
        }
      }
      const prevRangeCache = this.rangeCache;
      if (
        prevRangeCache &&
        prevRangeCache !== opts.rangeCache &&
        !prevCustomRangeCache &&
        typeof prevRangeCache.destroy === 'function'
      ) {
        prevRangeCache.destroy();
      }
      const initRangeCacheOpts = {
        dataBase: this.dataBase,
        chunkSize:
          opts.chunkSize !== undefined ? opts.chunkSize : this._cacheOptions.chunkSize,
        maxBytes: opts.maxBytes !== undefined ? opts.maxBytes : this._cacheOptions.maxBytes,
        maxPrefetchConcurrency:
          opts.maxPrefetchConcurrency !== undefined
            ? opts.maxPrefetchConcurrency
            : this._cacheOptions.maxPrefetchConcurrency,
        opfsDir,
        fetchImpl: routedFetchFn,
      };
      const resolvedCoalesceAdjacent =
        typeof opts.coalesceAdjacent === 'boolean'
          ? opts.coalesceAdjacent
          : this._cacheOptions.coalesceAdjacent;
      if (typeof resolvedCoalesceAdjacent === 'boolean') {
        initRangeCacheOpts.coalesceAdjacent = resolvedCoalesceAdjacent;
      }
      const resolvedCoalesceMaxGap =
        opts.coalesceMaxGapBytes !== undefined
          ? opts.coalesceMaxGapBytes
          : this._cacheOptions.coalesceMaxGapBytes;
      if (resolvedCoalesceMaxGap !== undefined) {
        initRangeCacheOpts.coalesceMaxGapBytes = resolvedCoalesceMaxGap;
      }
      const resolvedCoalesceMaxMerged =
        opts.coalesceMaxMergedBytes !== undefined
          ? opts.coalesceMaxMergedBytes
          : this._cacheOptions.coalesceMaxMergedBytes;
      if (resolvedCoalesceMaxMerged !== undefined) {
        initRangeCacheOpts.coalesceMaxMergedBytes = resolvedCoalesceMaxMerged;
      }
      this.rangeCache = opts.rangeCache || new rangeCacheMod.RangeCache(initRangeCacheOpts);

      const prevScheduler = this.scheduler;
      const prevOwnsScheduler = this._ownsScheduler;
      if (
        prevScheduler &&
        prevScheduler !== opts.scheduler &&
        prevOwnsScheduler &&
        typeof prevScheduler.destroy === 'function'
      ) {
        prevScheduler.destroy();
      }
      const schedulerMod = this._getIoSchedulerModule();
      if (opts.scheduler) {
        this.scheduler = opts.scheduler;
        this._ownsScheduler = false;
      } else if (schedulerMod && typeof schedulerMod.IoPriorityScheduler === 'function') {
        const sleepFn =
          typeof opts.sleep === 'function'
            ? opts.sleep
            : typeof this._schedulerOptions.sleep === 'function'
              ? this._schedulerOptions.sleep
              : typeof setTimeout === 'function'
                ? undefined
                : () => Promise.resolve();
        this.scheduler = new schedulerMod.IoPriorityScheduler({
          rangeCache: this.rangeCache,
          maxConcurrency:
            opts.maxConcurrency !== undefined
              ? opts.maxConcurrency
              : this._schedulerOptions.maxConcurrency,
          maxRetries:
            opts.maxRetries !== undefined ? opts.maxRetries : this._schedulerOptions.maxRetries,
          baseRetryDelayMs:
            opts.baseRetryDelayMs !== undefined
              ? opts.baseRetryDelayMs
              : this._schedulerOptions.baseRetryDelayMs,
          sleep: sleepFn,
        });
        this._ownsScheduler = true;
      } else {
        this.scheduler = null;
        this._ownsScheduler = false;
      }

      const rpfMod = this._getRpf9VfsModule();
      if (opts.rpfMountTable) {
        this.rpfMountTable = opts.rpfMountTable;
        this._ownsRpfMountTable = false;
      } else if (rpfMod && typeof rpfMod.RpfVfsMountTable === 'function') {
        this.rpfMountTable = new rpfMod.RpfVfsMountTable();
        this._ownsRpfMountTable = true;
      } else {
        this.rpfMountTable = null;
        this._ownsRpfMountTable = false;
      }

      let manifestPart = 'no data-manifest.json yet';
      if (this.manifest) {
        manifestPart = `${this.manifest.file_count || (Array.isArray(this.manifest.files) ? this.manifest.files.length : 0)} files indexed`;
      } else if (fetchFn) {
        try {
          const res = await fetchFn(`${this.dataBase}data-manifest.json`);
          if (res.ok) {
            this.manifest = await res.json();
            manifestPart = `${this.manifest.file_count || (Array.isArray(this.manifest.files) ? this.manifest.files.length : 0)} files indexed`;
          }
        } catch {
          // Manifest is optional until the user generates local-data/data-manifest.json.
        }
      }

      let bootsetCount = 0;
      let bootEntries = null;
      if (opts.bootset !== undefined) {
        bootEntries = Array.isArray(opts.bootset)
          ? opts.bootset
          : opts.bootset && Array.isArray(opts.bootset.entries)
            ? opts.bootset.entries
            : [];
      } else if (fetchFn) {
        try {
          const bootRes = await fetchFn(`${this.dataBase}bootset.json`);
          if (bootRes.ok) {
            const bootJson = await bootRes.json();
            bootEntries = Array.isArray(bootJson)
              ? bootJson
              : bootJson && Array.isArray(bootJson.entries)
                ? bootJson.entries
                : [];
          }
        } catch {
          // bootset.json is optional; absence must never fail boot.
        }
      }

      if (Array.isArray(bootEntries) && bootEntries.length > 0) {
        bootsetCount = bootEntries.length;
        // Prefetch hot initial ranges at lowest (PREFETCH) priority without blocking worker readiness.
        this.prefetchBootset(bootEntries).catch(() => {});
      }

      const cacheTier = opfsDir ? 'OPFS+LRU' : 'memory LRU';
      const bootPart = bootsetCount > 0 ? `, prefetching ${bootsetCount} bootset ranges` : '';
      const summary = `${manifestPart} (${cacheTier}${bootPart})`;

      const readyPayload = {
        ready: true,
        summary,
        opfs: Boolean(opfsDir),
        bootsetEntries: bootsetCount,
        scheduler: Boolean(this.scheduler),
        rpfVfs: Boolean(this.rpfMountTable),
        dataBase: this.dataBase,
        bootBase: this.bootBase,
        gameBase: this.gameBase,
        shadersBase: this.shadersBase,
        allowDumpWrites: this.allowDumpWrites,
        dumpEndpoint: this.dumpEndpoint,
        perfProfile: this._perfProfileName,
        maxConcurrentLanes: this.maxConcurrentLanes,
      };

      if (this.postMessage && !opts._deferReady) {
        this.postMessage(readyPayload);
      }

      return readyPayload;
    }

    async handleMessage(msg) {
      const m = msg || {};
      try {
        if (m.init) {
          const hasInlineMailbox =
            (Array.isArray(m.mailboxSabs) && m.mailboxSabs.length > 0) || Boolean(m.mailboxSab);
          if (hasInlineMailbox) {
            const readyPayload = await this.init(Object.assign({}, m, { _deferReady: true }));
            if (Array.isArray(m.mailboxSabs) && m.mailboxSabs.length > 0) {
              await this.attachMailbox(m.mailboxSabs, m);
            } else if (m.mailboxSab) {
              await this.attachMailbox(m.mailboxSab, m);
            }
            if (this.postMessage) {
              this.postMessage(readyPayload);
            }
          } else {
            await this.init(m);
          }
        } else if (m.attachMailboxPool) {
          if (this._initPromise) {
            try {
              await this._initPromise;
            } catch {
              // Proceed so mailbox attachment still reports an explicit result if init failed.
            }
          }
          const poolSabs = m.sabs || m.mailboxSabs || m.sab || m.mailboxSab;
          await this.attachMailboxPool(poolSabs, m);
          const reply = { mailboxAttached: true, mailboxLanes: this._mailboxLanes };
          if (m.id !== undefined) reply.id = m.id;
          if (this.postMessage) this.postMessage(reply);
        } else if (m.attachMailbox) {
          if (this._initPromise) {
            try {
              await this._initPromise;
            } catch {
              // Proceed so mailbox attachment still reports an explicit result if init failed.
            }
          }
          const target =
            Array.isArray(m.sabs) && m.sabs.length > 0
              ? m.sabs
              : Array.isArray(m.mailboxSabs) && m.mailboxSabs.length > 0
                ? m.mailboxSabs
                : m.sab || m.mailboxSab;
          await this.attachMailbox(target, m);
          const reply = { mailboxAttached: true, mailboxLanes: this._mailboxLanes };
          if (m.id !== undefined) reply.id = m.id;
          if (this.postMessage) this.postMessage(reply);
        } else if (m.detachMailbox) {
          await this.detachMailbox();
          const reply = { mailboxDetached: true };
          if (m.id !== undefined) reply.id = m.id;
          if (this.postMessage) this.postMessage(reply);
        } else if (m.read) {
          const bytes = await this.read(m.path, m.offset, m.length, {
            priority: m.priority,
          });
          const transferable = ensureTransferableBytes(bytes);
          if (this.postMessage) {
            this.postMessage({ id: m.id, bytes: transferable }, [transferable.buffer]);
          }
        } else if (m.readBatch || m.batchRead) {
          const rawRequests = Array.isArray(m.requests)
            ? m.requests
            : Array.isArray(m.ranges)
              ? m.ranges
              : Array.isArray(m.reads)
                ? m.reads
                : Array.isArray(m.readBatch)
                  ? m.readBatch
                  : Array.isArray(m.batchRead)
                    ? m.batchRead
                    : null;
          const batch = await this.readBatch(rawRequests, {
            path: m.path,
            priority: m.priority,
            maxGapBytes: m.maxGapBytes,
            maxCoalescedBytes: m.maxCoalescedBytes,
            failFast: Boolean(m.failFast),
            isolateBuffers: Boolean(m.isolateBuffers),
          });
          if (this.postMessage) {
            const payload = {
              id: m.id,
              ok: batch.ok,
              results: batch.results,
              requested: batch.requested,
              succeeded: batch.succeeded,
              failed: batch.failed,
              fetches: batch.fetches,
              coalescedFetches: batch.coalescedFetches,
              bytesTransferred: batch.bytesTransferred,
            };
            if (batch.transferList.length > 0) {
              this.postMessage(payload, batch.transferList);
            } else {
              this.postMessage(payload);
            }
          }
        } else if (m.openWrite || m.openDump) {
          const handle = await this.openWriteHandle(m.path, {
            append: Boolean(m.append),
            buffered: Boolean(m.buffered),
            mode: m.mode,
          });
          if (this.postMessage) {
            if (handle < 0) {
              this.postMessage({
                id: m.id,
                ok: false,
                handle,
                errno: handle,
                error: handle === -22 ? 'path traversal or invalid dump path' : 'dump write refused (read-only or disabled)',
              });
            } else {
              this.postMessage({
                id: m.id,
                ok: true,
                handle,
                info: this.getHandleInfo(handle),
              });
            }
          }
        } else if (m.writeDump || m.write) {
          const payload = m.bytes !== undefined ? m.bytes : m.data;
          const result =
            m.handle !== undefined
              ? await this.writeHandle(m.handle, payload, {
                  append: m.append,
                  flush: m.flush,
                })
              : await this.writeDump(m.path, payload, { append: m.append });
          if (this.postMessage) {
            this.postMessage(Object.assign({ id: m.id }, result));
          }
        } else if (m.flushDump) {
          const result = await this.flushHandle(m.handle);
          if (this.postMessage) {
            this.postMessage(Object.assign({ id: m.id }, result));
          }
        } else if (m.closeDump) {
          const closed = await this.closeDumpHandle(m.handle);
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: closed, closed });
          }
        } else if (
          m.reclaimMemory ||
          m.trimCache ||
          m.type === 'memory-pressure' ||
          m.type === 'trim-transient-memory' ||
          m.type === 'memory-reclaim'
        ) {
          const reclaimOpts =
            m.reclaimMemory && typeof m.reclaimMemory === 'object'
              ? m.reclaimMemory
              : m.trimCache && typeof m.trimCache === 'object'
                ? m.trimCache
                : m;
          const result = this.reclaimMemory(reclaimOpts);
          if (this.postMessage) {
            this.postMessage(Object.assign({ id: m.id }, result));
          }
        } else if (m.tuneSlabCache) {
          const target =
            typeof m.tuneSlabCache === 'string'
              ? m.tuneSlabCache
              : m.profile || m.config || m;
          const slabConfig = this.tuneSlabCache(target);
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: true, slabConfig });
          }
        } else if (m.applyPerfProfile || m.type === 'apply-perf-profile') {
          const target =
            typeof m.applyPerfProfile === 'string' ||
            (m.applyPerfProfile && typeof m.applyPerfProfile === 'object')
              ? m.applyPerfProfile
              : m.perfProfile || m.profile || m.preset || m;
          const perfProfile = this.applyPerfProfile(target);
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: true, perfProfile });
          }
        } else if (m.prefetchSlabs) {
          const prefetch = await this.prefetchVideoSlabs(m.path, m.offset || 0, m.count);
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: true, prefetch });
          }
        } else if (m.stat) {
          const info = await this.stat(m.path, { priority: m.priority });
          if (this.postMessage) {
            this.postMessage({ id: m.id, stat: info });
          }
        } else if (m.listDir) {
          const entries = await this.listDir(m.path, { priority: m.priority });
          if (this.postMessage) {
            this.postMessage({ id: m.id, entries });
          }
        } else if (m.mountRpf) {
          const rec = await this.ensureRpfMounted(m.archivePath || m.path, {
            mountPrefix: m.mountPrefix,
            totalSize: m.totalSize,
            priority: m.priority,
            mountPriority: m.mountPriority,
          });
          if (this.postMessage) {
            this.postMessage({
              id: m.id,
              mounted: {
                archivePath: rec.archivePath,
                mountInfo: rec.mountInfo,
                magic: rec.vfs && rec.vfs.header ? rec.vfs.header.magic : null,
                rawMagic: rec.vfs && rec.vfs.header ? rec.vfs.header.rawMagic : null,
                entryCount: rec.vfs && rec.vfs.header ? rec.vfs.header.entryCount : 0,
              },
            });
          }
        } else if (m.cancelPrefetch) {
          const cancelled = this.cancelPrefetch({ abortInFlight: Boolean(m.abortInFlight) });
          if (this.postMessage) {
            this.postMessage({ id: m.id, cancelled });
          }
        } else if (m.reset) {
          this.reset();
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: true, reset: true });
          }
        } else if (m.destroy) {
          await this.destroy();
          if (this.postMessage) {
            this.postMessage({ id: m.id, ok: true, destroyed: true });
          }
        } else if (m.stats) {
          const stats = this.getStats();
          if (this.postMessage) {
            this.postMessage({ id: m.id, stats });
          }
        }
      } catch (err) {
        this._recordReadError(err);
        if (this.postMessage) {
          const errPayload = { id: m.id, error: String(err) };
          if (err && typeof err.errno === 'number') {
            errPayload.errno = err.errno;
          }
          this.postMessage(errPayload);
        }
      }
    }
  }

  function createIoWorkerHandler(options = {}) {
    const controller = new IoWorkerController(options);
    const handler = (evOrMsg) => {
      const data =
        evOrMsg &&
        typeof evOrMsg === 'object' &&
        Object.prototype.hasOwnProperty.call(evOrMsg, 'data') &&
        evOrMsg.data &&
        typeof evOrMsg.data === 'object'
          ? evOrMsg.data
          : evOrMsg;
      return controller.handleMessage(data);
    };
    handler.controller = controller;
    return handler;
  }

  const defaultController = new IoWorkerController({
    postMessage:
      typeof self !== 'undefined' && typeof self.postMessage === 'function'
        ? (msg, transfer) =>
            transfer ? self.postMessage(msg, transfer) : self.postMessage(msg)
        : null,
  });

  if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
    self.onmessage = (ev) => defaultController.handleMessage(ev && ev.data);
  }

  const exportedApi = {
    IO_PRIORITY,
    RPF_URI_PREFIX,
    DUMP_VIRTUAL_PREFIX,
    DEFAULT_DUMP_ENDPOINT,
    DEFAULT_DUMP_MAX_BUFFER_BYTES,
    DEFAULT_DUMP_FLUSH_CHUNK_BYTES,
    HTTPFS_OP_WRITE,
    HTTPFS_OPEN_FLAG_WRITE,
    HTTPFS_OPEN_FLAG_APPEND,
    DEFAULT_IMMUTABLE_CHUNK_SIZE,
    DEFAULT_IMMUTABLE_MAX_BYTES,
    DEFAULT_WHOLE_FILE_MAX_BYTES,
    DEFAULT_WHOLE_FILE_TOTAL_MAX_BYTES,
    DEFAULT_MAX_OPEN_HANDLES,
    DEFAULT_MAX_MOUNTED_ARCHIVES,
    DEFAULT_STAT_CACHE_MAX_ENTRIES,
    DEFAULT_NEGATIVE_STAT_CACHE_MAX_ENTRIES,
    DEFAULT_SLAB_SIZE,
    DEFAULT_SLAB_MAX_BYTES,
    MAX_SLAB_SIZE,
    MAX_SLAB_CACHE_BYTES,
    DEFAULT_SLAB_PREFETCH_AHEAD,
    DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE,
    DEFAULT_MAX_CONCURRENT_SLAB_FETCHES,
    DEFAULT_SEQUENTIAL_THRESHOLD_READS,
    SLAB_TUNING_PROFILES,
    VIDEO_STREAM_SLAB_PRESET,
    DEFAULT_NEGATIVE_CACHE_TTL_MS,
    DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES,
    DEFAULT_BATCH_COALESCE_MAX_BYTES,
    DEFAULT_HOT_OPFS_RPF_ALLOWLIST,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITES,
    DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES,
    DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY,
    DEFAULT_OPFS_L2_MAX_BYTES,
    IoOpfsStore,
    ImmutableHttpfsCache,
    PreloadedPgimHandoffStore,
    IoWorkerController,
    createIoWorkerHandler,
    coalesceBatchReadRequests,
    collectTransferableBuffers,
    resolveHttpfsRoute,
    normalizeDumpEndpoint,
    resolveDumpConfig,
    isDumpVirtualPath,
    resolveDumpWriteRoute,
    createSlabCacheTuningProfile,
    isImmutableHttpfsPath,
    isBcpackTablesPath,
    sanitizeBcpackTablesPath,
    isWholeFileBufferedPath,
    isVideoStreamPath,
    buildFileFingerprint,
    normalizeOpfsL2Path,
    isHotOpfsL2Path,
    isWorldStreamingOpfsL2Path,
    computeOpfsL2BudgetFromQuota,
    opfsL2RangeFileName,
    parseContentRangeHeader,
    isRpfVirtualPath,
    parseRpfVirtualPath,
    emptyStats,
    emptyRangeCacheStats,
    emptyImmutableCacheStats,
    emptyWholeFileCacheStats,
    emptyMailboxStats,
    emptyDumpWriteStats,
    emptyStreamingStats,
    emptySchedulerStats,
    getDefaultController: () => defaultController,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IoWorker = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})();
