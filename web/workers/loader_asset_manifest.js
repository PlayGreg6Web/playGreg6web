'use strict';

// Bootset/manifest/PGIM/side-module loading, Wasm wire-byte memory hygiene,
// HTTPFS/prewarm orchestration, and MEMFS asset hydration/persistence helpers
// extracted from web/loader.js (Issue #2337).
//
// Dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_asset_manifest.js')` -> `globalThis.PlayGta6LoaderAssetManifest`)
// and Node.js CommonJS (`module.exports`).

(function initPlayGta6LoaderAssetManifest(root) {
  const DEFAULT_HTTPFS_MAILBOX_LANES = 16;
  const DEFAULT_GUEST_MANIFEST_RELATIVE = './dist/guest_manifest.json';
  const V8_SIDE_MODULE_CAP_BYTES = 1024 * 1024 * 1024;
  const V8_SIDE_MODULE_WARN_RATIO = 0.85;
  const GUEST_SIDE_MODULE_BASENAME_RE = /^guest_part_\d+\.wasm$/i;
  const DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES = 64 * 1024 * 1024;
  const DEFAULT_MEMFS_PIPELINE_DUMP_DIR = '/pg6_dump';
  const DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT = '/__pg6_dump/';
  const DEFAULT_MEMFS_PIPELINE_DUMP_INTERVAL_MS = 3000;
  const DEFAULT_MEMFS_PIPELINE_DUMP_MAX_CONCURRENT_UPLOADS = 4;
  const MAX_MEMFS_DUMP_WALK_DEPTH = 16;
  const DEFAULT_SAVE_SYNC_INTERVAL_MS = 2000;
  const DEFAULT_SAVE_ROOT = '/userdata/saves';
  const USERDATA_ROOT_PREFIX = '/userdata/';
  const MAX_SAVE_SYNC_WALK_DEPTH = 16;
  const MAX_WASM_CSTRING_BYTES = 1024 * 1024;
  const FLUSH_PIPELINE_DUMPS_MESSAGE_TYPE = 'flush-pipeline-dumps';
  const FLUSH_PIPELINE_DUMP_MESSAGE_TYPE = 'flush-pipeline-dump';
  const PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE = 'pipeline-dumps-flushed';
  const FLUSH_USERDATA_MESSAGE_TYPE = 'flush-userdata';
  const USERDATA_FLUSHED_MESSAGE_TYPE = 'userdata-flushed';
  const FALLBACK_BOOT_INIT_FORWARD_KEYS = Object.freeze([
    'shaderPackUrl',
    'reflectionManifestUrl',
    'pgimUrl',
    'bootBase',
    'gameBase',
    'programManifestUrl',
    'opfsL2Enabled',
  ]);
  const MAX_RESOLVED_URL_CACHE = 256;
  const MAX_NORMALIZED_KEY_CACHE = 256;
  const LOW_RAM_IO_SLAB_MAX_BYTES = 64 * 1024 * 1024;
  const MIN_IO_SLAB_SIZE_BYTES = 64 * 1024;
  const MAX_IO_SLAB_SIZE_BYTES = 16 * 1024 * 1024;
  const MAX_IO_SLAB_CACHE_BYTES = 256 * 1024 * 1024;
  const MAX_IO_SLAB_PREFETCH_AHEAD = 8;
  const MAX_IO_CONCURRENT_SLAB_FETCHES = 16;
  const MAX_IO_SEQUENTIAL_THRESHOLD_READS = 64;
  const MAX_IO_OPFS_L2_CAP_BYTES = 2 * 1024 * 1024 * 1024;
  const ALLOWED_MEMORY_PROFILES = new Set([
    'default',
    'balanced',
    'high',
    'low',
    'low-ram',
    '16gb',
  ]);
  const LOW_RAM_MEMORY_PROFILES = new Set(['low', 'low-ram', '16gb']);
  const ALLOWED_SLAB_PROFILES = new Set(['default', 'fast-boot', 'video4k', 'low-memory']);
  const ALLOWED_PERF_PROFILES = new Set(['auto', 'low', 'balanced', 'high', 'default']);
  const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
  const EMPTY_OBJ = Object.freeze({});
  const NOOP_FALSE = () => false;
  const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;
  const SCHEME_PREFIX_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;
  const ALLOWED_HTTP_SCHEME_RE = /^https?:/i;
  const WINDOWS_DRIVE_RE = /^[A-Za-z]:[\\/]/;
  const WASM_EXT_RE = /\.wasm$/i;
  const SCRIPT_EXT_RE = /\.m?js$/i;
  const ENCODED_DOTDOT_RE = /%2e%2e/i;
  const TRAILING_SLASH_RE = /\/+$/;
  const LEADING_SLASH_RE = /^\/+/;
  const WIRE_PLAIN_MAP_PREFIX_RE =
    /(?:preloadedBuffers|guestModuleBytes|sideModuleBytes|sidecars|modulesByName)$/i;
  const FS_EEXIST_RE = /EEXIST|File exists/i;
  const FS_ENOENT_RE = /ENOENT|No such file/i;
  const _resolvedUrlCache = new Map();
  let _resolvedUrlCacheHits = 0;
  let _resolvedUrlCacheMisses = 0;
  const _ioMailboxStateScratch = { mailboxAttached: false, mailboxLanes: 0 };
  const utf8Decoder =
    typeof TextDecoder === 'function' ? new TextDecoder('utf-8', { fatal: false }) : null;
  const utf8Encoder = typeof TextEncoder === 'function' ? new TextEncoder() : null;

  function safeRequire(id) {
    try {
      return require(id);
    } catch {
      return null;
    }
  }

  // Optional sibling module resolution (works in classic Workers, Node CommonJS, and isolated VMs).
  const nodeEnvHelpers = typeof require === 'function' ? safeRequire('./loader_env_helpers.js') : null;
  const nodeFaultDiag =
    typeof require === 'function' ? safeRequire('./loader_fault_diagnostics.js') : null;
  const nodeHttpfsMailbox = typeof require === 'function' ? safeRequire('./httpfs_mailbox.js') : null;
  const nodePrewarmBridge = typeof require === 'function' ? safeRequire('./prewarm_bridge.js') : null;

  function getEnvHelpers() {
    return (root && root.PlayGta6LoaderEnvHelpers) || nodeEnvHelpers || null;
  }

  function getFaultDiag() {
    return (root && root.PlayGta6LoaderFaultDiagnostics) || nodeFaultDiag || null;
  }

  function getHttpfsMailbox() {
    return (root && root.PlayGta6HttpfsMailbox) || nodeHttpfsMailbox || null;
  }

  function getPrewarmBridge() {
    return (root && root.PlayGta6PrewarmBridge) || nodePrewarmBridge || null;
  }

  let coordinatorDefaults = {
    getIoWorkerState: null,
    getPostToMain: null,
    postProgress: null,
  };

  function bindCoordinatorDefaults(defaults) {
    if (!defaults || typeof defaults !== 'object') {
      coordinatorDefaults = { getIoWorkerState: null, getPostToMain: null, postProgress: null };
      return;
    }
    coordinatorDefaults = Object.assign({}, coordinatorDefaults, defaults);
  }

  // Local helper bridges with standalone fallbacks when sibling modules are absent.
  function normalizeHttpfsMailboxLanes(value, fallback = DEFAULT_HTTPFS_MAILBOX_LANES) {
    const env = getEnvHelpers();
    if (env && typeof env.normalizeHttpfsMailboxLanes === 'function') {
      return env.normalizeHttpfsMailboxLanes(value, fallback);
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed >= 1 ? Math.floor(parsed) : fallback;
  }

  function collectBootBridgeInitFields(src) {
    const env = getEnvHelpers();
    if (env && typeof env.collectBootBridgeInitFields === 'function') {
      return env.collectBootBridgeInitFields(src);
    }
    const extra = {};
    if (src && typeof src === 'object') {
      for (let i = 0; i < FALLBACK_BOOT_INIT_FORWARD_KEYS.length; i += 1) {
        const key = FALLBACK_BOOT_INIT_FORWARD_KEYS[i];
        if (src[key] !== undefined) extra[key] = src[key];
      }
    }
    return extra;
  }

  function isSharedArrayBuffer(value) {
    if (!value || typeof value !== 'object') {
      return false;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) {
      return true;
    }
    if (value instanceof ArrayBuffer) {
      return false;
    }
    return Object.prototype.toString.call(value) === '[object SharedArrayBuffer]';
  }

  function isTransferableArrayBuffer(value) {
    if (!value || typeof value !== 'object') {
      return false;
    }
    if (value instanceof ArrayBuffer) {
      return true;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) {
      return false;
    }
    return Object.prototype.toString.call(value) === '[object ArrayBuffer]';
  }

  function toTransferableArrayBuffer(bytes) {
    if (!bytes) return null;
    if (isTransferableArrayBuffer(bytes)) return bytes.detached ? null : bytes;
    if (ArrayBuffer.isView(bytes)) {
      const buf = bytes.buffer;
      if (buf && buf.detached) return null;
      if (
        isTransferableArrayBuffer(buf) &&
        bytes.byteOffset === 0 &&
        bytes.byteLength === buf.byteLength
      ) {
        return buf;
      }
      const copy = new Uint8Array(bytes.byteLength);
      if (bytes.byteLength > 0) copy.set(new Uint8Array(buf, bytes.byteOffset, bytes.byteLength));
      return copy.buffer;
    }
    if (isSharedArrayBuffer(bytes)) {
      const copy = new Uint8Array(bytes.byteLength);
      if (bytes.byteLength > 0) copy.set(new Uint8Array(bytes));
      return copy.buffer;
    }
    return null;
  }

  function ptrToNumber(value, label = 'pointer') {
    if (typeof value === 'bigint') {
      if (value < 0n || value > MAX_SAFE_BIGINT) {
        throw new RangeError(`${label} out of addressable range: ${value}`);
      }
      return Number(value);
    }
    if (typeof value === 'number' && Number.isInteger(value) && value >= 0) {
      return value;
    }
    throw new TypeError(`${label} must be a BigInt or Number`);
  }

  function resolveBuffer(memoryOrBuffer) {
    if (!memoryOrBuffer) return null;
    if (memoryOrBuffer.buffer) return memoryOrBuffer.buffer;
    if (memoryOrBuffer instanceof ArrayBuffer) return memoryOrBuffer;
    if (typeof SharedArrayBuffer !== 'undefined' && memoryOrBuffer instanceof SharedArrayBuffer) {
      return memoryOrBuffer;
    }
    return null;
  }

  function resolveRuntimeMemoryBuffer(mod, explicitMemory) {
    const direct = resolveBuffer(explicitMemory);
    if (direct) return direct;
    if (!mod || typeof mod !== 'object') return null;
    let buf = resolveBuffer(mod.wasmMemory);
    if (buf) return buf;
    buf = resolveBuffer(mod.memory);
    if (buf) return buf;
    if (mod.HEAPU8) {
      buf = resolveBuffer(mod.HEAPU8.buffer);
      if (buf) return buf;
    }
    if (mod.HEAP32) {
      buf = resolveBuffer(mod.HEAP32.buffer);
      if (buf) return buf;
    }
    if (mod.HEAPF32) {
      buf = resolveBuffer(mod.HEAPF32.buffer);
      if (buf) return buf;
    }
    if (mod.asm) {
      buf = resolveBuffer(mod.asm.memory);
      if (buf) return buf;
    }
    if (mod.wasmExports) {
      buf = resolveBuffer(mod.wasmExports.memory);
      if (buf) return buf;
    }
    return null;
  }

  function toNonNegativeInt(value, fallback = 0) {
    const fd = getFaultDiag();
    if (fd && typeof fd.toNonNegativeInt === 'function') {
      return fd.toNonNegativeInt(value, fallback);
    }
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
  }

  function toOptionalNonNegativeInt(value) {
    const env = getEnvHelpers();
    if (env && typeof env.toOptionalNonNegativeInt === 'function') {
      return env.toOptionalNonNegativeInt(value);
    }
    if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
      return null;
    }
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : null;
  }

  function toSafeIoNonNegInt(val, fallback = 0) {
    const fd = getFaultDiag();
    if (fd && typeof fd.toSafeIoNonNegInt === 'function') {
      return fd.toSafeIoNonNegInt(val, fallback);
    }
    const n = Number(val);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
  }

  function sanitizeIoWorkerStats(rawStats, mailboxState = null) {
    const fd = getFaultDiag();
    if (fd && typeof fd.sanitizeIoWorkerStats === 'function') {
      return fd.sanitizeIoWorkerStats(rawStats, mailboxState);
    }
    const src = rawStats && typeof rawStats === 'object' ? rawStats : EMPTY_OBJ;
    const mb = mailboxState && typeof mailboxState === 'object' ? mailboxState : EMPTY_OBJ;
    return Object.assign({}, src, {
      mailboxAttached: Boolean(
        mb.mailboxAttached !== undefined ? mb.mailboxAttached : src.mailboxAttached,
      ),
      mailboxLanes: toSafeIoNonNegInt(
        mb.mailboxLanes !== undefined ? mb.mailboxLanes : src.mailboxLanes,
        0,
      ),
    });
  }

  function stripQueryAndHash(str) {
    const q = str.indexOf('?');
    const h = str.indexOf('#');
    let end = str.length;
    if (q !== -1 && q < end) end = q;
    if (h !== -1 && h < end) end = h;
    return end === str.length ? str : str.slice(0, end);
  }

  /**
   * Strict URL / relative asset-path sanitizer. Rejects host filesystem paths (`file://`,
   * Windows drive letters, UNC paths, backslashes), dangerous schemes (`javascript:`, `data:`),
   * protocol-relative URLs (`//...`), control characters, and `..` directory traversals.
   *
   * @param {string} rawUrl
   * @param {{ requiredExtRe?: RegExp | null, allowBlob?: boolean }} [options]
   * @returns {string | null}
   */
  function sanitizeAssetUrl(rawUrl, options = null) {
    if (typeof rawUrl !== 'string') {
      return null;
    }
    const trimmed = rawUrl.trim();
    if (
      trimmed.length === 0 ||
      trimmed.includes('\\') ||
      trimmed.includes('\0') ||
      CONTROL_CHAR_RE.test(trimmed) ||
      WINDOWS_DRIVE_RE.test(trimmed) ||
      trimmed.startsWith('//')
    ) {
      return null;
    }
    const withoutQuery = stripQueryAndHash(trimmed);
    if (ENCODED_DOTDOT_RE.test(withoutQuery)) {
      return null;
    }
    if (options && options.requiredExtRe && !options.requiredExtRe.test(withoutQuery)) {
      return null;
    }
    if (SCHEME_PREFIX_RE.test(trimmed)) {
      const allowedScheme =
        ALLOWED_HTTP_SCHEME_RE.test(trimmed) ||
        Boolean(options && options.allowBlob === true && /^blob:/i.test(trimmed));
      if (!allowedScheme) {
        return null;
      }
      if (typeof URL === 'function') {
        try {
          const parsed = new URL(trimmed);
          const segs = parsed.pathname.split('/');
          for (let i = 0; i < segs.length; i += 1) {
            if (segs[i] === '..') {
              return null;
            }
          }
        } catch {
          return null;
        }
      }
      return trimmed;
    }
    const segments = withoutQuery.replace(LEADING_SLASH_RE, '').split('/');
    for (let i = 0; i < segments.length; i += 1) {
      if (segments[i] === '..') {
        return null;
      }
    }
    return trimmed;
  }

  function extractWasmBasename(value) {
    const env = getEnvHelpers();
    if (env && typeof env.extractWasmBasename === 'function') {
      return env.extractWasmBasename(value);
    }
    if (typeof value !== 'string' || value.length === 0) return '';
    const clean = stripQueryAndHash(value);
    const slashIdx = clean.lastIndexOf('/');
    const bslashIdx = clean.lastIndexOf('\\');
    const idx = slashIdx > bslashIdx ? slashIdx : bslashIdx;
    const base = idx >= 0 ? clean.slice(idx + 1) : clean;
    if (!base || base === '.' || base === '..' || CONTROL_CHAR_RE.test(base)) {
      return '';
    }
    return base;
  }

  function extractSideModuleEntryUrl(entry) {
    const env = getEnvHelpers();
    if (env && typeof env.extractSideModuleEntryUrl === 'function') {
      return env.extractSideModuleEntryUrl(entry);
    }
    let cand = null;
    if (typeof entry === 'string') {
      cand = entry;
    } else if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
      cand =
        entry.url !== undefined
          ? entry.url
          : entry.path !== undefined
            ? entry.path
            : entry.name !== undefined
              ? entry.name
              : entry.file;
    }
    return sanitizeAssetUrl(cand, { requiredExtRe: WASM_EXT_RE });
  }

  function resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase) {
    if (typeof file !== 'string') return '';
    const cacheKey = `${file}\0${typeof runtimeScriptUrl === 'string' ? runtimeScriptUrl : ''}\0${
      typeof locateFileBase === 'string' ? locateFileBase : ''
    }`;
    const cached = _resolvedUrlCache.get(cacheKey);
    if (cached !== undefined) {
      _resolvedUrlCacheHits += 1;
      if (_resolvedUrlCache.size >= MAX_RESOLVED_URL_CACHE) {
        _resolvedUrlCache.delete(cacheKey);
        _resolvedUrlCache.set(cacheKey, cached);
      }
      return cached;
    }
    _resolvedUrlCacheMisses += 1;

    const cleanFile = sanitizeAssetUrl(file);
    if (!cleanFile) {
      return '';
    }

    const env = getEnvHelpers();
    let resolved;
    if (env && typeof env.resolveSideModuleUrl === 'function') {
      resolved = env.resolveSideModuleUrl(cleanFile, runtimeScriptUrl, locateFileBase);
    } else if (SCHEME_PREFIX_RE.test(cleanFile)) {
      resolved = cleanFile;
    } else {
      const rawBase =
        typeof locateFileBase === 'string' && locateFileBase.trim()
          ? locateFileBase.trim()
          : runtimeScriptUrl;
      const safeBase = typeof rawBase === 'string' ? sanitizeAssetUrl(rawBase) : null;
      if (safeBase && typeof URL === 'function') {
        try {
          resolved = new URL(cleanFile, safeBase).href;
        } catch {
          resolved = cleanFile;
        }
      } else {
        resolved = cleanFile;
      }
    }

    if (typeof resolved === 'string' && resolved.length > 0) {
      if (_resolvedUrlCache.size >= MAX_RESOLVED_URL_CACHE) {
        const oldestKey = _resolvedUrlCache.keys().next().value;
        _resolvedUrlCache.delete(oldestKey);
      }
      _resolvedUrlCache.set(cacheKey, resolved);
    }
    return resolved || '';
  }

  function normalizeIndirectDispatchMode(raw) {
    const env = getEnvHelpers();
    if (env && typeof env.normalizeIndirectDispatchMode === 'function') {
      return env.normalizeIndirectDispatchMode(raw);
    }
    return typeof raw === 'string' && raw.trim().toLowerCase() === 'shard' ? 'shard' : 'table';
  }

  function parseGuestManifest(rawManifest) {
    const env = getEnvHelpers();
    if (env && typeof env.parseGuestManifest === 'function') {
      return env.parseGuestManifest(rawManifest);
    }
    let obj = rawManifest;
    if (typeof obj === 'string') {
      try {
        obj = JSON.parse(obj);
      } catch {
        return null;
      }
    }
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
    const rawList = Array.isArray(obj.side_modules)
      ? obj.side_modules
      : Array.isArray(obj.sideModules)
        ? obj.sideModules
        : null;
    const sideModules = [];
    if (rawList !== null) {
      const seenSideModules = new Set();
      for (let i = 0; i < rawList.length; i += 1) {
        const u = extractSideModuleEntryUrl(rawList[i]);
        if (u && !seenSideModules.has(u)) {
          seenSideModules.add(u);
          sideModules.push(u);
        }
      }
    }
    const rawMetrics = obj.wasm_metrics || obj.wasmMetrics || null;
    let wasmMetrics = null;
    if (rawMetrics && typeof rawMetrics === 'object' && !Array.isArray(rawMetrics)) {
      wasmMetrics = {};
      for (const k in rawMetrics) {
        if (!Object.prototype.hasOwnProperty.call(rawMetrics, k)) continue;
        const val = toOptionalNonNegativeInt(rawMetrics[k]);
        if (val !== null) {
          wasmMetrics[k] = val;
        }
      }
      if (
        wasmMetrics.total_table_size !== undefined &&
        wasmMetrics.totalTableSize === undefined
      ) {
        wasmMetrics.totalTableSize = wasmMetrics.total_table_size;
      }
    }
    const rawRuntimeScript = obj.runtime_script_url || obj.runtimeScriptUrl;
    const runtimeScriptUrl =
      typeof rawRuntimeScript === 'string'
        ? sanitizeAssetUrl(rawRuntimeScript, { requiredExtRe: SCRIPT_EXT_RE })
        : null;
    return {
      indirectDispatch: normalizeIndirectDispatchMode(obj.indirect_dispatch || obj.indirectDispatch),
      sideModules,
      sideModuleCount: sideModules.length,
      wasmMetrics,
      maxConcurrentPthreadLoads: toOptionalNonNegativeInt(
        obj.max_concurrent_pthread_loads ?? obj.maxConcurrentPthreadLoads,
      ),
      runtimeScriptUrl,
    };
  }

  function evaluateV8SideModuleBudget(input, options = {}) {
    const env = getEnvHelpers();
    if (env && typeof env.evaluateV8SideModuleBudget === 'function') {
      return env.evaluateV8SideModuleBudget(input, options);
    }
    let largest = 0;
    let largestName = null;
    if (input instanceof Map) {
      input.forEach((bytes, name) => {
        const n = toNonNegativeInt(bytes, 0);
        if (n > largest) {
          largest = n;
          largestName = extractWasmBasename(String(name)) || String(name);
        }
      });
    } else if (input && typeof input === 'object') {
      const list = Array.isArray(input)
        ? input
        : Array.isArray(input.side_modules)
          ? input.side_modules
          : Array.isArray(input.sideModules)
            ? input.sideModules
            : [];
      for (let i = 0; i < list.length; i += 1) {
        const item = list[i];
        if (item && typeof item === 'object') {
          const n = toNonNegativeInt(item.wasm_bytes ?? item.byteLength ?? item.size ?? item.bytes, 0);
          if (n > largest) {
            largest = n;
            largestName = extractWasmBasename(String(item.path || item.url || item.name || '')) || null;
          }
        }
      }
    }
    return {
      v8SideModuleCapBytes: V8_SIDE_MODULE_CAP_BYTES,
      largestSideModuleBytes: largest,
      largestSideModuleName: largestName,
      sideModuleHeadroomBytes: Math.max(0, V8_SIDE_MODULE_CAP_BYTES - largest),
      nearCapWarning: largest >= Math.floor(V8_SIDE_MODULE_CAP_BYTES * V8_SIDE_MODULE_WARN_RATIO),
      exceedsCap: largest > V8_SIDE_MODULE_CAP_BYTES,
      warnings: [],
    };
  }

  function resolveDumpPipelinesEnabled(options = {}) {
    const env = getEnvHelpers();
    if (env && typeof env.resolveDumpPipelinesEnabled === 'function') {
      return env.resolveDumpPipelinesEnabled(options);
    }
    return Boolean(options && options.dumpPipelines === true);
  }

  function hasControlChar(str) {
    const env = getEnvHelpers();
    if (env && typeof env.hasControlChar === 'function') {
      return env.hasControlChar(str);
    }
    return CONTROL_CHAR_RE.test(str);
  }

  function normalizeMemfsDumpDir(rawDir) {
    const env = getEnvHelpers();
    if (env && typeof env.normalizeMemfsDumpDir === 'function') {
      return env.normalizeMemfsDumpDir(rawDir);
    }
    if (typeof rawDir !== 'string') return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
    const trimmed = rawDir.trim().replace(TRAILING_SLASH_RE, '');
    if (
      !trimmed ||
      !trimmed.startsWith('/') ||
      trimmed.startsWith('//') ||
      trimmed.includes('..') ||
      trimmed.includes('\\') ||
      trimmed.includes(':') ||
      hasControlChar(trimmed)
    ) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
    }
    return trimmed;
  }

  function normalizeDumpEndpoint(rawEndpoint) {
    const env = getEnvHelpers();
    if (env && typeof env.normalizeDumpEndpoint === 'function') {
      return env.normalizeDumpEndpoint(rawEndpoint);
    }
    if (typeof rawEndpoint !== 'string') return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
    const trimmed = rawEndpoint.trim();
    if (
      !trimmed ||
      !trimmed.startsWith('/') ||
      trimmed.startsWith('//') ||
      trimmed.includes('..') ||
      trimmed.includes('\\') ||
      trimmed.includes(':') ||
      trimmed.includes('?') ||
      trimmed.includes('#') ||
      hasControlChar(trimmed)
    ) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
    }
    return trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
  }

  function sanitizeDumpRelPath(relPath) {
    const env = getEnvHelpers();
    if (env && typeof env.sanitizeDumpRelPath === 'function') {
      return env.sanitizeDumpRelPath(relPath);
    }
    if (typeof relPath !== 'string') return null;
    const trimmed = relPath.trim();
    if (
      !trimmed ||
      trimmed.startsWith('/') ||
      trimmed.includes('\\') ||
      trimmed.includes(':') ||
      trimmed.includes('?') ||
      trimmed.includes('#') ||
      hasControlChar(trimmed)
    ) {
      return null;
    }
    const segs = trimmed.split('/');
    for (let i = 0; i < segs.length; i += 1) {
      if (!segs[i] || segs[i] === '.' || segs[i] === '..') return null;
    }
    return segs.join('/');
  }

  function clearCaches() {
    _resolvedUrlCache.clear();
    _resolvedUrlCacheHits = 0;
    _resolvedUrlCacheMisses = 0;
    _ioMailboxStateScratch.mailboxAttached = false;
    _ioMailboxStateScratch.mailboxLanes = 0;
  }

  function getCacheStats() {
    return {
      resolvedUrlCacheSize: _resolvedUrlCache.size,
      maxResolvedUrlCacheSize: MAX_RESOLVED_URL_CACHE,
      resolvedUrlCacheHits: _resolvedUrlCacheHits,
      resolvedUrlCacheMisses: _resolvedUrlCacheMisses,
    };
  }

  // ---------------------------------------------------------------------------
  // HTTPFS mailbox pool allocation
  // ---------------------------------------------------------------------------
  function allocateHttpfsMailboxPool(
    lanes = DEFAULT_HTTPFS_MAILBOX_LANES,
    mailboxApi = getHttpfsMailbox(),
  ) {
    if (typeof SharedArrayBuffer === 'undefined' || !mailboxApi) {
      return { sab: null, sabs: [], lanes: 0 };
    }
    const requestedLanes = normalizeHttpfsMailboxLanes(lanes, DEFAULT_HTTPFS_MAILBOX_LANES);
    const maxSlots =
      Number.isInteger(mailboxApi.HTTPFS_MAX_PIPELINE_SLOTS) &&
      mailboxApi.HTTPFS_MAX_PIPELINE_SLOTS >= 1
        ? mailboxApi.HTTPFS_MAX_PIPELINE_SLOTS
        : 16;
    const targetLanes = Math.min(requestedLanes, maxSlots);

    if (targetLanes > 1 && typeof mailboxApi.createHttpfsMailboxPool === 'function') {
      const sabs = mailboxApi.createHttpfsMailboxPool(targetLanes);
      if (Array.isArray(sabs) && sabs.length > 0) {
        return {
          sab: sabs[0] || null,
          sabs: sabs.slice(),
          lanes: sabs.length,
        };
      }
    }
    if (typeof mailboxApi.createHttpfsMailboxBuffer === 'function') {
      const sab = mailboxApi.createHttpfsMailboxBuffer();
      return {
        sab,
        sabs: sab ? [sab] : [],
        lanes: sab ? 1 : 0,
      };
    }
    return { sab: null, sabs: [], lanes: 0 };
  }

  function clampOptionalBoundedInt(value, min, max, allowZero = false) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return null;
    }
    const floored = Math.floor(value);
    if (floored < 0 || (!allowZero && floored === 0)) {
      return null;
    }
    if (floored < min) return min;
    if (floored > max) return max;
    return floored;
  }

  function sanitizeIoPerfProfileOption(rawProfile) {
    if (typeof rawProfile === 'string') {
      const key = rawProfile.trim().toLowerCase();
      return ALLOWED_PERF_PROFILES.has(key) ? key : null;
    }
    if (!rawProfile || typeof rawProfile !== 'object' || Array.isArray(rawProfile)) {
      return null;
    }
    const out = {};
    let hasField = false;
    const rawName =
      typeof rawProfile.name === 'string'
        ? rawProfile.name.trim().toLowerCase()
        : typeof rawProfile.preset === 'string'
          ? rawProfile.preset.trim().toLowerCase()
          : '';
    if (rawName && ALLOWED_PERF_PROFILES.has(rawName)) {
      out.name = rawName;
      hasField = true;
    }
    const rawSlabBytes =
      rawProfile.ioSlabCacheBytes !== undefined
        ? rawProfile.ioSlabCacheBytes
        : rawProfile.slabCacheBytes !== undefined
          ? rawProfile.slabCacheBytes
          : rawProfile.slabMaxBytes;
    const clampedSlabBytes = clampOptionalBoundedInt(
      rawSlabBytes,
      0,
      MAX_IO_SLAB_CACHE_BYTES,
      true,
    );
    if (clampedSlabBytes !== null) {
      out.ioSlabCacheBytes = clampedSlabBytes;
      hasField = true;
    }
    const rawLanes =
      rawProfile.ioMaxConcurrentLanes !== undefined
        ? rawProfile.ioMaxConcurrentLanes
        : rawProfile.maxConcurrentLanes !== undefined
          ? rawProfile.maxConcurrentLanes
          : rawProfile.maxConcurrentSlabFetches;
    const clampedLanes = clampOptionalBoundedInt(
      rawLanes,
      1,
      MAX_IO_CONCURRENT_SLAB_FETCHES,
      false,
    );
    if (clampedLanes !== null) {
      out.ioMaxConcurrentLanes = clampedLanes;
      hasField = true;
    }
    return hasField ? out : null;
  }

  // ---------------------------------------------------------------------------
  // Worker boot init payloads & zero-copy transfer lists (PGIM / shaderPack)
  // ---------------------------------------------------------------------------
  function createWorkerBootInitPayloads(msg = {}) {
    const safeMsg = msg && typeof msg === 'object' ? msg : EMPTY_OBJ;
    const bootFields = collectBootBridgeInitFields(safeMsg);
    // Wave-5 (#663, #1077): Enable lightweight resource creation-packet replay by default so
    // W100/W104 device-lost recovery restores buffers/textures/layouts/pipelines/bindGroups,
    // while keeping W345's 64 MiB WriteBuffer shadow-copy memcpy disabled by default in live runs.
    const enableResourceReplay =
      typeof safeMsg.enableResourceReplay === 'boolean' ? safeMsg.enableResourceReplay : true;
    const enableShadowBufferReplay =
      typeof safeMsg.enableShadowBufferReplay === 'boolean'
        ? safeMsg.enableShadowBufferReplay
        : false;
    const gpuExtra = {};
    let normalizedMemoryProfile = null;
    if (typeof safeMsg.memoryProfile === 'string') {
      const profile = safeMsg.memoryProfile.trim().toLowerCase();
      if (ALLOWED_MEMORY_PROFILES.has(profile)) {
        gpuExtra.memoryProfile = profile;
        normalizedMemoryProfile = profile;
      }
    }
    if (
      typeof safeMsg.devicePixelRatio === 'number' &&
      Number.isFinite(safeMsg.devicePixelRatio) &&
      safeMsg.devicePixelRatio > 0
    ) {
      gpuExtra.devicePixelRatio = safeMsg.devicePixelRatio;
    }
    if (
      safeMsg.swapchainOptions &&
      typeof safeMsg.swapchainOptions === 'object' &&
      !Array.isArray(safeMsg.swapchainOptions)
    ) {
      gpuExtra.swapchainOptions = Object.assign({}, safeMsg.swapchainOptions);
    }
    if (typeof safeMsg.requireNonBlackFrame === 'boolean') {
      gpuExtra.requireNonBlackFrame = safeMsg.requireNonBlackFrame;
    }
    if (
      typeof safeMsg.swapchainProbeTimeoutMs === 'number' &&
      Number.isFinite(safeMsg.swapchainProbeTimeoutMs) &&
      safeMsg.swapchainProbeTimeoutMs >= 0
    ) {
      gpuExtra.swapchainProbeTimeoutMs = Math.floor(safeMsg.swapchainProbeTimeoutMs);
    }
    if (
      typeof safeMsg.gpuStallWarnMs === 'number' &&
      Number.isFinite(safeMsg.gpuStallWarnMs) &&
      safeMsg.gpuStallWarnMs >= 0
    ) {
      gpuExtra.gpuStallWarnMs = safeMsg.gpuStallWarnMs;
    }

    // Wave-5 (#663, #1077, #2598): Always forward auto-Range shader streaming threshold
    // (64 MiB default, or explicit positive streamThresholdBytes) whenever shaderPackUrl is present.
    // Preserves caller-selected shaderPackUrl (e.g. merged.wgsl.pack) without overriding it.
    const hasShaderPackUrl =
      typeof bootFields.shaderPackUrl === 'string' && bootFields.shaderPackUrl.trim().length > 0;
    const explicitThresholdBytes =
      typeof safeMsg.streamThresholdBytes === 'number' &&
      Number.isInteger(safeMsg.streamThresholdBytes) &&
      safeMsg.streamThresholdBytes > 0
        ? safeMsg.streamThresholdBytes
        : null;
    if (explicitThresholdBytes !== null || hasShaderPackUrl) {
      gpuExtra.streamThresholdBytes =
        explicitThresholdBytes !== null
          ? explicitThresholdBytes
          : DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES;
    }

    const adaptiveSlabSizing =
      safeMsg.adaptiveSlabSizing !== undefined ? Boolean(safeMsg.adaptiveSlabSizing) : true;
    const ioInit = Object.assign(
      { init: true, dataBase: safeMsg.dataBase, adaptiveSlabSizing },
      bootFields,
    );

    // Bounded IO RAM & adaptive-slab configuration forwarded to io_worker / io_range_cache.
    const rawSlabMaxBytes =
      safeMsg.slabMaxBytes !== undefined ? safeMsg.slabMaxBytes : safeMsg.maxRamCacheBytes;
    const clampedSlabMaxBytes = clampOptionalBoundedInt(
      rawSlabMaxBytes,
      0,
      MAX_IO_SLAB_CACHE_BYTES,
      true,
    );
    if (clampedSlabMaxBytes !== null) {
      ioInit.slabMaxBytes = clampedSlabMaxBytes;
    } else if (
      normalizedMemoryProfile !== null &&
      LOW_RAM_MEMORY_PROFILES.has(normalizedMemoryProfile)
    ) {
      ioInit.slabMaxBytes = LOW_RAM_IO_SLAB_MAX_BYTES;
    }
    const clampedChunkMaxBytes = clampOptionalBoundedInt(
      safeMsg.immutableCacheMaxBytes,
      0,
      MAX_IO_SLAB_CACHE_BYTES,
      true,
    );
    if (clampedChunkMaxBytes !== null) {
      ioInit.immutableCacheMaxBytes = clampedChunkMaxBytes;
    }
    const clampedSlabSize = clampOptionalBoundedInt(
      safeMsg.slabSize,
      MIN_IO_SLAB_SIZE_BYTES,
      MAX_IO_SLAB_SIZE_BYTES,
      false,
    );
    if (clampedSlabSize !== null) {
      ioInit.slabSize = clampedSlabSize;
    }
    if (typeof safeMsg.slabProfile === 'string') {
      const normSlabProfile = safeMsg.slabProfile.trim().toLowerCase();
      if (ALLOWED_SLAB_PROFILES.has(normSlabProfile)) {
        ioInit.slabProfile = normSlabProfile;
      }
    }
    if (typeof safeMsg.slabCacheEnabled === 'boolean') {
      ioInit.slabCacheEnabled = safeMsg.slabCacheEnabled;
    }
    const clampedPrefetch = clampOptionalBoundedInt(
      safeMsg.prefetchAheadSlabs,
      0,
      MAX_IO_SLAB_PREFETCH_AHEAD,
      true,
    );
    if (clampedPrefetch !== null) {
      ioInit.prefetchAheadSlabs = clampedPrefetch;
    }
    const clampedConcurrentSlabs = clampOptionalBoundedInt(
      safeMsg.maxConcurrentSlabFetches,
      1,
      MAX_IO_CONCURRENT_SLAB_FETCHES,
      false,
    );
    if (clampedConcurrentSlabs !== null) {
      ioInit.maxConcurrentSlabFetches = clampedConcurrentSlabs;
    }
    const clampedSeqThreshold = clampOptionalBoundedInt(
      safeMsg.sequentialThresholdReads,
      1,
      MAX_IO_SEQUENTIAL_THRESHOLD_READS,
      false,
    );
    if (clampedSeqThreshold !== null) {
      ioInit.sequentialThresholdReads = clampedSeqThreshold;
    }
    const clampedOpfsCap = clampOptionalBoundedInt(
      safeMsg.opfsL2MaxBytes,
      0,
      MAX_IO_OPFS_L2_CAP_BYTES,
      true,
    );
    if (clampedOpfsCap !== null) {
      ioInit.opfsL2MaxBytes = clampedOpfsCap;
    }
    if (safeMsg.perfProfile !== undefined) {
      const sanitizedPerfProfile = sanitizeIoPerfProfileOption(safeMsg.perfProfile);
      if (sanitizedPerfProfile !== null) {
        ioInit.perfProfile = sanitizedPerfProfile;
      }
    }

    return {
      ioInit,
      gpuInit: Object.assign(
        {
          init: true,
          canvas: safeMsg.canvas,
          width: safeMsg.width,
          height: safeMsg.height,
          enableResourceReplay,
          enableShadowBufferReplay,
        },
        gpuExtra,
        bootFields,
      ),
    };
  }

  /**
   * Build worker init payloads plus zero-copy transfer lists for any preloaded non-SAB
   * `ArrayBuffer`s (`pgimBuffer`/`pgimBytes` -> `ioWorker`, `shaderPackBuffer`/`shaderPackBytes`
   * -> `gpuWorker`) alongside `msg.canvas`, avoiding structured-clone duplication.
   */
  function createWorkerBootInitPayloadsWithTransfers(msg = {}) {
    const base = createWorkerBootInitPayloads(msg);
    const ioTransferList = [];
    const gpuTransferList = [];
    let seenTransfers = null;

    const tryQueueTransfer = (buf, list) => {
      if (!isTransferableArrayBuffer(buf) || buf.detached || buf.byteLength <= 0) {
        return false;
      }
      if (seenTransfers === null) {
        seenTransfers = new Set();
      } else if (seenTransfers.has(buf)) {
        return false;
      }
      seenTransfers.add(buf);
      list.push(buf);
      return true;
    };

    if (msg && typeof msg === 'object') {
      if (Array.isArray(msg.preloadedPgimEntries) && msg.preloadedPgimEntries.length > 0) {
        const forwardedPgimEntries = [];
        for (let i = 0; i < msg.preloadedPgimEntries.length; i += 1) {
          const entry = msg.preloadedPgimEntries[i];
          if (
            !entry ||
            typeof entry !== 'object' ||
            typeof entry.url !== 'string' ||
            entry.url.length === 0 ||
            entry.versionVerified !== true
          ) {
            continue;
          }
          const rawEntryBuf = entry.buffer !== undefined ? entry.buffer : entry.bytes;
          if (!rawEntryBuf || isSharedArrayBuffer(rawEntryBuf) || (ArrayBuffer.isView(rawEntryBuf) && isSharedArrayBuffer(rawEntryBuf.buffer))) {
            continue;
          }
          const entryBuf = toTransferableArrayBuffer(rawEntryBuf);
          if (entryBuf && !entryBuf.detached && entryBuf.byteLength > 0 && tryQueueTransfer(entryBuf, ioTransferList)) {
            forwardedPgimEntries.push({
              url: entry.url,
              buffer: entryBuf,
              size: entryBuf.byteLength,
              etag: typeof entry.etag === 'string' && entry.etag.length > 0 ? entry.etag : null,
              lastModified:
                typeof entry.lastModified === 'string' && entry.lastModified.length > 0
                  ? entry.lastModified
                  : null,
              versionVerified: true,
              validatorStrength: entry.validatorStrength ?? null,
              versionProvenance: entry.versionProvenance ?? null,
              createdAtMs: entry.createdAtMs ?? null,
            });
          }
        }
        if (forwardedPgimEntries.length > 0) {
          base.ioInit.preloadedPgimEntries = forwardedPgimEntries;
        }
      }

      const rawPgim = msg.pgimBuffer !== undefined && msg.pgimBuffer !== null
        ? msg.pgimBuffer
        : msg.pgimBytes !== undefined && msg.pgimBytes !== null
          ? msg.pgimBytes
          : msg.bundle && msg.bundle.pgim
            ? msg.bundle.pgim.buffer || msg.bundle.pgim.bytes || null
            : null;
      if (rawPgim) {
        if (isSharedArrayBuffer(rawPgim) || (ArrayBuffer.isView(rawPgim) && isSharedArrayBuffer(rawPgim.buffer))) {
          base.ioInit.pgimBuffer = ArrayBuffer.isView(rawPgim) ? rawPgim.buffer : rawPgim;
        } else {
          const pgimBuf = toTransferableArrayBuffer(rawPgim);
          if (pgimBuf && pgimBuf.byteLength > 0) {
            base.ioInit.pgimBuffer = pgimBuf;
            tryQueueTransfer(pgimBuf, ioTransferList);
          }
        }
      }

      const rawShaderPack = msg.shaderPackBuffer !== undefined && msg.shaderPackBuffer !== null
        ? msg.shaderPackBuffer
        : msg.shaderPackBytes !== undefined && msg.shaderPackBytes !== null
          ? msg.shaderPackBytes
          : msg.bundle && msg.bundle.shaderPackBytes
            ? msg.bundle.shaderPackBytes.buffer || msg.bundle.shaderPackBytes.bytes || msg.bundle.shaderPackBytes
            : null;
      if (rawShaderPack) {
        if (
          isSharedArrayBuffer(rawShaderPack) ||
          (ArrayBuffer.isView(rawShaderPack) && isSharedArrayBuffer(rawShaderPack.buffer))
        ) {
          base.gpuInit.shaderPackBuffer = ArrayBuffer.isView(rawShaderPack)
            ? rawShaderPack.buffer
            : rawShaderPack;
        } else {
          const shaderBuf = toTransferableArrayBuffer(rawShaderPack);
          if (shaderBuf && shaderBuf.byteLength > 0) {
            base.gpuInit.shaderPackBuffer = shaderBuf;
            tryQueueTransfer(shaderBuf, gpuTransferList);
          }
        }
      }

      if (msg.canvas) {
        gpuTransferList.unshift(msg.canvas);
      }
    }

    return {
      ioInit: base.ioInit,
      gpuInit: base.gpuInit,
      ioTransferList,
      gpuTransferList,
      transferredArrayBufferCount:
        ioTransferList.length + (msg && msg.canvas ? Math.max(0, gpuTransferList.length - 1) : gpuTransferList.length),
    };
  }

  // ---------------------------------------------------------------------------
  // Guest manifest loading & Emscripten side-module locateFile orchestration
  // ---------------------------------------------------------------------------
  async function loadGuestManifest(options = {}) {
    let url = DEFAULT_GUEST_MANIFEST_RELATIVE;
    if (options && typeof options.url === 'string' && options.url.trim().length > 0) {
      const sanitizedUrl = sanitizeAssetUrl(options.url);
      if (!sanitizedUrl) {
        return null;
      }
      url = sanitizedUrl;
    }
    const fetchFn =
      typeof options.fetchFn === 'function'
        ? options.fetchFn
        : typeof fetch === 'function'
          ? fetch
          : null;
    const onProgress = typeof options.onProgress === 'function' ? options.onProgress : null;
    const reportFn = typeof options.reportFn === 'function' ? options.reportFn : null;

    if (!fetchFn) {
      return null;
    }

    let parsed = null;
    try {
      const resp = await fetchFn(url, { credentials: 'same-origin' });
      if (!resp || resp.ok === false) {
        return null;
      }
      const raw =
        typeof resp.json === 'function'
          ? await resp.json()
          : typeof resp.text === 'function'
            ? await resp.text()
            : null;
      parsed = parseGuestManifest(raw);
      if (parsed && raw) {
        const budget = evaluateV8SideModuleBudget(raw);
        if (budget.largestSideModuleBytes > 0) {
          recordSideModuleByteSize(
            budget.largestSideModuleName || 'guest_part_0.wasm',
            budget.largestSideModuleBytes,
            reportFn,
          );
        }
      }
    } catch {
      return null;
    }

    if (!parsed) {
      return null;
    }

    if (onProgress) {
      try {
        onProgress({
          phase: 'manifest',
          indirectDispatch: parsed.indirectDispatch,
          sideModules: parsed.sideModules.slice(),
          sideModuleCount: parsed.sideModuleCount,
          wasmMetrics: parsed.wasmMetrics ? Object.assign({}, parsed.wasmMetrics) : null,
        });
      } catch {
        // Progress hooks must never fail manifest loading.
      }
    }
    if (reportFn) {
      try {
        const tableSuffix =
          parsed.wasmMetrics && parsed.wasmMetrics.totalTableSize !== undefined
            ? `, table=${parsed.wasmMetrics.totalTableSize}`
            : '';
        reportFn(
          `Guest manifest loaded (dispatch=${parsed.indirectDispatch}, sideModules=${parsed.sideModuleCount}${tableSuffix})`,
        );
      } catch {
        // Progress reporting failures are non-fatal.
      }
    }

    return parsed;
  }

  function createRuntimeLocateFile(runtimeScriptUrl, locateFileBase, options = {}) {
    const reportFn = typeof options.reportFn === 'function' ? options.reportFn : null;
    const onProgress = typeof options.onProgress === 'function' ? options.onProgress : null;
    const indirectDispatch =
      options.indirectDispatch !== undefined
        ? normalizeIndirectDispatchMode(options.indirectDispatch)
        : null;
    const wasmMetrics =
      options.wasmMetrics && typeof options.wasmMetrics === 'object'
        ? Object.assign({}, options.wasmMetrics)
        : null;
    const knownSideModules = new Set();
    const expectedModuleNames = [];
    if (Array.isArray(options.sideModuleNames)) {
      for (let i = 0; i < options.sideModuleNames.length; i += 1) {
        const base = extractWasmBasename(options.sideModuleNames[i]);
        if (base) {
          const lower = base.toLowerCase();
          if (!knownSideModules.has(lower)) {
            knownSideModules.add(lower);
            expectedModuleNames.push(base);
          }
        }
      }
    }
    const explicitExpectedCount = toOptionalNonNegativeInt(options.expectedSideModuleCount);
    const reportedSideModules = new Set();
    const loadedModuleNames = [];
    const locateUrlCache = new Map();

    function getProgress() {
      const loadedCount = reportedSideModules.size;
      const baseExpected = Math.max(
        knownSideModules.size,
        explicitExpectedCount !== null ? explicitExpectedCount : 0,
      );
      const totalCount = Math.max(baseExpected, loadedCount);
      const remainingCount = Math.max(0, totalCount - loadedCount);
      const complete = totalCount === 0 || loadedCount >= totalCount;
      const pct = totalCount > 0 ? Math.round((loadedCount / totalCount) * 10000) / 100 : 100;
      return {
        loadedCount,
        totalCount,
        remainingCount,
        complete,
        pct,
        loadedModules: loadedModuleNames.slice(),
        expectedModules: expectedModuleNames.slice(),
      };
    }

    function locateFile(file) {
      if (typeof file !== 'string' || file.length === 0) {
        return '';
      }
      let resolved = locateUrlCache.get(file);
      if (resolved === undefined) {
        resolved = resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase);
        if (resolved) {
          if (locateUrlCache.size >= MAX_RESOLVED_URL_CACHE) {
            const oldest = locateUrlCache.keys().next().value;
            locateUrlCache.delete(oldest);
          }
          locateUrlCache.set(file, resolved);
        }
      }
      if (!resolved) {
        return '';
      }
      const base = extractWasmBasename(resolved) || extractWasmBasename(file);
      const baseLower = base ? base.toLowerCase() : '';
      if (
        baseLower &&
        (GUEST_SIDE_MODULE_BASENAME_RE.test(baseLower) || knownSideModules.has(baseLower)) &&
        !reportedSideModules.has(baseLower)
      ) {
        reportedSideModules.add(baseLower);
        loadedModuleNames.push(base);
        const snapshot = getProgress();
        if (reportFn) {
          try {
            reportFn(`Loading Wasm side module (${base})...`);
          } catch {
            // Progress channel errors must never break locateFile.
          }
        }
        if (onProgress) {
          try {
            const payload = {
              phase: 'side-module',
              module: base,
              url: resolved,
              loadedCount: snapshot.loadedCount,
              totalCount: snapshot.totalCount,
              remainingCount: snapshot.remainingCount,
              complete: snapshot.complete,
              pct: snapshot.pct,
            };
            if (indirectDispatch) {
              payload.indirectDispatch = indirectDispatch;
            }
            if (wasmMetrics) {
              payload.wasmMetrics = Object.assign({}, wasmMetrics);
            }
            onProgress(payload);
          } catch {
            // Progress callback errors must never break locateFile.
          }
        }
      }
      return resolved;
    }

    function clearCache() {
      locateUrlCache.clear();
    }

    locateFile.getProgress = getProgress;
    locateFile.clearCache = clearCache;
    locateFile.reset = clearCache;
    return locateFile;
  }

  // ---------------------------------------------------------------------------
  // Wasm wire-byte memory hygiene, streaming compile & shared module cache
  // ---------------------------------------------------------------------------
  const WASM_WIRE_BINARY_KEYS = Object.freeze([
    'wasmBinary',
    'wireBytes',
    'rawBytes',
    'bytes',
    'buffer',
    'arrayBuffer',
    'data',
    'wasmBytes',
    'wasmBuffer',
    'pgimBytes',
    'pgimBuffer',
    'shaderPackBytes',
    'shaderPackBuffer',
  ]);
  const WASM_WIRE_COLLECTION_KEYS = Object.freeze([
    'preloadedBuffers',
    'preloadedPgimEntries',
    'guestModuleBytes',
    'sideModuleBytes',
    'sideModules',
    'guestModules',
    'wasmModules',
    'modules',
    'modulesByName',
    'sidecars',
    'bundle',
    'program',
    'runtimeWasm',
    'pgim',
  ]);
  const WASM_KEY_HINT_RE = /(?:wasm|guest_?part|guestmodule|sidemodule|wirebytes)/i;

  const wasmMemoryTelemetry = {
    wireBytesReleased: 0,
    droppedWasmBuffers: 0,
    droppedPreloadBuffers: 0,
    transferredArrayBuffers: 0,
    streamingCompiles: 0,
    fallbackCompiles: 0,
    largestSideModuleBytes: 0,
    largestSideModuleName: null,
    sideModuleCapWarnings: 0,
    peakWireBytesInFlight: 0,
    currentWireBytesInFlight: 0,
    sharedModulesDeliveredToPthreads: 0,
  };

  function recordSideModuleByteSize(moduleName, byteLength, reportFn) {
    const bytes = toNonNegativeInt(byteLength, 0);
    if (bytes <= 0) {
      return null;
    }
    const cleanName = extractWasmBasename(String(moduleName || '')) || 'side_module.wasm';
    if (bytes > wasmMemoryTelemetry.largestSideModuleBytes) {
      wasmMemoryTelemetry.largestSideModuleBytes = bytes;
      wasmMemoryTelemetry.largestSideModuleName = cleanName;
    }
    const warnThreshold = Math.floor(V8_SIDE_MODULE_CAP_BYTES * V8_SIDE_MODULE_WARN_RATIO);
    if (bytes >= warnThreshold) {
      wasmMemoryTelemetry.sideModuleCapWarnings += 1;
      const mib = (bytes / (1024 * 1024)).toFixed(1);
      const headroomMib = (Math.max(0, V8_SIDE_MODULE_CAP_BYTES - bytes) / (1024 * 1024)).toFixed(1);
      const msg =
        bytes > V8_SIDE_MODULE_CAP_BYTES
          ? `[wasm] WARNING: side module ${cleanName} (${mib} MiB) exceeds V8 1024 MiB cap`
          : `[wasm] WARNING: side module ${cleanName} (${mib} MiB) has only ${headroomMib} MiB headroom below V8 1024 MiB cap`;
      if (typeof reportFn === 'function') {
        try {
          reportFn(msg);
        } catch {
          // Non-fatal warning hook failure.
        }
      }
      return msg;
    }
    return null;
  }

  function trackWireBytesInFlightDelta(delta) {
    wasmMemoryTelemetry.currentWireBytesInFlight = Math.max(
      0,
      wasmMemoryTelemetry.currentWireBytesInFlight + delta,
    );
    if (wasmMemoryTelemetry.currentWireBytesInFlight > wasmMemoryTelemetry.peakWireBytesInFlight) {
      wasmMemoryTelemetry.peakWireBytesInFlight = wasmMemoryTelemetry.currentWireBytesInFlight;
    }
  }

  let activeSharedWasmModuleCount = 0;

  function isCompiledWasmModule(value, wasmNs) {
    if (!value || typeof value !== 'object') {
      return false;
    }
    const ModuleCtor =
      (wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null) ||
      (typeof WebAssembly !== 'undefined' && typeof WebAssembly.Module === 'function'
        ? WebAssembly.Module
        : null);
    return Boolean(ModuleCtor && value instanceof ModuleCtor);
  }

  function getBinaryWireInfo(value, wasmNs) {
    if (!value || typeof value !== 'object' || isCompiledWasmModule(value, wasmNs)) {
      return null;
    }
    if (isTransferableArrayBuffer(value)) {
      return { backingBuffer: value, byteLength: value.byteLength, isShared: false };
    }
    if (isSharedArrayBuffer(value)) {
      return { backingBuffer: value, byteLength: value.byteLength, isShared: true };
    }
    if (ArrayBuffer.isView(value)) {
      return {
        backingBuffer: value.buffer,
        byteLength: value.byteLength,
        isShared: isSharedArrayBuffer(value.buffer),
      };
    }
    return null;
  }

  function recordDroppedWasmWireBytes(byteLength, count = 1) {
    const bytes = toNonNegativeInt(byteLength, 0);
    const buffers = toNonNegativeInt(count, 0);
    if (bytes > 0) {
      wasmMemoryTelemetry.wireBytesReleased += bytes;
    }
    if (buffers > 0) {
      wasmMemoryTelemetry.droppedWasmBuffers += buffers;
    }
  }

  function recordDroppedPreloadBytes(byteLength, count = 1) {
    const bytes = toNonNegativeInt(byteLength, 0);
    const buffers = toNonNegativeInt(count, 0);
    if (bytes > 0) {
      wasmMemoryTelemetry.wireBytesReleased += bytes;
    }
    if (buffers > 0) {
      wasmMemoryTelemetry.droppedPreloadBuffers += buffers;
    }
  }

  function recordTransferredArrayBuffers(count = 1) {
    const n = toNonNegativeInt(count, 0);
    if (n > 0) {
      wasmMemoryTelemetry.transferredArrayBuffers += n;
    }
  }

  function getWasmMemoryTelemetry() {
    const largest = wasmMemoryTelemetry.largestSideModuleBytes;
    return {
      wireBytesReleased: wasmMemoryTelemetry.wireBytesReleased,
      droppedWasmBuffers: wasmMemoryTelemetry.droppedWasmBuffers,
      droppedPreloadBuffers: wasmMemoryTelemetry.droppedPreloadBuffers,
      transferredArrayBuffers: wasmMemoryTelemetry.transferredArrayBuffers,
      streamingCompiles: wasmMemoryTelemetry.streamingCompiles,
      fallbackCompiles: wasmMemoryTelemetry.fallbackCompiles,
      sharedModuleCount: activeSharedWasmModuleCount,
      v8SideModuleCapBytes: V8_SIDE_MODULE_CAP_BYTES,
      largestSideModuleBytes: largest,
      largestSideModuleName: wasmMemoryTelemetry.largestSideModuleName,
      sideModuleHeadroomBytes: Math.max(0, V8_SIDE_MODULE_CAP_BYTES - largest),
      sideModuleCapWarnings: wasmMemoryTelemetry.sideModuleCapWarnings,
      peakWireBytesInFlight: wasmMemoryTelemetry.peakWireBytesInFlight,
      sharedModulesDeliveredToPthreads: wasmMemoryTelemetry.sharedModulesDeliveredToPthreads,
    };
  }

  function resetWasmMemoryTelemetry() {
    wasmMemoryTelemetry.wireBytesReleased = 0;
    wasmMemoryTelemetry.droppedWasmBuffers = 0;
    wasmMemoryTelemetry.droppedPreloadBuffers = 0;
    wasmMemoryTelemetry.transferredArrayBuffers = 0;
    wasmMemoryTelemetry.streamingCompiles = 0;
    wasmMemoryTelemetry.fallbackCompiles = 0;
    wasmMemoryTelemetry.largestSideModuleBytes = 0;
    wasmMemoryTelemetry.largestSideModuleName = null;
    wasmMemoryTelemetry.sideModuleCapWarnings = 0;
    wasmMemoryTelemetry.peakWireBytesInFlight = 0;
    wasmMemoryTelemetry.currentWireBytesInFlight = 0;
    wasmMemoryTelemetry.sharedModulesDeliveredToPthreads = 0;
    return getWasmMemoryTelemetry();
  }

  function isWritableOwnProp(obj, key) {
    if (!obj || typeof obj !== 'object') {
      return false;
    }
    if (!Object.prototype.hasOwnProperty.call(obj, key)) {
      return false;
    }
    const desc = Object.getOwnPropertyDescriptor(obj, key);
    if (!desc) {
      return false;
    }
    if ('get' in desc || 'set' in desc) {
      return typeof desc.set === 'function';
    }
    return desc.writable === true;
  }

  /**
   * Collect unique standalone non-SAB `ArrayBuffer`s reachable inside `payload` for
   * zero-copy `postMessage(msg, transferList)`. Skips `SharedArrayBuffer`, `WebAssembly.Module`,
   * detached buffers, and subviews that do not cover their entire backing buffer.
   */
  function collectTransferableArrayBuffers(payload, wasmNs) {
    const unique = new Set();
    const visited = new Set();

    const visit = (value) => {
      if (!value || typeof value !== 'object' || isCompiledWasmModule(value, wasmNs)) {
        return;
      }
      if (isTransferableArrayBuffer(value)) {
        if (!value.detached && value.byteLength > 0) {
          unique.add(value);
        }
        return;
      }
      if (isSharedArrayBuffer(value)) {
        return;
      }
      if (ArrayBuffer.isView(value)) {
        const buf = value.buffer;
        if (
          isTransferableArrayBuffer(buf) &&
          !buf.detached &&
          value.byteOffset === 0 &&
          value.byteLength === buf.byteLength &&
          buf.byteLength > 0
        ) {
          unique.add(buf);
        }
        return;
      }
      if (visited.has(value)) {
        return;
      }
      visited.add(value);
      if (Array.isArray(value)) {
        for (let i = 0; i < value.length; i += 1) {
          visit(value[i]);
        }
        return;
      }
      if (value instanceof Map || value instanceof Set) {
        value.forEach((v) => visit(v));
        return;
      }
      for (const k in value) {
        if (!Object.prototype.hasOwnProperty.call(value, k)) continue;
        let child;
        try {
          child = value[k];
        } catch {
          continue;
        }
        visit(child);
      }
    };

    visit(payload);
    return Array.from(unique);
  }

  /**
   * Immediately drop raw `.wasm` / preload `ArrayBuffer` & `Uint8Array` references from a
   * message, map, array, or bundle (`= null` / `Map.delete` / `array.length = 0`) while
   * preserving compiled `WebAssembly.Module` objects and lightweight metadata.
   */
  function releaseWireBytesFromObject(target, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const recordTelemetry = safeOpts.recordTelemetry !== false;
    const assumeWasm = safeOpts.assumeWasm === true;
    const wasmNs = safeOpts.wasmApi || (typeof WebAssembly !== 'undefined' ? WebAssembly : null);
    const releasedFields = [];
    let releasedBytes = 0;
    let droppedWasmCount = 0;
    let droppedPreloadCount = 0;

    if (!target || typeof target !== 'object' || isCompiledWasmModule(target, wasmNs)) {
      return { releasedFields, releasedBytes, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
    }

    const countedByBuffer = new Map();
    const visited = new Set();

    const countBuffer = (info, path) => {
      if (!info || !info.backingBuffer) {
        return;
      }
      const isWasm = assumeWasm || WASM_KEY_HINT_RE.test(path);
      const len = info.byteLength > 0 ? info.byteLength : 0;
      const prev = countedByBuffer.get(info.backingBuffer);
      if (prev === undefined) {
        countedByBuffer.set(info.backingBuffer, len);
        releasedBytes += len;
        if (isWasm) {
          droppedWasmCount += 1;
        } else {
          droppedPreloadCount += 1;
        }
      } else if (len > prev) {
        releasedBytes += len - prev;
        countedByBuffer.set(info.backingBuffer, len);
      }
    };

    const nullBinaryProp = (obj, key, path) => {
      if (!isWritableOwnProp(obj, key)) {
        return false;
      }
      let val;
      try {
        val = obj[key];
      } catch {
        return false;
      }
      const info = getBinaryWireInfo(val, wasmNs);
      if (!info) {
        return false;
      }
      try {
        obj[key] = null;
      } catch {
        return false;
      }
      releasedFields.push(path);
      countBuffer(info, path);
      return true;
    };

    const walk = (node, prefix) => {
      if (!node || typeof node !== 'object' || isCompiledWasmModule(node, wasmNs) || visited.has(node)) {
        return;
      }
      visited.add(node);

      if (node instanceof Map) {
        for (const [k, v] of node) {
          const label = typeof k === 'string' || typeof k === 'number' ? String(k) : 'entry';
          const path = prefix ? `${prefix}.${label}` : label;
          const info = getBinaryWireInfo(v, wasmNs);
          if (info) {
            node.delete(k);
            releasedFields.push(path);
            countBuffer(info, path);
          } else if (v && typeof v === 'object' && !isCompiledWasmModule(v, wasmNs)) {
            walk(v, path);
          }
        }
        return;
      }

      if (Array.isArray(node)) {
        let allDirectBinary = node.length > 0;
        for (let i = 0; i < node.length; i += 1) {
          const item = node[i];
          const path = prefix ? `${prefix}[${i}]` : `[${i}]`;
          const info = getBinaryWireInfo(item, wasmNs);
          if (info) {
            if (isWritableOwnProp(node, String(i))) {
              node[i] = null;
              releasedFields.push(path);
              countBuffer(info, path);
            }
          } else {
            allDirectBinary = false;
            if (item && typeof item === 'object' && !isCompiledWasmModule(item, wasmNs)) {
              walk(item, path);
            }
          }
        }
        if (allDirectBinary && !Object.isFrozen(node)) {
          try {
            node.length = 0;
          } catch {
            // Ignore non-resizable arrays.
          }
        }
        return;
      }

      for (let i = 0; i < WASM_WIRE_BINARY_KEYS.length; i += 1) {
        const k = WASM_WIRE_BINARY_KEYS[i];
        if (Object.prototype.hasOwnProperty.call(node, k)) {
          const path = prefix ? `${prefix}.${k}` : k;
          if (!nullBinaryProp(node, k, path)) {
            const child = node[k];
            if (child && typeof child === 'object' && !isCompiledWasmModule(child, wasmNs)) {
              walk(child, path);
            }
          }
        }
      }

      for (let i = 0; i < WASM_WIRE_COLLECTION_KEYS.length; i += 1) {
        const k = WASM_WIRE_COLLECTION_KEYS[i];
        if (!Object.prototype.hasOwnProperty.call(node, k)) {
          continue;
        }
        let child;
        try {
          child = node[k];
        } catch {
          continue;
        }
        if (!child || typeof child !== 'object' || isCompiledWasmModule(child, wasmNs)) {
          continue;
        }
        const path = prefix ? `${prefix}.${k}` : k;
        if (getBinaryWireInfo(child, wasmNs)) {
          nullBinaryProp(node, k, path);
        } else {
          walk(child, path);
        }
      }

      // For plain maps (e.g. `preloadedBuffers` / `guestModuleBytes`), also drop direct binary keys.
      if (prefix && WIRE_PLAIN_MAP_PREFIX_RE.test(prefix)) {
        for (const k in node) {
          if (!Object.prototype.hasOwnProperty.call(node, k)) continue;
          const path = `${prefix}.${k}`;
          if (!nullBinaryProp(node, k, path)) {
            const child = node[k];
            if (child && typeof child === 'object' && !isCompiledWasmModule(child, wasmNs)) {
              walk(child, path);
            }
          }
        }
      }
    };

    walk(target, '');

    if (recordTelemetry && (releasedBytes > 0 || droppedWasmCount > 0 || droppedPreloadCount > 0)) {
      if (droppedWasmCount > 0) {
        recordDroppedWasmWireBytes(releasedBytes, droppedWasmCount);
        if (droppedPreloadCount > 0) {
          wasmMemoryTelemetry.droppedPreloadBuffers += droppedPreloadCount;
        }
      } else if (droppedPreloadCount > 0) {
        recordDroppedPreloadBytes(releasedBytes, droppedPreloadCount);
      } else if (releasedBytes > 0) {
        wasmMemoryTelemetry.wireBytesReleased += releasedBytes;
      }
    }

    return {
      releasedFields,
      releasedBytes,
      droppedWasmBuffers: droppedWasmCount,
      droppedPreloadBuffers: droppedPreloadCount,
    };
  }

  /**
   * Strip any raw wire-byte `ArrayBuffer` / `Uint8Array` payloads from an Emscripten
   * `sharedModules` list, map, or object so compiled `WebAssembly.Module` instances are
   * shared across pthreads WITHOUT ever keeping or cloning raw `.wasm` wire bytes.
   */
  function stripWireBytesFromSharedModules(sharedModules, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const wasmNs = safeOpts.wasmApi || (typeof WebAssembly !== 'undefined' ? WebAssembly : null);
    if (!sharedModules || typeof sharedModules !== 'object') {
      return { releasedFields: [], releasedBytes: 0, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
    }
    const result = releaseWireBytesFromObject(sharedModules, {
      wasmApi: wasmNs,
      assumeWasm: true,
      recordTelemetry: safeOpts.recordTelemetry !== false,
    });
    return result;
  }

  function recordStreamingCompile() {
    wasmMemoryTelemetry.streamingCompiles += 1;
  }

  function recordFallbackCompile() {
    wasmMemoryTelemetry.fallbackCompiles += 1;
  }

  function recordSharedModulesDeliveredToPthreads(count = 1) {
    const n = toNonNegativeInt(count, 0);
    if (n > 0) {
      wasmMemoryTelemetry.sharedModulesDeliveredToPthreads += n;
    }
  }

  /**
   * Compile a WebAssembly module preferring `WebAssembly.compileStreaming` so large
   * `guest_part_*.wasm` binaries never materialize as 1 GB JS `ArrayBuffer`s.
   *
   * Falls back cleanly to `response.arrayBuffer()` + `WebAssembly.compile(bytes)` and
   * immediately drops all raw wire-byte references once compilation settles.
   */
  function loaderMark(name, detail) {
    const marks = root && root.PlayGta6LoaderMarks;
    if (marks) marks.mark(name, detail);
  }

  async function compileWasmModuleStreaming(source, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const wasmNs =
      safeOpts.wasmApi && typeof safeOpts.wasmApi === 'object'
        ? safeOpts.wasmApi
        : typeof WebAssembly !== 'undefined'
          ? WebAssembly
          : null;
    if (!wasmNs || typeof wasmNs.compile !== 'function') {
      throw new Error('WebAssembly.compile is unavailable');
    }
    const fetchFn =
      typeof safeOpts.fetchFn === 'function'
        ? safeOpts.fetchFn
        : typeof fetch === 'function'
          ? fetch
          : null;

    if (isCompiledWasmModule(source, wasmNs)) {
      return { module: source, streaming: false, wireBytesReleased: 0 };
    }

    const releaseOwnerSlot = () => {
      if (!safeOpts.owner || safeOpts.ownerKey === undefined) {
        return;
      }
      try {
        if (safeOpts.owner instanceof Map) {
          safeOpts.owner.delete(safeOpts.ownerKey);
        } else if (isWritableOwnProp(safeOpts.owner, safeOpts.ownerKey)) {
          safeOpts.owner[safeOpts.ownerKey] = null;
        }
      } catch {
        // Ignore release errors on frozen/exotic containers.
      }
    };

    const directBinary = getBinaryWireInfo(source, wasmNs);
    if (directBinary) {
      let localBytes = source;
      source = null;
      const byteLength = directBinary.byteLength;
      const moduleNameHint =
        typeof safeOpts.moduleName === 'string' && safeOpts.moduleName
          ? safeOpts.moduleName
          : typeof safeOpts.ownerKey === 'string'
            ? safeOpts.ownerKey
            : '';
      releaseOwnerSlot();
      if (byteLength > 0) {
        trackWireBytesInFlightDelta(byteLength);
        if (moduleNameHint) {
          recordSideModuleByteSize(moduleNameHint, byteLength, safeOpts.reportFn);
        }
      }
      let mod;
      const directMarkName = extractWasmBasename(moduleNameHint) || moduleNameHint;
      loaderMark('wasm.compile_start', { m: directMarkName, streaming: false, bytes: byteLength });
      try {
        const compilePromise = wasmNs.compile(localBytes);
        localBytes = null;
        mod = await compilePromise;
        loaderMark('wasm.compile_end', { m: directMarkName, streaming: false, bytes: byteLength });
      } finally {
        localBytes = null;
        releaseOwnerSlot();
        if (byteLength > 0) {
          trackWireBytesInFlightDelta(-byteLength);
          recordDroppedWasmWireBytes(byteLength, 1);
        }
      }
      wasmMemoryTelemetry.fallbackCompiles += 1;
      return { module: mod, streaming: false, wireBytesReleased: byteLength, moduleByteLength: byteLength };
    }

    let resp = source;
    source = null;
    const sourceUrlHint =
      typeof resp === 'string'
        ? extractWasmBasename(resp) || ''
        : typeof safeOpts.moduleName === 'string'
          ? safeOpts.moduleName
          : '';
    if (typeof resp === 'string') {
      const cleanSourceUrl = sanitizeAssetUrl(resp, { allowBlob: true });
      if (!cleanSourceUrl) {
        throw new Error('Rejected unsafe Wasm module URL');
      }
      if (!fetchFn) {
        throw new Error(`fetch unavailable while compiling ${extractWasmBasename(cleanSourceUrl) || 'wasm module'}`);
      }
      const fetchInit = { credentials: 'same-origin' };
      if (safeOpts.signal) {
        fetchInit.signal = safeOpts.signal;
      }
      loaderMark('wasm.fetch_start', { m: sourceUrlHint });
      resp = await fetchFn(cleanSourceUrl, fetchInit);
    } else if (resp && typeof resp.then === 'function') {
      resp = await resp;
    }

    if (!resp || resp.ok === false) {
      const status = resp && resp.status !== undefined ? resp.status : 'unknown';
      resp = null;
      throw new Error(`Failed to fetch Wasm module (HTTP ${status})`);
    }

    const contentType =
      resp.headers && typeof resp.headers.get === 'function'
        ? String(resp.headers.get('content-type') || '')
        : '';
    const contentLengthHeader =
      resp.headers && typeof resp.headers.get === 'function'
        ? resp.headers.get('content-length')
        : null;
    const declaredByteLength = toOptionalNonNegativeInt(contentLengthHeader);
    const effectiveModuleName =
      (typeof safeOpts.moduleName === 'string' && safeOpts.moduleName) ||
      (resp && typeof resp.url === 'string' && resp.url) ||
      sourceUrlHint;
    const markModuleName = extractWasmBasename(effectiveModuleName) || effectiveModuleName;
    loaderMark('wasm.fetch_response', {
      m: markModuleName,
      bytes: declaredByteLength !== null ? declaredByteLength : 0,
    });
    const isRealResponse =
      typeof Response === 'undefined' ||
      resp instanceof Response ||
      Object.prototype.toString.call(resp) === '[object Response]';
    const canStream =
      typeof wasmNs.compileStreaming === 'function' &&
      (isRealResponse || safeOpts.allowStreamingWithoutContentType === true) &&
      (contentType.toLowerCase().includes('application/wasm') ||
        safeOpts.allowStreamingWithoutContentType === true);

    if (canStream) {
      if (declaredByteLength !== null && declaredByteLength > 0 && effectiveModuleName) {
        recordSideModuleByteSize(effectiveModuleName, declaredByteLength, safeOpts.reportFn);
      }
      try {
        loaderMark('wasm.compile_start', {
          m: markModuleName,
          streaming: true,
          bytes: declaredByteLength !== null ? declaredByteLength : 0,
        });
        const mod = await wasmNs.compileStreaming(Promise.resolve(resp));
        resp = null;
        loaderMark('wasm.compile_end', {
          m: markModuleName,
          streaming: true,
          bytes: declaredByteLength !== null ? declaredByteLength : 0,
        });
        wasmMemoryTelemetry.streamingCompiles += 1;
        return {
          module: mod,
          streaming: true,
          wireBytesReleased: 0,
          moduleByteLength: declaredByteLength !== null ? declaredByteLength : 0,
        };
      } catch (streamErr) {
        if (resp && resp.bodyUsed) {
          resp = null;
          throw streamErr;
        }
        // Fall back to arrayBuffer() + compile() when streaming was rejected before consuming body.
      }
    }

    let wireBytes = await resp.arrayBuffer();
    resp = null;
    const byteLength = wireBytes && typeof wireBytes.byteLength === 'number' ? wireBytes.byteLength : 0;
    loaderMark('wasm.fetch_end', { m: markModuleName, bytes: byteLength });
    if (byteLength > 0) {
      trackWireBytesInFlightDelta(byteLength);
      if (effectiveModuleName) {
        recordSideModuleByteSize(effectiveModuleName, byteLength, safeOpts.reportFn);
      }
    }
    let mod;
    loaderMark('wasm.compile_start', { m: markModuleName, streaming: false, bytes: byteLength });
    try {
      const compilePromise = wasmNs.compile(wireBytes);
      wireBytes = null;
      mod = await compilePromise;
      loaderMark('wasm.compile_end', { m: markModuleName, streaming: false, bytes: byteLength });
    } finally {
      wireBytes = null;
      if (byteLength > 0) {
        trackWireBytesInFlightDelta(-byteLength);
        recordDroppedWasmWireBytes(byteLength, 1);
      }
    }
    wasmMemoryTelemetry.fallbackCompiles += 1;
    return { module: mod, streaming: false, wireBytesReleased: byteLength, moduleByteLength: byteLength };
  }

  /**
   * Shared compiled `WebAssembly.Module` cache for Emscripten side modules (`guest_part_*.wasm`).
   * Compiles each module at most once, deduplicates concurrent requests, shares the compiled
   * `WebAssembly.Module` across all `em-pthread` workers, and NEVER retains raw wire bytes.
   */
  function createSharedWasmModuleCache(options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const modulesByKey = new Map();
    const inFlightByKey = new Map();
    const moduleSizesByKey = new Map();
    const compileCountsByKey = new Map();
    const normalizedKeyCache = new Map();
    const trackGlobalCount = safeOpts.trackGlobalCount === true;
    let totalCompileCount = 0;
    let cacheHits = 0;
    let largestModuleBytes = 0;

    const normalizeKey = (rawKey) => {
      if (typeof rawKey !== 'string') {
        return '';
      }
      const cached = normalizedKeyCache.get(rawKey);
      if (cached !== undefined) {
        return cached;
      }
      const base = extractWasmBasename(rawKey) || rawKey.trim();
      const normalized = base.toLowerCase();
      if (normalizedKeyCache.size >= MAX_NORMALIZED_KEY_CACHE) {
        const oldest = normalizedKeyCache.keys().next().value;
        normalizedKeyCache.delete(oldest);
      }
      normalizedKeyCache.set(rawKey, normalized);
      return normalized;
    };

    const syncGlobalCount = () => {
      if (trackGlobalCount) {
        activeSharedWasmModuleCount = modulesByKey.size;
      }
    };

    const releaseDuplicateCallerWireBytes = (source, callOpts) => {
      if (!callOpts || !callOpts.owner || callOpts.ownerKey === undefined) {
        return;
      }
      const info = getBinaryWireInfo(source, callOpts.wasmApi || safeOpts.wasmApi);
      if (callOpts.owner instanceof Map) {
        callOpts.owner.delete(callOpts.ownerKey);
      } else if (isWritableOwnProp(callOpts.owner, callOpts.ownerKey)) {
        callOpts.owner[callOpts.ownerKey] = null;
      }
      if (info && info.byteLength > 0) {
        recordDroppedWasmWireBytes(info.byteLength, 1);
      }
    };

    function setModule(nameOrUrl, mod, byteLength = 0) {
      const key = normalizeKey(nameOrUrl);
      if (!key || !isCompiledWasmModule(mod, safeOpts.wasmApi)) {
        return false;
      }
      modulesByKey.set(key, mod);
      const bytes = toNonNegativeInt(byteLength, 0);
      if (bytes > 0) {
        moduleSizesByKey.set(key, bytes);
        if (bytes > largestModuleBytes) {
          largestModuleBytes = bytes;
        }
      }
      syncGlobalCount();
      return true;
    }

    function getModule(nameOrUrl) {
      const key = normalizeKey(nameOrUrl);
      return key ? modulesByKey.get(key) || null : null;
    }

    function hasModule(nameOrUrl) {
      const key = normalizeKey(nameOrUrl);
      return key ? modulesByKey.has(key) : false;
    }

    async function compileAndShare(nameOrUrl, source, callOpts = {}) {
      const key = normalizeKey(nameOrUrl);
      if (!key) {
        throw new TypeError('Shared Wasm module key must be a non-empty string');
      }
      const existing = modulesByKey.get(key);
      if (existing) {
        cacheHits += 1;
        // Even on cache hit, immediately release any raw wire bytes passed by caller.
        releaseDuplicateCallerWireBytes(source, callOpts);
        return existing;
      }
      const pending = inFlightByKey.get(key);
      if (pending) {
        cacheHits += 1;
        releaseDuplicateCallerWireBytes(source, callOpts);
        return pending;
      }
      totalCompileCount += 1;
      compileCountsByKey.set(key, (compileCountsByKey.get(key) || 0) + 1);
      const promise = compileWasmModuleStreaming(source, {
        wasmApi: callOpts.wasmApi || safeOpts.wasmApi,
        fetchFn: callOpts.fetchFn || safeOpts.fetchFn,
        signal: callOpts.signal,
        allowStreamingWithoutContentType: callOpts.allowStreamingWithoutContentType,
        reportFn: callOpts.reportFn || safeOpts.reportFn,
        moduleName: key,
        owner: callOpts.owner,
        ownerKey: callOpts.ownerKey,
      })
        .then((res) => {
          if (res && res.module) {
            modulesByKey.set(key, res.module);
            if (typeof res.moduleByteLength === 'number' && res.moduleByteLength > 0) {
              moduleSizesByKey.set(key, res.moduleByteLength);
              if (res.moduleByteLength > largestModuleBytes) {
                largestModuleBytes = res.moduleByteLength;
              }
            }
            syncGlobalCount();
            return res.module;
          }
          return null;
        })
        .finally(() => {
          inFlightByKey.delete(key);
        });
      inFlightByKey.set(key, promise);
      return promise;
    }

    async function precompileSideModules(sideModuleUrls, callOpts = {}) {
      if (!Array.isArray(sideModuleUrls) || sideModuleUrls.length === 0) {
        return [];
      }
      const safeCallOpts = callOpts && typeof callOpts === 'object' ? callOpts : EMPTY_OBJ;
      const rawConc =
        safeCallOpts.maxConcurrency !== undefined
          ? safeCallOpts.maxConcurrency
          : safeCallOpts.concurrency;
      // Default to sequential compilation (concurrency = 1) so 800+ MiB side modules never
      // overlap wire-byte buffers or Liftoff compilation spikes in cold Chrome startup (#663, #2419).
      const maxConcurrency =
        typeof rawConc === 'number' && Number.isFinite(rawConc) && rawConc >= 1
          ? Math.min(sideModuleUrls.length, Math.floor(rawConc))
          : 1;
      const results = new Array(sideModuleUrls.length);
      const orderedKeys = new Array(sideModuleUrls.length);
      const compileIndex = async (idx) => {
        const url = extractSideModuleEntryUrl(sideModuleUrls[idx]);
        if (!url) {
          results[idx] = null;
          orderedKeys[idx] = '';
          return;
        }
        orderedKeys[idx] = normalizeKey(url);
        const resolvedUrl =
          typeof safeCallOpts.resolveUrl === 'function' ? safeCallOpts.resolveUrl(url) : url;
        results[idx] = await compileAndShare(url, resolvedUrl, safeCallOpts);
      };

      if (maxConcurrency <= 1) {
        for (let i = 0; i < sideModuleUrls.length; i += 1) {
          await compileIndex(i);
        }
      } else {
        let cursor = 0;
        const workers = [];
        for (let w = 0; w < maxConcurrency; w += 1) {
          workers.push(
            (async () => {
              while (cursor < sideModuleUrls.length) {
                const idx = cursor;
                cursor += 1;
                await compileIndex(idx);
              }
            })(),
          );
        }
        await Promise.all(workers);
      }

      // Re-order modulesByKey entries to match deterministic manifest order even when tiny
      // asymmetric parts (e.g. 0.14 MiB guest_part_1) finish compiling before 808 MiB guest_part_0.
      for (let i = 0; i < orderedKeys.length; i += 1) {
        const k = orderedKeys[i];
        if (k && modulesByKey.has(k)) {
          const mod = modulesByKey.get(k);
          modulesByKey.delete(k);
          modulesByKey.set(k, mod);
        }
      }
      return results.filter((m) =>
        isCompiledWasmModule(m, safeCallOpts.wasmApi || safeOpts.wasmApi),
      );
    }

    async function ingestPreloadedBuffers(container, callOpts = {}) {
      if (!container || typeof container !== 'object') {
        return [];
      }
      const compiled = [];
      const entries =
        container instanceof Map
          ? Array.from(container.entries())
          : Object.keys(container).map((k) => [k, container[k]]);
      for (let i = 0; i < entries.length; i += 1) {
        const [key, raw] = entries[i];
        if (!raw) {
          continue;
        }
        const wasmNs = callOpts.wasmApi || safeOpts.wasmApi;
        if (isCompiledWasmModule(raw, wasmNs)) {
          setModule(key, raw);
          compiled.push(raw);
          continue;
        }
        let wireCandidate = raw;
        if (!getBinaryWireInfo(raw, wasmNs) && typeof raw === 'object') {
          if (isCompiledWasmModule(raw.module, wasmNs)) {
            setModule(key, raw.module);
            compiled.push(raw.module);
            releaseWireBytesFromObject(raw, { wasmApi: wasmNs, assumeWasm: true });
            continue;
          }
          wireCandidate =
            raw.wasmBinary || raw.wireBytes || raw.bytes || raw.buffer || raw.arrayBuffer || null;
        }
        if (getBinaryWireInfo(wireCandidate, wasmNs)) {
          const mod = await compileAndShare(key, wireCandidate, {
            ...callOpts,
            owner: container,
            ownerKey: key,
          });
          if (mod) {
            compiled.push(mod);
          }
          if (raw && typeof raw === 'object' && raw !== wireCandidate) {
            releaseWireBytesFromObject(raw, { wasmApi: wasmNs, assumeWasm: true });
          }
        }
      }
      return compiled;
    }

    function getSharedModulesArray() {
      return Array.from(modulesByKey.values());
    }

    function getSharedModuleNames() {
      return Array.from(modulesByKey.keys());
    }

    function getSharedModulesEntries() {
      const out = [];
      modulesByKey.forEach((mod, name) => {
        out.push({
          name,
          module: mod,
          byteLength: moduleSizesByKey.get(name) || 0,
        });
      });
      return out;
    }

    function getSharedModulesMap() {
      return new Map(modulesByKey);
    }

    function getBudgetSummary(budgetOpts) {
      return evaluateV8SideModuleBudget(moduleSizesByKey, budgetOpts);
    }

    function clear() {
      modulesByKey.clear();
      inFlightByKey.clear();
      moduleSizesByKey.clear();
      compileCountsByKey.clear();
      normalizedKeyCache.clear();
      largestModuleBytes = 0;
      syncGlobalCount();
    }

    return {
      setModule,
      getModule,
      hasModule,
      compileAndShare,
      precompileSideModules,
      ingestPreloadedBuffers,
      getSharedModulesArray,
      getSharedModuleNames,
      getSharedModulesEntries,
      getSharedModulesMap,
      getBudgetSummary,
      clear,
      reset: clear,
      get size() {
        return modulesByKey.size;
      },
      getStats() {
        const countsObj = {};
        for (const [k, v] of compileCountsByKey) {
          countsObj[k] = v;
        }
        return {
          sharedModuleCount: modulesByKey.size,
          inFlightCompiles: inFlightByKey.size,
          compileCount: totalCompileCount,
          cacheHits,
          compileCountsByKey: countsObj,
          v8SideModuleCapBytes: V8_SIDE_MODULE_CAP_BYTES,
          largestSideModuleBytes: largestModuleBytes,
          sideModuleHeadroomBytes: Math.max(0, V8_SIDE_MODULE_CAP_BYTES - largestModuleBytes),
        };
      },
    };
  }

  // ---------------------------------------------------------------------------
  // MEMFS pipeline-dump syncer
  // ---------------------------------------------------------------------------
  function isFsExistsError(err) {
    if (!err) return false;
    if (err.code === 'EEXIST' || err.errno === 20) {
      return true;
    }
    const msg = typeof err.message === 'string' ? err.message : String(err);
    return FS_EEXIST_RE.test(msg);
  }

  function isFsNotFoundError(err) {
    if (!err) return false;
    if (err.code === 'ENOENT' || err.errno === 44 || err.errno === 2) {
      return true;
    }
    const msg = typeof err.message === 'string' ? err.message : String(err);
    return FS_ENOENT_RE.test(msg);
  }

  function toUint8ArrayCopy(raw) {
    if (raw instanceof Uint8Array) {
      const copy = new Uint8Array(raw.byteLength);
      copy.set(raw);
      return copy;
    }
    if (ArrayBuffer.isView(raw)) {
      const copy = new Uint8Array(raw.byteLength);
      copy.set(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength));
      return copy;
    }
    if (raw instanceof ArrayBuffer) {
      return new Uint8Array(raw.slice(0));
    }
    if (typeof raw === 'string') {
      return utf8Encoder.encode(raw);
    }
    throw new TypeError('Unsupported FS.readFile return type');
  }

  function compareDumpCandidates(a, b) {
    const aIsManifest = a.relpath === 'manifest.json';
    const bIsManifest = b.relpath === 'manifest.json';
    if (aIsManifest !== bIsManifest) {
      return aIsManifest ? 1 : -1;
    }
    if (a.relpath < b.relpath) return -1;
    if (a.relpath > b.relpath) return 1;
    return 0;
  }

  /**
   * Opt-in Emscripten `Module.FS` `/pg6_dump` -> `POST /__pg6_dump/<relpath>` pipeline-dump syncer.
   *
   * - Disabled by default (zero overhead: no FS access, no timer, no fetch) unless
   *   `options.dumpPipelines === true` or URL search param `dumpPipelines=1|true` is present.
   * - Ensures `dumpDir` exists during `preRun` via `FS.mkdirTree` / `FS.mkdir` (ignoring `EEXIST`).
   * - Incrementally uploads new files and re-uploads updated files whose byte size changed
   *   (e.g. `manifest.json`), with bounded concurrency (`maxConcurrentUploads`).
   * - Never throws on HTTP 403/500 or network errors; increments `uploadErrors` and retries next flush.
   * - Exposes sanitized `getStats()` with zero host paths or raw shader bytes.
   */
  function createMemfsPipelineDumpSyncer(options = {}) {
    const enabled = resolveDumpPipelinesEnabled(options);
    const dumpDir = normalizeMemfsDumpDir(options.dumpDir);
    const dumpEndpoint = normalizeDumpEndpoint(options.dumpEndpoint);
    const intervalMs =
      typeof options.intervalMs === 'number' &&
      Number.isFinite(options.intervalMs) &&
      options.intervalMs > 0
        ? Math.max(10, Math.floor(options.intervalMs))
        : DEFAULT_MEMFS_PIPELINE_DUMP_INTERVAL_MS;
    const maxConcurrentUploads =
      typeof options.maxConcurrentUploads === 'number' &&
      Number.isFinite(options.maxConcurrentUploads) &&
      options.maxConcurrentUploads >= 1
        ? Math.floor(options.maxConcurrentUploads)
        : DEFAULT_MEMFS_PIPELINE_DUMP_MAX_CONCURRENT_UPLOADS;

    const fetchFn =
      typeof options.fetchFn === 'function'
        ? options.fetchFn
        : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
          ? (url, init) => globalThis.fetch(url, init)
          : typeof fetch === 'function'
            ? (url, init) => fetch(url, init)
            : null;
    const setIntervalFn =
      options.setIntervalFn !== undefined
        ? options.setIntervalFn
        : typeof setInterval === 'function'
          ? (fn, ms) => setInterval(fn, ms)
          : null;
    const clearIntervalFn =
      options.clearIntervalFn !== undefined
        ? options.clearIntervalFn
        : typeof clearInterval === 'function'
          ? (id) => clearInterval(id)
          : null;
    const nowFn = typeof options.nowFn === 'function' ? options.nowFn : () => Date.now();

    let explicitFs = options.fs || options.FS || null;
    const getFsFn = typeof options.getFS === 'function' ? options.getFS : null;
    let attachedModule = options.module && typeof options.module === 'object' ? options.module : null;
    const getModuleFn = typeof options.getModule === 'function' ? options.getModule : null;

    const uploadedSizes = new Map();
    let filesUploaded = 0;
    let bytesUploaded = 0;
    let uploadErrors = 0;
    let lastFlushAtMs = null;
    let pendingCount = 0;

    let timerId = null;
    let activeFlush = null;
    let queuedFlush = null;

    function resolveFs(fsOverride) {
      if (fsOverride && typeof fsOverride === 'object') {
        return fsOverride;
      }
      if (explicitFs && typeof explicitFs === 'object') {
        return explicitFs;
      }
      if (getFsFn) {
        try {
          const res = getFsFn();
          if (res && typeof res === 'object') {
            return res;
          }
        } catch {
          // Ignore getter errors.
        }
      }
      if (attachedModule && attachedModule.FS && typeof attachedModule.FS === 'object') {
        return attachedModule.FS;
      }
      if (getModuleFn) {
        try {
          const mod = getModuleFn();
          if (mod && mod.FS && typeof mod.FS === 'object') {
            return mod.FS;
          }
        } catch {
          // Ignore getter errors.
        }
      }
      return null;
    }

    function getStats() {
      return {
        enabled,
        filesUploaded,
        bytesUploaded,
        uploadErrors,
        lastFlushAtMs,
        pendingCount,
      };
    }

    function setFS(fsObj) {
      explicitFs = fsObj && typeof fsObj === 'object' ? fsObj : null;
    }

    function attachModule(mod) {
      if (mod && typeof mod === 'object') {
        attachedModule = mod;
      }
    }

    function ensureDumpDir(fsOverride) {
      if (!enabled) {
        return false;
      }
      const fsObj = resolveFs(fsOverride);
      if (!fsObj) {
        return false;
      }
      try {
        if (typeof fsObj.mkdirTree === 'function') {
          fsObj.mkdirTree(dumpDir);
          return true;
        }
        if (typeof fsObj.mkdir === 'function') {
          const parts = dumpDir.split('/').filter(Boolean);
          let cur = '';
          for (let i = 0; i < parts.length; i += 1) {
            cur += `/${parts[i]}`;
            try {
              fsObj.mkdir(cur);
            } catch (err) {
              if (!isFsExistsError(err)) {
                throw err;
              }
            }
          }
          return true;
        }
      } catch (err) {
        if (isFsExistsError(err)) {
          return true;
        }
        // Directory creation failure must never crash runtime boot.
      }
      return false;
    }

    function isDirMode(fsObj, mode) {
      if (typeof fsObj.isDir === 'function') {
        return Boolean(fsObj.isDir(mode));
      }
      return typeof mode === 'number' && (mode & 0o170000) === 0o040000;
    }

    function isFileMode(fsObj, mode) {
      if (typeof fsObj.isFile === 'function') {
        return Boolean(fsObj.isFile(mode));
      }
      return typeof mode === 'number' && (mode & 0o170000) === 0o100000;
    }

    function collectDumpFiles(fsObj) {
      if (
        !fsObj ||
        typeof fsObj.readdir !== 'function' ||
        typeof fsObj.stat !== 'function' ||
        typeof fsObj.readFile !== 'function'
      ) {
        return [];
      }

      const found = [];
      const visitedDirs = new Set();

      function walk(dirFullPath, relPrefix, depth) {
        if (depth > MAX_MEMFS_DUMP_WALK_DEPTH) {
          return;
        }
        if (visitedDirs.has(dirFullPath)) {
          return;
        }
        visitedDirs.add(dirFullPath);

        let entries;
        try {
          entries = fsObj.readdir(dirFullPath);
        } catch (err) {
          if (isFsNotFoundError(err)) {
            return;
          }
          return;
        }
        if (!Array.isArray(entries)) {
          return;
        }

        for (let i = 0; i < entries.length; i += 1) {
          const name = entries[i];
          if (typeof name !== 'string' || name === '.' || name === '..' || name.length === 0) {
            continue;
          }
          if (
            name.includes('/') ||
            name.includes('\\') ||
            name.includes('\0') ||
            name.includes(':') ||
            hasControlChar(name)
          ) {
            continue;
          }
          const candidateRel = relPrefix ? `${relPrefix}/${name}` : name;
          const cleanRel = sanitizeDumpRelPath(candidateRel);
          if (!cleanRel) {
            continue;
          }
          const fullPath = `${dirFullPath}/${name}`;
          let st;
          try {
            st = fsObj.stat(fullPath);
          } catch {
            continue;
          }
          if (!st || typeof st !== 'object') {
            continue;
          }
          if (isDirMode(fsObj, st.mode)) {
            walk(fullPath, cleanRel, depth + 1);
          } else if (isFileMode(fsObj, st.mode)) {
            const sizeBytes =
              typeof st.size === 'number' && Number.isFinite(st.size) && st.size >= 0
                ? Math.floor(st.size)
                : null;
            found.push({
              relpath: cleanRel,
              fullPath,
              sizeBytes,
            });
          }
        }
      }

      walk(dumpDir, '', 0);
      found.sort(compareDumpCandidates);
      return found;
    }

    function snapshotPendingFiles(fsObj) {
      if (!fsObj) {
        return [];
      }
      const allFiles = collectDumpFiles(fsObj);
      const snapshotted = [];
      for (let i = 0; i < allFiles.length; i += 1) {
        const item = allFiles[i];
        const prevSize = uploadedSizes.get(item.relpath);
        if (prevSize !== undefined && item.sizeBytes !== null && prevSize === item.sizeBytes) {
          continue;
        }
        const copy = {
          relpath: item.relpath,
          fullPath: item.fullPath,
          sizeBytes: item.sizeBytes,
        };
        try {
          const raw = fsObj.readFile(item.fullPath);
          copy.prefetchedBytes = toUint8ArrayCopy(raw);
        } catch {
          copy.prefetchFailed = true;
        }
        snapshotted.push(copy);
      }
      return snapshotted;
    }

    async function runFlushPass(passOptions = {}) {
      if (!enabled) {
        return getStats();
      }
      const preSnapshotted =
        passOptions && Array.isArray(passOptions.preSnapshottedItems)
          ? passOptions.preSnapshottedItems
          : null;
      const fsObj = resolveFs();
      if ((!fsObj && (!preSnapshotted || preSnapshotted.length === 0)) || !fetchFn) {
        lastFlushAtMs = nowFn();
        pendingCount = 0;
        return getStats();
      }

      const toUpload = [];
      const seenRelpaths = new Set();
      if (fsObj) {
        const allFiles = collectDumpFiles(fsObj);
        for (let i = 0; i < allFiles.length; i += 1) {
          const item = allFiles[i];
          const prevSize = uploadedSizes.get(item.relpath);
          if (prevSize !== undefined && item.sizeBytes !== null && prevSize === item.sizeBytes) {
            continue;
          }
          seenRelpaths.add(item.relpath);
          toUpload.push(item);
        }
      }
      if (preSnapshotted) {
        for (let i = 0; i < preSnapshotted.length; i += 1) {
          const snap = preSnapshotted[i];
          const snapSize =
            snap.prefetchedBytes instanceof Uint8Array
              ? snap.prefetchedBytes.byteLength
              : snap.sizeBytes;
          const prevSize = uploadedSizes.get(snap.relpath);
          if (prevSize !== undefined && snapSize !== null && prevSize === snapSize) {
            continue;
          }
          if (!seenRelpaths.has(snap.relpath)) {
            seenRelpaths.add(snap.relpath);
            toUpload.push(snap);
          }
        }
        toUpload.sort(compareDumpCandidates);
      }

      if (toUpload.length === 0) {
        pendingCount = 0;
        lastFlushAtMs = nowFn();
        return getStats();
      }

      const snapshotFiles = Boolean(passOptions && passOptions.snapshotFiles === true);
      if (snapshotFiles && fsObj) {
        // Synchronously read all pending MEMFS files before the first await so teardown/onAbort
        // cannot lose queued files beyond maxConcurrentUploads.
        for (let i = 0; i < toUpload.length; i += 1) {
          const item = toUpload[i];
          if (item.prefetchedBytes instanceof Uint8Array || item.prefetchFailed) {
            continue;
          }
          try {
            const raw = fsObj.readFile(item.fullPath);
            item.prefetchedBytes = toUint8ArrayCopy(raw);
          } catch {
            item.prefetchFailed = true;
          }
        }
      }

      let remainingOrInFlight = toUpload.length;
      let failedInPass = 0;
      pendingCount = remainingOrInFlight;
      let cursor = 0;

      async function uploadOne(item) {
        let bytes;
        if (item.prefetchedBytes instanceof Uint8Array) {
          bytes = item.prefetchedBytes;
        } else if (item.prefetchFailed) {
          uploadErrors += 1;
          failedInPass += 1;
          remainingOrInFlight = Math.max(0, remainingOrInFlight - 1);
          pendingCount = remainingOrInFlight + failedInPass;
          return;
        } else {
          try {
            const raw = fsObj.readFile(item.fullPath);
            bytes = toUint8ArrayCopy(raw);
          } catch {
            uploadErrors += 1;
            failedInPass += 1;
            remainingOrInFlight = Math.max(0, remainingOrInFlight - 1);
            pendingCount = remainingOrInFlight + failedInPass;
            return;
          }
        }

        const actualSize = bytes.byteLength;
        if (item.sizeBytes === null && uploadedSizes.get(item.relpath) === actualSize) {
          remainingOrInFlight = Math.max(0, remainingOrInFlight - 1);
          pendingCount = remainingOrInFlight + failedInPass;
          return;
        }

        const encodedRel = item.relpath
          .split('/')
          .map((seg) => encodeURIComponent(seg))
          .join('/');
        const url = `${dumpEndpoint}${encodedRel}`;

        try {
          const resp = await fetchFn(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream' },
            body: bytes,
          });
          const ok = Boolean(
            resp &&
              resp.ok !== false &&
              (typeof resp.status !== 'number' || (resp.status >= 200 && resp.status < 300)),
          );
          // Drain the small JSON response body to EOF so HTTP/1.1 keep-alive returns the TCP
          // socket to Chrome's idle pool instead of tearing it down on GC and exhausting
          // Windows's 16,384 ephemeral TCP ports during large pipeline dumps (#663, #1077).
          if (resp && !resp.bodyUsed) {
            try {
              if (typeof resp.arrayBuffer === 'function') {
                await resp.arrayBuffer();
              } else if (typeof resp.text === 'function') {
                await resp.text();
              } else if (resp.body && typeof resp.body.cancel === 'function') {
                await resp.body.cancel();
              }
            } catch {
              try {
                if (resp.body && typeof resp.body.cancel === 'function') {
                  await resp.body.cancel();
                }
              } catch {
                // Ignore response body cleanup errors on aborted or mocked streams.
              }
            }
          }
          if (!ok) {
            uploadErrors += 1;
            failedInPass += 1;
          } else {
            uploadedSizes.set(item.relpath, actualSize);
            filesUploaded += 1;
            bytesUploaded += actualSize;
          }
        } catch {
          uploadErrors += 1;
          failedInPass += 1;
        } finally {
          remainingOrInFlight = Math.max(0, remainingOrInFlight - 1);
          pendingCount = remainingOrInFlight + failedInPass;
        }
      }

      const workerCount = Math.min(maxConcurrentUploads, toUpload.length);
      const workers = [];
      for (let w = 0; w < workerCount; w += 1) {
        workers.push(
          (async () => {
            while (cursor < toUpload.length) {
              const idx = cursor;
              cursor += 1;
              await uploadOne(toUpload[idx]);
            }
          })(),
        );
      }

      await Promise.all(workers);
      lastFlushAtMs = nowFn();
      return getStats();
    }

    function startFlushPass(passOptions) {
      const p = runFlushPass(passOptions).finally(() => {
        if (activeFlush === p) {
          activeFlush = null;
        }
      });
      activeFlush = p;
      return p;
    }

    let queuedSnapshotFiles = false;
    let queuedPreSnapshottedByRelpath = null;

    function mergePreSnapshottedItems(items) {
      if (!Array.isArray(items) || items.length === 0) {
        return;
      }
      if (!queuedPreSnapshottedByRelpath) {
        queuedPreSnapshottedByRelpath = new Map();
      }
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        if (!item || !item.relpath) {
          continue;
        }
        const existing = queuedPreSnapshottedByRelpath.get(item.relpath);
        if (
          !existing ||
          item.prefetchedBytes instanceof Uint8Array ||
          !(existing.prefetchedBytes instanceof Uint8Array)
        ) {
          queuedPreSnapshottedByRelpath.set(item.relpath, item);
        }
      }
    }

    function flush(flushOptions) {
      if (!enabled) {
        return Promise.resolve(getStats());
      }
      const wantsSnapshot = Boolean(flushOptions && flushOptions.snapshotFiles === true);
      if (!activeFlush) {
        return startFlushPass(wantsSnapshot ? { snapshotFiles: true } : undefined);
      }
      if (wantsSnapshot) {
        queuedSnapshotFiles = true;
        const fsObj = resolveFs();
        if (fsObj) {
          mergePreSnapshottedItems(snapshotPendingFiles(fsObj));
        }
      }
      if (!queuedFlush) {
        queuedFlush = activeFlush.then(() => {
          const nextSnapshot = queuedSnapshotFiles;
          const nextPreSnapshotted = queuedPreSnapshottedByRelpath
            ? Array.from(queuedPreSnapshottedByRelpath.values())
            : null;
          queuedSnapshotFiles = false;
          queuedPreSnapshottedByRelpath = null;
          queuedFlush = null;
          return startFlushPass(
            nextSnapshot || (nextPreSnapshotted && nextPreSnapshotted.length > 0)
              ? {
                  snapshotFiles: nextSnapshot,
                  preSnapshottedItems: nextPreSnapshotted,
                }
              : undefined,
          );
        });
      }
      return queuedFlush;
    }

    function clearTimer() {
      if (timerId !== null && typeof clearIntervalFn === 'function') {
        try {
          clearIntervalFn(timerId);
        } catch {
          // Ignore timer cleanup errors.
        }
        timerId = null;
      }
    }

    function start(modOrFs) {
      if (!enabled) {
        return false;
      }
      if (modOrFs && typeof modOrFs === 'object') {
        if (modOrFs.FS && typeof modOrFs.FS === 'object') {
          attachModule(modOrFs);
        } else if (typeof modOrFs.readdir === 'function' || typeof modOrFs.mkdir === 'function') {
          setFS(modOrFs);
        }
      }
      ensureDumpDir();
      if (timerId === null && typeof setIntervalFn === 'function') {
        timerId = setIntervalFn(() => {
          flush().catch(() => {});
        }, intervalMs);
      }
      return true;
    }

    function stop() {
      clearTimer();
      if (!enabled) {
        return Promise.resolve(getStats());
      }
      return flush({ snapshotFiles: true });
    }

    return {
      enabled,
      start,
      stop,
      flush,
      ensureDumpDir,
      attachModule,
      setFS,
      getStats,
    };
  }

  // ---------------------------------------------------------------------------
  // Wasm C-string reader & MEMFS userdata/savegame persistence controller
  // ---------------------------------------------------------------------------
  /**
   * Safely reads a NUL-terminated UTF-8 C string from Wasm linear memory.
   * Handles both Wasm64 (`BigInt`) and Wasm32 (`Number`) pointers as well as
   * `SharedArrayBuffer`-backed pthread heaps (copies out before `TextDecoder.decode`).
   */
  function readWasmCString(mod, rawPtr, maxBytes = MAX_WASM_CSTRING_BYTES) {
    if (!mod || typeof mod !== 'object' || rawPtr === null || rawPtr === undefined) {
      return '';
    }
    let ptr;
    try {
      ptr = ptrToNumber(rawPtr, 'wasmCStringPtr');
    } catch {
      return '';
    }
    if (!Number.isSafeInteger(ptr) || ptr <= 0) {
      return '';
    }
    let heapU8 = null;
    if (mod.HEAPU8 instanceof Uint8Array) {
      heapU8 = mod.HEAPU8;
    } else {
      const buf = resolveBuffer(mod.wasmMemory || mod.memory);
      if (buf) {
        heapU8 = new Uint8Array(buf);
      }
    }
    if (heapU8 && ptr < heapU8.byteLength) {
      const cap =
        typeof maxBytes === 'number' && Number.isFinite(maxBytes) && maxBytes > 0
          ? Math.floor(maxBytes)
          : MAX_WASM_CSTRING_BYTES;
      const limit = Math.min(heapU8.byteLength, ptr + cap);
      const nulIdx = heapU8.indexOf(0, ptr);
      const end = nulIdx === -1 || nulIdx > limit ? limit : nulIdx;
      if (end <= ptr) {
        return '';
      }
      const view = heapU8.subarray(ptr, end);
      if (!utf8Decoder) {
        let ascii = '';
        for (let i = 0; i < view.length; i += 1) {
          ascii += String.fromCharCode(view[i]);
        }
        return ascii;
      }
      if (isSharedArrayBuffer(heapU8.buffer)) {
        const copy = new Uint8Array(end - ptr);
        copy.set(view);
        return utf8Decoder.decode(copy);
      }
      return utf8Decoder.decode(view);
    }
    if (typeof mod.UTF8ToString === 'function') {
      try {
        const str = mod.UTF8ToString(ptr);
        return typeof str === 'string' ? str : '';
      } catch {
        return '';
      }
    }
    return '';
  }

  function parseStorageGeneration(raw) {
    if (typeof raw === 'bigint') {
      return raw >= 0n ? raw : null;
    }
    if (typeof raw === 'number' && Number.isFinite(raw) && Number.isInteger(raw) && raw >= 0) {
      return BigInt(raw);
    }
    return null;
  }

  function resolveStorageExports(mod) {
    if (!mod || typeof mod !== 'object') {
      return null;
    }
    const getGeneration =
      typeof mod._playgta6_storage_generation === 'function'
        ? mod._playgta6_storage_generation
        : typeof mod.playgta6_storage_generation === 'function'
          ? mod.playgta6_storage_generation
          : mod.asm && typeof mod.asm.playgta6_storage_generation === 'function'
            ? mod.asm.playgta6_storage_generation
            : mod.asm && typeof mod.asm._playgta6_storage_generation === 'function'
              ? mod.asm._playgta6_storage_generation
              : null;
    const takeChanged =
      typeof mod._playgta6_storage_take_changed === 'function'
        ? mod._playgta6_storage_take_changed
        : typeof mod.playgta6_storage_take_changed === 'function'
          ? mod.playgta6_storage_take_changed
          : mod.asm && typeof mod.asm.playgta6_storage_take_changed === 'function'
            ? mod.asm.playgta6_storage_take_changed
            : mod.asm && typeof mod.asm._playgta6_storage_take_changed === 'function'
              ? mod.asm._playgta6_storage_take_changed
              : null;
    if (!getGeneration || !takeChanged) {
      return null;
    }
    return { getGeneration, takeChanged };
  }

  function normalizeSaveSyncPath(rawPath) {
    if (typeof rawPath !== 'string') {
      return null;
    }
    const trimmed = rawPath.trim();
    if (!trimmed || trimmed.includes('\\') || trimmed.includes('\0') || hasControlChar(trimmed)) {
      return null;
    }
    const withLeadingSlash = trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
    const rawSegments = withLeadingSlash.split('/');
    const cleanSegments = [];
    for (let i = 0; i < rawSegments.length; i += 1) {
      const seg = rawSegments[i];
      if (!seg) {
        continue;
      }
      if (seg === '.' || seg === '..') {
        return null;
      }
      cleanSegments.push(seg);
    }
    if (cleanSegments.length < 2 || cleanSegments[0] !== 'userdata') {
      return null;
    }
    return `/${cleanSegments.join('/')}`;
  }

  function isTransientSaveEntryName(name) {
    return (
      name.startsWith('.tmp-') ||
      name.startsWith('.new-') ||
      name.startsWith('.old-')
    );
  }

  function extractFsStatMtimeMs(st, fallbackNowMs) {
    if (st && st.mtime instanceof Date) {
      const t = st.mtime.getTime();
      if (Number.isFinite(t) && t >= 0) {
        return t;
      }
    } else if (st && typeof st.mtime === 'number' && Number.isFinite(st.mtime) && st.mtime >= 0) {
      return st.mtime;
    }
    return fallbackNowMs;
  }

  /**
   * Non-blocking browser savegame persistence controller (#663 / #1605).
   *
   * Polls `playgta6_storage_generation()` on a timer and on explicit flush requests
   * (`visibilitychange` / `pagehide` / `beforeunload` / `onExit`), drains changed
   * container directories via `playgta6_storage_take_changed()`, snapshots Emscripten
   * MEMFS synchronously, and serializes writes/deletes into `UserdataStore` (IndexedDB).
   */
  function createSaveSyncController(options = {}) {
    const store =
      options.userdataStore && typeof options.userdataStore === 'object'
        ? options.userdataStore
        : null;
    const intervalMs =
      typeof options.intervalMs === 'number' &&
      Number.isFinite(options.intervalMs) &&
      options.intervalMs > 0
        ? Math.max(10, Math.floor(options.intervalMs))
        : DEFAULT_SAVE_SYNC_INTERVAL_MS;
    const reportFn = typeof options.reportFn === 'function' ? options.reportFn : null;
    const setIntervalFn =
      options.setIntervalFn !== undefined
        ? options.setIntervalFn
        : typeof setInterval === 'function'
          ? (fn, ms) => setInterval(fn, ms)
          : null;
    const clearIntervalFn =
      options.clearIntervalFn !== undefined
        ? options.clearIntervalFn
        : typeof clearInterval === 'function'
          ? (id) => clearInterval(id)
          : null;
    const nowFn = typeof options.nowFn === 'function' ? options.nowFn : () => Date.now();

    let explicitFs = options.fs || options.FS || null;
    const getFsFn = typeof options.getFS === 'function' ? options.getFS : null;
    let attachedModule = options.module && typeof options.module === 'object' ? options.module : null;
    const getModuleFn = typeof options.getModule === 'function' ? options.getModule : null;

    let timerId = null;
    let activeFlushPromise = null;
    let lastPersistedGeneration = 0n;
    let latestCapturedGeneration = 0n;
    let queuedTargetGeneration = 0n;
    const queuedSnapshots = new Map();
    const retryPaths = new Set();

    let persistedFiles = 0;
    let deletedFiles = 0;
    let flushCount = 0;
    let errorCount = 0;
    let lastFlushAtMs = null;

    function resolveModule(modOverride) {
      if (modOverride && typeof modOverride === 'object') {
        return modOverride;
      }
      if (attachedModule && typeof attachedModule === 'object') {
        return attachedModule;
      }
      if (getModuleFn) {
        try {
          const mod = getModuleFn();
          if (mod && typeof mod === 'object') {
            return mod;
          }
        } catch {
          // Ignore getter errors.
        }
      }
      return null;
    }

    function resolveFs(mod) {
      if (explicitFs && typeof explicitFs === 'object') {
        return explicitFs;
      }
      if (getFsFn) {
        try {
          const res = getFsFn();
          if (res && typeof res === 'object') {
            return res;
          }
        } catch {
          // Ignore getter errors.
        }
      }
      if (mod && mod.FS && typeof mod.FS === 'object') {
        return mod.FS;
      }
      return null;
    }

    function isDirMode(fsObj, mode) {
      if (typeof fsObj.isDir === 'function') {
        return Boolean(fsObj.isDir(mode));
      }
      return typeof mode === 'number' && (mode & 0o170000) === 0o040000;
    }

    function isFileMode(fsObj, mode) {
      if (typeof fsObj.isFile === 'function') {
        return Boolean(fsObj.isFile(mode));
      }
      return typeof mode === 'number' && (mode & 0o170000) === 0o100000;
    }

    function snapshotTargetPath(fsObj, targetPath, fallbackNowMs) {
      let st;
      try {
        st = fsObj.stat(targetPath);
      } catch (err) {
        if (isFsNotFoundError(err)) {
          return { kind: 'deleted', path: targetPath };
        }
        return { kind: 'error', path: targetPath };
      }
      if (!st || typeof st !== 'object') {
        return { kind: 'error', path: targetPath };
      }
      if (isFileMode(fsObj, st.mode)) {
        try {
          const raw = fsObj.readFile(targetPath);
          return {
            kind: 'file',
            path: targetPath,
            bytes: toUint8ArrayCopy(raw),
            mtime: extractFsStatMtimeMs(st, fallbackNowMs),
          };
        } catch {
          return { kind: 'error', path: targetPath };
        }
      }
      if (!isDirMode(fsObj, st.mode)) {
        return { kind: 'deleted', path: targetPath };
      }

      const files = [];
      const visitedDirs = new Set();
      let readErrors = 0;

      function walk(dirPath, depth) {
        if (depth > MAX_SAVE_SYNC_WALK_DEPTH || visitedDirs.has(dirPath)) {
          return;
        }
        visitedDirs.add(dirPath);
        let entries;
        try {
          entries = fsObj.readdir(dirPath);
        } catch (err) {
          if (!isFsNotFoundError(err)) {
            readErrors += 1;
          }
          return;
        }
        if (!Array.isArray(entries)) {
          return;
        }
        for (let i = 0; i < entries.length; i += 1) {
          const name = entries[i];
          if (
            typeof name !== 'string' ||
            name.length === 0 ||
            name === '.' ||
            name === '..' ||
            isTransientSaveEntryName(name)
          ) {
            continue;
          }
          const candidatePath = normalizeSaveSyncPath(`${dirPath}/${name}`);
          if (!candidatePath) {
            continue;
          }
          let childStat;
          try {
            childStat = fsObj.stat(candidatePath);
          } catch (err) {
            if (!isFsNotFoundError(err)) {
              readErrors += 1;
            }
            continue;
          }
          if (!childStat || typeof childStat !== 'object') {
            continue;
          }
          if (isDirMode(fsObj, childStat.mode)) {
            walk(candidatePath, depth + 1);
          } else if (isFileMode(fsObj, childStat.mode)) {
            try {
              const raw = fsObj.readFile(candidatePath);
              files.push({
                path: candidatePath,
                bytes: toUint8ArrayCopy(raw),
                mtime: extractFsStatMtimeMs(childStat, fallbackNowMs),
              });
            } catch {
              readErrors += 1;
            }
          }
        }
      }

      walk(targetPath, 0);
      files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
      return {
        kind: 'dir',
        path: targetPath,
        files,
        readErrors,
      };
    }

    function captureDirtySnapshotFromModule(modOverride) {
      if (!store) {
        return { captured: false };
      }
      const mod = resolveModule(modOverride);
      const fsObj = resolveFs(mod);
      const storageExports = resolveStorageExports(mod);
      if (!mod || !fsObj || !storageExports) {
        return { captured: false };
      }

      let rawGen;
      try {
        rawGen = storageExports.getGeneration();
      } catch {
        return { captured: false };
      }
      const gen = parseStorageGeneration(rawGen);
      if (gen === null) {
        return { captured: false };
      }

      const genAdvanced = gen !== latestCapturedGeneration;
      if (!genAdvanced && retryPaths.size === 0) {
        return { captured: false, gen };
      }

      const pathsToSnapshot = new Set();
      if (retryPaths.size > 0) {
        for (const retryPath of retryPaths) {
          pathsToSnapshot.add(retryPath);
        }
        retryPaths.clear();
      }

      if (genAdvanced) {
        let rawChangedPtr;
        try {
          rawChangedPtr = storageExports.takeChanged();
        } catch {
          for (const p of pathsToSnapshot) {
            retryPaths.add(p);
          }
          return { captured: false, gen };
        }
        const changedText = readWasmCString(mod, rawChangedPtr);
        if (changedText) {
          const lines = changedText.split('\n');
          for (let i = 0; i < lines.length; i += 1) {
            const normalized = normalizeSaveSyncPath(lines[i]);
            if (normalized) {
              pathsToSnapshot.add(normalized);
            }
          }
        }
        latestCapturedGeneration = gen;
        if (gen > queuedTargetGeneration) {
          queuedTargetGeneration = gen;
        }
      }

      const fallbackNow = nowFn();
      for (const targetPath of pathsToSnapshot) {
        const snap = snapshotTargetPath(fsObj, targetPath, fallbackNow);
        queuedSnapshots.set(targetPath, snap);
      }

      return { captured: true, gen };
    }

    async function listExistingKeysWithPrefix(prefix) {
      if (typeof store.listByPrefix === 'function') {
        const listed = await store.listByPrefix(prefix);
        return Array.isArray(listed) ? listed : [];
      }
      if (typeof store.listFiles === 'function') {
        const all = await store.listFiles();
        if (!Array.isArray(all)) {
          return [];
        }
        const out = [];
        for (let i = 0; i < all.length; i += 1) {
          const item = all[i];
          const key = typeof item === 'string' ? item : item && typeof item.path === 'string' ? item.path : null;
          if (key && key.startsWith(prefix)) {
            out.push(key);
          }
        }
        return out;
      }
      return [];
    }

    async function hasExactStoredFile(filePath) {
      if (typeof store.getMetadata === 'function') {
        const meta = await store.getMetadata(filePath);
        return Boolean(meta);
      }
      if (typeof store.getFile === 'function') {
        const file = await store.getFile(filePath);
        return Boolean(file);
      }
      if (typeof store.listFiles === 'function') {
        const all = await store.listFiles();
        if (Array.isArray(all)) {
          for (let i = 0; i < all.length; i += 1) {
            const item = all[i];
            const key = typeof item === 'string' ? item : item && typeof item.path === 'string' ? item.path : null;
            if (key === filePath) {
              return true;
            }
          }
        }
      }
      return false;
    }

    async function persistSnapshotBatch(batch) {
      let savedCount = 0;
      let deletedCount = 0;
      const failedPaths = [];

      for (let i = 0; i < batch.length; i += 1) {
        const entry = batch[i];
        if (!entry || !entry.path) {
          continue;
        }
        if (entry.kind === 'error') {
          failedPaths.push(entry.path);
          continue;
        }

        try {
          if (entry.kind === 'file') {
            await store.saveFile(entry.path, entry.bytes, entry.mtime);
            savedCount += 1;
          } else if (entry.kind === 'dir') {
            let entryFailed = entry.readErrors > 0;
            const livePaths = new Set();
            for (let j = 0; j < entry.files.length; j += 1) {
              const file = entry.files[j];
              livePaths.add(file.path);
              try {
                await store.saveFile(file.path, file.bytes, file.mtime);
                savedCount += 1;
              } catch {
                entryFailed = true;
              }
            }
            if (!entryFailed && typeof store.deleteFile === 'function') {
              const prefix = `${entry.path}/`;
              const existingKeys = await listExistingKeysWithPrefix(prefix);
              for (let j = 0; j < existingKeys.length; j += 1) {
                const key = existingKeys[j];
                if (!livePaths.has(key)) {
                  await store.deleteFile(key);
                  deletedCount += 1;
                }
              }
            }
            if (entryFailed) {
              failedPaths.push(entry.path);
            }
          } else if (entry.kind === 'deleted') {
            const prefix = `${entry.path}/`;
            if (typeof store.deletePrefix === 'function') {
              const removed = await store.deletePrefix(prefix);
              if (typeof removed === 'number' && Number.isFinite(removed) && removed > 0) {
                deletedCount += removed;
              }
            } else if (typeof store.deleteFile === 'function') {
              const existingKeys = await listExistingKeysWithPrefix(prefix);
              for (let j = 0; j < existingKeys.length; j += 1) {
                await store.deleteFile(existingKeys[j]);
                deletedCount += 1;
              }
            }
            if (typeof store.deleteFile === 'function' && (await hasExactStoredFile(entry.path))) {
              await store.deleteFile(entry.path);
              deletedCount += 1;
            }
          }
        } catch {
          failedPaths.push(entry.path);
        }
      }

      return { savedCount, deletedCount, failedPaths };
    }

    function getStats() {
      return {
        active: timerId !== null,
        lastPersistedGeneration: lastPersistedGeneration.toString(),
        persistedFiles,
        deletedFiles,
        flushCount,
        errorCount,
        pendingPaths: queuedSnapshots.size + retryPaths.size,
        lastFlushAtMs,
      };
    }

    async function drainUntilClean() {
      try {
        while (true) {
          captureDirtySnapshotFromModule();
          if (queuedSnapshots.size === 0) {
            if (queuedTargetGeneration > lastPersistedGeneration && retryPaths.size === 0) {
              lastPersistedGeneration = queuedTargetGeneration;
            }
            break;
          }
          const batch = Array.from(queuedSnapshots.values());
          const batchGen = queuedTargetGeneration;
          queuedSnapshots.clear();

          const res = await persistSnapshotBatch(batch);
          lastFlushAtMs = nowFn();
          flushCount += 1;
          persistedFiles += res.savedCount;
          deletedFiles += res.deletedCount;

          if (res.failedPaths.length > 0) {
            errorCount += res.failedPaths.length;
            for (let i = 0; i < res.failedPaths.length; i += 1) {
              retryPaths.add(res.failedPaths[i]);
            }
            break;
          }

          if (batchGen > lastPersistedGeneration) {
            lastPersistedGeneration = batchGen;
          }

          if (reportFn && (res.savedCount > 0 || res.deletedCount > 0)) {
            try {
              const detail =
                res.deletedCount > 0
                  ? `userdata persisted ${res.savedCount} files (${res.deletedCount} deleted), generation ${lastPersistedGeneration}`
                  : `userdata persisted ${res.savedCount} files, generation ${lastPersistedGeneration}`;
              reportFn(detail);
            } catch {
              // Save sync telemetry must never break persistence.
            }
          }
        }
      } finally {
        activeFlushPromise = null;
      }
      return getStats();
    }

    function pollAndPersist(pollOpts = {}) {
      if (!store) {
        return Promise.resolve(getStats());
      }
      if (pollOpts && pollOpts.module && typeof pollOpts.module === 'object') {
        attachedModule = pollOpts.module;
      }
      // Always snapshot synchronously before awaiting so callers (including teardown/pagehide)
      // capture the latest MEMFS bytes immediately and coalesce into the active drain loop.
      captureDirtySnapshotFromModule(pollOpts && pollOpts.module);
      if (activeFlushPromise) {
        return activeFlushPromise;
      }
      if (
        queuedSnapshots.size === 0 &&
        retryPaths.size === 0 &&
        queuedTargetGeneration <= lastPersistedGeneration
      ) {
        return Promise.resolve(getStats());
      }
      activeFlushPromise = drainUntilClean();
      return activeFlushPromise;
    }

    function attachModule(mod) {
      if (mod && typeof mod === 'object') {
        attachedModule = mod;
      }
    }

    function setFS(fsObj) {
      explicitFs = fsObj && typeof fsObj === 'object' ? fsObj : null;
    }

    function clearTimer() {
      if (timerId !== null) {
        if (clearIntervalFn) {
          try {
            clearIntervalFn(timerId);
          } catch {
            // Ignore timer cleanup errors.
          }
        }
        timerId = null;
      }
    }

    function start(modOverride) {
      if (!store) {
        return false;
      }
      if (modOverride && typeof modOverride === 'object') {
        attachedModule = modOverride;
      }
      if (timerId === null && setIntervalFn) {
        timerId = setIntervalFn(() => {
          pollAndPersist().catch(() => {});
        }, intervalMs);
      }
      pollAndPersist().catch(() => {});
      return true;
    }

    function stop() {
      clearTimer();
      if (!store) {
        return Promise.resolve(getStats());
      }
      return pollAndPersist();
    }

    return {
      enabled: Boolean(store),
      start,
      stop,
      flush: pollAndPersist,
      pollAndPersist,
      attachModule,
      setFS,
      getStats,
    };
  }

  // ---------------------------------------------------------------------------
  // Prewarm bridge & IO-worker message orchestration
  // ---------------------------------------------------------------------------
  function createRuntimePrewarmBridge(moduleOrExports, options = {}) {
    const prewarmApi = getPrewarmBridge();
    if (!prewarmApi || typeof prewarmApi.PrewarmBridge !== 'function') {
      return null;
    }
    const opts = options && typeof options === 'object' ? Object.assign({}, options) : {};
    if (moduleOrExports && typeof moduleOrExports === 'object') {
      opts.module = moduleOrExports;
    }
    if (typeof opts.getMemory !== 'function') {
      opts.getMemory = () => resolveRuntimeMemoryBuffer(opts.module, opts.memory || null);
    }
    return new prewarmApi.PrewarmBridge(opts);
  }

  function loadPrewarmWarmList(moduleOrExports, bytes, options = {}) {
    if (!getPrewarmBridge() || typeof getPrewarmBridge().resolvePrewarmWasmApi !== 'function') {
      return -1;
    }
    const opts = options && typeof options === 'object' ? Object.assign({}, options) : {};
    if (typeof opts.getMemory !== 'function') {
      opts.getMemory = () => resolveRuntimeMemoryBuffer(moduleOrExports, opts.memory || null);
    }
    const api = getPrewarmBridge().resolvePrewarmWasmApi(moduleOrExports, opts);
    if (!api.hasLoadList) {
      return -1;
    }
    const parsed = getPrewarmBridge().parseWarmList(bytes);
    if (!parsed.ok) {
      return -1;
    }
    try {
      return api.loadList(bytes);
    } catch {
      return -1;
    }
  }

  function readPrewarmProgress(moduleOrExports, options = {}) {
    if (!getPrewarmBridge() || typeof getPrewarmBridge().resolvePrewarmWasmApi !== 'function') {
      return null;
    }
    if (!moduleOrExports || typeof moduleOrExports !== 'object') {
      return null;
    }
    const opts = options && typeof options === 'object' ? Object.assign({}, options) : {};
    if (typeof opts.getMemory !== 'function') {
      opts.getMemory = () => resolveRuntimeMemoryBuffer(moduleOrExports, opts.memory || null);
    }
    const api = getPrewarmBridge().resolvePrewarmWasmApi(moduleOrExports, opts);
    if (!api.hasProgress) {
      return null;
    }
    try {
      return api.progress();
    } catch {
      return null;
    }
  }

  function savePrewarmWarmList(moduleOrExports, options = {}) {
    if (!getPrewarmBridge() || typeof getPrewarmBridge().resolvePrewarmWasmApi !== 'function') {
      return null;
    }
    if (!moduleOrExports || typeof moduleOrExports !== 'object') {
      return null;
    }
    const opts = options && typeof options === 'object' ? Object.assign({}, options) : {};
    if (typeof opts.getMemory !== 'function') {
      opts.getMemory = () => resolveRuntimeMemoryBuffer(moduleOrExports, opts.memory || null);
    }
    const api = getPrewarmBridge().resolvePrewarmWasmApi(moduleOrExports, opts);
    if (!api.hasSaveList) {
      return null;
    }
    try {
      return api.saveList();
    } catch {
      return null;
    }
  }

  function handleIoWorkerMessage(data, hooks = {}) {
    if (!data || typeof data !== 'object') {
      return false;
    }
    const state =
      hooks.state && typeof hooks.state === 'object'
        ? hooks.state
        : typeof coordinatorDefaults.getIoWorkerState === 'function'
          ? coordinatorDefaults.getIoWorkerState()
          : { mailboxAttached: false, mailboxLanes: 0, lastStats: null };
    const emitToMain =
      typeof hooks.postToMain === 'function' ? hooks.postToMain : typeof coordinatorDefaults.getPostToMain === 'function' ? coordinatorDefaults.getPostToMain() : null;
    const emitProgress = typeof hooks.postProgress === 'function' ? hooks.postProgress : typeof coordinatorDefaults.postProgress === 'function' ? coordinatorDefaults.postProgress : NOOP_FALSE;
    const onReady = typeof hooks.onWorkerReady === 'function' ? hooks.onWorkerReady : null;
    const requestStats = typeof hooks.requestStats === 'function' ? hooks.requestStats : null;

    if (data.ready) {
      if (onReady) onReady('io_worker', data.summary);
      return true;
    }
    if (data.mailboxAttached === true) {
      state.mailboxAttached = true;
      if (data.mailboxLanes !== undefined) {
        state.mailboxLanes = toSafeIoNonNegInt(data.mailboxLanes, state.mailboxLanes);
      }
      _ioMailboxStateScratch.mailboxAttached = true;
      _ioMailboxStateScratch.mailboxLanes = state.mailboxLanes;
      const snapshot = sanitizeIoWorkerStats(state.lastStats, _ioMailboxStateScratch);
      state.lastStats = snapshot;
      if (emitToMain) {
        try {
          emitToMain({
            type: 'io-stats',
            mailboxAttached: true,
            mailboxLanes: snapshot.mailboxLanes,
            ioWorkerStats: snapshot,
            timestamp: Date.now(),
          });
        } catch {
          // Non-fatal IO telemetry forward error.
        }
      }
      if (requestStats) {
        try {
          requestStats();
        } catch {
          // Non-fatal stats poll error.
        }
      }
      return true;
    }
    if (data.mailboxDetached === true) {
      state.mailboxAttached = false;
      state.mailboxLanes = 0;
      _ioMailboxStateScratch.mailboxAttached = false;
      _ioMailboxStateScratch.mailboxLanes = 0;
      const snapshot = sanitizeIoWorkerStats(state.lastStats, _ioMailboxStateScratch);
      state.lastStats = snapshot;
      if (emitToMain) {
        try {
          emitToMain({
            type: 'io-stats',
            mailboxAttached: false,
            mailboxLanes: 0,
            ioWorkerStats: snapshot,
            timestamp: Date.now(),
          });
        } catch {
          // Non-fatal IO telemetry forward error.
        }
      }
      return true;
    }
    if (data.stats && typeof data.stats === 'object') {
      _ioMailboxStateScratch.mailboxAttached =
        typeof data.stats.mailboxAttached === 'boolean'
          ? data.stats.mailboxAttached
          : state.mailboxAttached;
      _ioMailboxStateScratch.mailboxLanes =
        data.stats.mailboxLanes !== undefined ? data.stats.mailboxLanes : state.mailboxLanes;
      const snapshot = sanitizeIoWorkerStats(data.stats, _ioMailboxStateScratch);
      state.mailboxAttached = snapshot.mailboxAttached;
      if (snapshot.mailboxLanes > 0) {
        state.mailboxLanes = snapshot.mailboxLanes;
      }
      state.lastStats = snapshot;
      if (emitToMain) {
        const payload = {
          type: 'io-stats',
          mailboxAttached: snapshot.mailboxAttached,
          mailboxLanes: snapshot.mailboxLanes,
          ioWorkerStats: snapshot,
          stats: snapshot,
          timestamp: Date.now(),
        };
        if (data.id !== undefined) {
          payload.id = data.id;
        }
        try {
          emitToMain(payload);
        } catch {
          // Non-fatal IO stats forward error.
        }
      }
      return true;
    }
    if (data.error) {
      emitProgress({ error: `io_worker: ${data.error}` });
      return true;
    }
    return false;
  }

  const api = {
    DEFAULT_HTTPFS_MAILBOX_LANES,
    DEFAULT_GUEST_MANIFEST_RELATIVE,
    V8_SIDE_MODULE_CAP_BYTES,
    V8_SIDE_MODULE_WARN_RATIO,
    DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
    DEFAULT_MEMFS_PIPELINE_DUMP_DIR,
    DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT,
    DEFAULT_MEMFS_PIPELINE_DUMP_INTERVAL_MS,
    DEFAULT_MEMFS_PIPELINE_DUMP_MAX_CONCURRENT_UPLOADS,
    DEFAULT_SAVE_SYNC_INTERVAL_MS,
    DEFAULT_SAVE_ROOT,
    FLUSH_PIPELINE_DUMPS_MESSAGE_TYPE,
    FLUSH_PIPELINE_DUMP_MESSAGE_TYPE,
    PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE,
    FLUSH_USERDATA_MESSAGE_TYPE,
    USERDATA_FLUSHED_MESSAGE_TYPE,
    WASM_WIRE_BINARY_KEYS,
    WASM_WIRE_COLLECTION_KEYS,
    bindCoordinatorDefaults,
    resolveBuffer,
    resolveRuntimeMemoryBuffer,
    allocateHttpfsMailboxPool,
    createWorkerBootInitPayloads,
    createWorkerBootInitPayloadsWithTransfers,
    loadGuestManifest,
    createRuntimeLocateFile,
    isCompiledWasmModule,
    getBinaryWireInfo,
    isWritableOwnProp,
    recordSideModuleByteSize,
    trackWireBytesInFlightDelta,
    recordDroppedWasmWireBytes,
    recordDroppedPreloadBytes,
    recordTransferredArrayBuffers,
    recordStreamingCompile,
    recordFallbackCompile,
    recordSharedModulesDeliveredToPthreads,
    getWasmMemoryTelemetry,
    resetWasmMemoryTelemetry,
    collectTransferableArrayBuffers,
    releaseWireBytesFromObject,
    stripWireBytesFromSharedModules,
    compileWasmModuleStreaming,
    createSharedWasmModuleCache,
    isFsExistsError,
    isFsNotFoundError,
    toUint8ArrayCopy,
    compareDumpCandidates,
    createMemfsPipelineDumpSyncer,
    readWasmCString,
    parseStorageGeneration,
    resolveStorageExports,
    normalizeSaveSyncPath,
    isTransientSaveEntryName,
    extractFsStatMtimeMs,
    createSaveSyncController,
    createRuntimePrewarmBridge,
    loadPrewarmWarmList,
    readPrewarmProgress,
    savePrewarmWarmList,
    handleIoWorkerMessage,
    sanitizeAssetUrl,
    clearCaches,
    reset: clearCaches,
    getCacheStats,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6LoaderAssetManifest = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
