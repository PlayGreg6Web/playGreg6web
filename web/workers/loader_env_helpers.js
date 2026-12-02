'use strict';

// Environment detection, Emscripten pthread-worker detection, URL/HTTPFS/manifest/config
// normalization, and bounded option-parsing helpers extracted from web/loader.js (Issue #2294).
//
// Zero external dependencies; dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_env_helpers.js')` -> `globalThis.PlayGta6LoaderEnvHelpers`)
// and Node.js CommonJS (`module.exports`).

(function initPlayGta6LoaderEnvHelpers(root) {
  const EMSCRIPTEN_PTHREAD_WORKER_NAME = 'em-pthread';
  const EMSCRIPTEN_PTHREAD_WORKER_PREFIX = `${EMSCRIPTEN_PTHREAD_WORKER_NAME}-`;
  const EMPTY_OPTS = Object.freeze({});
  const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
  const WASM_METRICS_TABLE_SIZE_KEYS = Object.freeze([
    'totalTableSize',
    'total_table_size',
    'tableSize',
    'table_size',
    'wasmTableSize',
    'wasm_table_size',
  ]);
  const WASM_METRICS_TOP_TABLE_SIZE_KEYS = Object.freeze([
    'totalTableSize',
    'total_table_size',
    'wasmTableSize',
    'wasm_table_size',
  ]);
  const WASM_METRICS_GOT_FUNC_KEYS = Object.freeze([
    'totalGotFuncImports',
    'total_got_func_imports',
    'gotFuncImports',
    'got_func_imports',
  ]);
  const WASM_METRICS_SIDE_COUNT_KEYS = Object.freeze(['sideModuleCount', 'side_module_count']);
  const WASM_METRICS_OPTIONAL_SPECS = Object.freeze([
    Object.freeze([
      'totalGotMemImports',
      Object.freeze(['totalGotMemImports', 'total_got_mem_imports', 'gotMemImports', 'got_mem_imports']),
    ]),
    Object.freeze([
      'totalWasmBytes',
      Object.freeze(['totalWasmBytes', 'total_wasm_bytes', 'wasmBytes', 'wasm_bytes']),
    ]),
    Object.freeze([
      'mainWasmBytes',
      Object.freeze(['mainWasmBytes', 'main_wasm_bytes', 'runtimeWasmBytes', 'runtime_wasm_bytes']),
    ]),
    Object.freeze([
      'sideModulesTotalBytes',
      Object.freeze(['sideModulesTotalBytes', 'side_modules_total_bytes']),
    ]),
    Object.freeze(['shardCount', Object.freeze(['shardCount', 'shard_count'])]),
    Object.freeze([
      'dispatchShardCount',
      Object.freeze(['dispatchShardCount', 'dispatch_shard_count']),
    ]),
    Object.freeze(['functionCount', Object.freeze(['functionCount', 'function_count'])]),
    Object.freeze([
      'exportedFunctionCount',
      Object.freeze(['exportedFunctionCount', 'exported_function_count']),
    ]),
  ]);
  const MANIFEST_INDIRECT_DISPATCH_KEYS = Object.freeze(['indirectDispatch', 'indirect_dispatch']);
  const MANIFEST_MAX_CONCURRENT_PTHREAD_KEYS = Object.freeze([
    'maxConcurrentPthreadLoads',
    'max_concurrent_pthread_loads',
  ]);
  const MANIFEST_RUNTIME_SCRIPT_KEYS = Object.freeze(['runtimeScriptUrl', 'runtimeJs', 'runtime_js']);
  const SIDE_MODULE_ENTRY_BYTES_KEYS = Object.freeze([
    'wasmBytes',
    'wasm_bytes',
    'byteLength',
    'byte_length',
    'sizeBytes',
    'size_bytes',
    'size',
    'bytes',
  ]);
  const SIDE_MODULE_BUDGET_BYTES_KEYS = Object.freeze([
    'byteLength',
    'byte_length',
    'wasmBytes',
    'wasm_bytes',
    'sizeBytes',
    'size_bytes',
    'size',
    'bytes',
  ]);
  const SIDE_MODULE_SHARD_KEYS = Object.freeze(['shardCount', 'shard_count', 'shards']);
  const LARGEST_SIDE_MODULE_BYTES_KEYS = Object.freeze([
    'largestSideModuleBytes',
    'largest_side_module_bytes',
  ]);
  const PTHREAD_CMD_LOAD = 'load';
  const PTHREAD_CMD_LOADED = 'loaded';
  const PTHREAD_CMD_RUN = 'run';
  const PTHREAD_CMD_OBJECT_TRANSFER = 'objectTransfer';
  // Emscripten 7.0.1 numeric pthread command ids (dist/runtime.js: CMD_LOAD=1, CMD_RUN=2, CMD_LOADED=3).
  const PTHREAD_CMD_LOAD_NUMERIC = 1;
  const PTHREAD_CMD_RUN_NUMERIC = 2;
  const PTHREAD_CMD_LOADED_NUMERIC = 3;
  // Each in-flight CMD_LOAD instantiates the guest parts in a new isolate; all isolates share V8's 4 GiB
  // pointer-compression cage. 8 survives warm relaunches with lazy GOT entries (#2419); 16 overflowed it before them.
  const DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS = 16;
  const DEFAULT_HTTPFS_MAILBOX_LANES = 8;
  const DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS = 4;
  const DEFAULT_RUNTIME_SCRIPT_RELATIVE = './dist/runtime.js';
  const DEFAULT_RUNTIME_SCRIPT_FALLBACK = 'dist/runtime.js';
  const DEFAULT_MEMFS_PIPELINE_DUMP_DIR = '/pg6_dump';
  const DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT = '/__pg6_dump/';
  const DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS = 250;
  const DEFAULT_AUDIO_RING_MAX_RETRIES = 120;
  const INPUT_STATE_BYTES = 40;
  const RELAUNCH_SELF_EXIT_CODE = 0x52454c4e;
  const GUEST_RELAUNCH_MESSAGE_TYPE = 'guest-relaunch';
  const V8_SIDE_MODULE_CAP_BYTES = 1024 * 1024 * 1024;
  const V8_SIDE_MODULE_WARN_RATIO = 0.85;
  const INDIRECT_DISPATCH_MODES = new Set(['shard', 'table']);
  const ABSOLUTE_URL_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;
  const GAME_PACKAGE_HTTPFS_EXT_RE = /\.(?:rpf|ttpf|dll|png|xvd|xvc|bin|pri)$/i;
  const WIN32_DRIVE_PATH_RE = /^(?:\\\\[?.]\\|\/\/[?.]\/)?([A-Za-z]):(.*)$/;
  const BOOT_INIT_FORWARD_KEYS = Object.freeze([
    'shaderPackUrl',
    'reflectionManifestUrl',
    'pgimUrl',
    'bootBase',
    'gameBase',
    'programManifestUrl',
    // #1077: opt-in `?opfsL2=0` bypass of the io_worker OPFS L2 hot-file cache.
    'opfsL2Enabled',
  ]);
  const AUDIO_RING_REASON = Object.freeze({
    OK: 'ok',
    NULL_PTR: 'null_ptr',
    NO_EXPORT: 'no_export',
    WORKER_NOT_READY: 'worker_not_ready',
    INVALID_STRUCT: 'invalid_struct',
  });
  const AUDIO_RING_REASON_SET = new Set(Object.values(AUDIO_RING_REASON));
  const AUDIO_CONTEXT_STATE_MAP = Object.freeze({
    active: 'active',
    running: 'running',
    worklet: 'worklet',
    live: 'live',
    playing: 'playing',
    suspended: 'suspended',
    paused: 'suspended',
    interrupted: 'interrupted',
    closed: 'closed',
    stopped: 'closed',
    'headless-drain': 'headless-drain',
    headless: 'headless',
    unavailable: 'unavailable',
    unsupported: 'unsupported',
    error: 'error',
  });

  // ---------------------------------------------------------------------------
  // Environment, Worker & Emscripten pthread detection
  // ---------------------------------------------------------------------------

  function isEmscriptenPthreadWorkerName(name) {
    if (typeof name !== 'string') {
      return false;
    }
    return (
      name === EMSCRIPTEN_PTHREAD_WORKER_NAME ||
      name.startsWith(EMSCRIPTEN_PTHREAD_WORKER_PREFIX)
    );
  }

  function isEmscriptenPthreadWorker(scope) {
    return Boolean(scope && isEmscriptenPthreadWorkerName(scope.name));
  }

  function isPthreadLoadMessage(msg) {
    return Boolean(
      msg &&
        typeof msg === 'object' &&
        (msg.cmd === PTHREAD_CMD_LOAD_NUMERIC ||
          msg.cmd === PTHREAD_CMD_LOAD ||
          msg.cmd === 'CMD_LOAD'),
    );
  }

  function isPthreadLoadedMessage(msg) {
    return Boolean(
      msg &&
        typeof msg === 'object' &&
        (msg.cmd === PTHREAD_CMD_LOADED_NUMERIC ||
          msg.cmd === PTHREAD_CMD_LOADED ||
          msg.cmd === 'CMD_LOADED'),
    );
  }

  function isPthreadPostLoadMessage(msg) {
    return Boolean(
      msg &&
        typeof msg === 'object' &&
        (msg.cmd === PTHREAD_CMD_RUN_NUMERIC ||
          msg.cmd === PTHREAD_CMD_RUN ||
          msg.cmd === 'CMD_RUN' ||
          msg.cmd === PTHREAD_CMD_OBJECT_TRANSFER ||
          msg.cmd === 'CMD_OBJECT_TRANSFER'),
    );
  }

  function isPthreadBootstrapControlMessage(msg) {
    return Boolean(
      msg &&
        typeof msg === 'object' &&
        (msg.__playgta6_httpfs_sab ||
          msg.__playgta6_httpfs_sabs ||
          msg.__playgta6_httpfs_lane_sab ||
          msg.__playgta6_tx_port),
    );
  }

  function detectRuntimeEnvironment(scope) {
    const target =
      scope && typeof scope === 'object'
        ? scope
        : typeof self !== 'undefined'
          ? self
          : typeof globalThis !== 'undefined'
            ? globalThis
            : null;
    const isPthreadWorker = isEmscriptenPthreadWorker(target);
    const hasImportScripts = Boolean(
      (target && typeof target.importScripts === 'function') ||
        typeof importScripts === 'function',
    );
    const hasWindow = Boolean(
      target && typeof target.window === 'object' && target.window === target,
    );
    const isNode = Boolean(
      typeof process !== 'undefined' &&
        process &&
        process.versions &&
        typeof process.versions.node === 'string',
    );
    const isWorker = Boolean(!hasWindow && (hasImportScripts || isPthreadWorker));
    return {
      isWorker,
      isPthreadWorker,
      isNode,
      hasSharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
      hasAtomics: typeof Atomics !== 'undefined',
      hasBroadcastChannel: Boolean(
        (target && typeof target.BroadcastChannel === 'function') ||
          typeof BroadcastChannel === 'function',
      ),
      hasMessageChannel: Boolean(
        (target && typeof target.MessageChannel === 'function') ||
          typeof MessageChannel === 'function',
      ),
      hasWebAssembly: Boolean(
        (target && target.WebAssembly && typeof target.WebAssembly === 'object') ||
          (typeof WebAssembly !== 'undefined' && typeof WebAssembly === 'object'),
      ),
      hasUrl: typeof URL === 'function',
    };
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

  function isSharedArrayBufferValue(buf) {
    return typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer;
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

  function isSupportedInputBuffer(buf) {
    if (!buf) {
      return false;
    }
    const validType = buf instanceof ArrayBuffer || isSharedArrayBufferValue(buf);
    return validType && buf.byteLength >= INPUT_STATE_BYTES;
  }

  function canUseAtomicsOnInt32View(atomics, view, isShared) {
    if (
      !atomics ||
      typeof atomics.load !== 'function' ||
      typeof atomics.store !== 'function' ||
      typeof atomics.add !== 'function'
    ) {
      return false;
    }
    if (isShared) {
      return true;
    }
    try {
      atomics.load(view, 0);
      return true;
    } catch {
      return false;
    }
  }

  function tryOpenBroadcastChannel(BroadcastChannelCtor, channelName) {
    if (typeof BroadcastChannelCtor !== 'function') {
      return null;
    }
    try {
      return new BroadcastChannelCtor(channelName);
    } catch {
      return null;
    }
  }

  function closeBroadcastChannel(ch) {
    if (!ch || typeof ch.close !== 'function') {
      return;
    }
    try {
      ch.close();
    } catch {
      // Ignore BroadcastChannel close errors.
    }
  }

  function resolveMessageChannelCtor(explicitCtor, scope) {
    if (explicitCtor !== undefined) {
      return typeof explicitCtor === 'function' ? explicitCtor : null;
    }
    if (scope && typeof scope.MessageChannel === 'function') {
      return scope.MessageChannel;
    }
    if (typeof self !== 'undefined' && self && typeof self.MessageChannel === 'function') {
      return self.MessageChannel;
    }
    if (typeof MessageChannel === 'function') {
      return MessageChannel;
    }
    return null;
  }

  function closeMessagePort(port) {
    if (!port || typeof port !== 'object') {
      return;
    }
    try {
      port.onmessage = null;
    } catch {
      // Ignore errors clearing MessagePort handler.
    }
    if (typeof port.close === 'function') {
      try {
        port.close();
      } catch {
        // Ignore MessagePort close errors.
      }
    }
  }

  /**
   * Send one payload on a short-lived BroadcastChannel and close it immediately in `finally`.
   * Keeps send-only threads (especially Emscripten pthreads running Wasm or `Atomics.wait`) from
   * holding open BroadcastChannel receive queues that never drain.
   */
  function postBroadcastOnce(BroadcastChannelCtor, channelName, payload) {
    const ch = tryOpenBroadcastChannel(BroadcastChannelCtor, channelName);
    if (!ch) {
      return false;
    }
    try {
      if (typeof ch.postMessage !== 'function') {
        return false;
      }
      ch.postMessage(payload);
      return true;
    } catch {
      return false;
    } finally {
      closeBroadcastChannel(ch);
    }
  }

  // ---------------------------------------------------------------------------
  // Bounded option parsing & numeric/ABI helpers
  // ---------------------------------------------------------------------------

  function normalizeBoundedIntOption(value, fallback, min = 0, max = Number.MAX_SAFE_INTEGER) {
    if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n)) {
      return fallback;
    }
    const floored = Math.floor(n);
    if (floored < min) {
      return fallback;
    }
    return floored > max ? max : floored;
  }

  function normalizeHttpfsMailboxLanes(value, fallback = DEFAULT_HTTPFS_MAILBOX_LANES) {
    const defaultLanes =
      Number.isInteger(fallback) && fallback >= 1 ? fallback : DEFAULT_HTTPFS_MAILBOX_LANES;
    if (value === undefined || value === null || value === '') {
      return defaultLanes;
    }
    const parsed = Number(value);
    if (!Number.isFinite(parsed) || parsed < 1) {
      return defaultLanes;
    }
    return Math.floor(parsed);
  }

  function normalizeMaxConcurrentPthreadLoads(
    value,
    fallback = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
  ) {
    if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function normalizeMaxInFlightGpuPresents(value, fallback = DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS) {
    if (typeof value === 'number' && Number.isInteger(value) && value >= 1) {
      return value;
    }
    return fallback;
  }

  function sanitizeAudioRingReason(reason) {
    if (typeof reason === 'string') {
      const normalized = reason.trim().toLowerCase();
      if (AUDIO_RING_REASON_SET.has(normalized)) {
        return normalized;
      }
      if (
        normalized === 'no-audio-worker' ||
        normalized === 'audio-worker-not-ready' ||
        normalized === 'post-message-error'
      ) {
        return AUDIO_RING_REASON.WORKER_NOT_READY;
      }
      if (normalized === 'non-shared-buffer' || normalized === 'no-audio-ring') {
        return AUDIO_RING_REASON.INVALID_STRUCT;
      }
    }
    return AUDIO_RING_REASON.INVALID_STRUCT;
  }

  function normalizeAudioRingRetryIntervalMs(
    value,
    fallback = DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS,
  ) {
    if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function normalizeAudioRingMaxRetries(value, fallback = DEFAULT_AUDIO_RING_MAX_RETRIES) {
    if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function normalizeAudioContextStateValue(value) {
    if (typeof value !== 'string') {
      return null;
    }
    const key = value.trim().toLowerCase();
    if (!key) {
      return null;
    }
    return Object.prototype.hasOwnProperty.call(AUDIO_CONTEXT_STATE_MAP, key)
      ? AUDIO_CONTEXT_STATE_MAP[key]
      : null;
  }

  function sanitizeAudioBridgeSampleRate(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return null;
    }
    return Math.floor(value);
  }

  function sanitizeAudioBridgeChannels(value) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 8) {
      return null;
    }
    return value;
  }

  function extractAudioRingSab(msg, options = {}) {
    if (!msg || typeof msg !== 'object') {
      return null;
    }
    const allowGenericSab = Boolean(options && options.allowGenericSab === true);
    if (isSharedArrayBuffer(msg.ringSab)) {
      return msg.ringSab;
    }
    if (isSharedArrayBuffer(msg.audioSab)) {
      return msg.audioSab;
    }
    if (allowGenericSab && isSharedArrayBuffer(msg.sab)) {
      return msg.sab;
    }
    return null;
  }

  function isGpuRingControlMessage(msg) {
    return Boolean(
      msg &&
        typeof msg === 'object' &&
        (msg.attachRing ||
          msg.drainRing ||
          msg.type === 'attach-ring' ||
          msg.type === 'drain-ring'),
    );
  }

  function isAudioContextStateMessage(msg) {
    if (!msg || typeof msg !== 'object') {
      return false;
    }
    return (
      msg.setOutputState === true ||
      msg.type === 'audio-context-state' ||
      msg.type === 'output-state'
    );
  }

  function isAudioRingSabMessage(msg) {
    if (!msg || typeof msg !== 'object' || isGpuRingControlMessage(msg)) {
      return false;
    }
    if (
      msg.attachRingSab === true ||
      msg.type === 'attach-ring-sab' ||
      msg.type === 'attachRingSab' ||
      msg.type === 'attach-sab' ||
      msg.type === 'audio-sab' ||
      msg.type === 'set-audio-sab'
    ) {
      return true;
    }
    return isSharedArrayBuffer(msg.audioSab) || isSharedArrayBuffer(msg.ringSab);
  }

  /** Progress payload asking the page to relaunch the guest, or null for any other exit status. */
  function guestRelaunchPayload(status) {
    // Emscripten may report the int32 status sign-extended; compare as uint32.
    if (typeof status !== 'number' || !Number.isFinite(status)) {
      return null;
    }
    if (status >>> 0 !== RELAUNCH_SELF_EXIT_CODE) {
      return null;
    }
    return { type: GUEST_RELAUNCH_MESSAGE_TYPE, exitCode: RELAUNCH_SELF_EXIT_CODE };
  }

  function ptrToNumber(value, label = 'pointer') {
    if (typeof value === 'bigint') {
      if (value < 0n || value > MAX_SAFE_BIGINT) {
        throw new RangeError(`${label} out of addressable range: ${value}`);
      }
      return Number(value);
    }
    if (typeof value === 'number') {
      if (!Number.isFinite(value) || value < 0 || !Number.isInteger(value)) {
        throw new RangeError(`${label} must be a non-negative integer: ${value}`);
      }
      return value;
    }
    throw new TypeError(`${label} must be a BigInt or Number`);
  }

  function pickFirstDefined(obj, keys) {
    if (!obj || typeof obj !== 'object') {
      return undefined;
    }
    for (let i = 0; i < keys.length; i += 1) {
      const val = obj[keys[i]];
      if (val !== undefined && val !== null && val !== '') {
        return val;
      }
    }
    return undefined;
  }

  function toOptionalNonNegativeInt(value) {
    if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
      return null;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return null;
    }
    return Math.floor(n);
  }

  function toNonNegativeIntLocal(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function collectBootBridgeInitFields(src) {
    const extra = {};
    if (!src || typeof src !== 'object') {
      return extra;
    }
    for (let i = 0; i < BOOT_INIT_FORWARD_KEYS.length; i += 1) {
      const key = BOOT_INIT_FORWARD_KEYS[i];
      if (src[key] !== undefined) {
        extra[key] = src[key];
      }
    }
    return extra;
  }

  // ---------------------------------------------------------------------------
  // URL, HTTPFS path, side-module, guest manifest & dump config normalization
  // ---------------------------------------------------------------------------

  function ensureTrailingSlash(base) {
    if (typeof base !== 'string' || base.length === 0) {
      return '';
    }
    return base.endsWith('/') ? base : `${base}/`;
  }

  function sanitizeHttpfsRelPath(relPath) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      throw new Error('HTTPFS path must be a non-empty string');
    }
    const len = relPath.length;
    for (let i = 0; i < len; i += 1) {
      const c = relPath.charCodeAt(i);
      if (c === 92 /* '\\' */ || c === 0) {
        throw new Error(`Invalid HTTPFS path: ${relPath}`);
      }
    }
    let start = 0;
    while (start < len && relPath.charCodeAt(start) === 47 /* '/' */) {
      start += 1;
    }
    if (start >= len) {
      throw new Error(`Invalid HTTPFS path: ${relPath}`);
    }
    let segStart = start;
    for (let i = start; i <= len; i += 1) {
      if (i === len || relPath.charCodeAt(i) === 47 /* '/' */) {
        const segLen = i - segStart;
        if (
          segLen === 0 ||
          (segLen === 1 && relPath.charCodeAt(segStart) === 46 /* '.' */) ||
          (segLen === 2 &&
            relPath.charCodeAt(segStart) === 46 &&
            relPath.charCodeAt(segStart + 1) === 46)
        ) {
          throw new Error(`Invalid HTTPFS path segment in: ${relPath}`);
        }
        segStart = i + 1;
      }
    }
    return start === 0 ? relPath : relPath.slice(start);
  }

  function basenameOfPath(posixPath) {
    const slash = posixPath.lastIndexOf('/');
    return slash < 0 ? posixPath : posixPath.slice(slash + 1);
  }

  function isDataPinnedHttpfsPath(cleanPath) {
    const base = basenameOfPath(cleanPath).toLowerCase();
    if (base === 'data-manifest.json' || base === 'bootset.json') {
      return true;
    }
    return base.endsWith('.rpf');
  }

  function isManifestPinnedHttpfsPath(cleanPath) {
    const base = basenameOfPath(cleanPath).toLowerCase();
    return base === 'data-manifest.json' || base === 'bootset.json';
  }

  function isExplicitBootHttpfsPath(cleanPath) {
    const len = cleanPath.length;
    if (len < 4) return false;
    const c0 = cleanPath.charCodeAt(0);
    if (c0 !== 98 /* 'b' */ && c0 !== 66 /* 'B' */) return false;
    if (len === 4) {
      return cleanPath.toLowerCase() === 'boot';
    }
    return cleanPath.charCodeAt(4) === 47 /* '/' */ && cleanPath.slice(0, 4).toLowerCase() === 'boot';
  }

  function isBootRoutedHttpfsPath(cleanPath) {
    if (isExplicitBootHttpfsPath(cleanPath)) {
      return true;
    }
    const baseLower = basenameOfPath(cleanPath).toLowerCase();
    return baseLower === 'program-manifest.json' || baseLower.endsWith('.pgim');
  }

  function isGamePrefixedHttpfsPath(cleanPath) {
    const len = cleanPath.length;
    if (len < 4) return false;
    const c0 = cleanPath.charCodeAt(0);
    if (c0 !== 103 /* 'g' */ && c0 !== 71 /* 'G' */) return false;
    if (len === 4) {
      return cleanPath.toLowerCase() === 'game';
    }
    return cleanPath.charCodeAt(4) === 47 /* '/' */ && cleanPath.slice(0, 4).toLowerCase() === 'game';
  }

  function isGamePackageHttpfsPath(cleanPath) {
    const base = basenameOfPath(cleanPath).toLowerCase();
    if (base === 'microsoftgame.config') {
      return true;
    }
    return GAME_PACKAGE_HTTPFS_EXT_RE.test(base);
  }

  function stripBootPrefix(cleanPath) {
    if (!isExplicitBootHttpfsPath(cleanPath)) {
      return cleanPath;
    }
    return cleanPath.length === 4 ? '' : cleanPath.slice(5);
  }

  function stripGamePrefix(cleanPath) {
    if (!isGamePrefixedHttpfsPath(cleanPath)) {
      return cleanPath;
    }
    return cleanPath.length === 4 ? '' : cleanPath.slice(5);
  }

  function joinHttpfsBase(base, rel) {
    const prefix = ensureTrailingSlash(base) || '/data/';
    if (!rel) {
      return prefix;
    }
    const rawTail = typeof rel === 'string' ? rel : String(rel);
    let start = 0;
    const len = rawTail.length;
    while (start < len && rawTail.charCodeAt(start) === 47 /* '/' */) {
      start += 1;
    }
    if (start >= len) {
      return prefix;
    }
    const tail = start === 0 ? rawTail : rawTail.slice(start);
    return `${prefix}${tail}`;
  }

  /**
   * Route guest HTTPFS paths: `boot/...`, `program-manifest.json`, and `*.pgim` go to
   * `bootBase` when configured; Xbox game package/drive paths (`G:\...`, `game/...`,
   * `*.rpf`, `*.dll`, `MicrosoftGame.Config`, etc.) go to `gameBase` when configured;
   * `data-manifest.json`, `bootset.json`, and fallback paths resolve on `dataBase`.
   */
  function normalizeBootHttpfsPath(relPath, options = EMPTY_OPTS) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      throw new Error('HTTPFS path must be a non-empty string');
    }
    if (relPath.indexOf('\0') !== -1) {
      throw new Error(`Invalid HTTPFS path: ${relPath}`);
    }

    const dataBase = options && options.dataBase !== undefined ? options.dataBase : '/data/';
    const bootBase =
      options && typeof options.bootBase === 'string' ? options.bootBase.trim() : '';
    const gameBase =
      options && typeof options.gameBase === 'string' ? options.gameBase.trim() : '';

    let hadDrivePrefix = false;
    let pathToSanitize = relPath;
    if (gameBase && relPath.indexOf(':') !== -1) {
      const driveMatch = WIN32_DRIVE_PATH_RE.exec(relPath);
      if (driveMatch) {
        hadDrivePrefix = true;
        pathToSanitize = driveMatch[2].replace(/\\/g, '/');
      }
    }

    const clean = sanitizeHttpfsRelPath(pathToSanitize);
    const baseLower = basenameOfPath(clean).toLowerCase();
    const isManifestPinned = baseLower === 'data-manifest.json' || baseLower === 'bootset.json';
    if (isManifestPinned) {
      return joinHttpfsBase(dataBase, clean);
    }
    const isDataPinned = baseLower.endsWith('.rpf');
    if (bootBase && !isDataPinned && isExplicitBootHttpfsPath(clean)) {
      return joinHttpfsBase(bootBase, clean.length === 4 ? '' : clean.slice(5));
    }
    if (gameBase && !hadDrivePrefix && isGamePrefixedHttpfsPath(clean)) {
      return joinHttpfsBase(gameBase, clean.length === 4 ? '' : clean.slice(5));
    }
    if (
      bootBase &&
      !isDataPinned &&
      (baseLower === 'program-manifest.json' || baseLower.endsWith('.pgim'))
    ) {
      return joinHttpfsBase(bootBase, clean);
    }
    if (
      gameBase &&
      (hadDrivePrefix || baseLower === 'microsoftgame.config' || GAME_PACKAGE_HTTPFS_EXT_RE.test(baseLower))
    ) {
      return joinHttpfsBase(gameBase, clean);
    }
    return joinHttpfsBase(dataBase, clean);
  }

  function isAbsoluteUrl(value) {
    return typeof value === 'string' && ABSOLUTE_URL_RE.test(value);
  }

  function stripQueryAndHash(str) {
    const q = str.indexOf('?');
    const h = str.indexOf('#');
    let end = str.length;
    if (q !== -1 && q < end) end = q;
    if (h !== -1 && h < end) end = h;
    return end === str.length ? str : str.slice(0, end);
  }

  function dirnameWithSlash(relPath) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return 'dist/';
    }
    const clean = stripQueryAndHash(relPath);
    const slash = clean.lastIndexOf('/');
    if (slash < 0) {
      return 'dist/';
    }
    return clean.slice(0, slash + 1);
  }

  /**
   * Resolve the Emscripten main script URL (`dist/runtime.js`) relative to the
   * coordinator worker location so `-pthread` workers spawn `dist/runtime.js`
   * instead of recursively spawning `loader.js` via `self.location.href`.
   */
  function resolveRuntimeScriptUrl(runtimeScriptUrl, locationHref) {
    const rawScript =
      typeof runtimeScriptUrl === 'string' && runtimeScriptUrl.trim().length > 0
        ? runtimeScriptUrl.trim()
        : '';
    if (rawScript && isAbsoluteUrl(rawScript)) {
      return rawScript;
    }

    const baseHref =
      typeof locationHref === 'string' && locationHref.trim().length > 0
        ? locationHref.trim()
        : typeof self !== 'undefined' &&
            self &&
            self.location &&
            typeof self.location.href === 'string'
          ? self.location.href
          : '';

    const relativeTarget = rawScript || DEFAULT_RUNTIME_SCRIPT_RELATIVE;
    if (baseHref && typeof URL === 'function') {
      try {
        return new URL(relativeTarget, baseHref).href;
      } catch {
        // Fall through to relative fallback when baseHref is not a valid URL.
      }
    }

    return rawScript || DEFAULT_RUNTIME_SCRIPT_FALLBACK;
  }

  function extractWasmBasename(value) {
    if (typeof value !== 'string' || value.length === 0) {
      return '';
    }
    const clean = stripQueryAndHash(value);
    return basenameOfPath(clean);
  }

  function sanitizeSideModuleUrl(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    const trimmed = raw.trim();
    if (!trimmed || trimmed.includes('\0') || trimmed.includes('\\')) {
      return null;
    }
    const withoutQuery = stripQueryAndHash(trimmed);
    if (!/\.wasm$/i.test(withoutQuery)) {
      return null;
    }
    if (isAbsoluteUrl(trimmed)) {
      if (!/^https?:/i.test(trimmed)) {
        return null;
      }
      if (typeof URL === 'function') {
        try {
          const parsed = new URL(trimmed);
          if (parsed.pathname.split('/').includes('..')) {
            return null;
          }
        } catch {
          return null;
        }
      }
      return trimmed;
    }
    const segments = withoutQuery.replace(/^\/+/, '').split('/');
    for (let i = 0; i < segments.length; i += 1) {
      if (segments[i] === '..') {
        return null;
      }
    }
    return trimmed;
  }

  function sanitizeSideModuleUrls(rawList) {
    if (!Array.isArray(rawList)) {
      return [];
    }
    const out = [];
    const seen = new Set();
    for (let i = 0; i < rawList.length; i += 1) {
      const clean = sanitizeSideModuleUrl(rawList[i]);
      if (clean && !seen.has(clean)) {
        seen.add(clean);
        out.push(clean);
      }
    }
    return out;
  }

  /**
   * Resolve a runtime asset or Emscripten `SIDE_MODULE=1` (`guest_part_*.wasm`)
   * filename/URL relative to `locateFileBase` or the `dist/` directory of
   * `runtimeScriptUrl`, avoiding duplicate `dist/dist/` prefixes.
   */
  function resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase) {
    if (typeof file !== 'string') {
      return '';
    }
    const trimmed = file.trim();
    if (trimmed.length === 0) {
      return '';
    }
    if (isAbsoluteUrl(trimmed)) {
      return trimmed;
    }

    const explicitBase =
      typeof locateFileBase === 'string' && locateFileBase.trim().length > 0
        ? ensureTrailingSlash(locateFileBase.trim())
        : '';
    const effectiveScriptUrl =
      typeof runtimeScriptUrl === 'string' && runtimeScriptUrl.trim().length > 0
        ? runtimeScriptUrl.trim()
        : DEFAULT_RUNTIME_SCRIPT_FALLBACK;

    if (trimmed.startsWith('/')) {
      const absBase = isAbsoluteUrl(explicitBase)
        ? explicitBase
        : isAbsoluteUrl(effectiveScriptUrl)
          ? effectiveScriptUrl
          : '';
      if (absBase && typeof URL === 'function') {
        try {
          return new URL(trimmed, absBase).href;
        } catch {
          // Fall through to returning root-relative path.
        }
      }
      return trimmed;
    }

    const relNoDot = trimmed.replace(/^\.\//, '');

    if (explicitBase) {
      if (isAbsoluteUrl(explicitBase) && typeof URL === 'function') {
        try {
          return new URL(relNoDot, explicitBase).href;
        } catch {
          // Fall through to string join.
        }
      }
      return `${explicitBase}${relNoDot}`;
    }

    const scriptDir = dirnameWithSlash(effectiveScriptUrl);
    const effectiveRel =
      (scriptDir === 'dist/' || scriptDir.endsWith('/dist/')) && relNoDot.startsWith('dist/')
        ? relNoDot.slice('dist/'.length)
        : relNoDot;

    if (isAbsoluteUrl(effectiveScriptUrl) && typeof URL === 'function') {
      try {
        return new URL(effectiveRel, effectiveScriptUrl).href;
      } catch {
        // Fall through to relative dist/ join.
      }
    }
    return `${scriptDir}${effectiveRel}`;
  }

  function normalizeIndirectDispatchMode(raw) {
    if (typeof raw === 'string') {
      const lower = raw.trim().toLowerCase();
      if (INDIRECT_DISPATCH_MODES.has(lower)) {
        return lower;
      }
    }
    return 'table';
  }

  function sanitizeManifestScriptUrl(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    const trimmed = raw.trim();
    if (!trimmed || trimmed.includes('\0') || trimmed.includes('\\')) {
      return null;
    }
    const withoutQuery = stripQueryAndHash(trimmed);
    if (!/\.m?js$/i.test(withoutQuery)) {
      return null;
    }
    if (isAbsoluteUrl(trimmed)) {
      if (!/^https?:/i.test(trimmed)) {
        return null;
      }
      if (typeof URL === 'function') {
        try {
          const parsed = new URL(trimmed);
          if (parsed.pathname.split('/').includes('..')) {
            return null;
          }
        } catch {
          return null;
        }
      }
      return trimmed;
    }
    const segments = withoutQuery.replace(/^\/+/, '').split('/');
    for (let i = 0; i < segments.length; i += 1) {
      if (segments[i] === '..') {
        return null;
      }
    }
    return trimmed;
  }

  function extractSideModuleEntryUrl(entry) {
    if (typeof entry === 'string') {
      return sanitizeSideModuleUrl(entry);
    }
    if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
      const candidate =
        entry.url !== undefined
          ? entry.url
          : entry.path !== undefined
            ? entry.path
            : entry.name !== undefined
              ? entry.name
              : entry.file;
      return sanitizeSideModuleUrl(candidate);
    }
    return null;
  }

  function sanitizeManifestSideModules(rawList) {
    if (!Array.isArray(rawList)) {
      return [];
    }
    const out = [];
    const seen = new Set();
    for (let i = 0; i < rawList.length; i += 1) {
      const clean = extractSideModuleEntryUrl(rawList[i]);
      if (clean && !seen.has(clean)) {
        seen.add(clean);
        out.push(clean);
      }
    }
    return out;
  }

  function sanitizeWasmMetrics(rawMetrics, fallbackSideModuleCount = 0, topLevelManifest = null) {
    const src =
      rawMetrics && typeof rawMetrics === 'object' && !Array.isArray(rawMetrics)
        ? rawMetrics
        : null;
    const top =
      topLevelManifest && typeof topLevelManifest === 'object' && !Array.isArray(topLevelManifest)
        ? topLevelManifest
        : null;

    const srcTableSize = pickFirstDefined(src, WASM_METRICS_TABLE_SIZE_KEYS);
    const totalTableSize = toOptionalNonNegativeInt(
      srcTableSize !== undefined
        ? srcTableSize
        : pickFirstDefined(top, WASM_METRICS_TOP_TABLE_SIZE_KEYS),
    );
    const srcGotFunc = pickFirstDefined(src, WASM_METRICS_GOT_FUNC_KEYS);
    const totalGotFuncImports = toOptionalNonNegativeInt(
      srcGotFunc !== undefined ? srcGotFunc : pickFirstDefined(top, WASM_METRICS_GOT_FUNC_KEYS),
    );
    const explicitSideModuleCount = toOptionalNonNegativeInt(
      pickFirstDefined(src, WASM_METRICS_SIDE_COUNT_KEYS),
    );

    if (!src && totalTableSize === null && totalGotFuncImports === null) {
      return null;
    }

    const baseCount = toNonNegativeIntLocal(fallbackSideModuleCount, 0);
    const sideModuleCount =
      explicitSideModuleCount !== null ? Math.max(explicitSideModuleCount, baseCount) : baseCount;

    const sanitized = {
      sideModuleCount,
    };
    if (totalTableSize !== null) {
      sanitized.totalTableSize = totalTableSize;
    }
    if (totalGotFuncImports !== null) {
      sanitized.totalGotFuncImports = totalGotFuncImports;
    }
    if (src) {
      for (let i = 0; i < WASM_METRICS_OPTIONAL_SPECS.length; i += 1) {
        const spec = WASM_METRICS_OPTIONAL_SPECS[i];
        const val = toOptionalNonNegativeInt(pickFirstDefined(src, spec[1]));
        if (val !== null) {
          sanitized[spec[0]] = val;
        }
      }
    }
    return sanitized;
  }

  /**
   * Parse and sanitize `guest_manifest.json` while preserving backwards compatibility with
   * legacy `table`-dispatch manifests and surfacing optional `indirectDispatch` (`"shard"` | `"table"`)
   * and numeric-only `wasmMetrics` (`totalTableSize`, `totalGotFuncImports`, `sideModuleCount`, ...).
   */
  function parseGuestManifest(rawManifest) {
    let manifest = rawManifest;
    if (typeof manifest === 'string') {
      try {
        manifest = JSON.parse(manifest);
      } catch {
        return null;
      }
    }
    if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
      return null;
    }

    const rawSideList =
      manifest.sideModules !== undefined
        ? manifest.sideModules
        : manifest.side_modules !== undefined
          ? manifest.side_modules
          : manifest.sideModuleUrls !== undefined
            ? manifest.sideModuleUrls
            : manifest.side_module_urls !== undefined
              ? manifest.side_module_urls
              : manifest.dynamicLibraries !== undefined
                ? manifest.dynamicLibraries
                : manifest.dynamic_libraries;
    const sideModules = sanitizeManifestSideModules(rawSideList);

    const explicitSideCount = toOptionalNonNegativeInt(
      pickFirstDefined(manifest, WASM_METRICS_SIDE_COUNT_KEYS),
    );
    const sideModuleCount =
      explicitSideCount !== null
        ? Math.max(explicitSideCount, sideModules.length)
        : sideModules.length;

    const rawMetrics =
      manifest.wasmMetrics !== undefined ? manifest.wasmMetrics : manifest.wasm_metrics;
    const topDispatch = pickFirstDefined(manifest, MANIFEST_INDIRECT_DISPATCH_KEYS);
    const rawDispatch =
      topDispatch !== undefined
        ? topDispatch
        : pickFirstDefined(rawMetrics, MANIFEST_INDIRECT_DISPATCH_KEYS);
    const indirectDispatch = normalizeIndirectDispatchMode(rawDispatch);

    const wasmMetrics = sanitizeWasmMetrics(rawMetrics, sideModuleCount, manifest);
    const maxConcurrentPthreadLoads = toOptionalNonNegativeInt(
      pickFirstDefined(manifest, MANIFEST_MAX_CONCURRENT_PTHREAD_KEYS),
    );
    const runtimeScriptUrl = sanitizeManifestScriptUrl(
      pickFirstDefined(manifest, MANIFEST_RUNTIME_SCRIPT_KEYS),
    );

    return {
      indirectDispatch,
      sideModules,
      sideModuleCount,
      wasmMetrics,
      maxConcurrentPthreadLoads,
      runtimeScriptUrl,
    };
  }

  function extractSideModuleEntries(rawManifest) {
    let manifest = rawManifest;
    if (typeof manifest === 'string') {
      try {
        manifest = JSON.parse(manifest);
      } catch {
        return [];
      }
    }
    if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
      return [];
    }
    const rawSideList =
      manifest.sideModules !== undefined
        ? manifest.sideModules
        : manifest.side_modules !== undefined
          ? manifest.side_modules
          : manifest.sideModuleUrls !== undefined
            ? manifest.sideModuleUrls
            : manifest.side_module_urls !== undefined
              ? manifest.side_module_urls
              : manifest.dynamicLibraries !== undefined
                ? manifest.dynamicLibraries
                : manifest.dynamic_libraries;
    if (!Array.isArray(rawSideList)) {
      return [];
    }
    const entries = [];
    const seen = new Set();
    for (let i = 0; i < rawSideList.length; i += 1) {
      const raw = rawSideList[i];
      const url = extractSideModuleEntryUrl(raw);
      if (!url || seen.has(url)) {
        continue;
      }
      seen.add(url);
      const name = extractWasmBasename(url) || url;
      const obj = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : null;
      const byteLength = obj
        ? toOptionalNonNegativeInt(pickFirstDefined(obj, SIDE_MODULE_ENTRY_BYTES_KEYS))
        : null;
      const shardCount = obj
        ? toOptionalNonNegativeInt(pickFirstDefined(obj, SIDE_MODULE_SHARD_KEYS))
        : null;
      entries.push({
        name,
        url,
        byteLength,
        shardCount,
      });
    }
    return entries;
  }

  /**
   * Evaluate V8 1024 MiB per-side-module size cap headroom and asymmetric/collapsed split shape
   * (#663). Accepts a raw manifest object/JSON, an array of `{ name, byteLength }` descriptors,
   * a `Map<name, byteLength>`, or a single numeric byte size. Never leaks host paths.
   */
  function evaluateV8SideModuleBudget(input, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const capBytes =
      typeof safeOpts.capBytes === 'number' &&
      Number.isFinite(safeOpts.capBytes) &&
      safeOpts.capBytes > 0
        ? Math.floor(safeOpts.capBytes)
        : V8_SIDE_MODULE_CAP_BYTES;
    const warnRatio =
      typeof safeOpts.warnRatio === 'number' &&
      Number.isFinite(safeOpts.warnRatio) &&
      safeOpts.warnRatio > 0 &&
      safeOpts.warnRatio <= 1
        ? safeOpts.warnRatio
        : V8_SIDE_MODULE_WARN_RATIO;
    const warnThresholdBytes = Math.floor(capBytes * warnRatio);

    const normalized = [];
    if (typeof input === 'number' && Number.isFinite(input) && input >= 0) {
      normalized.push({ name: 'side_module.wasm', byteLength: Math.floor(input) });
    } else if (input instanceof Map) {
      input.forEach((val, key) => {
        const len = toOptionalNonNegativeInt(val);
        const base = extractWasmBasename(String(key || '')) || 'side_module.wasm';
        normalized.push({ name: base, byteLength: len });
      });
    } else if (Array.isArray(input)) {
      for (let i = 0; i < input.length; i += 1) {
        const item = input[i];
        if (typeof item === 'number' && Number.isFinite(item) && item >= 0) {
          normalized.push({ name: `guest_part_${i}.wasm`, byteLength: Math.floor(item) });
        } else if (item && typeof item === 'object') {
          const rawName = item.name || item.url || item.path || item.file || `guest_part_${i}.wasm`;
          const base = extractWasmBasename(String(rawName)) || `guest_part_${i}.wasm`;
          const len = toOptionalNonNegativeInt(
            pickFirstDefined(item, SIDE_MODULE_BUDGET_BYTES_KEYS),
          );
          normalized.push({ name: base, byteLength: len });
        }
      }
    } else if (input && typeof input === 'object') {
      const extracted = extractSideModuleEntries(input);
      for (let i = 0; i < extracted.length; i += 1) {
        normalized.push({ name: extracted[i].name, byteLength: extracted[i].byteLength });
      }
      const rawMetrics = input.wasmMetrics || input.wasm_metrics || null;
      const explicitLargest = toOptionalNonNegativeInt(
        pickFirstDefined(rawMetrics, LARGEST_SIDE_MODULE_BYTES_KEYS) ??
          pickFirstDefined(input, LARGEST_SIDE_MODULE_BYTES_KEYS),
      );
      if (explicitLargest !== null && normalized.every((e) => e.byteLength === null)) {
        if (normalized.length > 0) {
          normalized[0].byteLength = explicitLargest;
        } else {
          normalized.push({ name: 'guest_part_0.wasm', byteLength: explicitLargest });
        }
      }
    }

    let totalSideModuleBytes = 0;
    let largestSideModuleBytes = 0;
    let largestSideModuleName = null;
    let smallestSideModuleBytes = null;
    let sizedCount = 0;
    const warnings = [];

    for (let i = 0; i < normalized.length; i += 1) {
      const entry = normalized[i];
      const len = entry.byteLength;
      if (len === null || len === undefined) {
        continue;
      }
      sizedCount += 1;
      totalSideModuleBytes += len;
      if (len >= largestSideModuleBytes) {
        largestSideModuleBytes = len;
        largestSideModuleName = entry.name;
      }
      if (smallestSideModuleBytes === null || len < smallestSideModuleBytes) {
        smallestSideModuleBytes = len;
      }
      const mib = (len / (1024 * 1024)).toFixed(1);
      const capMib = (capBytes / (1024 * 1024)).toFixed(0);
      if (len > capBytes) {
        warnings.push(
          `Wasm side module ${entry.name} (${mib} MiB) exceeds V8 ${capMib} MiB per-module cap`,
        );
      } else if (len >= warnThresholdBytes) {
        const headroomMib = ((capBytes - len) / (1024 * 1024)).toFixed(1);
        warnings.push(
          `Wasm side module ${entry.name} (${mib} MiB) is within ${headroomMib} MiB of V8 ${capMib} MiB cap`,
        );
      }
    }

    const sideModuleCount = normalized.length;
    const sideModuleHeadroomBytes = Math.max(0, capBytes - largestSideModuleBytes);
    const utilizationRatio =
      capBytes > 0 ? Math.round((largestSideModuleBytes / capBytes) * 10000) / 10000 : 0;
    const exceedsCap = largestSideModuleBytes > capBytes;
    const nearCapWarning = largestSideModuleBytes >= warnThresholdBytes;

    let splitShape = 'none';
    if (sideModuleCount === 1) {
      splitShape = 'single-collapsed';
    } else if (sideModuleCount >= 2) {
      if (
        sizedCount >= 2 &&
        smallestSideModuleBytes !== null &&
        (smallestSideModuleBytes === 0 || largestSideModuleBytes >= smallestSideModuleBytes * 10)
      ) {
        splitShape = 'asymmetric';
      } else {
        splitShape = 'balanced';
      }
    }

    return {
      v8SideModuleCapBytes: capBytes,
      warnThresholdBytes,
      warnRatio,
      sideModuleCount,
      totalSideModuleBytes,
      largestSideModuleBytes,
      largestSideModuleName,
      smallestSideModuleBytes: smallestSideModuleBytes !== null ? smallestSideModuleBytes : 0,
      sideModuleHeadroomBytes,
      utilizationRatio,
      nearCapWarning,
      exceedsCap,
      splitShape,
      warnings,
    };
  }

  function parseDumpPipelinesFromSearch(rawSearch) {
    if (typeof rawSearch !== 'string' || rawSearch.length === 0) {
      return false;
    }
    const withoutHash = rawSearch.split('#', 1)[0];
    const query = withoutHash.startsWith('?') ? withoutHash.slice(1) : withoutHash;
    if (!query) {
      return false;
    }
    try {
      if (typeof URLSearchParams === 'function') {
        const params = new URLSearchParams(query);
        const val = params.get('dumpPipelines');
        if (val === null) {
          return false;
        }
        const norm = val.trim().toLowerCase();
        return norm === '1' || norm === 'true';
      }
    } catch {
      // Fall through to simple query parser.
    }
    const pairs = query.split('&');
    for (let i = 0; i < pairs.length; i += 1) {
      const pair = pairs[i];
      if (!pair) continue;
      const eq = pair.indexOf('=');
      const rawKey = eq >= 0 ? pair.slice(0, eq) : pair;
      let key;
      try {
        key = decodeURIComponent(rawKey);
      } catch {
        key = rawKey;
      }
      if (key !== 'dumpPipelines') continue;
      const rawVal = eq >= 0 ? pair.slice(eq + 1) : '';
      let val;
      try {
        val = decodeURIComponent(rawVal);
      } catch {
        val = rawVal;
      }
      const norm = val.trim().toLowerCase();
      return norm === '1' || norm === 'true';
    }
    return false;
  }

  function extractSearchFromHref(rawHref) {
    if (typeof rawHref !== 'string' || rawHref.length === 0) {
      return '';
    }
    try {
      if (typeof URL === 'function' && isAbsoluteUrl(rawHref)) {
        return new URL(rawHref).search || '';
      }
    } catch {
      // Fall through to string extraction.
    }
    const qIdx = rawHref.indexOf('?');
    if (qIdx < 0) {
      return '';
    }
    const hashIdx = rawHref.indexOf('#', qIdx);
    return hashIdx >= 0 ? rawHref.slice(qIdx, hashIdx) : rawHref.slice(qIdx);
  }

  function resolveDumpPipelinesEnabled(options = {}) {
    if (options && options.dumpPipelines === true) {
      return true;
    }
    if (options && options.dumpPipelines === false) {
      return false;
    }
    if (options && typeof options.locationSearch === 'string') {
      return parseDumpPipelinesFromSearch(options.locationSearch);
    }
    if (options && typeof options.locationHref === 'string') {
      return parseDumpPipelinesFromSearch(extractSearchFromHref(options.locationHref));
    }
    try {
      const loc =
        typeof self !== 'undefined' && self && self.location
          ? self.location
          : typeof globalThis !== 'undefined' && globalThis && globalThis.location
            ? globalThis.location
            : null;
      if (!loc || typeof loc !== 'object') {
        return false;
      }
      if (typeof loc.search === 'string' && loc.search.length > 0) {
        return parseDumpPipelinesFromSearch(loc.search);
      }
      if (typeof loc.href === 'string' && loc.href.length > 0) {
        return parseDumpPipelinesFromSearch(extractSearchFromHref(loc.href));
      }
    } catch {
      // Safe fallback in restricted/headless environments without location.
    }
    return false;
  }

  function hasControlChar(str) {
    for (let i = 0; i < str.length; i += 1) {
      const code = str.charCodeAt(i);
      if (code < 32 || code === 127) {
        return true;
      }
    }
    return false;
  }

  function normalizeMemfsDumpDir(rawDir) {
    if (typeof rawDir !== 'string') {
      return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
    }
    const trimmed = rawDir.trim();
    if (!trimmed || trimmed.includes('\0') || trimmed.includes('\\') || hasControlChar(trimmed)) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
    }
    const stripped = trimmed.replace(/^\/+/, '').replace(/\/+$/, '');
    if (!stripped) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
    }
    const segments = stripped.split('/');
    for (let i = 0; i < segments.length; i += 1) {
      const seg = segments[i];
      if (!seg || seg === '.' || seg === '..' || seg.includes(':')) {
        return DEFAULT_MEMFS_PIPELINE_DUMP_DIR;
      }
    }
    return `/${segments.join('/')}`;
  }

  function normalizeDumpEndpoint(rawEndpoint) {
    if (typeof rawEndpoint !== 'string') {
      return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
    }
    const trimmed = rawEndpoint.trim();
    if (!trimmed || trimmed.includes('\0') || trimmed.includes('\\') || hasControlChar(trimmed)) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
    }
    const withoutQuery = stripQueryAndHash(trimmed);
    if (isAbsoluteUrl(trimmed)) {
      if (!/^https?:/i.test(trimmed)) {
        return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
      }
      try {
        if (typeof URL === 'function') {
          const parsed = new URL(trimmed);
          if (parsed.pathname.split('/').includes('..')) {
            return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
          }
        }
      } catch {
        return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
      }
      return ensureTrailingSlash(withoutQuery);
    }
    if (withoutQuery.split('/').includes('..')) {
      return DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT;
    }
    return ensureTrailingSlash(withoutQuery);
  }

  function sanitizeDumpRelPath(relPath) {
    if (typeof relPath !== 'string' || relPath.length === 0) {
      return null;
    }
    if (
      relPath.includes('\0') ||
      relPath.includes('\\') ||
      relPath.includes(':') ||
      relPath.startsWith('/') ||
      hasControlChar(relPath)
    ) {
      return null;
    }
    const segments = relPath.split('/');
    if (segments.length === 0) {
      return null;
    }
    for (let i = 0; i < segments.length; i += 1) {
      const seg = segments[i];
      if (!seg || seg === '.' || seg === '..') {
        return null;
      }
    }
    return segments.join('/');
  }

  const api = {
    EMSCRIPTEN_PTHREAD_WORKER_NAME,
    PTHREAD_CMD_LOAD,
    PTHREAD_CMD_LOADED,
    PTHREAD_CMD_RUN,
    PTHREAD_CMD_OBJECT_TRANSFER,
    PTHREAD_CMD_LOAD_NUMERIC,
    PTHREAD_CMD_RUN_NUMERIC,
    PTHREAD_CMD_LOADED_NUMERIC,
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    DEFAULT_HTTPFS_MAILBOX_LANES,
    DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS,
    DEFAULT_RUNTIME_SCRIPT_RELATIVE,
    DEFAULT_RUNTIME_SCRIPT_FALLBACK,
    DEFAULT_MEMFS_PIPELINE_DUMP_DIR,
    DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT,
    DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS,
    DEFAULT_AUDIO_RING_MAX_RETRIES,
    INPUT_STATE_BYTES,
    RELAUNCH_SELF_EXIT_CODE,
    GUEST_RELAUNCH_MESSAGE_TYPE,
    V8_SIDE_MODULE_CAP_BYTES,
    V8_SIDE_MODULE_WARN_RATIO,
    INDIRECT_DISPATCH_MODES,
    ABSOLUTE_URL_RE,
    BOOT_INIT_FORWARD_KEYS,
    AUDIO_RING_REASON,
    AUDIO_CONTEXT_STATE_MAP,
    isEmscriptenPthreadWorkerName,
    isEmscriptenPthreadWorker,
    isPthreadLoadMessage,
    isPthreadLoadedMessage,
    isPthreadPostLoadMessage,
    isPthreadBootstrapControlMessage,
    detectRuntimeEnvironment,
    isSharedArrayBuffer,
    isSharedArrayBufferValue,
    isTransferableArrayBuffer,
    isSupportedInputBuffer,
    canUseAtomicsOnInt32View,
    tryOpenBroadcastChannel,
    closeBroadcastChannel,
    resolveMessageChannelCtor,
    closeMessagePort,
    postBroadcastOnce,
    normalizeBoundedIntOption,
    normalizeHttpfsMailboxLanes,
    normalizeMaxConcurrentPthreadLoads,
    normalizeMaxInFlightGpuPresents,
    sanitizeAudioRingReason,
    normalizeAudioRingRetryIntervalMs,
    normalizeAudioRingMaxRetries,
    normalizeAudioContextStateValue,
    sanitizeAudioBridgeSampleRate,
    sanitizeAudioBridgeChannels,
    extractAudioRingSab,
    isGpuRingControlMessage,
    isAudioContextStateMessage,
    isAudioRingSabMessage,
    guestRelaunchPayload,
    ptrToNumber,
    pickFirstDefined,
    toOptionalNonNegativeInt,
    collectBootBridgeInitFields,
    ensureTrailingSlash,
    sanitizeHttpfsRelPath,
    basenameOfPath,
    isDataPinnedHttpfsPath,
    isManifestPinnedHttpfsPath,
    isExplicitBootHttpfsPath,
    isBootRoutedHttpfsPath,
    isGamePrefixedHttpfsPath,
    isGamePackageHttpfsPath,
    stripBootPrefix,
    stripGamePrefix,
    joinHttpfsBase,
    normalizeBootHttpfsPath,
    isAbsoluteUrl,
    dirnameWithSlash,
    resolveRuntimeScriptUrl,
    extractWasmBasename,
    sanitizeSideModuleUrl,
    sanitizeSideModuleUrls,
    resolveSideModuleUrl,
    normalizeIndirectDispatchMode,
    sanitizeManifestScriptUrl,
    extractSideModuleEntryUrl,
    sanitizeManifestSideModules,
    sanitizeWasmMetrics,
    parseGuestManifest,
    extractSideModuleEntries,
    evaluateV8SideModuleBudget,
    parseDumpPipelinesFromSearch,
    extractSearchFromHref,
    resolveDumpPipelinesEnabled,
    hasControlChar,
    normalizeMemfsDumpDir,
    normalizeDumpEndpoint,
    sanitizeDumpRelPath,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6LoaderEnvHelpers = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(
  typeof globalThis !== 'undefined'
    ? globalThis
    : typeof self !== 'undefined'
      ? self
      : this,
);
