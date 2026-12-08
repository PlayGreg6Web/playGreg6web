'use strict';

// Wasm64 WebAssembly.Instance host-import shim, ABI/syscall/runtime bridge builders,
// runtime export binding helpers, audio/input SAB bridges, pthread pool coordinator,
// and Emscripten Module config builder extracted from web/loader.js (Issue #2337).
//
// Dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_wasm_imports.js')` -> `globalThis.PlayGta6LoaderWasmImports`)
// and Node.js CommonJS (`module.exports`).

(function initPlayGta6LoaderWasmImports(root) {
  const EMSCRIPTEN_PTHREAD_WORKER_NAME = 'em-pthread';
  const PROGRESS_CHANNEL_NAME = 'game-progress';
  const PTHREAD_WGPU_CHANNEL_NAME = 'playgta6-wgpu-pthread';
  const PTHREAD_HTTPFS_SAB_CHANNEL_NAME = 'playgta6-httpfs-sab';
  const PTHREAD_TX_MSG_WGPU_SUBMIT = 'wgpu-submit';
  const PTHREAD_TX_MSG_WGPU_RING_DRAIN = 'wgpu-ring-drain';
  const PTHREAD_TX_MSG_PROGRESS = 'progress';
  const PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER = 'recycle-cmd-buffer';
  const PTHREAD_TX_MSG_FAULT_RECORD = 'fault-record';
  const PTHREAD_CMD_LOAD = 'load';
  const PTHREAD_CMD_LOADED = 'loaded';
  const MAX_PTHREAD_MARKS = 64;
  const PTHREAD_CMD_RUN = 'run';
  const PTHREAD_CMD_OBJECT_TRANSFER = 'objectTransfer';
  // Emscripten 7.0.1 numeric pthread command ids (dist/runtime.js: CMD_LOAD=1, CMD_RUN=2, CMD_LOADED=3).
  const PTHREAD_CMD_LOAD_NUMERIC = 1;
  const PTHREAD_CMD_RUN_NUMERIC = 2;
  const PTHREAD_CMD_LOADED_NUMERIC = 3;
  // Each in-flight CMD_LOAD instantiates the guest parts in a new isolate; all isolates share V8's 4 GiB
  // pointer-compression cage. 8 survives warm relaunches with lazy GOT entries (#2419); 16 overflowed it before them.
  const DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS = 16;
  const DEFAULT_RUNTIME_SCRIPT_RELATIVE = './dist/runtime.js';
  const DEFAULT_RUNTIME_SCRIPT_FALLBACK = 'dist/runtime.js';
  const WGPU_CMD_POOL_MIN_BYTES = 256 * 1024;
  const WGPU_CMD_POOL_MAX_BYTES = 2 * 1024 * 1024;
  const WGPU_CMD_POOL_MAX_BUFFERS = 2;
  const WGPU_CMD_POOL_MAX_TOTAL_BYTES = 4 * 1024 * 1024;
  const WGPU_CMD_POOL_MAX_SLACK_BYTES = 512 * 1024;
  const WGPU_CMD_OOM_CHUNK_BYTES = 256 * 1024;
  const WGPU_CMD_OOM_MIN_CHUNK_BYTES = 16 * 1024;
  const WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES = 256 * 1024;
  const WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS = 2;
  const WGPU_CMD_PROACTIVE_SPLIT_BYTES = 2 * 1024 * 1024;
  const WGPU_CMD_OOM_PRESSURE_COOLDOWN_SUBMITS = 32;
  const WGPU_CMD_SAB_RING_DEFAULT_CAPACITY_BYTES = 4 * 1024 * 1024;
  const WGPU_CMD_SAB_RING_WAIT_STEP_MS = 4;
  // #2419: a time-out sends the rest of the batch by postMessage, which is not ordered with the ring:
  // later ring batches reach the GPU worker first (a bind group set or created before its layout /
  // pipeline create). The worker stalls 1-4 s on pipeline compiles at world load, so wait that out.
  const WGPU_CMD_SAB_RING_WAIT_DEADLINE_MS = 30000;
  const WGPU_CMD_SAB_RING_LONG_WAIT_MS = 2000;  // the old deadline; longer waits are counted and logged
  const WGPU_CMD_SAB_RING_MIN_CHUNK_BYTES = 64 * 1024;
  const GPU_RING_MAGIC = 0x47505552;
  const GPU_RING_VERSION = 1;
  const GPU_RING_HEADER_BYTES = 64;
  const GPU_RING_HEADER_WORDS = 16;
  const GPU_RING_FLAG_SHUTDOWN = 1;
  const GPU_RING_WAKER_FLAG_ARMED = 1;
  const GPU_RING_HDR_MAGIC = 0;
  const GPU_RING_HDR_VERSION = 1;
  const GPU_RING_HDR_CAPACITY = 2;
  const GPU_RING_HDR_RESERVED0 = 3;
  const GPU_RING_HDR_WRITE_POS = 4;
  const GPU_RING_HDR_READ_POS = 5;
  const GPU_RING_HDR_DROPPED = 6;
  const GPU_RING_HDR_NOTIFY_SEQ = 7;
  const GPU_RING_HDR_DEVICE_RECOVERY_GEN = 8;
  const GPU_RING_HDR_WAKER_FLAGS = 9; // padding[1] (offset 36); word 8 is DEVICE_RECOVERY_GEN (#3147)
  const GPU_PACKET_HEADER_BYTES = 8;
  const GPU_OPCODE_WRITE_BUFFER = 4;
  const GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES = 16;
  const GPU_OPCODE_PRESENT = 7;
  const GPU_PURE_PRESENT_OPCODE_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << GPU_OPCODE_PRESENT);
  const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
  const HOST_UTF8_SCRATCH_INITIAL_BYTES = 4096;
  const HOST_UTF8_SCRATCH_MAX_BYTES = 65536;
  const _requiredHostAbiImportsCache = typeof WeakMap === 'function' ? new WeakMap() : null;
  const INPUT_STATE_BYTES = 40;
  const INPUT_STATE_WORDS = 10;
  const DEFAULT_INPUT_BRIDGE_POLL_MS = 16;
  const DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_TIMEOUT_MS = 250;
  const DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_FALLBACK_POLL_MS = 50;
  const INPUT_SNAPSHOT_MAX_RETRIES = 64;
  const AUDIO_RING_STRUCT_BYTES_WASM64 = 40;
  const AUDIO_RING_STRUCT_BYTES_WASM32 = 24;
  const AUDIO_RING_CHANNELS = 2;
  const AUDIO_RING_MIN_CAPACITY_SAMPLES = 2;
  const AUDIO_RING_MAX_CAPACITY_SAMPLES = 1 << 24;
  const AUDIO_RING_MIN_SAMPLE_RATE = 8000;
  const AUDIO_RING_MAX_SAMPLE_RATE = 384000;
  const DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS = 250;
  const DEFAULT_AUDIO_RING_MAX_RETRIES = 120;
  const AUDIO_RING_REASON = Object.freeze({
    OK: 'ok',
    NULL_PTR: 'null_ptr',
    NO_EXPORT: 'no_export',
    WORKER_NOT_READY: 'worker_not_ready',
    INVALID_STRUCT: 'invalid_struct',
  });
  const GUEST_AUDIO_MILESTONE_LOG_RE =
    /(?:xaudio2|playgta6_audio_ring|audio[\s_-]*ring|spatial[\s_-]*audio|audio[\s_-]*downmix|wasapi|iaudiorenderclient)/i;
  const FAST_BOOT_EXPORT_NAMES = Object.freeze([
    'playgta6_get_input_state_ptr',
    'playgta6_audio_ring',
    'playgta6_prewarm_load_list',
    'playgta6_prewarm_take',
    'playgta6_prewarm_complete',
    'playgta6_prewarm_progress',
    'playgta6_prewarm_save_list',
    'playgta6_relaunch_requested',
    'playgta6_relaunch_args_ptr',
    'playgta6_storage_generation',
    'playgta6_storage_take_changed',
  ]);
  const HOST_ABI_IMPORT_NAMES = Object.freeze([
    'host_log',
    'host_httpfs_open',
    'host_httpfs_read',
    'host_httpfs_close',
    'host_wgpu_submit',
  ]);
  const OPTIONAL_HOST_ABI_IMPORT_NAMES = Object.freeze(['host_httpfs_stat', 'host_httpfs_readv', 'host_wgpu_device_generation']);
  // Return values for optional host imports a host env does not provide. Emscripten's MAIN_MODULE
  // stub for an undefined import is `return wasmImports[name](...args)`, so a stub left in place
  // calls itself until the stack overflows; these keep the runtime on its non-batched path instead.
  const OPTIONAL_HOST_ABI_FALLBACKS = Object.freeze({
    host_httpfs_stat: () => -38n,
    host_httpfs_readv: () => -1,
    host_wgpu_device_generation: () => 0,
  });
  function hostAbiImportFn(hostEnv, name) {
    const fn = hostEnv[name];
    if (typeof fn === 'function') return fn;
    return Object.prototype.hasOwnProperty.call(OPTIONAL_HOST_ABI_FALLBACKS, name)
      ? OPTIONAL_HOST_ABI_FALLBACKS[name]
      : null;
  }
  const ALL_HOST_ABI_IMPORT_NAMES = Object.freeze([
    ...HOST_ABI_IMPORT_NAMES,
    ...OPTIONAL_HOST_ABI_IMPORT_NAMES,
  ]);
  const ALL_HOST_ABI_IMPORT_SET = new Set(ALL_HOST_ABI_IMPORT_NAMES);
  const SHARED_WASM_STUB_CUSTOM_SECTION_NAME = 'pg6.shared.ref';
  const SHARED_WASM_STUB_MAX_BYTES = 16384;
  const GUEST_SIDE_MODULE_BASENAME_RE = /^guest_part_\d+\.wasm$/i;
  const EMSCRIPTEN_WIRE_BINARY_KEYS = Object.freeze([
    'wasmBinary',
    'wireBytes',
    'rawBytes',
    'wasmBytes',
    'wasmBuffer',
    'bytes',
    'buffer',
    'arrayBuffer',
    'data',
  ]);
  const EMSCRIPTEN_WIRE_COLLECTION_KEYS = Object.freeze([
    'preloadedImages',
    'preloadedAudios',
    'sharedModules',
    'sharedModulesByName',
    'sideModules',
    'sideModuleBytes',
    'guestModuleBytes',
    'preloadedBuffers',
    'wasmModules',
  ]);
  const EMSCRIPTEN_RESPONSE_KEYS = Object.freeze([
    'wasmResponse',
    'response',
    'fetchResponse',
  ]);
  const PTHREAD_FORBIDDEN_WIRE_KEYS = Object.freeze([
    'guestModuleBytes',
    'sideModuleBytes',
    'preloadedBuffers',
    'preloadedImages',
    'preloadedAudios',
    'sideModules',
  ]);
  const utf8Decoder =
    typeof TextDecoder === 'function' ? new TextDecoder('utf-8', { fatal: false }) : null;
  const utf8Encoder = typeof TextEncoder === 'function' ? new TextEncoder() : null;

  const wasmImportsMemoryState = {
    retainedPendingWireBytes: 0,
    emscriptenCacheWireBytesReleased: 0,
    emscriptenCacheBuffersReleased: 0,
    streamingCompiledSideModules: 0,
    pthreadWireBytesStripped: 0,
    pthreadWireBuffersStripped: 0,
  };

  function adjustRetainedPendingWireBytes(delta) {
    if (typeof delta !== 'number' || !Number.isFinite(delta)) return;
    wasmImportsMemoryState.retainedPendingWireBytes = Math.max(
      0,
      wasmImportsMemoryState.retainedPendingWireBytes + Math.trunc(delta),
    );
  }

  function recordStreamingSideModuleCompile(count = 1) {
    const n = toNonNegativeInt(count, 0);
    if (n > 0) {
      wasmImportsMemoryState.streamingCompiledSideModules += n;
    }
  }

  function getRetainedWireBytesEstimate() {
    return toNonNegativeInt(wasmImportsMemoryState.retainedPendingWireBytes, 0);
  }

  function getWasmImportsMemoryStats() {
    return {
      retainedWireBytesEstimate: toNonNegativeInt(wasmImportsMemoryState.retainedPendingWireBytes, 0),
      emscriptenCacheWireBytesReleased: toNonNegativeInt(
        wasmImportsMemoryState.emscriptenCacheWireBytesReleased,
        0,
      ),
      emscriptenCacheBuffersReleased: toNonNegativeInt(
        wasmImportsMemoryState.emscriptenCacheBuffersReleased,
        0,
      ),
      streamingCompiledSideModules: toNonNegativeInt(
        wasmImportsMemoryState.streamingCompiledSideModules,
        0,
      ),
      pthreadWireBytesStripped: toNonNegativeInt(wasmImportsMemoryState.pthreadWireBytesStripped, 0),
      pthreadWireBuffersStripped: toNonNegativeInt(
        wasmImportsMemoryState.pthreadWireBuffersStripped,
        0,
      ),
    };
  }

  function resetWasmImportsMemoryStats() {
    wasmImportsMemoryState.retainedPendingWireBytes = 0;
    wasmImportsMemoryState.emscriptenCacheWireBytesReleased = 0;
    wasmImportsMemoryState.emscriptenCacheBuffersReleased = 0;
    wasmImportsMemoryState.streamingCompiledSideModules = 0;
    wasmImportsMemoryState.pthreadWireBytesStripped = 0;
    wasmImportsMemoryState.pthreadWireBuffersStripped = 0;
    return getWasmImportsMemoryStats();
  }

  function safeRequire(id) {
    try {
      return require(id);
    } catch {
      return null;
    }
  }

  const nodeEnvHelpers = typeof require === 'function' ? safeRequire('./loader_env_helpers.js') : null;
  const nodeFaultDiag =
    typeof require === 'function' ? safeRequire('./loader_fault_diagnostics.js') : null;
  const nodeAssetManifest =
    typeof require === 'function' ? safeRequire('./loader_asset_manifest.js') : null;
  const nodePrewarmBridge = typeof require === 'function' ? safeRequire('./prewarm_bridge.js') : null;

  function getEnvHelpers() {
    return (root && root.PlayGta6LoaderEnvHelpers) || nodeEnvHelpers || null;
  }

  function getFaultDiag() {
    return (root && root.PlayGta6LoaderFaultDiagnostics) || nodeFaultDiag || null;
  }

  function getAssetManifest() {
    return (root && root.PlayGta6LoaderAssetManifest) || nodeAssetManifest || null;
  }

  function getPrewarmBridge() {
    return (root && root.PlayGta6PrewarmBridge) || nodePrewarmBridge || null;
  }

  let coordinatorDefaults = {
    report: null,
    getHttpfsClient: null,
    getUserdataStore: null,
    getGpuWorker: null,
    getGpuRing: null,
    getPostToMain: null,
    recordCoordinatorFaultRecord: null,
    getLastCoordinatorFaultRecord: null,
    getLastCoordinatorFaultRecordLine: null,
    getInputSab: null,
    getAudioWorker: null,
    getAudioWorkerReady: null,
    getHttpfsMailboxSab: null,
    getHttpfsMailboxSabs: null,
    isPrewarmIdle: null,
  };

  function bindCoordinatorDefaults(defaults) {
    if (!defaults || typeof defaults !== 'object') {
      coordinatorDefaults = {
        report: null,
        getHttpfsClient: null,
        getUserdataStore: null,
        getGpuWorker: null,
        getGpuRing: null,
        getPostToMain: null,
        recordCoordinatorFaultRecord: null,
        getLastCoordinatorFaultRecord: null,
        getLastCoordinatorFaultRecordLine: null,
        getInputSab: null,
        getAudioWorker: null,
        getAudioWorkerReady: null,
        getHttpfsMailboxSab: null,
        getHttpfsMailboxSabs: null,
        isPrewarmIdle: null,
      };
      return;
    }
    coordinatorDefaults = Object.assign({}, coordinatorDefaults, defaults);
  }

  // Local helper bridges with standalone fallbacks when sibling modules are absent.
  function report(label) {
    if (typeof coordinatorDefaults.report === 'function') {
      return coordinatorDefaults.report(label);
    }
    if (typeof self === 'undefined') return false;
    const BroadcastChannelCtor =
      typeof self.BroadcastChannel === 'function'
        ? self.BroadcastChannel
        : typeof BroadcastChannel === 'function'
          ? BroadcastChannel
          : null;
    return postBroadcastOnce(BroadcastChannelCtor, PROGRESS_CHANNEL_NAME, { label });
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

  function isSharedArrayBuffer(value) {
    if (!value || typeof value !== 'object') return false;
    if (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) return true;
    if (value instanceof ArrayBuffer) return false;
    return Object.prototype.toString.call(value) === '[object SharedArrayBuffer]';
  }

  function isTransferableArrayBuffer(value) {
    if (!value || typeof value !== 'object') return false;
    if (value instanceof ArrayBuffer) return true;
    if (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) return false;
    return Object.prototype.toString.call(value) === '[object ArrayBuffer]';
  }

  function toNonNegativeInt(value, fallback = 0) {
    const fd = getFaultDiag();
    if (fd && typeof fd.toNonNegativeInt === 'function') return fd.toNonNegativeInt(value, fallback);
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
  }

  function toOptionalNonNegativeInt(value) {
    const env = getEnvHelpers();
    if (env && typeof env.toOptionalNonNegativeInt === 'function') {
      return env.toOptionalNonNegativeInt(value);
    }
    if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : null;
  }

  function pickFirstDefined(obj, keys) {
    const env = getEnvHelpers();
    if (env && typeof env.pickFirstDefined === 'function') return env.pickFirstDefined(obj, keys);
    if (!obj || typeof obj !== 'object') return undefined;
    for (let i = 0; i < keys.length; i += 1) {
      const val = obj[keys[i]];
      if (val !== undefined && val !== null && val !== '') return val;
    }
    return undefined;
  }

  function isFaultRecordLine(line) {
    const fd = getFaultDiag();
    if (fd && typeof fd.isFaultRecordLine === 'function') return fd.isFaultRecordLine(line);
    return typeof line === 'string' && /\[fault-record\][ \t]*([^\r\n]*)/i.test(line);
  }

  function parseFaultRecordLine(line) {
    const fd = getFaultDiag();
    if (fd && typeof fd.parseFaultRecordLine === 'function') return fd.parseFaultRecordLine(line);
    if (typeof line !== 'string') return null;
    const m = line.match(/\[fault-record\][ \t]*([^\r\n]*)/i);
    if (!m) return null;
    const body = (m[1] || '').trim();
    if (body.startsWith('{')) {
      try { return JSON.parse(body); } catch { return { raw: body }; }
    }
    return body ? { raw: body } : null;
  }

  function cloneFaultRecord(record) {
    const fd = getFaultDiag();
    if (fd && typeof fd.cloneFaultRecord === 'function') return fd.cloneFaultRecord(record);
    return record && typeof record === 'object' ? Object.assign({}, record) : null;
  }

  function formatFaultRecordConsoleLine(rawLine, faultRecord) {
    const fd = getFaultDiag();
    if (fd && typeof fd.formatFaultRecordConsoleLine === 'function') {
      return fd.formatFaultRecordConsoleLine(rawLine, faultRecord);
    }
    if (typeof rawLine === 'string' && rawLine.trim()) return rawLine.trim();
    return faultRecord ? `[fault-record] ${JSON.stringify(faultRecord)}` : '[fault-record]';
  }

  function emitFaultRecordConsoleError(line, consoleObj) {
    const fd = getFaultDiag();
    if (fd && typeof fd.emitFaultRecordConsoleError === 'function') {
      return fd.emitFaultRecordConsoleError(line, consoleObj);
    }
    const target = consoleObj || (typeof console !== 'undefined' ? console : null);
    if (!target || typeof target.error !== 'function') return false;
    try { target.error(String(line || '')); return true; } catch { return false; }
  }

  function tryOpenBroadcastChannel(BroadcastChannelCtor, channelName) {
    const env = getEnvHelpers();
    if (env && typeof env.tryOpenBroadcastChannel === 'function') {
      return env.tryOpenBroadcastChannel(BroadcastChannelCtor, channelName);
    }
    if (typeof BroadcastChannelCtor !== 'function') return null;
    try { return new BroadcastChannelCtor(channelName); } catch { return null; }
  }

  function closeBroadcastChannel(ch) {
    const env = getEnvHelpers();
    if (env && typeof env.closeBroadcastChannel === 'function') {
      env.closeBroadcastChannel(ch);
      return;
    }
    if (ch && typeof ch.close === 'function') { try { ch.close(); } catch {} }
  }

  function resolveMessageChannelCtor(explicitCtor, scope) {
    const env = getEnvHelpers();
    if (env && typeof env.resolveMessageChannelCtor === 'function') {
      return env.resolveMessageChannelCtor(explicitCtor, scope);
    }
    if (explicitCtor !== undefined) return typeof explicitCtor === 'function' ? explicitCtor : null;
    if (scope && typeof scope.MessageChannel === 'function') return scope.MessageChannel;
    if (typeof self !== 'undefined' && self && typeof self.MessageChannel === 'function') {
      return self.MessageChannel;
    }
    return typeof MessageChannel === 'function' ? MessageChannel : null;
  }

  function closeMessagePort(port) {
    const env = getEnvHelpers();
    if (env && typeof env.closeMessagePort === 'function') {
      env.closeMessagePort(port);
      return;
    }
    if (!port || typeof port !== 'object') return;
    try { port.onmessage = null; } catch {}
    if (typeof port.close === 'function') { try { port.close(); } catch {} }
  }

  function postBroadcastOnce(BroadcastChannelCtor, channelName, payload) {
    const env = getEnvHelpers();
    if (env && typeof env.postBroadcastOnce === 'function') {
      return env.postBroadcastOnce(BroadcastChannelCtor, channelName, payload);
    }
    const ch = tryOpenBroadcastChannel(BroadcastChannelCtor, channelName);
    if (!ch) return false;
    try {
      if (typeof ch.postMessage !== 'function') return false;
      ch.postMessage(payload);
      return true;
    } catch { return false; } finally { closeBroadcastChannel(ch); }
  }

  function isEmscriptenPthreadWorkerName(name) {
    const env = getEnvHelpers();
    if (env && typeof env.isEmscriptenPthreadWorkerName === 'function') {
      return env.isEmscriptenPthreadWorkerName(name);
    }
    return typeof name === 'string' && (name === EMSCRIPTEN_PTHREAD_WORKER_NAME || name.startsWith(`${EMSCRIPTEN_PTHREAD_WORKER_NAME}-`));
  }

  function resolveRuntimeScriptUrl(runtimeScriptUrl, locationHref) {
    const env = getEnvHelpers();
    if (env && typeof env.resolveRuntimeScriptUrl === 'function') {
      return env.resolveRuntimeScriptUrl(runtimeScriptUrl, locationHref);
    }
    const rawScript = typeof runtimeScriptUrl === 'string' && runtimeScriptUrl.trim().length > 0 ? runtimeScriptUrl.trim() : '';
    if (rawScript && /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(rawScript)) return rawScript;
    const baseHref = typeof locationHref === 'string' && locationHref.trim().length > 0 ? locationHref.trim() : (typeof self !== 'undefined' && self && self.location && typeof self.location.href === 'string' ? self.location.href : '');
    if (baseHref && typeof URL === 'function') {
      try { return new URL(rawScript || DEFAULT_RUNTIME_SCRIPT_RELATIVE, baseHref).href; } catch {}
    }
    return rawScript || DEFAULT_RUNTIME_SCRIPT_FALLBACK;
  }

  function extractWasmBasename(value) {
    if (typeof value !== 'string' || value.length === 0) return '';
    const q = value.indexOf('?');
    const h = value.indexOf('#');
    let end = value.length;
    if (q !== -1 && q < end) end = q;
    if (h !== -1 && h < end) end = h;
    const clean = end === value.length ? value : value.slice(0, end);
    const slashIdx = Math.max(clean.lastIndexOf('/'), clean.lastIndexOf('\\'));
    return slashIdx >= 0 ? clean.slice(slashIdx + 1) : clean;
  }

  function sanitizeSideModuleUrls(rawList) {
    const env = getEnvHelpers();
    if (env && typeof env.sanitizeSideModuleUrls === 'function') {
      return env.sanitizeSideModuleUrls(rawList);
    }
    return Array.isArray(rawList) ? rawList.filter((x) => typeof x === 'string' && x.trim().length > 0) : [];
  }

  function resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase) {
    const env = getEnvHelpers();
    if (env && typeof env.resolveSideModuleUrl === 'function') {
      return env.resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase);
    }
    if (typeof file !== 'string') return '';
    const trimmed = file.trim();
    if (!trimmed) return '';
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) return trimmed;
    const base = typeof locateFileBase === 'string' && locateFileBase.trim() ? locateFileBase.trim() : runtimeScriptUrl;
    if (typeof base === 'string' && base && typeof URL === 'function') {
      try { return new URL(trimmed, base).href; } catch {}
    }
    return trimmed;
  }

  function parseGuestManifest(rawManifest) {
    const env = getEnvHelpers();
    if (env && typeof env.parseGuestManifest === 'function') return env.parseGuestManifest(rawManifest);
    if (!rawManifest || typeof rawManifest !== 'object' || Array.isArray(rawManifest)) return null;
    const list = Array.isArray(rawManifest.sideModules) ? rawManifest.sideModules : Array.isArray(rawManifest.side_modules) ? rawManifest.side_modules : [];
    return {
      indirectDispatch: rawManifest.indirectDispatch === 'shard' || rawManifest.indirect_dispatch === 'shard' ? 'shard' : 'table',
      sideModules: list.filter((x) => typeof x === 'string'),
      sideModuleCount: list.length,
      wasmMetrics: rawManifest.wasmMetrics || rawManifest.wasm_metrics || null,
      maxConcurrentPthreadLoads: null,
      runtimeScriptUrl: rawManifest.runtimeScriptUrl || rawManifest.runtime_script_url || null,
    };
  }

  function normalizeMaxConcurrentPthreadLoads(value, fallback = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS) {
    const env = getEnvHelpers();
    if (env && typeof env.normalizeMaxConcurrentPthreadLoads === 'function') {
      return env.normalizeMaxConcurrentPthreadLoads(value, fallback);
    }
    if (value === 0 || value === '0') return 0;
    if (typeof value === 'boolean' || value === null || value === undefined || value === '') return fallback;
    const n = Number(value);
    return Number.isFinite(n) && n >= 1 ? Math.floor(n) : fallback;
  }

  function isPthreadLoadMessage(msg) {
    if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_LOAD_NUMERIC) return true;
    const env = getEnvHelpers();
    if (env && typeof env.isPthreadLoadMessage === 'function') return env.isPthreadLoadMessage(msg);
    return Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_LOAD || msg.cmd === 'CMD_LOAD'));
  }

  function isPthreadLoadedMessage(msg) {
    if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_LOADED_NUMERIC) return true;
    const env = getEnvHelpers();
    if (env && typeof env.isPthreadLoadedMessage === 'function') return env.isPthreadLoadedMessage(msg);
    return Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_LOADED || msg.cmd === 'CMD_LOADED'));
  }

  function isPthreadPostLoadMessage(msg) {
    if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_RUN_NUMERIC) return true;
    const env = getEnvHelpers();
    if (env && typeof env.isPthreadPostLoadMessage === 'function') return env.isPthreadPostLoadMessage(msg);
    return Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_RUN || msg.cmd === 'CMD_RUN' || msg.cmd === PTHREAD_CMD_OBJECT_TRANSFER || msg.cmd === 'CMD_OBJECT_TRANSFER'));
  }

  function isPthreadBootstrapControlMessage(msg) {
    if (
      msg &&
      typeof msg === 'object' &&
      (msg.__playgta6_httpfs_sabs ||
        msg.__playgta6_httpfs_lane_sab ||
        msg.__playgta6_gpu_ring_sab ||
        msg.__playgta6_gpu_ring_lock_sab)
    ) {
      return true;
    }
    const env = getEnvHelpers();
    if (env && typeof env.isPthreadBootstrapControlMessage === 'function') {
      return env.isPthreadBootstrapControlMessage(msg);
    }
    return Boolean(msg && typeof msg === 'object' && (msg.__playgta6_httpfs_sab || msg.__playgta6_tx_port));
  }

  // Bridges to loader_asset_manifest.js with standalone fallbacks.
  function isCompiledWasmModule(value, wasmNs) {
    const am = getAssetManifest();
    if (am && typeof am.isCompiledWasmModule === 'function') return am.isCompiledWasmModule(value, wasmNs);
    if (!value || typeof value !== 'object') return false;
    const ModuleCtor = (wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null) || (typeof WebAssembly !== 'undefined' && typeof WebAssembly.Module === 'function' ? WebAssembly.Module : null);
    return Boolean(ModuleCtor && value instanceof ModuleCtor);
  }

  function getBinaryWireInfo(value, wasmNs) {
    const am = getAssetManifest();
    if (am && typeof am.getBinaryWireInfo === 'function') return am.getBinaryWireInfo(value, wasmNs);
    if (!value || typeof value !== 'object' || isCompiledWasmModule(value, wasmNs)) return null;
    if (isTransferableArrayBuffer(value)) return { backingBuffer: value, byteLength: value.byteLength, isShared: false };
    if (isSharedArrayBuffer(value)) return { backingBuffer: value, byteLength: value.byteLength, isShared: true };
    if (ArrayBuffer.isView(value)) return { backingBuffer: value.buffer, byteLength: value.byteLength, isShared: isSharedArrayBuffer(value.buffer) };
    return null;
  }

  function isWritableOwnProp(obj, key) {
    const am = getAssetManifest();
    if (am && typeof am.isWritableOwnProp === 'function') return am.isWritableOwnProp(obj, key);
    if (!obj || typeof obj !== 'object' || !Object.prototype.hasOwnProperty.call(obj, key)) return false;
    const desc = Object.getOwnPropertyDescriptor(obj, key);
    if (!desc) return false;
    return ('get' in desc || 'set' in desc) ? typeof desc.set === 'function' : desc.writable === true;
  }

  function recordDroppedWasmWireBytes(byteLength, count = 1) {
    const am = getAssetManifest();
    if (am && typeof am.recordDroppedWasmWireBytes === 'function') {
      am.recordDroppedWasmWireBytes(byteLength, count);
    }
  }

  function loaderMark(name, detail) {
    const marks = root && root.PlayGta6LoaderMarks;
    if (marks) marks.mark(name, detail);
  }

  function loaderMarkOnce(name, detail) {
    const marks = root && root.PlayGta6LoaderMarks;
    if (marks) marks.markOnce(name, detail);
  }

  function isPthreadRunMessage(msg) {
    return Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_RUN || msg.cmd === 'CMD_RUN' || msg.cmd === PTHREAD_CMD_RUN_NUMERIC));
  }

  function recordStreamingCompile() {
    const am = getAssetManifest();
    if (am && typeof am.recordStreamingCompile === 'function') am.recordStreamingCompile();
  }

  function recordFallbackCompile() {
    const am = getAssetManifest();
    if (am && typeof am.recordFallbackCompile === 'function') am.recordFallbackCompile();
  }

  function recordSharedModulesDeliveredToPthreads(count = 1) {
    const am = getAssetManifest();
    if (am && typeof am.recordSharedModulesDeliveredToPthreads === 'function') {
      am.recordSharedModulesDeliveredToPthreads(count);
    }
  }

  function releaseWireBytesFromObject(target, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.releaseWireBytesFromObject === 'function') {
      return am.releaseWireBytesFromObject(target, options);
    }
    return { releasedFields: [], releasedBytes: 0, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
  }

  function stripWireBytesFromSharedModules(sharedModules, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.stripWireBytesFromSharedModules === 'function') {
      return am.stripWireBytesFromSharedModules(sharedModules, options);
    }
    return { releasedFields: [], releasedBytes: 0, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
  }

  function isResponseLike(value) {
    if (!value || typeof value !== 'object') return false;
    if (typeof Response === 'function' && value instanceof Response) return true;
    return (
      typeof value.arrayBuffer === 'function' &&
      (value.headers !== undefined || typeof value.ok === 'boolean' || typeof value.status === 'number')
    );
  }

  function estimateObjectWireBytes(target, wasmNs) {
    if (!target || typeof target !== 'object' || isCompiledWasmModule(target, wasmNs)) {
      return 0;
    }
    const direct = getBinaryWireInfo(target, wasmNs);
    if (direct) {
      return direct.isShared ? 0 : toNonNegativeInt(direct.byteLength, 0);
    }
    const counted = new Map();
    const visited = new Set();
    let total = 0;

    const recordInfo = (info) => {
      if (!info || !info.backingBuffer || info.isShared) return;
      const len = toNonNegativeInt(info.byteLength, 0);
      const prev = counted.get(info.backingBuffer) || 0;
      if (len > prev) {
        total += len - prev;
        counted.set(info.backingBuffer, len);
      }
    };

    const walk = (node) => {
      if (!node || typeof node !== 'object' || isCompiledWasmModule(node, wasmNs) || visited.has(node)) {
        return;
      }
      const info = getBinaryWireInfo(node, wasmNs);
      if (info) {
        recordInfo(info);
        return;
      }
      visited.add(node);
      if (node instanceof Map) {
        node.forEach((v) => walk(v));
        return;
      }
      if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i += 1) {
          walk(node[i]);
        }
        return;
      }
      const keys = Object.keys(node);
      for (let i = 0; i < keys.length; i += 1) {
        const k = keys[i];
        if (k === 'wasmMemory' || k === 'memory' || k.startsWith('HEAP')) continue;
        let child;
        try {
          child = node[k];
        } catch {
          continue;
        }
        if (child && typeof child === 'object') {
          walk(child);
        }
      }
    };

    walk(target);
    return total;
  }

  /**
   * Scrub raw Wasm wire bytes and cached preload buffers from an Emscripten `Module`,
   * `sharedModules` / `sharedModulesByName` container, `preloadedImages` / `preloadedAudios`,
   * or staging object while strictly preserving compiled `WebAssembly.Module` handles and
   * Wasm linear memory (`wasmMemory`, `HEAP*`).
   */
  function scrubEmscriptenModuleWireBytes(target, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const wasmNs = safeOpts.wasmApi || (typeof WebAssembly !== 'undefined' ? WebAssembly : null);
    const recordTelemetry = safeOpts.recordTelemetry !== false;
    const strippedBuffers = safeOpts.strippedBuffers instanceof Set ? safeOpts.strippedBuffers : null;
    const releasedFields = [];
    let releasedBytes = 0;
    let droppedBuffers = 0;

    if (!target || typeof target !== 'object' || isCompiledWasmModule(target, wasmNs)) {
      return { releasedFields, releasedBytes, droppedBuffers };
    }

    const countedByBuffer = new Map();
    const visited = new Set();

    const recordBuffer = (info) => {
      if (!info || !info.backingBuffer || info.isShared) {
        return;
      }
      if (strippedBuffers && isTransferableArrayBuffer(info.backingBuffer)) {
        strippedBuffers.add(info.backingBuffer);
      }
      const len = toNonNegativeInt(info.byteLength, 0);
      const prev = countedByBuffer.get(info.backingBuffer);
      if (prev === undefined) {
        countedByBuffer.set(info.backingBuffer, len);
        releasedBytes += len;
        droppedBuffers += 1;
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
      if (isResponseLike(val)) {
        try {
          if (val.body && typeof val.body.cancel === 'function' && !val.bodyUsed) {
            const p = val.body.cancel();
            if (p && typeof p.catch === 'function') p.catch(() => {});
          }
        } catch {
          // Ignore response body cancel errors.
        }
        try {
          obj[key] = null;
          releasedFields.push(path);
          return true;
        } catch {
          return false;
        }
      }
      const info = getBinaryWireInfo(val, wasmNs);
      if (!info || info.isShared) {
        return false;
      }
      try {
        obj[key] = null;
      } catch {
        return false;
      }
      releasedFields.push(path);
      recordBuffer(info);
      return true;
    };

    const scrubContainer = (node, prefix, isMapLikeCollection) => {
      if (!node || typeof node !== 'object' || isCompiledWasmModule(node, wasmNs) || visited.has(node)) {
        return;
      }
      visited.add(node);

      if (node instanceof Map) {
        const entries = Array.from(node.entries());
        for (let i = 0; i < entries.length; i += 1) {
          const [k, v] = entries[i];
          const label = typeof k === 'string' || typeof k === 'number' ? String(k) : 'entry';
          const path = prefix ? `${prefix}.${label}` : label;
          if (!v || typeof v !== 'object' || isCompiledWasmModule(v, wasmNs)) {
            continue;
          }
          if (isResponseLike(v)) {
            try {
              if (v.body && typeof v.body.cancel === 'function' && !v.bodyUsed) {
                const p = v.body.cancel();
                if (p && typeof p.catch === 'function') p.catch(() => {});
              }
            } catch {
              // Ignore response cancel errors.
            }
            node.delete(k);
            releasedFields.push(path);
            continue;
          }
          const info = getBinaryWireInfo(v, wasmNs);
          if (info && !info.isShared) {
            node.delete(k);
            releasedFields.push(path);
            recordBuffer(info);
          } else {
            scrubContainer(v, path, false);
          }
        }
        return;
      }

      if (Array.isArray(node)) {
        let allDirectBinary = node.length > 0;
        for (let i = 0; i < node.length; i += 1) {
          const item = node[i];
          const path = prefix ? `${prefix}[${i}]` : `[${i}]`;
          if (!item || typeof item !== 'object' || isCompiledWasmModule(item, wasmNs)) {
            allDirectBinary = false;
            continue;
          }
          const info = getBinaryWireInfo(item, wasmNs);
          if (info && !info.isShared) {
            if (isWritableOwnProp(node, String(i))) {
              node[i] = null;
              releasedFields.push(path);
              recordBuffer(info);
            }
          } else if (isResponseLike(item)) {
            if (isWritableOwnProp(node, String(i))) {
              node[i] = null;
              releasedFields.push(path);
            }
          } else {
            allDirectBinary = false;
            scrubContainer(item, path, false);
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

      if (isMapLikeCollection) {
        const keys = Object.keys(node);
        for (let i = 0; i < keys.length; i += 1) {
          const k = keys[i];
          const path = prefix ? `${prefix}.${k}` : k;
          if (!nullBinaryProp(node, k, path)) {
            let child;
            try {
              child = node[k];
            } catch {
              continue;
            }
            if (child && typeof child === 'object' && !isCompiledWasmModule(child, wasmNs)) {
              scrubContainer(child, path, false);
            }
          }
        }
        return;
      }

      for (let i = 0; i < EMSCRIPTEN_WIRE_BINARY_KEYS.length; i += 1) {
        const k = EMSCRIPTEN_WIRE_BINARY_KEYS[i];
        if (Object.prototype.hasOwnProperty.call(node, k)) {
          nullBinaryProp(node, k, prefix ? `${prefix}.${k}` : k);
        }
      }
      for (let i = 0; i < EMSCRIPTEN_RESPONSE_KEYS.length; i += 1) {
        const k = EMSCRIPTEN_RESPONSE_KEYS[i];
        if (Object.prototype.hasOwnProperty.call(node, k)) {
          nullBinaryProp(node, k, prefix ? `${prefix}.${k}` : k);
        }
      }
      for (let i = 0; i < EMSCRIPTEN_WIRE_COLLECTION_KEYS.length; i += 1) {
        const k = EMSCRIPTEN_WIRE_COLLECTION_KEYS[i];
        if (!Object.prototype.hasOwnProperty.call(node, k)) continue;
        let child;
        try {
          child = node[k];
        } catch {
          continue;
        }
        if (!child || typeof child !== 'object' || isCompiledWasmModule(child, wasmNs)) continue;
        const path = prefix ? `${prefix}.${k}` : k;
        if (getBinaryWireInfo(child, wasmNs)) {
          nullBinaryProp(node, k, path);
        } else {
          scrubContainer(child, path, true);
        }
      }
    };

    scrubContainer(target, '', safeOpts.mapLike === true || target instanceof Map || Array.isArray(target));

    if (recordTelemetry && (releasedBytes > 0 || droppedBuffers > 0)) {
      recordDroppedWasmWireBytes(releasedBytes, droppedBuffers);
      wasmImportsMemoryState.emscriptenCacheWireBytesReleased += releasedBytes;
      wasmImportsMemoryState.emscriptenCacheBuffersReleased += droppedBuffers;
    }

    return { releasedFields, releasedBytes, droppedBuffers };
  }

  function hasPotentialPthreadWireBytes(msg) {
    return (
      msg.sharedModules !== undefined ||
      msg.sharedModulesByName !== undefined ||
      msg.wasmBinary !== undefined ||
      msg.guestModuleBytes !== undefined ||
      msg.sideModuleBytes !== undefined ||
      msg.preloadedBuffers !== undefined ||
      msg.preloadedImages !== undefined ||
      msg.preloadedAudios !== undefined ||
      msg.sideModules !== undefined
    );
  }

  /**
   * Ensure a message posted to an Emscripten pthread worker NEVER carries raw `ArrayBuffer`
   * wire bytes for precompiled side modules (only `WebAssembly.Module` handles) and prune
   * any stripped `ArrayBuffer`s from `transferList`.
   */
  function stripWireBytesFromPthreadMessage(msg, transferList, options = {}) {
    if (!msg || typeof msg !== 'object' || !hasPotentialPthreadWireBytes(msg)) {
      return { releasedBytes: 0, droppedBuffers: 0, transferList };
    }
    const wasmNs =
      (options && options.wasmApi) || (typeof WebAssembly !== 'undefined' ? WebAssembly : null);
    let strippedBuffers = null;
    let releasedBytes = 0;
    let droppedBuffers = 0;

    if (msg.sharedModules) {
      strippedBuffers = new Set();
      const res = scrubEmscriptenModuleWireBytes(msg.sharedModules, {
        wasmApi: wasmNs,
        recordTelemetry: false,
        strippedBuffers,
        mapLike: true,
      });
      if (res) {
        releasedBytes += toNonNegativeInt(res.releasedBytes, 0);
        droppedBuffers += toNonNegativeInt(res.droppedBuffers, 0);
      }
    }
    if (msg.sharedModulesByName && typeof msg.sharedModulesByName === 'object') {
      if (strippedBuffers === null) {
        strippedBuffers = new Set();
      }
      const res = scrubEmscriptenModuleWireBytes(msg.sharedModulesByName, {
        wasmApi: wasmNs,
        recordTelemetry: false,
        strippedBuffers,
        mapLike: true,
      });
      if (res) {
        releasedBytes += toNonNegativeInt(res.releasedBytes, 0);
        droppedBuffers += toNonNegativeInt(res.droppedBuffers, 0);
      }
    }
    for (let i = 0; i < PTHREAD_FORBIDDEN_WIRE_KEYS.length; i += 1) {
      const key = PTHREAD_FORBIDDEN_WIRE_KEYS[i];
      if (msg[key] === undefined || !Object.prototype.hasOwnProperty.call(msg, key)) continue;
      const val = msg[key];
      if (!val || typeof val !== 'object') continue;
      const direct = getBinaryWireInfo(val, wasmNs);
      if (direct && !direct.isShared) {
        if (isWritableOwnProp(msg, key)) {
          msg[key] = null;
          if (isTransferableArrayBuffer(direct.backingBuffer)) {
            if (strippedBuffers === null) {
              strippedBuffers = new Set();
            }
            strippedBuffers.add(direct.backingBuffer);
          }
          releasedBytes += toNonNegativeInt(direct.byteLength, 0);
          droppedBuffers += 1;
        }
      } else {
        if (strippedBuffers === null) {
          strippedBuffers = new Set();
        }
        const res = scrubEmscriptenModuleWireBytes(val, {
          wasmApi: wasmNs,
          recordTelemetry: false,
          strippedBuffers,
          mapLike: true,
        });
        if (res) {
          releasedBytes += toNonNegativeInt(res.releasedBytes, 0);
          droppedBuffers += toNonNegativeInt(res.droppedBuffers, 0);
        }
      }
    }

    if (msg.wasmBinary !== undefined && Object.prototype.hasOwnProperty.call(msg, 'wasmBinary')) {
      let hasCompiledMainOrShared = isCompiledWasmModule(msg.wasmModule, wasmNs);
      if (!hasCompiledMainOrShared && Array.isArray(msg.sharedModules)) {
        for (let i = 0; i < msg.sharedModules.length; i += 1) {
          if (isCompiledWasmModule(msg.sharedModules[i], wasmNs)) {
            hasCompiledMainOrShared = true;
            break;
          }
        }
      }
      if (hasCompiledMainOrShared) {
        const binInfo = getBinaryWireInfo(msg.wasmBinary, wasmNs);
        if (binInfo && !binInfo.isShared && isWritableOwnProp(msg, 'wasmBinary')) {
          msg.wasmBinary = null;
          if (isTransferableArrayBuffer(binInfo.backingBuffer)) {
            if (strippedBuffers === null) {
              strippedBuffers = new Set();
            }
            strippedBuffers.add(binInfo.backingBuffer);
          }
          releasedBytes += toNonNegativeInt(binInfo.byteLength, 0);
          droppedBuffers += 1;
        }
      }
    }

    let cleanedTransferList = transferList;
    if (Array.isArray(transferList) && strippedBuffers !== null && strippedBuffers.size > 0) {
      cleanedTransferList = transferList.filter((item) => !strippedBuffers.has(item));
    }

    if (releasedBytes > 0 || droppedBuffers > 0) {
      recordDroppedWasmWireBytes(releasedBytes, droppedBuffers);
      wasmImportsMemoryState.pthreadWireBytesStripped += releasedBytes;
      wasmImportsMemoryState.pthreadWireBuffersStripped += droppedBuffers;
    }

    return { releasedBytes, droppedBuffers, transferList: cleanedTransferList };
  }

  function createRuntimeLocateFile(runtimeScriptUrl, locateFileBase, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.createRuntimeLocateFile === 'function') {
      return am.createRuntimeLocateFile(runtimeScriptUrl, locateFileBase, options);
    }
    const fn = (file) => resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase);
    fn.getProgress = () => ({ loadedCount: 0, totalCount: 0, remainingCount: 0, complete: true, pct: 100, loadedModules: [], expectedModules: [] });
    return fn;
  }

  function createMemfsPipelineDumpSyncer(options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.createMemfsPipelineDumpSyncer === 'function') {
      return am.createMemfsPipelineDumpSyncer(options);
    }
    const emptyStats = () => ({ enabled: false, filesUploaded: 0, bytesUploaded: 0, uploadErrors: 0, lastFlushAtMs: null, pendingCount: 0 });
    return { enabled: false, start: () => false, stop: () => Promise.resolve(emptyStats()), flush: () => Promise.resolve(emptyStats()), ensureDumpDir: () => false, attachModule() {}, setFS() {}, getStats: emptyStats };
  }

  function createSaveSyncController(options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.createSaveSyncController === 'function') {
      return am.createSaveSyncController(options);
    }
    const emptyStats = () => ({ active: false, lastPersistedGeneration: '0', persistedFiles: 0, deletedFiles: 0, flushCount: 0, errorCount: 0, pendingPaths: 0, lastFlushAtMs: null });
    return { enabled: false, start: () => false, stop: () => Promise.resolve(emptyStats()), flush: () => Promise.resolve(emptyStats()), pollAndPersist: () => Promise.resolve(emptyStats()), attachModule() {}, setFS() {}, getStats: emptyStats };
  }

  function createRuntimePrewarmBridge(moduleOrExports, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.createRuntimePrewarmBridge === 'function') {
      return am.createRuntimePrewarmBridge(moduleOrExports, options);
    }
    return null;
  }

  function readPrewarmProgress(moduleOrExports, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.readPrewarmProgress === 'function') {
      return am.readPrewarmProgress(moduleOrExports, options);
    }
    return null;
  }

  function savePrewarmWarmList(moduleOrExports, options = {}) {
    const am = getAssetManifest();
    if (am && typeof am.savePrewarmWarmList === 'function') {
      return am.savePrewarmWarmList(moduleOrExports, options);
    }
    return null;
  }

  // ---------------------------------------------------------------------------
  // Wasm linear-memory, buffer pool, and GPU command-packet ABI utilities
  // ---------------------------------------------------------------------------
  function resolveBuffer(memoryOrBuffer) {
    if (!memoryOrBuffer) return null;
    if (memoryOrBuffer.buffer) return memoryOrBuffer.buffer;
    if (memoryOrBuffer instanceof ArrayBuffer || isTransferableArrayBuffer(memoryOrBuffer)) return memoryOrBuffer;
    if (
      (typeof SharedArrayBuffer !== 'undefined' && memoryOrBuffer instanceof SharedArrayBuffer) ||
      isSharedArrayBuffer(memoryOrBuffer)
    ) {
      return memoryOrBuffer;
    }
    return null;
  }

  function isRangeErrorLike(err) {
    return Boolean(err && (err instanceof RangeError || err.name === 'RangeError'));
  }

  function rethrowArrayBufferOom(err, context, byteLength, wasmMemBytes) {
    if (!isRangeErrorLike(err)) {
      throw err;
    }
    const rawMsg = String(err.message || 'Array buffer allocation failed').replace(
      /\s*\(context=[^)]*\)\s*$/,
      '',
    );
    const hasOomPhrase = /array\s*buffer\s*allocation\s*failed/i.test(rawMsg);
    const prefix = hasOomPhrase ? rawMsg : `Array buffer allocation failed: ${rawMsg}`;
    const memBytes = Number.isFinite(wasmMemBytes) && wasmMemBytes >= 0 ? Math.floor(wasmMemBytes) : 0;
    const wrapped = new RangeError(
      `${prefix} (context=${context}, bytes=${byteLength}, wasmMemBytes=${memBytes})`,
    );
    if (typeof err.stack === 'string' && err.stack.length > 0) {
      try {
        wrapped.stack = err.stack;
      } catch {
        // Ignore non-writable stack property.
      }
    }
    throw wrapped;
  }

  function readLiveWasmMemoryBytes(scopeOrMod, hostImportsRef = null) {
    const candidates = [
      scopeOrMod && scopeOrMod.wasmMemory,
      scopeOrMod && scopeOrMod.memory,
      scopeOrMod && scopeOrMod.HEAPU8 && scopeOrMod.HEAPU8.buffer,
      scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.wasmMemory,
      scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.memory,
      scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.HEAPU8 && scopeOrMod.Module.HEAPU8.buffer,
    ];
    if (hostImportsRef && typeof hostImportsRef.getMemory === 'function') {
      try {
        candidates.push(hostImportsRef.getMemory());
      } catch {}
    } else if (
      hostImportsRef &&
      hostImportsRef.hostImports &&
      typeof hostImportsRef.hostImports.getMemory === 'function'
    ) {
      try {
        candidates.push(hostImportsRef.hostImports.getMemory());
      } catch {}
    }
    for (let i = 0; i < candidates.length; i += 1) {
      const buf = resolveBuffer(candidates[i]);
      if (buf && typeof buf.byteLength === 'number' && Number.isFinite(buf.byteLength) && buf.byteLength >= 0) {
        return Math.floor(buf.byteLength);
      }
    }
    return null;
  }

  function extractCompactErrorStack(rawStack, maxFrames = 6, maxChars = 600) {
    if (typeof rawStack !== 'string' || rawStack.trim().length === 0) {
      return '';
    }
    const rawLines = rawStack.split(/\r?\n/);
    const frames = [];
    for (let i = 0; i < rawLines.length && frames.length < maxFrames; i += 1) {
      const line = rawLines[i].trim();
      if (!line) continue;
      if (i === 0 && !/^at\s+/i.test(line) && !/@/.test(line) && !/:\d+:\d+/.test(line)) {
        continue;
      }
      frames.push(line.replace(/\s+/g, ' '));
    }
    if (frames.length === 0) {
      return '';
    }
    let joined = frames.join(' <- ');
    if (joined.length > maxChars) {
      joined = `${joined.slice(0, maxChars - 3)}...`;
    }
    return joined;
  }

  function formatPthreadWorkerErrorEvent(ev, workerName, extra = null) {
    const safeName =
      typeof workerName === 'string' && workerName.length > 0
        ? workerName
        : EMSCRIPTEN_PTHREAD_WORKER_NAME;
    let message = '';
    let filename = '';
    let lineno = 0;
    let colno = 0;
    let errorName = '';
    let rawStack = '';
    if (ev instanceof Error) {
      errorName = ev.name || 'Error';
      message = ev.message || String(ev);
      if (typeof ev.stack === 'string') rawStack = ev.stack;
    } else if (ev && typeof ev === 'object') {
      const inner = ev.error || ev.reason || null;
      if (
        inner instanceof Error ||
        (inner && typeof inner === 'object' && typeof inner.message === 'string')
      ) {
        errorName = typeof inner.name === 'string' ? inner.name : '';
        message = inner.message || String(inner);
      }
      if (inner && typeof inner.stack === 'string') {
        rawStack = inner.stack;
      } else if (typeof ev.stack === 'string') {
        rawStack = ev.stack;
      }
      if (!message && typeof ev.message === 'string') message = ev.message;
      if (typeof ev.filename === 'string') filename = ev.filename;
      if (typeof ev.lineno === 'number' && Number.isFinite(ev.lineno) && ev.lineno > 0) {
        lineno = Math.floor(ev.lineno);
      }
      if (typeof ev.colno === 'number' && Number.isFinite(ev.colno) && ev.colno > 0) {
        colno = Math.floor(ev.colno);
      }
    } else if (ev !== undefined && ev !== null) {
      message = String(ev);
    }
    if (!message) message = 'uncaught pthread worker error';
    const isArrayBufferOom = /array\s*buffer\s*allocation\s*failed/i.test(message);
    const loc = filename ? ` (${extractWasmBasename(filename) || filename}:${lineno}:${colno})` : '';
    const prefix = errorName && !message.startsWith(errorName) ? `${errorName}: ` : '';
    // #2419: a stack overflow keeps up to 200 frames (bounded) so the recursion cycle stays visible.
    const isStackOverflow = errorName === 'RangeError' && /call stack/i.test(message);
    const compactStack = isStackOverflow
      ? extractCompactErrorStack(rawStack, 200, 32000)
      : extractCompactErrorStack(rawStack, 6, 600);
    const parts = [];
    let wasmMemoryBytes = null;
    if (extra && typeof extra === 'object') {
      if (Number.isFinite(extra.sharedModuleCount)) {
        parts.push(`sharedModules=${Math.max(0, Math.floor(extra.sharedModuleCount))}`);
      }
      if (Number.isFinite(extra.sharedModuleHits)) {
        parts.push(`sharedHits=${Math.max(0, Math.floor(extra.sharedModuleHits))}`);
      }
      if (Number.isFinite(extra.sharedModuleMisses) && extra.sharedModuleMisses > 0) {
        parts.push(`sharedMisses=${Math.floor(extra.sharedModuleMisses)}`);
      }
      if (Number.isFinite(extra.pthreadActiveCount)) {
        parts.push(`activePthreads=${Math.max(0, Math.floor(extra.pthreadActiveCount))}`);
      }
      if (Number.isFinite(extra.wasmMemoryBytes) && extra.wasmMemoryBytes >= 0) {
        wasmMemoryBytes = Math.floor(extra.wasmMemoryBytes);
        parts.push(`wasmMemMiB=${(wasmMemoryBytes / (1024 * 1024)).toFixed(1)}`);
      }
    }
    const suffix = parts.length > 0 ? ` [${parts.join(', ')}]` : '';
    const stackSuffix = compactStack ? ` | stack: ${compactStack}` : '';
    return {
      workerName: safeName,
      errorName: errorName || null,
      message,
      filename: filename || null,
      lineno,
      colno,
      isArrayBufferOom,
      wasmMemoryBytes,
      stack: compactStack || null,
      formatted: `pthread worker "${safeName}" error: ${prefix}${message}${loc}${suffix}${stackSuffix}`,
    };
  }

  function copyMemoryBytes(buf, ptr, len) {
    const byteOffset = ptrToNumber(ptr, 'ptr');
    const byteLength = ptrToNumber(len, 'len');
    if (byteOffset + byteLength > buf.byteLength) {
      throw new RangeError(
        `Wasm memory read out of bounds: [${byteOffset}..${byteOffset + byteLength}) > ${buf.byteLength}`,
      );
    }
    let copy;
    try {
      copy = new Uint8Array(byteLength);
    } catch (err) {
      rethrowArrayBufferOom(err, 'copyMemoryBytes', byteLength, buf.byteLength);
    }
    if (byteLength > 0) {
      copy.set(new Uint8Array(buf, byteOffset, byteLength));
    }
    return copy;
  }


  /**
   * Return a standalone transferable `ArrayBuffer` for a GPU command batch.
   *
   * When `bytes` is already a standalone non-shared `ArrayBuffer` or a view covering
   * the full length of a non-shared `ArrayBuffer` (such as the fresh `Uint8Array`
   * returned by `copyMemoryBytes()`), its backing buffer is returned directly with
   * zero extra allocation or memcpy. Subviews and `SharedArrayBuffer`-backed views
   * fall back to copying into a fresh `ArrayBuffer`.
   */
  function toTransferableArrayBuffer(bytes) {
    if (!bytes) {
      return null;
    }
    if (isTransferableArrayBuffer(bytes)) {
      return bytes;
    }
    if (ArrayBuffer.isView(bytes)) {
      const buf = bytes.buffer;
      if (
        isTransferableArrayBuffer(buf) &&
        bytes.byteOffset === 0 &&
        bytes.byteLength === buf.byteLength
      ) {
        return buf;
      }
      let copy;
      try {
        copy = new Uint8Array(bytes.byteLength);
      } catch (err) {
        rethrowArrayBufferOom(err, 'toTransferableArrayBuffer', bytes.byteLength, buf.byteLength);
      }
      if (bytes.byteLength > 0) {
        copy.set(new Uint8Array(buf, bytes.byteOffset, bytes.byteLength));
      }
      return copy.buffer;
    }
    if (isSharedArrayBuffer(bytes)) {
      let copy;
      try {
        copy = new Uint8Array(bytes.byteLength);
      } catch (err) {
        rethrowArrayBufferOom(err, 'toTransferableArrayBuffer', bytes.byteLength, bytes.byteLength);
      }
      if (bytes.byteLength > 0) {
        copy.set(new Uint8Array(bytes));
      }
      return copy.buffer;
    }
    return null;
  }

  /**
   * Bounded pool of warm transferable `ArrayBuffer`s for large GPU command batches (G75, #663).
   * Reusing already-faulted buffers returned from `wgpu_worker` avoids per-frame OS zero-page
   * faults when streaming 4K Bink2 texture uploads (~12 MiB/frame).
   */
  function createWarmCmdBufferPool(options = {}) {
    const minBytes =
      Number.isInteger(options.minBytes) && options.minBytes > 0
        ? options.minBytes
        : WGPU_CMD_POOL_MIN_BYTES;
    const maxBytes =
      Number.isInteger(options.maxBytes) && options.maxBytes >= minBytes
        ? options.maxBytes
        : WGPU_CMD_POOL_MAX_BYTES;
    const maxBuffers =
      Number.isInteger(options.maxBuffers) && options.maxBuffers > 0
        ? options.maxBuffers
        : WGPU_CMD_POOL_MAX_BUFFERS;
    const maxSlackBytes =
      Number.isInteger(options.maxSlackBytes) && options.maxSlackBytes >= 0
        ? options.maxSlackBytes
        : WGPU_CMD_POOL_MAX_SLACK_BYTES;
    const defaultMaxTotalBytes =
      Number.isInteger(options.maxBytes) && options.maxBytes > WGPU_CMD_POOL_MAX_TOTAL_BYTES
        ? options.maxBytes
        : Math.min(maxBytes * maxBuffers, WGPU_CMD_POOL_MAX_TOTAL_BYTES);
    const maxTotalBytes =
      Number.isInteger(options.maxTotalBytes) && options.maxTotalBytes >= minBytes
        ? options.maxTotalBytes
        : defaultMaxTotalBytes;
    const buffers = [];
    let totalBytes = 0;

    function pruneDetached() {
      let writeIdx = 0;
      let nextTotal = 0;
      for (let i = 0; i < buffers.length; i += 1) {
        const buf = buffers[i];
        if (!isTransferableArrayBuffer(buf) || buf.detached || buf.byteLength === 0) {
          continue;
        }
        if (writeIdx !== i) {
          buffers[writeIdx] = buf;
        }
        nextTotal += buf.byteLength;
        writeIdx += 1;
      }
      if (writeIdx !== buffers.length) {
        buffers.length = writeIdx;
      }
      totalBytes = nextTotal;
    }

    function removeAt(idx) {
      const removed = buffers[idx];
      const lastIdx = buffers.length - 1;
      for (let i = idx; i < lastIdx; i += 1) {
        buffers[i] = buffers[i + 1];
      }
      buffers.length = lastIdx;
      if (removed && typeof removed.byteLength === 'number') {
        totalBytes = Math.max(0, totalBytes - removed.byteLength);
      }
      return removed;
    }

    return {
      get size() {
        return buffers.length;
      },
      get totalBytes() {
        pruneDetached();
        return totalBytes;
      },
      get maxBytes() {
        return maxBytes;
      },
      get maxTotalBytes() {
        return maxTotalBytes;
      },
      isEligibleSize(byteLength) {
        return (
          typeof byteLength === 'number' &&
          Number.isInteger(byteLength) &&
          byteLength >= minBytes &&
          byteLength <= maxBytes &&
          byteLength <= maxTotalBytes
        );
      },
      acquire(byteLength) {
        if (!this.isEligibleSize(byteLength) || buffers.length === 0) {
          return null;
        }
        const upperBound = Math.max(byteLength * 2, byteLength + maxSlackBytes);
        let bestIndex = -1;
        let bestSize = Infinity;
        pruneDetached();
        for (let i = 0; i < buffers.length; i += 1) {
          const len = buffers[i].byteLength;
          if (len >= byteLength && len <= upperBound && len < bestSize) {
            bestIndex = i;
            bestSize = len;
          }
        }
        if (bestIndex < 0) {
          return null;
        }
        return removeAt(bestIndex);
      },
      acquireCapped(minSize, maxSize) {
        if (
          typeof minSize !== 'number' ||
          typeof maxSize !== 'number' ||
          minSize <= 0 ||
          maxSize < minSize ||
          buffers.length === 0
        ) {
          return null;
        }
        let bestIndex = -1;
        let bestSize = Infinity;
        pruneDetached();
        for (let i = 0; i < buffers.length; i += 1) {
          const len = buffers[i].byteLength;
          if (len >= minSize && len <= maxSize && len < bestSize) {
            bestIndex = i;
            bestSize = len;
          }
        }
        return bestIndex < 0 ? null : removeAt(bestIndex);
      },
      recycle(buf) {
        if (!isTransferableArrayBuffer(buf) || buf.detached) {
          return false;
        }
        const len = buf.byteLength;
        if (len < minBytes || len > maxBytes || len > maxTotalBytes) {
          return false;
        }
        pruneDetached();
        while (buffers.length > 0 && (buffers.length >= maxBuffers || totalBytes + len > maxTotalBytes)) {
          removeAt(0);
        }
        buffers.push(buf);
        totalBytes += len;
        return true;
      },
      trim(targetMaxBytes = 0) {
        const cap = Number.isFinite(targetMaxBytes) && targetMaxBytes > 0 ? Math.floor(targetMaxBytes) : 0;
        pruneDetached();
        const before = totalBytes;
        while (buffers.length > 0 && totalBytes > cap) {
          let largestIdx = 0;
          let largestLen = buffers[0].byteLength;
          for (let i = 1; i < buffers.length; i += 1) {
            if (buffers[i].byteLength > largestLen) {
              largestLen = buffers[i].byteLength;
              largestIdx = i;
            }
          }
          removeAt(largestIdx);
        }
        return Math.max(0, before - totalBytes);
      },
      clear() {
        buffers.length = 0;
        totalBytes = 0;
      },
    };
  }

  function createBoundedFallbackChunkPool(options = {}) {
    const maxBytes =
      Number.isInteger(options.maxBytes) &&
      options.maxBytes >= 4096 &&
      options.maxBytes <= WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES
        ? options.maxBytes
        : WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES;
    const minBytes =
      Number.isInteger(options.minBytes) && options.minBytes > 0 && options.minBytes <= maxBytes
        ? options.minBytes
        : 4096;
    const maxBuffers =
      Number.isInteger(options.maxBuffers) && options.maxBuffers > 0
        ? Math.min(options.maxBuffers, WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS)
        : WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS;
    return createWarmCmdBufferPool({
      minBytes,
      maxBytes,
      maxBuffers,
      maxTotalBytes: maxBytes * maxBuffers,
      maxSlackBytes: maxBytes,
    });
  }

  function isPowerOfTwoInt(value) {
    return (
      typeof value === 'number' &&
      Number.isInteger(value) &&
      value > 0 &&
      value <= 0x40000000 &&
      (value & (value - 1)) === 0
    );
  }

  /**
   * Zero-dependency SharedArrayBuffer GpuRingHeader producer view binary-compatible with
   * `runtime/gpu/gpu_ring.h` and `web/workers/gpu_ring.js` (`GpuRingBuffer`).
   * Used by `em-pthread` workers (which skip sibling `importScripts`) and coordinator so
   * `host_wgpu_submit` writes directly into the SAB ring with 0 JS heap allocations and
   * race-free `Atomics.wait` backpressure on `READ_POS`.
   */
  function createSabGpuRingProducer(sab, lockSab = null) {
    if (!isSharedArrayBuffer(sab) || sab.byteLength < GPU_RING_HEADER_BYTES) {
      return null;
    }
    const hdrU32 = new Uint32Array(sab, 0, GPU_RING_HEADER_WORDS);
    const hdrI32 = new Int32Array(sab, 0, GPU_RING_HEADER_WORDS);
    const magic = Atomics.load(hdrU32, GPU_RING_HDR_MAGIC);
    const version = Atomics.load(hdrU32, GPU_RING_HDR_VERSION);
    const cap = Atomics.load(hdrU32, GPU_RING_HDR_CAPACITY);
    if (
      magic !== GPU_RING_MAGIC ||
      version !== GPU_RING_VERSION ||
      !isPowerOfTwoInt(cap) ||
      sab.byteLength < GPU_RING_HEADER_BYTES + cap
    ) {
      return null;
    }
    const mask = (cap - 1) >>> 0;
    const data = new Uint8Array(sab, GPU_RING_HEADER_BYTES, cap);
    const lockI32 =
      isSharedArrayBuffer(lockSab) && lockSab.byteLength >= 4 ? new Int32Array(lockSab, 0, 1) : null;

    function snapshotUsed() {
      let readPos = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS);
      let writePos = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS);
      let used = (writePos - readPos) >>> 0;
      if (used > cap) {
        for (let attempt = 0; attempt < 2 && used > cap; attempt += 1) {
          readPos = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS);
          writePos = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS);
          used = (writePos - readPos) >>> 0;
        }
        if (used > 0x80000000) used = 0;
        else if (used > cap) used = cap;
      }
      return used;
    }

    return {
      get sab() {
        return sab;
      },
      get lockSab() {
        return lockI32 ? lockSab : null;
      },
      get capacityBytes() {
        return cap;
      },
      get headerI32() {
        return hdrI32;
      },
      get headerU32() {
        return hdrU32;
      },
      get isShutdown() {
        return (Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0;
      },
      availableBytes() {
        return snapshotUsed();
      },
      freeBytes() {
        const used = snapshotUsed();
        return used >= cap ? 0 : cap - used;
      },
      waitForSpace(requiredBytes = 1, timeoutMs = WGPU_CMD_SAB_RING_WAIT_STEP_MS) {
        if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
          return 'shutdown';
        }
        const req =
          typeof requiredBytes === 'number' && Number.isFinite(requiredBytes) && requiredBytes > 0
            ? Math.floor(requiredBytes)
            : 0;
        if (req === 0) return 'ok';
        if (req > cap) return 'timed-out';
        const readPos = Atomics.load(hdrI32, GPU_RING_HDR_READ_POS);
        const writePos = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS);
        const rawUsed = (writePos - (readPos >>> 0)) >>> 0;
        const used = rawUsed > cap ? (rawUsed > 0x80000000 ? 0 : cap) : rawUsed;
        if (cap - used >= req) {
          return 'ok';
        }
        if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
          return 'shutdown';
        }
        if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') {
          return 'unsupported';
        }
        const bounded =
          typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs >= 0
            ? timeoutMs
            : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
        try {
          const res = Atomics.wait(hdrI32, GPU_RING_HDR_READ_POS, readPos, bounded);
          if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
            return 'shutdown';
          }
          return res;
        } catch {
          return 'unsupported';
        }
      },
      writeBytes(input, notify = true) {
        if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
          return false;
        }
        const src =
          input instanceof Uint8Array
            ? input
            : ArrayBuffer.isView(input)
              ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
              : new Uint8Array(input);
        const len = src.byteLength;
        if (len === 0) return true;
        if (len > cap) return false;
        const writePos = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS);
        const readPos = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS);
        const used = (writePos - readPos) >>> 0;
        const free = used >= cap ? 0 : cap - used;
        if (len > free) {
          return false;
        }
        const offset = writePos & mask;
        if (offset + len <= cap) {
          if (len <= 64) {
            for (let i = 0; i < len; i += 1) data[offset + i] = src[i];
          } else {
            data.set(src, offset);
          }
        } else {
          const firstLen = cap - offset;
          const secondLen = len - firstLen;
          if (firstLen <= 256) {
            for (let i = 0; i < firstLen; i += 1) data[offset + i] = src[i];
          } else {
            data.set(src.subarray(0, firstLen), offset);
          }
          if (secondLen <= 256) {
            for (let i = 0; i < secondLen; i += 1) data[i] = src[firstLen + i];
          } else {
            data.set(src.subarray(firstLen, len), 0);
          }
        }
        Atomics.store(hdrU32, GPU_RING_HDR_WRITE_POS, (writePos + len) >>> 0);
        if (notify !== false) {
          Atomics.add(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1);
          Atomics.notify(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1);
        }
        return true;
      },
      acquireLock(deadlineMs, stepMs, nowFn) {
        if (!lockI32) return 'ok';
        if (Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
        const clock = typeof nowFn === 'function' ? nowFn : Date.now;
        const step =
          typeof stepMs === 'number' && Number.isFinite(stepMs) && stepMs > 0
            ? Math.min(stepMs, 10)
            : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
        while (clock() < deadlineMs) {
          if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
            return 'shutdown';
          }
          if (Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
          if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') {
            return 'unsupported';
          }
          const rem = deadlineMs - clock();
          if (rem <= 0) break;
          try {
            Atomics.wait(lockI32, 0, 1, Math.min(step, rem));
          } catch {
            return 'unsupported';
          }
        }
        if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) {
          return 'shutdown';
        }
        return Atomics.compareExchange(lockI32, 0, 0, 1) === 0 ? 'ok' : 'timed-out';
      },
      releaseLock() {
        if (!lockI32) return;
        Atomics.store(lockI32, 0, 0);
        Atomics.notify(lockI32, 0, 1);
      },
      shutdown() {
        Atomics.or(hdrU32, GPU_RING_HDR_RESERVED0, GPU_RING_FLAG_SHUTDOWN);
        Atomics.add(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1);
        Atomics.notify(hdrI32, GPU_RING_HDR_NOTIFY_SEQ);
        Atomics.notify(hdrI32, GPU_RING_HDR_READ_POS);
        if (lockI32) {
          Atomics.notify(lockI32, 0);
        }
      },
    };
  }

  function initGpuRingSab(requestedCapacityBytes) {
    if (typeof SharedArrayBuffer !== 'function') {
      return null;
    }
    const candidates = isPowerOfTwoInt(requestedCapacityBytes)
      ? [requestedCapacityBytes]
      : [WGPU_CMD_SAB_RING_DEFAULT_CAPACITY_BYTES, 2 * 1024 * 1024, 1024 * 1024];
    let sab = null;
    let cap = 0;
    for (let i = 0; i < candidates.length; i += 1) {
      try {
        sab = new SharedArrayBuffer(GPU_RING_HEADER_BYTES + candidates[i]);
        cap = candidates[i];
        break;
      } catch {
        sab = null;
      }
    }
    if (!sab || cap <= 0) {
      return null;
    }
    let lockSab = null;
    try {
      lockSab = new SharedArrayBuffer(4);
    } catch {
      lockSab = null;
    }
    const hdrU32 = new Uint32Array(sab, 0, GPU_RING_HEADER_WORDS);
    for (let i = 0; i < GPU_RING_HEADER_WORDS; i += 1) {
      Atomics.store(hdrU32, i, 0);
    }
    Atomics.store(hdrU32, GPU_RING_HDR_VERSION, GPU_RING_VERSION);
    Atomics.store(hdrU32, GPU_RING_HDR_CAPACITY, cap);
    // Publish magic last so concurrent attachers observe initialized metadata.
    Atomics.store(hdrU32, GPU_RING_HDR_MAGIC, GPU_RING_MAGIC);
    const producer = createSabGpuRingProducer(sab, lockSab);
    return producer ? { sab, lockSab, capacityBytes: cap, producer } : null;
  }

  function asDataView(bytes) {
    if (isTransferableArrayBuffer(bytes) || isSharedArrayBuffer(bytes)) {
      return new DataView(bytes);
    }
    if (ArrayBuffer.isView(bytes)) {
      return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    }
    return null;
  }

  /**
   * Walk a little-endian GpuPacketHeader stream (u16 opcode, u16 flags, u32 payloadSize)
   * and report whether it contains a Present packet. Never throws on truncated or malformed input.
   */
  function inspectGpuPacketBatchForPresent(bytes, out = null) {
    const result = out && typeof out === 'object' ? out : {};
    result.packetCount = 0;
    result.hasPresent = false;
    result.firstPresentOffset = -1;
    result.truncated = false;

    if (bytes instanceof Uint8Array) {
      const total = bytes.length;
      let offset = 0;
      while (offset < total) {
        if (offset + GPU_PACKET_HEADER_BYTES > total) {
          result.truncated = true;
          break;
        }
        const opcode = bytes[offset] | (bytes[offset + 1] << 8);
        const payloadBytes =
          (bytes[offset + 4] |
            (bytes[offset + 5] << 8) |
            (bytes[offset + 6] << 16) |
            (bytes[offset + 7] << 24)) >>>
          0;
        const payloadOffset = offset + GPU_PACKET_HEADER_BYTES;
        if (payloadBytes > total - payloadOffset) {
          result.truncated = true;
          break;
        }
        if (opcode === GPU_OPCODE_PRESENT && !result.hasPresent) {
          result.hasPresent = true;
          result.firstPresentOffset = offset;
        }
        result.packetCount += 1;
        offset = payloadOffset + payloadBytes;
      }
      return result;
    }

    let view;
    try {
      view = asDataView(bytes);
    } catch {
      return result;
    }
    if (!view) {
      return result;
    }

    const total = view.byteLength;
    let offset = 0;

    while (offset < total) {
      if (offset + GPU_PACKET_HEADER_BYTES > total) {
        result.truncated = true;
        break;
      }
      let opcode;
      let payloadBytes;
      try {
        opcode = view.getUint16(offset, true);
        payloadBytes = view.getUint32(offset + 4, true);
      } catch {
        result.truncated = true;
        break;
      }
      const payloadOffset = offset + GPU_PACKET_HEADER_BYTES;
      const remaining = total - payloadOffset;
      if (payloadBytes > remaining) {
        result.truncated = true;
        break;
      }
      if (opcode === GPU_OPCODE_PRESENT && !result.hasPresent) {
        result.hasPresent = true;
        result.firstPresentOffset = offset;
      }
      result.packetCount += 1;
      offset = payloadOffset + payloadBytes;
    }

    return result;
  }

  /**
   * Inspect a GpuPacketHeader stream (bounded to optional `explicitByteLength`) for
   * Present backpressure classification: identifies whether the batch contains a
   * Present packet and whether it is a pure/keep-alive Present batch (only NOP,
   * BeginFrame, ClearColor, Present — zero resource/state/draw/compute packets).
   * Never throws on truncated or malformed input.
   */
  function inspectGpuPacketBatchForBackpressure(bytes, explicitByteLength, out = null) {
    const result = out && typeof out === 'object' ? out : {};
    result.packetCount = 0;
    result.hasPresent = false;
    result.isPurePresent = false;
    result.truncated = false;

    if (bytes instanceof Uint8Array) {
      const total =
        typeof explicitByteLength === 'number' &&
        Number.isInteger(explicitByteLength) &&
        explicitByteLength >= 0 &&
        explicitByteLength <= bytes.length
          ? explicitByteLength
          : bytes.length;
      if (total === 0) {
        return result;
      }
      let packetCount = 0;
      let hasPresent = false;
      let hasNonPurePacket = false;
      let truncated = false;
      let offset = 0;
      while (offset < total) {
        if (offset + GPU_PACKET_HEADER_BYTES > total) {
          truncated = true;
          break;
        }
        const opcode = bytes[offset] | (bytes[offset + 1] << 8);
        const payloadBytes =
          (bytes[offset + 4] |
            (bytes[offset + 5] << 8) |
            (bytes[offset + 6] << 16) |
            (bytes[offset + 7] << 24)) >>>
          0;
        const payloadOffset = offset + GPU_PACKET_HEADER_BYTES;
        if (payloadBytes > total - payloadOffset) {
          truncated = true;
          break;
        }
        if (opcode === GPU_OPCODE_PRESENT) {
          hasPresent = true;
        }
        if (opcode > GPU_OPCODE_PRESENT || ((1 << opcode) & GPU_PURE_PRESENT_OPCODE_MASK) === 0) {
          hasNonPurePacket = true;
        }
        packetCount += 1;
        offset = payloadOffset + payloadBytes;
      }
      result.packetCount = packetCount;
      result.hasPresent = hasPresent;
      result.isPurePresent = hasPresent && !truncated && !hasNonPurePacket;
      result.truncated = truncated;
      return result;
    }

    let view;
    try {
      view = asDataView(bytes);
    } catch {
      return result;
    }
    if (!view) {
      return result;
    }
    const total =
      typeof explicitByteLength === 'number' &&
      Number.isInteger(explicitByteLength) &&
      explicitByteLength >= 0 &&
      explicitByteLength <= view.byteLength
        ? explicitByteLength
        : view.byteLength;
    if (total === 0) {
      return result;
    }

    let packetCount = 0;
    let hasPresent = false;
    let hasNonPurePacket = false;
    let truncated = false;
    let offset = 0;

    while (offset < total) {
      if (offset + GPU_PACKET_HEADER_BYTES > total) {
        truncated = true;
        break;
      }
      let opcode;
      let payloadBytes;
      try {
        opcode = view.getUint16(offset, true);
        payloadBytes = view.getUint32(offset + 4, true);
      } catch {
        truncated = true;
        break;
      }
      const payloadOffset = offset + GPU_PACKET_HEADER_BYTES;
      const remaining = total - payloadOffset;
      if (payloadBytes > remaining) {
        truncated = true;
        break;
      }
      if (opcode === GPU_OPCODE_PRESENT) {
        hasPresent = true;
      }
      if (opcode > GPU_OPCODE_PRESENT || ((1 << opcode) & GPU_PURE_PRESENT_OPCODE_MASK) === 0) {
        hasNonPurePacket = true;
      }
      packetCount += 1;
      offset = payloadOffset + payloadBytes;
    }

    result.packetCount = packetCount;
    result.hasPresent = hasPresent;
    result.isPurePresent = hasPresent && !truncated && !hasNonPurePacket;
    result.truncated = truncated;
    return result;
  }

  // ---------------------------------------------------------------------------
  function formatUserdataError(err, depth = 0) {
    if (
      depth === 0 &&
      root &&
      root.PlayGta6Userdata &&
      typeof root.PlayGta6Userdata.formatUserdataError === 'function'
    ) {
      try {
        const formatted = root.PlayGta6Userdata.formatUserdataError(err);
        if (
          typeof formatted === 'string' &&
          formatted.length > 0 &&
          formatted !== '[object Object]' &&
          formatted !== '[object Event]'
        ) {
          return formatted;
        }
      } catch {
        // Fall through to local formatting.
      }
    }
    if (typeof err === 'string') {
      const trimmed = err.trim();
      return trimmed.length > 0 ? trimmed : 'unknown error';
    }
    if (err === null || err === undefined) {
      return 'unknown error';
    }
    if (typeof err !== 'object') {
      return String(err);
    }
    if (
      depth < 2 &&
      err.target &&
      typeof err.target === 'object' &&
      err.target.error &&
      err.target.error !== err
    ) {
      return formatUserdataError(err.target.error, depth + 1);
    }

    const name = typeof err.name === 'string' ? err.name.trim() : '';
    const message = typeof err.message === 'string' ? err.message.trim() : '';
    const code =
      (typeof err.code === 'string' || typeof err.code === 'number') && String(err.code).trim()
        ? String(err.code).trim()
        : '';
    const errno = typeof err.errno === 'number' && Number.isFinite(err.errno) ? err.errno : null;
    const eventType = typeof err.type === 'string' ? err.type.trim() : '';

    const details = [];
    if (code) details.push(`code=${code}`);
    if (errno !== null) details.push(`errno=${errno}`);

    if (message) {
      const prefix = name && !message.startsWith(name) ? `${name}: ${message}` : message;
      if (details.length > 0) {
        const missing = details.filter((item) => !prefix.includes(item));
        if (missing.length > 0) {
          return `${prefix} (${missing.join(', ')})`;
        }
      }
      return prefix;
    }
    if (name) {
      return details.length > 0 ? `${name} (${details.join(', ')})` : name;
    }
    if (code && errno !== null) {
      return `${code} (errno=${errno})`;
    }
    if (code) {
      return code;
    }
    if (errno !== null) {
      return `errno=${errno}`;
    }
    if (eventType) {
      return `Event(type=${eventType})`;
    }
    try {
      const str = String(err);
      if (str && str !== '[object Object]' && str !== '[object Event]') {
        return str;
      }
    } catch {
      // Fall through to safe JSON serialization.
    }
    try {
      const json = JSON.stringify(err);
      if (json && json.length > 0) {
        return json.length > 200 ? `${json.slice(0, 200)}...` : json;
      }
    } catch {
      // Ignore circular/unserializable objects.
    }
    return 'unknown error object';
  }

  // Host ABI imports (host_log, host_wgpu_submit, host_httpfs_*, userdata)
  // ---------------------------------------------------------------------------
  // Builds Wasm64/Wasm32 `env` host import functions matching docs/wasm_abi.md and runtime/os/os_shim.cpp.
  function createHostImports(options = {}) {
    let currentMemory = options.memory || null;
    const getMemory = typeof options.getMemory === 'function' ? options.getMemory : null;
    const logFn = typeof options.log === 'function' ? options.log : (msg) => report(`[wasm] ${msg}`);
    const wgpuSubmitFn = typeof options.wgpuSubmit === 'function' ? options.wgpuSubmit : null;
    const onFirstPresent =
      typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
    const reportFn = typeof options.report === 'function' ? options.report : report;
    const emitFirstPresentLog = options.emitFirstPresentLog === true;
    let currentHttpfsClient = options.httpfsClient || null;
    const getHttpfsClient =
      typeof options.getHttpfsClient === 'function' ? options.getHttpfsClient : null;
    const store = options.userdataStore || null;
    const cmdBufferPool =
      options.cmdBufferPool && typeof options.cmdBufferPool.acquire === 'function'
        ? options.cmdBufferPool
        : null;
    const fallbackChunkPool =
      options.fallbackChunkPool && typeof options.fallbackChunkPool.acquire === 'function'
        ? options.fallbackChunkPool
        : createBoundedFallbackChunkPool();
    function normalizeGpuRingInput(ringOrSab, lockSab) {
      if (!ringOrSab) return null;
      if (isSharedArrayBuffer(ringOrSab)) {
        return createSabGpuRingProducer(ringOrSab, lockSab || null);
      }
      if (
        typeof ringOrSab === 'object' &&
        (typeof ringOrSab.writeBytes === 'function' || typeof ringOrSab.tryWrite === 'function')
      ) {
        return ringOrSab;
      }
      return null;
    }
    let activeGpuRing = normalizeGpuRingInput(options.gpuRing, options.gpuRingLockSab);
    let activeGpuRingLockI32 =
      isSharedArrayBuffer(options.gpuRingLockSab) && options.gpuRingLockSab.byteLength >= 4
        ? new Int32Array(options.gpuRingLockSab, 0, 1)
        : null;
    const onSabRingDrainNeeded =
      typeof options.onSabRingDrainNeeded === 'function' ? options.onSabRingDrainNeeded : null;
    const sabRingWaitStepMs =
      typeof options.sabRingWaitStepMs === 'number' &&
      Number.isFinite(options.sabRingWaitStepMs) &&
      options.sabRingWaitStepMs >= 1
        ? Math.min(100, Math.floor(options.sabRingWaitStepMs))
        : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
    const sabRingWaitDeadlineMs =
      typeof options.sabRingWaitDeadlineMs === 'number' &&
      Number.isFinite(options.sabRingWaitDeadlineMs) &&
      options.sabRingWaitDeadlineMs >= 0
        ? Math.min(30000, Math.floor(options.sabRingWaitDeadlineMs))
        : WGPU_CMD_SAB_RING_WAIT_DEADLINE_MS;
    const clockNowFn = typeof options.nowFn === 'function' ? options.nowFn : Date.now;
    const maxSingleSubmitBytes =
      Number.isInteger(options.maxSingleSubmitBytes) && options.maxSingleSubmitBytes > 0
        ? options.maxSingleSubmitBytes
        : 0;
    const oomChunkBytes =
      Number.isInteger(options.oomChunkBytes) && options.oomChunkBytes >= WGPU_CMD_OOM_MIN_CHUNK_BYTES
        ? options.oomChunkBytes
        : WGPU_CMD_OOM_CHUNK_BYTES;
    const throwOnUnrecoverableOom = options.throwOnUnrecoverableOom === true;
    const onWgpuSubmitOom =
      typeof options.onWgpuSubmitOom === 'function' ? options.onWgpuSubmitOom : null;
    let firstPresentEmitted = false;
    let cachedMemRaw = null;
    let cachedBuf = null;
    let cachedHeapU8 = null;
    let cachedBufIsShared = false;
    let utf8Scratch = null;
    let sabWriteBufferScratch = null;
    let oomPressureCooldown = 0;
    let oomRecoveries = 0;
    let chunkedSubmits = 0;
    let chunksEmitted = 0;
    let droppedSubmits = 0;
    let droppedBytesTotal = 0;
    let sabRingSubmits = 0;
    let sabRingChunks = 0;
    let sabRingBytes = 0;
    let sabRingBackpressureWaits = 0;
    let sabRingBackpressureTimeouts = 0;
    let sabRingLongWaits = 0;
    let sabRingShutdownFallbacks = 0;
    let sabRingUnsupportedFallbacks = 0;
    let sabRingTooLargeFallbacks = 0;
    let sabRingDrainPokesSkipped = 0;
    let fallbackPoolHits = 0;
    let oomWarningsEmitted = 0;
    let ringWaitWarningsEmitted = 0;
    let ringTooLargeWarningsEmitted = 0;
    const drainPokeMetaScratch = { hasPresent: false, bytesWritten: 0 };
    const presentInspectScratch = {
      packetCount: 0,
      hasPresent: false,
      firstPresentOffset: -1,
      truncated: false,
    };
    const submitMetaScratch = {
      cmdBuffer: null,
      byteLength: 0,
      recycleBuffer: true,
    };

    function refreshBufferCache() {
      const raw = getMemory ? getMemory() || currentMemory : currentMemory;
      if (!raw) {
        cachedMemRaw = null;
        cachedBuf = null;
        cachedHeapU8 = null;
        cachedBufIsShared = false;
        return null;
      }
      if (raw === cachedMemRaw && cachedBuf !== null) {
        const curBuf = raw.buffer !== undefined ? raw.buffer : raw;
        if (curBuf === cachedBuf && !cachedBuf.detached) {
          return cachedBuf;
        }
      }
      const buf = resolveBuffer(raw);
      if (!buf || buf.detached) {
        cachedMemRaw = null;
        cachedBuf = null;
        cachedHeapU8 = null;
        cachedBufIsShared = false;
        return null;
      }
      cachedMemRaw = raw;
      cachedBuf = buf;
      cachedHeapU8 = new Uint8Array(buf);
      cachedBufIsShared = isSharedArrayBuffer(buf);
      return buf;
    }

    function activeBuffer() {
      return refreshBufferCache();
    }

    function activeHttpfsClient() {
      return getHttpfsClient ? getHttpfsClient() || currentHttpfsClient : currentHttpfsClient;
    }

    function decodeWasmUtf8(buf, ptr, len) {
      const byteOffset = ptrToNumber(ptr, 'ptr');
      const byteLength = ptrToNumber(len, 'len');
      if (byteOffset + byteLength > buf.byteLength) {
        throw new RangeError(
          `Wasm memory read out of bounds: [${byteOffset}..${byteOffset + byteLength}) > ${buf.byteLength}`,
        );
      }
      if (byteLength === 0) {
        return '';
      }
      const heapU8 = cachedHeapU8 && cachedHeapU8.buffer === buf ? cachedHeapU8 : new Uint8Array(buf);
      // Fast zero-alloc ASCII path for short log lines and HTTPFS paths (<= 256 bytes).
      if (byteLength <= 256) {
        let isAscii = true;
        const end = byteOffset + byteLength;
        for (let i = byteOffset; i < end; i += 1) {
          if (heapU8[i] >= 0x80) {
            isAscii = false;
            break;
          }
        }
        if (isAscii) {
          let out = '';
          for (let i = byteOffset; i < end; i += 1) {
            out += String.fromCharCode(heapU8[i]);
          }
          return out;
        }
      }
      if (!utf8Decoder) {
        let out = '';
        const end = byteOffset + byteLength;
        for (let i = byteOffset; i < end; i += 1) {
          out += String.fromCharCode(heapU8[i]);
        }
        return out;
      }
      if (!cachedBufIsShared) {
        return utf8Decoder.decode(heapU8.subarray(byteOffset, byteOffset + byteLength));
      }
      // SharedArrayBuffer cannot be passed directly to TextDecoder.decode(); copy into a
      // bounded reusable non-shared scratch buffer to avoid per-call ArrayBuffer allocations.
      if (byteLength <= HOST_UTF8_SCRATCH_MAX_BYTES) {
        if (!utf8Scratch || utf8Scratch.byteLength < byteLength) {
          let nextSize = utf8Scratch ? utf8Scratch.byteLength : HOST_UTF8_SCRATCH_INITIAL_BYTES;
          while (nextSize < byteLength) {
            nextSize *= 2;
          }
          utf8Scratch = new Uint8Array(Math.min(HOST_UTF8_SCRATCH_MAX_BYTES, nextSize));
        }
        utf8Scratch.set(heapU8.subarray(byteOffset, byteOffset + byteLength), 0);
        return utf8Decoder.decode(utf8Scratch.subarray(0, byteLength));
      }
      return utf8Decoder.decode(copyMemoryBytes(buf, byteOffset, byteLength));
    }

    function host_log(ptr, len) {
      const buf = activeBuffer();
      if (!buf) return;
      logFn(decodeWasmUtf8(buf, ptr, len));
    }

    function emitFirstPresent(bytes, info) {
      if (firstPresentEmitted || !info || !info.hasPresent) {
        return;
      }
      firstPresentEmitted = true;
      const detail = {
        packetCount: info.packetCount,
        byteLength: bytes && typeof bytes.byteLength === 'number' ? bytes.byteLength : 0,
      };
      try {
        if (onFirstPresent) {
          onFirstPresent(detail);
        }
      } catch {
        // First-present hooks must never break the GPU submit path.
      }
      try {
        reportFn('[boot] FIRST_PRESENT');
      } catch {
        // Progress channel failures are non-fatal.
      }
      // Do not call host_log's logFn unless asked: existing Wasm64 tests treat `log` as host_log only.
      if (emitFirstPresentLog) {
        try {
          logFn('[boot] FIRST_PRESENT');
        } catch {
          // Boot log failures are non-fatal.
        }
      }
    }

    function isPoolEligibleSize(byteLength) {
      if (!cmdBufferPool) return false;
      return typeof cmdBufferPool.isEligibleSize === 'function'
        ? cmdBufferPool.isEligibleSize(byteLength)
        : byteLength >= WGPU_CMD_POOL_MIN_BYTES && byteLength <= WGPU_CMD_POOL_MAX_BYTES;
    }

    function readU16LE(u8, off) {
      return u8[off] | (u8[off + 1] << 8);
    }

    function readU32LE(u8, off) {
      return (u8[off] | (u8[off + 1] << 8) | (u8[off + 2] << 16) | (u8[off + 3] << 24)) >>> 0;
    }

    function writeU16LE(u8, off, v) {
      u8[off] = v & 0xff;
      u8[off + 1] = (v >>> 8) & 0xff;
    }

    function writeU32LE(u8, off, v) {
      u8[off] = v & 0xff;
      u8[off + 1] = (v >>> 8) & 0xff;
      u8[off + 2] = (v >>> 16) & 0xff;
      u8[off + 3] = (v >>> 24) & 0xff;
    }

    function canSplitPacketBatchInPlace(u8, start, len, chunkTarget) {
      const end = start + len;
      let cursor = start;
      let pktCount = 0;
      let firstOpcode = -1;
      let firstPayload = 0;
      while (cursor < end) {
        if (cursor + GPU_PACKET_HEADER_BYTES > end) return false;
        const opcode = readU16LE(u8, cursor);
        const payloadBytes = readU32LE(u8, cursor + 4);
        const next = cursor + GPU_PACKET_HEADER_BYTES + payloadBytes;
        if (next > end) return false;
        if (pktCount === 0) {
          firstOpcode = opcode;
          firstPayload = payloadBytes;
        }
        pktCount += 1;
        cursor = next;
      }
      if (pktCount >= 2) return true;
      if (
        pktCount === 1 &&
        firstOpcode === GPU_OPCODE_WRITE_BUFFER &&
        firstPayload >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES
      ) {
        const dataLen = readU32LE(u8, start + GPU_PACKET_HEADER_BYTES + 8);
        return (
          GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + dataLen <= firstPayload &&
          dataLen > chunkTarget
        );
      }
      return false;
    }

    function dispatchChunkView(targetView, targetBuf, byteLength, usePoolMeta) {
      if (!firstPresentEmitted) {
        emitFirstPresent(
          targetView,
          inspectGpuPacketBatchForPresent(targetView, presentInspectScratch),
        );
      }
      if (!wgpuSubmitFn) return;
      if (usePoolMeta) {
        submitMetaScratch.cmdBuffer = targetBuf;
        submitMetaScratch.byteLength = byteLength;
        submitMetaScratch.recycleBuffer = true;
        try {
          wgpuSubmitFn(targetView, submitMetaScratch);
        } finally {
          submitMetaScratch.cmdBuffer = null;
          submitMetaScratch.byteLength = 0;
        }
      } else {
        wgpuSubmitFn(targetView);
      }
    }

    function allocChunkBuffer(size, allowPool, poolAlreadyCleared) {
      if (size <= WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES) {
        if (fallbackChunkPool) {
          const reusedFallback = fallbackChunkPool.acquire(size);
          if (reusedFallback) {
            fallbackPoolHits += 1;
            return { buf: reusedFallback, pooled: true, cleared: poolAlreadyCleared };
          }
        }
        if (cmdBufferPool && typeof cmdBufferPool.acquireCapped === 'function') {
          const reusedCapped = cmdBufferPool.acquireCapped(size, WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES);
          if (reusedCapped) {
            fallbackPoolHits += 1;
            return { buf: reusedCapped, pooled: true, cleared: poolAlreadyCleared };
          }
        }
      }
      const eligible = allowPool && isPoolEligibleSize(size);
      if (eligible) {
        const pooled = cmdBufferPool.acquire(size);
        if (pooled) {
          return { buf: pooled, pooled: true, cleared: poolAlreadyCleared };
        }
      }
      const wantRecycle =
        eligible || (Boolean(cmdBufferPool) && size === WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES);
      try {
        return { buf: new ArrayBuffer(size), pooled: wantRecycle, cleared: poolAlreadyCleared };
      } catch (err) {
        if (!isRangeErrorLike(err)) throw err;
        if (!poolAlreadyCleared) {
          if (cmdBufferPool && typeof cmdBufferPool.clear === 'function') {
            cmdBufferPool.clear();
          }
          if (fallbackChunkPool && typeof fallbackChunkPool.clear === 'function') {
            fallbackChunkPool.clear();
          }
          try {
            return { buf: new ArrayBuffer(size), pooled: wantRecycle, cleared: true };
          } catch (retryErr) {
            if (!isRangeErrorLike(retryErr)) throw retryErr;
            return { buf: null, pooled: false, cleared: true, error: retryErr };
          }
        }
        return { buf: null, pooled: false, cleared: poolAlreadyCleared, error: err };
      }
    }

    function submitSplitWriteBufferPacket(u8, pktOffset, pktFlags, payloadBytes, initialChunkCap, allowPool, poolCleared) {
      const pOff = pktOffset + GPU_PACKET_HEADER_BYTES;
      const bufId = readU32LE(u8, pOff);
      const baseDstOffset = readU32LE(u8, pOff + 4);
      const totalDataLen = readU32LE(u8, pOff + 8);
      const reserved = readU32LE(u8, pOff + 12);
      if (GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + totalDataLen > payloadBytes) {
        return { ok: false, chunks: 0, cleared: poolCleared, error: null };
      }
      const dataBase = pOff + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
      const pktOverhead = GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
      let maxDataPerChunk = Math.max(4096, (initialChunkCap - pktOverhead) & ~3);
      let written = 0;
      let chunks = 0;
      let cleared = poolCleared;
      let lastErr = null;
      while (written < totalDataLen) {
        const remaining = totalDataLen - written;
        let subLen = remaining <= maxDataPerChunk ? remaining : maxDataPerChunk & ~3;
        if (subLen <= 0) subLen = remaining;
        const allocBytes = pktOverhead + subLen;
        const alloc = allocChunkBuffer(allocBytes, allowPool, cleared);
        cleared = alloc.cleared;
        if (!alloc.buf) {
          lastErr = alloc.error || lastErr;
          if (maxDataPerChunk > 4096) {
            maxDataPerChunk = Math.max(4096, (maxDataPerChunk >>> 1) & ~3);
            continue;
          }
          return { ok: false, chunks, cleared, error: lastErr };
        }
        const view = new Uint8Array(alloc.buf, 0, allocBytes);
        writeU16LE(view, 0, GPU_OPCODE_WRITE_BUFFER);
        writeU16LE(view, 2, pktFlags);
        writeU32LE(view, 4, GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + subLen);
        writeU32LE(view, 8, bufId);
        writeU32LE(view, 12, (baseDstOffset + written) >>> 0);
        writeU32LE(view, 16, subLen);
        writeU32LE(view, 20, reserved);
        view.set(u8.subarray(dataBase + written, dataBase + written + subLen), pktOverhead);
        dispatchChunkView(view, alloc.buf, allocBytes, alloc.pooled);
        written += subLen;
        chunks += 1;
      }
      return { ok: true, chunks, cleared, error: null };
    }

    function submitChunkedBatch(u8, start, totalLen, initialChunkCap, allowPool, poolAlreadyCleared) {
      const end = start + totalLen;
      let cursor = start;
      let chunkLimit = Math.max(WGPU_CMD_OOM_MIN_CHUNK_BYTES, initialChunkCap);
      let cleared = poolAlreadyCleared;
      let chunks = 0;
      let lastErr = null;
      while (cursor < end) {
        if (cursor + GPU_PACKET_HEADER_BYTES > end) {
          const tailLen = end - cursor;
          const tailAlloc = allocChunkBuffer(tailLen, false, cleared);
          cleared = tailAlloc.cleared;
          if (!tailAlloc.buf) {
            return { ok: false, chunks, droppedBytes: tailLen, cleared, error: tailAlloc.error || lastErr };
          }
          const view = new Uint8Array(tailAlloc.buf, 0, tailLen);
          view.set(u8.subarray(cursor, end));
          dispatchChunkView(view, tailAlloc.buf, tailLen, false);
          chunks += 1;
          cursor = end;
          break;
        }
        const opcode = readU16LE(u8, cursor);
        const pktFlags = readU16LE(u8, cursor + 2);
        const payloadBytes = readU32LE(u8, cursor + 4);
        const pktTotal = GPU_PACKET_HEADER_BYTES + payloadBytes;
        if (cursor + pktTotal > end) {
          const remLen = end - cursor;
          const remAlloc = allocChunkBuffer(remLen, false, cleared);
          cleared = remAlloc.cleared;
          if (!remAlloc.buf) {
            return { ok: false, chunks, droppedBytes: remLen, cleared, error: remAlloc.error || lastErr };
          }
          const view = new Uint8Array(remAlloc.buf, 0, remLen);
          view.set(u8.subarray(cursor, end));
          dispatchChunkView(view, remAlloc.buf, remLen, false);
          chunks += 1;
          cursor = end;
          break;
        }
        if (pktTotal > chunkLimit) {
          if (
            opcode === GPU_OPCODE_WRITE_BUFFER &&
            payloadBytes >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES
          ) {
            const splitRes = submitSplitWriteBufferPacket(
              u8,
              cursor,
              pktFlags,
              payloadBytes,
              chunkLimit,
              allowPool,
              cleared,
            );
            cleared = splitRes.cleared;
            chunks += splitRes.chunks;
            if (!splitRes.ok) {
              return { ok: false, chunks, droppedBytes: end - cursor, cleared, error: splitRes.error || lastErr };
            }
            cursor += pktTotal;
            continue;
          }
          const singleAlloc = allocChunkBuffer(pktTotal, false, cleared);
          cleared = singleAlloc.cleared;
          if (!singleAlloc.buf) {
            return { ok: false, chunks, droppedBytes: end - cursor, cleared, error: singleAlloc.error || lastErr };
          }
          const view = new Uint8Array(singleAlloc.buf, 0, pktTotal);
          view.set(u8.subarray(cursor, cursor + pktTotal));
          dispatchChunkView(view, singleAlloc.buf, pktTotal, false);
          chunks += 1;
          cursor += pktTotal;
          continue;
        }
        // Pack as many consecutive complete packets as fit within chunkLimit.
        let groupEnd = cursor + pktTotal;
        let groupPackets = 1;
        while (groupEnd + GPU_PACKET_HEADER_BYTES <= end) {
          const nextPayload = readU32LE(u8, groupEnd + 4);
          const nextTotal = GPU_PACKET_HEADER_BYTES + nextPayload;
          if (groupEnd + nextTotal > end || groupEnd - cursor + nextTotal > chunkLimit) {
            break;
          }
          groupEnd += nextTotal;
          groupPackets += 1;
        }
        const groupLen = groupEnd - cursor;
        const grpAlloc = allocChunkBuffer(groupLen, allowPool, cleared);
        cleared = grpAlloc.cleared;
        if (!grpAlloc.buf) {
          lastErr = grpAlloc.error || lastErr;
          if (groupPackets > 1 || chunkLimit > WGPU_CMD_OOM_MIN_CHUNK_BYTES) {
            chunkLimit = Math.max(
              WGPU_CMD_OOM_MIN_CHUNK_BYTES,
              Math.min(chunkLimit >>> 1, groupLen >>> 1),
            );
            if (groupPackets === 1 && groupLen <= WGPU_CMD_OOM_MIN_CHUNK_BYTES) {
              return { ok: false, chunks, droppedBytes: end - cursor, cleared, error: lastErr };
            }
            continue;
          }
          if (
            opcode === GPU_OPCODE_WRITE_BUFFER &&
            payloadBytes > 4096 + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES
          ) {
            const splitRes = submitSplitWriteBufferPacket(
              u8,
              cursor,
              pktFlags,
              payloadBytes,
              4096 + GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES,
              false,
              cleared,
            );
            cleared = splitRes.cleared;
            chunks += splitRes.chunks;
            if (splitRes.ok) {
              cursor += pktTotal;
              continue;
            }
            lastErr = splitRes.error || lastErr;
          }
          return { ok: false, chunks, droppedBytes: end - cursor, cleared, error: lastErr };
        }
        const view = new Uint8Array(grpAlloc.buf, 0, groupLen);
        view.set(u8.subarray(cursor, groupEnd));
        dispatchChunkView(view, grpAlloc.buf, groupLen, grpAlloc.pooled);
        chunks += 1;
        cursor = groupEnd;
      }
      return { ok: true, chunks, droppedBytes: 0, cleared, error: null };
    }

    function notifyWgpuSubmitOom(detail) {
      if (onWgpuSubmitOom) {
        try {
          onWgpuSubmitOom(detail);
        } catch {
          // OOM telemetry callbacks must never crash host_wgpu_submit.
        }
      }
      if (oomWarningsEmitted < 8) {
        oomWarningsEmitted += 1;
        const reasonSuffix = detail && detail.reason ? ` reason=${detail.reason}` : '';
        try {
          reportFn(
            `[wgpu-submit-oom] ${detail.recovered ? 'recovered' : 'dropped'} bytes=${detail.byteLength} chunks=${detail.chunks} droppedBytes=${detail.droppedBytes} wasmMemBytes=${detail.wasmMemBytes}${reasonSuffix}`,
          );
        } catch {
          // Non-fatal report failure.
        }
      }
    }

    // Rare-event log (first 8): a submit that waited past WGPU_CMD_SAB_RING_LONG_WAIT_MS for ring space,
    // or one whose rest went by postMessage after a time-out (out of ring order).
    function noteRingWait(waitedMs, timedOutBytes) {
      if (timedOutBytes === 0) sabRingLongWaits += 1;
      if (ringWaitWarningsEmitted >= 8) return;
      ringWaitWarningsEmitted += 1;
      try {
        logFn(
          timedOutBytes > 0
            ? `[wgpu-submit] SAB ring backpressure time-out after ${waitedMs} ms: ${timedOutBytes} bytes go by postMessage, out of ring order (#2419)`
            : `[wgpu-submit] SAB ring backpressure wait ${waitedMs} ms (long wait ${sabRingLongWaits}), batch kept on the ring`,
        );
      } catch {
        // Non-fatal log failure.
      }
    }

    // Rare-event log (first 8): indivisible packet > SAB ring capacity fell back to postMessage.
    function noteRingTooLarge(opcode, packetBytes, remainingBytes, ringCap) {
      sabRingTooLargeFallbacks += 1;
      if (ringTooLargeWarningsEmitted >= 8) return;
      ringTooLargeWarningsEmitted += 1;
      try {
        logFn(`[wgpu-submit] SAB ring packet too-large (opcode=${opcode} packetBytes=${packetBytes} ringCap=${ringCap}): ${remainingBytes} bytes go by postMessage, out of ring order (#2419)`);
      } catch {
        // Non-fatal log failure.
      }
    }

    function isRingShutdown(ring) {
      if (!ring) return true;
      if (ring._destroyed === true) return true;
      try {
        if (ring.isShutdown === true) return true;
        if (ring.headerU32 && typeof Atomics !== 'undefined' && typeof Atomics.load === 'function') {
          return (Atomics.load(ring.headerU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0;
        }
      } catch {
        return true;
      }
      return false;
    }

    function isRingWakerArmed(ring) {
      const hdr = ring && (ring.headerI32 || ring.headerU32);
      if (!hdr || hdr.length <= GPU_RING_HDR_WAKER_FLAGS || typeof Atomics === 'undefined') return false;
      try {
        return (Atomics.load(hdr, GPU_RING_HDR_WAKER_FLAGS) & GPU_RING_WAKER_FLAG_ARMED) !== 0;
      } catch {
        return false;
      }
    }

    function notifyArmedRingWaker(ring) {
      const hdr = ring && ring.headerI32;
      if (!hdr || hdr.length <= GPU_RING_HDR_NOTIFY_SEQ || typeof Atomics === 'undefined') return;
      try {
        Atomics.add(hdr, GPU_RING_HDR_NOTIFY_SEQ, 1);
        Atomics.notify(hdr, GPU_RING_HDR_NOTIFY_SEQ, 1);
      } catch {}
    }

    function pokeSabRingDrain(hasPresent, bytesWritten, forceWake = false) {
      if (!onSabRingDrainNeeded) return;
      if (!forceWake && isRingWakerArmed(activeGpuRing)) {
        sabRingDrainPokesSkipped += 1;
        return;
      }
      drainPokeMetaScratch.hasPresent = hasPresent === true;
      drainPokeMetaScratch.bytesWritten = bytesWritten;
      try {
        onSabRingDrainNeeded(drainPokeMetaScratch);
      } catch {
        // Drain notifications must never crash host_wgpu_submit.
      }
    }

    function acquireActiveRingLock(ring, deadlineMs) {
      if (typeof ring.acquireLock === 'function') {
        return ring.acquireLock(deadlineMs, sabRingWaitStepMs, clockNowFn);
      }
      const lockI32 = activeGpuRingLockI32;
      if (!lockI32) return 'ok';
      if (Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
      while (clockNowFn() < deadlineMs) {
        if (isRingShutdown(ring)) return 'shutdown';
        if (Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
        if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') {
          return 'unsupported';
        }
        const rem = deadlineMs - clockNowFn();
        if (rem <= 0) break;
        try {
          Atomics.wait(lockI32, 0, 1, Math.min(sabRingWaitStepMs, rem));
        } catch {
          return 'unsupported';
        }
      }
      if (isRingShutdown(ring)) return 'shutdown';
      return Atomics.compareExchange(lockI32, 0, 0, 1) === 0 ? 'ok' : 'timed-out';
    }

    function releaseActiveRingLock(ring) {
      if (typeof ring.releaseLock === 'function') {
        ring.releaseLock();
        return;
      }
      const lockI32 = activeGpuRingLockI32;
      if (!lockI32) return;
      Atomics.store(lockI32, 0, 0);
      Atomics.notify(lockI32, 0, 1);
    }

    function waitForGpuRingSpace(ring, requiredBytes, deadlineMs, pendingBytesWritten) {
      if (isRingShutdown(ring)) return 'shutdown';
      const ringCap =
        typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0;
      if (ringCap > 0 && requiredBytes > ringCap) return 'too-large';
      const hasFreeBytes = typeof ring.freeBytes === 'function';
      if (hasFreeBytes && ring.freeBytes() >= requiredBytes) {
        return 'ok';
      }
      if (sabRingWaitDeadlineMs <= 0) {
        sabRingBackpressureTimeouts += 1;
        return 'timed-out';
      }
      const hasWaitForSpace = typeof ring.waitForSpace === 'function';
      const hdrI32 = !hasWaitForSpace && ring.headerI32 ? ring.headerI32 : null;
      if (!hasWaitForSpace && (!hdrI32 || typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function')) {
        return 'unsupported';
      }
      // Wake consumer before sleeping so it drains the queued bytes right away.
      pokeSabRingDrain(false, pendingBytesWritten);
      while (clockNowFn() < deadlineMs) {
        if (isRingShutdown(ring)) return 'shutdown';
        if (hasFreeBytes && ring.freeBytes() >= requiredBytes) {
          return 'ok';
        }
        const remMs = deadlineMs - clockNowFn();
        if (remMs <= 0) break;
        const step = Math.min(sabRingWaitStepMs, Math.max(1, remMs));
        let waitRes;
        if (hasWaitForSpace) {
          try {
            waitRes = ring.waitForSpace(requiredBytes, step);
          } catch {
            waitRes = 'unsupported';
          }
        } else {
          const readPos = Atomics.load(hdrI32, GPU_RING_HDR_READ_POS);
          if (isRingShutdown(ring)) return 'shutdown';
          if (hasFreeBytes && ring.freeBytes() >= requiredBytes) return 'ok';
          try {
            waitRes = Atomics.wait(hdrI32, GPU_RING_HDR_READ_POS, readPos, step);
          } catch {
            waitRes = 'unsupported';
          }
        }
        if (waitRes === 'shutdown' || isRingShutdown(ring)) {
          return 'shutdown';
        }
        if (waitRes === 'unsupported') {
          return 'unsupported';
        }
        sabRingBackpressureWaits += 1;
        if (hasFreeBytes) {
          if (ring.freeBytes() >= requiredBytes) {
            return 'ok';
          }
          if (waitRes === 'timed-out') {
            if (isRingWakerArmed(ring)) notifyArmedRingWaker(ring);
            pokeSabRingDrain(false, pendingBytesWritten);
          }
        } else if (waitRes === 'ok' || waitRes === 'not-equal') {
          return 'ok';
        } else if (waitRes === 'timed-out') {
          if (isRingWakerArmed(ring)) notifyArmedRingWaker(ring);
          pokeSabRingDrain(false, pendingBytesWritten);
        }
      }
      if (isRingShutdown(ring)) return 'shutdown';
      if (hasFreeBytes && ring.freeBytes() >= requiredBytes) {
        return 'ok';
      }
      sabRingBackpressureTimeouts += 1;
      return 'timed-out';
    }

    function writeSliceToGpuRingWithBackpressure(ring, slice, pendingBytesWritten) {
      const len = slice.byteLength;
      if (len === 0) return 'ok';
      const ringCap =
        typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0;
      if (ringCap > 0 && len > ringCap) return 'too-large';
      const hasFreeBytes = typeof ring.freeBytes === 'function';
      const deadlineMs = clockNowFn() + sabRingWaitDeadlineMs;
      while (true) {
        if (isRingShutdown(ring)) return 'shutdown';
        if (hasFreeBytes && ring.freeBytes() < len) {
          const waitStatus = waitForGpuRingSpace(ring, len, deadlineMs, pendingBytesWritten);
          if (waitStatus !== 'ok') return waitStatus;
        }
        let ok = false;
        try {
          const res =
            typeof ring.writeBytes === 'function' ? ring.writeBytes(slice) : ring.tryWrite(slice);
          ok = res === true || (typeof res === 'number' && res === len);
        } catch {
          return 'shutdown';
        }
        if (ok) {
          sabRingChunks += 1;
          sabRingBytes += len;
          if (!firstPresentEmitted) {
            emitFirstPresent(
              slice,
              inspectGpuPacketBatchForPresent(slice, presentInspectScratch),
            );
          }
          return 'ok';
        }
        if (isRingShutdown(ring)) return 'shutdown';
        const waitStatus = waitForGpuRingSpace(ring, len, deadlineMs, pendingBytesWritten);
        if (waitStatus !== 'ok') return waitStatus;
      }
    }

    function writeSplitWriteBufferToGpuRing(ring, u8, pktOffset, pktFlags, payloadBytes, ringCap, pendingBytesWritten) {
      const pOff = pktOffset + GPU_PACKET_HEADER_BYTES;
      const bufId = readU32LE(u8, pOff);
      const baseDstOffset = readU32LE(u8, pOff + 4);
      const totalDataLen = readU32LE(u8, pOff + 8);
      const reserved = readU32LE(u8, pOff + 12);
      if (GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + totalDataLen > payloadBytes) {
        return { status: 'too-large', written: 0 };
      }
      const pktOverhead = GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
      const maxSubPacketBytes = Math.min(ringCap, WGPU_CMD_SAB_RING_MIN_CHUNK_BYTES);
      if (maxSubPacketBytes <= pktOverhead + 4) {
        return { status: 'too-large', written: 0 };
      }
      if (!sabWriteBufferScratch || sabWriteBufferScratch.byteLength < maxSubPacketBytes) {
        let allocSize = maxSubPacketBytes;
        while (allocSize >= pktOverhead + 4096) {
          try {
            sabWriteBufferScratch = new Uint8Array(allocSize);
            break;
          } catch (err) {
            if (!isRangeErrorLike(err)) throw err;
            allocSize = pktOverhead + (((allocSize - pktOverhead) >>> 1) & ~3);
          }
        }
        if (!sabWriteBufferScratch || sabWriteBufferScratch.byteLength < pktOverhead + 4) {
          return { status: 'too-large', written: 0 };
        }
      }
      const scratch = sabWriteBufferScratch;
      const maxData = (Math.min(scratch.byteLength, maxSubPacketBytes) - pktOverhead) & ~3;
      const dataBase = pOff + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
      let written = 0;
      while (written < totalDataLen) {
        const rem = totalDataLen - written;
        const subLen = rem <= maxData ? rem : maxData;
        const pktLen = pktOverhead + subLen;
        writeU16LE(scratch, 0, GPU_OPCODE_WRITE_BUFFER);
        writeU16LE(scratch, 2, pktFlags);
        writeU32LE(scratch, 4, GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + subLen);
        writeU32LE(scratch, 8, bufId);
        writeU32LE(scratch, 12, (baseDstOffset + written) >>> 0);
        writeU32LE(scratch, 16, subLen);
        writeU32LE(scratch, 20, reserved);
        scratch.set(u8.subarray(dataBase + written, dataBase + written + subLen), pktOverhead);
        const st = writeSliceToGpuRingWithBackpressure(
          ring,
          scratch.subarray(0, pktLen),
          pendingBytesWritten + written,
        );
        if (st !== 'ok') {
          return { status: st, written };
        }
        written += subLen;
        pokeSabRingDrain(false, pendingBytesWritten + written);
      }
      return { status: 'ok', written };
    }

    function submitViaGpuRing(ring, heapU8, start, totalLen) {
      if (isRingShutdown(ring)) {
        sabRingShutdownFallbacks += 1;
        return { status: 'shutdown', consumedBytes: 0 };
      }
      const lockStatus = acquireActiveRingLock(ring, clockNowFn() + sabRingWaitDeadlineMs);
      if (lockStatus !== 'ok') {
        if (lockStatus === 'shutdown') sabRingShutdownFallbacks += 1;
        else if (lockStatus === 'unsupported') sabRingUnsupportedFallbacks += 1;
        else if (lockStatus === 'timed-out') sabRingBackpressureTimeouts += 1;
        return { status: lockStatus, consumedBytes: 0 };
      }
      let consumed = 0;
      let sawPresent = false;
      try {
        const ringCap =
          typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0;
        const end = start + totalLen;
        const canFitSingle = ringCap === 0 || totalLen <= ringCap;
        const hasImmediateSpace =
          canFitSingle &&
          (typeof ring.freeBytes !== 'function' || ring.freeBytes() >= totalLen);
        const targetChunkCap =
          ringCap > 16 ? Math.max(16, ringCap >>> 1) : ringCap > 0 ? ringCap : totalLen;

        // Fast single-shot path when the whole batch fits immediately (0 extra packet scans).
        if (hasImmediateSpace || (canFitSingle && totalLen <= targetChunkCap)) {
          const slice = heapU8.subarray(start, end);
          const hadFirstPresentBefore = firstPresentEmitted;
          const st = writeSliceToGpuRingWithBackpressure(ring, slice, 0);
          if (st === 'ok') {
            consumed = totalLen;
            if (!hadFirstPresentBefore && firstPresentEmitted) {
              sawPresent = true;
            }
            sabRingSubmits += 1;
            pokeSabRingDrain(sawPresent, consumed, sawPresent);
            return { status: 'ok', consumedBytes: consumed };
          }
          if (st === 'shutdown') sabRingShutdownFallbacks += 1;
          else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1;
          return { status: st, consumedBytes: 0 };
        }

        // Packet-boundary streaming path for large bursts (> ringCap/2 or > ringCap):
        // Streams complete packets directly from Wasm SAB views (0 JS heap allocations)
        // with Atomics.wait backpressure while wgpu_worker drains concurrently.
        let cursor = start;
        while (cursor < end) {
          if (cursor + GPU_PACKET_HEADER_BYTES > end) {
            const remLen = end - cursor;
            if (ringCap > 0 && remLen > ringCap) {
              return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: -1, oversizePacketBytes: remLen };
            }
            const st = writeSliceToGpuRingWithBackpressure(
              ring,
              heapU8.subarray(cursor, end),
              consumed,
            );
            if (st !== 'ok') {
              if (st === 'shutdown') sabRingShutdownFallbacks += 1;
              else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1;
              return { status: st, consumedBytes: consumed };
            }
            consumed += remLen;
            cursor = end;
            break;
          }
          const opcode = readU16LE(heapU8, cursor);
          const pktFlags = readU16LE(heapU8, cursor + 2);
          const payloadBytes = readU32LE(heapU8, cursor + 4);
          const pktTotal = GPU_PACKET_HEADER_BYTES + payloadBytes;
          if (cursor + pktTotal > end) {
            const remLen = end - cursor;
            if (ringCap > 0 && remLen > ringCap) {
              return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: opcode, oversizePacketBytes: remLen };
            }
            const st = writeSliceToGpuRingWithBackpressure(
              ring,
              heapU8.subarray(cursor, end),
              consumed,
            );
            if (st !== 'ok') {
              if (st === 'shutdown') sabRingShutdownFallbacks += 1;
              else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1;
              return { status: st, consumedBytes: consumed };
            }
            consumed += remLen;
            cursor = end;
            break;
          }
          if (ringCap > 0 && pktTotal > ringCap) {
            if (
              opcode === GPU_OPCODE_WRITE_BUFFER &&
              payloadBytes >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES
            ) {
              const splitRes = writeSplitWriteBufferToGpuRing(
                ring,
                heapU8,
                cursor,
                pktFlags,
                payloadBytes,
                ringCap,
                consumed,
              );
              if (splitRes.status !== 'ok') {
                if (splitRes.status === 'shutdown') sabRingShutdownFallbacks += 1;
                else if (splitRes.status === 'unsupported') sabRingUnsupportedFallbacks += 1;
                // Only advance consumed if the whole WriteBuffer packet finished;
                // if partial WriteBuffer sub-packets were already written, stop safely without duplicating them.
                return { status: splitRes.status, consumedBytes: consumed, partialWriteBuffer: splitRes.written > 0, oversizeOpcode: opcode, oversizePacketBytes: pktTotal };
              }
              consumed += pktTotal;
              cursor += pktTotal;
              continue;
            }
            // Indivisible non-WriteBuffer packet strictly larger than ring capacity:
            // hand remaining bytes cleanly to the postMessage fallback.
            return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: opcode, oversizePacketBytes: pktTotal };
          }
          let groupEnd = cursor + pktTotal;
          let groupHasPresent = opcode === GPU_OPCODE_PRESENT;
          while (groupEnd + GPU_PACKET_HEADER_BYTES <= end) {
            const nextOp = readU16LE(heapU8, groupEnd);
            const nextTotal = GPU_PACKET_HEADER_BYTES + readU32LE(heapU8, groupEnd + 4);
            if (groupEnd + nextTotal > end || groupEnd - cursor + nextTotal > targetChunkCap) {
              break;
            }
            if (nextOp === GPU_OPCODE_PRESENT) groupHasPresent = true;
            groupEnd += nextTotal;
          }
          const groupLen = groupEnd - cursor;
          const hadFirstPresentBefore = firstPresentEmitted;
          const st = writeSliceToGpuRingWithBackpressure(
            ring,
            heapU8.subarray(cursor, groupEnd),
            consumed,
          );
          if (st !== 'ok') {
            if (st === 'shutdown') sabRingShutdownFallbacks += 1;
            else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1;
            return { status: st, consumedBytes: consumed };
          }
          consumed += groupLen;
          cursor = groupEnd;
          const isFirstPresent = !hadFirstPresentBefore && firstPresentEmitted;
          if (groupHasPresent || isFirstPresent) {
            sawPresent = true;
          }
          pokeSabRingDrain(groupHasPresent || isFirstPresent, consumed, isFirstPresent);
        }
        sabRingSubmits += 1;
        pokeSabRingDrain(sawPresent, consumed, false);
        return { status: 'ok', consumedBytes: consumed };
      } finally {
        if (consumed > 0 && consumed < totalLen) {
          pokeSabRingDrain(sawPresent, consumed);
        }
        releaseActiveRingLock(ring);
      }
    }

    function host_wgpu_submit(ptr, len) {
      const buf = activeBuffer();
      if (!buf) return;
      const byteOffset = ptrToNumber(ptr, 'ptr');
      const byteLength = ptrToNumber(len, 'len');
      if (byteOffset + byteLength > buf.byteLength) {
        throw new RangeError(
          `Wasm memory read out of bounds: [${byteOffset}..${byteOffset + byteLength}) > ${buf.byteLength}`,
        );
      }
      if (byteLength === 0) {
        if (wgpuSubmitFn) {
          wgpuSubmitFn(new Uint8Array(0));
        }
        return;
      }
      const heapU8 = cachedHeapU8 && cachedHeapU8.buffer === buf ? cachedHeapU8 : new Uint8Array(buf);
      let submitOffset = byteOffset;
      let submitLength = byteLength;
      let sabFallbackReason = 'no-sab-ring';

      // Tier 0: SAB-first zero-alloc GpuRing fast path with Atomics.wait backpressure
      // and packet-boundary streaming (0 JS heap allocations, never spills to OOM copies).
      if (activeGpuRing) {
        const ringStartMs = clockNowFn();
        const ringRes = submitViaGpuRing(activeGpuRing, heapU8, submitOffset, submitLength);
        const ringWaitMs = clockNowFn() - ringStartMs;
        if (ringRes.status === 'ok') {
          if (ringWaitMs >= WGPU_CMD_SAB_RING_LONG_WAIT_MS) noteRingWait(ringWaitMs, 0);
          return;
        }
        if (ringRes.status === 'timed-out') {
          noteRingWait(ringWaitMs, Math.max(1, submitLength - ringRes.consumedBytes));
        } else if (ringRes.status === 'too-large') {
          const remBytes = Math.max(1, submitLength - ringRes.consumedBytes);
          const op = ringRes.oversizeOpcode !== undefined ? ringRes.oversizeOpcode : remBytes >= GPU_PACKET_HEADER_BYTES ? readU16LE(heapU8, submitOffset + ringRes.consumedBytes) : -1;
          noteRingTooLarge(op, ringRes.oversizePacketBytes !== undefined ? ringRes.oversizePacketBytes : remBytes, remBytes, activeGpuRing.capacityBytes > 0 ? activeGpuRing.capacityBytes : 0);
        }
        if (ringRes.status !== 'shutdown' && ringRes.consumedBytes === 0 && typeof activeGpuRing.availableBytes === 'function') {
          try { if (activeGpuRing.availableBytes() > 0) pokeSabRingDrain(false, 0, true); } catch {}
        }
        sabFallbackReason = `sab-${ringRes.status}`;
        if (ringRes.consumedBytes > 0) {
          submitOffset += ringRes.consumedBytes;
          submitLength -= ringRes.consumedBytes;
          if (submitLength <= 0) {
            return;
          }
        }
        if (ringRes.partialWriteBuffer === true) {
          droppedSubmits += 1;
          droppedBytesTotal += submitLength;
          notifyWgpuSubmitOom({
            recovered: false,
            byteLength,
            chunks: 0,
            droppedBytes: submitLength,
            wasmMemBytes: buf.byteLength,
            reason: sabFallbackReason,
          });
          return;
        }
        if (!wgpuSubmitFn) {
          if (ringRes.status !== 'shutdown') {
            droppedSubmits += 1;
            droppedBytesTotal += submitLength;
            notifyWgpuSubmitOom({
              recovered: false,
              byteLength,
              chunks: 0,
              droppedBytes: submitLength,
              wasmMemBytes: buf.byteLength,
              reason: sabFallbackReason,
            });
          }
          return;
        }
      }

      // Proactive chunking for large splittable batches (> maxSingleSubmitBytes) or active OOM cooldown.
      const proactiveCap =
        oomPressureCooldown > 0
          ? oomChunkBytes
          : maxSingleSubmitBytes > 0
            ? maxSingleSubmitBytes
            : 0;
      if (
        wgpuSubmitFn &&
        proactiveCap > 0 &&
        submitLength > proactiveCap &&
        canSplitPacketBatchInPlace(heapU8, submitOffset, submitLength, oomChunkBytes)
      ) {
        const allowPoolForChunks = oomPressureCooldown === 0;
        if (oomPressureCooldown > 0) {
          oomPressureCooldown -= 1;
        }
        const splitRes = submitChunkedBatch(
          heapU8,
          submitOffset,
          submitLength,
          oomChunkBytes,
          allowPoolForChunks,
          false,
        );
        if (splitRes.ok) {
          chunkedSubmits += 1;
          chunksEmitted += splitRes.chunks;
          return;
        }
        oomPressureCooldown = WGPU_CMD_OOM_PRESSURE_COOLDOWN_SUBMITS;
        droppedSubmits += 1;
        droppedBytesTotal += splitRes.droppedBytes;
        notifyWgpuSubmitOom({
          recovered: false,
          byteLength,
          chunks: splitRes.chunks,
          droppedBytes: splitRes.droppedBytes,
          wasmMemBytes: buf.byteLength,
          reason: sabFallbackReason,
        });
        if (throwOnUnrecoverableOom && splitRes.error) {
          rethrowArrayBufferOom(splitRes.error, 'host_wgpu_submit', submitLength, buf.byteLength);
        }
        return;
      }

      // Tier 1: Bounded warm pool + single-buffer copy fast path (postMessage fallback only).
      const isPoolEligible = isPoolEligibleSize(submitLength);
      let targetBuf = isPoolEligible ? cmdBufferPool.acquire(submitLength) : null;
      let oomErr = null;
      let poolCleared = false;
      if (!targetBuf) {
        try {
          targetBuf = isPoolEligible
            ? new ArrayBuffer(submitLength)
            : copyMemoryBytes(buf, submitOffset, submitLength).buffer;
        } catch (err) {
          if (!isRangeErrorLike(err) || /^Wasm memory read out of bounds/i.test(err.message || '')) {
            throw err;
          }
          if (cmdBufferPool && typeof cmdBufferPool.clear === 'function') {
            cmdBufferPool.clear();
            poolCleared = true;
            try {
              targetBuf = isPoolEligible
                ? new ArrayBuffer(submitLength)
                : copyMemoryBytes(buf, submitOffset, submitLength).buffer;
            } catch (retryErr) {
              if (!isRangeErrorLike(retryErr)) throw retryErr;
              oomErr = retryErr;
            }
          } else {
            oomErr = err;
          }
        }
      }

      if (targetBuf) {
        const targetView = new Uint8Array(targetBuf, 0, submitLength);
        if (isPoolEligible) {
          targetView.set(heapU8.subarray(submitOffset, submitOffset + submitLength));
        }
        dispatchChunkView(targetView, targetBuf, submitLength, isPoolEligible);
        return;
      }

      // Tier 2: Single-buffer allocation failed with RangeError even after pool clear.
      // Preserve explicit rethrow contract when no submit sink exists or caller opted into fatal OOM.
      if (!wgpuSubmitFn) {
        rethrowArrayBufferOom(oomErr, 'host_wgpu_submit', submitLength, buf.byteLength);
      }

      oomPressureCooldown = WGPU_CMD_OOM_PRESSURE_COOLDOWN_SUBMITS;
      const chunkTarget = Math.min(oomChunkBytes, Math.max(WGPU_CMD_OOM_MIN_CHUNK_BYTES, submitLength >>> 1));
      const chunkRes = submitChunkedBatch(heapU8, submitOffset, submitLength, chunkTarget, false, poolCleared);
      if (chunkRes.ok) {
        oomRecoveries += 1;
        chunkedSubmits += 1;
        chunksEmitted += chunkRes.chunks;
        notifyWgpuSubmitOom({
          recovered: true,
          byteLength,
          chunks: chunkRes.chunks,
          droppedBytes: 0,
          wasmMemBytes: buf.byteLength,
          reason: sabFallbackReason,
        });
        return;
      }

      droppedSubmits += 1;
      droppedBytesTotal += chunkRes.droppedBytes;
      notifyWgpuSubmitOom({
        recovered: false,
        byteLength,
        chunks: chunkRes.chunks,
        droppedBytes: chunkRes.droppedBytes,
        wasmMemBytes: buf.byteLength,
        reason: sabFallbackReason,
      });
      if (throwOnUnrecoverableOom) {
        rethrowArrayBufferOom(chunkRes.error || oomErr, 'host_wgpu_submit', submitLength, buf.byteLength);
      }
    }

    function host_httpfs_open(ptr, len) {
      const fsClient = activeHttpfsClient();
      if (!fsClient || typeof fsClient.open !== 'function') {
        return -1;
      }
      const buf = activeBuffer();
      if (!buf) return -1;
      try {
        const relPath = decodeWasmUtf8(buf, ptr, len);
        const handle = fsClient.open(relPath);
        return Number.isInteger(handle) ? handle | 0 : -1;
      } catch {
        return -1;
      }
    }

    function host_httpfs_read(handle, offset, dstPtr, len) {
      const fsClient = activeHttpfsClient();
      if (!fsClient || typeof fsClient.read !== 'function') {
        return -1n;
      }
      const buf = activeBuffer();
      if (!buf) return -1n;
      try {
        const h = Number(handle) | 0;
        if (h < 0) return -1n;
        const dstOffset = ptrToNumber(dstPtr, 'dstPtr');
        const byteLength = ptrToNumber(len, 'len');
        if (dstOffset + byteLength > buf.byteLength) {
          return -1n;
        }
        if (byteLength === 0) {
          return 0n;
        }
        const heapU8 = cachedHeapU8 && cachedHeapU8.buffer === buf ? cachedHeapU8 : new Uint8Array(buf);
        const dstView = heapU8.subarray(dstOffset, dstOffset + byteLength);
        const n = fsClient.read(h, offset, dstView, byteLength);
        if (typeof n === 'bigint') {
          return n;
        }
        return Number.isFinite(n) ? BigInt(Math.trunc(n)) : -1n;
      } catch {
        return -1n;
      }
    }

    function host_httpfs_close(handle) {
      const fsClient = activeHttpfsClient();
      if (!fsClient || typeof fsClient.close !== 'function') {
        return;
      }
      try {
        fsClient.close(Number(handle) | 0);
      } catch {
        // Close errors are non-fatal for void ABI.
      }
    }

    // Batch read (DirectStorage worker): `count` 40-byte items { i32 handle, i32 pad, u64 offset,
    // u64 dst, u64 len, i64 result } at itemsPtr; each item's result is written back. The client's
    // readv() keeps several range requests in flight on this one thread. Returns -1 when the batch
    // cannot run here (the runtime then reads the items one by one).
    function host_httpfs_readv(itemsPtr, count) {
      const fsClient = activeHttpfsClient();
      if (!fsClient || typeof fsClient.readv !== 'function') {
        return -1;
      }
      const buf = activeBuffer();
      if (!buf) return -1;
      try {
        const base = ptrToNumber(itemsPtr, 'itemsPtr');
        const n = ptrToNumber(count, 'count');
        if (n === 0) return 0;
        if (n > 64 || base + n * 40 > buf.byteLength) return -1;
        const view = new DataView(buf);
        const items = new Array(n);
        for (let i = 0; i < n; i += 1) {
          const p = base + i * 40;
          const dstOffset = Number(view.getBigUint64(p + 16, true));
          const len = Number(view.getBigUint64(p + 24, true));
          if (dstOffset + len > buf.byteLength) return -1;
          items[i] = {
            handle: view.getInt32(p, true),
            offset: Number(view.getBigUint64(p + 8, true)),
            dst: new Uint8Array(buf, dstOffset, len),
            len,
            result: -1,
          };
        }
        fsClient.readv(items);
        for (let i = 0; i < n; i += 1) {
          const r = items[i].result;
          view.setBigInt64(base + i * 40 + 32, Number.isFinite(r) ? BigInt(Math.trunc(r)) : -1n, true);
        }
        return 0;
      } catch {
        return -1;
      }
    }

    function host_httpfs_stat(ptr, len) {
      const fsClient = activeHttpfsClient();
      if (!fsClient || typeof fsClient.stat !== 'function') {
        return -38n;
      }
      const buf = activeBuffer();
      if (!buf) return -38n;
      try {
        const relPath = decodeWasmUtf8(buf, ptr, len);
        const sizeOrErr = fsClient.stat(relPath);
        if (typeof sizeOrErr === 'bigint') {
          return sizeOrErr;
        }
        return Number.isFinite(sizeOrErr) ? BigInt(Math.trunc(sizeOrErr)) : -2n;
      } catch {
        return -2n;
      }
    }

    // Ring header word 8 (wgpu_recovery_gen.js): bumped after each WebGPU device-loss recovery, which
    // recreates the runtime's buffers zeroed (runtime gpu/device_generation.h tells its caches on a change).
    function host_wgpu_device_generation() {
      const hdr = activeGpuRing && (activeGpuRing.headerU32 || activeGpuRing._headerU32);
      return hdr && hdr.length > GPU_RING_HDR_DEVICE_RECOVERY_GEN ? Atomics.load(hdr, GPU_RING_HDR_DEVICE_RECOVERY_GEN) | 0 : 0;
    }

    const env = {
      host_log,
      host_wgpu_submit,
      host_wgpu_device_generation,
      host_httpfs_open,
      host_httpfs_read,
      host_httpfs_close,
      host_httpfs_stat,
      host_httpfs_readv,
    };

    const userdata = {
      restore: (fsAdapter, opts) => {
        if (!store) {
          return Promise.resolve({
            restored: 0,
            skipped: 0,
            timedOut: false,
            error: 'userdata store unavailable',
          });
        }
        return store.restoreAll(fsAdapter, opts);
      },
      save: (path, bytes, mtime) => {
        if (!store) return Promise.resolve(null);
        return store.saveFile(path, bytes, mtime).catch((err) => {
          report(`userdata save warning (${path}): ${formatUserdataError(err)}`);
          return null;
        });
      },
      delete: (path) => {
        if (!store) return Promise.resolve(null);
        return store.deleteFile(path).catch((err) => {
          report(`userdata delete warning (${path}): ${formatUserdataError(err)}`);
          return null;
        });
      },
    };

    return {
      env,
      userdata,
      getMemory() {
        return getMemory ? getMemory() || currentMemory : currentMemory;
      },
      setMemory(mem) {
        currentMemory = mem || null;
        cachedMemRaw = null;
        cachedBuf = null;
        cachedHeapU8 = null;
        cachedBufIsShared = false;
      },
      setHttpfsClient(client) {
        currentHttpfsClient = client || null;
      },
      setGpuRing(ringOrSab, lockSab = null) {
        activeGpuRing = normalizeGpuRingInput(ringOrSab, lockSab);
        activeGpuRingLockI32 =
          isSharedArrayBuffer(lockSab) && lockSab.byteLength >= 4
            ? new Int32Array(lockSab, 0, 1)
            : null;
        return Boolean(activeGpuRing);
      },
      getGpuRing() {
        return activeGpuRing;
      },
      fallbackChunkPool,
      getWgpuSubmitStats() {
        return {
          oomRecoveries,
          chunkedSubmits,
          chunksEmitted,
          droppedSubmits,
          droppedBytes: droppedBytesTotal,
          sabRingSubmits,
          sabRingChunks,
          sabRingBytes,
          sabRingBackpressureWaits,
          sabRingBackpressureTimeouts,
          sabRingLongWaits,
          sabRingShutdownFallbacks,
          sabRingUnsupportedFallbacks,
          sabRingTooLargeFallbacks,
          sabRingDrainPokesSkipped,
          fallbackPoolHits,
          hasGpuRing: Boolean(activeGpuRing),
          oomPressureCooldown,
        };
      },
    };
  }

  function encodeTestFramePacket(r, g, b, a) {
    // Matches runtime/abi/playgta6_abi.h:
    // BeginFrame (8B) + ClearColor (8B + 16B) + Present (8B) = 40 bytes
    const buf = new ArrayBuffer(40);
    const view = new DataView(buf);
    // BeginFrame (opcode 1, payload 0)
    view.setUint16(0, 1, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, 0, true);
    // ClearColor (opcode 2, payload 16)
    view.setUint16(8, 2, true);
    view.setUint16(10, 0, true);
    view.setUint32(12, 16, true);
    view.setFloat32(16, r, true);
    view.setFloat32(20, g, true);
    view.setFloat32(24, b, true);
    view.setFloat32(28, a, true);
    // Present (opcode 7, payload 0)
    view.setUint16(32, 7, true);
    view.setUint16(34, 0, true);
    view.setUint32(36, 0, true);
    return buf;
  }

  // ---------------------------------------------------------------------------
  // Wasm64 WebAssembly.Instance & dynamic-linking host-import shims + pthread bootstrap
  // ---------------------------------------------------------------------------
  function inspectRequiredHostAbiImports(wasmModule, wasmNs) {
    const ModuleCtor =
      (wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null) ||
      (typeof WebAssembly !== 'undefined' && typeof WebAssembly.Module === 'function'
        ? WebAssembly.Module
        : null);
    if (!ModuleCtor || typeof ModuleCtor.imports !== 'function') {
      return null;
    }
    if (!(wasmModule instanceof ModuleCtor)) {
      return null;
    }
    // WebAssembly.Module imports are immutable; caching per compiled module avoids re-allocating
    // and scanning thousands of import descriptors across 48+ pthread instantiations (#663, #2419).
    if (_requiredHostAbiImportsCache && _requiredHostAbiImportsCache.has(wasmModule)) {
      return _requiredHostAbiImportsCache.get(wasmModule);
    }
    try {
      const entries = ModuleCtor.imports(wasmModule);
      if (!Array.isArray(entries)) {
        return null;
      }
      const needed = new Set();
      for (let i = 0; i < entries.length; i += 1) {
        const imp = entries[i];
        if (imp && imp.module === 'env' && ALL_HOST_ABI_IMPORT_SET.has(imp.name)) {
          needed.add(imp.name);
        }
      }
      if (_requiredHostAbiImportsCache) {
        _requiredHostAbiImportsCache.set(wasmModule, needed);
      }
      return needed;
    } catch {
      return null;
    }
  }

  function createPatchedPthreadEnv(baseEnv, hostEnv, requiredHostNames) {
    if (!baseEnv || typeof baseEnv !== 'object' || !hostEnv) {
      return baseEnv;
    }
    const targetNames = requiredHostNames
      ? Array.from(requiredHostNames)
      : ALL_HOST_ABI_IMPORT_NAMES;
    if (targetNames.length === 0) {
      return baseEnv;
    }

    // If baseEnv is frozen or has a non-configurable non-writable host_* stub (or write-only
    // non-configurable accessor), a Proxy get-trap cannot return a replacement without throwing.
    let needsClone = false;
    try {
      needsClone = Object.isFrozen(baseEnv);
    } catch {
      needsClone = false;
    }
    if (!needsClone) {
      for (let i = 0; i < targetNames.length; i += 1) {
        let desc = null;
        try {
          desc = Reflect.getOwnPropertyDescriptor(baseEnv, targetNames[i]);
        } catch {
          // If baseEnv's getOwnPropertyDescriptor trap throws, a Proxy get-trap invariant check
          // will also fail when substituting a host ABI function; clone instead.
          needsClone = true;
          break;
        }
        if (
          desc &&
          !desc.configurable &&
          (('value' in desc && !desc.writable) || (!('value' in desc) && desc.get === undefined))
        ) {
          needsClone = true;
          break;
        }
      }
    }

    if (needsClone) {
      const cloned = {};
      try {
        const ownKeys = Reflect.ownKeys(baseEnv);
        for (let i = 0; i < ownKeys.length; i += 1) {
          const key = ownKeys[i];
          try {
            const desc = Reflect.getOwnPropertyDescriptor(baseEnv, key);
            if (desc) {
              if ('value' in desc) {
                Object.defineProperty(cloned, key, {
                  value: desc.value,
                  writable: true,
                  configurable: true,
                  enumerable: desc.enumerable !== false,
                });
              } else {
                Object.defineProperty(cloned, key, {
                  get: desc.get,
                  set: desc.set,
                  configurable: true,
                  enumerable: desc.enumerable !== false,
                });
              }
            }
          } catch {
            try {
              cloned[key] = baseEnv[key];
            } catch {
              // Ignore exotic keys that fail both descriptor inspection and property read.
            }
          }
        }
      } catch {
        try {
          Object.assign(cloned, baseEnv);
        } catch {
          // Ignore if baseEnv cannot be enumerated via Object.assign.
        }
      }
      for (let i = 0; i < targetNames.length; i += 1) {
        const name = targetNames[i];
        if (!hostAbiImportFn(hostEnv, name)) {
          continue;
        }
        let existing;
        try {
          existing = cloned[name];
        } catch {
          existing = undefined;
        }
        if (typeof existing !== 'function' || existing.stub === true) {
          Object.defineProperty(cloned, name, {
            value: hostAbiImportFn(hostEnv, name),
            writable: true,
            configurable: true,
            enumerable: true,
          });
        }
      }
      return cloned;
    }

    // Emscripten MAIN_MODULE=1 generates JS wrappers (`function _host_log(...args) {
    //   if (!wasmImports["host_log"] || wasmImports["host_log"].stub) abort(...);
    //   return wasmImports["host_log"](...args);
    // }`) that read the unwrapped `wasmImports` object directly rather than our Proxy.
    // Overwrite writable (or configurable non-writable) own `.stub === true` properties in-place
    // so those wrappers resolve.
    for (let i = 0; i < targetNames.length; i += 1) {
      const name = targetNames[i];
      if (!hostAbiImportFn(hostEnv, name)) {
        continue;
      }
      try {
        const desc = Reflect.getOwnPropertyDescriptor(baseEnv, name);
        if (desc && 'value' in desc && typeof desc.value === 'function' && desc.value.stub === true) {
          if (desc.writable) {
            baseEnv[name] = hostAbiImportFn(hostEnv, name);
          } else if (desc.configurable) {
            Object.defineProperty(baseEnv, name, {
              value: hostAbiImportFn(hostEnv, name),
              writable: true,
              configurable: true,
              enumerable: desc.enumerable !== false,
            });
          }
        }
      } catch {
        // Ignore non-writable or Proxy-protected targets; the returned Proxy still intercepts reads.
      }
    }

    // Wrap baseEnv in a transparent Proxy so Emscripten MAIN_MODULE=2 / SIDE_MODULE=1
    // dynamic-linking Proxies, __memory_base, __table_base, __indirect_function_table,
    // and all non-stub lifted/C functions remain completely untouched.
    return new Proxy(baseEnv, {
      get(target, prop, receiver) {
        if (
          typeof prop !== 'string' ||
          !ALL_HOST_ABI_IMPORT_SET.has(prop) ||
          (requiredHostNames && !requiredHostNames.has(prop))
        ) {
          return Reflect.get(target, prop, receiver);
        }
        const hostFn = hostAbiImportFn(hostEnv, prop);
        if (!hostFn) {
          return Reflect.get(target, prop, receiver);
        }
        let existing;
        try {
          existing = Reflect.get(target, prop, receiver);
        } catch {
          return hostFn;
        }
        if (typeof existing !== 'function' || existing.stub === true) {
          return hostFn;
        }
        return existing;
      },
    });
  }

  function patchPthreadWasmImports(wasmModuleOrBytes, rawImports, wasmNs, hostImports, hostEnv) {
    if (!rawImports || typeof rawImports !== 'object') {
      return rawImports;
    }

    const importedMemory = extractMemoryFromImports(rawImports);
    if (importedMemory && hostImports && typeof hostImports.setMemory === 'function') {
      hostImports.setMemory(importedMemory);
    }

    if (!hostEnv) {
      return rawImports;
    }

    const requiredHostNames = inspectRequiredHostAbiImports(wasmModuleOrBytes, wasmNs);
    if (requiredHostNames && requiredHostNames.size === 0) {
      // Side module imports none of the 5 host_* ABI symbols; leave imports & imports.env untouched.
      return rawImports;
    }

    const hasEnvObj = Boolean(rawImports.env && typeof rawImports.env === 'object');
    if (!hasEnvObj) {
      if (!requiredHostNames || requiredHostNames.size === 0) {
        return rawImports;
      }
      const synthesizedEnv = {};
      requiredHostNames.forEach((name) => {
        if (hostAbiImportFn(hostEnv, name)) {
          synthesizedEnv[name] = hostAbiImportFn(hostEnv, name);
        }
      });
      const patchedImports = Object.assign({}, rawImports);
      patchedImports.env = synthesizedEnv;
      return patchedImports;
    }

    const patchedEnv = createPatchedPthreadEnv(rawImports.env, hostEnv, requiredHostNames);
    if (patchedEnv === rawImports.env) {
      return rawImports;
    }

    // Shallow-copy top-level namespace map so GOT.mem, GOT.func, wasi_snapshot_preview1, etc.
    // keep their exact object/Proxy references untouched.
    const patchedImports = Object.assign({}, rawImports);
    patchedImports.env = patchedEnv;
    return patchedImports;
  }

  function encodeWasmUleb128(value) {
    let n = value >>> 0;
    const out = [];
    do {
      let byte = n & 0x7f;
      n >>>= 7;
      if (n !== 0) {
        byte |= 0x80;
      }
      out.push(byte);
    } while (n !== 0);
    return out;
  }

  function encodeWasmCustomSection(name, payloadBytes) {
    const nameBytes = utf8Encoder.encode(name);
    const nameLenLeb = encodeWasmUleb128(nameBytes.byteLength);
    const payload =
      payloadBytes instanceof Uint8Array
        ? payloadBytes
        : payloadBytes instanceof ArrayBuffer
          ? new Uint8Array(payloadBytes)
          : new Uint8Array(0);
    const bodyLen = nameLenLeb.length + nameBytes.byteLength + payload.byteLength;
    const bodyLenLeb = encodeWasmUleb128(bodyLen);
    const section = new Uint8Array(1 + bodyLenLeb.length + bodyLen);
    let offset = 0;
    section[offset] = 0x00;
    offset += 1;
    section.set(bodyLenLeb, offset);
    offset += bodyLenLeb.length;
    section.set(nameLenLeb, offset);
    offset += nameLenLeb.length;
    section.set(nameBytes, offset);
    offset += nameBytes.byteLength;
    if (payload.byteLength > 0) {
      section.set(payload, offset);
    }
    return section;
  }

  /**
   * Build a minimal (~100-byte) valid WebAssembly binary carrying the compiled module's exact
   * `dylink.0` / `dylink` custom section(s) plus a tiny `pg6.shared.ref` marker.
   *
   * Emscripten's `loadDynamicLibrary` fetches side modules via `fetch(url).then(r => r.arrayBuffer())`,
   * parses `dylink.0`, and then calls `WebAssembly.compile` / `new WebAssembly.Module` /
   * `WebAssembly.instantiate`. Returning this ~100-byte stub instead of re-fetching a ~908 MB
   * `guest_part_0.wasm` prevents `RangeError: Array buffer allocation failed` when pthreads spawn
   * late in a long session (#663, #1077).
   */
  function buildSharedWasmModuleDylinkStub(wasmModule, moduleKey, wasmNs) {
    const sections = [];
    const ModuleCtor =
      (wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null) ||
      (typeof WebAssembly !== 'undefined' && typeof WebAssembly.Module === 'function'
        ? WebAssembly.Module
        : null);
    if (ModuleCtor && typeof ModuleCtor.customSections === 'function' && wasmModule) {
      const dylinkNames = ['dylink.0', 'dylink'];
      for (let i = 0; i < dylinkNames.length; i += 1) {
        const secName = dylinkNames[i];
        try {
          const found = ModuleCtor.customSections(wasmModule, secName);
          if (Array.isArray(found)) {
            for (let j = 0; j < found.length; j += 1) {
              if (found[j] && typeof found[j].byteLength === 'number') {
                sections.push(encodeWasmCustomSection(secName, new Uint8Array(found[j])));
              }
            }
          }
        } catch {
          // Mock WebAssembly.Module instances may not support customSections(); continue with stub.
        }
      }
    }
    const cleanKey = typeof moduleKey === 'string' ? moduleKey.trim().toLowerCase() : '';
    if (cleanKey) {
      sections.push(
        encodeWasmCustomSection(SHARED_WASM_STUB_CUSTOM_SECTION_NAME, utf8Encoder.encode(cleanKey)),
      );
    }
    let totalBytes = 8;
    for (let i = 0; i < sections.length; i += 1) {
      totalBytes += sections[i].byteLength;
    }
    const stub = new Uint8Array(totalBytes);
    // WebAssembly magic (`\0asm`) + version 1
    stub[0] = 0x00;
    stub[1] = 0x61;
    stub[2] = 0x73;
    stub[3] = 0x6d;
    stub[4] = 0x01;
    stub[5] = 0x00;
    stub[6] = 0x00;
    stub[7] = 0x00;
    let cursor = 8;
    for (let i = 0; i < sections.length; i += 1) {
      stub.set(sections[i], cursor);
      cursor += sections[i].byteLength;
    }
    return stub;
  }

  function extractSharedWasmStubKey(bytesOrBuf) {
    let view = null;
    if (bytesOrBuf instanceof Uint8Array) {
      view = bytesOrBuf;
    } else if (isTransferableArrayBuffer(bytesOrBuf) || isSharedArrayBuffer(bytesOrBuf)) {
      view = new Uint8Array(bytesOrBuf);
    } else if (ArrayBuffer.isView(bytesOrBuf)) {
      view = new Uint8Array(bytesOrBuf.buffer, bytesOrBuf.byteOffset, bytesOrBuf.byteLength);
    }
    if (!view || view.byteLength < 10 || view.byteLength > SHARED_WASM_STUB_MAX_BYTES) {
      return null;
    }
    if (
      view[0] !== 0x00 ||
      view[1] !== 0x61 ||
      view[2] !== 0x73 ||
      view[3] !== 0x6d ||
      view[4] !== 0x01 ||
      view[5] !== 0x00 ||
      view[6] !== 0x00 ||
      view[7] !== 0x00
    ) {
      return null;
    }
    const len = view.byteLength;
    let offset = 8;
    const readUleb128 = () => {
      let result = 0;
      let shift = 0;
      while (offset < len && shift <= 28) {
        const b = view[offset];
        offset += 1;
        result |= (b & 0x7f) << shift;
        if ((b & 0x80) === 0) {
          return result >>> 0;
        }
        shift += 7;
      }
      return -1;
    };
    while (offset < len) {
      const secId = view[offset];
      offset += 1;
      const secSize = readUleb128();
      if (secSize < 0 || offset + secSize > len) {
        return null;
      }
      const secEnd = offset + secSize;
      if (secId === 0x00) {
        const nameLen = readUleb128();
        if (nameLen >= 0 && offset + nameLen <= secEnd) {
          const name = utf8Decoder.decode(view.subarray(offset, offset + nameLen));
          offset += nameLen;
          if (name === SHARED_WASM_STUB_CUSTOM_SECTION_NAME) {
            return utf8Decoder.decode(view.subarray(offset, secEnd)) || null;
          }
        }
      }
      offset = secEnd;
    }
    return null;
  }

  function extractFetchRequestUrl(input) {
    if (typeof input === 'string') {
      return input;
    }
    if (input && typeof input === 'object') {
      if (typeof input.url === 'string') {
        return input.url;
      }
      if (typeof input.href === 'string') {
        return input.href;
      }
    }
    return '';
  }

  function extractFetchRequestMethod(input, init) {
    if (init && typeof init === 'object' && typeof init.method === 'string') {
      return init.method.trim().toUpperCase();
    }
    if (input && typeof input === 'object' && typeof input.method === 'string') {
      return input.method.trim().toUpperCase();
    }
    return 'GET';
  }

  function createSharedWasmStubResponse(url, stubBytes, cachedMod, stubBufferToModule, ResponseCtor) {
    const makeTaggedCopy = () => {
      const copy = stubBytes.slice();
      stubBufferToModule.set(copy.buffer, cachedMod);
      return copy;
    };
    const contentLength = String(stubBytes.byteLength);
    if (typeof ResponseCtor === 'function') {
      try {
        const resp = new ResponseCtor(stubBytes, {
          status: 200,
          headers: {
            'content-type': 'application/wasm',
            'content-length': contentLength,
          },
        });
        try {
          Object.defineProperty(resp, 'url', { value: url, configurable: true });
        } catch {
          // Ignore if Response.url is non-configurable in a custom harness.
        }
        resp.arrayBuffer = () => Promise.resolve(makeTaggedCopy().buffer);
        resp.bytes = () => Promise.resolve(makeTaggedCopy());
        resp.clone = () =>
          createSharedWasmStubResponse(url, stubBytes, cachedMod, stubBufferToModule, ResponseCtor);
        return resp;
      } catch {
        // Fall back to lightweight Response-like stub below.
      }
    }
    const headerMap = new Map([
      ['content-type', 'application/wasm'],
      ['content-length', contentLength],
    ]);
    return {
      ok: true,
      status: 200,
      statusText: 'OK',
      url,
      bodyUsed: false,
      headers: {
        get(name) {
          return headerMap.get(String(name || '').toLowerCase()) || null;
        },
        has(name) {
          return headerMap.has(String(name || '').toLowerCase());
        },
      },
      arrayBuffer() {
        this.bodyUsed = true;
        return Promise.resolve(makeTaggedCopy().buffer);
      },
      bytes() {
        this.bodyUsed = true;
        return Promise.resolve(makeTaggedCopy());
      },
      clone() {
        return createSharedWasmStubResponse(
          url,
          stubBytes,
          cachedMod,
          stubBufferToModule,
          ResponseCtor,
        );
      },
      body: {
        cancel() {
          return Promise.resolve();
        },
      },
    };
  }

  /**
   * Install a lightweight `fetch` + `WebAssembly.{compile,Module,instantiate,compileStreaming,
   * instantiateStreaming}` shim on `globalScope` so precompiled side modules (`guest_part_*.wasm`)
   * never re-fetch or allocate 908 MB `ArrayBuffer`s in the coordinator or dynamically spawned
   * Emscripten pthread workers (#663, #1077).
   */
  function installSharedWasmModuleShim(globalScope, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const resolveSharedModule =
      typeof safeOpts.resolveSharedModule === 'function' ? safeOpts.resolveSharedModule : null;
    const onModuleCompiled =
      typeof safeOpts.onModuleCompiled === 'function' ? safeOpts.onModuleCompiled : null;
    const onSharedModuleMiss =
      typeof safeOpts.onSharedModuleMiss === 'function' ? safeOpts.onSharedModuleMiss : null;
    if (!globalScope || (!resolveSharedModule && !onModuleCompiled)) {
      return function noopRestore() {};
    }

    const fetchScope = safeOpts.fetchScope || globalScope;
    const wasmNs =
      safeOpts.wasmNs ||
      (globalScope.WebAssembly && typeof globalScope.WebAssembly === 'object'
        ? globalScope.WebAssembly
        : null);
    const ResponseCtor =
      (fetchScope && typeof fetchScope.Response === 'function' ? fetchScope.Response : null) ||
      (typeof Response === 'function' ? Response : null);
    const OriginalFetch =
      fetchScope && typeof fetchScope.fetch === 'function' ? fetchScope.fetch : null;
    const OriginalXHR =
      fetchScope && typeof fetchScope.XMLHttpRequest === 'function' ? fetchScope.XMLHttpRequest : null;
    const OriginalModule =
      wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null;
    const OriginalCompile =
      wasmNs && typeof wasmNs.compile === 'function' ? wasmNs.compile : null;
    const OriginalInstantiate =
      wasmNs && typeof wasmNs.instantiate === 'function' ? wasmNs.instantiate : null;
    const OriginalCompileStreaming =
      wasmNs && typeof wasmNs.compileStreaming === 'function' ? wasmNs.compileStreaming : null;
    const OriginalInstantiateStreaming =
      wasmNs && typeof wasmNs.instantiateStreaming === 'function'
        ? wasmNs.instantiateStreaming
        : null;
    const OriginalInstance =
      wasmNs && typeof wasmNs.Instance === 'function' ? wasmNs.Instance : null;

    const stubBufferToModule = new WeakMap();
    const stubResponseToModule = new WeakMap();
    const stubBytesByModule = new WeakMap();
    const fetchedBufferToUrl = new WeakMap();
    const originalModuleNs = { Module: OriginalModule };

    const cancelResponseBodyQuietly = (resp) => {
      try {
        if (resp && resp.body && typeof resp.body.cancel === 'function' && !resp.bodyUsed) {
          const p = resp.body.cancel();
          if (p && typeof p.catch === 'function') {
            p.catch(() => {});
          }
        }
      } catch {
        // Ignore body cancel errors on mock or already-consumed Response objects.
      }
    };

    const getOrBuildStubBytes = (cachedMod, rawUrl) => {
      let stub = stubBytesByModule.get(cachedMod);
      if (!stub) {
        const key = extractWasmBasename(rawUrl) || rawUrl;
        stub = buildSharedWasmModuleDylinkStub(cachedMod, key, originalModuleNs);
        stubBytesByModule.set(cachedMod, stub);
      }
      return stub;
    };

    const resolveCachedModuleFromResponse = (resp) => {
      if (!resp || typeof resp !== 'object') {
        return null;
      }
      const direct = stubResponseToModule.get(resp);
      if (direct && isCompiledWasmModule(direct, originalModuleNs)) {
        return direct;
      }
      const respUrl = typeof resp.url === 'string' ? resp.url : '';
      if (respUrl && resolveSharedModule) {
        const matched = resolveSharedModule(respUrl);
        if (isCompiledWasmModule(matched, originalModuleNs)) {
          return matched;
        }
      }
      return null;
    };

    const resolveCachedModuleFromBytes = (source) => {
      if (!source || typeof source !== 'object') {
        return null;
      }
      if (isCompiledWasmModule(source, originalModuleNs)) {
        return null;
      }
      const backing = ArrayBuffer.isView(source) ? source.buffer : source;
      if (backing && typeof backing === 'object') {
        const direct = stubBufferToModule.get(backing);
        if (direct && isCompiledWasmModule(direct, originalModuleNs)) {
          return direct;
        }
      }
      if (resolveSharedModule) {
        const stubKey = extractSharedWasmStubKey(source);
        if (stubKey) {
          const matched = resolveSharedModule(stubKey);
          if (isCompiledWasmModule(matched, originalModuleNs)) {
            return matched;
          }
        }
      }
      return null;
    };

    const takeFetchedUrlForBytes = (source) => {
      if (!onModuleCompiled || !source || typeof source !== 'object') return '';
      const backing = ArrayBuffer.isView(source) ? source.buffer : source;
      if (!backing || typeof backing !== 'object') return '';
      const url = fetchedBufferToUrl.get(backing) || '';
      if (url) fetchedBufferToUrl.delete(backing);
      return url;
    };

    const notifyCompiledFromUrl = (url, compiledMod, streaming) => {
      if (!isCompiledWasmModule(compiledMod, originalModuleNs)) return;
      if (streaming) {
        const base = extractWasmBasename(url);
        if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) {
          recordStreamingSideModuleCompile(1);
        }
      }
      if (url && onModuleCompiled) {
        try {
          onModuleCompiled(url, compiledMod, { streaming: Boolean(streaming) });
        } catch {
          // Capture hook failures must never break compilation.
        }
      }
    };

    const maybeReportSideModuleMiss = (rawUrl) => {
      if (!onSharedModuleMiss || !rawUrl) return;
      const base = extractWasmBasename(rawUrl);
      if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) {
        try {
          onSharedModuleMiss(rawUrl);
        } catch {
          // Ignore miss telemetry errors.
        }
      }
    };

    let WrappedFetch = null;
    if (OriginalFetch && (resolveSharedModule || onModuleCompiled)) {
      WrappedFetch = function wrappedSharedWasmFetch(input, init) {
        const method = extractFetchRequestMethod(input, init);
        const rawUrl = method === 'GET' ? extractFetchRequestUrl(input) : '';
        if (rawUrl && resolveSharedModule) {
          const cachedMod = resolveSharedModule(rawUrl);
          if (isCompiledWasmModule(cachedMod, originalModuleNs)) {
            const stubBytes = getOrBuildStubBytes(cachedMod, rawUrl);
            const stubResp = createSharedWasmStubResponse(
              rawUrl,
              stubBytes,
              cachedMod,
              stubBufferToModule,
              ResponseCtor,
            );
            if (stubResp && typeof stubResp === 'object') {
              stubResponseToModule.set(stubResp, cachedMod);
            }
            return Promise.resolve(stubResp);
          }
          maybeReportSideModuleMiss(rawUrl);
        }
        const fetchRes = OriginalFetch.apply(this || fetchScope, arguments);
        if (
          onModuleCompiled &&
          rawUrl &&
          GUEST_SIDE_MODULE_BASENAME_RE.test(extractWasmBasename(rawUrl)) &&
          fetchRes &&
          typeof fetchRes.then === 'function'
        ) {
          return fetchRes.then((resp) => {
            if (resp && typeof resp === 'object') {
              if (typeof resp.arrayBuffer === 'function') {
                const origAb = resp.arrayBuffer;
                try {
                  resp.arrayBuffer = function trackedAb() {
                    return Promise.resolve(origAb.apply(this, arguments)).then((b) => {
                      if (b && typeof b === 'object') fetchedBufferToUrl.set(b, rawUrl);
                      return b;
                    });
                  };
                } catch {}
              }
              if (typeof resp.bytes === 'function') {
                const origBytes = resp.bytes;
                try {
                  resp.bytes = function trackedBytes() {
                    return Promise.resolve(origBytes.apply(this, arguments)).then((u8) => {
                      if (u8 && u8.buffer && typeof u8.buffer === 'object') {
                        fetchedBufferToUrl.set(u8.buffer, rawUrl);
                      }
                      return u8;
                    });
                  };
                } catch {}
              }
            }
            return resp;
          });
        }
        return fetchRes;
      };
      try {
        fetchScope.fetch = WrappedFetch;
      } catch {
        WrappedFetch = null;
      }
    }

    let WrappedXHR = null;
    if (OriginalXHR && resolveSharedModule) {
      WrappedXHR = function WrappedSharedWasmXHR() {
        const xhr = new OriginalXHR();
        const origOpen = typeof xhr.open === 'function' ? xhr.open.bind(xhr) : null;
        const origSend = typeof xhr.send === 'function' ? xhr.send.bind(xhr) : null;
        let hitUrl = '';
        let hitAsync = true;
        let hitMod = null;
        if (origOpen && origSend) {
          xhr.open = function wrappedXhrOpen(method, url, asyncFlag) {
            hitUrl = extractFetchRequestUrl(url);
            hitAsync = asyncFlag !== false;
            hitMod = null;
            if ((typeof method === 'string' ? method.trim().toUpperCase() : 'GET') === 'GET' && hitUrl) {
              const candidate = resolveSharedModule(hitUrl);
              if (isCompiledWasmModule(candidate, originalModuleNs)) {
                hitMod = candidate;
                return undefined;
              }
              maybeReportSideModuleMiss(hitUrl);
            }
            return origOpen.apply(xhr, arguments);
          };
          xhr.send = function wrappedXhrSend() {
            if (hitMod) {
              const copy = getOrBuildStubBytes(hitMod, hitUrl).slice();
              stubBufferToModule.set(copy.buffer, hitMod);
              const val = xhr.responseType === 'arraybuffer' ? copy.buffer : copy;
              try {
                Object.defineProperty(xhr, 'readyState', { value: 4, configurable: true });
                Object.defineProperty(xhr, 'status', { value: 200, configurable: true });
                Object.defineProperty(xhr, 'statusText', { value: 'OK', configurable: true });
                Object.defineProperty(xhr, 'response', { value: val, configurable: true });
                Object.defineProperty(xhr, 'responseURL', { value: hitUrl, configurable: true });
              } catch {}
              const fire = () => {
                try {
                  if (typeof xhr.onreadystatechange === 'function') xhr.onreadystatechange();
                } catch {}
                try {
                  if (typeof xhr.onload === 'function') xhr.onload();
                } catch {}
              };
              if (hitAsync) Promise.resolve().then(fire);
              else fire();
              return undefined;
            }
            return origSend.apply(xhr, arguments);
          };
        }
        return xhr;
      };
      try {
        fetchScope.XMLHttpRequest = WrappedXHR;
      } catch {
        WrappedXHR = null;
      }
    }

    let WrappedModule = null;
    if (OriginalModule && (resolveSharedModule || onModuleCompiled)) {
      WrappedModule = new Proxy(OriginalModule, {
        construct(target, args, newTarget) {
          let fetchedUrl = '';
          if (args.length >= 1) {
            const cachedMod = resolveCachedModuleFromBytes(args[0]);
            if (cachedMod) {
              return cachedMod;
            }
            fetchedUrl = takeFetchedUrlForBytes(args[0]);
          }
          const targetNew = newTarget === WrappedModule ? target : newTarget;
          const compiledMod = Reflect.construct(target, args, targetNew);
          if (fetchedUrl) notifyCompiledFromUrl(fetchedUrl, compiledMod, false);
          return compiledMod;
        },
      });
      try {
        wasmNs.Module = WrappedModule;
      } catch {
        WrappedModule = null;
      }
    }

    let WrappedCompile = null;
    if (OriginalCompile && (resolveSharedModule || onModuleCompiled)) {
      WrappedCompile = function wrappedSharedWasmCompile(bytes) {
        const cachedMod = resolveCachedModuleFromBytes(bytes);
        if (cachedMod) {
          bytes = null;
          return Promise.resolve(cachedMod);
        }
        const fetchedUrl = takeFetchedUrlForBytes(bytes);
        const compilePromise = OriginalCompile.apply(wasmNs, arguments);
        bytes = null;
        return fetchedUrl && compilePromise && typeof compilePromise.then === 'function'
          ? compilePromise.then((m) => {
              notifyCompiledFromUrl(fetchedUrl, m, false);
              return m;
            })
          : compilePromise;
      };
      try {
        wasmNs.compile = WrappedCompile;
      } catch {
        WrappedCompile = null;
      }
    }

    let WrappedInstantiate = null;
    if (OriginalInstantiate && (resolveSharedModule || onModuleCompiled) && safeOpts.wrapInstantiate !== false) {
      WrappedInstantiate = function wrappedSharedWasmInstantiate(moduleOrBytes, imports) {
        const cachedMod = resolveCachedModuleFromBytes(moduleOrBytes);
        if (cachedMod) {
          moduleOrBytes = null;
          const instPromise =
            arguments.length >= 2
              ? OriginalInstantiate.call(wasmNs, cachedMod, imports)
              : OriginalInstantiate.call(wasmNs, cachedMod);
          return Promise.resolve(instPromise).then((instance) => ({ instance, module: cachedMod }));
        }
        const fetchedUrl = takeFetchedUrlForBytes(moduleOrBytes);
        const instPromise = OriginalInstantiate.apply(wasmNs, arguments);
        moduleOrBytes = null;
        return fetchedUrl && instPromise && typeof instPromise.then === 'function'
          ? instPromise.then((inst) => {
              if (inst && inst.module) notifyCompiledFromUrl(fetchedUrl, inst.module, false);
              return inst;
            })
          : instPromise;
      };
      try {
        wasmNs.instantiate = WrappedInstantiate;
      } catch {
        WrappedInstantiate = null;
      }
    }

    let WrappedCompileStreaming = null;
    if (OriginalCompileStreaming && (resolveSharedModule || onModuleCompiled)) {
      WrappedCompileStreaming = function wrappedSharedWasmCompileStreaming(source) {
        return Promise.resolve(source).then((resp) => {
          const cachedMod = resolveCachedModuleFromResponse(resp);
          if (cachedMod) {
            cancelResponseBodyQuietly(resp);
            resp = null;
            return cachedMod;
          }
          const respUrl = resp && typeof resp.url === 'string' ? resp.url : '';
          const streamPromise = OriginalCompileStreaming.call(wasmNs, Promise.resolve(resp));
          resp = null;
          return streamPromise.then((compiledMod) => {
            if (isCompiledWasmModule(compiledMod, originalModuleNs)) {
              const base = extractWasmBasename(respUrl);
              if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) {
                recordStreamingSideModuleCompile(1);
              }
              if (respUrl && onModuleCompiled) {
                try {
                  onModuleCompiled(respUrl, compiledMod, { streaming: true });
                } catch {
                  // Capture hook failures must never break compilation.
                }
              }
            }
            return compiledMod;
          });
        });
      };
      try {
        wasmNs.compileStreaming = WrappedCompileStreaming;
      } catch {
        WrappedCompileStreaming = null;
      }
    }

    let WrappedInstantiateStreaming = null;
    if (
      OriginalInstantiateStreaming &&
      (resolveSharedModule || onModuleCompiled) &&
      safeOpts.wrapInstantiateStreaming !== false
    ) {
      WrappedInstantiateStreaming = function wrappedSharedWasmInstantiateStreaming(source, imports) {
        return Promise.resolve(source).then((resp) => {
          const cachedMod = resolveCachedModuleFromResponse(resp);
          if (cachedMod) {
            cancelResponseBodyQuietly(resp);
            resp = null;
            if (OriginalInstantiate) {
              return OriginalInstantiate.call(wasmNs, cachedMod, imports).then((instance) => ({
                instance,
                module: cachedMod,
              }));
            }
            if (OriginalInstance) {
              return { instance: new OriginalInstance(cachedMod, imports), module: cachedMod };
            }
          }
          const respUrl = resp && typeof resp.url === 'string' ? resp.url : '';
          const instStreamPromise = OriginalInstantiateStreaming.call(
            wasmNs,
            Promise.resolve(resp),
            imports,
          );
          resp = null;
          return instStreamPromise.then((instantiated) => {
            const compiledMod = instantiated && instantiated.module ? instantiated.module : null;
            if (isCompiledWasmModule(compiledMod, originalModuleNs)) {
              const base = extractWasmBasename(respUrl);
              if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) {
                recordStreamingSideModuleCompile(1);
              }
              if (respUrl && onModuleCompiled) {
                try {
                  onModuleCompiled(respUrl, compiledMod, { streaming: true });
                } catch {
                  // Capture hook failures must never break instantiation.
                }
              }
            }
            return instantiated;
          });
        });
      };
      try {
        wasmNs.instantiateStreaming = WrappedInstantiateStreaming;
      } catch {
        WrappedInstantiateStreaming = null;
      }
    }

    let restored = false;
    const restore = function restoreSharedWasmModuleShim() {
      if (restored) {
        return;
      }
      restored = true;
      if (WrappedFetch && fetchScope && fetchScope.fetch === WrappedFetch) {
        try {
          fetchScope.fetch = OriginalFetch;
        } catch {
          // Ignore restore failures on frozen scopes.
        }
      }
      if (WrappedXHR && fetchScope && fetchScope.XMLHttpRequest === WrappedXHR) {
        try {
          fetchScope.XMLHttpRequest = OriginalXHR;
        } catch {
          // Ignore restore failures on frozen scopes.
        }
      }
      if (wasmNs) {
        if (WrappedModule && wasmNs.Module === WrappedModule) {
          wasmNs.Module = OriginalModule;
        }
        if (WrappedCompile && wasmNs.compile === WrappedCompile) {
          wasmNs.compile = OriginalCompile;
        }
        if (WrappedInstantiate && wasmNs.instantiate === WrappedInstantiate) {
          wasmNs.instantiate = OriginalInstantiate;
        }
        if (WrappedCompileStreaming && wasmNs.compileStreaming === WrappedCompileStreaming) {
          wasmNs.compileStreaming = OriginalCompileStreaming;
        }
        if (
          WrappedInstantiateStreaming &&
          wasmNs.instantiateStreaming === WrappedInstantiateStreaming
        ) {
          wasmNs.instantiateStreaming = OriginalInstantiateStreaming;
        }
      }
    };
    restore.resolveCachedModuleFromBytes = resolveCachedModuleFromBytes;
    restore.resolveCachedModuleFromResponse = resolveCachedModuleFromResponse;
    return restore;
  }

  /**
   * Wrap `globalScope.WebAssembly.Instance` (and `WebAssembly.instantiate` when present) so that
   * inside an Emscripten `em-pthread` worker, both the main module and `SIDE_MODULE=1` side modules
   * bind `imports.env.memory` (when present) onto `hostImports` and replace missing or `.stub === true`
   * entries for the 5 host ABI imports (`host_log`, `host_httpfs_*`, `host_wgpu_submit`) while
   * preserving `GOT.mem`, `GOT.func`, `env.__memory_base`, `env.__table_base`,
   * `env.__indirect_function_table`, dynamic-linking Proxies, non-stub functions, and
   * `WebAssembly.Instance.prototype` / `instanceof`.
   * Also intercepts `fetch`, `WebAssembly.compile`, `WebAssembly.Module`, `WebAssembly.instantiate`,
   * `WebAssembly.compileStreaming`, and `WebAssembly.instantiateStreaming` for precompiled shared
   * side modules so dynamically spawned pthreads never re-fetch or allocate 908 MB `ArrayBuffer`s.
   * Returns an idempotent restore function.
   */
  function installPthreadHostImportShim(globalScope, hostImports, shimOptions = {}) {
    if (
      !globalScope ||
      !globalScope.WebAssembly ||
      typeof globalScope.WebAssembly.Instance !== 'function'
    ) {
      return function noopRestore() {};
    }

    const wasmNs = globalScope.WebAssembly;
    const OriginalInstance = wasmNs.Instance;
    const OriginalInstantiate =
      typeof wasmNs.instantiate === 'function' ? wasmNs.instantiate : null;
    const OriginalInstantiateStreaming =
      typeof wasmNs.instantiateStreaming === 'function' ? wasmNs.instantiateStreaming : null;
    const resolveSharedModule =
      shimOptions && typeof shimOptions.resolveSharedModule === 'function'
        ? shimOptions.resolveSharedModule
        : null;
    const onSharedModuleInstantiated =
      shimOptions && typeof shimOptions.onSharedModuleInstantiated === 'function'
        ? shimOptions.onSharedModuleInstantiated
        : null;
    const onSharedModuleMiss =
      shimOptions && typeof shimOptions.onSharedModuleMiss === 'function'
        ? shimOptions.onSharedModuleMiss
        : null;
    const fetchScope =
      shimOptions && shimOptions.fetchScope ? shimOptions.fetchScope : globalScope;
    const hostEnv =
      hostImports && typeof hostImports === 'object'
        ? hostImports.env && typeof hostImports.env === 'object'
          ? hostImports.env
          : hostImports
        : null;

    // Install shared side-module fetch + XHR + compile + Module + compileStreaming interceptor first.
    const restoreSharedShim = resolveSharedModule
      ? installSharedWasmModuleShim(globalScope, {
          fetchScope,
          wasmNs,
          resolveSharedModule,
          onSharedModuleMiss,
          wrapInstantiate: false,
          wrapInstantiateStreaming: false,
        })
      : null;
    const resolveCachedModuleFromBytes =
      restoreSharedShim && typeof restoreSharedShim.resolveCachedModuleFromBytes === 'function'
        ? restoreSharedShim.resolveCachedModuleFromBytes
        : () => null;
    const resolveCachedModuleFromResponse =
      restoreSharedShim && typeof restoreSharedShim.resolveCachedModuleFromResponse === 'function'
        ? restoreSharedShim.resolveCachedModuleFromResponse
        : () => null;

    const cancelResponseBodyQuietly = (resp) => {
      try {
        if (resp && resp.body && typeof resp.body.cancel === 'function' && !resp.bodyUsed) {
          const p = resp.body.cancel();
          if (p && typeof p.catch === 'function') {
            p.catch(() => {});
          }
        }
      } catch {
        // Ignore body cancel errors on mock or already-consumed Response objects.
      }
    };

    const bindExportedMemoryIfNeeded = (rawImports, instance) => {
      if (
        (!rawImports || !extractMemoryFromImports(rawImports)) &&
        instance &&
        instance.exports &&
        instance.exports.memory &&
        hostImports &&
        typeof hostImports.setMemory === 'function'
      ) {
        hostImports.setMemory(instance.exports.memory);
      }
    };

    const WrappedInstance = new Proxy(OriginalInstance, {
      construct(target, args, newTarget) {
        const rawImports = args.length >= 2 ? args[1] : undefined;
        let constructArgs = args;
        if (onSharedModuleInstantiated && args.length >= 1 && isCompiledWasmModule(args[0], wasmNs)) {
          try {
            onSharedModuleInstantiated(args[0]);
          } catch {}
        }

        if (rawImports && typeof rawImports === 'object') {
          const patched = patchPthreadWasmImports(
            args[0],
            rawImports,
            wasmNs,
            hostImports,
            hostEnv,
          );
          if (patched !== rawImports) {
            constructArgs = Array.prototype.slice.call(args);
            constructArgs[1] = patched;
          }
        }

        const targetNew = newTarget === WrappedInstance ? target : newTarget;
        const instance = Reflect.construct(target, constructArgs, targetNew);
        bindExportedMemoryIfNeeded(rawImports, instance);
        return instance;
      },
    });

    wasmNs.Instance = WrappedInstance;

    let WrappedInstantiate = null;
    if (OriginalInstantiate) {
      WrappedInstantiate = function wrappedWasmInstantiate(moduleOrBytes, imports) {
        const cachedMod = resolveCachedModuleFromBytes(moduleOrBytes);
        if (cachedMod) {
          const patchedImports =
            imports && typeof imports === 'object'
              ? patchPthreadWasmImports(cachedMod, imports, wasmNs, hostImports, hostEnv)
              : imports;
          const res =
            arguments.length >= 2
              ? OriginalInstantiate.call(wasmNs, cachedMod, patchedImports)
              : OriginalInstantiate.call(wasmNs, cachedMod);
          return Promise.resolve(res).then((instance) => {
            bindExportedMemoryIfNeeded(imports, instance);
            return { instance, module: cachedMod };
          });
        }
        if (onSharedModuleInstantiated && isCompiledWasmModule(moduleOrBytes, wasmNs)) {
          try {
            onSharedModuleInstantiated(moduleOrBytes);
          } catch {}
        }
        const patchedImports =
          imports && typeof imports === 'object'
            ? patchPthreadWasmImports(moduleOrBytes, imports, wasmNs, hostImports, hostEnv)
            : imports;
        const res =
          arguments.length >= 2
            ? OriginalInstantiate.call(wasmNs, moduleOrBytes, patchedImports)
            : OriginalInstantiate.call(wasmNs, moduleOrBytes);
        if (res && typeof res.then === 'function') {
          return res.then((instantiated) => {
            const instance =
              instantiated && instantiated.instance ? instantiated.instance : instantiated;
            bindExportedMemoryIfNeeded(imports, instance);
            return instantiated;
          });
        }
        return res;
      };
      wasmNs.instantiate = WrappedInstantiate;
    }

    let WrappedInstantiateStreaming = null;
    if (OriginalInstantiateStreaming && resolveSharedModule) {
      WrappedInstantiateStreaming = function wrappedWasmInstantiateStreaming(source, imports) {
        return Promise.resolve(source).then((resp) => {
          const cachedMod = resolveCachedModuleFromResponse(resp);
          if (cachedMod) {
            cancelResponseBodyQuietly(resp);
            const patchedImports =
              imports && typeof imports === 'object'
                ? patchPthreadWasmImports(cachedMod, imports, wasmNs, hostImports, hostEnv)
                : imports;
            if (OriginalInstantiate) {
              return OriginalInstantiate.call(wasmNs, cachedMod, patchedImports).then((instance) => {
                bindExportedMemoryIfNeeded(imports, instance);
                return { instance, module: cachedMod };
              });
            }
            const instance = new OriginalInstance(cachedMod, patchedImports);
            bindExportedMemoryIfNeeded(imports, instance);
            return { instance, module: cachedMod };
          }
          const patchedImports =
            imports && typeof imports === 'object'
              ? patchPthreadWasmImports(null, imports, wasmNs, hostImports, hostEnv)
              : imports;
          return OriginalInstantiateStreaming.call(wasmNs, Promise.resolve(resp), patchedImports).then(
            (instantiated) => {
              const instance =
                instantiated && instantiated.instance ? instantiated.instance : instantiated;
              bindExportedMemoryIfNeeded(imports, instance);
              return instantiated;
            },
          );
        });
      };
      wasmNs.instantiateStreaming = WrappedInstantiateStreaming;
    }

    let restored = false;
    return function restorePthreadHostImportShim() {
      if (restored) {
        return;
      }
      restored = true;
      if (wasmNs.Instance === WrappedInstance) {
        wasmNs.Instance = OriginalInstance;
      }
      if (OriginalInstantiate && wasmNs.instantiate === WrappedInstantiate) {
        wasmNs.instantiate = OriginalInstantiate;
      }
      if (OriginalInstantiateStreaming && wasmNs.instantiateStreaming === WrappedInstantiateStreaming) {
        wasmNs.instantiateStreaming = OriginalInstantiateStreaming;
      }
      if (restoreSharedShim) {
        restoreSharedShim();
      }
    };
  }

  /**
   * Bootstrap an Emscripten `em-pthread` worker spawned via `new Worker(self.location.href, { name: "em-pthread" })`:
   * - Sends `host_log`, side-module progress, and `host_wgpu_submit` batches over a dedicated
   *   send-only `MessagePort` transferred from the coordinator at spawn (`__playgta6_tx_port`),
   *   eliminating per-message `BroadcastChannel` construction/close overhead and cross-pthread fan-out.
   * - Falls back gracefully to short-lived send-only `BroadcastChannel` instances when no `MessagePort`
   *   is available or if the port is detached/closed.
   * - Acquires `httpfsMailboxSab` via `Worker.postMessage` or temporary `BroadcastChannel('playgta6-httpfs-sab')` (closed immediately once SAB arrives) so pthreads can call `host_httpfs_*` without keeping any open BroadcastChannels.
   * - Configures side-module `locateFile` resolution against `dist/` for `guest_part_*.wasm`.
   * - Installs the `WebAssembly.Instance` host-import shim BEFORE `importScripts(runtimeScriptUrl)`.
   */
  function bootstrapEmscriptenPthreadWorker(options = {}) {
    const scope =
      options.scope ||
      (typeof self !== 'undefined' ? self : typeof globalThis !== 'undefined' ? globalThis : null);
    const importScriptsFn =
      typeof options.importScriptsFn === 'function'
        ? options.importScriptsFn
        : typeof importScripts === 'function'
          ? importScripts
          : null;
    const runtimeScriptUrl =
      typeof options.runtimeScriptUrl === 'string' && options.runtimeScriptUrl.trim().length > 0
        ? options.runtimeScriptUrl.trim()
        : DEFAULT_RUNTIME_SCRIPT_RELATIVE;
    const scopeLocationHref =
      typeof options.locationHref === 'string' && options.locationHref.trim().length > 0
        ? options.locationHref.trim()
        : scope && scope.location && typeof scope.location.href === 'string'
          ? scope.location.href
          : '';
    const resolvedRuntimeScriptUrl = resolveRuntimeScriptUrl(
      runtimeScriptUrl === DEFAULT_RUNTIME_SCRIPT_RELATIVE ? undefined : runtimeScriptUrl,
      scopeLocationHref,
    );
    const BroadcastChannelCtor =
      options.BroadcastChannelCtor !== undefined
        ? options.BroadcastChannelCtor
        : scope && typeof scope.BroadcastChannel === 'function'
          ? scope.BroadcastChannel
          : typeof BroadcastChannel === 'function'
            ? BroadcastChannel
            : null;
    const mailboxApi =
      options.httpfsMailboxApi !== undefined
        ? options.httpfsMailboxApi
        : (scope && scope.PlayGta6HttpfsMailbox) ||
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6HttpfsMailbox) ||
          null;

    let txPort = null;
    let txPortClosed = false;
    let txPortRecycleArmed = false;
    const cmdBufferPool = createWarmCmdBufferPool();

    const onTxPortMessage = (ev) => {
      const msg = ev && ev.data !== undefined ? ev.data : ev;
      if (
        msg &&
        typeof msg === 'object' &&
        msg.type === PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER &&
        msg.cmdBuffer
      ) {
        cmdBufferPool.recycle(msg.cmdBuffer);
      }
    };

    const armTxPortRecycle = (port) => {
      if (!port || txPortRecycleArmed) {
        return;
      }
      txPortRecycleArmed = true;
      try {
        port.onmessage = onTxPortMessage;
      } catch {
        // Non-fatal if a mock port exposes read-only onmessage.
      }
      if (typeof port.unref === 'function') {
        try {
          port.unref();
        } catch {
          // Ignore unref failures on non-Node MessagePort implementations.
        }
      }
    };

    const closeTxPort = () => {
      const port = txPort;
      txPort = null;
      txPortClosed = true;
      if (port && txPortRecycleArmed) {
        try {
          port.onmessage = null;
        } catch {
          // Ignore errors clearing MessagePort handler.
        }
      }
      txPortRecycleArmed = false;
      closeMessagePort(port);
    };

    const attachTxPort = (port) => {
      if (!port || typeof port.postMessage !== 'function') {
        return false;
      }
      if (txPort === port) {
        txPortClosed = false;
        return true;
      }
      if (txPort && txPort !== port) {
        if (txPortRecycleArmed) {
          try {
            txPort.onmessage = null;
          } catch {
            // Ignore errors clearing previous MessagePort handler.
          }
        }
        closeMessagePort(txPort);
      }
      txPort = port;
      txPortClosed = false;
      txPortRecycleArmed = false;
      return true;
    };

    if (options.txPort) {
      attachTxPort(options.txPort);
    }

    let lastPthreadFaultRecord = null;
    const pthreadConsoleObj =
      options.console && typeof options.console.error === 'function'
        ? options.console
        : scope && scope.console && typeof scope.console.error === 'function'
          ? scope.console
          : typeof console !== 'undefined'
            ? console
            : null;
    const pthreadWorkerName =
      scope && typeof scope.name === 'string' && scope.name.length > 0
        ? scope.name
        : EMSCRIPTEN_PTHREAD_WORKER_NAME;

    const pthreadReport = (label) => {
      const payload = { label };
      if (isFaultRecordLine(label)) {
        const faultRecord = parseFaultRecordLine(label);
        if (faultRecord) {
          lastPthreadFaultRecord = faultRecord;
          if (scope && typeof scope === 'object') {
            try {
              scope.__playgta6LastFaultRecord = cloneFaultRecord(faultRecord);
            } catch {
              // Ignore non-writable scope property.
            }
          }
        }
        // Emit synchronously to console.error BEFORE std::abort() can tear down the pthread worker
        // so Chrome CDP captures the complete [fault-record] line even if IPC ports close immediately.
        emitFaultRecordConsoleError(label, pthreadConsoleObj);
        // Deliver directly over BroadcastChannel('game-progress') so main-thread BootTracer receives
        // [fault-record] immediately even if coordinator txPort is closed on worker error/abort.
        const broadcastSent = postBroadcastOnce(
          BroadcastChannelCtor,
          PROGRESS_CHANNEL_NAME,
          payload,
        );
        let txSent = false;
        if (txPort && !txPortClosed) {
          try {
            txPort.postMessage({
              type: PTHREAD_TX_MSG_FAULT_RECORD,
              faultRecord: faultRecord ? cloneFaultRecord(faultRecord) : null,
              label,
              rawLine: label,
              workerName: pthreadWorkerName,
              broadcastSent,
              consoleEmitted: true,
            });
            txSent = true;
          } catch {
            closeTxPort();
          }
        }
        return broadcastSent || txSent;
      }
      if (txPort && !txPortClosed) {
        try {
          txPort.postMessage({ type: PTHREAD_TX_MSG_PROGRESS, payload });
          return true;
        } catch {
          closeTxPort();
        }
      }
      return postBroadcastOnce(BroadcastChannelCtor, PROGRESS_CHANNEL_NAME, payload);
    };

    const pthreadLocateFile = createRuntimeLocateFile(
      resolvedRuntimeScriptUrl,
      options.locateFileBase,
      {
        reportFn: pthreadReport,
        sideModuleNames: sanitizeSideModuleUrls(options.sideModuleUrls),
      },
    );

    // Ensure Emscripten's pthread bootstrap resolves side modules (`guest_part_*.wasm`)
    // relative to `dist/` even if the worker's `self.location.href` is `loader.js`.
    let installedScopeModule = false;
    let installedLocateFileOnModule = false;
    let installedMainScriptOnModule = false;
    if (scope && typeof scope === 'object') {
      if (!scope.Module || typeof scope.Module !== 'object') {
        scope.Module = {
          locateFile: pthreadLocateFile,
          mainScriptUrlOrBlob: resolvedRuntimeScriptUrl,
        };
        installedScopeModule = true;
      } else {
        if (typeof scope.Module.locateFile !== 'function') {
          scope.Module.locateFile = pthreadLocateFile;
          installedLocateFileOnModule = true;
        }
        if (!scope.Module.mainScriptUrlOrBlob) {
          scope.Module.mainScriptUrlOrBlob = resolvedRuntimeScriptUrl;
          installedMainScriptOnModule = true;
        }
      }
    }

    let pthreadHttpfsClient = null;
    let attachedHttpfsSab = null;
    let attachedHttpfsSabs = null;
    let attachedHttpfsPreferredLane = 0;
    let httpfsChannel = null;

    // W371 (#1077): Track precompiled WebAssembly.Module side modules delivered via CMD_LOAD
    // or options so pthreads reuse compiled modules without ever re-fetching or re-compiling.
    const pthreadSharedModulesByName = new Map();
    const pthreadSharedModulesList = [];
    const pthreadSharedModulesSet = new Set();
    let pthreadSharedModuleHits = 0;
    let pthreadSharedModuleDirectHits = 0;
    let pthreadSharedModuleMisses = 0;

    const normalizeSharedModuleName = (rawName) => {
      if (typeof rawName !== 'string' || rawName.length === 0) {
        return '';
      }
      const base = extractWasmBasename(rawName) || rawName.trim();
      return base.toLowerCase();
    };

    const registerPthreadSharedModules = (modules, names) => {
      const targetWasmNs =
        scope && scope.WebAssembly
          ? scope.WebAssembly
          : typeof globalThis !== 'undefined' && globalThis.WebAssembly
            ? globalThis.WebAssembly
            : null;
      if (modules && typeof modules === 'object' && !Array.isArray(modules)) {
        scrubEmscriptenModuleWireBytes(modules, { wasmApi: targetWasmNs, recordTelemetry: false, mapLike: true });
        if (modules instanceof Map) {
          modules.forEach((rawEntry, key) => {
            const mod = isCompiledWasmModule(rawEntry, targetWasmNs)
              ? rawEntry
              : rawEntry && typeof rawEntry === 'object' && isCompiledWasmModule(rawEntry.module, targetWasmNs)
                ? rawEntry.module
                : null;
            if (mod) {
              const norm = normalizeSharedModuleName(String(key));
              if (norm) {
                pthreadSharedModulesByName.set(norm, mod);
              }
              if (!pthreadSharedModulesSet.has(mod)) {
                pthreadSharedModulesSet.add(mod);
                pthreadSharedModulesList.push(mod);
              }
            }
          });
        } else {
          for (const key in modules) {
            if (!Object.prototype.hasOwnProperty.call(modules, key)) continue;
            const rawEntry = modules[key];
            const mod = isCompiledWasmModule(rawEntry, targetWasmNs)
              ? rawEntry
              : rawEntry && typeof rawEntry === 'object' && isCompiledWasmModule(rawEntry.module, targetWasmNs)
                ? rawEntry.module
                : null;
            if (mod) {
              const norm = normalizeSharedModuleName(key);
              if (norm) {
                pthreadSharedModulesByName.set(norm, mod);
              }
              if (!pthreadSharedModulesSet.has(mod)) {
                pthreadSharedModulesSet.add(mod);
                pthreadSharedModulesList.push(mod);
              }
            }
          }
        }
      } else if (Array.isArray(modules)) {
        stripWireBytesFromSharedModules(modules, { wasmApi: targetWasmNs, recordTelemetry: false });
        scrubEmscriptenModuleWireBytes(modules, { wasmApi: targetWasmNs, recordTelemetry: false });
        for (let i = 0; i < modules.length; i += 1) {
          const rawEntry = modules[i];
          const mod = isCompiledWasmModule(rawEntry, targetWasmNs)
            ? rawEntry
            : rawEntry && typeof rawEntry === 'object' && isCompiledWasmModule(rawEntry.module, targetWasmNs)
              ? rawEntry.module
              : null;
          if (!mod) {
            continue;
          }
          if (!pthreadSharedModulesSet.has(mod)) {
            pthreadSharedModulesSet.add(mod);
            pthreadSharedModulesList.push(mod);
          }
          const rawName =
            Array.isArray(names) && typeof names[i] === 'string'
              ? names[i]
              : rawEntry && typeof rawEntry === 'object' && typeof rawEntry.name === 'string'
                ? rawEntry.name
                : '';
          const norm = normalizeSharedModuleName(rawName);
          if (norm) {
            pthreadSharedModulesByName.set(norm, mod);
          }
        }
      }
      if (
        scope &&
        scope.Module &&
        typeof scope.Module === 'object' &&
        pthreadSharedModulesList.length > 0
      ) {
        const curShared = scope.Module.sharedModules;
        const curIsDict = Boolean(
          curShared && typeof curShared === 'object' && !Array.isArray(curShared),
        );
        const incomingIsDict = Boolean(
          modules &&
            typeof modules === 'object' &&
            !Array.isArray(modules) &&
            !(modules instanceof Map),
        );
        if (curIsDict || incomingIsDict) {
          const targetDict = curIsDict ? curShared : (scope.Module.sharedModules = {});
          pthreadSharedModulesByName.forEach((m, k) => {
            if (!targetDict[k]) {
              targetDict[k] = m;
            }
          });
        } else if (
          !Array.isArray(curShared) ||
          curShared.length < pthreadSharedModulesList.length
        ) {
          scope.Module.sharedModules = pthreadSharedModulesList.slice();
        }
      }
    };

    if (options.sharedModulesByName) {
      registerPthreadSharedModules(options.sharedModulesByName);
    }
    if (Array.isArray(options.sharedModules)) {
      registerPthreadSharedModules(options.sharedModules, options.sharedModuleNames);
    }

    const closeHttpfsChannel = () => {
      const ch = httpfsChannel;
      httpfsChannel = null;
      if (!ch) {
        return;
      }
      try {
        ch.onmessage = null;
      } catch {
        // Ignore errors clearing BroadcastChannel message handler.
      }
      closeBroadcastChannel(ch);
    };

    const notifyPthreadGpuRingDrain = (info) => {
      if (!txPort || txPortClosed) {
        return;
      }
      const msg =
        info && info.hasPresent === true
          ? { type: PTHREAD_TX_MSG_WGPU_RING_DRAIN, hasPresent: true }
          : { type: PTHREAD_TX_MSG_WGPU_RING_DRAIN };
      try {
        txPort.postMessage(msg);
      } catch {
        closeTxPort();
      }
    };

    const hostImports = createHostImports({
      log: (msg) => pthreadReport(`[wasm] ${msg}`),
      report: () => {},
      cmdBufferPool,
      gpuRing: options.gpuRing || options.gpuRingSab || null,
      gpuRingLockSab: options.gpuRingLockSab || null,
      onSabRingDrainNeeded: notifyPthreadGpuRingDrain,
      sabRingWaitStepMs: options.sabRingWaitStepMs,
      sabRingWaitDeadlineMs: options.sabRingWaitDeadlineMs,
      maxSingleSubmitBytes:
        Number.isInteger(options.maxSingleSubmitBytes) && options.maxSingleSubmitBytes >= 0
          ? options.maxSingleSubmitBytes
          : WGPU_CMD_PROACTIVE_SPLIT_BYTES,
      onWgpuSubmitOom: (detail) => {
        if (detail && !detail.recovered) {
          const reasonSuffix = detail.reason ? ` reason=${detail.reason}` : '';
          pthreadReport(
            `[wgpu-submit-oom] dropped bytes=${detail.byteLength} chunks=${detail.chunks} droppedBytes=${detail.droppedBytes} wasmMemBytes=${detail.wasmMemBytes}${reasonSuffix}`,
          );
        }
      },
      wgpuSubmit: (bytes, meta) => {
        const hasRecyclableMeta = Boolean(
          meta &&
            meta.recycleBuffer === true &&
            isTransferableArrayBuffer(meta.cmdBuffer) &&
            typeof meta.byteLength === 'number' &&
            cmdBufferPool.isEligibleSize(meta.cmdBuffer.byteLength),
        );
        const cmdBuffer = hasRecyclableMeta ? meta.cmdBuffer : toTransferableArrayBuffer(bytes);
        if (!cmdBuffer) {
          return;
        }
        if (txPort && !txPortClosed) {
          if (hasRecyclableMeta) {
            armTxPortRecycle(txPort);
          }
          const msg = hasRecyclableMeta
            ? {
                type: PTHREAD_TX_MSG_WGPU_SUBMIT,
                cmdBuffer,
                byteLength: meta.byteLength,
                recycleBuffer: true,
              }
            : { type: PTHREAD_TX_MSG_WGPU_SUBMIT, cmdBuffer };
          try {
            txPort.postMessage(msg, [cmdBuffer]);
            return;
          } catch {
            closeTxPort();
          }
        }
        if (typeof BroadcastChannelCtor !== 'function') {
          return;
        }
        const bcMsg = hasRecyclableMeta
          ? {
              type: PTHREAD_TX_MSG_WGPU_SUBMIT,
              cmdBuffer,
              byteLength: meta.byteLength,
            }
          : {
              type: PTHREAD_TX_MSG_WGPU_SUBMIT,
              cmdBuffer,
            };
        postBroadcastOnce(BroadcastChannelCtor, PTHREAD_WGPU_CHANNEL_NAME, bcMsg);
      },
      getHttpfsClient: () => pthreadHttpfsClient,
    });

    const sameSabArray = (a, b) => {
      if (a === b) return true;
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
      for (let i = 0; i < a.length; i += 1) {
        if (a[i] !== b[i]) return false;
      }
      return true;
    };

    const normalizePreferredLaneIndex = (raw, count, fallbackSab, sabs) => {
      if (count <= 1) {
        return 0;
      }
      if (typeof raw === 'number' && Number.isFinite(raw)) {
        const n = Math.floor(raw);
        return ((n % count) + count) % count;
      }
      if (fallbackSab && Array.isArray(sabs)) {
        const found = sabs.indexOf(fallbackSab);
        if (found >= 0) {
          return found;
        }
      }
      return 0;
    };

    const attachHttpfsSab = (sabOrSabs, laneOpt) => {
      if (!sabOrSabs || !mailboxApi) {
        return false;
      }
      const hasPoolCtor = typeof mailboxApi.HttpfsMailboxSyncPoolClient === 'function';
      const hasClientCtor = typeof mailboxApi.HttpfsMailboxClient === 'function';
      if (!hasPoolCtor && !hasClientCtor) {
        return false;
      }

      let poolSabs = null;
      let primarySab = null;
      let preferredLane =
        typeof laneOpt === 'number'
          ? laneOpt
          : laneOpt && typeof laneOpt === 'object'
            ? laneOpt.preferredLane
            : undefined;
      const hintSab =
        laneOpt && typeof laneOpt === 'object' && laneOpt.preferredSab
          ? laneOpt.preferredSab
          : null;

      if (Array.isArray(sabOrSabs)) {
        const valid = [];
        for (let i = 0; i < sabOrSabs.length; i += 1) {
          if (sabOrSabs[i]) {
            valid.push(sabOrSabs[i]);
          }
        }
        if (valid.length === 0) {
          return false;
        }
        if (valid.length > 1) {
          poolSabs = valid;
          preferredLane = normalizePreferredLaneIndex(preferredLane, valid.length, hintSab, valid);
          primarySab = valid[preferredLane];
        } else {
          primarySab = valid[0];
          preferredLane = 0;
        }
      } else {
        primarySab = sabOrSabs;
        preferredLane = 0;
      }

      if (pthreadHttpfsClient) {
        if (poolSabs) {
          if (
            attachedHttpfsSabs &&
            sameSabArray(attachedHttpfsSabs, poolSabs) &&
            attachedHttpfsPreferredLane === preferredLane
          ) {
            closeHttpfsChannel();
            return true;
          }
        } else if (!attachedHttpfsSabs && attachedHttpfsSab === primarySab) {
          closeHttpfsChannel();
          return true;
        } else if (attachedHttpfsSabs) {
          // Already attached to a multi-lane pool; ignore late single-SAB broadcasts.
          closeHttpfsChannel();
          return true;
        }
      }

      try {
        let nextClient = null;
        let nextPoolSabs = null;
        let nextPreferredLane = 0;
        if (poolSabs) {
          if (hasPoolCtor) {
            nextClient = new mailboxApi.HttpfsMailboxSyncPoolClient(poolSabs, {
              preferredLane,
            });
            nextPoolSabs = poolSabs;
            nextPreferredLane = preferredLane;
          } else if (hasClientCtor && mailboxApi.HttpfsMailboxClient.supportsLanePool === true) {
            nextClient = new mailboxApi.HttpfsMailboxClient(poolSabs, {
              preferredLane,
            });
            nextPoolSabs = poolSabs;
            nextPreferredLane = preferredLane;
          } else if (hasClientCtor) {
            // Single-SAB fallback for legacy or mock HttpfsMailboxClient implementations.
            nextClient = new mailboxApi.HttpfsMailboxClient(primarySab);
          }
        } else if (hasClientCtor) {
          nextClient = new mailboxApi.HttpfsMailboxClient(primarySab);
        } else if (hasPoolCtor) {
          nextClient = new mailboxApi.HttpfsMailboxSyncPoolClient([primarySab], {
            preferredLane: 0,
          });
        }
        if (!nextClient) {
          return false;
        }
        if (pthreadHttpfsClient && typeof pthreadHttpfsClient.destroy === 'function') {
          try {
            pthreadHttpfsClient.destroy();
          } catch {
            // Ignore cleanup errors on superseded client.
          }
        }
        pthreadHttpfsClient = nextClient;
        attachedHttpfsSab = primarySab;
        attachedHttpfsSabs = nextPoolSabs;
        attachedHttpfsPreferredLane = nextPreferredLane;
        hostImports.setHttpfsClient(pthreadHttpfsClient);
        closeHttpfsChannel();
        return true;
      } catch {
        return false;
      }
    };

    if (Array.isArray(options.httpfsMailboxSabs) && options.httpfsMailboxSabs.length > 0) {
      attachHttpfsSab(options.httpfsMailboxSabs, {
        preferredLane:
          options.httpfsPreferredLane !== undefined
            ? options.httpfsPreferredLane
            : options.httpfsMailboxLane,
        preferredSab: options.httpfsMailboxSab || null,
      });
    } else if (options.httpfsMailboxSab) {
      attachHttpfsSab(options.httpfsMailboxSab);
    }

    const onPthreadBootstrapMessage = (ev) => {
      const msg = ev && ev.data;
      if (!msg || typeof msg !== 'object') {
        return;
      }
      let handled = false;
      const incomingHttpfsSabs =
        Array.isArray(msg.__playgta6_httpfs_sabs) && msg.__playgta6_httpfs_sabs.length > 0
          ? msg.__playgta6_httpfs_sabs
          : null;
      const incomingHttpfsSab = msg.__playgta6_httpfs_lane_sab || msg.__playgta6_httpfs_sab;
      if (incomingHttpfsSabs) {
        attachHttpfsSab(incomingHttpfsSabs, {
          preferredLane: msg.__playgta6_httpfs_lane,
          preferredSab: incomingHttpfsSab || null,
        });
        handled = true;
      } else if (incomingHttpfsSab) {
        attachHttpfsSab(incomingHttpfsSab);
        handled = true;
      }
      if (msg.__playgta6_tx_port) {
        attachTxPort(msg.__playgta6_tx_port);
        handled = true;
      }
      if (msg.__playgta6_gpu_ring_sab) {
        hostImports.setGpuRing(
          msg.__playgta6_gpu_ring_sab,
          msg.__playgta6_gpu_ring_lock_sab || null,
        );
        handled = true;
      }
      if (msg.__playgta6_shared_modules) {
        registerPthreadSharedModules(
          msg.__playgta6_shared_modules,
          msg.__playgta6_shared_module_names,
        );
        handled = true;
      }
      if (msg.__playgta6_shared_modules_by_name) {
        registerPthreadSharedModules(msg.__playgta6_shared_modules_by_name);
        handled = true;
      }
      // Passively observe sharedModules / sharedModulesByName WITHOUT stopping propagation
      // so Emscripten's own pthread message handler still receives CMD_LOAD intact.
      if (msg.sharedModules || msg.sharedModulesByName) {
        let inferredNames = msg.__playgta6_shared_module_names;
        if (
          (!Array.isArray(inferredNames) || inferredNames.length === 0) &&
          Array.isArray(msg.sharedModules)
        ) {
          const dynLibs = Array.isArray(msg.dynamicLibraries)
            ? msg.dynamicLibraries
            : scope && scope.Module && Array.isArray(scope.Module.dynamicLibraries)
              ? scope.Module.dynamicLibraries
              : null;
          if (dynLibs && dynLibs.length === msg.sharedModules.length) {
            inferredNames = dynLibs;
          }
        }
        if (msg.sharedModules) {
          registerPthreadSharedModules(msg.sharedModules, inferredNames);
        }
        if (msg.sharedModulesByName) {
          registerPthreadSharedModules(msg.sharedModulesByName);
        }
      }
      if (isPthreadLoadMessage(msg)) {
        if (msg.guestModuleBytes || msg.sideModuleBytes || msg.preloadedBuffers) {
          scrubEmscriptenModuleWireBytes(msg, { recordTelemetry: false });
        }
      }
      if (handled && typeof ev.stopImmediatePropagation === 'function') {
        ev.stopImmediatePropagation();
      }
    };

    let installedBootstrapMessageListener = false;
    if (scope && typeof scope.addEventListener === 'function') {
      scope.addEventListener('message', onPthreadBootstrapMessage);
      installedBootstrapMessageListener = true;
    }

    const onPthreadUnhandledRejection = (ev) => {
      const info = formatPthreadWorkerErrorEvent(
        ev && ev.reason !== undefined ? ev.reason : ev,
        pthreadWorkerName,
        {
          sharedModuleCount: pthreadSharedModulesByName.size,
          sharedModuleHits: pthreadSharedModuleHits,
          sharedModuleMisses: pthreadSharedModuleMisses,
          wasmMemoryBytes: readLiveWasmMemoryBytes(scope, hostImports),
        },
      );
      const line = `[pthread-unhandledrejection] ${info.formatted}`;
      emitFaultRecordConsoleError(line, pthreadConsoleObj);
      pthreadReport(line);
    };
    let installedUnhandledRejectionListener = false;
    if (scope && typeof scope.addEventListener === 'function') {
      try {
        scope.addEventListener('unhandledrejection', onPthreadUnhandledRejection);
        installedUnhandledRejectionListener = true;
      } catch {
        // Ignore runtimes where unhandledrejection listener cannot be attached.
      }
    }

    const canAttachHttpfs = Boolean(
      mailboxApi &&
        (typeof mailboxApi.HttpfsMailboxClient === 'function' ||
          typeof mailboxApi.HttpfsMailboxSyncPoolClient === 'function'),
    );
    if (!attachedHttpfsSab && canAttachHttpfs) {
      httpfsChannel = tryOpenBroadcastChannel(
        BroadcastChannelCtor,
        PTHREAD_HTTPFS_SAB_CHANNEL_NAME,
      );
      if (httpfsChannel) {
        httpfsChannel.onmessage = (ev) => {
          const msg = ev && ev.data;
          if (msg && msg.type === 'httpfs-sab') {
            if (Array.isArray(msg.sabs) && msg.sabs.length > 0) {
              attachHttpfsSab(msg.sabs, {
                preferredLane: msg.lane,
                preferredSab: msg.sab || null,
              });
            } else if (msg.sab) {
              attachHttpfsSab(msg.sab);
            }
          }
        };
        try {
          if (typeof httpfsChannel.postMessage === 'function') {
            httpfsChannel.postMessage({ type: 'request-httpfs-sab' });
          }
        } catch {
          // Ignore runtimes where BroadcastChannel messaging is restricted.
        }
      }
    }

    const wasmTargetScope =
      scope && scope.WebAssembly
        ? scope
        : typeof globalThis !== 'undefined' && globalThis.WebAssembly
          ? globalThis
          : scope;
    const resolvePthreadSharedModule = (urlOrName) => {
      const key = normalizeSharedModuleName(urlOrName);
      if (!key) {
        return null;
      }
      const hit = pthreadSharedModulesByName.get(key) || null;
      if (hit) {
        pthreadSharedModuleHits += 1;
      }
      return hit;
    };
    const recordDirectSharedModuleHit = (mod) => {
      if (mod && pthreadSharedModulesSet.has(mod)) {
        pthreadSharedModuleDirectHits += 1;
        pthreadSharedModuleHits += 1;
        return true;
      }
      return false;
    };
    const restoreWasmInstance = installPthreadHostImportShim(wasmTargetScope, hostImports, {
      fetchScope: scope,
      resolveSharedModule: resolvePthreadSharedModule,
      onSharedModuleInstantiated: recordDirectSharedModuleHit,
      onSharedModuleMiss: () => {
        pthreadSharedModuleMisses += 1;
      },
    });

    if (importScriptsFn) {
      importScriptsFn(runtimeScriptUrl);
    }

    return {
      hostImports,
      locateFile: pthreadLocateFile,
      runtimeScriptUrl: resolvedRuntimeScriptUrl,
      restoreWasmInstance,
      attachHttpfsSab,
      hasHttpfsSab: () => Boolean(pthreadHttpfsClient),
      getHttpfsSab: () => attachedHttpfsSab,
      getHttpfsSabs: () =>
        attachedHttpfsSabs
          ? attachedHttpfsSabs.slice()
          : attachedHttpfsSab
            ? [attachedHttpfsSab]
            : [],
      getHttpfsClient: () => pthreadHttpfsClient,
      attachTxPort,
      hasTxPort: () => Boolean(txPort && !txPortClosed),
      attachGpuRing: (ringOrSab, lockSab) => hostImports.setGpuRing(ringOrSab, lockSab),
      hasGpuRing: () => Boolean(hostImports.getGpuRing()),
      getLastFaultRecord: () => (lastPthreadFaultRecord ? cloneFaultRecord(lastPthreadFaultRecord) : null),
      getSharedModules: () => pthreadSharedModulesList.slice(),
      getSharedModuleByName: (name) =>
        pthreadSharedModulesByName.get(normalizeSharedModuleName(name)) || null,
      getSharedModuleHits: () => pthreadSharedModuleHits,
      getSharedModuleDirectHits: () => pthreadSharedModuleDirectHits,
      getSharedModuleMisses: () => pthreadSharedModuleMisses,
      getWgpuSubmitStats: () => hostImports.getWgpuSubmitStats(),
      cmdBufferPool,
      fallbackChunkPool: hostImports.fallbackChunkPool,
      channels: {
        progress: null,
        wgpu: null,
        get httpfs() {
          return httpfsChannel;
        },
        get txPort() {
          return txPort;
        },
      },
      cleanup() {
        restoreWasmInstance();
        closeTxPort();
        cmdBufferPool.clear();
        if (hostImports && hostImports.fallbackChunkPool) hostImports.fallbackChunkPool.clear();
        if (hostImports && typeof hostImports.setGpuRing === 'function') hostImports.setGpuRing(null);
        pthreadSharedModulesByName.clear();
        pthreadSharedModulesSet.clear();
        pthreadSharedModulesList.length = 0;
        if (pthreadHttpfsClient && typeof pthreadHttpfsClient.destroy === 'function') {
          try {
            pthreadHttpfsClient.destroy();
          } catch {
            // Ignore cleanup errors on HTTPFS mailbox client.
          }
        }
        attachedHttpfsSab = null;
        attachedHttpfsSabs = null;
        attachedHttpfsPreferredLane = 0;
        pthreadHttpfsClient = null;
        if (hostImports && typeof hostImports.setHttpfsClient === 'function') {
          hostImports.setHttpfsClient(null);
        }
        if (
          installedBootstrapMessageListener &&
          scope &&
          typeof scope.removeEventListener === 'function'
        ) {
          try {
            scope.removeEventListener('message', onPthreadBootstrapMessage);
          } catch {
            // Ignore removeEventListener errors during cleanup.
          }
          installedBootstrapMessageListener = false;
        }
        if (
          installedUnhandledRejectionListener &&
          scope &&
          typeof scope.removeEventListener === 'function'
        ) {
          try {
            scope.removeEventListener('unhandledrejection', onPthreadUnhandledRejection);
          } catch {
            // Ignore removeEventListener errors during cleanup.
          }
          installedUnhandledRejectionListener = false;
        }
        if (scope && typeof scope === 'object') {
          if (installedScopeModule) {
            delete scope.Module;
          } else if (scope.Module && typeof scope.Module === 'object') {
            if (installedLocateFileOnModule && scope.Module.locateFile === pthreadLocateFile) {
              delete scope.Module.locateFile;
            }
            if (
              installedMainScriptOnModule &&
              scope.Module.mainScriptUrlOrBlob === resolvedRuntimeScriptUrl
            ) {
              delete scope.Module.mainScriptUrlOrBlob;
            }
          }
        }
        closeHttpfsChannel();
      },
    };
  }

  // ---------------------------------------------------------------------------
  // Runtime export inspection & indirect function table ABI helpers
  // ---------------------------------------------------------------------------
  /**
   * Inspect a Wasm runtime module's exports cleanly without expecting or invoking `_main` (#663).
   * Reports whether `_main` is exported and which fast-boot exports are present.
   */
  function inspectRuntimeExports(mod) {
    if (!mod || typeof mod !== 'object') {
      return {
        hasMain: false,
        hasCallMain: false,
        fastBootExports: [],
        mode: 'fast-boot',
      };
    }
    const hasFn = (name) => {
      const prefixed = `_${name}`;
      return Boolean(
        typeof mod[prefixed] === 'function' ||
          typeof mod[name] === 'function' ||
          (mod.wasmExports &&
            (typeof mod.wasmExports[name] === 'function' ||
              typeof mod.wasmExports[prefixed] === 'function')) ||
          (mod.asm &&
            (typeof mod.asm[name] === 'function' || typeof mod.asm[prefixed] === 'function')),
      );
    };
    const hasMain = hasFn('main');
    const hasCallMain = typeof mod.callMain === 'function';
    const fastBootExports = [];
    for (let i = 0; i < FAST_BOOT_EXPORT_NAMES.length; i += 1) {
      const exportName = FAST_BOOT_EXPORT_NAMES[i];
      if (hasFn(exportName)) {
        fastBootExports.push(exportName);
      }
    }
    return {
      hasMain,
      hasCallMain,
      fastBootExports,
      mode: hasMain ? 'main' : 'fast-boot',
    };
  }

  function readWasmGlobalOrInt(raw) {
    if (raw === null || raw === undefined) {
      return null;
    }
    let inner = raw;
    let isGlobal = false;
    if (typeof inner === 'object' && 'value' in inner) {
      isGlobal = true;
      try {
        inner = inner.value;
      } catch {
        return null;
      }
    }
    if (typeof inner === 'bigint') {
      if (inner < 0n || inner > BigInt(Number.MAX_SAFE_INTEGER)) {
        return null;
      }
      return { value: Number(inner), isBigInt: true, isGlobal };
    }
    if (typeof inner === 'number' && Number.isFinite(inner) && inner >= 0) {
      return { value: Math.floor(inner), isBigInt: false, isGlobal };
    }
    return null;
  }

  /**
   * Audit `__indirect_function_table`, `__table_base`, and `GOT.func` imports cleanly across
   * asymmetric (384+ `GOT.func` dispatchers, table size >= 5103) and single-side-module collapsed
   * (0 `GOT.func`) builds, without mutating Emscripten lazy-stub `GOT.func` Proxies (#663).
   */
  function auditIndirectTableAndGotFunc(imports, manifestMetrics = null) {
    const env = imports && typeof imports === 'object' && imports.env && typeof imports.env === 'object'
      ? imports.env
      : null;
    const table = env
      ? env.__indirect_function_table || env.table || null
      : imports && typeof imports === 'object' && typeof imports.grow === 'function'
        ? imports
        : null;
    const rawTableLen = table && table.length !== undefined ? table.length : null;
    const tableLenInfo = readWasmGlobalOrInt(rawTableLen);
    const tableBaseInfo = env ? readWasmGlobalOrInt(env.__table_base) : null;

    let gotFuncOwnCount = 0;
    const gotNs =
      imports && typeof imports === 'object' && imports['GOT.func'] && typeof imports['GOT.func'] === 'object'
        ? imports['GOT.func']
        : imports &&
            typeof imports === 'object' &&
            imports.GOT &&
            typeof imports.GOT === 'object' &&
            imports.GOT.func &&
            typeof imports.GOT.func === 'object'
          ? imports.GOT.func
          : null;
    if (gotNs) {
      try {
        gotFuncOwnCount = Object.keys(gotNs).length;
      } catch {
        gotFuncOwnCount = 0;
      }
    }

    const metrics =
      manifestMetrics && typeof manifestMetrics === 'object' ? manifestMetrics : null;
    const manifestTableSize = metrics
      ? toOptionalNonNegativeInt(
          pickFirstDefined(metrics, ['totalTableSize', 'total_table_size', 'tableSize', 'table_size']),
        )
      : null;
    const manifestGotFuncCount = metrics
      ? toOptionalNonNegativeInt(
          pickFirstDefined(metrics, [
            'totalGotFuncImports',
            'total_got_func_imports',
            'gotFuncImports',
            'got_func_imports',
          ]),
        )
      : null;

    const gotFuncCount =
      manifestGotFuncCount !== null ? Math.max(manifestGotFuncCount, gotFuncOwnCount) : gotFuncOwnCount;
    const currentTableLength = tableLenInfo ? tableLenInfo.value : 0;
    const tableBase = tableBaseInfo ? tableBaseInfo.value : 0;
    const isTable64 = Boolean(
      (tableLenInfo && tableLenInfo.isBigInt) || (tableBaseInfo && tableBaseInfo.isBigInt),
    );
    const requiredTableSize = Math.max(
      manifestTableSize !== null ? manifestTableSize : 0,
      tableBase + gotFuncCount,
    );

    return {
      hasTable: Boolean(table && typeof table.grow === 'function'),
      currentTableLength,
      tableBase,
      gotFuncCount,
      manifestTableSize,
      manifestGotFuncCount,
      requiredTableSize,
      needsGrow: Boolean(table && typeof table.grow === 'function' && currentTableLength < requiredTableSize),
      isTable64,
    };
  }

  /**
   * Ensure `env.__indirect_function_table` has at least `requiredSlots` (with NO hardcoded cap)
   * so large tables (>= 5103+) and high `GOT.func` dispatcher counts (384+) or collapsed single
   * modules (0 `GOT.func`) never fail dynamic linking due to table exhaustion (#663).
   * Safely handles both Wasm32 (`number`) and Wasm64 (`BigInt` / `WebAssembly.Global`) indices.
   */
  function ensureIndirectFunctionTableCapacity(importsOrTable, requiredSlots = 0, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const isDirectTable = Boolean(
      importsOrTable &&
        typeof importsOrTable === 'object' &&
        typeof importsOrTable.grow === 'function' &&
        !importsOrTable.env,
    );
    const env =
      !isDirectTable &&
      importsOrTable &&
      typeof importsOrTable === 'object' &&
      importsOrTable.env &&
      typeof importsOrTable.env === 'object'
        ? importsOrTable.env
        : null;
    const table = isDirectTable
      ? importsOrTable
      : env
        ? env.__indirect_function_table || env.table || null
        : null;

    const audit = auditIndirectTableAndGotFunc(
      isDirectTable ? { env: { __indirect_function_table: table } } : importsOrTable,
      safeOpts.manifestMetrics || safeOpts.wasmMetrics || null,
    );

    const explicitSlots = toNonNegativeInt(requiredSlots, 0);
    const tableBaseOverride =
      safeOpts.tableBase !== undefined ? readWasmGlobalOrInt(safeOpts.tableBase) : null;
    const effectiveTableBase = tableBaseOverride ? tableBaseOverride.value : audit.tableBase;
    const gotFuncExtra = toNonNegativeInt(
      safeOpts.gotFuncCount !== undefined ? safeOpts.gotFuncCount : audit.gotFuncCount,
      0,
    );
    const headroom = toNonNegativeInt(safeOpts.headroom, 0);

    const targetLength = Math.max(
      audit.currentTableLength,
      audit.requiredTableSize,
      explicitSlots,
      effectiveTableBase + gotFuncExtra + headroom,
    );

    if (!table || typeof table.grow !== 'function') {
      return {
        grew: false,
        previousLength: audit.currentTableLength,
        currentLength: audit.currentTableLength,
        targetLength,
        tableBase: effectiveTableBase,
        gotFuncCount: gotFuncExtra,
        isTable64: audit.isTable64,
        error: null,
      };
    }

    const previousLength = audit.currentTableLength;
    if (previousLength >= targetLength) {
      return {
        grew: false,
        previousLength,
        currentLength: previousLength,
        targetLength,
        tableBase: effectiveTableBase,
        gotFuncCount: gotFuncExtra,
        isTable64: audit.isTable64,
        error: null,
      };
    }

    const delta = targetLength - previousLength;
    const growArg = typeof table.length === 'bigint' ? BigInt(delta) : delta;
    try {
      table.grow(growArg);
    } catch (err) {
      return {
        grew: false,
        previousLength,
        currentLength: readWasmGlobalOrInt(table.length)?.value ?? previousLength,
        targetLength,
        tableBase: effectiveTableBase,
        gotFuncCount: gotFuncExtra,
        isTable64: audit.isTable64,
        error: err instanceof Error ? err.message : String(err),
      };
    }

    const afterLen = readWasmGlobalOrInt(table.length)?.value ?? targetLength;
    return {
      grew: afterLen > previousLength,
      previousLength,
      currentLength: afterLen,
      targetLength,
      tableBase: effectiveTableBase,
      gotFuncCount: gotFuncExtra,
      isTable64: audit.isTable64,
      error: null,
    };
  }

  function extractMemoryFromImports(imports) {
    if (!imports || typeof imports !== 'object') {
      return null;
    }
    if (imports.env && imports.env.memory) {
      return imports.env.memory;
    }
    if (imports.a && imports.a.memory) {
      return imports.a.memory;
    }
    return null;
  }

  function mergeHostImportsIntoWasmImports(imports, hostEnv) {
    const merged = Object.assign({}, imports && typeof imports === 'object' ? imports : {});
    const baseEnv = merged.env && typeof merged.env === 'object' ? merged.env : {};
    merged.env = Object.assign({}, baseEnv, hostEnv || {});
    return merged;
  }

  function createInstantiateWasmHandler(options = {}) {
    const locateFile =
      typeof options.locateFile === 'function' ? options.locateFile : (f) => `dist/${f}`;
    const hostImports = options.hostImports || null;
    const reportFn = typeof options.reportFn === 'function' ? options.reportFn : report;
    const fetchFn =
      typeof options.fetchFn === 'function'
        ? options.fetchFn
        : typeof fetch === 'function'
          ? fetch
          : null;
    const wasmNs =
      options.wasmApi && typeof options.wasmApi === 'object'
        ? options.wasmApi
        : typeof WebAssembly !== 'undefined'
          ? WebAssembly
          : null;
    const precompiledModule = isCompiledWasmModule(options.wasmBinary, wasmNs)
      ? options.wasmBinary
      : null;
    // Hold raw wire bytes in a mutable slot (never captured by `finish`) and clear immediately
    // upon handing to `WebAssembly.instantiate` so the closure retains 0 wire bytes.
    let pendingWireBytes = precompiledModule ? null : options.wasmBinary || null;
    const initialWireInfo = pendingWireBytes ? getBinaryWireInfo(pendingWireBytes, wasmNs) : null;
    let pendingWireBytesLen =
      initialWireInfo && !initialWireInfo.isShared ? toNonNegativeInt(initialWireInfo.byteLength, 0) : 0;
    if (pendingWireBytesLen > 0) {
      adjustRetainedPendingWireBytes(pendingWireBytesLen);
    }
    const onError = typeof options.onError === 'function' ? options.onError : null;
    const onMemory = typeof options.onMemory === 'function' ? options.onMemory : null;
    const manifestWasmMetrics =
      options.wasmMetrics && typeof options.wasmMetrics === 'object' ? options.wasmMetrics : null;

    function releasePendingWireBytes() {
      if (!pendingWireBytes) {
        if (pendingWireBytesLen > 0) {
          adjustRetainedPendingWireBytes(-pendingWireBytesLen);
          pendingWireBytesLen = 0;
        }
        return 0;
      }
      const info = getBinaryWireInfo(pendingWireBytes, wasmNs);
      const len = info && !info.isShared ? toNonNegativeInt(info.byteLength, 0) : pendingWireBytesLen;
      pendingWireBytes = null;
      if (pendingWireBytesLen > 0) {
        adjustRetainedPendingWireBytes(-pendingWireBytesLen);
        pendingWireBytesLen = 0;
      }
      if (len > 0) {
        recordDroppedWasmWireBytes(len, 1);
      }
      return len;
    }

    function instantiateWasm(imports, receiveInstance) {
      loaderMark('runtime_wasm.instantiate_start');
      let instantiatePath = 'unknown';
      const importedMemory = extractMemoryFromImports(imports);
      if (importedMemory) {
        if (hostImports && typeof hostImports.setMemory === 'function') {
          hostImports.setMemory(importedMemory);
        }
        if (onMemory) {
          onMemory(importedMemory);
        }
      }

      // W371 (#663): When manifest metrics declare a large __indirect_function_table (e.g. >= 5103
      // with 384+ GOT.func dispatchers), grow an undersized imported table safely before linking.
      if (
        manifestWasmMetrics &&
        typeof manifestWasmMetrics.totalTableSize === 'number' &&
        manifestWasmMetrics.totalTableSize > 0 &&
        imports &&
        imports.env &&
        imports.env.__indirect_function_table
      ) {
        ensureIndirectFunctionTableCapacity(imports, manifestWasmMetrics.totalTableSize, {
          wasmMetrics: manifestWasmMetrics,
        });
      }

      const mergedImports = mergeHostImportsIntoWasmImports(
        imports,
        hostImports && hostImports.env ? hostImports.env : null,
      );

      const finish = (result) => {
        loaderMark('runtime_wasm.instantiate_end', { path: instantiatePath });
        const instance = result && result.instance ? result.instance : result;
        const mod =
          result && result.module
            ? result.module
            : precompiledModule || undefined;
        if (instance && instance.exports && instance.exports.memory) {
          if (hostImports && typeof hostImports.setMemory === 'function') {
            hostImports.setMemory(instance.exports.memory);
          }
          if (onMemory) {
            onMemory(instance.exports.memory);
          }
        }
        if (typeof receiveInstance === 'function') {
          receiveInstance(instance, mod);
        }
      };

      const handleFailure = (err) => {
        try {
          reportFn(`runtime wasm instantiation failed: ${err}`);
        } catch {
          // Progress channel failures must not mask instantiation errors.
        }
        if (onError) {
          try {
            onError(err);
          } catch {
            // Ignore secondary error hook exceptions.
          }
        }
      };

      const wasmUrl = locateFile('runtime.wasm');
      let instantiatePromise;
      if (precompiledModule) {
        instantiatePath = 'precompiled';
        instantiatePromise = wasmNs.instantiate(precompiledModule, mergedImports);
      } else if (pendingWireBytes) {
        instantiatePath = 'wire-bytes';
        let localWireBytes = pendingWireBytes;
        pendingWireBytes = null;
        if (pendingWireBytesLen > 0) {
          adjustRetainedPendingWireBytes(-pendingWireBytesLen);
          pendingWireBytesLen = 0;
        }
        const wireInfo = getBinaryWireInfo(localWireBytes, wasmNs);
        const wireLen = wireInfo ? wireInfo.byteLength : 0;
        const rawPromise = wasmNs.instantiate(localWireBytes, mergedImports);
        localWireBytes = null;
        instantiatePromise = rawPromise.finally(() => {
          if (wireLen > 0) {
            recordDroppedWasmWireBytes(wireLen, 1);
          }
          recordFallbackCompile();
        });
      } else if (!fetchFn) {
        handleFailure(new Error(`fetch unavailable while loading ${wasmUrl}`));
        return {};
      } else {
        const instantiateFromArrayBuffer = (targetResp) => {
          const abPromise = targetResp.arrayBuffer();
          targetResp = null;
          return abPromise.then((bytes) => {
            let localBytes = bytes;
            bytes = null;
            const wireLen =
              localBytes && typeof localBytes.byteLength === 'number' ? localBytes.byteLength : 0;
            const p = wasmNs.instantiate(localBytes, mergedImports);
            localBytes = null;
            return p.finally(() => {
              if (wireLen > 0) {
                recordDroppedWasmWireBytes(wireLen, 1);
              }
              recordFallbackCompile();
            });
          });
        };

        instantiatePath = 'fetch-arraybuffer';
        loaderMark('runtime_wasm.fetch_start');
        instantiatePromise = Promise.resolve()
          .then(() => fetchFn(wasmUrl, { credentials: 'same-origin' }))
          .then((resp) => {
            loaderMark('runtime_wasm.fetch_response');
            if (!resp || resp.ok === false) {
              const status = resp && resp.status !== undefined ? resp.status : 'unknown';
              resp = null;
              throw new Error(`Failed to fetch ${wasmUrl} (HTTP ${status})`);
            }
            const contentType =
              resp.headers && typeof resp.headers.get === 'function'
                ? String(resp.headers.get('content-type') || '')
                : '';
            const isRealResponse =
              typeof Response === 'undefined' ||
              resp instanceof Response ||
              Object.prototype.toString.call(resp) === '[object Response]';
            const isWasmMime = contentType.toLowerCase().includes('application/wasm');
            const canInstantiateStreaming =
              typeof wasmNs.instantiateStreaming === 'function' && isRealResponse && isWasmMime;
            const canCompileStreaming =
              typeof wasmNs.compileStreaming === 'function' && isRealResponse && isWasmMime;
            if (canInstantiateStreaming) {
              instantiatePath = 'instantiate-streaming';
              const streamPromise = wasmNs.instantiateStreaming(Promise.resolve(resp), mergedImports);
              return streamPromise.then(
                (res) => {
                  resp = null;
                  recordStreamingCompile();
                  return res;
                },
                (streamErr) => {
                  const fallbackResp = resp;
                  resp = null;
                  if (!fallbackResp || fallbackResp.bodyUsed) {
                    throw streamErr;
                  }
                  return instantiateFromArrayBuffer(fallbackResp);
                },
              );
            }
            if (canCompileStreaming) {
              instantiatePath = 'compile-streaming';
              loaderMark('runtime_wasm.compile_start', { streaming: true });
              const streamPromise = wasmNs.compileStreaming(Promise.resolve(resp));
              return streamPromise.then(
                (mod) => {
                  resp = null;
                  loaderMark('runtime_wasm.compile_end', { streaming: true });
                  recordStreamingCompile();
                  return wasmNs
                    .instantiate(mod, mergedImports)
                    .then((instance) => ({ instance, module: mod }));
                },
                (streamErr) => {
                  const fallbackResp = resp;
                  resp = null;
                  if (!fallbackResp || fallbackResp.bodyUsed) {
                    throw streamErr;
                  }
                  return instantiateFromArrayBuffer(fallbackResp);
                },
              );
            }
            const fallbackResp = resp;
            resp = null;
            return instantiateFromArrayBuffer(fallbackResp);
          });
      }

      instantiatePromise.then(finish, handleFailure);
      return {};
    }

    instantiateWasm.releasePendingWireBytes = releasePendingWireBytes;
    instantiateWasm.getRetainedWireBytes = () => pendingWireBytesLen;
    return instantiateWasm;
  }

  // ---------------------------------------------------------------------------
  // Audio ring ABI bridge, audio worker bridge, and input SAB ABI bridge
  // ---------------------------------------------------------------------------
  function isSharedArrayBufferValue(buf) {
    if (getEnvHelpers()) {
      return getEnvHelpers().isSharedArrayBufferValue(buf);
    }
    return typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer;
  }

  function isSupportedInputBuffer(buf) {
    if (getEnvHelpers()) {
      return getEnvHelpers().isSupportedInputBuffer(buf);
    }
    return Boolean(
      buf &&
        (buf instanceof ArrayBuffer || isSharedArrayBufferValue(buf)) &&
        buf.byteLength >= INPUT_STATE_BYTES,
    );
  }

  function canUseAtomicsOnInt32View(atomics, view, isShared) {
    if (getEnvHelpers()) {
      return getEnvHelpers().canUseAtomicsOnInt32View(atomics, view, isShared);
    }
    return Boolean(
      atomics &&
        typeof atomics.load === 'function' &&
        typeof atomics.store === 'function' &&
        typeof atomics.add === 'function' &&
        isShared,
    );
  }

  const attachedAudioRingByWorker = new WeakMap();

  function resolveAudioRingPointerGetter(mod, explicitGetter) {
    if (typeof explicitGetter === 'function') {
      return explicitGetter;
    }
    if (!mod || typeof mod !== 'object') {
      return null;
    }
    if (typeof mod._playgta6_audio_ring === 'function') {
      return () => mod._playgta6_audio_ring();
    }
    if (typeof mod.playgta6_audio_ring === 'function') {
      return () => mod.playgta6_audio_ring();
    }
    if (mod.asm && typeof mod.asm._playgta6_audio_ring === 'function') {
      return () => mod.asm._playgta6_audio_ring();
    }
    if (mod.asm && typeof mod.asm.playgta6_audio_ring === 'function') {
      return () => mod.asm.playgta6_audio_ring();
    }
    if (mod.wasmExports && typeof mod.wasmExports._playgta6_audio_ring === 'function') {
      return () => mod.wasmExports._playgta6_audio_ring();
    }
    if (mod.wasmExports && typeof mod.wasmExports.playgta6_audio_ring === 'function') {
      return () => mod.wasmExports.playgta6_audio_ring();
    }
    return null;
  }

  function resolveRuntimeMemoryBuffer(mod, explicitMemoryOrBuffer) {
    const explicitBuf = resolveBuffer(explicitMemoryOrBuffer);
    if (explicitBuf && !explicitBuf.detached && explicitBuf.byteLength > 0) {
      return explicitBuf;
    }
    if (!mod || typeof mod !== 'object') {
      return null;
    }
    const candidates = [
      mod.wasmMemory,
      mod.memory,
      mod.HEAPU8 && mod.HEAPU8.buffer,
      mod.HEAP32 && mod.HEAP32.buffer,
      mod.asm && mod.asm.memory,
      mod.wasmExports && mod.wasmExports.memory,
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      const buf = resolveBuffer(candidates[i]);
      if (buf && !buf.detached && buf.byteLength > 0) {
        return buf;
      }
    }
    return null;
  }

  function sanitizeAudioRingReason(reason) {
    return getEnvHelpers()
      ? getEnvHelpers().sanitizeAudioRingReason(reason)
      : AUDIO_RING_REASON.INVALID_STRUCT;
  }

  function normalizeAudioRingRetryIntervalMs(value, fallback = DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS) {
    return getEnvHelpers()
      ? getEnvHelpers().normalizeAudioRingRetryIntervalMs(value, fallback)
      : fallback;
  }

  function normalizeAudioRingMaxRetries(value, fallback = DEFAULT_AUDIO_RING_MAX_RETRIES) {
    return getEnvHelpers()
      ? getEnvHelpers().normalizeAudioRingMaxRetries(value, fallback)
      : fallback;
  }

  /**
   * Probe `playgta6_audio_ring()` on a Wasm module or exports object and decode the
   * `Playgta6AudioRing` struct (`runtime/os/audio_downmix.h`) from linear memory.
   *
   * Returns `{ descriptor, reason }` where `reason` is one of the sanitized enum values:
   * `'ok' | 'no_export' | 'null_ptr' | 'invalid_struct'`.
   */
  function probePlaygta6AudioRingDescriptor(moduleOrExports, memoryBuffer, options) {
    let explicitMem = memoryBuffer;
    let opts = options;
    if (
      opts === undefined &&
      memoryBuffer &&
      typeof memoryBuffer === 'object' &&
      resolveBuffer(memoryBuffer) === null
    ) {
      opts = memoryBuffer;
      explicitMem = null;
    }
    const safeOpts = opts && typeof opts === 'object' ? opts : {};

    const ptrGetter = resolveAudioRingPointerGetter(moduleOrExports, safeOpts.getAudioRingPtr);
    if (!ptrGetter) {
      return { descriptor: null, reason: AUDIO_RING_REASON.NO_EXPORT };
    }

    let rawPtr;
    try {
      rawPtr = ptrGetter();
    } catch {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (rawPtr === null || rawPtr === undefined || rawPtr === 0 || rawPtr === 0n) {
      return { descriptor: null, reason: AUDIO_RING_REASON.NULL_PTR };
    }

    const pointerSize =
      safeOpts.pointerSize === 8 || safeOpts.pointerSize === 4
        ? safeOpts.pointerSize
        : typeof safeOpts.wasm64 === 'boolean'
          ? safeOpts.wasm64
            ? 8
            : 4
          : typeof rawPtr === 'bigint'
            ? 8
            : 4;
    const structSize =
      pointerSize === 8 ? AUDIO_RING_STRUCT_BYTES_WASM64 : AUDIO_RING_STRUCT_BYTES_WASM32;

    let structOffset;
    try {
      structOffset = ptrToNumber(rawPtr, 'audioRingPtr');
    } catch {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (structOffset <= 0 || structOffset % pointerSize !== 0) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    const memCandidate =
      explicitMem ||
      (typeof safeOpts.getMemory === 'function'
        ? safeOpts.getMemory()
        : safeOpts.memory || safeOpts.buffer || null);
    const buf = resolveRuntimeMemoryBuffer(moduleOrExports, memCandidate);
    if (!buf || structOffset + structSize > buf.byteLength) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    let view;
    try {
      view = new DataView(buf);
    } catch {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    let rawBase;
    let capacity;
    let channels;
    let sampleRate;
    let rawReadIndexPtr;
    let rawWriteIndexPtr;
    try {
      if (pointerSize === 8) {
        rawBase = view.getBigUint64(structOffset + 0, true);
        capacity = view.getUint32(structOffset + 8, true);
        channels = view.getUint32(structOffset + 12, true);
        sampleRate = view.getUint32(structOffset + 16, true);
        // Bytes +20..+23 are 4-byte alignment padding before 8-byte read_index_ptr.
        rawReadIndexPtr = view.getBigUint64(structOffset + 24, true);
        rawWriteIndexPtr = view.getBigUint64(structOffset + 32, true);
      } else {
        rawBase = view.getUint32(structOffset + 0, true);
        capacity = view.getUint32(structOffset + 4, true);
        channels = view.getUint32(structOffset + 8, true);
        sampleRate = view.getUint32(structOffset + 12, true);
        rawReadIndexPtr = view.getUint32(structOffset + 16, true);
        rawWriteIndexPtr = view.getUint32(structOffset + 20, true);
      }
    } catch {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    let baseOffset;
    let readIndexOffset;
    let writeIndexOffset;
    try {
      baseOffset = ptrToNumber(rawBase, 'audioRing.base');
      readIndexOffset = ptrToNumber(rawReadIndexPtr, 'audioRing.read_index_ptr');
      writeIndexOffset = ptrToNumber(rawWriteIndexPtr, 'audioRing.write_index_ptr');
    } catch {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    if (
      !Number.isInteger(capacity) ||
      capacity < AUDIO_RING_MIN_CAPACITY_SAMPLES ||
      capacity > AUDIO_RING_MAX_CAPACITY_SAMPLES ||
      (capacity & (capacity - 1)) !== 0
    ) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (!Number.isInteger(channels) || channels !== AUDIO_RING_CHANNELS) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (
      !Number.isInteger(sampleRate) ||
      sampleRate < AUDIO_RING_MIN_SAMPLE_RATE ||
      sampleRate > AUDIO_RING_MAX_SAMPLE_RATE
    ) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    if (baseOffset <= 0 || baseOffset % Float32Array.BYTES_PER_ELEMENT !== 0) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (readIndexOffset <= 0 || readIndexOffset % Uint32Array.BYTES_PER_ELEMENT !== 0) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (writeIndexOffset <= 0 || writeIndexOffset % Uint32Array.BYTES_PER_ELEMENT !== 0) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    const dataByteLength = capacity * Float32Array.BYTES_PER_ELEMENT;
    const dataEnd = baseOffset + dataByteLength;
    if (dataEnd > buf.byteLength) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (readIndexOffset + Uint32Array.BYTES_PER_ELEMENT > buf.byteLength) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (writeIndexOffset + Uint32Array.BYTES_PER_ELEMENT > buf.byteLength) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (readIndexOffset === writeIndexOffset) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (readIndexOffset >= baseOffset && readIndexOffset < dataEnd) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }
    if (writeIndexOffset >= baseOffset && writeIndexOffset < dataEnd) {
      return { descriptor: null, reason: AUDIO_RING_REASON.INVALID_STRUCT };
    }

    return {
      descriptor: {
        sab: buf,
        buffer: buf,
        base: baseOffset,
        dataByteOffset: baseOffset,
        capacity,
        capacitySamples: capacity,
        capacityFrames: capacity >>> 1,
        channels,
        sampleRate,
        readIndexPtr: readIndexOffset,
        readIndexByteOffset: readIndexOffset,
        writeIndexPtr: writeIndexOffset,
        writeIndexByteOffset: writeIndexOffset,
        structOffset,
        pointerSize,
        isShared: isSharedArrayBufferValue(buf),
      },
      reason: AUDIO_RING_REASON.OK,
    };
  }

  /**
   * Probe `playgta6_audio_ring()` on a Wasm module or exports object and decode the
   * `Playgta6AudioRing` struct (`runtime/os/audio_downmix.h`) from linear memory.
   *
   * Handles both Wasm64 (8-byte `uintptr_t`, 40-byte struct with 4-byte padding at +20,
   * `BigInt` return pointer) and Wasm32 (4-byte `uintptr_t`, 24-byte struct, `number`
   * return pointer). Returns a validated descriptor object compatible with
   * `audio_worker.js` (`GuestPcmRingReader`), or `null` on missing/invalid/out-of-bounds state.
   */
  function readPlaygta6AudioRingDescriptor(moduleOrExports, memoryBuffer, options) {
    return probePlaygta6AudioRingDescriptor(moduleOrExports, memoryBuffer, options).descriptor;
  }

  function resetAttachedRuntimeAudioRing(targetAudioWorker) {
    if (targetAudioWorker && typeof targetAudioWorker === 'object') {
      attachedAudioRingByWorker.delete(targetAudioWorker);
    }
  }

  /**
   * Probe `playgta6_audio_ring()` from the Wasm runtime and post an `attach-guest-pcm-ring`
   * message to `targetAudioWorker` matching `web/workers/audio_worker.js`'s exact schema.
   *
   * - Deduplicates repeated attachments for the same `(buffer, baseOffset)` on the same worker
   *   unless `options.force === true` or `resetAttachedRuntimeAudioRing(worker)` was called.
   * - Never throws when `_playgta6_audio_ring` is absent, returns `0`/`0n`, or `audioWorker`
   *   is missing or unavailable.
   */
  function attachRuntimeAudioRing(moduleOrExports, targetAudioWorker, options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    if (!targetAudioWorker || typeof targetAudioWorker.postMessage !== 'function') {
      return {
        attached: false,
        alreadyAttached: false,
        descriptor: null,
        reason: 'no-audio-worker',
        statusReason: AUDIO_RING_REASON.WORKER_NOT_READY,
      };
    }

    const probe = probePlaygta6AudioRingDescriptor(
      moduleOrExports,
      safeOpts.memory || safeOpts.buffer || null,
      safeOpts,
    );
    const descriptor = probe.descriptor;
    if (!descriptor) {
      return {
        attached: false,
        alreadyAttached: false,
        descriptor: null,
        reason: 'no-audio-ring',
        statusReason: probe.reason,
      };
    }

    if (safeOpts.requireShared === true && !descriptor.isShared) {
      return {
        attached: false,
        alreadyAttached: false,
        descriptor,
        reason: 'non-shared-buffer',
        statusReason: AUDIO_RING_REASON.INVALID_STRUCT,
      };
    }

    const previous = attachedAudioRingByWorker.get(targetAudioWorker);
    if (
      !safeOpts.force &&
      previous &&
      previous.buffer === descriptor.buffer &&
      previous.baseOffset === descriptor.dataByteOffset
    ) {
      return {
        attached: true,
        alreadyAttached: true,
        descriptor: previous.descriptor,
        statusReason: AUDIO_RING_REASON.OK,
      };
    }

    const message = {
      type: 'attach-guest-pcm-ring',
      sab: descriptor.sab,
      buffer: descriptor.buffer,
      base: descriptor.base,
      dataByteOffset: descriptor.dataByteOffset,
      capacity: descriptor.capacity,
      capacitySamples: descriptor.capacitySamples,
      capacityFrames: descriptor.capacityFrames,
      channels: descriptor.channels,
      sampleRate: descriptor.sampleRate,
      readIndexPtr: descriptor.readIndexPtr,
      readIndexByteOffset: descriptor.readIndexByteOffset,
      writeIndexPtr: descriptor.writeIndexPtr,
      writeIndexByteOffset: descriptor.writeIndexByteOffset,
      autoPump: safeOpts.autoPump !== undefined ? Boolean(safeOpts.autoPump) : true,
    };
    if (safeOpts.id !== undefined) {
      message.id = safeOpts.id;
    }
    if (safeOpts.quantumFrames !== undefined) {
      message.quantumFrames = safeOpts.quantumFrames;
    }
    if (safeOpts.softClip !== undefined) {
      message.softClip = Boolean(safeOpts.softClip);
    }
    if (safeOpts.limiterKnee !== undefined) {
      message.limiterKnee = safeOpts.limiterKnee;
    }
    if (safeOpts.resetStats !== undefined) {
      message.resetStats = Boolean(safeOpts.resetStats);
    }

    try {
      targetAudioWorker.postMessage(message);
    } catch {
      return {
        attached: false,
        alreadyAttached: false,
        descriptor,
        reason: 'post-message-error',
        statusReason: AUDIO_RING_REASON.WORKER_NOT_READY,
      };
    }

    attachedAudioRingByWorker.set(targetAudioWorker, {
      buffer: descriptor.buffer,
      baseOffset: descriptor.dataByteOffset,
      descriptor,
    });

    return {
      attached: true,
      alreadyAttached: false,
      descriptor,
      statusReason: AUDIO_RING_REASON.OK,
    };
  }

  /**
   * Bounded auto-retry controller for lazy `_playgta6_audio_ring()` discovery and delayed
   * `audioWorker` readiness (W308 / #1259).
   *
   * - Polls at `retryIntervalMs` (default 250 ms) up to `maxRetries` (default 120 = 30 s).
   * - Stops immediately upon successful attachment, `reset()`, `stop()`, or `destroy()`/`dispose()`.
   * - Supports immediate probe triggers via `onAudioWorkerReady`, `setAudioWorker`, and
   *   `notifyGuestMilestone` / `onFirstPresent`.
   */
  function createAudioRingAttachmentController(options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    let retryIntervalMs = normalizeAudioRingRetryIntervalMs(
      safeOpts.retryIntervalMs !== undefined ? safeOpts.retryIntervalMs : safeOpts.intervalMs,
      DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS,
    );
    let maxRetries = normalizeAudioRingMaxRetries(
      safeOpts.maxRetries,
      DEFAULT_AUDIO_RING_MAX_RETRIES,
    );
    const autoRetry = safeOpts.autoRetry !== false;
    const retryOnNoExport = safeOpts.retryOnNoExport === true;
    const setTimeoutFn =
      typeof safeOpts.setTimeoutFn === 'function'
        ? safeOpts.setTimeoutFn
        : typeof setTimeout === 'function'
          ? (fn, ms) => setTimeout(fn, ms)
          : null;
    const clearTimeoutFn =
      typeof safeOpts.clearTimeoutFn === 'function'
        ? safeOpts.clearTimeoutFn
        : typeof clearTimeout === 'function'
          ? (id) => clearTimeout(id)
          : null;

    let boundModule =
      safeOpts.module && typeof safeOpts.module === 'object' ? safeOpts.module : null;
    let pendingModule = null;
    let dynamicWorker = undefined;
    let dynamicWorkerReady = undefined;
    let activeDescriptor = null;
    let activeWorker = null;
    let retryTimerId = null;
    let retryCount = 0;
    let scheduledRetries = 0;
    let lastReason = null;
    let hasAttempted = false;
    let retryExhausted = false;
    let destroyed = false;

    function clearRetryTimer() {
      if (retryTimerId !== null) {
        const id = retryTimerId;
        retryTimerId = null;
        if (clearTimeoutFn) {
          try {
            clearTimeoutFn(id);
          } catch {
            // Ignore timer teardown errors.
          }
        }
      }
    }

    function resolveModule(modOverride) {
      if (modOverride && typeof modOverride === 'object') {
        boundModule = modOverride;
        return modOverride;
      }
      if (typeof safeOpts.getModule === 'function') {
        try {
          const dynamicMod = safeOpts.getModule();
          if (dynamicMod && typeof dynamicMod === 'object') {
            boundModule = dynamicMod;
            return dynamicMod;
          }
        } catch {
          // Ignore dynamic module getter errors.
        }
      }
      return boundModule || pendingModule || null;
    }

    function resolveWorker(workerOverride) {
      if (workerOverride && typeof workerOverride.postMessage === 'function') {
        return workerOverride;
      }
      if (dynamicWorker !== undefined) {
        return dynamicWorker;
      }
      if (typeof safeOpts.getAudioWorker === 'function') {
        try {
          return safeOpts.getAudioWorker();
        } catch {
          return null;
        }
      }
      if (safeOpts.audioWorker !== undefined) {
        return safeOpts.audioWorker;
      }
      return null;
    }

    function isWorkerReady(workerOverride) {
      if (workerOverride && typeof workerOverride.postMessage === 'function') {
        return true;
      }
      if (dynamicWorkerReady !== undefined) {
        return dynamicWorkerReady;
      }
      if (typeof safeOpts.isAudioWorkerReady === 'function') {
        try {
          return Boolean(safeOpts.isAudioWorkerReady());
        } catch {
          return false;
        }
      }
      if (safeOpts.audioWorker !== undefined || typeof safeOpts.getAudioWorker === 'function') {
        return true;
      }
      return false;
    }

    function buildAttachOptions(targetMod, attachOpts) {
      const dynamicOpts =
        typeof safeOpts.getAttachOptions === 'function' ? safeOpts.getAttachOptions(targetMod) : null;
      const baseOpts =
        safeOpts.attachOptions && typeof safeOpts.attachOptions === 'object'
          ? safeOpts.attachOptions
          : null;
      const inlineOpts = {};
      if (safeOpts.memory !== undefined) inlineOpts.memory = safeOpts.memory;
      if (safeOpts.buffer !== undefined) inlineOpts.buffer = safeOpts.buffer;
      if (typeof safeOpts.getMemory === 'function') inlineOpts.getMemory = safeOpts.getMemory;
      if (typeof safeOpts.getAudioRingPtr === 'function') {
        inlineOpts.getAudioRingPtr = safeOpts.getAudioRingPtr;
      }
      if (safeOpts.pointerSize !== undefined) inlineOpts.pointerSize = safeOpts.pointerSize;
      if (safeOpts.wasm64 !== undefined) inlineOpts.wasm64 = safeOpts.wasm64;
      if (safeOpts.autoPump !== undefined) inlineOpts.autoPump = safeOpts.autoPump;
      if (safeOpts.requireShared !== undefined) inlineOpts.requireShared = safeOpts.requireShared;
      return Object.assign(
        inlineOpts,
        dynamicOpts && typeof dynamicOpts === 'object' ? dynamicOpts : null,
        baseOpts,
        attachOpts && typeof attachOpts === 'object' ? attachOpts : null,
      );
    }

    function getTelemetry() {
      return {
        audioRingAttached: activeDescriptor !== null,
        audioRingRetryCount: retryCount,
        audioRingLastReason: lastReason,
        audioRingRetryPending: retryTimerId !== null,
        audioRingRetryExhausted: retryExhausted,
        audioRingMaxRetries: maxRetries,
        audioRingRetryIntervalMs: retryIntervalMs,
        destroyed,
      };
    }

    function notifyAttempt(res) {
      if (typeof safeOpts.onAttempt === 'function') {
        try {
          safeOpts.onAttempt(res, getTelemetry());
        } catch {
          // Ignore telemetry observer errors.
        }
      }
    }

    function markExhausted() {
      if (retryExhausted) {
        return;
      }
      retryExhausted = true;
      if (typeof safeOpts.onExhausted === 'function') {
        try {
          safeOpts.onExhausted(getTelemetry());
        } catch {
          // Ignore observer errors.
        }
      }
    }

    function shouldRetryReason(statusReason, targetMod, mergedAttachOpts) {
      if (statusReason === AUDIO_RING_REASON.OK) {
        return false;
      }
      if (statusReason === AUDIO_RING_REASON.NO_EXPORT) {
        return retryOnNoExport || (typeof safeOpts.getModule === 'function' && !targetMod);
      }
      if (statusReason === AUDIO_RING_REASON.WORKER_NOT_READY) {
        if (!targetMod) {
          return typeof safeOpts.getModule === 'function';
        }
        const hasExport = Boolean(
          resolveAudioRingPointerGetter(
            targetMod,
            mergedAttachOpts && mergedAttachOpts.getAudioRingPtr,
          ),
        );
        return hasExport || retryOnNoExport;
      }
      return true;
    }

    function scheduleNextTimer() {
      if (destroyed || activeDescriptor !== null || retryTimerId !== null) {
        return false;
      }
      if (!setTimeoutFn || maxRetries <= 0) {
        markExhausted();
        return false;
      }
      if (scheduledRetries >= maxRetries) {
        markExhausted();
        return false;
      }
      retryTimerId = setTimeoutFn(() => {
        retryTimerId = null;
        if (destroyed || activeDescriptor !== null) {
          return;
        }
        scheduledRetries += 1;
        const res = attemptAttach(null, null, null, { isRetry: true, allowSchedule: true });
        if ((!res || !res.attached) && !destroyed && retryTimerId === null && scheduledRetries >= maxRetries) {
          markExhausted();
        }
      }, retryIntervalMs);
      return true;
    }

    function attemptAttach(modOverride, workerOverride, attachOpts, internalOpts = {}) {
      if (destroyed) {
        return {
          attached: false,
          alreadyAttached: false,
          descriptor: null,
          reason: 'destroyed',
          statusReason: lastReason || AUDIO_RING_REASON.WORKER_NOT_READY,
        };
      }

      const targetMod = resolveModule(modOverride);
      if (!targetMod) {
        if (internalOpts.isRetry) {
          retryCount += 1;
        }
        hasAttempted = true;
        lastReason = AUDIO_RING_REASON.NO_EXPORT;
        if (
          internalOpts.allowSchedule !== false &&
          autoRetry &&
          shouldRetryReason(lastReason, null, null)
        ) {
          scheduleNextTimer();
        }
        return null;
      }

      if (internalOpts.isRetry) {
        retryCount += 1;
      }
      hasAttempted = true;

      const mergedAttachOpts = buildAttachOptions(targetMod, attachOpts);
      const targetWorker = resolveWorker(workerOverride);
      if (!targetWorker || typeof targetWorker.postMessage !== 'function') {
        pendingModule = targetMod;
        lastReason = AUDIO_RING_REASON.WORKER_NOT_READY;
        const res = {
          attached: false,
          alreadyAttached: false,
          pending: true,
          descriptor: null,
          reason: 'no-audio-worker',
          statusReason: AUDIO_RING_REASON.WORKER_NOT_READY,
        };
        if (
          internalOpts.allowSchedule !== false &&
          autoRetry &&
          shouldRetryReason(lastReason, targetMod, mergedAttachOpts)
        ) {
          scheduleNextTimer();
        }
        notifyAttempt(res);
        return res;
      }

      if (!workerOverride && !isWorkerReady(null)) {
        pendingModule = targetMod;
        lastReason = AUDIO_RING_REASON.WORKER_NOT_READY;
        const res = {
          attached: false,
          alreadyAttached: false,
          pending: true,
          descriptor: null,
          reason: 'audio-worker-not-ready',
          statusReason: AUDIO_RING_REASON.WORKER_NOT_READY,
        };
        if (
          internalOpts.allowSchedule !== false &&
          autoRetry &&
          shouldRetryReason(lastReason, targetMod, mergedAttachOpts)
        ) {
          scheduleNextTimer();
        }
        notifyAttempt(res);
        return res;
      }

      const res = attachRuntimeAudioRing(targetMod, targetWorker, mergedAttachOpts);
      const statusReason = sanitizeAudioRingReason(res && (res.statusReason || res.reason));
      lastReason = res && res.attached ? AUDIO_RING_REASON.OK : statusReason;

      if (res && res.attached && res.descriptor) {
        clearRetryTimer();
        pendingModule = null;
        activeDescriptor = res.descriptor;
        activeWorker = targetWorker;
        retryExhausted = false;
        notifyAttempt(res);
        if (!res.alreadyAttached && typeof safeOpts.onAttached === 'function') {
          try {
            safeOpts.onAttached(res, getTelemetry());
          } catch {
            // Ignore callback errors.
          }
        }
        return res;
      }

      pendingModule = targetMod;
      if (
        internalOpts.allowSchedule !== false &&
        autoRetry &&
        shouldRetryReason(lastReason, targetMod, mergedAttachOpts)
      ) {
        scheduleNextTimer();
      } else if (lastReason === AUDIO_RING_REASON.NO_EXPORT && !retryOnNoExport) {
        clearRetryTimer();
      }
      notifyAttempt(res);
      return res;
    }

    function schedule(retryOpts) {
      if (destroyed || activeDescriptor !== null) {
        return getTelemetry();
      }
      if (retryOpts && typeof retryOpts === 'object') {
        if (retryOpts.retryIntervalMs !== undefined || retryOpts.intervalMs !== undefined) {
          retryIntervalMs = normalizeAudioRingRetryIntervalMs(
            retryOpts.retryIntervalMs !== undefined
              ? retryOpts.retryIntervalMs
              : retryOpts.intervalMs,
            retryIntervalMs,
          );
        }
        if (retryOpts.maxRetries !== undefined) {
          maxRetries = normalizeAudioRingMaxRetries(retryOpts.maxRetries, maxRetries);
          if (scheduledRetries < maxRetries) {
            retryExhausted = false;
          }
        }
        if (retryOpts.immediate === true) {
          clearRetryTimer();
          attemptAttach(
            retryOpts.module || null,
            retryOpts.audioWorker || null,
            retryOpts.attachOptions || null,
            { isRetry: hasAttempted, allowSchedule: true },
          );
          return getTelemetry();
        }
      }
      scheduleNextTimer();
      return getTelemetry();
    }

    function onAudioWorkerReady(workerOverride) {
      if (destroyed) {
        return null;
      }
      if (workerOverride && typeof workerOverride.postMessage === 'function') {
        dynamicWorker = workerOverride;
      }
      dynamicWorkerReady = true;
      const targetWorker = resolveWorker(workerOverride);
      if (targetWorker && typeof targetWorker.postMessage === 'function') {
        resetAttachedRuntimeAudioRing(targetWorker);
      }
      if (activeWorker && targetWorker && activeWorker !== targetWorker) {
        resetAttachedRuntimeAudioRing(activeWorker);
      }
      activeWorker = null;
      activeDescriptor = null;
      const targetMod = resolveModule(null);
      if (!targetMod) {
        return null;
      }
      clearRetryTimer();
      return attemptAttach(targetMod, targetWorker, { force: true }, {
        isRetry: hasAttempted,
        allowSchedule: true,
      });
    }

    function setAudioWorker(nextWorker, readyOverride) {
      if (destroyed) {
        return null;
      }
      if (activeWorker && activeWorker !== nextWorker) {
        resetAttachedRuntimeAudioRing(activeWorker);
        activeWorker = null;
        activeDescriptor = null;
      }
      const hasPostMessage = Boolean(nextWorker && typeof nextWorker.postMessage === 'function');
      dynamicWorker = hasPostMessage ? nextWorker : null;
      dynamicWorkerReady =
        readyOverride !== undefined ? Boolean(readyOverride) : hasPostMessage;

      const targetMod = resolveModule(null);
      if (!hasPostMessage || !dynamicWorkerReady) {
        if (targetMod) {
          pendingModule = targetMod;
          lastReason = AUDIO_RING_REASON.WORKER_NOT_READY;
          const mergedAttachOpts = buildAttachOptions(targetMod, null);
          if (autoRetry && shouldRetryReason(lastReason, targetMod, mergedAttachOpts)) {
            scheduleNextTimer();
          }
        }
        return null;
      }
      resetAttachedRuntimeAudioRing(nextWorker);
      if (!targetMod) {
        return null;
      }
      clearRetryTimer();
      return attemptAttach(targetMod, nextWorker, { force: true }, {
        isRetry: hasAttempted,
        allowSchedule: true,
      });
    }

    function notifyGuestMilestone() {
      if (destroyed || activeDescriptor !== null) {
        return null;
      }
      const targetMod = resolveModule(null);
      if (!targetMod) {
        return null;
      }
      clearRetryTimer();
      return attemptAttach(targetMod, null, null, {
        isRetry: hasAttempted,
        allowSchedule: true,
      });
    }

    function stop() {
      clearRetryTimer();
    }

    function reset() {
      clearRetryTimer();
      if (activeWorker) {
        resetAttachedRuntimeAudioRing(activeWorker);
      }
      activeWorker = null;
      activeDescriptor = null;
      pendingModule = null;
      boundModule =
        typeof safeOpts.getModule === 'function'
          ? null
          : safeOpts.module && typeof safeOpts.module === 'object'
            ? safeOpts.module
            : null;
      dynamicWorker = undefined;
      dynamicWorkerReady = undefined;
      retryCount = 0;
      scheduledRetries = 0;
      lastReason = null;
      hasAttempted = false;
      retryExhausted = false;
      destroyed = false;
    }

    function destroy() {
      clearRetryTimer();
      if (activeWorker) {
        resetAttachedRuntimeAudioRing(activeWorker);
      }
      activeWorker = null;
      activeDescriptor = null;
      pendingModule = null;
      boundModule = null;
      dynamicWorker = undefined;
      dynamicWorkerReady = undefined;
      destroyed = true;
    }

    return {
      attach: (mod, workerOverride, attachOpts) =>
        attemptAttach(mod, workerOverride, attachOpts, { isRetry: false, allowSchedule: true }),
      probeNow: (attachOpts) => {
        if (destroyed) {
          return null;
        }
        clearRetryTimer();
        return attemptAttach(null, null, attachOpts, {
          isRetry: hasAttempted,
          allowSchedule: true,
        });
      },
      schedule,
      stop,
      reset,
      destroy,
      dispose: destroy,
      onAudioWorkerReady,
      notifyAudioWorkerReady: onAudioWorkerReady,
      setAudioWorker,
      notifyGuestMilestone,
      onFirstPresent: () => notifyGuestMilestone('first_present'),
      isAttached: () => activeDescriptor !== null,
      getDescriptor: () => activeDescriptor,
      getTelemetry,
      getStats: getTelemetry,
    };
  }

  /**
   * Start a bounded auto-retry poller for `_playgta6_audio_ring()` attachment (W308 / #1259).
   *
   * Accepts either `(options)` or `(moduleOrExports, targetAudioWorker, options)`.
   * Returns a controller handle with `probeNow()`, `onAudioWorkerReady()`, `setAudioWorker()`,
   * `notifyGuestMilestone()`, `getTelemetry()`, `reset()`, `stop()`, and `destroy()`/`dispose()`.
   */
  function scheduleAudioRingRetry(moduleOrOptions, targetAudioWorker, maybeOptions) {
    let opts;
    const looksLikeWasmMod = Boolean(
      moduleOrOptions &&
        typeof moduleOrOptions === 'object' &&
        (typeof moduleOrOptions._playgta6_audio_ring === 'function' ||
          typeof moduleOrOptions.playgta6_audio_ring === 'function' ||
          (moduleOrOptions.asm &&
            (typeof moduleOrOptions.asm._playgta6_audio_ring === 'function' ||
              typeof moduleOrOptions.asm.playgta6_audio_ring === 'function')) ||
          (moduleOrOptions.wasmExports &&
            (typeof moduleOrOptions.wasmExports._playgta6_audio_ring === 'function' ||
              typeof moduleOrOptions.wasmExports.playgta6_audio_ring === 'function'))),
    );
    if (
      arguments.length <= 1 &&
      moduleOrOptions &&
      typeof moduleOrOptions === 'object' &&
      !looksLikeWasmMod
    ) {
      opts = Object.assign({}, moduleOrOptions);
    } else {
      opts = Object.assign(
        {},
        maybeOptions && typeof maybeOptions === 'object' ? maybeOptions : null,
      );
      if (moduleOrOptions !== undefined) {
        opts.module = moduleOrOptions;
      }
      if (targetAudioWorker !== undefined) {
        opts.audioWorker = targetAudioWorker;
      }
    }
    const controller = createAudioRingAttachmentController(opts);
    if (opts.immediate !== false) {
      controller.attach(opts.module || null, opts.audioWorker || null, opts.attachOptions || null);
    } else {
      controller.schedule();
    }
    return controller;
  }

  // W377 (#1028): Headed AudioWorklet SharedArrayBuffer & AudioContext state bridge helpers
  // (delegated to web/workers/loader_env_helpers.js).
  function normalizeAudioContextStateValue(value) {
    return getEnvHelpers() ? getEnvHelpers().normalizeAudioContextStateValue(value) : null;
  }

  function sanitizeAudioBridgeSampleRate(value) {
    return getEnvHelpers() ? getEnvHelpers().sanitizeAudioBridgeSampleRate(value) : null;
  }

  function sanitizeAudioBridgeChannels(value) {
    return getEnvHelpers() ? getEnvHelpers().sanitizeAudioBridgeChannels(value) : null;
  }

  function extractAudioRingSab(msg, options = {}) {
    return getEnvHelpers() ? getEnvHelpers().extractAudioRingSab(msg, options) : null;
  }

  function isGpuRingControlMessage(msg) {
    return getEnvHelpers() ? getEnvHelpers().isGpuRingControlMessage(msg) : false;
  }

  function isAudioContextStateMessage(msg) {
    return getEnvHelpers() ? getEnvHelpers().isAudioContextStateMessage(msg) : false;
  }

  function isAudioRingSabMessage(msg) {
    return getEnvHelpers() ? getEnvHelpers().isAudioRingSabMessage(msg) : false;
  }

  function createAudioWorkerInitPayload(msg = {}, pendingState = null) {
    const safeMsg = msg && typeof msg === 'object' ? msg : {};
    const pending = pendingState && typeof pendingState === 'object' ? pendingState : null;
    const pendingAttach =
      pending && pending.pendingRingAttach && typeof pending.pendingRingAttach === 'object'
        ? pending.pendingRingAttach
        : null;
    const pendingCtx =
      pending && pending.pendingContextState && typeof pending.pendingContextState === 'object'
        ? pending.pendingContextState
        : null;

    const payload = { init: true };

    const bootSab = extractAudioRingSab(safeMsg, { allowGenericSab: false });
    const pendingSab =
      (pendingAttach && isSharedArrayBuffer(pendingAttach.ringSab) ? pendingAttach.ringSab : null) ||
      (pendingCtx && isSharedArrayBuffer(pendingCtx.ringSab) ? pendingCtx.ringSab : null);
    const ringSab = bootSab || pendingSab;
    if (ringSab) {
      payload.ringSab = ringSab;
    }

    const bootSampleRate = sanitizeAudioBridgeSampleRate(
      safeMsg.audioSampleRate !== undefined ? safeMsg.audioSampleRate : safeMsg.sampleRate,
    );
    const pendingSampleRate = sanitizeAudioBridgeSampleRate(
      pendingCtx && pendingCtx.sampleRate !== undefined
        ? pendingCtx.sampleRate
        : pendingAttach && pendingAttach.sampleRate !== undefined
          ? pendingAttach.sampleRate
          : null,
    );
    const sampleRate = bootSampleRate !== null ? bootSampleRate : pendingSampleRate;
    if (sampleRate !== null) {
      payload.sampleRate = sampleRate;
    }

    const bootChannels = sanitizeAudioBridgeChannels(
      safeMsg.audioChannels !== undefined ? safeMsg.audioChannels : safeMsg.channels,
    );
    const pendingChannels = sanitizeAudioBridgeChannels(
      pendingCtx && pendingCtx.channels !== undefined
        ? pendingCtx.channels
        : pendingAttach && pendingAttach.channels !== undefined
          ? pendingAttach.channels
          : null,
    );
    const channels = bootChannels !== null ? bootChannels : pendingChannels;
    if (channels !== null) {
      payload.channels = channels;
    }

    const bootState = normalizeAudioContextStateValue(
      safeMsg.audioOutputState !== undefined
        ? safeMsg.audioOutputState
        : safeMsg.audioContextState !== undefined
          ? safeMsg.audioContextState
          : safeMsg.outputState,
    );
    const pendingCtxState =
      pendingCtx && typeof pendingCtx.outputState === 'string'
        ? normalizeAudioContextStateValue(pendingCtx.outputState)
        : null;
    const pendingAttachState =
      pendingAttach && typeof pendingAttach.outputState === 'string'
        ? normalizeAudioContextStateValue(pendingAttach.outputState)
        : null;
    // Do not let a stale pre-boot `'closed'` state suppress a brand-new boot `audioSab`.
    const usablePendingState =
      pendingCtxState === 'closed' && bootSab !== null
        ? null
        : pendingCtxState || pendingAttachState;
    const outputState = bootState || usablePendingState;
    if (outputState !== null) {
      payload.outputState = outputState;
    }

    if (typeof safeMsg.headless === 'boolean') {
      payload.headless = safeMsg.headless;
    } else if (pendingAttach && typeof pendingAttach.headless === 'boolean') {
      payload.headless = pendingAttach.headless;
    }

    return payload;
  }

  /**
   * Coordinates headed AudioWorklet SAB (`ringSab` / `attach-ring-sab`) and main-thread
   * `audio-context-state` forwarding from `web/loader.js` to its child `audioWorker`,
   * handling pre-boot/late-arrival ordering and teardown cleanup without steady-state
   * per-frame allocations.
   */
  function createAudioWorkerBridge(options = {}) {
    const safeOpts = options && typeof options === 'object' ? options : {};
    const onResetWorker =
      typeof safeOpts.onResetWorker === 'function' ? safeOpts.onResetWorker : null;

    let worker = null;
    let workerReady = false;
    let initPosted = false;
    let destroyed = false;
    let attachedRingSab = null;
    let pendingRingAttach = null;
    let pendingContextState = null;
    let lastOutputState = null;
    let lastSampleRate = null;

    function canPostNow() {
      return Boolean(!destroyed && worker && typeof worker.postMessage === 'function' && initPosted);
    }

    function safePost(targetWorker, payload) {
      if (!targetWorker || typeof targetWorker.postMessage !== 'function') {
        return false;
      }
      try {
        targetWorker.postMessage(payload);
        return true;
      } catch {
        return false;
      }
    }

    function buildAttachRingSabPayload(msg) {
      const explicitAttach = Boolean(
        msg.attachRingSab === true ||
          msg.type === 'attach-ring-sab' ||
          msg.type === 'attachRingSab' ||
          msg.type === 'attach-sab' ||
          msg.type === 'audio-sab' ||
          msg.type === 'set-audio-sab',
      );
      const ringSab = extractAudioRingSab(msg, { allowGenericSab: explicitAttach });
      if (!ringSab) {
        return null;
      }
      const payload = {
        type: 'attach-ring-sab',
        attachRingSab: true,
        ringSab,
      };
      const sampleRate = sanitizeAudioBridgeSampleRate(msg.sampleRate);
      if (sampleRate !== null) {
        payload.sampleRate = sampleRate;
      }
      const channels = sanitizeAudioBridgeChannels(msg.channels);
      if (channels !== null) {
        payload.channels = channels;
      }
      const state = normalizeAudioContextStateValue(
        msg.outputState !== undefined
          ? msg.outputState
          : msg.state !== undefined
            ? msg.state
            : msg.audioContextState,
      );
      if (state !== null) {
        payload.outputState = state;
      }
      if (typeof msg.headless === 'boolean') {
        payload.headless = msg.headless;
      }
      if (msg.id !== undefined) {
        payload.id = msg.id;
      }
      return payload;
    }

    function buildAudioContextStatePayload(msg) {
      const rawState =
        msg.outputState !== undefined
          ? msg.outputState
          : msg.state !== undefined
            ? msg.state
            : msg.audioContextState;
      const outputState = normalizeAudioContextStateValue(rawState);
      if (outputState === null) {
        return null;
      }
      const payload = {
        type: 'audio-context-state',
        setOutputState: true,
        outputState,
      };
      const sampleRate = sanitizeAudioBridgeSampleRate(msg.sampleRate);
      if (sampleRate !== null) {
        payload.sampleRate = sampleRate;
      }
      const channels = sanitizeAudioBridgeChannels(msg.channels);
      if (channels !== null) {
        payload.channels = channels;
      }
      if (outputState !== 'closed') {
        const ringSab = extractAudioRingSab(msg, { allowGenericSab: false });
        if (ringSab) {
          payload.ringSab = ringSab;
        }
      }
      if (typeof msg.unlockedOnGesture === 'boolean') {
        payload.unlockedOnGesture = msg.unlockedOnGesture;
      }
      if (typeof msg.interrupted === 'boolean') {
        payload.interrupted = msg.interrupted;
      } else if (outputState === 'interrupted') {
        payload.interrupted = true;
      }
      if (typeof msg.recoveredFromInterruption === 'boolean') {
        payload.recoveredFromInterruption = msg.recoveredFromInterruption;
      }
      if (msg.id !== undefined) {
        payload.id = msg.id;
      }
      return payload;
    }

    function applyAttachTracking(payload) {
      attachedRingSab = payload.ringSab;
      if (payload.sampleRate !== undefined) {
        lastSampleRate = payload.sampleRate;
      }
      if (payload.outputState !== undefined) {
        lastOutputState = payload.outputState;
      } else if (payload.headless === true) {
        lastOutputState = 'headless-drain';
      } else if (!lastOutputState || lastOutputState === 'headless-drain') {
        lastOutputState = 'active';
      }
    }

    function applyContextStateTracking(payload) {
      lastOutputState = payload.outputState;
      if (payload.sampleRate !== undefined) {
        lastSampleRate = payload.sampleRate;
      }
      if (payload.outputState === 'closed') {
        attachedRingSab = null;
        pendingRingAttach = null;
      } else if (payload.ringSab) {
        attachedRingSab = payload.ringSab;
      }
    }

    function flushPendingToActiveWorker() {
      if (!canPostNow()) {
        return { flushedRingSab: false, flushedContextState: false };
      }
      let flushedRingSab = false;
      let flushedContextState = false;
      const queuedAttach = pendingRingAttach;
      const queuedCtx = pendingContextState;
      pendingRingAttach = null;
      pendingContextState = null;

      if (queuedAttach) {
        const needsSend =
          queuedAttach.ringSab !== attachedRingSab ||
          queuedAttach.id !== undefined ||
          queuedAttach.outputState !== undefined ||
          queuedAttach.sampleRate !== undefined ||
          queuedAttach.channels !== undefined ||
          queuedAttach.headless !== undefined;
        if (needsSend) {
          if (safePost(worker, queuedAttach)) {
            applyAttachTracking(queuedAttach);
            flushedRingSab = true;
          } else {
            pendingRingAttach = queuedAttach;
          }
        }
      }

      if (queuedCtx) {
        if (safePost(worker, queuedCtx)) {
          applyContextStateTracking(queuedCtx);
          flushedContextState = true;
        } else {
          pendingContextState = queuedCtx;
        }
      }

      return { flushedRingSab, flushedContextState };
    }

    function handleAttachRingSab(msg) {
      if (destroyed) {
        return { forwarded: false, queued: false, reason: 'destroyed', payload: null };
      }
      if (!msg || typeof msg !== 'object') {
        return { forwarded: false, queued: false, reason: 'invalid-message', payload: null };
      }
      const payload = buildAttachRingSabPayload(msg);
      if (!payload) {
        return { forwarded: false, queued: false, reason: 'invalid-ring-sab', payload: null };
      }

      if (!canPostNow()) {
        pendingRingAttach = payload;
        return { forwarded: false, queued: true, reason: 'worker-not-ready', payload };
      }

      const force = msg.force === true;
      const isDuplicate =
        !force &&
        payload.ringSab === attachedRingSab &&
        payload.id === undefined &&
        payload.outputState === undefined &&
        payload.sampleRate === undefined &&
        payload.channels === undefined &&
        payload.headless === undefined;
      if (isDuplicate) {
        return { forwarded: false, queued: false, deduplicated: true, payload };
      }

      if (!safePost(worker, payload)) {
        pendingRingAttach = payload;
        return { forwarded: false, queued: true, reason: 'post-message-error', payload };
      }
      pendingRingAttach = null;
      applyAttachTracking(payload);
      return { forwarded: true, queued: false, payload };
    }

    function handleAudioContextState(msg) {
      if (destroyed) {
        return { forwarded: false, queued: false, reason: 'destroyed', payload: null };
      }
      if (!msg || typeof msg !== 'object') {
        return { forwarded: false, queued: false, reason: 'invalid-message', payload: null };
      }
      const payload = buildAudioContextStatePayload(msg);
      if (!payload) {
        const fallbackSab = extractAudioRingSab(msg, { allowGenericSab: false });
        if (fallbackSab) {
          return handleAttachRingSab(msg);
        }
        return { forwarded: false, queued: false, reason: 'invalid-state', payload: null };
      }

      if (!canPostNow()) {
        pendingContextState = payload;
        if (payload.outputState === 'closed') {
          pendingRingAttach = null;
        } else if (payload.ringSab) {
          pendingRingAttach = {
            type: 'attach-ring-sab',
            attachRingSab: true,
            ringSab: payload.ringSab,
          };
        }
        lastOutputState = payload.outputState;
        if (payload.sampleRate !== undefined) {
          lastSampleRate = payload.sampleRate;
        }
        return { forwarded: false, queued: true, reason: 'worker-not-ready', payload };
      }

      if (!safePost(worker, payload)) {
        pendingContextState = payload;
        return { forwarded: false, queued: true, reason: 'post-message-error', payload };
      }
      pendingContextState = null;
      applyContextStateTracking(payload);
      return { forwarded: true, queued: false, payload };
    }

    function initWorker(nextWorker, bootMsg = {}) {
      if (!nextWorker || typeof nextWorker.postMessage !== 'function') {
        return null;
      }
      destroyed = false;
      worker = nextWorker;
      workerReady = false;
      initPosted = false;
      attachedRingSab = null;

      const queuedAttach = pendingRingAttach;
      const queuedCtx = pendingContextState;
      const safeBootMsg = bootMsg && typeof bootMsg === 'object' ? bootMsg : {};
      const bootSab = extractAudioRingSab(safeBootMsg, { allowGenericSab: false });
      const bootExplicitState = normalizeAudioContextStateValue(
        safeBootMsg.audioOutputState !== undefined
          ? safeBootMsg.audioOutputState
          : safeBootMsg.audioContextState !== undefined
            ? safeBootMsg.audioContextState
            : safeBootMsg.outputState,
      );

      const initPayload = createAudioWorkerInitPayload(safeBootMsg, {
        pendingRingAttach: queuedAttach,
        pendingContextState: queuedCtx,
      });

      // Clear pending slots and commit init state BEFORE calling postMessage so a
      // synchronous `onmessage({ data: { ready: true } })` re-entry cannot double-flush.
      initPosted = true;
      pendingRingAttach = null;
      pendingContextState = null;

      if (initPayload.ringSab) {
        attachedRingSab = initPayload.ringSab;
      }
      if (initPayload.outputState !== undefined) {
        lastOutputState = initPayload.outputState;
      } else if (initPayload.headless === true) {
        lastOutputState = 'headless-drain';
      } else if (initPayload.ringSab) {
        lastOutputState = 'active';
      } else {
        lastOutputState = null;
      }
      if (initPayload.sampleRate !== undefined) {
        lastSampleRate = initPayload.sampleRate;
      }

      const postedInit = safePost(nextWorker, initPayload);
      if (!postedInit) {
        initPosted = false;
        attachedRingSab = null;
        pendingRingAttach = queuedAttach;
        pendingContextState = queuedCtx;
        return null;
      }

      if (queuedAttach && queuedAttach.id !== undefined && queuedAttach.ringSab === initPayload.ringSab) {
        safePost(nextWorker, queuedAttach);
      }

      if (
        queuedCtx &&
        bootExplicitState === null &&
        !(queuedCtx.outputState === 'closed' && bootSab !== null)
      ) {
        const ctxToPost =
          bootSab !== null && queuedCtx.ringSab && queuedCtx.ringSab !== bootSab
            ? Object.assign({}, queuedCtx, { ringSab: bootSab })
            : queuedCtx;
        if (safePost(nextWorker, ctxToPost)) {
          applyContextStateTracking(ctxToPost);
        }
      }

      return initPayload;
    }

    function setWorker(nextWorker, readyOverride) {
      if (destroyed) {
        return false;
      }
      const prevWorker = worker;
      if (prevWorker && prevWorker !== nextWorker && onResetWorker) {
        try {
          onResetWorker(prevWorker);
        } catch {
          // Ignore worker reset callback errors.
        }
      }
      if (!nextWorker || typeof nextWorker.postMessage !== 'function') {
        worker = null;
        workerReady = false;
        initPosted = false;
        attachedRingSab = null;
        return false;
      }
      worker = nextWorker;
      attachedRingSab = null;
      const isReady = readyOverride !== undefined ? Boolean(readyOverride) : true;
      workerReady = isReady;
      initPosted = isReady;
      if (isReady) {
        flushPendingToActiveWorker();
      }
      return true;
    }

    function onWorkerReady(readyWorker) {
      if (destroyed) {
        return { flushedRingSab: false, flushedContextState: false };
      }
      if (readyWorker && typeof readyWorker.postMessage === 'function') {
        if (!worker) {
          worker = readyWorker;
        } else if (worker !== readyWorker) {
          return { flushedRingSab: false, flushedContextState: false };
        }
      }
      if (!worker) {
        return { flushedRingSab: false, flushedContextState: false };
      }
      workerReady = true;
      initPosted = true;
      return flushPendingToActiveWorker();
    }

    function clearPending() {
      pendingRingAttach = null;
      pendingContextState = null;
    }

    function reset() {
      const prevWorker = worker;
      worker = null;
      workerReady = false;
      initPosted = false;
      destroyed = false;
      attachedRingSab = null;
      pendingRingAttach = null;
      pendingContextState = null;
      lastOutputState = null;
      lastSampleRate = null;
      if (prevWorker && onResetWorker) {
        try {
          onResetWorker(prevWorker);
        } catch {
          // Ignore worker reset callback errors.
        }
      }
    }

    function destroy(destroyOpts = {}) {
      const opts = destroyOpts && typeof destroyOpts === 'object' ? destroyOpts : {};
      const prevWorker = worker;
      if (opts.sendStop === true && prevWorker && typeof prevWorker.postMessage === 'function') {
        safePost(prevWorker, { type: 'stop', stop: true });
      }
      reset();
      destroyed = true;
    }

    function getState() {
      return {
        hasWorker: worker !== null,
        workerReady,
        initPosted,
        ringSabAttached: attachedRingSab !== null,
        outputState: lastOutputState,
        sampleRate: lastSampleRate,
        hasPendingRingSab: pendingRingAttach !== null,
        hasPendingContextState: pendingContextState !== null,
        destroyed,
      };
    }

    return {
      initWorker,
      setWorker,
      onWorkerReady,
      handleAttachRingSab,
      handleAudioContextState,
      flushPending: flushPendingToActiveWorker,
      clearPending,
      reset,
      destroy,
      dispose: destroy,
      getState,
    };
  }

  function resolveInputStatePointerGetter(mod, explicitGetter) {
    if (typeof explicitGetter === 'function') {
      return explicitGetter;
    }
    if (!mod || typeof mod !== 'object') {
      return null;
    }
    if (typeof mod._playgta6_get_input_state_ptr === 'function') {
      return () => mod._playgta6_get_input_state_ptr();
    }
    if (mod.asm && typeof mod.asm.playgta6_get_input_state_ptr === 'function') {
      return () => mod.asm.playgta6_get_input_state_ptr();
    }
    if (mod.wasmExports && typeof mod.wasmExports.playgta6_get_input_state_ptr === 'function') {
      return () => mod.wasmExports.playgta6_get_input_state_ptr();
    }
    return null;
  }

  function makeInactiveInputBridgeHandle() {
    return {
      active: false,
      inputStatePtr: 0,
      syncNow() {
        return false;
      },
      stop() {},
      getStats() {
        return {
          active: false,
          stopped: true,
          inputStatePtr: 0,
          syncCount: 0,
          lastSrcSeq: 0,
          lastDstSeq: 0,
          bufferReacquires: 0,
          waitAsyncWakeups: 0,
          pollTicks: 0,
        };
      },
    };
  }

  /**
   * Bridge browser `InputBridge` (`inputSab`, 40-byte `playgta6::InputState` seqlock) into the
   * Wasm64 runtime's static linear-memory `InputState` exported via `_playgta6_get_input_state_ptr`.
   *
   * - Degrades cleanly (returns an inactive no-op handle) when `inputSab` is absent or the `.wasm`
   *   build does not export `_playgta6_get_input_state_ptr` (or returns 0 / 0n).
   * - Re-acquires `Int32Array(wasmMemory.buffer, ptr, 10)` automatically whenever linear memory
   *   grows or its backing buffer is replaced.
   * - Uses `Atomics.waitAsync` (default 250 ms timeout, woken instantaneously via `Atomics.notify`)
   *   when available, paired with a lightweight periodic fallback interval (50 ms default when
   *   `waitAsync` is active, or `pollIntervalMs` when explicitly specified / `waitAsync` unavailable)
   *   so writers that omit `Atomics.notify` never miss an edge without burning loader CPU when idle.
   */
  function startInputSabBridge(options = {}) {
    const srcBuf = options && options.inputSab ? options.inputSab : null;
    if (!isSupportedInputBuffer(srcBuf)) {
      return makeInactiveInputBridgeHandle();
    }

    const mod = options && options.module && typeof options.module === 'object' ? options.module : null;
    const ptrGetter = resolveInputStatePointerGetter(mod, options.getInputStatePtr);
    if (!ptrGetter) {
      return makeInactiveInputBridgeHandle();
    }

    let rawPtr;
    try {
      rawPtr = ptrGetter();
    } catch {
      return makeInactiveInputBridgeHandle();
    }
    if (rawPtr === null || rawPtr === undefined || rawPtr === 0 || rawPtr === 0n) {
      return makeInactiveInputBridgeHandle();
    }

    let inputStatePtr = 0;
    try {
      inputStatePtr = ptrToNumber(rawPtr, 'inputStatePtr');
    } catch {
      return makeInactiveInputBridgeHandle();
    }
    if (inputStatePtr <= 0 || (inputStatePtr & 3) !== 0) {
      return makeInactiveInputBridgeHandle();
    }

    const hasExplicitPollInterval =
      typeof options.pollIntervalMs === 'number' &&
      Number.isFinite(options.pollIntervalMs) &&
      options.pollIntervalMs > 0;
    const pollIntervalMs = hasExplicitPollInterval
      ? Math.max(1, Math.floor(options.pollIntervalMs))
      : DEFAULT_INPUT_BRIDGE_POLL_MS;
    const waitAsyncTimeoutMs =
      typeof options.waitAsyncTimeoutMs === 'number' &&
      Number.isFinite(options.waitAsyncTimeoutMs) &&
      options.waitAsyncTimeoutMs > 0
        ? Math.max(1, Math.floor(options.waitAsyncTimeoutMs))
        : Math.max(pollIntervalMs, DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_TIMEOUT_MS);

    const atomics =
      options.atomicsObj !== undefined
        ? options.atomicsObj
        : typeof Atomics === 'object' && Atomics !== null
          ? Atomics
          : null;
    const setIntervalFn =
      options.setIntervalFn !== undefined
        ? options.setIntervalFn
        : typeof setInterval === 'function'
          ? setInterval
          : null;
    const clearIntervalFn =
      options.clearIntervalFn !== undefined
        ? options.clearIntervalFn
        : typeof clearInterval === 'function'
          ? clearInterval
          : null;

    const isSharedSrc = isSharedArrayBufferValue(srcBuf);
    const srcI32 = new Int32Array(srcBuf, 0, INPUT_STATE_WORDS);
    const useSrcAtomics = canUseAtomicsOnInt32View(atomics, srcI32, isSharedSrc);

    const loadSrc = (idx) => (useSrcAtomics ? atomics.load(srcI32, idx) : srcI32[idx]);
    const exchangeSrc = (idx, val) => {
      if (useSrcAtomics && typeof atomics.exchange === 'function') {
        return atomics.exchange(srcI32, idx, val);
      }
      const prev = srcI32[idx];
      srcI32[idx] = val | 0;
      return prev;
    };

    function resolveWasmBuffer() {
      const raw =
        typeof options.getMemory === 'function'
          ? options.getMemory()
          : options.memory ||
            (mod &&
              (mod.wasmMemory ||
                (mod.HEAPU8 && mod.HEAPU8.buffer) ||
                (mod.HEAP32 && mod.HEAP32.buffer) ||
                (mod.asm && mod.asm.memory) ||
                (mod.wasmExports && mod.wasmExports.memory))) ||
            null;
      const buf = resolveBuffer(raw);
      if (!buf || buf.detached || buf.byteLength < inputStatePtr + INPUT_STATE_BYTES) {
        return null;
      }
      return buf;
    }

    let cachedDstBuf = null;
    let cachedDstI32 = null;
    let cachedDstUseAtomics = false;
    let bufferReacquires = 0;

    function acquireDstView() {
      const buf = resolveWasmBuffer();
      if (!buf) {
        cachedDstBuf = null;
        cachedDstI32 = null;
        cachedDstUseAtomics = false;
        return null;
      }
      if (buf !== cachedDstBuf || !cachedDstI32) {
        if (cachedDstBuf !== null) {
          bufferReacquires += 1;
        }
        cachedDstBuf = buf;
        cachedDstI32 = new Int32Array(buf, inputStatePtr, INPUT_STATE_WORDS);
        cachedDstUseAtomics = canUseAtomicsOnInt32View(
          atomics,
          cachedDstI32,
          isSharedArrayBufferValue(buf),
        );
      }
      return cachedDstI32;
    }

    const loadDst = (dst, idx) => (cachedDstUseAtomics ? atomics.load(dst, idx) : dst[idx]);
    const storeDst = (dst, idx, val) => {
      if (cachedDstUseAtomics) {
        atomics.store(dst, idx, val | 0);
      } else {
        dst[idx] = val | 0;
      }
    };
    const addDst = (dst, idx, delta) => {
      if (cachedDstUseAtomics) {
        atomics.add(dst, idx, delta | 0);
      } else {
        dst[idx] = (dst[idx] + delta) | 0;
      }
    };

    // Pre-allocated 9-word payload scratch (buttons, mouse_dx, mouse_dy, 6 x f32 axes/triggers).
    const payloadWords = new Int32Array(INPUT_STATE_WORDS - 1);

    let stopped = false;
    let hasSynced = false;
    let lastSrcSeq = 0;
    let dstSeq = 0;
    let syncCount = 0;
    let waitAsyncWakeups = 0;
    let pollTicks = 0;
    let waitAsyncEnabled =
      options.useWaitAsync !== false &&
      isSharedSrc &&
      Boolean(atomics && typeof atomics.waitAsync === 'function');
    let waitAsyncInFlight = false;
    let intervalId = null;

    function readConsistentSnapshot() {
      for (let attempt = 0; attempt < INPUT_SNAPSHOT_MAX_RETRIES; attempt += 1) {
        const seqBefore = loadSrc(0) >>> 0;
        if ((seqBefore & 1) !== 0) {
          continue;
        }
        for (let w = 1; w < INPUT_STATE_WORDS; w += 1) {
          payloadWords[w - 1] = loadSrc(w);
        }
        const seqAfter = loadSrc(0) >>> 0;
        if (seqBefore === seqAfter) {
          return seqBefore;
        }
      }
      return -1;
    }

    function hasNonZeroPayload() {
      for (let i = 0; i < payloadWords.length; i += 1) {
        if (payloadWords[i] !== 0) {
          return true;
        }
      }
      return false;
    }

    function writeSnapshotToWasm() {
      const dst = acquireDstView();
      if (!dst) {
        return false;
      }

      const existingDstSeq = loadDst(dst, 0) >>> 0;
      const baseSeq = existingDstSeq > dstSeq ? existingDstSeq : dstSeq;
      const oddSeq = ((baseSeq & 1) !== 0 ? baseSeq : baseSeq + 1) >>> 0;
      const nextEvenSeq = (oddSeq + 1) >>> 0;

      // Drain accumulated mouse deltas atomically from inputSab so we neither drop nor double-count.
      const dx = payloadWords[1] !== 0 ? exchangeSrc(2, 0) : 0;
      const dy = payloadWords[2] !== 0 ? exchangeSrc(3, 0) : 0;

      // Seqlock write matching MonotonicSeq & EvenOddSeqlock in runtime/os/game_input.cpp:
      // odd seq -> write 36-byte payload -> even seq.
      storeDst(dst, 0, oddSeq | 0);
      storeDst(dst, 1, payloadWords[0]);
      if (dx !== 0) {
        addDst(dst, 2, dx);
      }
      if (dy !== 0) {
        addDst(dst, 3, dy);
      }
      for (let w = 4; w < INPUT_STATE_WORDS; w += 1) {
        storeDst(dst, w, payloadWords[w - 1]);
      }
      storeDst(dst, 0, nextEvenSeq | 0);

      dstSeq = nextEvenSeq;
      return true;
    }

    function syncNow(force = false) {
      if (stopped) {
        return false;
      }
      const curSeq = loadSrc(0) >>> 0;
      if (!force && hasSynced && (curSeq & 1) === 0 && curSeq === lastSrcSeq) {
        return false;
      }

      const snapSeq = readConsistentSnapshot();
      if (snapSeq < 0) {
        return false;
      }

      if (!hasSynced) {
        if (!force && snapSeq === 0 && !hasNonZeroPayload()) {
          hasSynced = true;
          lastSrcSeq = 0;
          return false;
        }
        if (!writeSnapshotToWasm()) {
          return false;
        }
        hasSynced = true;
        lastSrcSeq = snapSeq;
        syncCount += 1;
        return true;
      }

      if (!force && snapSeq === lastSrcSeq) {
        return false;
      }

      if (!writeSnapshotToWasm()) {
        return false;
      }
      lastSrcSeq = snapSeq;
      syncCount += 1;
      return true;
    }

    function onWaitAsyncFulfilled(outcome) {
      waitAsyncInFlight = false;
      if (stopped) {
        return;
      }
      if (outcome === 'ok') {
        waitAsyncWakeups += 1;
      }
      const curSeq = (useSrcAtomics ? atomics.load(srcI32, 0) : srcI32[0]) >>> 0;
      if (!hasSynced || curSeq !== lastSrcSeq || (curSeq & 1) !== 0) {
        syncNow(false);
      }
      armWaitAsync(0);
    }

    function onWaitAsyncRejected() {
      waitAsyncInFlight = false;
      waitAsyncEnabled = false;
    }

    function armWaitAsync(syncDepth = 0) {
      if (stopped || !waitAsyncEnabled || waitAsyncInFlight) {
        return;
      }
      const expectedSeq = (hasSynced ? lastSrcSeq : 0) | 0;
      let res;
      try {
        res = atomics.waitAsync(srcI32, 0, expectedSeq, waitAsyncTimeoutMs);
      } catch {
        waitAsyncEnabled = false;
        return;
      }
      if (!res) {
        return;
      }
      if (res.async === false) {
        if (res.value === 'not-equal') {
          const synced = syncNow(false);
          if (synced && !stopped && syncDepth < 4) {
            armWaitAsync(syncDepth + 1);
          }
        }
        return;
      }
      if (res.value && typeof res.value.then === 'function') {
        waitAsyncInFlight = true;
        res.value.then(onWaitAsyncFulfilled, onWaitAsyncRejected);
      }
    }

    // Immediate initial sync on attach, then reactive waitAsync + periodic fallback timer.
    syncNow(false);
    armWaitAsync(0);

    const fallbackIntervalMs =
      !hasExplicitPollInterval && waitAsyncEnabled
        ? Math.max(pollIntervalMs, DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_FALLBACK_POLL_MS)
        : pollIntervalMs;

    if (options.disableFallbackInterval !== true && typeof setIntervalFn === 'function') {
      intervalId = setIntervalFn(() => {
        if (stopped) {
          return;
        }
        pollTicks += 1;
        const curSeq = (useSrcAtomics ? atomics.load(srcI32, 0) : srcI32[0]) >>> 0;
        if (hasSynced && curSeq === lastSrcSeq && (curSeq & 1) === 0) {
          if (!waitAsyncInFlight && waitAsyncEnabled) {
            armWaitAsync(0);
          }
          return;
        }
        syncNow(false);
        if (!waitAsyncInFlight && waitAsyncEnabled) {
          armWaitAsync(0);
        }
      }, fallbackIntervalMs);
    }

    function stop() {
      if (stopped) {
        return;
      }
      stopped = true;
      if (intervalId !== null && typeof clearIntervalFn === 'function') {
        try {
          clearIntervalFn(intervalId);
        } catch {
          // Ignore timer cleanup errors.
        }
        intervalId = null;
      }
      if (waitAsyncInFlight && isSharedSrc && atomics && typeof atomics.notify === 'function') {
        try {
          atomics.notify(srcI32, 0, 1);
        } catch {
          // Ignore notify failures during teardown.
        }
      }
      cachedDstBuf = null;
      cachedDstI32 = null;
      cachedDstUseAtomics = false;
    }

    return {
      active: true,
      inputStatePtr,
      syncNow,
      stop,
      getStats() {
        return {
          active: !stopped,
          stopped,
          inputStatePtr,
          syncCount,
          lastSrcSeq,
          lastDstSeq: dstSeq,
          bufferReacquires,
          waitAsyncWakeups,
          pollTicks,
        };
      },
    };
  }

  // ---------------------------------------------------------------------------
  // Emscripten runtime Module configuration builder
  // ---------------------------------------------------------------------------
  /**
   * Build the Emscripten `createRuntimeModule(...)` configuration object with:
   * - `mainScriptUrlOrBlob` pinned to `dist/runtime.js` (never `loader.js`),
   * - `locateFile` resolving `runtime.wasm` / `runtime.worker.js` cleanly under `dist/`,
   * - `env` + `instantiateWasm` merging `host_log`, `host_httpfs_*`, and `host_wgpu_submit`.
   */
  function buildRuntimeModuleConfig(rawOptions = {}) {
    // Shallow-copy options so nested closures NEVER retain caller-owned raw wire-byte
    // ArrayBuffers (`wasmBinary`, `guestModuleBytes`, `sideModuleBytes`, `preloadedBuffers`, etc.).
    const options =
      rawOptions && typeof rawOptions === 'object' ? Object.assign({}, rawOptions) : {};
    let initialWasmBinary = options.wasmBinary;
    let initialSharedModules = Array.isArray(options.sharedModules) ? options.sharedModules : null;
    let initialSharedModulesByName =
      options.sharedModulesByName && typeof options.sharedModulesByName === 'object'
        ? options.sharedModulesByName
        : null;
    options.wasmBinary = null;
    options.sharedModules = null;
    options.sharedModulesByName = null;
    options.guestModuleBytes = null;
    options.sideModuleBytes = null;
    options.preloadedBuffers = null;
    options.preloadedImages = null;
    options.preloadedAudios = null;

    let boundModule = null;
    const activeReportFn =
      typeof options.reportFn === 'function'
        ? options.reportFn
        : typeof options.report === 'function'
          ? options.report
          : report;
    const activeHttpfsClient =
      options.httpfsClient !== undefined ? options.httpfsClient : (typeof coordinatorDefaults.getHttpfsClient === 'function' ? coordinatorDefaults.getHttpfsClient() : null);
    const activeUserdataStore =
      options.userdataStore !== undefined ? options.userdataStore : (typeof coordinatorDefaults.getUserdataStore === 'function' ? coordinatorDefaults.getUserdataStore() : null);
    const resolveTargetGpuWorker = () =>
      options.gpuWorker !== undefined ? options.gpuWorker : (typeof coordinatorDefaults.getGpuWorker === 'function' ? coordinatorDefaults.getGpuWorker() : null);

    // G66 / W360 read-back: the GPU worker writes ReadbackBuffer / ReadbackTexture results straight
    // into the runtime's shared memory, so it must receive the current SharedArrayBuffer on ALL live
    // paths (including SPSC gpu_ring, instantiateWasm, preRun, onRuntimeInitialized, and after any
    // WebAssembly.Memory.grow() — O(1) reference equality check when unchanged).
    let instantiatedMemory = null;
    let attachedGuestMemory = null;
    let attachedGuestMemoryWorker = null;
    const resolveRuntimeMemory = (modOverride, memoryOverride) => {
      const targetMod =
        modOverride && typeof modOverride === 'object' ? modOverride : boundModule;
      return (
        memoryOverride ||
        options.memory ||
        (targetMod &&
          (targetMod.wasmMemory ||
            (targetMod.HEAPU8 && targetMod.HEAPU8.buffer) ||
            (targetMod.HEAP32 && targetMod.HEAP32.buffer) ||
            (targetMod.asm && targetMod.asm.memory) ||
            (targetMod.wasmExports && targetMod.wasmExports.memory))) ||
        instantiatedMemory ||
        null
      );
    };
    const attachGuestMemoryToGpuWorker = (modOverride, memoryOverride) => {
      const targetWorker = resolveTargetGpuWorker();
      if (!targetWorker || typeof targetWorker.postMessage !== 'function') {
        return false;
      }
      let buffer = null;
      try {
        buffer = resolveBuffer(resolveRuntimeMemory(modOverride, memoryOverride));
      } catch {
        buffer = null;
      }
      if (
        !buffer ||
        (buffer === attachedGuestMemory && targetWorker === attachedGuestMemoryWorker) ||
        typeof SharedArrayBuffer === 'undefined' ||
        !(buffer instanceof SharedArrayBuffer)
      ) {
        return false;
      }
      attachedGuestMemory = buffer;
      attachedGuestMemoryWorker = targetWorker;
      targetWorker.postMessage({ type: 'attach-guest-memory', buffer });
      return true;
    };
    // Attach immediately when options.memory is already a SharedArrayBuffer / shared Wasm memory.
    attachGuestMemoryToGpuWorker();

    const wgpuSubmit =
      typeof options.wgpuSubmit === 'function'
        ? options.wgpuSubmit
        : (bytes) => {
            const targetWorker = resolveTargetGpuWorker();
            if (!targetWorker || typeof targetWorker.postMessage !== 'function') return;
            const cmdBuffer = toTransferableArrayBuffer(bytes);
            if (!cmdBuffer) return;
            attachGuestMemoryToGpuWorker();
            targetWorker.postMessage({ cmdBuffer }, [cmdBuffer]);
          };

    const userLogFn =
      typeof options.log === 'function' ? options.log : (msg) => activeReportFn(`[wasm] ${msg}`);
    const userOnFirstPresent =
      typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
    const userOnFaultRecord =
      typeof options.onFaultRecord === 'function' ? options.onFaultRecord : null;
    const userPrint = typeof options.print === 'function' ? options.print : null;
    const userPrintErr = typeof options.printErr === 'function' ? options.printErr : null;
    const configConsoleObj =
      options.console && typeof options.console.error === 'function'
        ? options.console
        : typeof console !== 'undefined'
          ? console
          : null;
    const configPostToMain =
      typeof options.postToMain === 'function'
        ? options.postToMain
        : typeof coordinatorDefaults.getPostToMain === 'function'
          ? coordinatorDefaults.getPostToMain()
          : null;
    let audioRingController = null;
    let lastModuleFaultRecord = null;
    let lastModuleFaultRecordLine = null;
    let lastModuleFaultRecordConsoleLine = null;
    let flushPipelineDumpInternal = () => Promise.resolve(null);

    const captureModuleFaultRecord = (rawText, meta = {}) => {
      if (typeof rawText !== 'string' || !isFaultRecordLine(rawText)) {
        return null;
      }
      const parsed = parseFaultRecordLine(rawText);
      if (!parsed) {
        return null;
      }
      const formattedLine = rawText.includes('[wasm]') ? rawText : `[wasm] ${rawText}`;
      lastModuleFaultRecord = cloneFaultRecord(parsed);
      lastModuleFaultRecordLine = formattedLine;

      const alreadyEmittedConsole = lastModuleFaultRecordConsoleLine === formattedLine;
      if (!alreadyEmittedConsole) {
        lastModuleFaultRecordConsoleLine = formattedLine;
        emitFaultRecordConsoleError(formattedLine, configConsoleObj);
      }

      if (userOnFaultRecord) {
        try {
          userOnFaultRecord(cloneFaultRecord(parsed), {
            rawLine: formattedLine,
            source: meta.source || 'wasm',
            onAbort: meta.onAbort === true,
          });
        } catch {
          // Fault-record observer errors must never interfere with capture.
        }
      }

      if (typeof coordinatorDefaults.recordCoordinatorFaultRecord === 'function') coordinatorDefaults.recordCoordinatorFaultRecord(parsed, {
        rawLine: formattedLine,
        label: formattedLine,
        source: meta.source || 'wasm',
        onAbort: meta.onAbort === true,
        console: configConsoleObj,
        consoleEmitted: true,
        postToMain: configPostToMain,
        flushDumps: false,
      });

      try {
        const p = flushPipelineDumpInternal({ snapshotFiles: true });
        if (p && typeof p.catch === 'function') {
          p.catch(() => {});
        }
      } catch {
        // Dump flush must never disrupt fault-record delivery.
      }

      return cloneFaultRecord(parsed);
    };

    const logFn = (msg) => {
      if (typeof msg === 'string' && isFaultRecordLine(msg)) {
        captureModuleFaultRecord(msg, { source: 'host_log' });
      }
      if (
        audioRingController &&
        !audioRingController.isAttached() &&
        typeof msg === 'string' &&
        GUEST_AUDIO_MILESTONE_LOG_RE.test(msg)
      ) {
        try {
          audioRingController.notifyGuestMilestone('guest_audio_log');
        } catch {
          // Audio ring milestone probe must never interfere with host_log.
        }
      }
      return userLogFn(msg);
    };

    const handleFirstPresent = (detail) => {
      if (audioRingController && !audioRingController.isAttached()) {
        try {
          audioRingController.notifyGuestMilestone('first_present');
        } catch {
          // Audio ring milestone probe must never interfere with FIRST_PRESENT.
        }
      }
      if (userOnFirstPresent) {
        return userOnFirstPresent(detail);
      }
      return undefined;
    };

    const activeHostImports =
      options.hostImports && typeof options.hostImports === 'object'
        ? options.hostImports
        : createHostImports({
            memory: options.memory || null,
            getMemory: () => {
              const mem = resolveRuntimeMemory();
              attachGuestMemoryToGpuWorker(null, mem);
              return mem;
            },
            log: logFn,
            report: activeReportFn,
            wgpuSubmit,
            gpuRing:
              options.gpuRing !== undefined
                ? options.gpuRing
                : typeof coordinatorDefaults.getGpuRing === 'function'
                  ? coordinatorDefaults.getGpuRing()
                  : null,
            gpuRingLockSab: options.gpuRingLockSab || null,
            onSabRingDrainNeeded: () => {
              const targetWorker = resolveTargetGpuWorker();
              if (!targetWorker || typeof targetWorker.postMessage !== 'function') return;
              attachGuestMemoryToGpuWorker();
              try {
                targetWorker.postMessage({ type: 'drain-ring' });
              } catch {
                // Non-fatal drain-ring poke error.
              }
            },
            httpfsClient: activeHttpfsClient,
            userdataStore: activeUserdataStore,
            onFirstPresent: handleFirstPresent,
            emitFirstPresentLog: options.emitFirstPresentLog === true,
          });

    const rawManifestInput =
      options.guestManifest !== undefined ? options.guestManifest : options.manifest;
    const manifestSummary =
      rawManifestInput !== undefined && rawManifestInput !== null
        ? parseGuestManifest(rawManifestInput)
        : null;

    const manifestRuntimeScriptUrl =
      manifestSummary && manifestSummary.runtimeScriptUrl
        ? resolveSideModuleUrl(
            manifestSummary.runtimeScriptUrl,
            DEFAULT_RUNTIME_SCRIPT_RELATIVE,
            options.locateFileBase,
          )
        : undefined;
    const resolvedRuntimeScriptUrl = resolveRuntimeScriptUrl(
      options.runtimeScriptUrl || manifestRuntimeScriptUrl || undefined,
      options.locationHref,
    );
    const rawDynamicLibraries = sanitizeSideModuleUrls(options.dynamicLibraries);
    const rawSideModuleUrls = sanitizeSideModuleUrls(options.sideModuleUrls);
    const manifestSideModules = manifestSummary ? manifestSummary.sideModules : [];
    const combinedDynamicLibraries = [];
    const seenSideModules = new Set();
    const addSideModuleEntry = (entry) => {
      const key = entry.toLowerCase();
      const baseKey = extractWasmBasename(entry).toLowerCase();
      if (seenSideModules.has(key) || (baseKey && seenSideModules.has(baseKey))) {
        return;
      }
      seenSideModules.add(key);
      if (baseKey) {
        seenSideModules.add(baseKey);
      }
      combinedDynamicLibraries.push(entry);
    };
    for (let i = 0; i < rawDynamicLibraries.length; i += 1) {
      addSideModuleEntry(rawDynamicLibraries[i]);
    }
    for (let i = 0; i < rawSideModuleUrls.length; i += 1) {
      addSideModuleEntry(rawSideModuleUrls[i]);
    }
    if (combinedDynamicLibraries.length === 0 && manifestSideModules.length > 0) {
      for (let i = 0; i < manifestSideModules.length; i += 1) {
        addSideModuleEntry(manifestSideModules[i]);
      }
    }
    const resolvedSideModuleUrls = combinedDynamicLibraries.map((entry) =>
      resolveSideModuleUrl(entry, resolvedRuntimeScriptUrl, options.locateFileBase),
    );

    const locateFile = createRuntimeLocateFile(resolvedRuntimeScriptUrl, options.locateFileBase, {
      reportFn: activeReportFn,
      onProgress: typeof options.onProgress === 'function' ? options.onProgress : null,
      sideModuleNames: combinedDynamicLibraries,
      expectedSideModuleCount:
        manifestSummary && combinedDynamicLibraries.length === 0
          ? manifestSummary.sideModuleCount
          : combinedDynamicLibraries.length,
      indirectDispatch: manifestSummary ? manifestSummary.indirectDispatch : undefined,
      wasmMetrics: manifestSummary ? manifestSummary.wasmMetrics : null,
    });

    const pipelineDumpSyncer =
      options.pipelineDumpSyncer && typeof options.pipelineDumpSyncer === 'object'
        ? options.pipelineDumpSyncer
        : createMemfsPipelineDumpSyncer({
            dumpPipelines: options.dumpPipelines,
            dumpDir: options.dumpDir,
            dumpEndpoint: options.dumpEndpoint,
            intervalMs:
              options.dumpIntervalMs !== undefined ? options.dumpIntervalMs : options.intervalMs,
            maxConcurrentUploads:
              options.dumpMaxConcurrentUploads !== undefined
                ? options.dumpMaxConcurrentUploads
                : options.maxConcurrentUploads,
            fetchFn:
              typeof options.dumpFetchFn === 'function'
                ? options.dumpFetchFn
                : typeof options.fetchFn === 'function'
                  ? options.fetchFn
                  : undefined,
            locationHref: options.locationHref,
            locationSearch: options.locationSearch,
            setIntervalFn: options.dumpSetIntervalFn,
            clearIntervalFn: options.dumpClearIntervalFn,
            nowFn: options.dumpNowFn,
            getModule: () => boundModule,
          });

    let pipelineDumpSyncerStarted = false;
    const attachPipelineDumpSyncer = (mod) => {
      if (!pipelineDumpSyncer || !pipelineDumpSyncer.enabled || pipelineDumpSyncerStarted) {
        return;
      }
      const targetMod = mod && typeof mod === 'object' ? mod : boundModule;
      if (!targetMod || !targetMod.FS) {
        return;
      }
      pipelineDumpSyncerStarted = true;
      try {
        pipelineDumpSyncer.start(targetMod);
      } catch {
        // Pipeline dump sync setup must never block or crash boot.
      }
    };

    const stopPipelineDumpSyncer = () => {
      if (!pipelineDumpSyncer || !pipelineDumpSyncer.enabled) {
        return Promise.resolve(pipelineDumpSyncer ? pipelineDumpSyncer.getStats() : null);
      }
      if (boundModule && boundModule.FS && typeof pipelineDumpSyncer.attachModule === 'function') {
        try {
          pipelineDumpSyncer.attachModule(boundModule);
        } catch {
          // Ignore attach failures during teardown flush.
        }
      }
      try {
        return pipelineDumpSyncer.stop();
      } catch {
        return Promise.resolve(pipelineDumpSyncer.getStats());
      }
    };

    flushPipelineDumpInternal = (flushOpts) => {
      if (!pipelineDumpSyncer || !pipelineDumpSyncer.enabled) {
        return Promise.resolve(pipelineDumpSyncer ? pipelineDumpSyncer.getStats() : null);
      }
      if (boundModule && boundModule.FS && typeof pipelineDumpSyncer.attachModule === 'function') {
        try {
          pipelineDumpSyncer.attachModule(boundModule);
        } catch {
          // Ignore attach failures during explicit flush.
        }
      }
      try {
        return pipelineDumpSyncer.flush(flushOpts);
      } catch {
        return Promise.resolve(pipelineDumpSyncer.getStats());
      }
    };

    const saveSyncController =
      options.saveSyncController && typeof options.saveSyncController === 'object'
        ? options.saveSyncController
        : createSaveSyncController({
            userdataStore: activeUserdataStore,
            intervalMs: options.saveSyncIntervalMs,
            reportFn: activeReportFn,
            setIntervalFn: options.saveSyncSetIntervalFn,
            clearIntervalFn: options.saveSyncClearIntervalFn,
            nowFn: options.saveSyncNowFn,
            getModule: () => boundModule,
          });

    let saveSyncControllerStarted = false;
    const attachSaveSyncController = (mod) => {
      if (!saveSyncController || !saveSyncController.enabled) {
        return;
      }
      const targetMod = mod && typeof mod === 'object' ? mod : boundModule;
      if (!targetMod || !targetMod.FS) {
        return;
      }
      if (typeof saveSyncController.attachModule === 'function') {
        try {
          saveSyncController.attachModule(targetMod);
        } catch {
          // Ignore save sync attach errors.
        }
      }
      if (saveSyncControllerStarted) {
        return;
      }
      saveSyncControllerStarted = true;
      try {
        saveSyncController.start(targetMod);
      } catch {
        // Save sync startup must never block or crash runtime boot.
      }
    };

    const stopSaveSyncController = () => {
      if (!saveSyncController || !saveSyncController.enabled) {
        return Promise.resolve(saveSyncController ? saveSyncController.getStats() : null);
      }
      if (boundModule && boundModule.FS && typeof saveSyncController.attachModule === 'function') {
        try {
          saveSyncController.attachModule(boundModule);
        } catch {
          // Ignore attach failures during teardown flush.
        }
      }
      saveSyncControllerStarted = false;
      try {
        return saveSyncController.stop();
      } catch {
        return Promise.resolve(saveSyncController.getStats());
      }
    };

    const flushUserdataInternal = (flushOpts) => {
      if (!saveSyncController || !saveSyncController.enabled) {
        return Promise.resolve(saveSyncController ? saveSyncController.getStats() : null);
      }
      if (boundModule && boundModule.FS && typeof saveSyncController.attachModule === 'function') {
        try {
          saveSyncController.attachModule(boundModule);
        } catch {
          // Ignore attach failures during explicit flush.
        }
      }
      try {
        return saveSyncController.flush(flushOpts);
      } catch {
        return Promise.resolve(saveSyncController.getStats());
      }
    };

    const preRun = Array.isArray(options.preRun)
      ? [
          (mod) => {
            if (mod && !boundModule) {
              boundModule = mod;
            }
            attachGuestMemoryToGpuWorker(mod);
            attachPipelineDumpSyncer(mod);
          },
          ...options.preRun,
        ]
      : [
          (mod) => {
            boundModule = mod || null;
            if (typeof globalThis !== 'undefined') {
              globalThis.__playgta6RuntimeModule = boundModule;
            }
            if (
              mod &&
              (mod.wasmMemory || (mod.HEAPU8 && mod.HEAPU8.buffer)) &&
              typeof activeHostImports.setMemory === 'function'
            ) {
              activeHostImports.setMemory(mod.wasmMemory || mod.HEAPU8.buffer);
            }
            attachGuestMemoryToGpuWorker(mod);
            attachPipelineDumpSyncer(mod);
            if (!activeUserdataStore || !mod || !mod.FS) return;
            const useRunDep =
              typeof mod.addRunDependency === 'function' &&
              typeof mod.removeRunDependency === 'function';
            if (useRunDep) {
              mod.addRunDependency('userdata-restore');
            }
            activeUserdataStore
              .restoreAll(mod.FS, { timeoutMs: 8000 })
              .then((res) => {
                if (!res || typeof res !== 'object') {
                  activeReportFn('userdata restore skipped: unexpected empty restore result');
                  return;
                }
                if (res.timedOut) {
                  activeReportFn(
                    `userdata restore timed out (continuing boot): ${formatUserdataError(res.error)}`,
                  );
                } else if (res.error && res.restored > 0) {
                  activeReportFn(
                    `userdata restored (${res.restored} files, ${res.skipped || 0} skipped: ${formatUserdataError(res.error)})`,
                  );
                } else if (res.error) {
                  activeReportFn(`userdata restore skipped: ${formatUserdataError(res.error)}`);
                } else {
                  activeReportFn(`userdata restored (${res.restored} files)`);
                }
              })
              .catch((err) => {
                activeReportFn(`userdata restore warning: ${formatUserdataError(err)}`);
              })
              .finally(() => {
                if (useRunDep) {
                  mod.removeRunDependency('userdata-restore');
                }
              });
          },
        ];

    const activeInputSab = options.inputSab !== undefined ? options.inputSab : (typeof coordinatorDefaults.getInputSab === 'function' ? coordinatorDefaults.getInputSab() : null);
    let activeInputBridge = null;

    const stopInputBridge = () => {
      if (activeInputBridge) {
        try {
          activeInputBridge.stop();
        } catch {
          // Ignore input bridge teardown errors.
        }
        activeInputBridge = null;
      }
    };

    const attachInputBridge = (mod) => {
      if (activeInputBridge && activeInputBridge.active) {
        return activeInputBridge;
      }
      const targetMod = mod && typeof mod === 'object' ? mod : boundModule;
      if (!activeInputSab || !targetMod) {
        return null;
      }
      const bridge = startInputSabBridge({
        inputSab: activeInputSab,
        module: targetMod,
        getMemory: () => {
          const mem = resolveRuntimeMemory(targetMod);
          attachGuestMemoryToGpuWorker(targetMod, mem);
          return mem;
        },
        pollIntervalMs: options.inputPollIntervalMs,
      });
      if (bridge && bridge.active) {
        activeInputBridge = bridge;
        return bridge;
      }
      return null;
    };

    const audioRingRetryOpts =
      options.audioRingRetry && typeof options.audioRingRetry === 'object'
        ? options.audioRingRetry
        : {};
    const resolveConfiguredAudioWorker = () => {
      if (typeof options.getAudioWorker === 'function') {
        return options.getAudioWorker();
      }
      if (options.audioWorker !== undefined) {
        return options.audioWorker;
      }
      return typeof coordinatorDefaults.getAudioWorker === 'function' ? coordinatorDefaults.getAudioWorker() : null;
    };
    const checkConfiguredAudioWorkerReady = () => {
      if (typeof options.isAudioWorkerReady === 'function') {
        try {
          return Boolean(options.isAudioWorkerReady());
        } catch {
          return false;
        }
      }
      if (options.audioWorker !== undefined || typeof options.getAudioWorker === 'function') {
        return true;
      }
      return typeof coordinatorDefaults.getAudioWorkerReady === 'function' ? Boolean(coordinatorDefaults.getAudioWorkerReady()) : false;
    };

    audioRingController = createAudioRingAttachmentController({
      getModule: () => boundModule,
      getAudioWorker: resolveConfiguredAudioWorker,
      isAudioWorkerReady: checkConfiguredAudioWorkerReady,
      getAttachOptions: (targetMod) => ({
        getMemory: () =>
          resolveRuntimeMemory() || resolveRuntimeMemoryBuffer(targetMod, null) || null,
        pointerSize: options.audioRingPointerSize,
        autoPump: options.audioRingAutoPump,
      }),
      retryIntervalMs:
        options.audioRingRetryIntervalMs !== undefined
          ? options.audioRingRetryIntervalMs
          : audioRingRetryOpts.retryIntervalMs !== undefined
            ? audioRingRetryOpts.retryIntervalMs
            : options.retryIntervalMs,
      maxRetries:
        options.audioRingMaxRetries !== undefined
          ? options.audioRingMaxRetries
          : audioRingRetryOpts.maxRetries !== undefined
            ? audioRingRetryOpts.maxRetries
            : options.maxRetries,
      autoRetry: options.audioRingAutoRetry !== false && audioRingRetryOpts.autoRetry !== false,
      retryOnNoExport:
        options.audioRingRetryOnNoExport === true || audioRingRetryOpts.retryOnNoExport === true,
      setTimeoutFn:
        typeof options.audioRingSetTimeoutFn === 'function'
          ? options.audioRingSetTimeoutFn
          : typeof audioRingRetryOpts.setTimeoutFn === 'function'
            ? audioRingRetryOpts.setTimeoutFn
            : undefined,
      clearTimeoutFn:
        typeof options.audioRingClearTimeoutFn === 'function'
          ? options.audioRingClearTimeoutFn
          : typeof audioRingRetryOpts.clearTimeoutFn === 'function'
            ? audioRingRetryOpts.clearTimeoutFn
            : undefined,
      onAttached: (res, telemetry) => {
        try {
          if (res && res.descriptor) {
            activeReportFn(
              `[audio] audio_ring_attached=true sampleRate=${res.descriptor.sampleRate} channels=${res.descriptor.channels} capacity=${res.descriptor.capacity} retries=${telemetry.audioRingRetryCount}`,
            );
          }
        } catch {
          // Audio attach telemetry report must never break runtime execution.
        }
      },
    });

    const resetAudioRingAttachment = () => {
      audioRingController.reset();
    };

    const attachAudioRing = (mod, workerOverride, attachOpts) => {
      if (mod && typeof mod === 'object' && !boundModule) {
        boundModule = mod;
      }
      return audioRingController.attach(mod, workerOverride, attachOpts);
    };

    const notifyAudioWorkerReady = (workerOverride) =>
      audioRingController.onAudioWorkerReady(workerOverride);

    const onAudioWorkerReady = notifyAudioWorkerReady;

    const setAudioWorker = (nextWorker, readyOverride) =>
      audioRingController.setAudioWorker(nextWorker, readyOverride);

    const notifyGuestMilestone = (milestoneName) =>
      audioRingController.notifyGuestMilestone(milestoneName);

    const scheduleConfigAudioRingRetry = (retryOpts) =>
      audioRingController.schedule(retryOpts);

    const stopAudioRingRetry = () => {
      audioRingController.stop();
    };

    const getAudioRingTelemetry = () => audioRingController.getTelemetry();

    let activePrewarmBridge = null;

    const stopPrewarmBridge = (stopOpts = {}) => {
      const bridge = activePrewarmBridge;
      if (!bridge) {
        return Promise.resolve(null);
      }
      const shouldSave = Boolean(stopOpts && stopOpts.save);
      if (shouldSave && typeof bridge.stop === 'function') {
        try {
          const p = bridge.stop({ save: true });
          activePrewarmBridge = null;
          return Promise.resolve(p).finally(() => {
            try {
              bridge.destroy();
            } catch {
              // Ignore secondary destroy errors.
            }
          });
        } catch {
          activePrewarmBridge = null;
        }
      }
      activePrewarmBridge = null;
      try {
        bridge.destroy();
      } catch {
        // Ignore prewarm bridge teardown errors.
      }
      return Promise.resolve(null);
    };

    const attachPrewarmBridge = (mod, attachOpts = {}) => {
      const prewarmApi = getPrewarmBridge();
      if (options.prewarmEnabled === false || !prewarmApi || !prewarmApi.PrewarmBridge) {
        return null;
      }
      const targetMod = mod && typeof mod === 'object' ? mod : boundModule;
      if (!targetMod) {
        return null;
      }
      if (activePrewarmBridge && activePrewarmBridge.available) {
        return activePrewarmBridge;
      }
      const mergedOpts = Object.assign(
        {
          module: targetMod,
          getMemory: () =>
            resolveRuntimeMemory(targetMod) || resolveRuntimeMemoryBuffer(targetMod, null) || null,
          gpuWorker:
            typeof options.getGpuWorker === 'function'
              ? options.getGpuWorker()
              : options.gpuWorker !== undefined
                ? options.gpuWorker
                : (typeof coordinatorDefaults.getGpuWorker === 'function' ? coordinatorDefaults.getGpuWorker() : null),
          buildTask: options.prewarmBuildTask,
          maxInFlight: options.prewarmMaxInFlight,
          pollIntervalMs: options.prewarmPollIntervalMs,
          store: options.prewarmStore,
          storeOptions: options.prewarmStoreOptions,
          storeKey: options.prewarmStoreKey,
          isIdle:
            typeof options.prewarmIsIdle === 'function'
              ? options.prewarmIsIdle
              : () =>
                  typeof coordinatorDefaults.isPrewarmIdle === 'function' ? Boolean(coordinatorDefaults.isPrewarmIdle()) : true,
          wasm64: options.prewarmWasm64,
          pointerSize: options.prewarmPointerSize,
          scratchOffset: options.prewarmScratchOffset,
          scratchSize: options.prewarmScratchSize,
          alloc: options.prewarmAlloc,
          free: options.prewarmFree,
          now: options.prewarmNow,
          onProgress: options.onPrewarmProgress,
        },
        attachOpts && typeof attachOpts === 'object' ? attachOpts : {},
      );
      const bridge = createRuntimePrewarmBridge(targetMod, mergedOpts);
      if (!bridge || !bridge.available) {
        return null;
      }
      activePrewarmBridge = bridge;
      if (options.prewarmAutoLoad !== false) {
        Promise.resolve(bridge.loadPersistedList())
          .then(() => {
            if (activePrewarmBridge === bridge && options.prewarmAutoStart !== false) {
              bridge.start();
            }
          })
          .catch(() => {
            if (activePrewarmBridge === bridge && options.prewarmAutoStart !== false) {
              try {
                bridge.start();
              } catch {
                // Non-fatal prewarm start failure.
              }
            }
          });
      } else if (options.prewarmAutoStart !== false) {
        bridge.start();
      }
      return bridge;
    };

    const getPrewarmProgress = () => {
      if (activePrewarmBridge) {
        return activePrewarmBridge.readProgress();
      }
      return readPrewarmProgress(boundModule, {
        getMemory: () =>
          resolveRuntimeMemory(boundModule) || resolveRuntimeMemoryBuffer(boundModule, null) || null,
        wasm64: options.prewarmWasm64,
        pointerSize: options.prewarmPointerSize,
        scratchOffset: options.prewarmScratchOffset,
        scratchSize: options.prewarmScratchSize,
        alloc: options.prewarmAlloc,
        free: options.prewarmFree,
      });
    };

    const getPrewarmDiagnostics = () =>
      activePrewarmBridge ? activePrewarmBridge.getDiagnostics() : null;

    const savePrewarmList = (saveOpts) => {
      if (activePrewarmBridge) {
        return activePrewarmBridge.saveWarmList(saveOpts);
      }
      const bytes = savePrewarmWarmList(boundModule, {
        getMemory: () =>
          resolveRuntimeMemory(boundModule) || resolveRuntimeMemoryBuffer(boundModule, null) || null,
        wasm64: options.prewarmWasm64,
        pointerSize: options.prewarmPointerSize,
        scratchOffset: options.prewarmScratchOffset,
        scratchSize: options.prewarmScratchSize,
        alloc: options.prewarmAlloc,
        free: options.prewarmFree,
      });
      return Promise.resolve({
        ok: bytes !== null,
        bytes,
        byteLength: bytes ? bytes.byteLength : 0,
        persisted: false,
      });
    };

    const handlePrewarmMessage = (msg) =>
      activePrewarmBridge ? activePrewarmBridge.handleWorkerMessage(msg) : false;

    let runtimeExportsSummary = null;
    let instantiatedWasmHandler = null;
    let configRef = null;

    const releasePreloadedWireBytes = (releaseOpts = {}) => {
      let releasedBytes = 0;
      let droppedBuffers = 0;
      const releasedFields = [];

      if (
        instantiatedWasmHandler &&
        typeof instantiatedWasmHandler.releasePendingWireBytes === 'function'
      ) {
        const pendingLen = instantiatedWasmHandler.releasePendingWireBytes();
        if (pendingLen > 0) {
          releasedBytes += pendingLen;
          droppedBuffers += 1;
          releasedFields.push('instantiateWasm.pendingWireBytes');
        }
      }

      if (initialWasmBinary) {
        const info = getBinaryWireInfo(initialWasmBinary);
        initialWasmBinary = null;
        if (info && !info.isShared && info.byteLength > 0) {
          recordDroppedWasmWireBytes(info.byteLength, 1);
          releasedBytes += info.byteLength;
          droppedBuffers += 1;
          releasedFields.push('initialWasmBinary');
        }
      }

      const scrubTargets = [
        boundModule,
        configRef,
        releaseOpts && releaseOpts.target ? releaseOpts.target : null,
      ];
      for (let i = 0; i < scrubTargets.length; i += 1) {
        const t = scrubTargets[i];
        if (!t || typeof t !== 'object') continue;
        const res = scrubEmscriptenModuleWireBytes(t, { recordTelemetry: true });
        if (res.releasedBytes > 0 || res.droppedBuffers > 0 || res.releasedFields.length > 0) {
          releasedBytes += res.releasedBytes;
          droppedBuffers += res.droppedBuffers;
          for (let j = 0; j < res.releasedFields.length; j += 1) {
            releasedFields.push(res.releasedFields[j]);
          }
        }
      }

      return { releasedBytes, droppedBuffers, releasedFields };
    };

    const destroyRuntimeConfig = () => {
      const drainPromise = stopPipelineDumpSyncer();
      if (drainPromise && typeof drainPromise.catch === 'function') {
        drainPromise.catch(() => {});
      }
      const saveDrainPromise = stopSaveSyncController();
      if (saveDrainPromise && typeof saveDrainPromise.catch === 'function') {
        saveDrainPromise.catch(() => {});
      }
      stopPrewarmBridge({ save: false });
      stopInputBridge();
      audioRingController.destroy();
      releasePreloadedWireBytes();
      boundModule = null;
      instantiatedMemory = null;
      attachedGuestMemory = null;
      attachedGuestMemoryWorker = null;
      runtimeExportsSummary = null;
    };

    const resetRuntimeConfig = () => {
      stopPrewarmBridge({ save: false });
      stopInputBridge();
      audioRingController.reset();
      attachedGuestMemory = null;
      attachedGuestMemoryWorker = null;
    };

    const userOnRuntimeInitialized =
      typeof options.onRuntimeInitialized === 'function' ? options.onRuntimeInitialized : null;
    const userOnExit = typeof options.onExit === 'function' ? options.onExit : null;
    const userOnAbort = typeof options.onAbort === 'function' ? options.onAbort : null;

    const print = function onPlayGta6Print(text) {
      const isFault = typeof text === 'string' && isFaultRecordLine(text);
      if (isFault) {
        const captured = captureModuleFaultRecord(text, { source: 'print' });
        if (captured && !userPrint) {
          try {
            activeReportFn(text.includes('[wasm]') ? text : `[wasm] ${text}`);
          } catch {
            // Ignore progress report failures during print capture.
          }
        }
      }
      if (userPrint) {
        return userPrint.apply(this, arguments);
      }
      if (!isFault && configConsoleObj && typeof configConsoleObj.log === 'function') {
        try {
          configConsoleObj.log(text);
        } catch {
          // Ignore console.log failures.
        }
      }
      return undefined;
    };

    const printErr = function onPlayGta6PrintErr(text) {
      const isFault = typeof text === 'string' && isFaultRecordLine(text);
      if (isFault) {
        captureModuleFaultRecord(text, { source: 'printErr' });
        try {
          activeReportFn(text.includes('[wasm]') ? text : `[wasm] ${text}`);
        } catch {
          // Ignore progress report failures during printErr capture.
        }
      } else if (boundModule) {  // a wasm trap: what the trapped thread was doing (fault_context_table.js, #2419)
        const fct = (root && root.PlayGta6FaultContextTable) || (typeof require === 'function' ? safeRequire('./fault_context_table.js') : null);
        if (fct) fct.reportWasmTrap(boundModule, text, (line) => captureModuleFaultRecord(line, { source: 'wasm-trap' }), activeReportFn);
      }
      if (userPrintErr) {
        return userPrintErr.apply(this, arguments);
      }
      if (!isFault && configConsoleObj && typeof configConsoleObj.error === 'function') {
        try {
          configConsoleObj.error(text);
        } catch {
          // Ignore console.error failures.
        }
      }
      return undefined;
    };

    const onRuntimeInitialized = function onPlayGta6RuntimeInitialized() {
      const mod = this && typeof this === 'object' ? this : boundModule;
      if (mod && !boundModule) {
        boundModule = mod;
      }
      // W371 (#663): Inspect fast-boot exports cleanly without expecting or calling `_main`.
      if (mod && typeof mod === 'object') {
        runtimeExportsSummary = inspectRuntimeExports(mod);
      }
      // W351 / #2391 (#1077): Drop raw Emscripten `Module.wasmBinary`, `Module.preloadedImages`,
      // `Module.preloadedAudios`, and any raw wire bytes attached to `sharedModules` /
      // `sharedModulesByName` immediately once compiled/initialized.
      if (mod && typeof mod === 'object') {
        scrubEmscriptenModuleWireBytes(mod, { recordTelemetry: true });
      }
      if (
        instantiatedWasmHandler &&
        typeof instantiatedWasmHandler.releasePendingWireBytes === 'function'
      ) {
        instantiatedWasmHandler.releasePendingWireBytes();
      }
      attachGuestMemoryToGpuWorker(mod);
      attachPipelineDumpSyncer(mod);
      attachSaveSyncController(mod);
      attachInputBridge(mod);
      attachAudioRing(mod);
      try {
        attachPrewarmBridge(mod);
      } catch {
        // Prewarm bridge initialization must never block runtime boot.
      }
      if (userOnRuntimeInitialized) {
        return userOnRuntimeInitialized.apply(this, arguments);
      }
      return undefined;
    };

    const onExit = function onPlayGta6RuntimeExit() {
      // Snapshot and flush any pending MEMFS /pg6_dump files, userdata saves, and warm list BEFORE clearing boundModule.
      const drainPromise = stopPipelineDumpSyncer();
      if (drainPromise && typeof drainPromise.catch === 'function') {
        drainPromise.catch(() => {});
      }
      const saveDrainPromise = stopSaveSyncController();
      if (saveDrainPromise && typeof saveDrainPromise.catch === 'function') {
        saveDrainPromise.catch(() => {});
      }
      const prewarmSavePromise = stopPrewarmBridge({ save: true });
      if (prewarmSavePromise && typeof prewarmSavePromise.catch === 'function') {
        prewarmSavePromise.catch(() => {});
      }
      stopInputBridge();
      resetAudioRingAttachment();
      releasePreloadedWireBytes();
      boundModule = null;
      instantiatedMemory = null;
      attachedGuestMemory = null;
      attachedGuestMemoryWorker = null;
      runtimeExportsSummary = null;
      if (userOnExit) {
        return userOnExit.apply(this, arguments);
      }
      return undefined;
    };

    const onAbort = function onPlayGta6RuntimeAbort(what) {
      // Immediately flush MEMFS /pg6_dump and userdata saves BEFORE teardown clears boundModule.
      const drainPromise = stopPipelineDumpSyncer();
      if (drainPromise && typeof drainPromise.catch === 'function') {
        drainPromise.catch(() => {});
      }
      const saveDrainPromise = stopSaveSyncController();
      if (saveDrainPromise && typeof saveDrainPromise.catch === 'function') {
        saveDrainPromise.catch(() => {});
      }
      const whatText = what !== undefined && what !== null ? String(what) : '';
      if (whatText && isFaultRecordLine(whatText)) {
        captureModuleFaultRecord(whatText, { source: 'onAbort', onAbort: true });
        try {
          activeReportFn(whatText.includes('[wasm]') ? whatText : `[wasm] ${whatText}`);
        } catch {
          // Ignore progress report failures during onAbort capture.
        }
      } else {
        const latched = lastModuleFaultRecord || (typeof coordinatorDefaults.getLastCoordinatorFaultRecord === 'function' ? coordinatorDefaults.getLastCoordinatorFaultRecord() : null);
        if (latched) {
          const latchedLine =
            lastModuleFaultRecordLine ||
            (typeof coordinatorDefaults.getLastCoordinatorFaultRecordLine === 'function' ? coordinatorDefaults.getLastCoordinatorFaultRecordLine() : null) ||
            formatFaultRecordConsoleLine(null, latched);
          if (typeof coordinatorDefaults.recordCoordinatorFaultRecord === 'function') coordinatorDefaults.recordCoordinatorFaultRecord(latched, {
            rawLine: latchedLine,
            label: latchedLine,
            source: 'onAbort',
            onAbort: true,
            console: configConsoleObj,
            postToMain: configPostToMain,
            flushDumps: false,
          });
        }
      }
      stopPrewarmBridge({ save: false });
      stopInputBridge();
      resetAudioRingAttachment();
      releasePreloadedWireBytes();
      boundModule = null;
      instantiatedMemory = null;
      attachedGuestMemory = null;
      attachedGuestMemoryWorker = null;
      runtimeExportsSummary = null;
      if (userOnAbort) {
        return userOnAbort.apply(this, arguments);
      }
      return drainPromise;
    };

    const userdataApiObj = activeHostImports.userdata || {};
    const config = {
      mainScriptUrlOrBlob: resolvedRuntimeScriptUrl,
      locateFile,
      preRun,
      print,
      printErr,
      onRuntimeInitialized,
      onExit,
      onAbort,
      env: activeHostImports.env,
      hostImports: activeHostImports,
      httpfsMailboxSab:
        options.httpfsMailboxSab !== undefined ? options.httpfsMailboxSab : (typeof coordinatorDefaults.getHttpfsMailboxSab === 'function' ? coordinatorDefaults.getHttpfsMailboxSab() : null),
      httpfsMailboxSabs: Array.isArray(options.httpfsMailboxSabs)
        ? options.httpfsMailboxSabs.slice()
        : (typeof coordinatorDefaults.getHttpfsMailboxSabs === 'function' ? coordinatorDefaults.getHttpfsMailboxSabs().slice() : []),
      inputSab: activeInputSab,
      attachGuestMemory: attachGuestMemoryToGpuWorker,
      attachInputBridge,
      stopInputBridge,
      getInputBridge: () => activeInputBridge,
      attachAudioRing,
      notifyAudioWorkerReady,
      onAudioWorkerReady,
      setAudioWorker,
      notifyGuestMilestone,
      scheduleAudioRingRetry: scheduleConfigAudioRingRetry,
      stopAudioRingRetry,
      resetAudioRingAttachment,
      getAudioRingDescriptor: () => audioRingController.getDescriptor(),
      getAudioRingTelemetry,
      attachPrewarmBridge,
      stopPrewarmBridge,
      getPrewarmBridge: () => activePrewarmBridge,
      getPrewarmProgress,
      getPrewarmDiagnostics,
      savePrewarmList,
      handlePrewarmMessage,
      getRuntimeExportsSummary: () =>
        runtimeExportsSummary
          ? {
              hasMain: runtimeExportsSummary.hasMain,
              hasCallMain: runtimeExportsSummary.hasCallMain,
              fastBootExports: runtimeExportsSummary.fastBootExports.slice(),
              mode: runtimeExportsSummary.mode,
            }
          : null,
      reset: resetRuntimeConfig,
      destroy: destroyRuntimeConfig,
      dispose: destroyRuntimeConfig,
      releasePreloadedWireBytes,
      getRetainedWireBytes: () =>
        instantiatedWasmHandler && typeof instantiatedWasmHandler.getRetainedWireBytes === 'function'
          ? instantiatedWasmHandler.getRetainedWireBytes()
          : 0,
      pipelineDumpSyncer,
      getPipelineDumpSyncer: () => pipelineDumpSyncer,
      flushPipelineDumps: (flushOpts) => flushPipelineDumpInternal(flushOpts),
      flushPipelineDump: (flushOpts) => flushPipelineDumpInternal(flushOpts),
      stopPipelineDumpSyncer,
      saveSyncController,
      getSaveSyncController: () => saveSyncController,
      attachSaveSyncController,
      flushUserdata: (flushOpts) => flushUserdataInternal(flushOpts),
      stopSaveSyncController,
      getLastFaultRecord: () =>
        lastModuleFaultRecord ? cloneFaultRecord(lastModuleFaultRecord) : null,
      hostCallbacks: options.hostCallbacks || {
        log: logFn,
        wgpuSubmit,
        httpfsOpen: (relPath) => (activeHttpfsClient ? activeHttpfsClient.open(relPath) : -1),
        httpfsRead: (handle, offset, dst, len) =>
          activeHttpfsClient ? activeHttpfsClient.read(handle, offset, dst, len) : -1,
        httpfsClose: (handle) => (activeHttpfsClient ? activeHttpfsClient.close(handle) : false),
        userdataRestore: userdataApiObj.restore,
        userdataSave: userdataApiObj.save,
        userdataDelete: userdataApiObj.delete,
      },
    };

    configRef = config;

    if (combinedDynamicLibraries.length > 0) {
      config.dynamicLibraries = combinedDynamicLibraries.slice();
      config.sideModuleUrls = resolvedSideModuleUrls.slice();
    }
    if (Array.isArray(initialSharedModules) && initialSharedModules.length > 0) {
      stripWireBytesFromSharedModules(initialSharedModules);
      scrubEmscriptenModuleWireBytes(initialSharedModules, { recordTelemetry: true });
      const compiledOnly = [];
      for (let i = 0; i < initialSharedModules.length; i += 1) {
        const entry = initialSharedModules[i];
        if (isCompiledWasmModule(entry)) {
          compiledOnly.push(entry);
        } else if (entry && typeof entry === 'object' && isCompiledWasmModule(entry.module)) {
          compiledOnly.push(entry.module);
        }
      }
      if (compiledOnly.length > 0) {
        config.sharedModules = compiledOnly;
      }
      initialSharedModules = null;
    }
    if (initialSharedModulesByName && typeof initialSharedModulesByName === 'object') {
      scrubEmscriptenModuleWireBytes(initialSharedModulesByName, { recordTelemetry: true, mapLike: true });
      const compiledByName = {};
      if (initialSharedModulesByName instanceof Map) {
        initialSharedModulesByName.forEach((val, key) => {
          const mod = isCompiledWasmModule(val)
            ? val
            : val && typeof val === 'object' && isCompiledWasmModule(val.module)
              ? val.module
              : null;
          if (mod) compiledByName[String(key)] = mod;
        });
      } else {
        const keys = Object.keys(initialSharedModulesByName);
        for (let i = 0; i < keys.length; i += 1) {
          const val = initialSharedModulesByName[keys[i]];
          const mod = isCompiledWasmModule(val)
            ? val
            : val && typeof val === 'object' && isCompiledWasmModule(val.module)
              ? val.module
              : null;
          if (mod) compiledByName[keys[i]] = mod;
        }
      }
      if (Object.keys(compiledByName).length > 0) {
        config.sharedModulesByName = compiledByName;
      }
      initialSharedModulesByName = null;
    }
    if (manifestSummary) {
      config.indirectDispatch = manifestSummary.indirectDispatch;
      config.wasmMetrics = manifestSummary.wasmMetrics
        ? Object.assign({}, manifestSummary.wasmMetrics)
        : null;
      config.manifestSummary = {
        indirectDispatch: manifestSummary.indirectDispatch,
        sideModules: manifestSummary.sideModules.slice(),
        sideModuleCount: manifestSummary.sideModuleCount,
        wasmMetrics: manifestSummary.wasmMetrics
          ? Object.assign({}, manifestSummary.wasmMetrics)
          : null,
      };
    }
    if (typeof locateFile.getProgress === 'function') {
      config.getSideModuleProgress = () => locateFile.getProgress();
    }

    if (typeof options.instantiateWasm === 'function') {
      config.instantiateWasm = options.instantiateWasm;
      initialWasmBinary = null;
    } else if (options.instantiateWasm !== null && options.instantiateWasm !== false) {
      instantiatedWasmHandler = createInstantiateWasmHandler({
        locateFile,
        hostImports: activeHostImports,
        reportFn: activeReportFn,
        fetchFn: options.fetchFn,
        wasmBinary: initialWasmBinary,
        wasmMetrics: manifestSummary ? manifestSummary.wasmMetrics : null,
        onError: options.onWasmError,
        onMemory: (mem) => {
          instantiatedMemory = mem || null;
          attachGuestMemoryToGpuWorker(null, mem);
        },
      });
      initialWasmBinary = null;
      config.instantiateWasm = instantiatedWasmHandler;
    } else {
      initialWasmBinary = null;
    }

    return config;
  }

  function createRuntimeModuleOptions(overrides = {}) {
    return buildRuntimeModuleConfig(overrides);
  }

  // ---------------------------------------------------------------------------
  // Emscripten pthread pool coordinator & Worker proxy
  // ---------------------------------------------------------------------------
  function hookWorkerEventProperty(worker, propName, observer) {
    let protoDesc = null;
    let proto = Object.getPrototypeOf(worker);
    while (proto && !protoDesc) {
      try {
        protoDesc = Object.getOwnPropertyDescriptor(proto, propName) || null;
      } catch {
        protoDesc = null;
      }
      proto = Object.getPrototypeOf(proto);
    }
    let ownDesc = null;
    try {
      ownDesc = Object.getOwnPropertyDescriptor(worker, propName) || null;
    } catch {
      return null;
    }
    if (ownDesc && !ownDesc.configurable) {
      return null;
    }

    const hasProtoAccessor = Boolean(protoDesc && typeof protoDesc.set === 'function');
    let userHandler =
      !hasProtoAccessor && ownDesc && typeof ownDesc.value === 'function' ? ownDesc.value : null;
    let wrappedHandler = null;

    const makeWrapped = (fn) => {
      if (typeof fn !== 'function') {
        return null;
      }
      return function wrappedWorkerEventHandler(ev) {
        observer(ev);
        return fn.call(this, ev);
      };
    };

    try {
      if (hasProtoAccessor) {
        const existing = protoDesc.get ? protoDesc.get.call(worker) : null;
        if (typeof existing === 'function') {
          userHandler = existing;
          wrappedHandler = makeWrapped(existing);
          protoDesc.set.call(worker, wrappedHandler);
        }
        Object.defineProperty(worker, propName, {
          configurable: true,
          enumerable: protoDesc.enumerable !== false,
          get() {
            return userHandler;
          },
          set(fn) {
            userHandler = typeof fn === 'function' ? fn : null;
            wrappedHandler = makeWrapped(userHandler);
            protoDesc.set.call(worker, wrappedHandler);
          },
        });
      } else {
        wrappedHandler = makeWrapped(userHandler);
        Object.defineProperty(worker, propName, {
          configurable: true,
          enumerable: ownDesc ? ownDesc.enumerable !== false : true,
          get() {
            return wrappedHandler;
          },
          set(fn) {
            userHandler = typeof fn === 'function' ? fn : null;
            wrappedHandler = makeWrapped(userHandler);
          },
        });
      }
    } catch {
      return null;
    }

    let unhooked = false;
    return function unhookWorkerEventProperty() {
      if (unhooked) {
        return;
      }
      unhooked = true;
      const current = userHandler;
      userHandler = null;
      wrappedHandler = null;
      try {
        delete worker[propName];
        if (hasProtoAccessor) {
          if (typeof current === 'function') {
            protoDesc.set.call(worker, current);
          }
        } else {
          worker[propName] = current;
        }
      } catch {
        // Ignore unhook errors on frozen or exotic worker mocks.
      }
    };
  }

  /**
   * Coordinates 52+ concurrent Emscripten `em-pthread` / `em-pthread-<N>` workers:
   * - Delivers `{ __playgta6_httpfs_sab }` immediately before `CMD_LOAD` when available.
   * - Throttles concurrent in-flight `CMD_LOAD` instantiations to `maxConcurrentPthreadLoads`
   *   (0 = unthrottled) so burst spawns do not starve `io_worker.js` / `wgpu_worker.js` or blow V8 memory.
   * - Buffers any `CMD_RUN`, `CMD_OBJECT_TRANSFER`, or interleaved post-load messages (even if posted
   *   before `CMD_LOAD` is dispatched or while `CMD_LOAD` is in flight) and flushes them in strict FIFO
   *   order only AFTER `CMD_LOADED` completes.
   * - Cleans up all worker tracking references on `terminate()` or `'error'` and frees load slots
   *   immediately so queued workers never deadlock or leak memory.
   * - Tracks clean numeric-only telemetry (`pthreadSpawnedCount`, `pthreadActiveCount`,
   *   `pthreadPeakCount`, `pthreadLoadQueueDepth`, `pthreadFailedCount`).
   */
  function createPthreadPoolCoordinator(options = {}) {
    let maxConcurrentLoads = normalizeMaxConcurrentPthreadLoads(
      options.maxConcurrentPthreadLoads,
      DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    );
    const hasExplicitSingleSabOption =
      typeof options.getHttpfsMailboxSab === 'function' || options.httpfsMailboxSab !== undefined;
    const getHttpfsMailboxSab =
      typeof options.getHttpfsMailboxSab === 'function'
        ? options.getHttpfsMailboxSab
        : () => options.httpfsMailboxSab || null;
    const getHttpfsMailboxSabs =
      typeof options.getHttpfsMailboxSabs === 'function'
        ? options.getHttpfsMailboxSabs
        : Array.isArray(options.httpfsMailboxSabs)
          ? () => options.httpfsMailboxSabs
          : null;
    const getGpuRingSab =
      typeof options.getGpuRingSab === 'function'
        ? options.getGpuRingSab
        : () => options.gpuRingSab || null;
    const getGpuRingLockSab =
      typeof options.getGpuRingLockSab === 'function'
        ? options.getGpuRingLockSab
        : () => options.gpuRingLockSab || null;
    const onPthreadTxMessage =
      typeof options.onPthreadTxMessage === 'function' ? options.onPthreadTxMessage : null;
    const getSharedModules =
      typeof options.getSharedModules === 'function'
        ? options.getSharedModules
        : Array.isArray(options.sharedModules)
          ? () => options.sharedModules
          : null;
    const getSharedModuleNames =
      typeof options.getSharedModuleNames === 'function'
        ? options.getSharedModuleNames
        : Array.isArray(options.sharedModuleNames)
          ? () => options.sharedModuleNames
          : null;
    const explicitMessageChannelCtor = options.MessageChannelCtor;
    const onTelemetryChange =
      typeof options.onTelemetryChange === 'function' ? options.onTelemetryChange : null;
    const onInitialPthreadsHydrated =
      typeof options.onInitialPthreadsHydrated === 'function'
        ? options.onInitialPthreadsHydrated
        : null;

    const trackedWorkers = new Map();
    const loadQueue = [];
    const temporaryStagingMaps = new Set();
    let initialHydrationNotified = false;
    let queueHead = 0;
    let queuedCount = 0;
    let activeLoads = 0;
    let draining = false;
    let nextHttpfsMailboxLane = 0;

    let pthreadSpawnedCount = 0;
    let pthreadActiveCount = 0;
    let pthreadPeakCount = 0;
    let pthreadFailedCount = 0;
    let pthreadLoadedCount = 0;
    let unloadedActiveCount = 0;
    let peakConcurrentLoads = 0;
    let pthreadActiveTxPorts = 0;
    let pthreadSharedModulesDelivered = 0;
    const activeTxPorts = new Set();

    function getHttpfsMailboxLaneCount() {
      const rawPool = getHttpfsMailboxSabs ? getHttpfsMailboxSabs() : null;
      if (Array.isArray(rawPool) && rawPool.length > 0) {
        return rawPool.length;
      }
      return getHttpfsMailboxSab() ? 1 : 0;
    }

    function assignNextHttpfsMailboxLane(meta) {
      if (meta && meta.httpfsMailboxSab !== undefined) {
        const explicitSab = meta.httpfsMailboxSab;
        return {
          primarySab: explicitSab,
          laneSab: explicitSab,
          sabs: explicitSab ? [explicitSab] : null,
          laneIndex: explicitSab ? 0 : -1,
          laneCount: explicitSab ? 1 : 0,
        };
      }
      if (meta && Array.isArray(meta.httpfsMailboxSabs) && meta.httpfsMailboxSabs.length > 0) {
        const poolLen = meta.httpfsMailboxSabs.length;
        const laneIndex = nextHttpfsMailboxLane % poolLen;
        nextHttpfsMailboxLane += 1;
        const laneSab = meta.httpfsMailboxSabs[laneIndex] || null;
        return {
          primarySab: laneSab,
          laneSab,
          sabs: meta.httpfsMailboxSabs.slice(),
          laneIndex,
          laneCount: poolLen,
        };
      }
      const rawPool = getHttpfsMailboxSabs ? getHttpfsMailboxSabs() : null;
      if (Array.isArray(rawPool) && rawPool.length > 0) {
        const poolLen = rawPool.length;
        const laneIndex = nextHttpfsMailboxLane % poolLen;
        nextHttpfsMailboxLane += 1;
        const laneSab = rawPool[laneIndex] || null;
        // Preserve __playgta6_httpfs_sab pointing to lane 0 when a legacy single-SAB getter is
        // supplied alongside the multi-lane pool; dedicated preferred lane arrives via
        // __playgta6_httpfs_lane_sab / __playgta6_httpfs_lane and the full dynamic lane pool
        // arrives via __playgta6_httpfs_sabs.
        const primarySab =
          hasExplicitSingleSabOption && poolLen > 1
            ? getHttpfsMailboxSab() || rawPool[0] || laneSab
            : laneSab;
        return {
          primarySab,
          laneSab,
          sabs: rawPool.slice(),
          laneIndex,
          laneCount: poolLen,
        };
      }
      const single = getHttpfsMailboxSab();
      if (!single) {
        return { primarySab: null, laneSab: null, sabs: null, laneIndex: -1, laneCount: 0 };
      }
      nextHttpfsMailboxLane += 1;
      return {
        primarySab: single,
        laneSab: single,
        sabs: null,
        laneIndex: 0,
        laneCount: 1,
      };
    }

    function getTelemetry() {
      return {
        pthreadSpawnedCount,
        pthreadActiveCount,
        pthreadPeakCount,
        pthreadLoadQueueDepth: queuedCount,
        pthreadFailedCount,
        pthreadLoadedCount,
        pthreadActiveLoads: activeLoads,
        pthreadPeakConcurrentLoads: peakConcurrentLoads,
        maxConcurrentPthreadLoads: maxConcurrentLoads,
        pthreadActiveTxPorts,
        pthreadSharedModulesDelivered,
        httpfsMailboxLanes: getHttpfsMailboxLaneCount(),
      };
    }

    function emitTelemetry() {
      if (!onTelemetryChange) {
        return;
      }
      try {
        onTelemetryChange(getTelemetry());
      } catch {
        // Telemetry callbacks must never interfere with pthread scheduling.
      }
    }

    function compactQueueIfNeeded() {
      if (queuedCount === 0 || queueHead >= loadQueue.length) {
        loadQueue.length = 0;
        queueHead = 0;
        return;
      }
      if (queueHead >= 32 && queueHead * 2 >= loadQueue.length) {
        let writeIdx = 0;
        for (let i = queueHead; i < loadQueue.length; i += 1) {
          const item = loadQueue[i];
          if (item && !item.cleanedUp && item.state === 'queued') {
            loadQueue[writeIdx] = item;
            item.queueIndex = writeIdx;
            writeIdx += 1;
          }
        }
        loadQueue.length = writeIdx;
        queueHead = 0;
      }
    }

    function enqueueLoad(entry) {
      entry.state = 'queued';
      entry.queueIndex = loadQueue.length;
      loadQueue.push(entry);
      queuedCount += 1;
    }

    function removeFromLoadQueue(entry) {
      if (entry.queueIndex >= 0 && entry.queueIndex < loadQueue.length) {
        if (loadQueue[entry.queueIndex] === entry) {
          loadQueue[entry.queueIndex] = null;
          queuedCount = Math.max(0, queuedCount - 1);
        }
      }
      entry.queueIndex = -1;
      compactQueueIfNeeded();
    }

    function detachMessageObservers(entry) {
      const worker = entry.worker;
      if (entry.msgListenerInstalled) {
        entry.msgListenerInstalled = false;
        if (worker && typeof worker.removeEventListener === 'function' && entry.onWorkerMessage) {
          try {
            worker.removeEventListener('message', entry.onWorkerMessage);
          } catch {
            // Ignore listener detach errors.
          }
        }
      }
      if (entry.unhookOnMessage) {
        const unhook = entry.unhookOnMessage;
        entry.unhookOnMessage = null;
        try {
          unhook();
        } catch {
          // Ignore listener detach errors.
        }
      }
      entry.onWorkerMessage = null;
    }

    function detachEntryTxPort(entry) {
      if (!entry || !entry.txPort) {
        return;
      }
      const port = entry.txPort;
      entry.txPort = null;
      activeTxPorts.delete(port);
      pthreadActiveTxPorts = Math.max(0, pthreadActiveTxPorts - 1);
      closeMessagePort(port);
    }

    function invokeWorkerPostMessage(origPost, worker, args) {
      const len = args.length;
      if (len === 1) {
        return origPost.call(worker, args[0]);
      }
      if (len === 2) {
        return origPost.call(worker, args[0], args[1]);
      }
      return origPost.apply(worker, args);
    }

    function cleanupEntry(entry, finalState, skipDrain = false) {
      if (!entry || entry.cleanedUp) {
        return;
      }
      entry.cleanedUp = true;

      const prevState = entry.state;
      if (prevState === 'queued') {
        removeFromLoadQueue(entry);
      } else if (prevState === 'loading') {
        activeLoads = Math.max(0, activeLoads - 1);
      }
      if (prevState !== 'loaded') {
        unloadedActiveCount = Math.max(0, unloadedActiveCount - 1);
      }

      entry.state = finalState;
      if (finalState === 'failed') {
        pthreadFailedCount += 1;
      }
      pthreadActiveCount = Math.max(0, pthreadActiveCount - 1);

      if (entry.pendingMessages !== null) {
        entry.pendingMessages.length = 0;
        entry.pendingMessages = null;
      }
      entry.loadArgs = null;

      detachEntryTxPort(entry);
      detachMessageObservers(entry);

      const worker = entry.worker;
      if (entry.errListenerInstalled) {
        entry.errListenerInstalled = false;
        if (worker && typeof worker.removeEventListener === 'function' && entry.onWorkerError) {
          try {
            worker.removeEventListener('error', entry.onWorkerError);
          } catch {
            // Ignore worker hook restoration errors.
          }
        }
      }
      entry.onWorkerError = null;
      if (entry.unhookOnError) {
        const unhookErr = entry.unhookOnError;
        entry.unhookOnError = null;
        try {
          unhookErr();
        } catch {
          // Ignore worker hook restoration errors.
        }
      }
      if (worker && entry.wrappedPostMessage) {
        try {
          if (worker.postMessage === entry.wrappedPostMessage) {
            if (entry.hasOwnPostMessage) {
              worker.postMessage = entry.origPostMessage;
            } else {
              delete worker.postMessage;
            }
          }
        } catch {
          // Ignore worker hook restoration errors.
        }
        entry.wrappedPostMessage = null;
      }
      if (worker && entry.wrappedTerminate) {
        try {
          if (worker.terminate === entry.wrappedTerminate) {
            if (entry.hasOwnTerminate) {
              worker.terminate = entry.origTerminate;
            } else {
              delete worker.terminate;
            }
          }
        } catch {
          // Ignore worker hook restoration errors.
        }
        entry.wrappedTerminate = null;
      }

      entry.worker = null;
      if (worker) {
        trackedWorkers.delete(worker);
      }

      if (!skipDrain) {
        emitTelemetry();
        drainLoadQueue();
      }
    }

    function releasePreloadedWireBytes() {
      let releasedBytes = 0;
      let droppedBuffers = 0;
      temporaryStagingMaps.forEach((staging) => {
        if (!staging || typeof staging !== 'object') return;
        const res = scrubEmscriptenModuleWireBytes(staging, { recordTelemetry: true, mapLike: true });
        releasedBytes += res.releasedBytes;
        droppedBuffers += res.droppedBuffers;
        if (staging instanceof Map) {
          staging.clear();
        }
      });
      temporaryStagingMaps.clear();
      trackedWorkers.forEach((entry) => {
        if (entry && Array.isArray(entry.loadArgs) && entry.loadArgs[0] && typeof entry.loadArgs[0] === 'object') {
          const stripRes = stripWireBytesFromPthreadMessage(entry.loadArgs[0], entry.loadArgs[1]);
          if (entry.loadArgs.length >= 2 && stripRes.transferList !== entry.loadArgs[1]) {
            entry.loadArgs[1] = stripRes.transferList;
          }
          releasedBytes += stripRes.releasedBytes;
          droppedBuffers += stripRes.droppedBuffers;
        }
        if (entry && Array.isArray(entry.pendingMessages)) {
          for (let i = 0; i < entry.pendingMessages.length; i += 1) {
            const pArgs = entry.pendingMessages[i];
            if (Array.isArray(pArgs) && pArgs[0] && typeof pArgs[0] === 'object') {
              const stripRes = stripWireBytesFromPthreadMessage(pArgs[0], pArgs[1]);
              if (pArgs.length >= 2 && stripRes.transferList !== pArgs[1]) {
                pArgs[1] = stripRes.transferList;
              }
              releasedBytes += stripRes.releasedBytes;
              droppedBuffers += stripRes.droppedBuffers;
            }
          }
        }
      });
      return { releasedBytes, droppedBuffers };
    }

    function maybeNotifyInitialPthreadsHydrated() {
      if (
        initialHydrationNotified ||
        pthreadLoadedCount === 0 ||
        queuedCount > 0 ||
        activeLoads > 0 ||
        unloadedActiveCount > 0
      ) {
        return;
      }
      initialHydrationNotified = true;
      loaderMark('pthread.all_ready', { c: pthreadLoadedCount, spawned: pthreadSpawnedCount });
      releasePreloadedWireBytes();
      if (onInitialPthreadsHydrated) {
        try {
          onInitialPthreadsHydrated(getTelemetry());
        } catch {
          // Hydration hooks must never break pthread scheduling.
        }
      }
    }

    function handleWorkerLoaded(entry) {
      if (!entry || entry.cleanedUp) {
        return;
      }
      if (entry.state !== 'loading' && entry.state !== 'queued' && entry.state !== 'spawned') {
        return;
      }
      if (entry.state === 'queued') {
        removeFromLoadQueue(entry);
      } else if (entry.state === 'loading') {
        activeLoads = Math.max(0, activeLoads - 1);
      }

      entry.state = 'loaded';
      entry.loadArgs = null;
      pthreadLoadedCount += 1;
      if (pthreadLoadedCount <= MAX_PTHREAD_MARKS) {
        loaderMark('pthread.worker_ready', { c: pthreadLoadedCount, spawned: pthreadSpawnedCount });
      }
      unloadedActiveCount = Math.max(0, unloadedActiveCount - 1);
      detachMessageObservers(entry);

      const worker = entry.worker;
      const origPost = entry.origPostMessage;
      const queued = entry.pendingMessages;
      entry.pendingMessages = null;

      if (queued !== null && worker && origPost) {
        for (let i = 0; i < queued.length; i += 1) {
          if (entry.cleanedUp || entry.state !== 'loaded') {
            break;
          }
          if (isPthreadRunMessage(queued[i][0])) loaderMarkOnce('pthread.first_run_delivered');
          try {
            invokeWorkerPostMessage(origPost, worker, queued[i]);
          } catch {
            cleanupEntry(entry, 'failed');
            return;
          }
        }
      }

      emitTelemetry();
      drainLoadQueue();
      maybeNotifyInitialPthreadsHydrated();
    }

    function drainLoadQueue() {
      if (draining) {
        return;
      }
      draining = true;
      try {
        while (queuedCount > 0 && (maxConcurrentLoads === 0 || activeLoads < maxConcurrentLoads)) {
          let nextEntry = null;
          while (queueHead < loadQueue.length) {
            const candidate = loadQueue[queueHead];
            loadQueue[queueHead] = null;
            queueHead += 1;
            if (candidate && !candidate.cleanedUp && candidate.state === 'queued') {
              nextEntry = candidate;
              break;
            }
          }
          if (!nextEntry) {
            queuedCount = 0;
            compactQueueIfNeeded();
            break;
          }

          nextEntry.queueIndex = -1;
          queuedCount = Math.max(0, queuedCount - 1);
          compactQueueIfNeeded();

          const loadArgs = nextEntry.loadArgs;
          nextEntry.loadArgs = null;
          if (!loadArgs || !nextEntry.worker || !nextEntry.origPostMessage) {
            cleanupEntry(nextEntry, 'failed');
            continue;
          }

          nextEntry.state = 'loading';
          activeLoads += 1;
          if (activeLoads > peakConcurrentLoads) {
            peakConcurrentLoads = activeLoads;
          }
          emitTelemetry();

          try {
            invokeWorkerPostMessage(nextEntry.origPostMessage, nextEntry.worker, loadArgs);
          } catch {
            cleanupEntry(nextEntry, 'failed');
          }
        }
      } finally {
        draining = false;
      }
    }

    function registerWorker(worker, meta = {}) {
      if (!worker || typeof worker !== 'object') {
        return worker;
      }
      if (trackedWorkers.has(worker)) {
        return worker;
      }

      const origPostMessage = typeof worker.postMessage === 'function' ? worker.postMessage : null;
      const hasOwnPostMessage = Object.prototype.hasOwnProperty.call(worker, 'postMessage');
      const origTerminate = typeof worker.terminate === 'function' ? worker.terminate : null;
      const hasOwnTerminate = Object.prototype.hasOwnProperty.call(worker, 'terminate');

      const workerName =
        meta && typeof meta.name === 'string' ? meta.name : EMSCRIPTEN_PTHREAD_WORKER_NAME;
      const laneAssignment = assignNextHttpfsMailboxLane(meta);
      const sab = laneAssignment.primarySab;
      const laneSab = laneAssignment.laneSab;
      const poolSabs =
        Array.isArray(laneAssignment.sabs) && laneAssignment.sabs.length > 1
          ? laneAssignment.sabs
          : null;

      let coordPort = null;
      let pthreadPort = null;
      if (onPthreadTxMessage && origPostMessage) {
        const mcCtor = resolveMessageChannelCtor(explicitMessageChannelCtor);
        if (mcCtor) {
          try {
            const mc = new mcCtor();
            if (mc && mc.port1 && mc.port2 && typeof mc.port2.postMessage === 'function') {
              coordPort = mc.port1;
              pthreadPort = mc.port2;
              coordPort.onmessage = (ev) => {
                try {
                  onPthreadTxMessage(ev && ev.data !== undefined ? ev.data : ev, workerName, coordPort);
                } catch {
                  // Pthread TX handler errors must never disrupt the coordinator worker loop.
                }
              };
              if (typeof coordPort.unref === 'function') {
                try {
                  coordPort.unref();
                } catch {
                  // Ignore unref failures on non-Node MessagePort implementations.
                }
              }
            } else {
              closeMessagePort(mc && mc.port1);
              closeMessagePort(mc && mc.port2);
            }
          } catch {
            closeMessagePort(coordPort);
            closeMessagePort(pthreadPort);
            coordPort = null;
            pthreadPort = null;
          }
        }
      }

      const gpuRingSab = getGpuRingSab();
      const gpuRingLockSab = gpuRingSab ? getGpuRingLockSab() : null;

      if (origPostMessage && (sab || laneSab || poolSabs || pthreadPort || gpuRingSab)) {
        const bootstrapMsg = {};
        let transferList = null;
        if (sab) {
          bootstrapMsg.__playgta6_httpfs_sab = sab;
        }
        if (laneSab) {
          bootstrapMsg.__playgta6_httpfs_lane_sab = laneSab;
          if (laneAssignment.laneIndex >= 0) {
            bootstrapMsg.__playgta6_httpfs_lane = laneAssignment.laneIndex;
          }
        }
        if (poolSabs) {
          bootstrapMsg.__playgta6_httpfs_sabs = poolSabs;
        }
        if (gpuRingSab) {
          bootstrapMsg.__playgta6_gpu_ring_sab = gpuRingSab;
          if (gpuRingLockSab) {
            bootstrapMsg.__playgta6_gpu_ring_lock_sab = gpuRingLockSab;
          }
        }
        if (pthreadPort) {
          bootstrapMsg.__playgta6_tx_port = pthreadPort;
          transferList = [pthreadPort];
        }
        try {
          if (transferList !== null) {
            origPostMessage.call(worker, bootstrapMsg, transferList);
          } else {
            origPostMessage.call(worker, bootstrapMsg);
          }
        } catch {
          if (coordPort || pthreadPort) {
            closeMessagePort(coordPort);
            closeMessagePort(pthreadPort);
            coordPort = null;
            pthreadPort = null;
            if (sab || laneSab || poolSabs) {
              const fallbackMsg = {};
              if (sab) {
                fallbackMsg.__playgta6_httpfs_sab = sab;
              }
              if (laneSab) {
                fallbackMsg.__playgta6_httpfs_lane_sab = laneSab;
                if (laneAssignment.laneIndex >= 0) {
                  fallbackMsg.__playgta6_httpfs_lane = laneAssignment.laneIndex;
                }
              }
              if (poolSabs) {
                fallbackMsg.__playgta6_httpfs_sabs = poolSabs;
              }
              try {
                origPostMessage.call(worker, fallbackMsg);
              } catch {
                // Non-fatal: BroadcastChannel handshake remains as fallback.
              }
            }
          }
        }
      }

      pthreadSpawnedCount += 1;
      loaderMarkOnce('pthread.spawn_start');
      if (pthreadSpawnedCount <= MAX_PTHREAD_MARKS) loaderMark('pthread.spawn', { c: pthreadSpawnedCount });
      pthreadActiveCount += 1;
      unloadedActiveCount += 1;
      if (pthreadActiveCount > pthreadPeakCount) {
        pthreadPeakCount = pthreadActiveCount;
      }
      if (coordPort) {
        activeTxPorts.add(coordPort);
        pthreadActiveTxPorts += 1;
      }

      const entry = {
        worker,
        name: workerName,
        state: 'spawned',
        cleanedUp: false,
        queueIndex: -1,
        loadArgs: null,
        pendingMessages: null,
        origPostMessage,
        hasOwnPostMessage,
        wrappedPostMessage: null,
        origTerminate,
        hasOwnTerminate,
        wrappedTerminate: null,
        txPort: coordPort,
        httpfsLaneIndex: laneAssignment.laneIndex,
        httpfsLaneSab: laneSab,
        msgListenerInstalled: false,
        errListenerInstalled: false,
        onWorkerMessage: null,
        onWorkerError: null,
        unhookOnMessage: null,
        unhookOnError: null,
      };
      trackedWorkers.set(worker, entry);

      const onWorkerMessage = (ev) => {
        const data = ev && ev.data !== undefined ? ev.data : ev;
        if (isPthreadLoadedMessage(data)) {
          handleWorkerLoaded(entry);
        }
      };
      const onWorkerError = () => {
        cleanupEntry(entry, 'failed');
      };
      entry.onWorkerMessage = onWorkerMessage;
      entry.onWorkerError = onWorkerError;

      if (typeof worker.addEventListener === 'function') {
        try {
          worker.addEventListener('message', onWorkerMessage);
          entry.msgListenerInstalled = true;
        } catch {
          // Ignore non-standard addEventListener failures.
        }
        try {
          worker.addEventListener('error', onWorkerError);
          entry.errListenerInstalled = true;
        } catch {
          // Ignore non-standard addEventListener failures.
        }
      }

      entry.unhookOnMessage = hookWorkerEventProperty(worker, 'onmessage', onWorkerMessage);
      entry.unhookOnError = hookWorkerEventProperty(worker, 'onerror', onWorkerError);

      if (origPostMessage) {
        const wrappedPostMessage = function wrappedPthreadPostMessage(msg, transfer) {
          if (entry.cleanedUp || entry.state === 'terminated' || entry.state === 'failed') {
            return undefined;
          }
          const argCount = arguments.length;
          if (isPthreadRunMessage(msg)) {
            loaderMarkOnce('pthread.first_run_requested');
            if (entry.state === 'loaded') loaderMarkOnce('pthread.first_run_delivered');
          }
          if (isPthreadBootstrapControlMessage(msg)) {
            if (argCount <= 1) return origPostMessage.call(worker, msg);
            if (argCount === 2) return origPostMessage.call(worker, msg, transfer);
            return origPostMessage.apply(worker, arguments);
          }
          if (entry.state === 'loaded') {
            let nextTransfer = transfer;
            if (msg && typeof msg === 'object' && hasPotentialPthreadWireBytes(msg)) {
              const stripRes = stripWireBytesFromPthreadMessage(msg, transfer);
              if (argCount >= 2 && stripRes.transferList !== transfer) {
                nextTransfer = stripRes.transferList;
              }
            }
            if (argCount <= 1) return origPostMessage.call(worker, msg);
            if (argCount === 2) return origPostMessage.call(worker, msg, nextTransfer);
            const callArgs = Array.prototype.slice.call(arguments);
            callArgs[1] = nextTransfer;
            return origPostMessage.apply(worker, callArgs);
          }
          if (isPthreadLoadMessage(msg)) {
            if (entry.state === 'spawned') {
              const callArgs =
                argCount === 1
                  ? [msg]
                  : argCount === 2
                    ? [msg, transfer]
                    : Array.prototype.slice.call(arguments);
              // W351 / W371 / #2391 (#1077): Share compiled WebAssembly.Module objects across ALL 48+
              // pthreads (even if Emscripten passes an empty `sharedModules: []`) and NEVER carry,
              // clone, or transfer raw wire-byte ArrayBuffers alongside compiled modules in CMD_LOAD.
              if (msg && typeof msg === 'object') {
                // Scrub raw wire bytes FIRST (and capture stripped ArrayBuffers for transferList pruning)
                // while preserving all compiled WebAssembly.Module handles.
                if (hasPotentialPthreadWireBytes(msg)) {
                  const preStripRes = stripWireBytesFromPthreadMessage(msg, callArgs[1]);
                  if (callArgs.length >= 2 && preStripRes.transferList !== callArgs[1]) {
                    callArgs[1] = preStripRes.transferList;
                  }
                }
                const shared = getSharedModules ? getSharedModules() : null;
                const incomingSharedIsDict = Boolean(
                  (msg.sharedModules &&
                    typeof msg.sharedModules === 'object' &&
                    !Array.isArray(msg.sharedModules)) ||
                    (msg.cmd === PTHREAD_CMD_LOAD_NUMERIC && !Array.isArray(msg.sharedModules)),
                );
                const hasIncomingShared =
                  (Array.isArray(msg.sharedModules) && msg.sharedModules.length > 0) ||
                  Boolean(
                    msg.sharedModules &&
                      typeof msg.sharedModules === 'object' &&
                      !Array.isArray(msg.sharedModules),
                  ) ||
                  Boolean(msg.sharedModulesByName && typeof msg.sharedModulesByName === 'object') ||
                  (Array.isArray(shared) && shared.length > 0);
                if (hasIncomingShared) {
                  const mergedModules = [];
                  const mergedNames = [];
                  const mergedDict = {};
                  const seenModules = new Set();
                  const seenDictNormNames = new Set();
                  let hasNonEmptyName = false;
                  const addDictKey = (rawKey, mod) => {
                    if (typeof rawKey !== 'string' || rawKey.length === 0 || !mod) return;
                    const norm = (extractWasmBasename(rawKey) || rawKey.trim()).toLowerCase();
                    if (!Object.prototype.hasOwnProperty.call(mergedDict, rawKey) && (!norm || !seenDictNormNames.has(norm))) {
                      mergedDict[rawKey] = mod;
                      if (norm) seenDictNormNames.add(norm);
                    }
                  };
                  const recordMerged = (rawEntry, rawName) => {
                    const m = isCompiledWasmModule(rawEntry)
                      ? rawEntry
                      : rawEntry && typeof rawEntry === 'object' && isCompiledWasmModule(rawEntry.module)
                        ? rawEntry.module
                        : null;
                    if (!m) return;
                    const nameStr =
                      typeof rawName === 'string' && rawName.length > 0
                        ? rawName
                        : rawEntry && typeof rawEntry === 'object' && typeof rawEntry.name === 'string'
                          ? rawEntry.name
                          : '';
                    if (nameStr.length > 0) {
                      hasNonEmptyName = true;
                      addDictKey(nameStr, m);
                    }
                    if (!seenModules.has(m)) {
                      seenModules.add(m);
                      mergedModules.push(m);
                      mergedNames.push(nameStr);
                    }
                  };
                  if (Array.isArray(msg.sharedModules)) {
                    const msgNames = Array.isArray(msg.__playgta6_shared_module_names)
                      ? msg.__playgta6_shared_module_names
                      : null;
                    for (let i = 0; i < msg.sharedModules.length; i += 1) {
                      recordMerged(
                        msg.sharedModules[i],
                        msgNames && typeof msgNames[i] === 'string' ? msgNames[i] : '',
                      );
                    }
                  } else if (msg.sharedModules && typeof msg.sharedModules === 'object') {
                    if (msg.sharedModules instanceof Map) {
                      msg.sharedModules.forEach((rawEntry, key) => recordMerged(rawEntry, String(key)));
                    } else {
                      for (const key in msg.sharedModules) {
                        if (!Object.prototype.hasOwnProperty.call(msg.sharedModules, key)) continue;
                        recordMerged(msg.sharedModules[key], key);
                      }
                    }
                  }
                  if (msg.sharedModulesByName && typeof msg.sharedModulesByName === 'object') {
                    if (msg.sharedModulesByName instanceof Map) {
                      msg.sharedModulesByName.forEach((rawEntry, key) => recordMerged(rawEntry, String(key)));
                    } else {
                      for (const key in msg.sharedModulesByName) {
                        if (!Object.prototype.hasOwnProperty.call(msg.sharedModulesByName, key)) {
                          continue;
                        }
                        recordMerged(msg.sharedModulesByName[key], key);
                      }
                    }
                  }
                  if (Array.isArray(shared) && shared.length > 0) {
                    const sharedNames = getSharedModuleNames ? getSharedModuleNames() : null;
                    const hasNamesArr = Array.isArray(sharedNames);
                    for (let i = 0; i < shared.length; i += 1) {
                      const m = shared[i];
                      const name = hasNamesArr && typeof sharedNames[i] === 'string' ? sharedNames[i] : '';
                      recordMerged(m, name);
                    }
                  }
                  if (mergedModules.length > 0) {
                    if (incomingSharedIsDict) {
                      // Preserve Emscripten 7.0.1's plain-object `{ [libName]: WebAssembly.Module }`
                      // dictionary shape so `sharedModules[libName]` zero-copy lookup stays intact!
                      msg.sharedModules = mergedDict;
                    } else {
                      msg.sharedModules = mergedModules;
                      if (hasNonEmptyName) {
                        msg.__playgta6_shared_module_names = mergedNames;
                      }
                    }
                    pthreadSharedModulesDelivered += mergedModules.length;
                    recordSharedModulesDeliveredToPthreads(mergedModules.length);
                    // Run a second pass if mergedModules just populated sharedModules alongside a stray wasmBinary.
                    if (msg.wasmBinary) {
                      const postStripRes = stripWireBytesFromPthreadMessage(msg, callArgs[1]);
                      if (callArgs.length >= 2 && postStripRes.transferList !== callArgs[1]) {
                        callArgs[1] = postStripRes.transferList;
                      }
                    }
                  }
                }
              }
              entry.loadArgs = callArgs;
              enqueueLoad(entry);
              emitTelemetry();
              drainLoadQueue();
            }
            return undefined;
          }
          if (
            entry.state === 'queued' ||
            entry.state === 'loading' ||
            isPthreadPostLoadMessage(msg)
          ) {
            const callArgs =
              argCount === 1
                ? [msg]
                : argCount === 2
                  ? [msg, transfer]
                  : Array.prototype.slice.call(arguments);
            if (msg && typeof msg === 'object' && hasPotentialPthreadWireBytes(msg)) {
              const stripRes = stripWireBytesFromPthreadMessage(msg, callArgs[1]);
              if (callArgs.length >= 2 && stripRes.transferList !== callArgs[1]) {
                callArgs[1] = stripRes.transferList;
              }
            }
            if (entry.pendingMessages === null) {
              entry.pendingMessages = [callArgs];
            } else {
              entry.pendingMessages.push(callArgs);
            }
            return undefined;
          }
          let nextTransfer = transfer;
          if (msg && typeof msg === 'object' && hasPotentialPthreadWireBytes(msg)) {
            const stripRes = stripWireBytesFromPthreadMessage(msg, transfer);
            if (argCount >= 2 && stripRes.transferList !== transfer) {
              nextTransfer = stripRes.transferList;
            }
          }
          if (argCount <= 1) return origPostMessage.call(worker, msg);
          if (argCount === 2) return origPostMessage.call(worker, msg, nextTransfer);
          const callArgs = Array.prototype.slice.call(arguments);
          callArgs[1] = nextTransfer;
          return origPostMessage.apply(worker, callArgs);
        };
        try {
          worker.postMessage = wrappedPostMessage;
          entry.wrappedPostMessage = wrappedPostMessage;
        } catch {
          // Ignore if worker.postMessage is non-writable.
        }
      }

      if (origTerminate) {
        const wrappedTerminate = function wrappedPthreadTerminate() {
          cleanupEntry(entry, 'terminated');
          return origTerminate.apply(worker, arguments);
        };
        try {
          worker.terminate = wrappedTerminate;
          entry.wrappedTerminate = wrappedTerminate;
        } catch {
          // Ignore if worker.terminate is non-writable.
        }
      }

      emitTelemetry();
      return worker;
    }

    function destroy() {
      const entries = Array.from(trackedWorkers.values());
      for (let i = 0; i < entries.length; i += 1) {
        cleanupEntry(entries[i], 'terminated', true);
      }
      trackedWorkers.clear();
      loadQueue.length = 0;
      queueHead = 0;
      queuedCount = 0;
      activeLoads = 0;
      unloadedActiveCount = 0;
      temporaryStagingMaps.clear();
      activeTxPorts.forEach((port) => {
        closeMessagePort(port);
      });
      activeTxPorts.clear();
      pthreadActiveTxPorts = 0;
      emitTelemetry();
    }

    return {
      registerWorker,
      getTelemetry,
      getStats: getTelemetry,
      getTrackedCount: () => trackedWorkers.size,
      getMaxConcurrentPthreadLoads: () => maxConcurrentLoads,
      setMaxConcurrentPthreadLoads(nextLimit) {
        maxConcurrentLoads = normalizeMaxConcurrentPthreadLoads(nextLimit, maxConcurrentLoads);
        emitTelemetry();
        drainLoadQueue();
        return maxConcurrentLoads;
      },
      notifyWorkerLoaded(worker) {
        const entry = trackedWorkers.get(worker);
        if (entry) {
          handleWorkerLoaded(entry);
        }
      },
      notifyWorkerError(worker) {
        const entry = trackedWorkers.get(worker);
        if (entry) {
          cleanupEntry(entry, 'failed');
        }
      },
      notifyWorkerTerminated(worker) {
        const entry = trackedWorkers.get(worker);
        if (entry) {
          cleanupEntry(entry, 'terminated');
        }
      },
      closeTxPorts() {
        trackedWorkers.forEach((entry) => {
          detachEntryTxPort(entry);
        });
        activeTxPorts.clear();
        emitTelemetry();
      },
      isActiveTxPort(port) {
        return Boolean(port && activeTxPorts.has(port));
      },
      getWorkerHttpfsLane(worker) {
        const entry = trackedWorkers.get(worker);
        if (!entry) {
          return null;
        }
        return {
          laneIndex: entry.httpfsLaneIndex,
          sab: entry.httpfsLaneSab,
        };
      },
      resetHttpfsLaneCursor() {
        nextHttpfsMailboxLane = 0;
      },
      broadcastGpuRing(ringSab, lockSab = null) {
        if (!ringSab) return 0;
        let delivered = 0;
        trackedWorkers.forEach((entry) => {
          if (!entry || entry.cleanedUp || !entry.worker || !entry.origPostMessage) return;
          const msg = { __playgta6_gpu_ring_sab: ringSab };
          if (lockSab) msg.__playgta6_gpu_ring_lock_sab = lockSab;
          try {
            entry.origPostMessage.call(entry.worker, msg);
            delivered += 1;
          } catch {
            // Ignore closed/terminated worker postMessage errors.
          }
        });
        return delivered;
      },
      registerTemporaryStagingMap(stagingMap) {
        if (stagingMap && typeof stagingMap === 'object') {
          temporaryStagingMaps.add(stagingMap);
        }
      },
      releasePreloadedWireBytes,
      destroy,
    };
  }

  /**
   * Wrap a `Worker` constructor so `em-pthread` / `em-pthread-<N>` workers redirect to
   * `getRedirectHref()` and register with `coordinator` for `httpfsMailboxSab` delivery,
   * bounded `CMD_LOAD` throttling, strict `CMD_LOAD`-before-`CMD_RUN`/`CMD_OBJECT_TRANSFER`
   * ordering, cleanup on error/terminate, and numeric pthread telemetry.
   */
  function installPthreadWorkerProxy(options = {}) {
    const OriginalWorker = options.WorkerCtor || null;
    if (typeof OriginalWorker !== 'function') {
      return null;
    }
    const coordinator = options.coordinator || createPthreadPoolCoordinator(options);
    const getRedirectHref =
      typeof options.getRedirectHref === 'function'
        ? options.getRedirectHref
        : () => (typeof options.redirectHref === 'string' ? options.redirectHref : '');

    const WrappedWorker = new Proxy(OriginalWorker, {
      construct(target, args, newTarget) {
        const workerOpts = args.length >= 2 ? args[1] : undefined;
        const isEmPthread = Boolean(
          workerOpts &&
            typeof workerOpts === 'object' &&
            isEmscriptenPthreadWorkerName(workerOpts.name),
        );
        let constructArgs = args;
        if (isEmPthread) {
          const redirectHref = getRedirectHref();
          if (typeof redirectHref === 'string' && redirectHref.length > 0) {
            constructArgs = Array.prototype.slice.call(args);
            constructArgs[0] = redirectHref;
          }
        }
        const targetNew = newTarget === WrappedWorker ? target : newTarget;
        const instance = Reflect.construct(target, constructArgs, targetNew);
        if (isEmPthread && instance) {
          coordinator.registerWorker(instance, { name: workerOpts.name });
        }
        return instance;
      },
    });

    return { WrappedWorker, coordinator };
  }

  const api = {
    EMSCRIPTEN_PTHREAD_WORKER_NAME,
    PROGRESS_CHANNEL_NAME,
    PTHREAD_WGPU_CHANNEL_NAME,
    PTHREAD_HTTPFS_SAB_CHANNEL_NAME,
    PTHREAD_TX_MSG_WGPU_SUBMIT,
    PTHREAD_TX_MSG_WGPU_RING_DRAIN,
    PTHREAD_TX_MSG_PROGRESS,
    PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER,
    PTHREAD_TX_MSG_FAULT_RECORD,
    PTHREAD_CMD_LOAD,
    PTHREAD_CMD_LOADED,
    PTHREAD_CMD_RUN,
    PTHREAD_CMD_OBJECT_TRANSFER,
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    WGPU_CMD_POOL_MIN_BYTES,
    WGPU_CMD_POOL_MAX_BYTES,
    WGPU_CMD_POOL_MAX_BUFFERS,
    WGPU_CMD_POOL_MAX_TOTAL_BYTES,
    WGPU_CMD_OOM_CHUNK_BYTES,
    WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES,
    WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS,
    WGPU_CMD_PROACTIVE_SPLIT_BYTES,
    WGPU_CMD_SAB_RING_DEFAULT_CAPACITY_BYTES,
    WGPU_CMD_SAB_RING_WAIT_STEP_MS,
    WGPU_CMD_SAB_RING_WAIT_DEADLINE_MS,
    FAST_BOOT_EXPORT_NAMES,
    HOST_ABI_IMPORT_NAMES,
    GPU_OPCODE_PRESENT,
    GPU_PACKET_HEADER_BYTES,
    INPUT_STATE_BYTES,
    INPUT_STATE_WORDS,
    DEFAULT_INPUT_BRIDGE_POLL_MS,
    DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_TIMEOUT_MS,
    DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_FALLBACK_POLL_MS,
    AUDIO_RING_STRUCT_BYTES_WASM64,
    AUDIO_RING_STRUCT_BYTES_WASM32,
    AUDIO_RING_CHANNELS,
    AUDIO_RING_MIN_CAPACITY_SAMPLES,
    AUDIO_RING_MAX_CAPACITY_SAMPLES,
    AUDIO_RING_MIN_SAMPLE_RATE,
    AUDIO_RING_MAX_SAMPLE_RATE,
    DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS,
    DEFAULT_AUDIO_RING_MAX_RETRIES,
    AUDIO_RING_REASON,
    bindCoordinatorDefaults,
    resolveBuffer,
    readLiveWasmMemoryBytes,
    formatPthreadWorkerErrorEvent,
    copyMemoryBytes,
    toTransferableArrayBuffer,
    createWarmCmdBufferPool,
    createBoundedFallbackChunkPool,
    createSabGpuRingProducer,
    initGpuRingSab,
    asDataView,
    inspectGpuPacketBatchForPresent,
    inspectGpuPacketBatchForBackpressure,
    createHostImports,
    formatUserdataError,
    encodeTestFramePacket,
    inspectRequiredHostAbiImports,
    createPatchedPthreadEnv,
    patchPthreadWasmImports,
    encodeWasmUleb128,
    encodeWasmCustomSection,
    buildSharedWasmModuleDylinkStub,
    extractSharedWasmStubKey,
    extractFetchRequestUrl,
    extractFetchRequestMethod,
    createSharedWasmStubResponse,
    installSharedWasmModuleShim,
    installPthreadHostImportShim,
    bootstrapEmscriptenPthreadWorker,
    inspectRuntimeExports,
    readWasmGlobalOrInt,
    auditIndirectTableAndGotFunc,
    ensureIndirectFunctionTableCapacity,
    extractMemoryFromImports,
    mergeHostImportsIntoWasmImports,
    createInstantiateWasmHandler,
    resolveAudioRingPointerGetter,
    resolveRuntimeMemoryBuffer,
    probePlaygta6AudioRingDescriptor,
    readPlaygta6AudioRingDescriptor,
    resetAttachedRuntimeAudioRing,
    attachRuntimeAudioRing,
    createAudioRingAttachmentController,
    scheduleAudioRingRetry,
    createAudioWorkerInitPayload,
    createAudioWorkerBridge,
    resolveInputStatePointerGetter,
    makeInactiveInputBridgeHandle,
    startInputSabBridge,
    buildRuntimeModuleConfig,
    createRuntimeModuleOptions,
    hookWorkerEventProperty,
    createPthreadPoolCoordinator,
    installPthreadWorkerProxy,
    estimateObjectWireBytes,
    scrubEmscriptenModuleWireBytes,
    stripWireBytesFromPthreadMessage,
    recordStreamingSideModuleCompile,
    getRetainedWireBytesEstimate,
    getWasmImportsMemoryStats,
    resetWasmImportsMemoryStats,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6LoaderWasmImports = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
