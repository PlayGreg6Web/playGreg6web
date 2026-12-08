'use strict';

// Main runtime coordinator worker (keeps the browser DOM thread completely free).
(function initPlayGta6Loader() {
// #2419: V8 keeps 10 frames; pthread stack overflows need the repeating chain. Set before the em-pthread
// early return below, since pthread workers (redirected here) never run the rest of this file.
try { if (!(Error.stackTraceLimit >= 200)) Error.stackTraceLimit = 200; } catch {}
const EMSCRIPTEN_PTHREAD_WORKER_NAME = 'em-pthread';
const PROGRESS_CHANNEL_NAME = 'game-progress';
const PTHREAD_WGPU_CHANNEL_NAME = 'playgta6-wgpu-pthread';
const PTHREAD_HTTPFS_SAB_CHANNEL_NAME = 'playgta6-httpfs-sab';
const PTHREAD_TX_MSG_WGPU_SUBMIT = 'wgpu-submit';
const PTHREAD_TX_MSG_WGPU_RING_DRAIN = 'wgpu-ring-drain';
const PTHREAD_TX_MSG_PROGRESS = 'progress';
const PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER = 'recycle-cmd-buffer';
const PTHREAD_TX_MSG_FAULT_RECORD = 'fault-record';
const FAULT_RECORD_MESSAGE_TYPE = 'fault-record';
const FAULT_RECORD_PREFIX = '[fault-record]';
const FAULT_RECORD_LINE_RE = /\[fault-record\][ \t]*([^\r\n]*)/i;
const FLUSH_PIPELINE_DUMPS_MESSAGE_TYPE = 'flush-pipeline-dumps';
const FLUSH_PIPELINE_DUMP_MESSAGE_TYPE = 'flush-pipeline-dump';
const PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE = 'pipeline-dumps-flushed';
const FLUSH_USERDATA_MESSAGE_TYPE = 'flush-userdata';
const USERDATA_FLUSHED_MESSAGE_TYPE = 'userdata-flushed';
const DEFAULT_SAVE_SYNC_INTERVAL_MS = 2000;
const DEFAULT_SAVE_ROOT = '/userdata/saves';
const USERDATA_ROOT_PREFIX = '/userdata/';
const MAX_SAVE_SYNC_WALK_DEPTH = 16;
const MAX_WASM_CSTRING_BYTES = 1024 * 1024;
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
// #2419: a time-out sends the rest of the batch by postMessage, which is not ordered with the ring: later ring
// batches reach the GPU worker first (a bind group set or created before its layout / pipeline create). The
// worker stalls 1-4 s on pipeline compiles at world load, so wait that out (same in loader_wasm_imports.js).
const WGPU_CMD_SAB_RING_WAIT_DEADLINE_MS = 30000;
const WGPU_CMD_SAB_RING_LONG_WAIT_MS = 2000;  // the old deadline; longer waits are counted and logged
const WGPU_CMD_SAB_RING_MIN_CHUNK_BYTES = 64 * 1024;
const GPU_RING_MAGIC = 0x47505552, GPU_RING_VERSION = 1, GPU_RING_HEADER_BYTES = 64, GPU_RING_HEADER_WORDS = 16, GPU_RING_FLAG_SHUTDOWN = 1, GPU_RING_WAKER_FLAG_ARMED = 1;
const GPU_RING_HDR_MAGIC = 0, GPU_RING_HDR_VERSION = 1, GPU_RING_HDR_CAPACITY = 2, GPU_RING_HDR_RESERVED0 = 3, GPU_RING_HDR_WRITE_POS = 4, GPU_RING_HDR_READ_POS = 5, GPU_RING_HDR_NOTIFY_SEQ = 7, GPU_RING_HDR_WAKER_FLAGS = 9;
const PTHREAD_CMD_LOAD = 'load';
const PTHREAD_CMD_LOADED = 'loaded';
const PTHREAD_CMD_RUN = 'run';
const PTHREAD_CMD_OBJECT_TRANSFER = 'objectTransfer';
const PTHREAD_CMD_LOAD_NUMERIC = 1;
const PTHREAD_CMD_RUN_NUMERIC = 2;
const PTHREAD_CMD_LOADED_NUMERIC = 3;
// Each in-flight CMD_LOAD instantiates the guest parts in a new isolate; all isolates share V8's 4 GiB
// pointer-compression cage. 8 survives warm relaunches with lazy GOT entries (#2419); 16 overflowed it before them.
const DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS = 16;
const DEFAULT_HTTPFS_MAILBOX_LANES = 16;
const DEFAULT_GUEST_MANIFEST_RELATIVE = './dist/guest_manifest.json';
const V8_SIDE_MODULE_CAP_BYTES = 1024 * 1024 * 1024; // 1024 MiB V8 per-module Wasm cap (#663)
const V8_SIDE_MODULE_WARN_RATIO = 0.85; // Emit headroom warning above 85% of 1 GiB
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
// Returns for optional host imports a host env lacks: Emscripten's MAIN_MODULE stub for an undefined
// import calls itself until the stack overflows; these keep the runtime on its non-batched path.
const OPTIONAL_HOST_ABI_FALLBACKS = Object.freeze({ host_httpfs_stat: () => -38n, host_httpfs_readv: () => -1, host_wgpu_device_generation: () => 0 });
function hostAbiImportFn(hostEnv, name) {
  if (typeof hostEnv[name] === 'function') return hostEnv[name];
  return Object.prototype.hasOwnProperty.call(OPTIONAL_HOST_ABI_FALLBACKS, name) ? OPTIONAL_HOST_ABI_FALLBACKS[name] : null;
}
const ALL_HOST_ABI_IMPORT_NAMES = Object.freeze([
  ...HOST_ABI_IMPORT_NAMES,
  ...OPTIONAL_HOST_ABI_IMPORT_NAMES,
]);
const HOST_ABI_IMPORT_SET = new Set(HOST_ABI_IMPORT_NAMES);
const ALL_HOST_ABI_IMPORT_SET = new Set(ALL_HOST_ABI_IMPORT_NAMES);
const GUEST_SIDE_MODULE_BASENAME_RE = /^guest_part_\d+\.wasm$/i;
const DEFAULT_RUNTIME_SCRIPT_RELATIVE = './dist/runtime.js';
const DEFAULT_RUNTIME_SCRIPT_FALLBACK = 'dist/runtime.js';

// GpuPacketHeader / GpuOpcode from runtime/abi/playgta6_abi.h and docs/gpu_commands.md.
// Present is opcode 7 (ClearColor is 2). Detecting opcode 2 as Present would dismiss splash on clear.
const GPU_PACKET_HEADER_BYTES = 8;
const GPU_OPCODE_WRITE_BUFFER = 4;
const GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES = 16;
const GPU_OPCODE_PRESENT = 7;

// playgta6::InputState (40 bytes = 10 x 32-bit words, runtime/abi/playgta6_abi.h & docs/wasm_abi.md).
const INPUT_STATE_BYTES = 40;
const INPUT_STATE_WORDS = 10;
const DEFAULT_INPUT_BRIDGE_POLL_MS = 16;
const DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_TIMEOUT_MS = 250;
const DEFAULT_INPUT_BRIDGE_WAIT_ASYNC_FALLBACK_POLL_MS = 50;
const INPUT_SNAPSHOT_MAX_RETRIES = 64;
// Playgta6AudioRing (runtime/os/audio_downmix.h): 40 bytes on Wasm64 (8-byte uintptr_t + 4-byte
// padding at +20), 24 bytes on Wasm32 (4-byte uintptr_t).
const AUDIO_RING_STRUCT_BYTES_WASM64 = 40;
const AUDIO_RING_STRUCT_BYTES_WASM32 = 24;
const AUDIO_RING_CHANNELS = 2;
const AUDIO_RING_MIN_CAPACITY_SAMPLES = 2;
const AUDIO_RING_MAX_CAPACITY_SAMPLES = 1 << 24;
const AUDIO_RING_MIN_SAMPLE_RATE = 8000;
const AUDIO_RING_MAX_SAMPLE_RATE = 384000;
const DEFAULT_AUDIO_RING_RETRY_INTERVAL_MS = 250;
const DEFAULT_AUDIO_RING_MAX_RETRIES = 120; // 120 * 250ms = 30s bounded retry window
const AUDIO_RING_REASON = Object.freeze({
  OK: 'ok',
  NULL_PTR: 'null_ptr',
  NO_EXPORT: 'no_export',
  WORKER_NOT_READY: 'worker_not_ready',
  INVALID_STRUCT: 'invalid_struct',
});
const GUEST_AUDIO_MILESTONE_LOG_RE =
  /(?:xaudio2|playgta6_audio_ring|audio[\s_-]*ring|spatial[\s_-]*audio|audio[\s_-]*downmix|wasapi|iaudiorenderclient)/i;
const DEFAULT_MEMFS_PIPELINE_DUMP_DIR = '/pg6_dump';
const DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT = '/__pg6_dump/';
const DEFAULT_MEMFS_PIPELINE_DUMP_INTERVAL_MS = 3000;
const DEFAULT_MEMFS_PIPELINE_DUMP_MAX_CONCURRENT_UPLOADS = 4;
const MAX_MEMFS_DUMP_WALK_DEPTH = 16;
const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
const utf8Encoder = new TextEncoder();
// Must stay above the em-pthread early-return bootstrap below so pthread workers never hit TDZ.
const SHARED_WASM_STUB_CUSTOM_SECTION_NAME = 'pg6.shared.ref';
const SHARED_WASM_STUB_MAX_BYTES = 16384;
let loaderFaultDiagnosticsApi = null;
let loaderEnvHelpersApi = null;
let loaderAssetManifestApi = null;
let loaderWasmImportsApi = null;

// Emscripten 7.0.1 `-pthread` spawns `new Worker(pthreadMainJs, { name: "em-pthread-" + id })`
// (or legacy `{ name: "em-pthread" }`), which our coordinator Worker Proxy redirects to `loader.js`.
// Detect pthread workers immediately so we bridge `env.host_*` imports and delegate straight
// to `./dist/runtime.js` without overwriting Emscripten's `self.onmessage = handleMessage`.
const initialWorkerScope = typeof self !== 'undefined' ? self : globalThis;
if (isEmscriptenPthreadWorker(initialWorkerScope) && typeof importScripts === 'function') {
  try {
    importScripts('./workers/httpfs_mailbox.js');
  } catch {
    // Degrade safely if httpfs_mailbox.js cannot be loaded inside a pthread worker.
  }
  const pthreadHttpfsMailboxApi =
    (initialWorkerScope && initialWorkerScope.PlayGta6HttpfsMailbox) ||
    (typeof globalThis !== 'undefined' && globalThis.PlayGta6HttpfsMailbox) ||
    null;
  bootstrapEmscriptenPthreadWorker({
    scope: initialWorkerScope,
    importScriptsFn: importScripts,
    runtimeScriptUrl: DEFAULT_RUNTIME_SCRIPT_RELATIVE,
    httpfsMailboxApi: pthreadHttpfsMailboxApi,
  });
  return;
}

if (typeof importScripts === 'function') {
  importScripts('./workers/userdata.js');
  importScripts('./workers/httpfs_mailbox.js');
  importScripts('./workers/loader_bcpack_tables.js');
  try { importScripts('./workers/prewarm_bridge.js'); } catch {}
  try { importScripts('./workers/loader_fault_diagnostics.js'); } catch {}
  try { importScripts('./workers/fault_context_table.js'); } catch {}
  try { importScripts('./workers/loader_env_helpers.js'); } catch {}
  try { importScripts('./workers/loader_marks.js'); } catch {}
  try { importScripts('./workers/loader_asset_manifest.js'); } catch {}
  try { importScripts('./workers/loader_wasm_imports.js'); } catch {}
  try { importScripts('./bootstrap/gpu_budget_policy.js'); } catch {}
}

// kRelaunchSelfExitCode (runtime/os/win32_compat.h, ASCII "RELN"): the title called XLaunchNewGame
// on itself. The runtime exits with it and the page relaunches the boot with the same URL/arguments.
const RELAUNCH_SELF_EXIT_CODE = 0x52454c4e;
const GUEST_RELAUNCH_MESSAGE_TYPE = 'guest-relaunch';

/** Progress payload asking the page to relaunch the guest, or null for any other exit status. */
function guestRelaunchPayload(status) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.guestRelaunchPayload(status);
  }
  if (typeof status !== 'number' || !Number.isFinite(status)) {
    return null;
  }
  if (status >>> 0 !== RELAUNCH_SELF_EXIT_CODE) {
    return null;
  }
  return { type: GUEST_RELAUNCH_MESSAGE_TYPE, exitCode: RELAUNCH_SELF_EXIT_CODE };
}

function postProgress(payload) {
  if (typeof self === 'undefined') {
    return false;
  }
  const BroadcastChannelCtor =
    typeof self.BroadcastChannel === 'function'
      ? self.BroadcastChannel
      : typeof BroadcastChannel === 'function'
        ? BroadcastChannel
        : null;
  return postBroadcastOnce(BroadcastChannelCtor, PROGRESS_CHANNEL_NAME, payload);
}

const userdataApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6Userdata) ||
  (typeof require === 'function' ? require('./workers/userdata.js') : null);
const httpfsMailboxApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6HttpfsMailbox) ||
  (typeof require === 'function' ? require('./workers/httpfs_mailbox.js') : null);
const prewarmBridgeApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6PrewarmBridge) ||
  (typeof require === 'function' ? require('./workers/prewarm_bridge.js') : null);
loaderFaultDiagnosticsApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderFaultDiagnostics) ||
  (typeof require === 'function' ? require('./workers/loader_fault_diagnostics.js') : null);
loaderEnvHelpersApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderEnvHelpers) ||
  (typeof require === 'function' ? require('./workers/loader_env_helpers.js') : null);
loaderAssetManifestApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderAssetManifest) ||
  (typeof require === 'function' ? require('./workers/loader_asset_manifest.js') : null);
loaderWasmImportsApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderWasmImports) ||
  (typeof require === 'function' ? require('./workers/loader_wasm_imports.js') : null);

const loaderMarksApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderMarks) ||
  (typeof require === 'function' ? (() => { try { return require('./workers/loader_marks.js'); } catch { return null; } })() : null);
const gpuBudgetPolicyApi =
  (typeof globalThis !== 'undefined' && globalThis.PlayGta6GpuBudgetPolicy) ||
  (typeof require === 'function' ? (() => { try { return require('./bootstrap/gpu_budget_policy.js'); } catch { return null; } })() : null);
function loaderMark(name, detail) {
  if (loaderMarksApi) loaderMarksApi.mark(name, detail);
}

const userdataStore = userdataApi ? new userdataApi.UserdataStore() : null;
const BOOT_INIT_FORWARD_KEYS =
  (loaderEnvHelpersApi && loaderEnvHelpersApi.BOOT_INIT_FORWARD_KEYS) ||
  Object.freeze([
    'shaderPackUrl',
    'reflectionManifestUrl',
    'pgimUrl',
    'bootBase',
    'gameBase',
    'programManifestUrl',
    // #1077: opt-in `?opfsL2=0` bypass of the io_worker OPFS L2 hot-file cache.
    'opfsL2Enabled',
  ]);
const DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES = 64 * 1024 * 1024;
let lastRenderStateStats = null;
const DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS = 4;
const DEFAULT_GPU_PRESENT_BACKPRESSURE_DECAY_MS = 5000;
// Pure/keep-alive frame lifecycle opcodes (NOP=0, BeginFrame=1, ClearColor=2, Present=7).
// Any batch containing other opcodes (resource creation, uploads, pipelines, draws, compute, state)
// is NEVER dropped by Present backpressure.
const GPU_PURE_PRESENT_OPCODES = new Set([0, 1, 2, GPU_OPCODE_PRESENT]);

let gpuWorker = null;
let coordinatorGpuRingSab = null;
let coordinatorGpuRingLockSab = null;
let coordinatorGpuRing = null;
let coordinatorGpuRingAttached = false;
let ioWorker = null;
let audioWorker = null;
let audioWorkerReady = false;
let inputSab = null;
let activeCoordinatorInputBridge = null;
let activeCoordinatorRuntimeModule = null;
let activeCoordinatorModuleConfig = null;
let coordinatorPostToMain = null;
let wasmLinearMemoryHeartbeatTimer = null;
let threadStateTable = null, threadStateHeartbeatTimer = null;  // stall poller, see attachThreadStateTable
let lastEmittedWasmLinearMemoryBytes = null;
let lastCoordinatorFaultRecord = null;
let lastCoordinatorFaultRecordLine = null;
let lastCoordinatorFaultRecordConsoleLine = null;
let httpfsMailboxSab = null;
let httpfsMailboxSabs = [];
let httpfsClient = null;
let nextHttpfsBroadcastLane = 0;
let ioWorkerMailboxAttached = false;
let ioWorkerMailboxLanes = 0;
let lastIoWorkerStats = null;
let lastIoStatsPollMs = 0;
const IO_STATS_POLL_INTERVAL_MS = 1000;

if (loaderAssetManifestApi && typeof loaderAssetManifestApi.bindCoordinatorDefaults === 'function') {
  loaderAssetManifestApi.bindCoordinatorDefaults({
    getIoWorkerState: () => ({
      get mailboxAttached() {
        return ioWorkerMailboxAttached;
      },
      set mailboxAttached(v) {
        ioWorkerMailboxAttached = Boolean(v);
      },
      get mailboxLanes() {
        return ioWorkerMailboxLanes;
      },
      set mailboxLanes(v) {
        ioWorkerMailboxLanes = toSafeIoNonNegInt(v, 0);
      },
      get lastStats() {
        return lastIoWorkerStats;
      },
      set lastStats(v) {
        lastIoWorkerStats = v;
      },
    }),
    getPostToMain: () => coordinatorPostToMain,
    postProgress,
  });
}
if (loaderWasmImportsApi && typeof loaderWasmImportsApi.bindCoordinatorDefaults === 'function') {
  loaderWasmImportsApi.bindCoordinatorDefaults({
    report,
    getHttpfsClient: () => httpfsClient,
    getUserdataStore: () => userdataStore,
    getGpuWorker: () => gpuWorker,
    getGpuRing: () => (coordinatorGpuRingAttached ? coordinatorGpuRing : null),
    getPostToMain: () => coordinatorPostToMain,
    recordCoordinatorFaultRecord,
    getLastCoordinatorFaultRecord: () => lastCoordinatorFaultRecord,
    getLastCoordinatorFaultRecordLine: () => lastCoordinatorFaultRecordLine,
    getInputSab: () => inputSab,
    getAudioWorker: () => audioWorker,
    getAudioWorkerReady: () => audioWorkerReady,
    getHttpfsMailboxSab: () => httpfsMailboxSab,
    getHttpfsMailboxSabs: () => httpfsMailboxSabs,
    isPrewarmIdle: () =>
      _inFlightGpuPresents === 0 &&
      _pendingCoalescedPresent === null &&
      pendingRecycleTxPorts.length === 0,
  });
}

function isFaultRecordLine(line) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.isFaultRecordLine(line);
  }
  return typeof line === 'string' && FAULT_RECORD_LINE_RE.test(line);
}

function cloneFaultRecord(record) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.cloneFaultRecord(record);
  }
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    return null;
  }
  return Object.assign({}, record);
}

function normalizeFaultRecordPayload(raw) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.normalizeFaultRecordPayload(raw);
  }
  return raw && typeof raw === 'object' && !Array.isArray(raw) && typeof raw.kind === 'string'
    ? Object.assign({}, raw)
    : null;
}

function parseFaultRecordLine(line) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.parseFaultRecordLine(line);
  }
  if (typeof line !== 'string') return null;
  const m = FAULT_RECORD_LINE_RE.exec(line);
  if (!m) return null;
  const payload = m[1].trim();
  if (payload.startsWith('{')) {
    try {
      return normalizeFaultRecordPayload(JSON.parse(payload));
    } catch {
      return null;
    }
  }
  return null;
}

function formatFaultRecordConsoleLine(rawLine, faultRecord) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.formatFaultRecordConsoleLine(rawLine, faultRecord);
  }
  if (typeof rawLine === 'string' && isFaultRecordLine(rawLine)) {
    return rawLine;
  }
  return `[wasm] ${FAULT_RECORD_PREFIX}`;
}

function emitFaultRecordConsoleError(line, consoleObj) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.emitFaultRecordConsoleError(line, consoleObj);
  }
  const targetConsole =
    consoleObj && typeof consoleObj.error === 'function'
      ? consoleObj
      : typeof console !== 'undefined' && console && typeof console.error === 'function'
        ? console
        : null;
  if (!targetConsole) return false;
  try {
    targetConsole.error(line);
    return true;
  } catch {
    return false;
  }
}

function getLastFaultRecord() {
  return lastCoordinatorFaultRecord ? cloneFaultRecord(lastCoordinatorFaultRecord) : null;
}

function resetLastFaultRecord() {
  lastCoordinatorFaultRecord = null;
  lastCoordinatorFaultRecordLine = null;
  lastCoordinatorFaultRecordConsoleLine = null;
  if (typeof globalThis !== 'undefined') {
    try {
      globalThis.__playgta6LastFaultRecord = null;
    } catch {
      // Ignore non-writable globalThis property.
    }
  }
}

function recordCoordinatorFaultRecord(rawRecord, meta = {}) {
  const normalized =
    normalizeFaultRecordPayload(rawRecord) ||
    parseFaultRecordLine(meta.rawLine || meta.label || '');
  if (!normalized) {
    return null;
  }
  const consoleLine = formatFaultRecordConsoleLine(meta.rawLine || meta.label, normalized);
  lastCoordinatorFaultRecord = cloneFaultRecord(normalized);
  lastCoordinatorFaultRecordLine = consoleLine;
  if (typeof globalThis !== 'undefined') {
    try {
      globalThis.__playgta6LastFaultRecord = cloneFaultRecord(normalized);
    } catch {
      // Ignore non-writable globalThis property.
    }
  }

  const shouldEmitConsole =
    meta.consoleEmitted !== true &&
    (meta.forceConsole === true || lastCoordinatorFaultRecordConsoleLine !== consoleLine);
  if (shouldEmitConsole) {
    lastCoordinatorFaultRecordConsoleLine = consoleLine;
    emitFaultRecordConsoleError(consoleLine, meta.console);
  }

  const postFn =
    typeof meta.postToMain === 'function'
      ? meta.postToMain
      : typeof coordinatorPostToMain === 'function'
        ? coordinatorPostToMain
        : null;
  if (postFn) {
    try {
      postFn({
        type: FAULT_RECORD_MESSAGE_TYPE,
        faultRecord: cloneFaultRecord(normalized),
        rawLine: consoleLine,
        label: typeof meta.label === 'string' && meta.label.length > 0 ? meta.label : consoleLine,
        source: typeof meta.source === 'string' ? meta.source : 'wasm',
        workerName: typeof meta.workerName === 'string' ? meta.workerName : null,
        onAbort: meta.onAbort === true,
        timestamp: Date.now(),
      });
    } catch {
      // Non-fatal postMessage failure on fault-record forwarding.
    }
  }

  if (
    meta.flushDumps !== false &&
    activeCoordinatorPipelineDumpSyncer &&
    activeCoordinatorPipelineDumpSyncer.enabled &&
    typeof activeCoordinatorPipelineDumpSyncer.flush === 'function'
  ) {
    try {
      const p = activeCoordinatorPipelineDumpSyncer.flush({ snapshotFiles: true });
      if (p && typeof p.catch === 'function') {
        p.catch(() => {});
      }
    } catch {
      // Pipeline dump flush must never block fault-record capture.
    }
  }

  return cloneFaultRecord(normalized);
}

function flushActiveCoordinatorPipelineDumps(options = {}) {
  const flushOpts =
    options && typeof options === 'object' ? options : { snapshotFiles: true };
  if (
    activeCoordinatorPipelineDumpSyncer &&
    typeof activeCoordinatorPipelineDumpSyncer.flush === 'function'
  ) {
    try {
      return Promise.resolve(activeCoordinatorPipelineDumpSyncer.flush(flushOpts));
    } catch (err) {
      return Promise.reject(err);
    }
  }
  if (
    activeCoordinatorModuleConfig &&
    typeof activeCoordinatorModuleConfig.flushPipelineDumps === 'function'
  ) {
    try {
      return Promise.resolve(activeCoordinatorModuleConfig.flushPipelineDumps(flushOpts));
    } catch (err) {
      return Promise.reject(err);
    }
  }
  return Promise.resolve({
    enabled: false,
    filesUploaded: 0,
    bytesUploaded: 0,
    uploadErrors: 0,
    lastFlushAtMs: null,
    pendingCount: 0,
  });
}

function normalizeHttpfsMailboxLanes(value, fallback = DEFAULT_HTTPFS_MAILBOX_LANES) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.normalizeHttpfsMailboxLanes(value, fallback);
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 1 ? Math.floor(parsed) : fallback;
}

function allocateHttpfsMailboxPool(
  lanes = DEFAULT_HTTPFS_MAILBOX_LANES,
  mailboxApi = httpfsMailboxApi,
) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.allocateHttpfsMailboxPool(lanes, mailboxApi);
  }
  return { sab: null, sabs: [], lanes: 0 };
}

function report(label) {
  postProgress({ label });
}

function ptrToNumber(value, label = 'pointer') {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.ptrToNumber(value, label);
  }
  if (typeof value === 'bigint') {
    if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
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

function isRangeErrorLike(err) {
  return Boolean(err && (err instanceof RangeError || err.name === 'RangeError'));
}
function rethrowArrayBufferOom(err, context, byteLength, wasmMemBytes) {
  if (!isRangeErrorLike(err)) throw err;
  const raw = String(err.message || 'Array buffer allocation failed').replace(/\s*\(context=[^)]*\)\s*$/, '');
  const pfx = /array\s*buffer\s*allocation\s*failed/i.test(raw) ? raw : `Array buffer allocation failed: ${raw}`;
  const mem = Number.isFinite(wasmMemBytes) && wasmMemBytes >= 0 ? Math.floor(wasmMemBytes) : 0;
  const wrapped = new RangeError(`${pfx} (context=${context}, bytes=${byteLength}, wasmMemBytes=${mem})`);
  if (typeof err.stack === 'string' && err.stack.length > 0) { try { wrapped.stack = err.stack; } catch {} }
  throw wrapped;
}
function readLiveWasmMemoryBytes(scopeOrMod, hostImportsRef = null) {
  const cands = [
    scopeOrMod && scopeOrMod.wasmMemory, scopeOrMod && scopeOrMod.memory,
    scopeOrMod && scopeOrMod.HEAPU8 && scopeOrMod.HEAPU8.buffer,
    scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.wasmMemory,
    scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.memory,
    scopeOrMod && scopeOrMod.Module && scopeOrMod.Module.HEAPU8 && scopeOrMod.Module.HEAPU8.buffer,
  ];
  const getter = hostImportsRef && typeof hostImportsRef.getMemory === 'function'
    ? hostImportsRef.getMemory
    : hostImportsRef && hostImportsRef.hostImports && typeof hostImportsRef.hostImports.getMemory === 'function'
      ? hostImportsRef.hostImports.getMemory
      : null;
  if (getter) { try { cands.push(getter()); } catch {} }
  for (let i = 0; i < cands.length; i += 1) {
    const b = resolveBuffer(cands[i]);
    if (b && typeof b.byteLength === 'number' && Number.isFinite(b.byteLength) && b.byteLength >= 0) return Math.floor(b.byteLength);
  }
  return null;
}
function copyMemoryBytes(buf, ptr, len) {
  const byteOffset = ptrToNumber(ptr, 'ptr');
  const byteLength = ptrToNumber(len, 'len');
  if (byteOffset + byteLength > buf.byteLength) {
    throw new RangeError(`Wasm memory read out of bounds: [${byteOffset}..${byteOffset + byteLength}) > ${buf.byteLength}`);
  }
  let copy;
  try { copy = new Uint8Array(byteLength); } catch (err) { rethrowArrayBufferOom(err, 'copyMemoryBytes', byteLength, buf.byteLength); }
  if (byteLength > 0) copy.set(new Uint8Array(buf, byteOffset, byteLength));
  return copy;
}
function isSharedArrayBuffer(value) {
  if (loaderEnvHelpersApi) return loaderEnvHelpersApi.isSharedArrayBuffer(value);
  return Boolean(value && typeof value === 'object' && ((typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) || Object.prototype.toString.call(value) === '[object SharedArrayBuffer]'));
}
function isTransferableArrayBuffer(value) {
  if (loaderEnvHelpersApi) return loaderEnvHelpersApi.isTransferableArrayBuffer(value);
  return Boolean(value && typeof value === 'object' && !isSharedArrayBuffer(value) && (value instanceof ArrayBuffer || Object.prototype.toString.call(value) === '[object ArrayBuffer]'));
}
function toTransferableArrayBuffer(bytes) {
  if (!bytes) return null;
  if (isTransferableArrayBuffer(bytes)) return bytes;
  if (ArrayBuffer.isView(bytes)) {
    const buf = bytes.buffer;
    if (isTransferableArrayBuffer(buf) && bytes.byteOffset === 0 && bytes.byteLength === buf.byteLength) return buf;
    let copy;
    try { copy = new Uint8Array(bytes.byteLength); } catch (err) { rethrowArrayBufferOom(err, 'toTransferableArrayBuffer', bytes.byteLength, buf.byteLength); }
    if (bytes.byteLength > 0) copy.set(new Uint8Array(buf, bytes.byteOffset, bytes.byteLength));
    return copy.buffer;
  }
  if (isSharedArrayBuffer(bytes)) {
    let copy;
    try { copy = new Uint8Array(bytes.byteLength); } catch (err) { rethrowArrayBufferOom(err, 'toTransferableArrayBuffer', bytes.byteLength, bytes.byteLength); }
    if (bytes.byteLength > 0) copy.set(new Uint8Array(bytes));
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
  const minBytes = Number.isInteger(options.minBytes) && options.minBytes > 0 ? options.minBytes : WGPU_CMD_POOL_MIN_BYTES;
  const maxBytes = Number.isInteger(options.maxBytes) && options.maxBytes >= minBytes ? options.maxBytes : WGPU_CMD_POOL_MAX_BYTES;
  const maxBuffers = Number.isInteger(options.maxBuffers) && options.maxBuffers > 0 ? options.maxBuffers : WGPU_CMD_POOL_MAX_BUFFERS;
  const maxSlackBytes = Number.isInteger(options.maxSlackBytes) && options.maxSlackBytes >= 0 ? options.maxSlackBytes : WGPU_CMD_POOL_MAX_SLACK_BYTES;
  const defaultTotal = Number.isInteger(options.maxBytes) && options.maxBytes > WGPU_CMD_POOL_MAX_TOTAL_BYTES ? options.maxBytes : Math.min(maxBytes * maxBuffers, WGPU_CMD_POOL_MAX_TOTAL_BYTES);
  const maxTotalBytes = Number.isInteger(options.maxTotalBytes) && options.maxTotalBytes >= minBytes ? options.maxTotalBytes : defaultTotal;
  const buffers = [];
  let totalBytes = 0;
  const pruneDetached = () => {
    let w = 0, nextTotal = 0;
    for (let i = 0; i < buffers.length; i += 1) {
      const b = buffers[i];
      if (!isTransferableArrayBuffer(b) || b.detached || b.byteLength === 0) continue;
      if (w !== i) buffers[w] = b;
      nextTotal += b.byteLength;
      w += 1;
    }
    if (w !== buffers.length) buffers.length = w;
    totalBytes = nextTotal;
  };
  const removeAt = (idx) => {
    const removed = buffers[idx];
    buffers.splice(idx, 1);
    if (removed && typeof removed.byteLength === 'number') totalBytes = Math.max(0, totalBytes - removed.byteLength);
    return removed;
  };
  return {
    get size() { return buffers.length; },
    get totalBytes() { pruneDetached(); return totalBytes; },
    get maxBytes() { return maxBytes; },
    get maxTotalBytes() { return maxTotalBytes; },
    isEligibleSize(n) { return typeof n === 'number' && Number.isInteger(n) && n >= minBytes && n <= maxBytes && n <= maxTotalBytes; },
    acquire(byteLength) {
      if (!this.isEligibleSize(byteLength) || buffers.length === 0) return null;
      const upperBound = Math.max(byteLength * 2, byteLength + maxSlackBytes);
      let bestIndex = -1, bestSize = Infinity;
      pruneDetached();
      for (let i = 0; i < buffers.length; i += 1) {
        const len = buffers[i].byteLength;
        if (len >= byteLength && len <= upperBound && len < bestSize) { bestIndex = i; bestSize = len; }
      }
      return bestIndex < 0 ? null : removeAt(bestIndex);
    },
    acquireCapped(minSize, maxSize) {
      if (typeof minSize !== 'number' || typeof maxSize !== 'number' || minSize <= 0 || maxSize < minSize || buffers.length === 0) return null;
      let bestIndex = -1, bestSize = Infinity;
      pruneDetached();
      for (let i = 0; i < buffers.length; i += 1) {
        const len = buffers[i].byteLength;
        if (len >= minSize && len <= maxSize && len < bestSize) { bestIndex = i; bestSize = len; }
      }
      return bestIndex < 0 ? null : removeAt(bestIndex);
    },
    recycle(buf) {
      if (!isTransferableArrayBuffer(buf) || buf.detached) return false;
      const len = buf.byteLength;
      if (len < minBytes || len > maxBytes || len > maxTotalBytes) return false;
      pruneDetached();
      while (buffers.length > 0 && (buffers.length >= maxBuffers || totalBytes + len > maxTotalBytes)) removeAt(0);
      buffers.push(buf);
      totalBytes += len;
      return true;
    },
    trim(targetMaxBytes = 0) {
      const cap = Number.isFinite(targetMaxBytes) && targetMaxBytes > 0 ? Math.floor(targetMaxBytes) : 0;
      pruneDetached();
      const before = totalBytes;
      while (buffers.length > 0 && totalBytes > cap) {
        let hi = 0;
        for (let i = 1; i < buffers.length; i += 1) if (buffers[i].byteLength > buffers[hi].byteLength) hi = i;
        removeAt(hi);
      }
      return Math.max(0, before - totalBytes);
    },
    clear() { buffers.length = 0; totalBytes = 0; },
  };
}
function createBoundedFallbackChunkPool(options = {}) {
  const maxBytes = Number.isInteger(options.maxBytes) && options.maxBytes >= 4096 && options.maxBytes <= WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES ? options.maxBytes : WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES;
  const minBytes = Number.isInteger(options.minBytes) && options.minBytes > 0 && options.minBytes <= maxBytes ? options.minBytes : 4096;
  const maxBuffers = Number.isInteger(options.maxBuffers) && options.maxBuffers > 0 ? Math.min(options.maxBuffers, WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS) : WGPU_CMD_FALLBACK_CHUNK_POOL_MAX_BUFFERS;
  return createWarmCmdBufferPool({ minBytes, maxBytes, maxBuffers, maxTotalBytes: maxBytes * maxBuffers, maxSlackBytes: maxBytes });
}
function isPowerOfTwoInt(v) { return typeof v === 'number' && Number.isInteger(v) && v > 0 && v <= 0x40000000 && (v & (v - 1)) === 0; }
function createSabGpuRingProducer(sab, lockSab = null) {
  if (!isSharedArrayBuffer(sab) || sab.byteLength < GPU_RING_HEADER_BYTES) return null;
  const hdrU32 = new Uint32Array(sab, 0, GPU_RING_HEADER_WORDS), hdrI32 = new Int32Array(sab, 0, GPU_RING_HEADER_WORDS);
  const cap = Atomics.load(hdrU32, GPU_RING_HDR_CAPACITY);
  if (Atomics.load(hdrU32, GPU_RING_HDR_MAGIC) !== GPU_RING_MAGIC || Atomics.load(hdrU32, GPU_RING_HDR_VERSION) !== GPU_RING_VERSION || !isPowerOfTwoInt(cap) || sab.byteLength < GPU_RING_HEADER_BYTES + cap) return null;
  const mask = (cap - 1) >>> 0, data = new Uint8Array(sab, GPU_RING_HEADER_BYTES, cap);
  const lockI32 = isSharedArrayBuffer(lockSab) && lockSab.byteLength >= 4 ? new Int32Array(lockSab, 0, 1) : null;
  const snapUsed = () => {
    let r = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS), w = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS), u = (w - r) >>> 0;
    for (let a = 0; a < 2 && u > cap; a += 1) { r = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS); w = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS); u = (w - r) >>> 0; }
    return u > 0x80000000 ? 0 : u > cap ? cap : u;
  };
  return {
    get sab() { return sab; }, get lockSab() { return lockI32 ? lockSab : null; }, get capacityBytes() { return cap; },
    get headerI32() { return hdrI32; }, get headerU32() { return hdrU32; },
    get isShutdown() { return (Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0; },
    availableBytes: snapUsed,
    freeBytes() { const u = snapUsed(); return u >= cap ? 0 : cap - u; },
    waitForSpace(requiredBytes = 1, timeoutMs = WGPU_CMD_SAB_RING_WAIT_STEP_MS) {
      if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) return 'shutdown';
      const req = typeof requiredBytes === 'number' && Number.isFinite(requiredBytes) && requiredBytes > 0 ? Math.floor(requiredBytes) : 0;
      if (req === 0) return 'ok';
      if (req > cap) return 'timed-out';
      const r = Atomics.load(hdrI32, GPU_RING_HDR_READ_POS), w = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS);
      const rawU = (w - (r >>> 0)) >>> 0, u = rawU > cap ? (rawU > 0x80000000 ? 0 : cap) : rawU;
      if (cap - u >= req) return 'ok';
      if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) return 'shutdown';
      if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') return 'unsupported';
      const t = typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs >= 0 ? timeoutMs : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
      try { const res = Atomics.wait(hdrI32, GPU_RING_HDR_READ_POS, r, t); return (Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0 ? 'shutdown' : res; } catch { return 'unsupported'; }
    },
    writeBytes(input, notify = true) {
      if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) return false;
      const src = input instanceof Uint8Array ? input : ArrayBuffer.isView(input) ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength) : new Uint8Array(input);
      const len = src.byteLength;
      if (len === 0) return true;
      if (len > cap) return false;
      const w = Atomics.load(hdrU32, GPU_RING_HDR_WRITE_POS), r = Atomics.load(hdrU32, GPU_RING_HDR_READ_POS), u = (w - r) >>> 0;
      if (len > (u >= cap ? 0 : cap - u)) return false;
      const off = w & mask;
      if (off + len <= cap) { if (len <= 64) { for (let i = 0; i < len; i += 1) data[off + i] = src[i]; } else data.set(src, off); }
      else { const f = cap - off; data.set(src.subarray(0, f), off); data.set(src.subarray(f, len), 0); }
      Atomics.store(hdrU32, GPU_RING_HDR_WRITE_POS, (w + len) >>> 0);
      if (notify !== false) { Atomics.add(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1); Atomics.notify(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1); }
      return true;
    },
    acquireLock(deadlineMs, stepMs, nowFn) {
      if (!lockI32 || Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
      const clk = typeof nowFn === 'function' ? nowFn : Date.now, st = stepMs > 0 ? Math.min(stepMs, 10) : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
      while (clk() < deadlineMs) {
        if ((Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0) return 'shutdown';
        if (Atomics.compareExchange(lockI32, 0, 0, 1) === 0) return 'ok';
        if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') return 'unsupported';
        const rem = deadlineMs - clk(); if (rem <= 0) break;
        try { Atomics.wait(lockI32, 0, 1, Math.min(st, rem)); } catch { return 'unsupported'; }
      }
      return (Atomics.load(hdrU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0 ? 'shutdown' : Atomics.compareExchange(lockI32, 0, 0, 1) === 0 ? 'ok' : 'timed-out';
    },
    releaseLock() { if (lockI32) { Atomics.store(lockI32, 0, 0); Atomics.notify(lockI32, 0, 1); } },
    shutdown() {
      Atomics.or(hdrU32, GPU_RING_HDR_RESERVED0, GPU_RING_FLAG_SHUTDOWN);
      Atomics.add(hdrI32, GPU_RING_HDR_NOTIFY_SEQ, 1); Atomics.notify(hdrI32, GPU_RING_HDR_NOTIFY_SEQ); Atomics.notify(hdrI32, GPU_RING_HDR_READ_POS);
      if (lockI32) Atomics.notify(lockI32, 0);
    },
  };
}
function initGpuRingSab(reqCap) {
  if (loaderWasmImportsApi && typeof loaderWasmImportsApi.initGpuRingSab === 'function') return loaderWasmImportsApi.initGpuRingSab(reqCap);
  if (typeof SharedArrayBuffer !== 'function') return null;
  const cands = isPowerOfTwoInt(reqCap) ? [reqCap] : [WGPU_CMD_SAB_RING_DEFAULT_CAPACITY_BYTES, 2 * 1024 * 1024, 1024 * 1024];
  let sab = null, cap = 0;
  for (let i = 0; i < cands.length; i += 1) { try { sab = new SharedArrayBuffer(GPU_RING_HEADER_BYTES + cands[i]); cap = cands[i]; break; } catch { sab = null; } }
  if (!sab || cap <= 0) return null;
  let lockSab = null; try { lockSab = new SharedArrayBuffer(4); } catch {}
  const hdrU32 = new Uint32Array(sab, 0, GPU_RING_HEADER_WORDS);
  for (let i = 0; i < GPU_RING_HEADER_WORDS; i += 1) Atomics.store(hdrU32, i, 0);
  Atomics.store(hdrU32, GPU_RING_HDR_VERSION, GPU_RING_VERSION); Atomics.store(hdrU32, GPU_RING_HDR_CAPACITY, cap); Atomics.store(hdrU32, GPU_RING_HDR_MAGIC, GPU_RING_MAGIC);
  const producer = createSabGpuRingProducer(sab, lockSab);
  return producer ? { sab, lockSab, capacityBytes: cap, producer } : null;
}
function shutdownCoordinatorGpuRing() {
  if (coordinatorGpuRing && typeof coordinatorGpuRing.shutdown === 'function') { try { coordinatorGpuRing.shutdown(); } catch {} }
  coordinatorGpuRingAttached = false; coordinatorGpuRing = null; coordinatorGpuRingSab = null; coordinatorGpuRingLockSab = null;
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
function inspectGpuPacketBatchForPresent(bytes) {
  const empty = {
    packetCount: 0,
    hasPresent: false,
    firstPresentOffset: -1,
    truncated: false,
  };
  let view;
  try {
    view = asDataView(bytes);
  } catch {
    return empty;
  }
  if (!view) {
    return empty;
  }

  const result = {
    packetCount: 0,
    hasPresent: false,
    firstPresentOffset: -1,
    truncated: false,
  };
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

function inspectGpuPacketBatchForBackpressure(bytes, explicitByteLength) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.inspectGpuPacketBatchForBackpressure(bytes, explicitByteLength);
  }
  const present = inspectGpuPacketBatchForPresent(bytes);
  return {
    packetCount: present.packetCount,
    hasPresent: present.hasPresent,
    isPurePresent: false,
    truncated: present.truncated,
  };
}

function ensureTrailingSlash(base) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.ensureTrailingSlash(base);
  }
  return typeof base === 'string' && base.length > 0 ? (base.endsWith('/') ? base : `${base}/`) : '';
}

function basenameOfPath(posixPath) {
  if (loaderEnvHelpersApi) return loaderEnvHelpersApi.basenameOfPath(posixPath);
  const slash = Math.max(posixPath.lastIndexOf('/'), posixPath.lastIndexOf('\\'));
  return slash < 0 ? posixPath : posixPath.slice(slash + 1);
}

function normalizeBootHttpfsPath(relPath, options = {}) {
  return loaderEnvHelpersApi.normalizeBootHttpfsPath(relPath, options);
}

function toNonNegativeInt(value, fallback = 0) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.toNonNegativeInt(value, fallback);
  }
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

function sanitizeMissingShadersList(rawList) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeMissingShadersList(rawList) : [];
}

function sanitizeFallbackStats(raw) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeFallbackStats(raw) : null;
}

function sanitizeRenderStateStats(raw) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeRenderStateStats(raw) : null;
}

function sanitizeGpuMemoryStats(rawObj, fallbackSources = null) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.sanitizeGpuMemoryStats(rawObj, fallbackSources)
    : null;
}

function sanitizeFrameStats(eventData) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeFrameStats(eventData) : null;
}

function isGpuTelemetryMessage(eventData) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.isGpuTelemetryMessage(eventData) : false;
}

function formatGpuWorkerError(err) {
  return loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.formatGpuWorkerError(err) : String(err);
}

function sanitizeGpuAdapterForTelemetry(raw) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.sanitizeGpuAdapterForTelemetry(raw)
    : undefined;
}

function pickTelemetryBoolean(sources, keys) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.pickTelemetryBoolean(sources, keys)
    : { found: false, value: undefined };
}

function pickTelemetryBooleanOrNull(sources, keys) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.pickTelemetryBooleanOrNull(sources, keys)
    : { found: false, value: undefined };
}

function pickTelemetryNumberOrNull(sources, keys) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.pickTelemetryNumberOrNull(sources, keys)
    : { found: false, value: undefined };
}

function pickTelemetryFiniteNumber(sources, keys) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.pickTelemetryFiniteNumber(sources, keys)
    : { found: false, value: undefined };
}

function applySwapchainProbeTelemetryFields(target, sources) {
  if (loaderFaultDiagnosticsApi) {
    loaderFaultDiagnosticsApi.applySwapchainProbeTelemetryFields(target, sources);
  }
}

/**
 * Inspect a message emitted by `wgpu_worker.js`, sanitize/normalize GPU frame,
 * shader-fallback, missing-shader, first-visible-frame, and validation-error telemetry,
 * and forward to the main thread via `postMessageFn`. Returns the forwarded payload or `null` when ignored.
 */
function forwardGpuWorkerMessage(eventData, postMessageFn) {
  if (
    eventData &&
    typeof eventData === 'object' &&
    !Array.isArray(eventData) &&
    eventData.type === 'gpu-validation-error'
  ) {
    const rawErr =
      eventData.error && typeof eventData.error === 'object' ? eventData.error : null;
    const rawTs = rawErr
      ? rawErr.timestampMs
      : eventData.timestampMs !== undefined
        ? eventData.timestampMs
        : eventData.timestamp;
    const timestampMs =
      typeof rawTs === 'number' && Number.isFinite(rawTs) ? rawTs : Date.now();
    const cleanErr = rawErr
      ? {
          seq: toNonNegativeInt(rawErr.seq, 0),
          type:
            typeof rawErr.type === 'string' && rawErr.type.length > 0
              ? rawErr.type
              : typeof rawErr.errorType === 'string' && rawErr.errorType.length > 0
                ? rawErr.errorType
                : 'validation',
          message:
            rawErr.message !== undefined && rawErr.message !== null
              ? String(rawErr.message)
              : '',
          timestampMs,
        }
      : {
          seq: toNonNegativeInt(eventData.seq, 0),
          type:
            typeof eventData.errorType === 'string' && eventData.errorType.length > 0
              ? eventData.errorType
              : 'validation',
          message:
            eventData.message !== undefined && eventData.message !== null
              ? String(eventData.message)
              : typeof eventData.error === 'string'
                ? eventData.error
                : '',
          timestampMs,
        };
    const payload = {
      type: 'gpu-validation-error',
      error: cleanErr,
      totalCount: toNonNegativeInt(eventData.totalCount, cleanErr.seq || 1),
    };
    if (typeof eventData.source === 'string' && eventData.source.length > 0) {
      payload.source = eventData.source;
    }
    if (typeof postMessageFn === 'function') {
      try {
        postMessageFn(payload);
      } catch {
        // Telemetry forwarding must never disrupt the GPU worker loop.
      }
    }
    return payload;
  }

  // W349: forward explicit first-visible-frame / visible-frame events straight through to main thread.
  if (
    eventData &&
    typeof eventData === 'object' &&
    !Array.isArray(eventData) &&
    (eventData.type === 'first-visible-frame' || eventData.type === 'visible-frame')
  ) {
    const payload = {
      type: eventData.type,
      firstVisibleFrame:
        typeof eventData.firstVisibleFrame === 'boolean' ? eventData.firstVisibleFrame : true,
    };
    if (
      eventData.firstVisibleFrameMs === null ||
      (typeof eventData.firstVisibleFrameMs === 'number' &&
        Number.isFinite(eventData.firstVisibleFrameMs) &&
        eventData.firstVisibleFrameMs >= 0)
    ) {
      payload.firstVisibleFrameMs = eventData.firstVisibleFrameMs;
    }
    if (
      eventData.firstPresentMs === null ||
      (typeof eventData.firstPresentMs === 'number' &&
        Number.isFinite(eventData.firstPresentMs) &&
        eventData.firstPresentMs >= 0)
    ) {
      payload.firstPresentMs = eventData.firstPresentMs;
    }
    if (
      eventData.blackLoadingMs === null ||
      (typeof eventData.blackLoadingMs === 'number' &&
        Number.isFinite(eventData.blackLoadingMs) &&
        eventData.blackLoadingMs >= 0)
    ) {
      payload.blackLoadingMs = eventData.blackLoadingMs;
    }
    if (typeof eventData.presentCount === 'number' && Number.isFinite(eventData.presentCount)) {
      payload.presentCount = toNonNegativeInt(eventData.presentCount, 0);
    }
    if (
      typeof eventData.framesPresented === 'number' &&
      Number.isFinite(eventData.framesPresented)
    ) {
      payload.framesPresented = toNonNegativeInt(eventData.framesPresented, 0);
    }
    if (
      typeof eventData.realPackDrawsThisFrame === 'number' &&
      Number.isFinite(eventData.realPackDrawsThisFrame)
    ) {
      payload.realPackDrawsThisFrame = toNonNegativeInt(eventData.realPackDrawsThisFrame, 0);
    }
    if (
      typeof eventData.fallbackDrawsThisFrame === 'number' &&
      Number.isFinite(eventData.fallbackDrawsThisFrame)
    ) {
      payload.fallbackDrawsThisFrame = toNonNegativeInt(eventData.fallbackDrawsThisFrame, 0);
    }
    if (
      typeof eventData.drawsThisFrame === 'number' &&
      Number.isFinite(eventData.drawsThisFrame)
    ) {
      payload.drawsThisFrame = toNonNegativeInt(eventData.drawsThisFrame, 0);
    }
    if (
      typeof eventData.realPackDrawCount === 'number' &&
      Number.isFinite(eventData.realPackDrawCount)
    ) {
      payload.realPackDrawCount = toNonNegativeInt(eventData.realPackDrawCount, 0);
    }
    if (typeof eventData.source === 'string' && eventData.source.length > 0) {
      payload.source = eventData.source;
    }
    const rawMaxLuma =
      eventData.maxLuma !== undefined ? eventData.maxLuma : eventData.lastSampledMaxLuma;
    if (typeof rawMaxLuma === 'number' && Number.isFinite(rawMaxLuma)) {
      payload.maxLuma = Math.max(0, Math.min(255, Math.floor(rawMaxLuma)));
    }
    if (
      typeof eventData.suppressedBlackFrames === 'number' &&
      Number.isFinite(eventData.suppressedBlackFrames)
    ) {
      payload.suppressedBlackFrames = toNonNegativeInt(eventData.suppressedBlackFrames, 0);
    }
    const visibleRawStats =
      eventData.stats && typeof eventData.stats === 'object' ? eventData.stats : null;
    const visibleRawFrameStats =
      eventData.frameStats && typeof eventData.frameStats === 'object'
        ? eventData.frameStats
        : null;
    const visibleSources = [eventData, visibleRawStats, visibleRawFrameStats].filter(Boolean);
    applySwapchainProbeTelemetryFields(payload, visibleSources);
    if (eventData.gpuAdapter !== undefined) {
      const sanitizedAdapter = sanitizeGpuAdapterForTelemetry(eventData.gpuAdapter);
      if (sanitizedAdapter !== undefined) {
        payload.gpuAdapter = sanitizedAdapter;
      }
    }
    if (
      typeof eventData.elapsedMs === 'number' &&
      Number.isFinite(eventData.elapsedMs) &&
      eventData.elapsedMs >= 0
    ) {
      payload.elapsedMs = eventData.elapsedMs;
    }
    if (typeof eventData.fadeOutMs === 'number' && Number.isFinite(eventData.fadeOutMs)) {
      payload.fadeOutMs = eventData.fadeOutMs;
    }
    if (
      typeof eventData.fadeDurationMs === 'number' &&
      Number.isFinite(eventData.fadeDurationMs)
    ) {
      payload.fadeDurationMs = eventData.fadeDurationMs;
    }
    if (typeof eventData.fadeMs === 'number' && Number.isFinite(eventData.fadeMs)) {
      payload.fadeMs = eventData.fadeMs;
    }
    if (typeof eventData.timestamp === 'number' && Number.isFinite(eventData.timestamp)) {
      payload.timestamp = eventData.timestamp;
    }
    if (typeof postMessageFn === 'function') {
      try {
        postMessageFn(payload);
      } catch {
        // Telemetry forwarding must never disrupt the GPU worker loop.
      }
    }
    return payload;
  }

  if (!isGpuTelemetryMessage(eventData)) {
    return null;
  }

  const rawStats =
    eventData.stats && typeof eventData.stats === 'object' ? eventData.stats : null;
  const rawFrameStats =
    eventData.frameStats && typeof eventData.frameStats === 'object' ? eventData.frameStats : null;
  const rawFallback =
    eventData.fallbackStats ||
    eventData.shaderFallbackStats ||
    eventData.shaderFallback ||
    (rawStats && (rawStats.shaderFallback || rawStats.fallbackStats || rawStats.shaderFallbackStats)) ||
    null;
  const rawMissing =
    eventData.missingShaders !== undefined
      ? eventData.missingShaders
      : rawStats && rawStats.missingShaders !== undefined
        ? rawStats.missingShaders
        : null;

  const timestamp =
    typeof eventData.timestamp === 'number' && Number.isFinite(eventData.timestamp)
      ? eventData.timestamp
      : Date.now();

  const telemetry = {
    type: 'gpu-telemetry',
    frameStats: sanitizeFrameStats(eventData),
    fallbackStats: sanitizeFallbackStats(rawFallback),
    missingShaders: sanitizeMissingShadersList(rawMissing),
    timestamp,
  };
  const renderStateStats = sanitizeRenderStateStats(
    eventData.renderStateStats ||
      (rawStats && (rawStats.renderStateStats || rawStats.renderState)) ||
      null
  );
  if (renderStateStats) {
    telemetry.renderStateStats = renderStateStats;
    lastRenderStateStats = renderStateStats;
  }
  const rawRenderStateDiagnostics =
    (eventData.renderStateDiagnostics &&
      typeof eventData.renderStateDiagnostics === 'object' &&
      !Array.isArray(eventData.renderStateDiagnostics)
      ? eventData.renderStateDiagnostics
      : null) ||
    (rawStats &&
      rawStats.renderStateDiagnostics &&
      typeof rawStats.renderStateDiagnostics === 'object' &&
      !Array.isArray(rawStats.renderStateDiagnostics)
      ? rawStats.renderStateDiagnostics
      : null);
  if (rawRenderStateDiagnostics) {
    telemetry.renderStateDiagnostics = rawRenderStateDiagnostics;
  }
  const rawPipelineDiagnostics =
    (eventData.pipelineDiagnostics &&
      typeof eventData.pipelineDiagnostics === 'object' &&
      !Array.isArray(eventData.pipelineDiagnostics)
      ? eventData.pipelineDiagnostics
      : null) ||
    (rawStats &&
      rawStats.pipelineDiagnostics &&
      typeof rawStats.pipelineDiagnostics === 'object' &&
      !Array.isArray(rawStats.pipelineDiagnostics)
      ? rawStats.pipelineDiagnostics
      : null);
  if (rawPipelineDiagnostics) {
    telemetry.pipelineDiagnostics = rawPipelineDiagnostics;
  }
  const diagExtraKeys = ['frame_breakdown', 'pass_cmd_ms', 'memory_timeline', 'shader_quarantine'];
  for (let i = 0; i < diagExtraKeys.length; i += 1) {
    const key = diagExtraKeys[i];
    const val =
      (eventData[key] && typeof eventData[key] === 'object' && !Array.isArray(eventData[key])
        ? eventData[key]
        : null) ||
      (rawStats && rawStats[key] && typeof rawStats[key] === 'object' && !Array.isArray(rawStats[key])
        ? rawStats[key]
        : null) ||
      (rawPipelineDiagnostics &&
      rawPipelineDiagnostics[key] &&
      typeof rawPipelineDiagnostics[key] === 'object' &&
      !Array.isArray(rawPipelineDiagnostics[key])
        ? rawPipelineDiagnostics[key]
        : null);
    if (val) {
      telemetry[key] = val;
    }
  }
  if (telemetry.frameStats && telemetry.frameStats.gpuMemory) {
    telemetry.gpuMemory = Object.assign({}, telemetry.frameStats.gpuMemory);
  }
  const liveWasmMemBytes = readCoordinatorWasmLinearMemoryBytes();
  if (liveWasmMemBytes !== null) {
    telemetry.gpuMemory = Object.assign(telemetry.gpuMemory || {}, { wasmLinearMemoryBytes: liveWasmMemBytes });
    if (telemetry.frameStats) {
      telemetry.frameStats.wasmLinearMemoryBytes = liveWasmMemBytes;
      if (telemetry.frameStats.gpuMemory) telemetry.frameStats.gpuMemory.wasmLinearMemoryBytes = liveWasmMemBytes;
    }
  }

  // W349: preserve explicit non-black probe & adapter fields on gpu-telemetry payloads.
  const telemetrySources = [eventData, rawStats, rawFrameStats].filter(Boolean);
  const firstVisibleField = pickTelemetryBoolean(telemetrySources, [
    'firstVisibleFrame',
    'first_visible_frame',
  ]);
  if (firstVisibleField.found) {
    telemetry.firstVisibleFrame = firstVisibleField.value;
  }
  const firstVisibleMsField = pickTelemetryNumberOrNull(telemetrySources, [
    'firstVisibleFrameMs',
    'first_visible_frame_ms',
  ]);
  if (firstVisibleMsField.found) {
    telemetry.firstVisibleFrameMs = firstVisibleMsField.value;
  }
  const blackLoadingMsField = pickTelemetryNumberOrNull(telemetrySources, [
    'blackLoadingMs',
    'black_loading_ms',
  ]);
  if (blackLoadingMsField.found) {
    telemetry.blackLoadingMs = blackLoadingMsField.value;
  }
  const maxLumaField = pickTelemetryFiniteNumber(telemetrySources, [
    'maxLuma',
    'lastSampledMaxLuma',
  ]);
  if (maxLumaField.found) {
    telemetry.maxLuma = Math.max(0, Math.min(255, Math.floor(maxLumaField.value)));
  }
  const suppressedBlackField = pickTelemetryFiniteNumber(telemetrySources, [
    'suppressedBlackFrames',
  ]);
  if (suppressedBlackField.found) {
    telemetry.suppressedBlackFrames = toNonNegativeInt(suppressedBlackField.value, 0);
  }
  applySwapchainProbeTelemetryFields(telemetry, telemetrySources);

  // Wave-5 (#663, #1077): forward Wave-4/Wave-5 hang guards, device-loss recovery, and ranged
  // shader-pack streaming counters so app_bootstrap/HUD/panel diagnostics never lose them.
  const rawDeviceStats =
    (eventData.deviceStats && typeof eventData.deviceStats === 'object' && !Array.isArray(eventData.deviceStats)
      ? eventData.deviceStats
      : null) ||
    (rawStats && rawStats.deviceStats && typeof rawStats.deviceStats === 'object' && !Array.isArray(rawStats.deviceStats)
      ? rawStats.deviceStats
      : null);
  const rawShaderPackStats =
    (eventData.shaderPackStats && typeof eventData.shaderPackStats === 'object' && !Array.isArray(eventData.shaderPackStats)
      ? eventData.shaderPackStats
      : null) ||
    (rawStats && rawStats.shaderPackStats && typeof rawStats.shaderPackStats === 'object' && !Array.isArray(rawStats.shaderPackStats)
      ? rawStats.shaderPackStats
      : null);
  const extendedSources = [
    ...telemetrySources,
    ...(rawDeviceStats ? [rawDeviceStats] : []),
    ...(rawShaderPackStats ? [rawShaderPackStats] : []),
  ];

  const coalescedPresentsField = pickTelemetryFiniteNumber(telemetrySources, [
    'coalescedPresents',
    'coalesced_presents',
  ]);
  if (coalescedPresentsField.found) {
    telemetry.coalescedPresents = toNonNegativeInt(coalescedPresentsField.value, 0);
  }
  const oversizedFallbacksField = pickTelemetryFiniteNumber(extendedSources, [
    'oversizedWgslFallbacks',
    'oversized_wgsl_fallbacks',
  ]);
  if (oversizedFallbacksField.found) {
    telemetry.oversizedWgslFallbacks = toNonNegativeInt(oversizedFallbacksField.value, 0);
  }
  const deviceLostField = pickTelemetryFiniteNumber(extendedSources, [
    'deviceLostCount',
    'device_lost_count',
  ]);
  if (deviceLostField.found) {
    telemetry.deviceLostCount = toNonNegativeInt(deviceLostField.value, 0);
  }
  const deviceRecoveredField = pickTelemetryFiniteNumber(extendedSources, [
    'deviceRecoveredCount',
    'device_recovered_count',
  ]);
  if (deviceRecoveredField.found) {
    telemetry.deviceRecoveredCount = toNonNegativeInt(deviceRecoveredField.value, 0);
  }
  const gpuStallWarnField = pickTelemetryFiniteNumber(telemetrySources, [
    'gpuStallWarnCount',
    'gpu_stall_warn_count',
  ]);
  if (gpuStallWarnField.found) {
    telemetry.gpuStallWarnCount = toNonNegativeInt(gpuStallWarnField.value, 0);
  }
  if (rawDeviceStats) {
    const cleanDeviceStats = {
      deviceLostCount: toNonNegativeInt(rawDeviceStats.deviceLostCount, 0),
      deviceRecoveredCount: toNonNegativeInt(rawDeviceStats.deviceRecoveredCount, 0),
      lastDeviceLostReason:
        typeof rawDeviceStats.lastDeviceLostReason === 'string' &&
        rawDeviceStats.lastDeviceLostReason.length > 0
          ? rawDeviceStats.lastDeviceLostReason
          : null,
      deviceRecovering: Boolean(rawDeviceStats.deviceRecovering),
      replayedResourceCount: toNonNegativeInt(rawDeviceStats.replayedResourceCount, 0),
      replayedBufferWriteCount: toNonNegativeInt(rawDeviceStats.replayedBufferWriteCount, 0),
    };
    if (
      rawDeviceStats.replayBindGroupEvictions !== undefined ||
      rawDeviceStats.replayLogOverflowCount !== undefined
    ) {
      cleanDeviceStats.replayBindGroupEvictions = toNonNegativeInt(
        rawDeviceStats.replayBindGroupEvictions,
        0,
      );
      cleanDeviceStats.replayLogOverflowCount = toNonNegativeInt(
        rawDeviceStats.replayLogOverflowCount,
        0,
      );
    }
    telemetry.deviceStats = cleanDeviceStats;
  }
  const rangedPackActiveField = pickTelemetryBoolean(extendedSources, [
    'rangedPackActive',
    'ranged_pack_active',
  ]);
  if (rangedPackActiveField.found) {
    telemetry.rangedPackActive = rangedPackActiveField.value;
  }
  if (rawShaderPackStats) {
    const cleanPackStats = {
      mode:
        typeof rawShaderPackStats.mode === 'string' && rawShaderPackStats.mode.length > 0
          ? rawShaderPackStats.mode
          : 'buffer',
      packCount: toNonNegativeInt(rawShaderPackStats.packCount, 0),
      shaderCount: toNonNegativeInt(rawShaderPackStats.shaderCount, 0),
      rangeFetches: toNonNegativeInt(rawShaderPackStats.rangeFetches, 0),
      cachedWgslBytes: toNonNegativeInt(rawShaderPackStats.cachedWgslBytes, 0),
      rangedPackActive: Boolean(rawShaderPackStats.rangedPackActive),
      rangedPackThresholdBytes: toNonNegativeInt(
        rawShaderPackStats.rangedPackThresholdBytes,
        DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
      ),
      asyncShaderPendingCount: toNonNegativeInt(rawShaderPackStats.asyncShaderPendingCount, 0),
      rangedShaderFetches: toNonNegativeInt(rawShaderPackStats.rangedShaderFetches, 0),
      rangedShaderReady: toNonNegativeInt(rawShaderPackStats.rangedShaderReady, 0),
      rangedShaderErrors: toNonNegativeInt(rawShaderPackStats.rangedShaderErrors, 0),
      oversizedWgslFallbacks: toNonNegativeInt(rawShaderPackStats.oversizedWgslFallbacks, 0),
    };
    telemetry.shaderPackStats = cleanPackStats;
    if (telemetry.rangedPackActive === undefined) {
      telemetry.rangedPackActive = cleanPackStats.rangedPackActive;
    }
  }

  const rawGpuAdapter =
    eventData.gpuAdapter !== undefined
      ? eventData.gpuAdapter
      : rawStats && rawStats.gpuAdapter !== undefined
        ? rawStats.gpuAdapter
        : rawFrameStats && rawFrameStats.gpuAdapter !== undefined
          ? rawFrameStats.gpuAdapter
          : undefined;
  if (rawGpuAdapter !== undefined) {
    const sanitizedAdapter = sanitizeGpuAdapterForTelemetry(rawGpuAdapter);
    if (sanitizedAdapter !== undefined) {
      telemetry.gpuAdapter = sanitizedAdapter;
    }
  }

  if (typeof postMessageFn === 'function') {
    try {
      postMessageFn(telemetry);
    } catch {
      // Telemetry forwarding must never disrupt the GPU worker loop.
    }
  }

  return telemetry;
}

function collectBootBridgeInitFields(src) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.collectBootBridgeInitFields(src);
  }
  const extra = {};
  if (src && typeof src === 'object') {
    for (let i = 0; i < BOOT_INIT_FORWARD_KEYS.length; i += 1) {
      const key = BOOT_INIT_FORWARD_KEYS[i];
      if (src[key] !== undefined) extra[key] = src[key];
    }
  }
  return extra;
}


const LOADER_UINT64_MAX = (1n << 64n) - 1n;
const LOADER_SHADER_HASH_HEX_RE = /^(?:0[xX])?([0-9a-fA-F]{1,16})$/;

function normalizeLoaderShaderHashHex(raw) {
  if (typeof raw === 'bigint') {
    if (raw <= 0n || raw > LOADER_UINT64_MAX) return null;
    return `0x${raw.toString(16).padStart(16, '0')}`;
  }
  if (typeof raw === 'number') {
    if (!Number.isSafeInteger(raw) || raw <= 0) return null;
    return `0x${BigInt(raw).toString(16).padStart(16, '0')}`;
  }
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (trimmed.length === 0) return null;
  const m = LOADER_SHADER_HASH_HEX_RE.exec(trimmed);
  if (!m) return null;
  const v = BigInt(`0x${m[1]}`);
  if (v === 0n) return null;
  return `0x${v.toString(16).padStart(16, '0')}`;
}

function parseLoaderBoolQueryValue(raw) {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim().toLowerCase();
  if (s === '' || s === '1' || s === 'true' || s === 'yes' || s === 'on') return true;
  if (s === '0' || s === 'false' || s === 'no' || s === 'off') return false;
  return null;
}

function extractQueryStringFromInput(searchOrHref) {
  if (typeof searchOrHref !== 'string') return '';
  const trimmed = searchOrHref.trim();
  if (trimmed.length === 0) return '';
  const qIdx = trimmed.indexOf('?');
  const hashIdx = trimmed.indexOf('#');
  if (qIdx >= 0) {
    const end = hashIdx > qIdx ? hashIdx : trimmed.length;
    return trimmed.slice(qIdx + 1, end);
  }
  if (trimmed.includes('://') || trimmed.startsWith('/')) {
    return '';
  }
  return hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
}

function parseSkipShadersQueryOptions(searchOrHref = null, explicitOptions = null) {
  const opts = explicitOptions && typeof explicitOptions === 'object' ? explicitOptions : {};
  const seen = new Set();
  const skipShaders = [];
  let safeSkips = false;

  const pushHashInput = (rawVal) => {
    if (rawVal === null || rawVal === undefined) return;
    if (Array.isArray(rawVal) || rawVal instanceof Set) {
      for (const item of rawVal) {
        pushHashInput(item);
      }
      return;
    }
    if (typeof rawVal === 'string') {
      const parts = rawVal.split(',');
      for (let i = 0; i < parts.length; i += 1) {
        const norm = normalizeLoaderShaderHashHex(parts[i]);
        if (norm && !seen.has(norm)) {
          seen.add(norm);
          skipShaders.push(norm);
        }
      }
      return;
    }
    const norm = normalizeLoaderShaderHashHex(rawVal);
    if (norm && !seen.has(norm)) {
      seen.add(norm);
      skipShaders.push(norm);
    }
  };

  let rawQuerySource = searchOrHref;
  if (rawQuerySource === null || rawQuerySource === undefined) {
    rawQuerySource =
      opts.locationSearch ??
      opts.search ??
      opts.pageUrl ??
      opts.locationHref ??
      opts.url ??
      (typeof self !== 'undefined' && self && self.location
        ? self.location.search || self.location.href
        : '');
  }

  let params = null;
  if (typeof URLSearchParams === 'function') {
    if (rawQuerySource instanceof URLSearchParams) {
      params = rawQuerySource;
    } else {
      const qs = extractQueryStringFromInput(rawQuerySource);
      if (qs.length > 0) {
        try {
          params = new URLSearchParams(qs);
        } catch (_) {
          params = null;
        }
      }
    }
  }

  if (params) {
    for (const [k, v] of params.entries()) {
      const lower = k.toLowerCase();
      if (
        lower === 'skipshaders' ||
        lower === 'skip_shaders' ||
        lower === 'skipshader' ||
        lower === 'skip_shader'
      ) {
        pushHashInput(v);
      } else if (lower === 'safeskips' || lower === 'safe_skips') {
        const parsedBool = parseLoaderBoolQueryValue(v);
        if (parsedBool !== null) {
          safeSkips = parsedBool;
        }
      }
    }
  }

  if (opts.skipShaders !== undefined && opts.skipShaders !== null) {
    pushHashInput(opts.skipShaders);
  }
  if (opts.skipShader !== undefined && opts.skipShader !== null) {
    pushHashInput(opts.skipShader);
  }
  if (typeof opts.safeSkips === 'boolean') {
    safeSkips = opts.safeSkips;
  } else if (opts.safeSkips !== undefined && opts.safeSkips !== null) {
    const parsedBool = parseLoaderBoolQueryValue(opts.safeSkips);
    if (parsedBool !== null) {
      safeSkips = parsedBool;
    }
  }

  return { skipShaders, safeSkips };
}

function parseVisualProbeQueryOption(searchOrHref = null, explicitOptions = null) {
  const opts = explicitOptions && typeof explicitOptions === 'object' ? explicitOptions : {};
  if (typeof opts.visualProbe === 'boolean') return opts.visualProbe;
  if (opts.visualProbe !== undefined && opts.visualProbe !== null) {
    const parsedExplicit = parseLoaderBoolQueryValue(opts.visualProbe);
    if (parsedExplicit !== null) return parsedExplicit;
  }
  let rawQuerySource = searchOrHref;
  if (rawQuerySource === null || rawQuerySource === undefined) {
    rawQuerySource =
      opts.locationSearch ??
      opts.search ??
      opts.pageUrl ??
      opts.locationHref ??
      opts.url ??
      (typeof self !== 'undefined' && self && self.location
        ? self.location.search || self.location.href
        : '');
  }
  if (!rawQuerySource) return null;
  let params = null;
  if (typeof URLSearchParams === 'function') {
    if (rawQuerySource instanceof URLSearchParams) {
      params = rawQuerySource;
    } else {
      const qs = extractQueryStringFromInput(rawQuerySource);
      if (qs.length > 0 && /visual_?probe/i.test(qs)) {
        try {
          params = new URLSearchParams(qs);
        } catch (_) {
          params = null;
        }
      }
    }
  }
  if (!params) return null;
  let result = null;
  for (const [k, v] of params.entries()) {
    const lower = k.toLowerCase();
    if (lower === 'visualprobe' || lower === 'visual_probe') {
      const parsedBool = parseLoaderBoolQueryValue(v);
      if (parsedBool !== null) result = parsedBool;
    }
  }
  return result;
}

function applySkipShadersToGpuInit(gpuInit, msg = {}) {
  if (!gpuInit || typeof gpuInit !== 'object') return gpuInit;
  const parsed = parseSkipShadersQueryOptions(null, msg);
  if (parsed.skipShaders.length > 0) {
    gpuInit.skipShaders = parsed.skipShaders;
  }
  if (parsed.safeSkips === true) {
    gpuInit.safeSkips = true;
  } else if (msg && typeof msg === 'object' && msg.safeSkips === false) {
    gpuInit.safeSkips = false;
  }
  if (parseVisualProbeQueryOption(null, msg) === true) {
    gpuInit.visualProbe = true;
  }
  // #2419: pipeline warm list options (app_bootstrap.js ?pipelineWarm= / ?pipelineWarmUrl= / ?pipelineWarmExport= / ?pipelineWarmPack=).
  if (msg && typeof msg === 'object') {
    for (const k of ['pipelineWarm', 'pipelineWarmExport', 'pipelineWarmPack']) if (typeof msg[k] === 'boolean') gpuInit[k] = msg[k];
    if (typeof msg.pipelineWarmUrl === 'string') gpuInit.pipelineWarmUrl = msg.pipelineWarmUrl;
    if (typeof msg.lazyPso === 'boolean' || typeof msg.lazyPso === 'number') gpuInit.lazyPso = msg.lazyPso;
    if (typeof msg.gpuBreadcrumbs === 'boolean' || typeof msg.gpuBreadcrumbs === 'number') gpuInit.gpuBreadcrumbs = msg.gpuBreadcrumbs;
    if (msg.visualProbeOptions && typeof msg.visualProbeOptions === 'object') gpuInit.visualProbeOptions = msg.visualProbeOptions;
    if (msg.bgTrace === true) gpuInit.bgTrace = true; if (typeof msg.pipelineWaitMs === 'number') gpuInit.pipelineWaitMs = msg.pipelineWaitMs; if (msg.pipelineWaitAll === true) gpuInit.pipelineWaitAll = true; // #2419 (?pipelineWaitMs=X)
    if (msg.rbTrace === true) gpuInit.rbTrace = true;
    if (msg.bgFastPath === false) gpuInit.bgFastPath = false; // #2419 (?bgFastPath=0)
    if (msg.gpuCallTiming === true) gpuInit.gpuCallTiming = true; if (msg.gpuObjLog === true) gpuInit.gpuObjLog = true; if (typeof msg.pipelineBudget === 'number') gpuInit.pipelineBudget = msg.pipelineBudget; // #2419 opt-in (?gpuCallTiming=1, ?gpuObjLog=1, ?pipelineBudget=N)
    for (const k of ['submitCap', 'submitBatch']) if (typeof msg[k] === 'number') gpuInit[k] = msg[k]; // #2419 opt-in (?submitCap=N, ?submitBatch=K)
    if (typeof msg.gpuPassTime === 'number') Object.assign(gpuInit, { gpuPassTime: msg.gpuPassTime, enablePassTimer: false }); // #2419 opt-in (?gpuPassTime=N); keeps gpu_timer.js off
    if (typeof msg.frameGraphTrace === 'number' || msg.frameGraphTrace === true) gpuInit.frameGraphTrace = msg.frameGraphTrace; // #2419 opt-in (?frameGraphTrace=N)
    if (msg.shaderChurn === true) gpuInit.shaderChurn = true; if (msg.twinLazy === false) gpuInit.twinLazy = false; // #2419 opt-in ?shaderChurn=1, opt-out ?twinLazy=0
    if (typeof msg.shaderModuleMb === 'number') gpuInit.shaderModuleMb = msg.shaderModuleMb; if (typeof msg.wgslPackMeta === 'string') gpuInit.wgslPackMeta = msg.wgslPackMeta; if (typeof msg.remapCache === 'number') gpuInit.remapCache = msg.remapCache; // #2419 (?shaderModuleMb=N, ?wgslPackMeta=0|1|verify, ?remapCache=N)
    if (typeof msg.drainSliceMs === 'number') gpuInit.drainSliceMs = msg.drainSliceMs;
    if (msg.computeNoSkip === true) gpuInit.computeNoSkip = true; if (msg.presentPolicy && typeof msg.presentPolicy === 'object') gpuInit.presentPolicy = msg.presentPolicy; // #2419 opt-in (?computeNoSkip=1, ?presentPolicy=)
  }
  return gpuInit;
}

const {
  MAX_BCPACK_TABLES_BYTES,
  parseBcpackTablesConfig,
  applyBcpackTablesToIoInit,
  coerceBcpackBytes,
  loadBcpackTablesIntoWasmModule,
  fetchBcpackTablesBuffer,
} = (typeof globalThis !== 'undefined' && globalThis.PlayGta6LoaderBcpackTables) ||
  (typeof require === 'function' ? require('./workers/loader_bcpack_tables.js') : {});
const SAFE_BCPACK_REASON_RE = /^(?:not_found|too_large|empty|unavailable|http_\d+|http_error|no_export|no_allocator|alloc_failed|no_memory)$/;
function formatBcpackWarning(phase, source, res) {
  const raw = typeof source === 'string' ? source.split(/[?#]/, 1)[0].trim() : '';
  const clean = /^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\/\/|[/\\])/.test(raw) ? '' : raw.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/\\]*/, '').replace(/[/\\]+$/, '');
  const seg = (clean.split(/[/\\]/).pop() || '').replace(/[\x00-\x1f\x7f]/g, '');
  const label = seg && !seg.includes(':') ? seg : 'bcpack.pg6bcpak';
  const reason = res && typeof res.reason === 'string' && SAFE_BCPACK_REASON_RE.test(res.reason) ? res.reason : '';
  const status = res && typeof res.status === 'number' && Number.isFinite(res.status) && res.status > 0 ? res.status : 0;
  let detail;
  if (reason === 'too_large') detail = status ? `HTTP ${status}, exceeds 4 MiB cap` : 'exceeds 4 MiB cap';
  else if (phase === 'fetch') detail = status ? (reason && reason !== `http_${status}` ? `HTTP ${status}, ${reason}` : `HTTP ${status}`) : (reason || 'fetch_error');
  else detail = reason || (res && typeof res.result === 'number' && Number.isFinite(res.result) ? `status=${res.result}` : 'load_error');
  return `BCPack tables warning: failed to ${phase === 'fetch' ? 'fetch' : 'load'} ${label} (${detail})`;
}

function createWorkerBootInitPayloads(msg = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createWorkerBootInitPayloads(msg);
  }
  const bootFields = collectBootBridgeInitFields(msg);
  return {
    ioInit: Object.assign({ init: true, dataBase: msg.dataBase }, bootFields),
    gpuInit: Object.assign(
      { init: true, canvas: msg.canvas, width: msg.width, height: msg.height, memoryProfile: msg.memoryProfile },
      bootFields,
    ),
  };
}

function createWorkerBootInitPayloadsWithTransfers(msg = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createWorkerBootInitPayloadsWithTransfers(msg);
  }
  const base = createWorkerBootInitPayloads(msg);
  return {
    ioInit: base.ioInit,
    gpuInit: base.gpuInit,
    ioTransferList: [],
    gpuTransferList: msg && msg.canvas ? [msg.canvas] : [],
    transferredArrayBufferCount: 0,
  };
}

// Builds Wasm64/Wasm32 `env` host import functions matching docs/wasm_abi.md and runtime/os/os_shim.cpp.
function createHostImports(options = {}) {
  let currentMemory = options.memory || null;
  const getMemory = typeof options.getMemory === 'function' ? options.getMemory : null;
  const logFn = typeof options.log === 'function' ? options.log : (msg) => report(`[wasm] ${msg}`);
  const wgpuSubmitFn = typeof options.wgpuSubmit === 'function' ? options.wgpuSubmit : null;
  const onFirstPresent = typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
  const reportFn = typeof options.report === 'function' ? options.report : report;
  const emitFirstPresentLog = options.emitFirstPresentLog === true;
  let currentHttpfsClient = options.httpfsClient || null;
  const getHttpfsClient = typeof options.getHttpfsClient === 'function' ? options.getHttpfsClient : null;
  const store = options.userdataStore || null;
  const cmdBufferPool = options.cmdBufferPool && typeof options.cmdBufferPool.acquire === 'function' ? options.cmdBufferPool : null;
  const fallbackChunkPool = options.fallbackChunkPool && typeof options.fallbackChunkPool.acquire === 'function' ? options.fallbackChunkPool : createBoundedFallbackChunkPool();
  const normRing = (r, l) => (!r ? null : isSharedArrayBuffer(r) ? createSabGpuRingProducer(r, l || null) : (typeof r === 'object' && (typeof r.writeBytes === 'function' || typeof r.tryWrite === 'function')) ? r : null);
  let activeGpuRing = normRing(options.gpuRing, options.gpuRingLockSab);
  let activeGpuRingLockI32 = isSharedArrayBuffer(options.gpuRingLockSab) && options.gpuRingLockSab.byteLength >= 4 ? new Int32Array(options.gpuRingLockSab, 0, 1) : null;
  const onSabRingDrainNeeded = typeof options.onSabRingDrainNeeded === 'function' ? options.onSabRingDrainNeeded : null;
  const sabRingWaitStepMs = typeof options.sabRingWaitStepMs === 'number' && Number.isFinite(options.sabRingWaitStepMs) && options.sabRingWaitStepMs >= 1 ? Math.min(100, Math.floor(options.sabRingWaitStepMs)) : WGPU_CMD_SAB_RING_WAIT_STEP_MS;
  const sabRingWaitDeadlineMs = typeof options.sabRingWaitDeadlineMs === 'number' && Number.isFinite(options.sabRingWaitDeadlineMs) && options.sabRingWaitDeadlineMs >= 0 ? Math.min(30000, Math.floor(options.sabRingWaitDeadlineMs)) : WGPU_CMD_SAB_RING_WAIT_DEADLINE_MS;
  const clockNowFn = typeof options.nowFn === 'function' ? options.nowFn : Date.now;
  const maxSingleSubmitBytes = Number.isInteger(options.maxSingleSubmitBytes) && options.maxSingleSubmitBytes > 0 ? options.maxSingleSubmitBytes : 0;
  const oomChunkBytes = Number.isInteger(options.oomChunkBytes) && options.oomChunkBytes >= WGPU_CMD_OOM_MIN_CHUNK_BYTES ? options.oomChunkBytes : WGPU_CMD_OOM_CHUNK_BYTES;
  const throwOnUnrecoverableOom = options.throwOnUnrecoverableOom === true;
  const onWgpuSubmitOom = typeof options.onWgpuSubmitOom === 'function' ? options.onWgpuSubmitOom : null;
  let firstPresentEmitted = false, sabWriteBufferScratch = null;
  let oomPressureCooldown = 0, oomRecoveries = 0, chunkedSubmits = 0, chunksEmitted = 0, droppedSubmits = 0, droppedBytesTotal = 0;
  let sabRingSubmits = 0, sabRingChunks = 0, sabRingBytes = 0, sabRingBackpressureWaits = 0, sabRingBackpressureTimeouts = 0, sabRingShutdownFallbacks = 0, sabRingUnsupportedFallbacks = 0, fallbackPoolHits = 0, oomWarningsEmitted = 0;
  let sabRingLongWaits = 0, ringWaitWarningsEmitted = 0, sabRingTooLargeFallbacks = 0, ringTooLargeWarningsEmitted = 0, sabRingDrainPokesSkipped = 0;
  const drainPokeMeta = { hasPresent: false, bytesWritten: 0 };

  function activeBuffer() { return resolveBuffer(getMemory ? getMemory() || currentMemory : currentMemory); }
  function activeHttpfsClient() { return getHttpfsClient ? getHttpfsClient() || currentHttpfsClient : currentHttpfsClient; }
  function host_log(ptr, len) {
    const buf = activeBuffer();
    if (!buf) return;
    logFn(utf8Decoder.decode(copyMemoryBytes(buf, ptr, len)));
  }
  function emitFirstPresent(bytes, info) {
    if (firstPresentEmitted || !info || !info.hasPresent) return;
    firstPresentEmitted = true;
    const detail = { packetCount: info.packetCount, byteLength: bytes && typeof bytes.byteLength === 'number' ? bytes.byteLength : 0 };
    try { if (onFirstPresent) onFirstPresent(detail); } catch {}
    try { reportFn('[boot] FIRST_PRESENT'); } catch {}
    if (emitFirstPresentLog) { try { logFn('[boot] FIRST_PRESENT'); } catch {} }
  }
  const rU16 = (u8, o) => u8[o] | (u8[o + 1] << 8);
  const rU32 = (u8, o) => (u8[o] | (u8[o + 1] << 8) | (u8[o + 2] << 16) | (u8[o + 3] << 24)) >>> 0;
  const wU16 = (u8, o, v) => { u8[o] = v & 0xff; u8[o + 1] = (v >>> 8) & 0xff; };
  const wU32 = (u8, o, v) => { u8[o] = v & 0xff; u8[o + 1] = (v >>> 8) & 0xff; u8[o + 2] = (v >>> 16) & 0xff; u8[o + 3] = (v >>> 24) & 0xff; };
  const isPoolEligible = (n) => Boolean(cmdBufferPool && (typeof cmdBufferPool.isEligibleSize === 'function' ? cmdBufferPool.isEligibleSize(n) : n >= WGPU_CMD_POOL_MIN_BYTES && n <= WGPU_CMD_POOL_MAX_BYTES));
  function canSplitBatch(u8, start, len, chunkTarget) {
    const end = start + len;
    let cur = start, cnt = 0, op0 = -1, pay0 = 0;
    while (cur < end) {
      if (cur + GPU_PACKET_HEADER_BYTES > end) return false;
      const op = rU16(u8, cur), pay = rU32(u8, cur + 4), nxt = cur + GPU_PACKET_HEADER_BYTES + pay;
      if (nxt > end) return false;
      if (cnt === 0) { op0 = op; pay0 = pay; }
      cnt += 1; cur = nxt;
    }
    if (cnt >= 2) return true;
    if (cnt === 1 && op0 === GPU_OPCODE_WRITE_BUFFER && pay0 >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES) {
      const dLen = rU32(u8, start + GPU_PACKET_HEADER_BYTES + 8);
      return GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + dLen <= pay0 && dLen > chunkTarget;
    }
    return false;
  }
  function dispatchChunk(view, bufObj, byteLength, usePool) {
    if (!firstPresentEmitted) emitFirstPresent(view, inspectGpuPacketBatchForPresent(view));
    if (!wgpuSubmitFn) return;
    if (usePool) wgpuSubmitFn(view, { cmdBuffer: bufObj, byteLength, recycleBuffer: true });
    else wgpuSubmitFn(view);
  }
  function allocChunk(size, allowPool, cleared) {
    if (size <= WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES) {
      if (fallbackChunkPool) { const fb = fallbackChunkPool.acquire(size); if (fb) { fallbackPoolHits += 1; return { buf: fb, pooled: true, cleared }; } }
      if (cmdBufferPool && typeof cmdBufferPool.acquireCapped === 'function') { const cap = cmdBufferPool.acquireCapped(size, WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES); if (cap) { fallbackPoolHits += 1; return { buf: cap, pooled: true, cleared }; } }
    }
    const eligible = allowPool && isPoolEligible(size);
    if (eligible) { const p = cmdBufferPool.acquire(size); if (p) return { buf: p, pooled: true, cleared }; }
    const wantRecycle = eligible || (Boolean(cmdBufferPool) && size === WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES);
    try { return { buf: new ArrayBuffer(size), pooled: wantRecycle, cleared }; } catch (err) {
      if (!isRangeErrorLike(err)) throw err;
      if (!cleared) {
        if (cmdBufferPool && typeof cmdBufferPool.clear === 'function') cmdBufferPool.clear();
        if (fallbackChunkPool && typeof fallbackChunkPool.clear === 'function') fallbackChunkPool.clear();
        try { return { buf: new ArrayBuffer(size), pooled: wantRecycle, cleared: true }; } catch (retryErr) {
          if (!isRangeErrorLike(retryErr)) throw retryErr;
          return { buf: null, pooled: false, cleared: true, error: retryErr };
        }
      }
      return { buf: null, pooled: false, cleared, error: err };
    }
  }
  function submitSplitWriteBuffer(u8, pktOff, pktFlags, payloadBytes, cap, allowPool, poolCleared) {
    const pOff = pktOff + GPU_PACKET_HEADER_BYTES, id = rU32(u8, pOff), baseDst = rU32(u8, pOff + 4), totalData = rU32(u8, pOff + 8), rsv = rU32(u8, pOff + 12);
    if (GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + totalData > payloadBytes) return { ok: false, chunks: 0, cleared: poolCleared, error: null };
    const dataBase = pOff + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES, ovh = GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
    let maxData = Math.max(4096, (cap - ovh) & ~3), written = 0, chunks = 0, cleared = poolCleared, lastErr = null;
    while (written < totalData) {
      const rem = totalData - written;
      let sub = rem <= maxData ? rem : maxData & ~3;
      if (sub <= 0) sub = rem;
      const allocBytes = ovh + sub, alloc = allocChunk(allocBytes, allowPool, cleared);
      cleared = alloc.cleared;
      if (!alloc.buf) {
        lastErr = alloc.error || lastErr;
        if (maxData > 4096) { maxData = Math.max(4096, (maxData >>> 1) & ~3); continue; }
        return { ok: false, chunks, cleared, error: lastErr };
      }
      const view = new Uint8Array(alloc.buf, 0, allocBytes);
      wU16(view, 0, GPU_OPCODE_WRITE_BUFFER); wU16(view, 2, pktFlags); wU32(view, 4, GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + sub);
      wU32(view, 8, id); wU32(view, 12, (baseDst + written) >>> 0); wU32(view, 16, sub); wU32(view, 20, rsv);
      view.set(u8.subarray(dataBase + written, dataBase + written + sub), ovh);
      dispatchChunk(view, alloc.buf, allocBytes, alloc.pooled);
      written += sub; chunks += 1;
    }
    return { ok: true, chunks, cleared, error: null };
  }
  function submitChunked(u8, start, totalLen, initialCap, allowPool, poolCleared) {
    const end = start + totalLen;
    let cur = start, lim = Math.max(WGPU_CMD_OOM_MIN_CHUNK_BYTES, initialCap), cleared = poolCleared, chunks = 0, lastErr = null;
    while (cur < end) {
      if (cur + GPU_PACKET_HEADER_BYTES > end) {
        const tailLen = end - cur, a = allocChunk(tailLen, false, cleared);
        cleared = a.cleared;
        if (!a.buf) return { ok: false, chunks, droppedBytes: tailLen, cleared, error: a.error || lastErr };
        const v = new Uint8Array(a.buf, 0, tailLen); v.set(u8.subarray(cur, end));
        dispatchChunk(v, a.buf, tailLen, false); chunks += 1; cur = end; break;
      }
      const op = rU16(u8, cur), fl = rU16(u8, cur + 2), pay = rU32(u8, cur + 4), pktTot = GPU_PACKET_HEADER_BYTES + pay;
      if (cur + pktTot > end) {
        const remLen = end - cur, a = allocChunk(remLen, false, cleared);
        cleared = a.cleared;
        if (!a.buf) return { ok: false, chunks, droppedBytes: remLen, cleared, error: a.error || lastErr };
        const v = new Uint8Array(a.buf, 0, remLen); v.set(u8.subarray(cur, end));
        dispatchChunk(v, a.buf, remLen, false); chunks += 1; cur = end; break;
      }
      if (pktTot > lim) {
        if (op === GPU_OPCODE_WRITE_BUFFER && pay >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES) {
          const sp = submitSplitWriteBuffer(u8, cur, fl, pay, lim, allowPool, cleared);
          cleared = sp.cleared; chunks += sp.chunks;
          if (!sp.ok) return { ok: false, chunks, droppedBytes: end - cur, cleared, error: sp.error || lastErr };
          cur += pktTot; continue;
        }
        const a = allocChunk(pktTot, false, cleared); cleared = a.cleared;
        if (!a.buf) return { ok: false, chunks, droppedBytes: end - cur, cleared, error: a.error || lastErr };
        const v = new Uint8Array(a.buf, 0, pktTot); v.set(u8.subarray(cur, cur + pktTot));
        dispatchChunk(v, a.buf, pktTot, false); chunks += 1; cur += pktTot; continue;
      }
      let gEnd = cur + pktTot, gCnt = 1;
      while (gEnd + GPU_PACKET_HEADER_BYTES <= end) {
        const nTot = GPU_PACKET_HEADER_BYTES + rU32(u8, gEnd + 4);
        if (gEnd + nTot > end || gEnd - cur + nTot > lim) break;
        gEnd += nTot; gCnt += 1;
      }
      const gLen = gEnd - cur, a = allocChunk(gLen, allowPool, cleared); cleared = a.cleared;
      if (!a.buf) {
        lastErr = a.error || lastErr;
        if (gCnt > 1 || lim > WGPU_CMD_OOM_MIN_CHUNK_BYTES) {
          lim = Math.max(WGPU_CMD_OOM_MIN_CHUNK_BYTES, Math.min(lim >>> 1, gLen >>> 1));
          if (gCnt === 1 && gLen <= WGPU_CMD_OOM_MIN_CHUNK_BYTES) return { ok: false, chunks, droppedBytes: end - cur, cleared, error: lastErr };
          continue;
        }
        if (op === GPU_OPCODE_WRITE_BUFFER && pay > 4096 + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES) {
          const sp = submitSplitWriteBuffer(u8, cur, fl, pay, 4096 + GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES, false, cleared);
          cleared = sp.cleared; chunks += sp.chunks;
          if (sp.ok) { cur += pktTot; continue; }
          lastErr = sp.error || lastErr;
        }
        return { ok: false, chunks, droppedBytes: end - cur, cleared, error: lastErr };
      }
      const v = new Uint8Array(a.buf, 0, gLen); v.set(u8.subarray(cur, gEnd));
      dispatchChunk(v, a.buf, gLen, a.pooled); chunks += 1; cur = gEnd;
    }
    return { ok: true, chunks, droppedBytes: 0, cleared, error: null };
  }
  function notifyOom(detail) {
    if (onWgpuSubmitOom) { try { onWgpuSubmitOom(detail); } catch {} }
    if (oomWarningsEmitted < 8) {
      oomWarningsEmitted += 1;
      const rs = detail && detail.reason ? ` reason=${detail.reason}` : '';
      try { reportFn(`[wgpu-submit-oom] ${detail.recovered ? 'recovered' : 'dropped'} bytes=${detail.byteLength} chunks=${detail.chunks} droppedBytes=${detail.droppedBytes} wasmMemBytes=${detail.wasmMemBytes}${rs}`); } catch {}
    }
  }
  // Rare-event log (first 8): a submit that waited past WGPU_CMD_SAB_RING_LONG_WAIT_MS for ring space, or one whose
  // rest went by postMessage after a time-out (out of ring order).
  function noteRingWait(waitedMs, timedOutBytes) {
    if (timedOutBytes === 0) sabRingLongWaits += 1;
    if (ringWaitWarningsEmitted >= 8) return;
    ringWaitWarningsEmitted += 1;
    try { logFn(timedOutBytes > 0 ? `[wgpu-submit] SAB ring backpressure time-out after ${waitedMs} ms: ${timedOutBytes} bytes go by postMessage, out of ring order (#2419)` : `[wgpu-submit] SAB ring backpressure wait ${waitedMs} ms (long wait ${sabRingLongWaits}), batch kept on the ring`); } catch {}
  }
  // Rare-event log (first 8): indivisible packet > SAB ring capacity fell back to postMessage.
  function noteRingTooLarge(opcode, packetBytes, remainingBytes, ringCap) {
    sabRingTooLargeFallbacks += 1;
    if (ringTooLargeWarningsEmitted >= 8) return;
    ringTooLargeWarningsEmitted += 1;
    try { logFn(`[wgpu-submit] SAB ring packet too-large (opcode=${opcode} packetBytes=${packetBytes} ringCap=${ringCap}): ${remainingBytes} bytes go by postMessage, out of ring order (#2419)`); } catch {}
  }
  const isRingDown = (ring) => {
    if (!ring || ring._destroyed === true) return true;
    try { if (ring.isShutdown === true) return true; if (ring.headerU32 && typeof Atomics !== 'undefined') return (Atomics.load(ring.headerU32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0; } catch { return true; }
    return false;
  };
  const isRingWakerArmed = (ring) => { const h = ring && (ring.headerI32 || ring.headerU32); if (!h || h.length <= GPU_RING_HDR_WAKER_FLAGS || typeof Atomics === 'undefined') return false; try { return (Atomics.load(h, GPU_RING_HDR_WAKER_FLAGS) & GPU_RING_WAKER_FLAG_ARMED) !== 0; } catch { return false; } };
  const wakeArmedWaker = (ring) => { const h = ring && ring.headerI32; if (h && h.length > GPU_RING_HDR_NOTIFY_SEQ && typeof Atomics !== 'undefined') try { Atomics.add(h, GPU_RING_HDR_NOTIFY_SEQ, 1); Atomics.notify(h, GPU_RING_HDR_NOTIFY_SEQ, 1); } catch {} };
  const pokeDrain = (hasPresent, bytesWritten, forceWake = false) => {
    if (!onSabRingDrainNeeded) return;
    if (!forceWake && isRingWakerArmed(activeGpuRing)) { sabRingDrainPokesSkipped += 1; return; }
    drainPokeMeta.hasPresent = hasPresent === true; drainPokeMeta.bytesWritten = bytesWritten;
    try { onSabRingDrainNeeded(drainPokeMeta); } catch {}
  };
  const lockRing = (ring, deadlineMs) => {
    if (typeof ring.acquireLock === 'function') return ring.acquireLock(deadlineMs, sabRingWaitStepMs, clockNowFn);
    if (!activeGpuRingLockI32 || Atomics.compareExchange(activeGpuRingLockI32, 0, 0, 1) === 0) return 'ok';
    while (clockNowFn() < deadlineMs) {
      if (isRingDown(ring)) return 'shutdown';
      if (Atomics.compareExchange(activeGpuRingLockI32, 0, 0, 1) === 0) return 'ok';
      if (typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function') return 'unsupported';
      const rem = deadlineMs - clockNowFn(); if (rem <= 0) break;
      try { Atomics.wait(activeGpuRingLockI32, 0, 1, Math.min(sabRingWaitStepMs, rem)); } catch { return 'unsupported'; }
    }
    return isRingDown(ring) ? 'shutdown' : Atomics.compareExchange(activeGpuRingLockI32, 0, 0, 1) === 0 ? 'ok' : 'timed-out';
  };
  const unlockRing = (ring) => {
    if (typeof ring.releaseLock === 'function') { ring.releaseLock(); return; }
    if (activeGpuRingLockI32) { Atomics.store(activeGpuRingLockI32, 0, 0); Atomics.notify(activeGpuRingLockI32, 0, 1); }
  };
  function waitRingSpace(ring, req, deadlineMs, pendingBytes) {
    if (isRingDown(ring)) return 'shutdown';
    const cap = typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0;
    if (cap > 0 && req > cap) return 'too-large';
    const hasFree = typeof ring.freeBytes === 'function';
    if (hasFree && ring.freeBytes() >= req) return 'ok';
    if (sabRingWaitDeadlineMs <= 0) { sabRingBackpressureTimeouts += 1; return 'timed-out'; }
    const hasWait = typeof ring.waitForSpace === 'function', hdrI32 = !hasWait && ring.headerI32 ? ring.headerI32 : null;
    if (!hasWait && (!hdrI32 || typeof Atomics === 'undefined' || typeof Atomics.wait !== 'function')) return 'unsupported';
    pokeDrain(false, pendingBytes);
    while (clockNowFn() < deadlineMs) {
      if (isRingDown(ring)) return 'shutdown';
      if (hasFree && ring.freeBytes() >= req) return 'ok';
      const rem = deadlineMs - clockNowFn(); if (rem <= 0) break;
      const step = Math.min(sabRingWaitStepMs, Math.max(1, rem));
      let wr;
      if (hasWait) { try { wr = ring.waitForSpace(req, step); } catch { wr = 'unsupported'; } }
      else { const rp = Atomics.load(hdrI32, GPU_RING_HDR_READ_POS); if (isRingDown(ring)) return 'shutdown'; if (hasFree && ring.freeBytes() >= req) return 'ok'; try { wr = Atomics.wait(hdrI32, GPU_RING_HDR_READ_POS, rp, step); } catch { wr = 'unsupported'; } }
      if (wr === 'shutdown' || isRingDown(ring)) return 'shutdown';
      if (wr === 'unsupported') return 'unsupported';
      sabRingBackpressureWaits += 1;
      if (hasFree) { if (ring.freeBytes() >= req) return 'ok'; if (wr === 'timed-out') { if (isRingWakerArmed(ring)) wakeArmedWaker(ring); pokeDrain(false, pendingBytes); } }
      else if (wr === 'ok' || wr === 'not-equal') return 'ok';
      else if (wr === 'timed-out') { if (isRingWakerArmed(ring)) wakeArmedWaker(ring); pokeDrain(false, pendingBytes); }
    }
    if (isRingDown(ring)) return 'shutdown';
    if (hasFree && ring.freeBytes() >= req) return 'ok';
    sabRingBackpressureTimeouts += 1; return 'timed-out';
  }
  function writeRingSlice(ring, slice, pendingBytes) {
    const len = slice.byteLength;
    if (len === 0) return 'ok';
    const cap = typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0;
    if (cap > 0 && len > cap) return 'too-large';
    const hasFree = typeof ring.freeBytes === 'function', deadlineMs = clockNowFn() + sabRingWaitDeadlineMs;
    while (true) {
      if (isRingDown(ring)) return 'shutdown';
      if (hasFree && ring.freeBytes() < len) { const ws = waitRingSpace(ring, len, deadlineMs, pendingBytes); if (ws !== 'ok') return ws; }
      let ok = false;
      try { const r = typeof ring.writeBytes === 'function' ? ring.writeBytes(slice) : ring.tryWrite(slice); ok = r === true || (typeof r === 'number' && r === len); } catch { return 'shutdown'; }
      if (ok) { sabRingChunks += 1; sabRingBytes += len; if (!firstPresentEmitted) emitFirstPresent(slice, inspectGpuPacketBatchForPresent(slice)); return 'ok'; }
      if (isRingDown(ring)) return 'shutdown';
      const ws = waitRingSpace(ring, len, deadlineMs, pendingBytes); if (ws !== 'ok') return ws;
    }
  }
  function writeRingSplitWriteBuffer(ring, u8, pktOff, pktFlags, payloadBytes, cap, pendingBytes) {
    const pOff = pktOff + GPU_PACKET_HEADER_BYTES, id = rU32(u8, pOff), baseDst = rU32(u8, pOff + 4), totalData = rU32(u8, pOff + 8), rsv = rU32(u8, pOff + 12);
    if (GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + totalData > payloadBytes) return { status: 'too-large', written: 0 };
    const ovh = GPU_PACKET_HEADER_BYTES + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES, maxSub = Math.min(cap, WGPU_CMD_SAB_RING_MIN_CHUNK_BYTES);
    if (maxSub <= ovh + 4) return { status: 'too-large', written: 0 };
    if (!sabWriteBufferScratch || sabWriteBufferScratch.byteLength < maxSub) {
      let sz = maxSub;
      while (sz >= ovh + 4096) { try { sabWriteBufferScratch = new Uint8Array(sz); break; } catch (e) { if (!isRangeErrorLike(e)) throw e; sz = ovh + (((sz - ovh) >>> 1) & ~3); } }
      if (!sabWriteBufferScratch || sabWriteBufferScratch.byteLength < ovh + 4) return { status: 'too-large', written: 0 };
    }
    const sc = sabWriteBufferScratch, maxData = (Math.min(sc.byteLength, maxSub) - ovh) & ~3, dataBase = pOff + GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES;
    let written = 0;
    while (written < totalData) {
      const rem = totalData - written, sub = rem <= maxData ? rem : maxData, pktLen = ovh + sub;
      wU16(sc, 0, GPU_OPCODE_WRITE_BUFFER); wU16(sc, 2, pktFlags); wU32(sc, 4, GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES + sub);
      wU32(sc, 8, id); wU32(sc, 12, (baseDst + written) >>> 0); wU32(sc, 16, sub); wU32(sc, 20, rsv);
      sc.set(u8.subarray(dataBase + written, dataBase + written + sub), ovh);
      const st = writeRingSlice(ring, sc.subarray(0, pktLen), pendingBytes + written);
      if (st !== 'ok') return { status: st, written };
      written += sub; pokeDrain(false, pendingBytes + written);
    }
    return { status: 'ok', written };
  }
  function submitViaGpuRing(ring, u8, start, totalLen) {
    if (isRingDown(ring)) { sabRingShutdownFallbacks += 1; return { status: 'shutdown', consumedBytes: 0 }; }
    const lSt = lockRing(ring, clockNowFn() + sabRingWaitDeadlineMs);
    if (lSt !== 'ok') { if (lSt === 'shutdown') sabRingShutdownFallbacks += 1; else if (lSt === 'unsupported') sabRingUnsupportedFallbacks += 1; else if (lSt === 'timed-out') sabRingBackpressureTimeouts += 1; return { status: lSt, consumedBytes: 0 }; }
    let consumed = 0, sawPresent = false;
    try {
      const cap = typeof ring.capacityBytes === 'number' && ring.capacityBytes > 0 ? ring.capacityBytes : 0, end = start + totalLen;
      const canFit = cap === 0 || totalLen <= cap, hasImm = canFit && (typeof ring.freeBytes !== 'function' || ring.freeBytes() >= totalLen);
      const tgtCap = cap > 16 ? Math.max(16, cap >>> 1) : cap > 0 ? cap : totalLen;
      if (hasImm || (canFit && totalLen <= tgtCap)) {
        const hadFp = firstPresentEmitted, st = writeRingSlice(ring, u8.subarray(start, end), 0);
        if (st === 'ok') { consumed = totalLen; if (!hadFp && firstPresentEmitted) sawPresent = true; sabRingSubmits += 1; pokeDrain(sawPresent, consumed, sawPresent); return { status: 'ok', consumedBytes: consumed }; }
        if (st === 'shutdown') sabRingShutdownFallbacks += 1; else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1;
        return { status: st, consumedBytes: 0 };
      }
      let cur = start;
      while (cur < end) {
        if (cur + GPU_PACKET_HEADER_BYTES > end) {
          const rem = end - cur; if (cap > 0 && rem > cap) return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: -1, oversizePacketBytes: rem };
          const st = writeRingSlice(ring, u8.subarray(cur, end), consumed);
          if (st !== 'ok') { if (st === 'shutdown') sabRingShutdownFallbacks += 1; else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1; return { status: st, consumedBytes: consumed }; }
          consumed += rem; cur = end; break;
        }
        const op = rU16(u8, cur), fl = rU16(u8, cur + 2), pay = rU32(u8, cur + 4), pktTot = GPU_PACKET_HEADER_BYTES + pay;
        if (cur + pktTot > end) {
          const rem = end - cur; if (cap > 0 && rem > cap) return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: op, oversizePacketBytes: rem };
          const st = writeRingSlice(ring, u8.subarray(cur, end), consumed);
          if (st !== 'ok') { if (st === 'shutdown') sabRingShutdownFallbacks += 1; else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1; return { status: st, consumedBytes: consumed }; }
          consumed += rem; cur = end; break;
        }
        if (cap > 0 && pktTot > cap) {
          if (op === GPU_OPCODE_WRITE_BUFFER && pay >= GPU_WRITE_BUFFER_PAYLOAD_HEADER_BYTES) {
            const sr = writeRingSplitWriteBuffer(ring, u8, cur, fl, pay, cap, consumed);
            if (sr.status !== 'ok') { if (sr.status === 'shutdown') sabRingShutdownFallbacks += 1; else if (sr.status === 'unsupported') sabRingUnsupportedFallbacks += 1; return { status: sr.status, consumedBytes: consumed, partialWriteBuffer: sr.written > 0, oversizeOpcode: op, oversizePacketBytes: pktTot }; }
            consumed += pktTot; cur += pktTot; continue;
          }
          return { status: 'too-large', consumedBytes: consumed, oversizeOpcode: op, oversizePacketBytes: pktTot };
        }
        let gEnd = cur + pktTot, gPres = op === GPU_OPCODE_PRESENT;
        while (gEnd + GPU_PACKET_HEADER_BYTES <= end) {
          const nOp = rU16(u8, gEnd), nTot = GPU_PACKET_HEADER_BYTES + rU32(u8, gEnd + 4);
          if (gEnd + nTot > end || gEnd - cur + nTot > tgtCap) break;
          if (nOp === GPU_OPCODE_PRESENT) gPres = true;
          gEnd += nTot;
        }
        const hadFp = firstPresentEmitted, st = writeRingSlice(ring, u8.subarray(cur, gEnd), consumed);
        if (st !== 'ok') { if (st === 'shutdown') sabRingShutdownFallbacks += 1; else if (st === 'unsupported') sabRingUnsupportedFallbacks += 1; return { status: st, consumedBytes: consumed }; }
        const isFp = !hadFp && firstPresentEmitted; consumed += gEnd - cur; cur = gEnd; if (gPres || isFp) sawPresent = true;
        pokeDrain(gPres || isFp, consumed, isFp);
      }
      sabRingSubmits += 1; pokeDrain(sawPresent, consumed, false); return { status: 'ok', consumedBytes: consumed };
    } finally { if (consumed > 0 && consumed < totalLen) pokeDrain(sawPresent, consumed); unlockRing(ring); }
  }
  function host_wgpu_submit(ptr, len) {
    const buf = activeBuffer();
    if (!buf) return;
    const byteOffset = ptrToNumber(ptr, 'ptr'), byteLength = ptrToNumber(len, 'len');
    if (byteOffset + byteLength > buf.byteLength) {
      throw new RangeError(`Wasm memory read out of bounds: [${byteOffset}..${byteOffset + byteLength}) > ${buf.byteLength}`);
    }
    if (byteLength === 0) { if (wgpuSubmitFn) wgpuSubmitFn(new Uint8Array(0)); return; }
    const heapU8 = new Uint8Array(buf);
    let submitOffset = byteOffset, submitLength = byteLength, sabReason = 'no-sab-ring';
    if (activeGpuRing) {
      const ringStartMs = clockNowFn(), rr = submitViaGpuRing(activeGpuRing, heapU8, submitOffset, submitLength), ringWaitMs = clockNowFn() - ringStartMs;
      if (rr.status === 'ok') { if (ringWaitMs >= WGPU_CMD_SAB_RING_LONG_WAIT_MS) noteRingWait(ringWaitMs, 0); return; }
      if (rr.status === 'timed-out') noteRingWait(ringWaitMs, Math.max(1, submitLength - rr.consumedBytes));
      else if (rr.status === 'too-large') {
        const remBytes = Math.max(1, submitLength - rr.consumedBytes);
        const op = rr.oversizeOpcode !== undefined ? rr.oversizeOpcode : remBytes >= GPU_PACKET_HEADER_BYTES ? rU16(heapU8, submitOffset + rr.consumedBytes) : -1;
        noteRingTooLarge(op, rr.oversizePacketBytes !== undefined ? rr.oversizePacketBytes : remBytes, remBytes, activeGpuRing.capacityBytes > 0 ? activeGpuRing.capacityBytes : 0);
      }
      if (rr.status !== 'shutdown' && rr.consumedBytes === 0 && typeof activeGpuRing.availableBytes === 'function') { try { if (activeGpuRing.availableBytes() > 0) pokeDrain(false, 0, true); } catch {} }
      sabReason = `sab-${rr.status}`;
      if (rr.consumedBytes > 0) { submitOffset += rr.consumedBytes; submitLength -= rr.consumedBytes; if (submitLength <= 0) return; }
      if (rr.partialWriteBuffer === true || !wgpuSubmitFn) {
        if (rr.partialWriteBuffer === true || rr.status !== 'shutdown') {
          droppedSubmits += 1; droppedBytesTotal += submitLength;
          notifyOom({ recovered: false, byteLength, chunks: 0, droppedBytes: submitLength, wasmMemBytes: buf.byteLength, reason: sabReason });
        }
        return;
      }
    }
    const proactiveCap = oomPressureCooldown > 0 ? oomChunkBytes : maxSingleSubmitBytes;
    if (wgpuSubmitFn && proactiveCap > 0 && submitLength > proactiveCap && canSplitBatch(heapU8, submitOffset, submitLength, oomChunkBytes)) {
      const allowPool = oomPressureCooldown === 0;
      if (oomPressureCooldown > 0) oomPressureCooldown -= 1;
      const sp = submitChunked(heapU8, submitOffset, submitLength, oomChunkBytes, allowPool, false);
      if (sp.ok) { chunkedSubmits += 1; chunksEmitted += sp.chunks; return; }
      oomPressureCooldown = WGPU_CMD_OOM_PRESSURE_COOLDOWN_SUBMITS; droppedSubmits += 1; droppedBytesTotal += sp.droppedBytes;
      notifyOom({ recovered: false, byteLength, chunks: sp.chunks, droppedBytes: sp.droppedBytes, wasmMemBytes: buf.byteLength, reason: sabReason });
      if (throwOnUnrecoverableOom && sp.error) rethrowArrayBufferOom(sp.error, 'host_wgpu_submit', submitLength, buf.byteLength);
      return;
    }
    const eligible = isPoolEligible(submitLength);
    let targetBuf = eligible ? cmdBufferPool.acquire(submitLength) : null, oomErr = null, poolCleared = false;
    if (!targetBuf) {
      try { targetBuf = eligible ? new ArrayBuffer(submitLength) : copyMemoryBytes(buf, submitOffset, submitLength).buffer; } catch (err) {
        if (!isRangeErrorLike(err) || /^Wasm memory read out of bounds/i.test(err.message || '')) throw err;
        if (cmdBufferPool && typeof cmdBufferPool.clear === 'function') {
          cmdBufferPool.clear(); poolCleared = true;
          try { targetBuf = eligible ? new ArrayBuffer(submitLength) : copyMemoryBytes(buf, submitOffset, submitLength).buffer; } catch (retryErr) {
            if (!isRangeErrorLike(retryErr)) throw retryErr;
            oomErr = retryErr;
          }
        } else { oomErr = err; }
      }
    }
    if (targetBuf) {
      const view = new Uint8Array(targetBuf, 0, submitLength);
      if (eligible) view.set(heapU8.subarray(submitOffset, submitOffset + submitLength));
      dispatchChunk(view, targetBuf, submitLength, eligible);
      return;
    }
    if (!wgpuSubmitFn) rethrowArrayBufferOom(oomErr, 'host_wgpu_submit', submitLength, buf.byteLength);
    oomPressureCooldown = WGPU_CMD_OOM_PRESSURE_COOLDOWN_SUBMITS;
    const chunkTarget = Math.min(oomChunkBytes, Math.max(WGPU_CMD_OOM_MIN_CHUNK_BYTES, submitLength >>> 1));
    const res = submitChunked(heapU8, submitOffset, submitLength, chunkTarget, false, poolCleared);
    if (res.ok) {
      oomRecoveries += 1; chunkedSubmits += 1; chunksEmitted += res.chunks;
      notifyOom({ recovered: true, byteLength, chunks: res.chunks, droppedBytes: 0, wasmMemBytes: buf.byteLength, reason: sabReason });
      return;
    }
    droppedSubmits += 1; droppedBytesTotal += res.droppedBytes;
    notifyOom({ recovered: false, byteLength, chunks: res.chunks, droppedBytes: res.droppedBytes, wasmMemBytes: buf.byteLength, reason: sabReason });
    if (throwOnUnrecoverableOom) rethrowArrayBufferOom(res.error || oomErr, 'host_wgpu_submit', submitLength, buf.byteLength);
  }

  function host_httpfs_open(ptr, len) {
    const fsClient = activeHttpfsClient();
    if (!fsClient || typeof fsClient.open !== 'function') {
      return -1;
    }
    const buf = activeBuffer();
    if (!buf) return -1;
    try {
      const bytes = copyMemoryBytes(buf, ptr, len);
      const relPath = utf8Decoder.decode(bytes);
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
      const dstView = new Uint8Array(buf, dstOffset, byteLength);
      const n = fsClient.read(h, offset, dstView, byteLength);
      if (typeof n === 'bigint') {
        return n;
      }
      return Number.isFinite(n) ? BigInt(Math.trunc(n)) : -1n;
    } catch {
      return -1n;
    }
  }

  function host_httpfs_readv(itemsPtr, count) {
    const fsClient = activeHttpfsClient();
    if (!fsClient || typeof fsClient.readv !== 'function') return -1;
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
        items[i] = { handle: view.getInt32(p, true), offset: Number(view.getBigUint64(p + 8, true)), dst: new Uint8Array(buf, dstOffset, len), len, result: -1 };
      }
      fsClient.readv(items);
      for (let i = 0; i < n; i += 1) {
        const r = items[i].result;
        view.setBigInt64(base + i * 40 + 32, Number.isFinite(r) ? BigInt(Math.trunc(r)) : -1n, true);
      }
      return 0;
    } catch { return -1; }
  }

  function host_httpfs_close(handle) {
    const fsClient = activeHttpfsClient();
    if (!fsClient || typeof fsClient.close !== 'function') return;
    try { fsClient.close(Number(handle) | 0); } catch {}
  }

  function host_httpfs_stat(ptr, len) {
    const fsClient = activeHttpfsClient();
    if (!fsClient || typeof fsClient.stat !== 'function') return -38n;
    const buf = activeBuffer();
    if (!buf) return -38n;
    try {
      const relPath = utf8Decoder.decode(copyMemoryBytes(buf, ptr, len));
      const sizeOrErr = fsClient.stat(relPath);
      return typeof sizeOrErr === 'bigint' ? sizeOrErr : (Number.isFinite(sizeOrErr) ? BigInt(Math.trunc(sizeOrErr)) : -2n);
    } catch { return -2n; }
  }

  // Ring header word 8 (wgpu_recovery_gen.js): bumped after each WebGPU device-loss recovery (runtime gpu/device_generation.h).
  const host_wgpu_device_generation = () => { const h = activeGpuRing && (activeGpuRing.headerU32 || activeGpuRing._headerU32); return h && h.length > 8 ? Atomics.load(h, 8) | 0 : 0; };
  const env = { host_log, host_wgpu_submit, host_httpfs_open, host_httpfs_read, host_httpfs_close, host_httpfs_stat, host_httpfs_readv, host_wgpu_device_generation };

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
        report(`userdata save warning (${path}): ${err}`);
        return null;
      });
    },
    delete: (path) => {
      if (!store) return Promise.resolve(null);
      return store.deleteFile(path).catch((err) => {
        report(`userdata delete warning (${path}): ${err}`);
        return null;
      });
    },
  };

  return {
    env, userdata, fallbackChunkPool,
    getMemory() { return getMemory ? getMemory() || currentMemory : currentMemory; },
    setMemory(mem) { currentMemory = mem || null; },
    setHttpfsClient(client) { currentHttpfsClient = client || null; },
    setGpuRing(ringOrSab, lockSab = null) {
      activeGpuRing = normRing(ringOrSab, lockSab);
      activeGpuRingLockI32 = isSharedArrayBuffer(lockSab) && lockSab.byteLength >= 4 ? new Int32Array(lockSab, 0, 1) : null;
      return Boolean(activeGpuRing);
    },
    getGpuRing() { return activeGpuRing; },
    getWgpuSubmitStats() {
      return { oomRecoveries, chunkedSubmits, chunksEmitted, droppedSubmits, droppedBytes: droppedBytesTotal, sabRingSubmits, sabRingChunks, sabRingBytes, sabRingBackpressureWaits, sabRingBackpressureTimeouts, sabRingLongWaits, sabRingShutdownFallbacks, sabRingUnsupportedFallbacks, sabRingTooLargeFallbacks, sabRingDrainPokesSkipped, fallbackPoolHits, hasGpuRing: Boolean(activeGpuRing), oomPressureCooldown };
    },
  };
}


function encodeTestFramePacket(r, g, b, a) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.encodeTestFramePacket(r, g, b, a);
  }
  const buf = new ArrayBuffer(40);
  const view = new DataView(buf);
  view.setUint16(0, 1, true);
  view.setUint16(8, 2, true);
  view.setUint32(12, 16, true);
  view.setFloat32(16, r, true);
  view.setFloat32(20, g, true);
  view.setFloat32(24, b, true);
  view.setFloat32(28, a, true);
  view.setUint16(32, 7, true);
  return buf;
}

function tryOpenBroadcastChannel(BroadcastChannelCtor, channelName) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.tryOpenBroadcastChannel(BroadcastChannelCtor, channelName);
  }
  if (typeof BroadcastChannelCtor !== 'function') return null;
  try {
    return new BroadcastChannelCtor(channelName);
  } catch {
    return null;
  }
}

function closeBroadcastChannel(ch) {
  if (loaderEnvHelpersApi) {
    loaderEnvHelpersApi.closeBroadcastChannel(ch);
    return;
  }
  if (ch && typeof ch.close === 'function') {
    try {
      ch.close();
    } catch {
      // Ignore BroadcastChannel close errors.
    }
  }
}

function resolveMessageChannelCtor(explicitCtor, scope) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.resolveMessageChannelCtor(explicitCtor, scope);
  }
  if (explicitCtor !== undefined) {
    return typeof explicitCtor === 'function' ? explicitCtor : null;
  }
  if (scope && typeof scope.MessageChannel === 'function') return scope.MessageChannel;
  if (typeof self !== 'undefined' && self && typeof self.MessageChannel === 'function') {
    return self.MessageChannel;
  }
  return typeof MessageChannel === 'function' ? MessageChannel : null;
}

function closeMessagePort(port) {
  if (loaderEnvHelpersApi) {
    loaderEnvHelpersApi.closeMessagePort(port);
    return;
  }
  if (!port || typeof port !== 'object') return;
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

function postBroadcastOnce(BroadcastChannelCtor, channelName, payload) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.postBroadcastOnce(BroadcastChannelCtor, channelName, payload);
  }
  const ch = tryOpenBroadcastChannel(BroadcastChannelCtor, channelName);
  if (!ch) return false;
  try {
    if (typeof ch.postMessage !== 'function') return false;
    ch.postMessage(payload);
    return true;
  } catch {
    return false;
  } finally {
    closeBroadcastChannel(ch);
  }
}

function isEmscriptenPthreadWorkerName(name) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.isEmscriptenPthreadWorkerName(name);
  }
  return (
    typeof name === 'string' &&
    (name === EMSCRIPTEN_PTHREAD_WORKER_NAME ||
      name.startsWith(`${EMSCRIPTEN_PTHREAD_WORKER_NAME}-`))
  );
}

function isEmscriptenPthreadWorker(scope) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.isEmscriptenPthreadWorker(scope);
  }
  return Boolean(scope && isEmscriptenPthreadWorkerName(scope.name));
}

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
      const hostFn = hostAbiImportFn(hostEnv, name);
      if (!hostFn) continue;
      let existing;
      try {
        existing = cloned[name];
      } catch {
        existing = undefined;
      }
      if (typeof existing !== 'function' || existing.stub === true) {
        Object.defineProperty(cloned, name, {
          value: hostFn,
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
    const hostFn = hostAbiImportFn(hostEnv, name);
    if (!hostFn) continue;
    try {
      const desc = Reflect.getOwnPropertyDescriptor(baseEnv, name);
      if (desc && 'value' in desc && typeof desc.value === 'function' && desc.value.stub === true) {
        if (desc.writable) {
          baseEnv[name] = hostFn;
        } else if (desc.configurable) {
          Object.defineProperty(baseEnv, name, {
            value: hostFn,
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
      const isTargetHost =
        typeof prop === 'string' &&
        ALL_HOST_ABI_IMPORT_SET.has(prop) &&
        (!requiredHostNames || requiredHostNames.has(prop));
      const hostFn = isTargetHost ? hostAbiImportFn(hostEnv, prop) : null;
      let existing;
      try {
        existing = Reflect.get(target, prop, receiver);
      } catch (err) {
        if (hostFn) return hostFn;
        throw err;
      }
      if (hostFn && (typeof existing !== 'function' || existing.stub === true)) return hostFn;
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
      const hostFn = hostAbiImportFn(hostEnv, name);
      if (hostFn) synthesizedEnv[name] = hostFn;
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

function extractCompactErrorStack(rawStack, maxFrames = 6, maxChars = 600) {
  if (typeof rawStack !== 'string' || rawStack.trim().length === 0) return '';
  const rawLines = rawStack.split(/\r?\n/);
  const frames = [];
  for (let i = 0; i < rawLines.length && frames.length < maxFrames; i += 1) {
    const line = rawLines[i].trim();
    if (!line || (i === 0 && !/^at\s+/i.test(line) && !/@/.test(line) && !/:\d+:\d+/.test(line))) continue;
    frames.push(line.replace(/\s+/g, ' '));
  }
  if (frames.length === 0) return '';
  const joined = frames.join(' <- ');
  return joined.length > maxChars ? `${joined.slice(0, maxChars - 3)}...` : joined;
}
function formatPthreadWorkerErrorEvent(ev, workerName, extra = null) {
  const safeName = typeof workerName === 'string' && workerName.length > 0 ? workerName : EMSCRIPTEN_PTHREAD_WORKER_NAME;
  let message = '', filename = '', lineno = 0, colno = 0, errorName = '', rawStack = '';
  if (ev instanceof Error) {
    errorName = ev.name || 'Error'; message = ev.message || String(ev);
    if (typeof ev.stack === 'string') rawStack = ev.stack;
  } else if (ev && typeof ev === 'object') {
    const inner = ev.error || ev.reason || null;
    if (inner instanceof Error || (inner && typeof inner === 'object' && typeof inner.message === 'string')) {
      errorName = typeof inner.name === 'string' ? inner.name : '';
      message = inner.message || String(inner);
    }
    if (inner && typeof inner.stack === 'string') rawStack = inner.stack;
    else if (typeof ev.stack === 'string') rawStack = ev.stack;
    if (!message && typeof ev.message === 'string') message = ev.message;
    if (typeof ev.filename === 'string') filename = ev.filename;
    if (typeof ev.lineno === 'number' && Number.isFinite(ev.lineno) && ev.lineno > 0) lineno = Math.floor(ev.lineno);
    if (typeof ev.colno === 'number' && Number.isFinite(ev.colno) && ev.colno > 0) colno = Math.floor(ev.colno);
  } else if (ev !== undefined && ev !== null) {
    message = String(ev);
  }
  if (!message) message = 'uncaught pthread worker error';
  const isArrayBufferOom = /array\s*buffer\s*allocation\s*failed/i.test(message);
  const loc = filename ? ` (${extractWasmBasename(filename) || filename}:${lineno}:${colno})` : '';
  const prefix = errorName && !message.startsWith(errorName) ? `${errorName}: ` : '';
  // #2419: a stack overflow keeps up to 200 frames (bounded) so the recursion cycle stays visible.
  const isStackOverflow = errorName === 'RangeError' && /call stack/i.test(message);
  const compactStack = isStackOverflow ? extractCompactErrorStack(rawStack, 200, 32000) : extractCompactErrorStack(rawStack, 6, 600);
  const parts = [];
  let wasmMemoryBytes = null;
  if (extra && typeof extra === 'object') {
    if (Number.isFinite(extra.sharedModuleCount)) parts.push(`sharedModules=${Math.max(0, Math.floor(extra.sharedModuleCount))}`);
    if (Number.isFinite(extra.sharedModuleHits)) parts.push(`sharedHits=${Math.max(0, Math.floor(extra.sharedModuleHits))}`);
    if (Number.isFinite(extra.sharedModuleMisses) && extra.sharedModuleMisses > 0) parts.push(`sharedMisses=${Math.floor(extra.sharedModuleMisses)}`);
    if (Number.isFinite(extra.pthreadActiveCount)) parts.push(`activePthreads=${Math.max(0, Math.floor(extra.pthreadActiveCount))}`);
    if (Number.isFinite(extra.wasmMemoryBytes) && extra.wasmMemoryBytes >= 0) {
      wasmMemoryBytes = Math.floor(extra.wasmMemoryBytes);
      parts.push(`wasmMemMiB=${(wasmMemoryBytes / (1024 * 1024)).toFixed(1)}`);
    }
  }
  const suffix = parts.length > 0 ? ` [${parts.join(', ')}]` : '';
  const stackSuffix = compactStack ? ` | stack: ${compactStack}` : '';
  return {
    workerName: safeName, errorName: errorName || null, message, filename: filename || null,
    lineno, colno, isArrayBufferOom, wasmMemoryBytes, stack: compactStack || null,
    formatted: `pthread worker "${safeName}" error: ${prefix}${message}${loc}${suffix}${stackSuffix}`,
  };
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
        headers: { 'content-type': 'application/wasm', 'content-length': contentLength },
      });
      try { Object.defineProperty(resp, 'url', { value: url, configurable: true }); } catch {}
      resp.arrayBuffer = () => Promise.resolve(makeTaggedCopy().buffer);
      resp.bytes = () => Promise.resolve(makeTaggedCopy());
      resp.clone = () => createSharedWasmStubResponse(url, stubBytes, cachedMod, stubBufferToModule, ResponseCtor);
      return resp;
    } catch {}
  }
  const headerMap = new Map([['content-type', 'application/wasm'], ['content-length', contentLength]]);
  return {
    ok: true, status: 200, statusText: 'OK', url, bodyUsed: false,
    headers: {
      get: (n) => headerMap.get(String(n || '').toLowerCase()) || null,
      has: (n) => headerMap.has(String(n || '').toLowerCase()),
    },
    arrayBuffer() { this.bodyUsed = true; return Promise.resolve(makeTaggedCopy().buffer); },
    bytes() { this.bodyUsed = true; return Promise.resolve(makeTaggedCopy()); },
    clone() { return createSharedWasmStubResponse(url, stubBytes, cachedMod, stubBufferToModule, ResponseCtor); },
    body: { cancel: () => Promise.resolve() },
  };
}

/**
 * Install a lightweight `fetch` + `XMLHttpRequest` + `WebAssembly.{compile,Module,instantiate,
 * compileStreaming,instantiateStreaming}` guard on `globalScope` so precompiled side modules
 * (`guest_part_*.wasm`) never re-fetch or allocate 800+ MiB `ArrayBuffer`s in the coordinator or
 * dynamically spawned Emscripten pthread workers, and non-streaming compiles are captured back
 * into the shared compiled-module cache (#663, #1077, #2419).
 */
function installCoordinatorSharedWasmGuard(globalScope, options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  const resolveSharedModule = typeof safeOpts.resolveSharedModule === 'function' ? safeOpts.resolveSharedModule : null;
  const onModuleCompiled = typeof safeOpts.onModuleCompiled === 'function' ? safeOpts.onModuleCompiled : null;
  const onSharedModuleMiss = typeof safeOpts.onSharedModuleMiss === 'function' ? safeOpts.onSharedModuleMiss : null;
  if (!globalScope || (!resolveSharedModule && !onModuleCompiled)) {
    return function noopRestore() {};
  }

  const fetchScope = safeOpts.fetchScope || globalScope;
  const wasmNs = safeOpts.wasmNs || (globalScope.WebAssembly && typeof globalScope.WebAssembly === 'object' ? globalScope.WebAssembly : null);
  const ResponseCtor = (fetchScope && typeof fetchScope.Response === 'function' ? fetchScope.Response : null) || (typeof Response === 'function' ? Response : null);
  const OriginalFetch = fetchScope && typeof fetchScope.fetch === 'function' ? fetchScope.fetch : null;
  const OriginalXHR = fetchScope && typeof fetchScope.XMLHttpRequest === 'function' ? fetchScope.XMLHttpRequest : null;
  const OriginalModule = wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null;
  const OriginalCompile = wasmNs && typeof wasmNs.compile === 'function' ? wasmNs.compile : null;
  const OriginalInstantiate = wasmNs && typeof wasmNs.instantiate === 'function' ? wasmNs.instantiate : null;
  const OriginalCompileStreaming = wasmNs && typeof wasmNs.compileStreaming === 'function' ? wasmNs.compileStreaming : null;
  const OriginalInstantiateStreaming = wasmNs && typeof wasmNs.instantiateStreaming === 'function' ? wasmNs.instantiateStreaming : null;
  const OriginalInstance = wasmNs && typeof wasmNs.Instance === 'function' ? wasmNs.Instance : null;
  const modCheckNs = { Module: OriginalModule };

  const stubBufferToModule = new WeakMap();
  const stubBytesByModule = new WeakMap();
  const fetchedBufferToUrl = new WeakMap();

  const cancelResponseBodyQuietly = (resp) => {
    try {
      if (resp && resp.body && typeof resp.body.cancel === 'function' && !resp.bodyUsed) {
        const p = resp.body.cancel();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    } catch {}
  };

  const getOrBuildStubBytes = (cachedMod, rawUrl) => {
    let stub = stubBytesByModule.get(cachedMod);
    if (!stub) {
      stub = buildSharedWasmModuleDylinkStub(cachedMod, extractWasmBasename(rawUrl) || rawUrl, modCheckNs);
      stubBytesByModule.set(cachedMod, stub);
    }
    return stub;
  };

  const resolveCachedModuleFromBytes = (source) => {
    if (!source || typeof source !== 'object' || isCompiledWasmModule(source, modCheckNs)) return null;
    const backing = ArrayBuffer.isView(source) ? source.buffer : source;
    if (backing && typeof backing === 'object') {
      const direct = stubBufferToModule.get(backing);
      if (direct && isCompiledWasmModule(direct, modCheckNs)) return direct;
    }
    if (resolveSharedModule) {
      const stubKey = extractSharedWasmStubKey(source);
      if (stubKey) {
        const matched = resolveSharedModule(stubKey);
        if (isCompiledWasmModule(matched, modCheckNs)) return matched;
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
    if (!isCompiledWasmModule(compiledMod, modCheckNs)) return;
    if (streaming && loaderWasmImportsApi && typeof loaderWasmImportsApi.recordStreamingSideModuleCompile === 'function') {
      const base = extractWasmBasename(url);
      if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) loaderWasmImportsApi.recordStreamingSideModuleCompile(1);
    }
    if (url && onModuleCompiled) {
      try { onModuleCompiled(url, compiledMod, { streaming: Boolean(streaming) }); } catch {}
    }
  };

  let WrappedFetch = null;
  if (OriginalFetch && (resolveSharedModule || onModuleCompiled)) {
    WrappedFetch = function wrappedSharedWasmFetch(input, init) {
      const rawUrl = extractFetchRequestMethod(input, init) === 'GET' ? extractFetchRequestUrl(input) : '';
      if (rawUrl && resolveSharedModule) {
        const cachedMod = resolveSharedModule(rawUrl);
        if (isCompiledWasmModule(cachedMod, modCheckNs)) {
          return Promise.resolve(createSharedWasmStubResponse(rawUrl, getOrBuildStubBytes(cachedMod, rawUrl), cachedMod, stubBufferToModule, ResponseCtor));
        }
        if (onSharedModuleMiss && GUEST_SIDE_MODULE_BASENAME_RE.test(extractWasmBasename(rawUrl))) {
          try { onSharedModuleMiss(rawUrl); } catch {}
        }
      }
      const fetchRes = OriginalFetch.apply(this || fetchScope, arguments);
      if (onModuleCompiled && rawUrl && GUEST_SIDE_MODULE_BASENAME_RE.test(extractWasmBasename(rawUrl)) && fetchRes && typeof fetchRes.then === 'function') {
        return fetchRes.then((resp) => {
          if (resp && typeof resp === 'object') {
            if (typeof resp.arrayBuffer === 'function') {
              const origAb = resp.arrayBuffer;
              try {
                resp.arrayBuffer = function trackedAb() {
                  return Promise.resolve(origAb.apply(this, arguments)).then((buf) => {
                    if (buf && typeof buf === 'object') fetchedBufferToUrl.set(buf, rawUrl);
                    return buf;
                  });
                };
              } catch {}
            }
            if (typeof resp.bytes === 'function') {
              const origBytes = resp.bytes;
              try {
                resp.bytes = function trackedBytes() {
                  return Promise.resolve(origBytes.apply(this, arguments)).then((u8) => {
                    if (u8 && u8.buffer && typeof u8.buffer === 'object') fetchedBufferToUrl.set(u8.buffer, rawUrl);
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
    try { fetchScope.fetch = WrappedFetch; } catch { WrappedFetch = null; }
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
            if (isCompiledWasmModule(candidate, modCheckNs)) { hitMod = candidate; return undefined; }
            if (onSharedModuleMiss && GUEST_SIDE_MODULE_BASENAME_RE.test(extractWasmBasename(hitUrl))) {
              try { onSharedModuleMiss(hitUrl); } catch {}
            }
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
              try { if (typeof xhr.onreadystatechange === 'function') xhr.onreadystatechange(); } catch {}
              try { if (typeof xhr.onload === 'function') xhr.onload(); } catch {}
            };
            if (hitAsync) Promise.resolve().then(fire); else fire();
            return undefined;
          }
          return origSend.apply(xhr, arguments);
        };
      }
      return xhr;
    };
    try { fetchScope.XMLHttpRequest = WrappedXHR; } catch { WrappedXHR = null; }
  }

  let WrappedModule = null;
  if (OriginalModule && (resolveSharedModule || onModuleCompiled)) {
    WrappedModule = new Proxy(OriginalModule, {
      construct(target, args, newTarget) {
        let fetchedUrl = '';
        if (args.length >= 1) {
          const cachedMod = resolveCachedModuleFromBytes(args[0]);
          if (cachedMod) return cachedMod;
          fetchedUrl = takeFetchedUrlForBytes(args[0]);
        }
        const compiledMod = Reflect.construct(target, args, newTarget === WrappedModule ? target : newTarget);
        if (fetchedUrl) notifyCompiledFromUrl(fetchedUrl, compiledMod, false);
        return compiledMod;
      },
    });
    try { wasmNs.Module = WrappedModule; } catch { WrappedModule = null; }
  }

  let WrappedCompile = null;
  if (OriginalCompile && (resolveSharedModule || onModuleCompiled)) {
    WrappedCompile = function wrappedSharedWasmCompile(bytes) {
      const cachedMod = resolveCachedModuleFromBytes(bytes);
      if (cachedMod) { bytes = null; return Promise.resolve(cachedMod); }
      const fetchedUrl = takeFetchedUrlForBytes(bytes);
      const p = OriginalCompile.apply(wasmNs, arguments);
      bytes = null;
      return fetchedUrl && p && typeof p.then === 'function'
        ? p.then((m) => { notifyCompiledFromUrl(fetchedUrl, m, false); return m; })
        : p;
    };
    try { wasmNs.compile = WrappedCompile; } catch { WrappedCompile = null; }
  }

  let WrappedInstantiate = null;
  if (OriginalInstantiate && (resolveSharedModule || onModuleCompiled) && safeOpts.wrapInstantiate !== false) {
    WrappedInstantiate = function wrappedSharedWasmInstantiate(moduleOrBytes, imports) {
      const cachedMod = resolveCachedModuleFromBytes(moduleOrBytes);
      if (cachedMod) {
        moduleOrBytes = null;
        const instP = arguments.length >= 2 ? OriginalInstantiate.call(wasmNs, cachedMod, imports) : OriginalInstantiate.call(wasmNs, cachedMod);
        return Promise.resolve(instP).then((instance) => ({ instance, module: cachedMod }));
      }
      const fetchedUrl = takeFetchedUrlForBytes(moduleOrBytes);
      const p = OriginalInstantiate.apply(wasmNs, arguments);
      moduleOrBytes = null;
      return fetchedUrl && p && typeof p.then === 'function'
        ? p.then((inst) => { if (inst && inst.module) notifyCompiledFromUrl(fetchedUrl, inst.module, false); return inst; })
        : p;
    };
    try { wasmNs.instantiate = WrappedInstantiate; } catch { WrappedInstantiate = null; }
  }

  let WrappedCompileStreaming = null;
  if (OriginalCompileStreaming && (resolveSharedModule || onModuleCompiled)) {
    WrappedCompileStreaming = function wrappedSharedWasmCompileStreaming(source) {
      return Promise.resolve(source).then((resp) => {
        const respUrl = resp && typeof resp.url === 'string' ? resp.url : '';
        if (respUrl && resolveSharedModule) {
          const cachedMod = resolveSharedModule(respUrl);
          if (isCompiledWasmModule(cachedMod, modCheckNs)) {
            cancelResponseBodyQuietly(resp);
            resp = null;
            return cachedMod;
          }
        }
        const streamPromise = OriginalCompileStreaming.call(wasmNs, Promise.resolve(resp));
        resp = null;
        return streamPromise.then((compiledMod) => {
          notifyCompiledFromUrl(respUrl, compiledMod, true);
          return compiledMod;
        });
      });
    };
    try { wasmNs.compileStreaming = WrappedCompileStreaming; } catch { WrappedCompileStreaming = null; }
  }

  let WrappedInstantiateStreaming = null;
  if (OriginalInstantiateStreaming && (resolveSharedModule || onModuleCompiled) && safeOpts.wrapInstantiateStreaming !== false) {
    WrappedInstantiateStreaming = function wrappedSharedWasmInstantiateStreaming(source, imports) {
      return Promise.resolve(source).then((resp) => {
        const respUrl = resp && typeof resp.url === 'string' ? resp.url : '';
        if (respUrl && resolveSharedModule) {
          const cachedMod = resolveSharedModule(respUrl);
          if (isCompiledWasmModule(cachedMod, modCheckNs)) {
            cancelResponseBodyQuietly(resp);
            resp = null;
            if (OriginalInstantiate) {
              return OriginalInstantiate.call(wasmNs, cachedMod, imports).then((instance) => ({ instance, module: cachedMod }));
            }
            if (OriginalInstance) return { instance: new OriginalInstance(cachedMod, imports), module: cachedMod };
          }
        }
        const instStreamPromise = OriginalInstantiateStreaming.call(wasmNs, Promise.resolve(resp), imports);
        resp = null;
        return instStreamPromise.then((instantiated) => {
          if (instantiated && instantiated.module) notifyCompiledFromUrl(respUrl, instantiated.module, true);
          return instantiated;
        });
      });
    };
    try { wasmNs.instantiateStreaming = WrappedInstantiateStreaming; } catch { WrappedInstantiateStreaming = null; }
  }

  let restored = false;
  const restore = function restoreSharedWasmModuleShim() {
    if (restored) return;
    restored = true;
    if (WrappedFetch && fetchScope && fetchScope.fetch === WrappedFetch) { try { fetchScope.fetch = OriginalFetch; } catch {} }
    if (WrappedXHR && fetchScope && fetchScope.XMLHttpRequest === WrappedXHR) { try { fetchScope.XMLHttpRequest = OriginalXHR; } catch {} }
    if (wasmNs) {
      if (WrappedModule && wasmNs.Module === WrappedModule) wasmNs.Module = OriginalModule;
      if (WrappedCompile && wasmNs.compile === WrappedCompile) wasmNs.compile = OriginalCompile;
      if (WrappedInstantiate && wasmNs.instantiate === WrappedInstantiate) wasmNs.instantiate = OriginalInstantiate;
      if (WrappedCompileStreaming && wasmNs.compileStreaming === WrappedCompileStreaming) wasmNs.compileStreaming = OriginalCompileStreaming;
      if (WrappedInstantiateStreaming && wasmNs.instantiateStreaming === WrappedInstantiateStreaming) wasmNs.instantiateStreaming = OriginalInstantiateStreaming;
    }
  };
  restore.resolveCachedModuleFromBytes = resolveCachedModuleFromBytes;
  return restore;
}

function installSharedWasmModuleShim(globalScope, options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.installSharedWasmModuleShim(globalScope, options);
  }
  return installCoordinatorSharedWasmGuard(globalScope, options);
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
  if (!globalScope || !globalScope.WebAssembly || typeof globalScope.WebAssembly.Instance !== 'function') {
    return function noopRestore() {};
  }
  const wasmNs = globalScope.WebAssembly;
  const OriginalInstance = wasmNs.Instance;
  const OriginalInstantiate = typeof wasmNs.instantiate === 'function' ? wasmNs.instantiate : null;
  const OriginalInstantiateStreaming = typeof wasmNs.instantiateStreaming === 'function' ? wasmNs.instantiateStreaming : null;
  const resolveSharedModule = shimOptions && typeof shimOptions.resolveSharedModule === 'function' ? shimOptions.resolveSharedModule : null;
  const onSharedModuleInstantiated = shimOptions && typeof shimOptions.onSharedModuleInstantiated === 'function' ? shimOptions.onSharedModuleInstantiated : null;
  const onSharedModuleMiss = shimOptions && typeof shimOptions.onSharedModuleMiss === 'function' ? shimOptions.onSharedModuleMiss : null;
  const fetchScope = shimOptions && shimOptions.fetchScope ? shimOptions.fetchScope : globalScope;
  const hostEnv = hostImports && typeof hostImports === 'object' ? (hostImports.env && typeof hostImports.env === 'object' ? hostImports.env : hostImports) : null;

  const restoreSharedShim = resolveSharedModule
    ? installCoordinatorSharedWasmGuard(globalScope, { fetchScope, wasmNs, resolveSharedModule, onSharedModuleMiss, wrapInstantiate: false, wrapInstantiateStreaming: false })
    : null;
  const resolveCachedModuleFromBytes = restoreSharedShim && typeof restoreSharedShim.resolveCachedModuleFromBytes === 'function' ? restoreSharedShim.resolveCachedModuleFromBytes : () => null;
  const cancelResponseBodyQuietly = (resp) => {
    try { if (resp && resp.body && typeof resp.body.cancel === 'function' && !resp.bodyUsed) { const p = resp.body.cancel(); if (p && typeof p.catch === 'function') p.catch(() => {}); } } catch {}
  };
  const bindExportedMemoryIfNeeded = (rawImports, instance) => {
    if ((!rawImports || !extractMemoryFromImports(rawImports)) && instance && instance.exports && instance.exports.memory && hostImports && typeof hostImports.setMemory === 'function') {
      hostImports.setMemory(instance.exports.memory);
    }
  };
  const WrappedInstance = new Proxy(OriginalInstance, {
    construct(target, args, newTarget) {
      const nextArgs = Array.prototype.slice.call(args);
      const rawImports = nextArgs.length >= 2 ? nextArgs[1] : undefined;
      if (onSharedModuleInstantiated && nextArgs.length >= 1 && isCompiledWasmModule(nextArgs[0], wasmNs)) {
        try { onSharedModuleInstantiated(nextArgs[0]); } catch {}
      }
      if (rawImports && typeof rawImports === 'object') {
        nextArgs[1] = patchPthreadWasmImports(nextArgs[0], rawImports, wasmNs, hostImports, hostEnv);
      }
      const instance = Reflect.construct(target, nextArgs, newTarget === WrappedInstance ? target : newTarget);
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
        const patchedImports = imports && typeof imports === 'object' ? patchPthreadWasmImports(cachedMod, imports, wasmNs, hostImports, hostEnv) : imports;
        const res = arguments.length >= 2 ? OriginalInstantiate.call(wasmNs, cachedMod, patchedImports) : OriginalInstantiate.call(wasmNs, cachedMod);
        return Promise.resolve(res).then((instance) => { bindExportedMemoryIfNeeded(imports, instance); return { instance, module: cachedMod }; });
      }
      if (onSharedModuleInstantiated && isCompiledWasmModule(moduleOrBytes, wasmNs)) {
        try { onSharedModuleInstantiated(moduleOrBytes); } catch {}
      }
      const patchedImports = imports && typeof imports === 'object' ? patchPthreadWasmImports(moduleOrBytes, imports, wasmNs, hostImports, hostEnv) : imports;
      const res = arguments.length >= 2 ? OriginalInstantiate.call(wasmNs, moduleOrBytes, patchedImports) : OriginalInstantiate.call(wasmNs, moduleOrBytes);
      if (res && typeof res.then === 'function') {
        return res.then((instantiated) => { bindExportedMemoryIfNeeded(imports, instantiated && instantiated.instance ? instantiated.instance : instantiated); return instantiated; });
      }
      return res;
    };
    wasmNs.instantiate = WrappedInstantiate;
  }

  let WrappedInstantiateStreaming = null;
  if (OriginalInstantiateStreaming && resolveSharedModule) {
    WrappedInstantiateStreaming = function wrappedWasmInstantiateStreaming(source, imports) {
      return Promise.resolve(source).then((resp) => {
        const respUrl = resp && typeof resp.url === 'string' ? resp.url : '';
        if (respUrl) {
          const cachedMod = resolveSharedModule(respUrl);
          if (isCompiledWasmModule(cachedMod, wasmNs)) {
            cancelResponseBodyQuietly(resp);
            const patchedImports = imports && typeof imports === 'object' ? patchPthreadWasmImports(cachedMod, imports, wasmNs, hostImports, hostEnv) : imports;
            if (OriginalInstantiate) {
              return OriginalInstantiate.call(wasmNs, cachedMod, patchedImports).then((instance) => { bindExportedMemoryIfNeeded(imports, instance); return { instance, module: cachedMod }; });
            }
            const instance = new OriginalInstance(cachedMod, patchedImports);
            bindExportedMemoryIfNeeded(imports, instance);
            return { instance, module: cachedMod };
          }
        }
        const patchedImports = imports && typeof imports === 'object' ? patchPthreadWasmImports(null, imports, wasmNs, hostImports, hostEnv) : imports;
        return OriginalInstantiateStreaming.call(wasmNs, Promise.resolve(resp), patchedImports).then((instantiated) => {
          bindExportedMemoryIfNeeded(imports, instantiated && instantiated.instance ? instantiated.instance : instantiated);
          return instantiated;
        });
      });
    };
    wasmNs.instantiateStreaming = WrappedInstantiateStreaming;
  }

  let restored = false;
  return function restorePthreadHostImportShim() {
    if (restored) return;
    restored = true;
    if (wasmNs.Instance === WrappedInstance) wasmNs.Instance = OriginalInstance;
    if (OriginalInstantiate && wasmNs.instantiate === WrappedInstantiate) wasmNs.instantiate = OriginalInstantiate;
    if (OriginalInstantiateStreaming && wasmNs.instantiateStreaming === WrappedInstantiateStreaming) wasmNs.instantiateStreaming = OriginalInstantiateStreaming;
    if (restoreSharedShim) restoreSharedShim();
  };
}

function sameHttpfsSabArray(a, b) {
  if (a === b) return true;
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) { if (a[i] !== b[i]) return false; }
  return true;
}
function normalizeHttpfsPreferredLane(raw, count, fallbackSab, sabs) {
  if (count <= 1) return 0;
  if (typeof raw === 'number' && Number.isFinite(raw)) { const n = Math.floor(raw); return ((n % count) + count) % count; }
  const found = fallbackSab && Array.isArray(sabs) ? sabs.indexOf(fallbackSab) : -1;
  return found >= 0 ? found : 0;
}
function createHttpfsClientForMailbox(mailboxApi, primarySab, poolSabs, preferredLane) {
  const hasPool = Boolean(mailboxApi && typeof mailboxApi.HttpfsMailboxSyncPoolClient === 'function');
  const hasClient = Boolean(mailboxApi && typeof mailboxApi.HttpfsMailboxClient === 'function');
  if (Array.isArray(poolSabs) && poolSabs.length > 1) {
    if (hasPool) return { client: new mailboxApi.HttpfsMailboxSyncPoolClient(poolSabs, { preferredLane }), poolSabs, preferredLane };
    if (hasClient && mailboxApi.HttpfsMailboxClient.supportsLanePool === true) return { client: new mailboxApi.HttpfsMailboxClient(poolSabs, { preferredLane }), poolSabs, preferredLane };
    if (hasClient) return { client: new mailboxApi.HttpfsMailboxClient(primarySab || poolSabs[preferredLane] || poolSabs[0]), poolSabs: null, preferredLane: 0 };
  } else if (primarySab) {
    if (hasClient) return { client: new mailboxApi.HttpfsMailboxClient(primarySab), poolSabs: null, preferredLane: 0 };
    if (hasPool) return { client: new mailboxApi.HttpfsMailboxSyncPoolClient([primarySab], { preferredLane: 0 }), poolSabs: null, preferredLane: 0 };
  }
  return { client: null, poolSabs: null, preferredLane: 0 };
}
function safeDestroyHttpfsClient(client) {
  if (client && typeof client.destroy === 'function') { try { client.destroy(); } catch {} }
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
  const scope = options.scope || (typeof self !== 'undefined' ? self : typeof globalThis !== 'undefined' ? globalThis : null);
  const importScriptsFn = typeof options.importScriptsFn === 'function' ? options.importScriptsFn : typeof importScripts === 'function' ? importScripts : null;
  const runtimeScriptUrl = typeof options.runtimeScriptUrl === 'string' && options.runtimeScriptUrl.trim().length > 0 ? options.runtimeScriptUrl.trim() : DEFAULT_RUNTIME_SCRIPT_RELATIVE;
  const scopeLocationHref = typeof options.locationHref === 'string' && options.locationHref.trim().length > 0 ? options.locationHref.trim() : (scope && scope.location && typeof scope.location.href === 'string' ? scope.location.href : '');
  const resolvedRuntimeScriptUrl = resolveRuntimeScriptUrl(runtimeScriptUrl === DEFAULT_RUNTIME_SCRIPT_RELATIVE ? undefined : runtimeScriptUrl, scopeLocationHref);
  const BroadcastChannelCtor = options.BroadcastChannelCtor !== undefined ? options.BroadcastChannelCtor : (scope && typeof scope.BroadcastChannel === 'function' ? scope.BroadcastChannel : typeof BroadcastChannel === 'function' ? BroadcastChannel : null);
  const mailboxApi = options.httpfsMailboxApi !== undefined ? options.httpfsMailboxApi : ((scope && scope.PlayGta6HttpfsMailbox) || (typeof globalThis !== 'undefined' && globalThis.PlayGta6HttpfsMailbox) || null);
  let txPort = null, txPortClosed = false, txPortRecycleArmed = false;
  const cmdBufferPool = createWarmCmdBufferPool();
  const onTxPortMessage = (ev) => {
    const msg = ev && ev.data !== undefined ? ev.data : ev;
    if (msg && typeof msg === 'object' && msg.type === PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER && msg.cmdBuffer) cmdBufferPool.recycle(msg.cmdBuffer);
  };
  const armTxPortRecycle = (port) => {
    if (!port || txPortRecycleArmed) return;
    txPortRecycleArmed = true;
    try { port.onmessage = onTxPortMessage; } catch {}
    if (typeof port.unref === 'function') { try { port.unref(); } catch {} }
  };
  const closeTxPort = () => {
    const port = txPort; txPort = null; txPortClosed = true;
    if (port && txPortRecycleArmed) { try { port.onmessage = null; } catch {} }
    txPortRecycleArmed = false; closeMessagePort(port);
  };
  const attachTxPort = (port) => {
    if (!port || typeof port.postMessage !== 'function') return false;
    if (txPort === port) { txPortClosed = false; return true; }
    if (txPort && txPort !== port) { if (txPortRecycleArmed) { try { txPort.onmessage = null; } catch {} } closeMessagePort(txPort); }
    txPort = port; txPortClosed = false; txPortRecycleArmed = false; return true;
  };
  if (options.txPort) attachTxPort(options.txPort);
  let lastPthreadFaultRecord = null;
  const pthreadConsoleObj = (options.console && typeof options.console.error === 'function') ? options.console : (scope && scope.console && typeof scope.console.error === 'function') ? scope.console : (typeof console !== 'undefined' ? console : null);
  const pthreadWorkerName = scope && typeof scope.name === 'string' && scope.name.length > 0 ? scope.name : EMSCRIPTEN_PTHREAD_WORKER_NAME;
  const pthreadReport = (label) => {
    const payload = { label };
    if (isFaultRecordLine(label)) {
      const faultRecord = parseFaultRecordLine(label);
      if (faultRecord) { lastPthreadFaultRecord = faultRecord; if (scope && typeof scope === 'object') { try { scope.__playgta6LastFaultRecord = cloneFaultRecord(faultRecord); } catch {} } }
      emitFaultRecordConsoleError(label, pthreadConsoleObj);
      const broadcastSent = postBroadcastOnce(BroadcastChannelCtor, PROGRESS_CHANNEL_NAME, payload);
      let txSent = false;
      if (txPort && !txPortClosed) {
        try { txPort.postMessage({ type: PTHREAD_TX_MSG_FAULT_RECORD, faultRecord: faultRecord ? cloneFaultRecord(faultRecord) : null, label, rawLine: label, workerName: pthreadWorkerName, broadcastSent, consoleEmitted: true }); txSent = true; } catch { closeTxPort(); }
      }
      return broadcastSent || txSent;
    }
    if (txPort && !txPortClosed) { try { txPort.postMessage({ type: PTHREAD_TX_MSG_PROGRESS, payload }); return true; } catch { closeTxPort(); } }
    return postBroadcastOnce(BroadcastChannelCtor, PROGRESS_CHANNEL_NAME, payload);
  };
  const pthreadLocateFile = createRuntimeLocateFile(resolvedRuntimeScriptUrl, options.locateFileBase, { reportFn: pthreadReport, sideModuleNames: sanitizeSideModuleUrls(options.sideModuleUrls) });
  let installedScopeModule = false, installedLocateFileOnModule = false, installedMainScriptOnModule = false;
  if (scope && typeof scope === 'object') {
    if (!scope.Module || typeof scope.Module !== 'object') { scope.Module = { locateFile: pthreadLocateFile, mainScriptUrlOrBlob: resolvedRuntimeScriptUrl }; installedScopeModule = true; }
    else {
      if (typeof scope.Module.locateFile !== 'function') { scope.Module.locateFile = pthreadLocateFile; installedLocateFileOnModule = true; }
      if (!scope.Module.mainScriptUrlOrBlob) { scope.Module.mainScriptUrlOrBlob = resolvedRuntimeScriptUrl; installedMainScriptOnModule = true; }
    }
  }
  let pthreadHttpfsClient = null, attachedHttpfsSab = null, attachedHttpfsSabs = null, attachedHttpfsPreferredLane = 0, httpfsChannel = null;

  const pthreadSharedModulesByName = new Map();
  const pthreadSharedModulesList = [];
  const pthreadSharedModulesSet = new Set();
  let pthreadSharedModuleHits = 0;
  let pthreadSharedModuleDirectHits = 0;
  let pthreadSharedModuleMisses = 0;

  const normalizeSharedModuleName = (rawName) => {
    if (typeof rawName !== 'string' || rawName.length === 0) return '';
    return (extractWasmBasename(rawName) || rawName.trim()).toLowerCase();
  };
  const unwrapCompiledMod = (raw, wasmNs) =>
    isCompiledWasmModule(raw, wasmNs) ? raw : raw && typeof raw === 'object' && isCompiledWasmModule(raw.module, wasmNs) ? raw.module : null;

  const registerPthreadSharedModules = (modules, names) => {
    const targetWasmNs = (scope && scope.WebAssembly) || (typeof globalThis !== 'undefined' && globalThis.WebAssembly) || null;
    const addMod = (mod, name) => {
      if (!mod) return;
      const norm = normalizeSharedModuleName(name);
      if (norm) pthreadSharedModulesByName.set(norm, mod);
      if (!pthreadSharedModulesSet.has(mod)) {
        pthreadSharedModulesSet.add(mod);
        pthreadSharedModulesList.push(mod);
      }
    };
    if (modules && typeof modules === 'object' && !Array.isArray(modules)) {
      if (modules instanceof Map) {
        modules.forEach((raw, key) => addMod(unwrapCompiledMod(raw, targetWasmNs), String(key)));
      } else {
        const keys = Object.keys(modules);
        for (let i = 0; i < keys.length; i += 1) addMod(unwrapCompiledMod(modules[keys[i]], targetWasmNs), keys[i]);
      }
    } else if (Array.isArray(modules)) {
      stripWireBytesFromSharedModules(modules, { wasmApi: targetWasmNs, recordTelemetry: false });
      for (let i = 0; i < modules.length; i += 1) {
        const raw = modules[i];
        const rawName = Array.isArray(names) && typeof names[i] === 'string' ? names[i] : raw && typeof raw === 'object' && typeof raw.name === 'string' ? raw.name : '';
        addMod(unwrapCompiledMod(raw, targetWasmNs), rawName);
      }
    }
    if (scope && scope.Module && typeof scope.Module === 'object' && pthreadSharedModulesList.length > 0) {
      const curShared = scope.Module.sharedModules;
      const curIsDict = Boolean(curShared && typeof curShared === 'object' && !Array.isArray(curShared));
      const incomingIsDict = Boolean(modules && typeof modules === 'object' && !Array.isArray(modules) && !(modules instanceof Map));
      if (curIsDict || incomingIsDict) {
        const targetDict = curIsDict ? curShared : (scope.Module.sharedModules = {});
        pthreadSharedModulesByName.forEach((m, k) => { if (!targetDict[k]) targetDict[k] = m; });
      } else if (!Array.isArray(curShared) || curShared.length < pthreadSharedModulesList.length) {
        scope.Module.sharedModules = pthreadSharedModulesList.slice();
      }
    }
  };

  if (options.sharedModulesByName) registerPthreadSharedModules(options.sharedModulesByName);
  if (Array.isArray(options.sharedModules)) registerPthreadSharedModules(options.sharedModules, options.sharedModuleNames);

  const closeHttpfsChannel = () => {
    const ch = httpfsChannel;
    httpfsChannel = null;
    if (!ch) return;
    try { ch.onmessage = null; } catch {}
    closeBroadcastChannel(ch);
  };

  const notifyPthreadGpuRingDrain = (info) => {
    if (!txPort || txPortClosed) return;
    try { txPort.postMessage(info && info.hasPresent === true ? { type: PTHREAD_TX_MSG_WGPU_RING_DRAIN, hasPresent: true } : { type: PTHREAD_TX_MSG_WGPU_RING_DRAIN }); } catch { closeTxPort(); }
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
    maxSingleSubmitBytes: Number.isInteger(options.maxSingleSubmitBytes) && options.maxSingleSubmitBytes >= 0 ? options.maxSingleSubmitBytes : WGPU_CMD_PROACTIVE_SPLIT_BYTES,
    onWgpuSubmitOom: (d) => { if (d && !d.recovered) pthreadReport(`[wgpu-submit-oom] dropped bytes=${d.byteLength} chunks=${d.chunks} droppedBytes=${d.droppedBytes} wasmMemBytes=${d.wasmMemBytes}${d.reason ? ` reason=${d.reason}` : ''}`); },
    wgpuSubmit: (bytes, meta) => {
      const hasRecyclableMeta = Boolean(meta && meta.recycleBuffer === true && isTransferableArrayBuffer(meta.cmdBuffer) && typeof meta.byteLength === 'number' && cmdBufferPool.isEligibleSize(meta.cmdBuffer.byteLength));
      const cmdBuffer = hasRecyclableMeta ? meta.cmdBuffer : toTransferableArrayBuffer(bytes);
      if (!cmdBuffer) return;
      if (txPort && !txPortClosed) {
        if (hasRecyclableMeta) armTxPortRecycle(txPort);
        const msg = hasRecyclableMeta
          ? { type: PTHREAD_TX_MSG_WGPU_SUBMIT, cmdBuffer, byteLength: meta.byteLength, recycleBuffer: true }
          : { type: PTHREAD_TX_MSG_WGPU_SUBMIT, cmdBuffer };
        try { txPort.postMessage(msg, [cmdBuffer]); return; } catch { closeTxPort(); }
      }
      if (typeof BroadcastChannelCtor !== 'function') return;
      const bcMsg = hasRecyclableMeta
        ? { type: PTHREAD_TX_MSG_WGPU_SUBMIT, cmdBuffer, byteLength: meta.byteLength }
        : { type: PTHREAD_TX_MSG_WGPU_SUBMIT, cmdBuffer };
      postBroadcastOnce(BroadcastChannelCtor, PTHREAD_WGPU_CHANNEL_NAME, bcMsg);
    },
    getHttpfsClient: () => pthreadHttpfsClient,
  });

  const attachHttpfsSab = (sabOrSabs, laneOpt) => {
    if (!sabOrSabs || !mailboxApi) return false;
    let poolSabs = null, primarySab = null;
    let preferredLane = typeof laneOpt === 'number' ? laneOpt : laneOpt && typeof laneOpt === 'object' ? laneOpt.preferredLane : undefined;
    const hintSab = laneOpt && typeof laneOpt === 'object' && laneOpt.preferredSab ? laneOpt.preferredSab : null;
    if (Array.isArray(sabOrSabs)) {
      const valid = sabOrSabs.filter(Boolean);
      if (valid.length === 0) return false;
      if (valid.length > 1) {
        poolSabs = valid;
        preferredLane = normalizeHttpfsPreferredLane(preferredLane, valid.length, hintSab, valid);
        primarySab = valid[preferredLane];
      } else { primarySab = valid[0]; preferredLane = 0; }
    } else { primarySab = sabOrSabs; preferredLane = 0; }
    if (pthreadHttpfsClient) {
      const samePool = poolSabs && attachedHttpfsSabs && sameHttpfsSabArray(attachedHttpfsSabs, poolSabs) && attachedHttpfsPreferredLane === preferredLane;
      if (samePool || (!poolSabs && (attachedHttpfsSabs || attachedHttpfsSab === primarySab))) { closeHttpfsChannel(); return true; }
    }
    try {
      const created = createHttpfsClientForMailbox(mailboxApi, primarySab, poolSabs, preferredLane);
      if (!created.client) return false;
      safeDestroyHttpfsClient(pthreadHttpfsClient);
      pthreadHttpfsClient = created.client;
      attachedHttpfsSab = primarySab;
      attachedHttpfsSabs = created.poolSabs;
      attachedHttpfsPreferredLane = created.preferredLane;
      hostImports.setHttpfsClient(pthreadHttpfsClient);
      closeHttpfsChannel();
      return true;
    } catch { return false; }
  };
  if (Array.isArray(options.httpfsMailboxSabs) && options.httpfsMailboxSabs.length > 0) {
    attachHttpfsSab(options.httpfsMailboxSabs, {
      preferredLane: options.httpfsPreferredLane !== undefined ? options.httpfsPreferredLane : options.httpfsMailboxLane,
      preferredSab: options.httpfsMailboxSab || null,
    });
  } else if (options.httpfsMailboxSab) attachHttpfsSab(options.httpfsMailboxSab);

  const onPthreadBootstrapMessage = (ev) => {
    const msg = ev && ev.data;
    if (!msg || typeof msg !== 'object') return;
    let handled = false;
    const incomingHttpfsSabs = Array.isArray(msg.__playgta6_httpfs_sabs) && msg.__playgta6_httpfs_sabs.length > 0 ? msg.__playgta6_httpfs_sabs : null;
    const incomingHttpfsSab = msg.__playgta6_httpfs_lane_sab || msg.__playgta6_httpfs_sab;
    if (incomingHttpfsSabs) {
      attachHttpfsSab(incomingHttpfsSabs, { preferredLane: msg.__playgta6_httpfs_lane, preferredSab: incomingHttpfsSab || null });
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
      hostImports.setGpuRing(msg.__playgta6_gpu_ring_sab, msg.__playgta6_gpu_ring_lock_sab || null);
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
    // Passively observe sharedModules / sharedModulesByName WITHOUT stopping propagation.
    if (msg.sharedModules || msg.sharedModulesByName) {
      let inferredNames = msg.__playgta6_shared_module_names;
      if ((!Array.isArray(inferredNames) || inferredNames.length === 0) && Array.isArray(msg.sharedModules)) {
        const dynLibs = Array.isArray(msg.dynamicLibraries)
          ? msg.dynamicLibraries
          : scope && scope.Module && Array.isArray(scope.Module.dynamicLibraries)
            ? scope.Module.dynamicLibraries
            : null;
        if (dynLibs && dynLibs.length === msg.sharedModules.length) inferredNames = dynLibs;
      }
      if (msg.sharedModules) registerPthreadSharedModules(msg.sharedModules, inferredNames);
      if (msg.sharedModulesByName) registerPthreadSharedModules(msg.sharedModulesByName);
    }
    if (handled && typeof ev.stopImmediatePropagation === 'function') ev.stopImmediatePropagation();
  };

  let installedBootstrapMessageListener = false;
  if (scope && typeof scope.addEventListener === 'function') {
    scope.addEventListener('message', onPthreadBootstrapMessage);
    installedBootstrapMessageListener = true;
  }

  const onPthreadUnhandledRejection = (ev) => {
    const info = formatPthreadWorkerErrorEvent(ev && ev.reason !== undefined ? ev.reason : ev, pthreadWorkerName, {
      sharedModuleCount: pthreadSharedModulesByName.size,
      sharedModuleHits: pthreadSharedModuleHits,
      sharedModuleMisses: pthreadSharedModuleMisses,
      wasmMemoryBytes: readLiveWasmMemoryBytes(scope, hostImports),
    });
    const line = `[pthread-unhandledrejection] ${info.formatted}`;
    emitFaultRecordConsoleError(line, pthreadConsoleObj);
    pthreadReport(line);
  };
  let installedUnhandledRejectionListener = false;
  if (scope && typeof scope.addEventListener === 'function') {
    try { scope.addEventListener('unhandledrejection', onPthreadUnhandledRejection); installedUnhandledRejectionListener = true; } catch {}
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

  const wasmTargetScope = (scope && scope.WebAssembly) ? scope : (typeof globalThis !== 'undefined' && globalThis.WebAssembly) ? globalThis : scope;
  const resolvePthreadSharedModule = (urlOrName) => {
    const key = normalizeSharedModuleName(urlOrName);
    if (!key) return null;
    const hit = pthreadSharedModulesByName.get(key) || null;
    if (hit) pthreadSharedModuleHits += 1;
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
    onSharedModuleMiss: () => { pthreadSharedModuleMisses += 1; },
  });

  if (importScriptsFn) importScriptsFn(runtimeScriptUrl);

  return {
    hostImports, locateFile: pthreadLocateFile, runtimeScriptUrl: resolvedRuntimeScriptUrl, restoreWasmInstance, attachHttpfsSab,
    hasHttpfsSab: () => Boolean(pthreadHttpfsClient),
    getHttpfsSab: () => attachedHttpfsSab,
    getHttpfsSabs: () => (attachedHttpfsSabs ? attachedHttpfsSabs.slice() : attachedHttpfsSab ? [attachedHttpfsSab] : []),
    getHttpfsClient: () => pthreadHttpfsClient,
    attachTxPort, hasTxPort: () => Boolean(txPort && !txPortClosed),
    attachGpuRing: (r, l) => hostImports.setGpuRing(r, l), hasGpuRing: () => Boolean(hostImports.getGpuRing()),
    getLastFaultRecord: () => (lastPthreadFaultRecord ? cloneFaultRecord(lastPthreadFaultRecord) : null),
    getSharedModules: () => pthreadSharedModulesList.slice(),
    getSharedModuleByName: (name) => pthreadSharedModulesByName.get(normalizeSharedModuleName(name)) || null,
    getSharedModuleHits: () => pthreadSharedModuleHits,
    getSharedModuleDirectHits: () => pthreadSharedModuleDirectHits,
    getSharedModuleMisses: () => pthreadSharedModuleMisses,
    getWgpuSubmitStats: () => hostImports.getWgpuSubmitStats(),
    cmdBufferPool, fallbackChunkPool: hostImports.fallbackChunkPool,
    channels: { progress: null, wgpu: null, get httpfs() { return httpfsChannel; }, get txPort() { return txPort; } },
    cleanup() {
      restoreWasmInstance(); closeTxPort(); cmdBufferPool.clear();
      if (hostImports && hostImports.fallbackChunkPool) hostImports.fallbackChunkPool.clear();
      if (hostImports && typeof hostImports.setGpuRing === 'function') hostImports.setGpuRing(null);
      pthreadSharedModulesByName.clear(); pthreadSharedModulesSet.clear(); pthreadSharedModulesList.length = 0;
      safeDestroyHttpfsClient(pthreadHttpfsClient);
      attachedHttpfsSab = null; attachedHttpfsSabs = null; attachedHttpfsPreferredLane = 0; pthreadHttpfsClient = null;
      if (hostImports && typeof hostImports.setHttpfsClient === 'function') hostImports.setHttpfsClient(null);
      if (installedBootstrapMessageListener && scope && typeof scope.removeEventListener === 'function') {
        try { scope.removeEventListener('message', onPthreadBootstrapMessage); } catch {}
        installedBootstrapMessageListener = false;
      }
      if (installedUnhandledRejectionListener && scope && typeof scope.removeEventListener === 'function') {
        try { scope.removeEventListener('unhandledrejection', onPthreadUnhandledRejection); } catch {}
        installedUnhandledRejectionListener = false;
      }
      if (scope && typeof scope === 'object') {
        if (installedScopeModule) delete scope.Module;
        else if (scope.Module && typeof scope.Module === 'object') {
          if (installedLocateFileOnModule && scope.Module.locateFile === pthreadLocateFile) delete scope.Module.locateFile;
          if (installedMainScriptOnModule && scope.Module.mainScriptUrlOrBlob === resolvedRuntimeScriptUrl) delete scope.Module.mainScriptUrlOrBlob;
        }
      }
      closeHttpfsChannel();
    },
  };
}

function isAbsoluteUrl(value) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.isAbsoluteUrl(value);
  }
  return typeof value === 'string' && /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(value);
}

function resolveRuntimeScriptUrl(runtimeScriptUrl, locationHref) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.resolveRuntimeScriptUrl(runtimeScriptUrl, locationHref);
  }
  const rawScript =
    typeof runtimeScriptUrl === 'string' && runtimeScriptUrl.trim().length > 0
      ? runtimeScriptUrl.trim()
      : '';
  if (rawScript && isAbsoluteUrl(rawScript)) return rawScript;
  const baseHref =
    typeof locationHref === 'string' && locationHref.trim().length > 0
      ? locationHref.trim()
      : typeof self !== 'undefined' && self && self.location && typeof self.location.href === 'string'
        ? self.location.href
        : '';
  if (baseHref && typeof URL === 'function') {
    try {
      return new URL(rawScript || DEFAULT_RUNTIME_SCRIPT_RELATIVE, baseHref).href;
    } catch {
      // Fall through to relative fallback.
    }
  }
  return rawScript || DEFAULT_RUNTIME_SCRIPT_FALLBACK;
}

function extractWasmBasename(value) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.extractWasmBasename(value);
  }
  if (typeof value !== 'string' || value.length === 0) return '';
  return basenameOfPath(value.split(/[?#]/, 1)[0]);
}

function sanitizeSideModuleUrl(raw) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeSideModuleUrl(raw) : null;
}

function extractSideModuleEntryUrl(entry) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.extractSideModuleEntryUrl(entry) : null;
}

function sanitizeSideModuleUrls(rawList) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.sanitizeSideModuleUrls(rawList);
  }
  return Array.isArray(rawList) ? rawList.filter((x) => typeof x === 'string') : [];
}

function resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase);
  }
  if (typeof file !== 'string') return '';
  const trimmed = file.trim();
  if (!trimmed) return '';
  if (isAbsoluteUrl(trimmed)) return trimmed;
  const base =
    typeof locateFileBase === 'string' && locateFileBase.trim().length > 0
      ? ensureTrailingSlash(locateFileBase.trim())
      : runtimeScriptUrl;
  if (typeof base === 'string' && base.length > 0 && typeof URL === 'function') {
    try {
      return new URL(trimmed, base).href;
    } catch {
      // Fall through to trimmed relative path.
    }
  }
  return trimmed;
}

function normalizeIndirectDispatchMode(raw) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.normalizeIndirectDispatchMode(raw) : 'table';
}

function pickFirstDefined(obj, keys) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.pickFirstDefined(obj, keys);
  }
  if (!obj || typeof obj !== 'object') return undefined;
  for (let i = 0; i < keys.length; i += 1) {
    const val = obj[keys[i]];
    if (val !== undefined && val !== null && val !== '') return val;
  }
  return undefined;
}

function toOptionalNonNegativeInt(value) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.toOptionalNonNegativeInt(value) : null;
}

function parseGuestManifest(rawManifest) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.parseGuestManifest(rawManifest);
  }
  if (!rawManifest || typeof rawManifest !== 'object' || Array.isArray(rawManifest)) {
    return null;
  }
  return {
    indirectDispatch: 'table',
    sideModules: [],
    sideModuleCount: 0,
    wasmMetrics: null,
    maxConcurrentPthreadLoads: null,
    runtimeScriptUrl: null,
  };
}

function extractSideModuleEntries(rawManifest) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.extractSideModuleEntries(rawManifest) : [];
}

function evaluateV8SideModuleBudget(input, options = {}) {
  return loaderEnvHelpersApi.evaluateV8SideModuleBudget(input, options);
}

function inspectRuntimeExports(mod) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.inspectRuntimeExports(mod);
  }
  return { hasMain: false, hasCallMain: false, fastBootExports: [], mode: 'fast-boot' };
}

function auditIndirectTableAndGotFunc(imports, manifestMetrics = null) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.auditIndirectTableAndGotFunc(imports, manifestMetrics);
  }
  return {
    hasTable: false,
    currentTableLength: 0,
    tableBase: 0,
    gotFuncCount: 0,
    manifestTableSize: null,
    manifestGotFuncCount: null,
    requiredTableSize: 0,
    needsGrow: false,
    isTable64: false,
  };
}

function ensureIndirectFunctionTableCapacity(importsOrTable, requiredSlots = 0, options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.ensureIndirectFunctionTableCapacity(
      importsOrTable,
      requiredSlots,
      options,
    );
  }
  return {
    grew: false,
    previousLength: 0,
    currentLength: 0,
    targetLength: 0,
    tableBase: 0,
    gotFuncCount: 0,
    isTable64: false,
    error: null,
  };
}

async function loadGuestManifest(options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.loadGuestManifest(options);
  }
  return null;
}

function createRuntimeLocateFile(runtimeScriptUrl, locateFileBase, options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createRuntimeLocateFile(runtimeScriptUrl, locateFileBase, options);
  }
  const locateFile = (file) => resolveSideModuleUrl(file, runtimeScriptUrl, locateFileBase);
  locateFile.getProgress = () => ({
    loadedCount: 0,
    totalCount: 0,
    remainingCount: 0,
    complete: true,
    pct: 100,
    loadedModules: [],
    expectedModules: [],
  });
  return locateFile;
}

function extractMemoryFromImports(imports) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.extractMemoryFromImports(imports);
  }
  if (!imports || typeof imports !== 'object') return null;
  if (imports.env && imports.env.memory) return imports.env.memory;
  if (imports.a && imports.a.memory) return imports.a.memory;
  return null;
}

function isCompiledWasmModule(value, wasmNs) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.isCompiledWasmModule(value, wasmNs);
  }
  if (!value || typeof value !== 'object') return false;
  const ModuleCtor =
    (wasmNs && typeof wasmNs.Module === 'function' ? wasmNs.Module : null) ||
    (typeof WebAssembly !== 'undefined' && typeof WebAssembly.Module === 'function'
      ? WebAssembly.Module
      : null);
  return Boolean(ModuleCtor && value instanceof ModuleCtor);
}

function getBinaryWireInfo(value, wasmNs) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.getBinaryWireInfo(value, wasmNs);
  }
  return null;
}

function isWritableOwnProp(obj, key) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.isWritableOwnProp(obj, key);
  }
  if (!obj || typeof obj !== 'object' || !Object.prototype.hasOwnProperty.call(obj, key)) {
    return false;
  }
  const desc = Object.getOwnPropertyDescriptor(obj, key);
  return Boolean(desc && (('get' in desc || 'set' in desc) ? typeof desc.set === 'function' : desc.writable === true));
}

function recordSideModuleByteSize(moduleName, byteLength, reportFn) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.recordSideModuleByteSize(moduleName, byteLength, reportFn)
    : null;
}

function recordDroppedWasmWireBytes(byteLength, count = 1) {
  if (loaderAssetManifestApi) {
    loaderAssetManifestApi.recordDroppedWasmWireBytes(byteLength, count);
  }
}

function recordTransferredArrayBuffers(count = 1) {
  if (loaderAssetManifestApi) {
    loaderAssetManifestApi.recordTransferredArrayBuffers(count);
  }
}

function getWasmMemoryTelemetry() {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.getWasmMemoryTelemetry();
  }
  return {
    wireBytesReleased: 0,
    droppedWasmBuffers: 0,
    droppedPreloadBuffers: 0,
    transferredArrayBuffers: 0,
    streamingCompiles: 0,
    fallbackCompiles: 0,
    sharedModuleCount: 0,
    v8SideModuleCapBytes: V8_SIDE_MODULE_CAP_BYTES,
    largestSideModuleBytes: 0,
    largestSideModuleName: null,
    sideModuleHeadroomBytes: V8_SIDE_MODULE_CAP_BYTES,
    sideModuleCapWarnings: 0,
    peakWireBytesInFlight: 0,
    sharedModulesDeliveredToPthreads: 0,
  };
}

function resetWasmMemoryTelemetry() {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.resetWasmMemoryTelemetry()
    : getWasmMemoryTelemetry();
}

function collectTransferableArrayBuffers(payload, wasmNs) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.collectTransferableArrayBuffers(payload, wasmNs)
    : [];
}

function releaseWireBytesFromObject(target, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.releaseWireBytesFromObject(target, options)
    : { releasedFields: [], releasedBytes: 0, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
}

function stripWireBytesFromSharedModules(sharedModules, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.stripWireBytesFromSharedModules(sharedModules, options)
    : { releasedFields: [], releasedBytes: 0, droppedWasmBuffers: 0, droppedPreloadBuffers: 0 };
}

function scrubEmscriptenModuleWireBytes(target, options = {}) {
  if (loaderWasmImportsApi && typeof loaderWasmImportsApi.scrubEmscriptenModuleWireBytes === 'function') {
    return loaderWasmImportsApi.scrubEmscriptenModuleWireBytes(target, options);
  }
  const res = releaseWireBytesFromObject(target, options);
  return {
    releasedFields: res.releasedFields || [],
    releasedBytes: res.releasedBytes || 0,
    droppedBuffers: (res.droppedWasmBuffers || 0) + (res.droppedPreloadBuffers || 0),
  };
}

async function compileWasmModuleStreaming(source, options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.compileWasmModuleStreaming(source, options);
  }
  throw new Error('loader_asset_manifest.js unavailable');
}

function createSharedWasmModuleCache(options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createSharedWasmModuleCache(options);
  }
  const map = new Map();
  return {
    setModule: (k, m) => { map.set(String(k), m); return true; },
    getModule: (k) => map.get(String(k)) || null,
    hasModule: (k) => map.has(String(k)),
    compileAndShare: async () => null,
    precompileSideModules: async () => [],
    ingestPreloadedBuffers: async () => [],
    getSharedModulesArray: () => Array.from(map.values()),
    getSharedModuleNames: () => Array.from(map.keys()),
    getSharedModulesEntries: () => [],
    getSharedModulesMap: () => new Map(map),
    getBudgetSummary: () => null,
    clear: () => map.clear(),
    get size() { return map.size; },
    getStats: () => ({ sharedModuleCount: map.size }),
  };
}

function sanitizeAudioRingReason(reason) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeAudioRingReason(reason) : 'invalid_struct';
}

function probePlaygta6AudioRingDescriptor(mod, options = {}) {
  return loaderWasmImportsApi
    ? loaderWasmImportsApi.probePlaygta6AudioRingDescriptor(mod, options)
    : { ok: false, reason: AUDIO_RING_REASON.NO_EXPORT, descriptor: null };
}

function readPlaygta6AudioRingDescriptor(mod, options = {}) {
  return loaderWasmImportsApi
    ? loaderWasmImportsApi.readPlaygta6AudioRingDescriptor(mod, options)
    : null;
}

function resetAttachedRuntimeAudioRing(targetAudioWorker) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.resetAttachedRuntimeAudioRing(targetAudioWorker);
  }
  return false;
}

function attachRuntimeAudioRing(mod, targetAudioWorker, options = {}) {
  return loaderWasmImportsApi
    ? loaderWasmImportsApi.attachRuntimeAudioRing(mod, targetAudioWorker, options)
    : { attached: false, reason: AUDIO_RING_REASON.NO_EXPORT, descriptor: null };
}

function scheduleAudioRingRetry(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.scheduleAudioRingRetry(options);
  }
  return { stop() {}, reset() {}, destroy() {}, getTelemetry: () => ({ audioRingAttached: false, audioRingRetryCount: 0, audioRingLastReason: null }) };
}

function normalizeAudioContextStateValue(raw) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.normalizeAudioContextStateValue(raw) : null;
}

function extractAudioRingSab(msg) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.extractAudioRingSab(msg) : null;
}

function isAudioContextStateMessage(msg) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.isAudioContextStateMessage(msg) : false;
}

function isAudioRingSabMessage(msg) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.isAudioRingSabMessage(msg) : false;
}

function createAudioWorkerInitPayload(msg = {}, extra = {}) {
  return loaderWasmImportsApi
    ? loaderWasmImportsApi.createAudioWorkerInitPayload(msg, extra)
    : { init: true };
}

function createAudioWorkerBridge(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.createAudioWorkerBridge(options);
  }
  return {
    initWorker(worker) {
      if (worker && typeof worker.postMessage === 'function') {
        worker.postMessage({ init: true });
      }
    },
    onWorkerReady() {},
    handleWorkerMessage() { return false; },
    handleAudioContextState() {},
    handleAttachRingSab() {},
    clearPending() {},
    reset() {},
    destroy() {},
    teardown() {},
    getState: () => ({ ringSabAttached: false, outputState: null }),
  };
}

function startInputSabBridge(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.startInputSabBridge(options);
  }
  return { active: false, stop() {}, pump: () => false, getStats: () => ({ active: false }) };
}

function resolveDumpPipelinesEnabled(options = {}) {
  if (loaderEnvHelpersApi) {
    return loaderEnvHelpersApi.resolveDumpPipelinesEnabled(options);
  }
  return Boolean(options && options.dumpPipelines === true);
}

function sanitizeDumpRelPath(relPath) {
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeDumpRelPath(relPath) : null;
}

function createMemfsPipelineDumpSyncer(options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createMemfsPipelineDumpSyncer(options);
  }
  const emptyStats = () => ({
    enabled: false,
    filesUploaded: 0,
    bytesUploaded: 0,
    uploadErrors: 0,
    lastFlushAtMs: null,
    pendingCount: 0,
  });
  return {
    enabled: false,
    start: () => false,
    stop: () => Promise.resolve(emptyStats()),
    flush: () => Promise.resolve(emptyStats()),
    ensureDumpDir: () => false,
    attachModule() {},
    setFS() {},
    getStats: emptyStats,
  };
}

function readWasmCString(mod, rawPtr, maxBytes = MAX_WASM_CSTRING_BYTES) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.readWasmCString(mod, rawPtr, maxBytes);
  }
  if (!mod || typeof mod !== 'object' || rawPtr === null || rawPtr === undefined) return '';
  let ptr;
  try {
    ptr = ptrToNumber(rawPtr, 'wasmCStringPtr');
  } catch {
    return '';
  }
  if (!Number.isSafeInteger(ptr) || ptr <= 0) return '';
  const heapU8 =
    mod.HEAPU8 instanceof Uint8Array
      ? mod.HEAPU8
      : (() => {
          const b = resolveBuffer(mod.wasmMemory || mod.memory);
          return b ? new Uint8Array(b) : null;
        })();
  if (heapU8 && ptr < heapU8.byteLength) {
    const limit = Math.min(heapU8.byteLength, ptr + maxBytes);
    let end = ptr;
    while (end < limit && heapU8[end] !== 0) end += 1;
    if (end <= ptr) return '';
    const copy = new Uint8Array(end - ptr);
    copy.set(heapU8.subarray(ptr, end));
    return utf8Decoder.decode(copy);
  }
  return typeof mod.UTF8ToString === 'function' ? String(mod.UTF8ToString(ptr) || '') : '';
}

function createSaveSyncController(options = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.createSaveSyncController(options);
  }
  // Minimal bare-VM fallback when importScripts cannot load loader_asset_manifest.js.
  const store = options.userdataStore && typeof options.userdataStore === 'object' ? options.userdataStore : null;
  let attachedMod = options.module && typeof options.module === 'object' ? options.module : null;
  let lastGen = 0n;
  let persistedFiles = 0;
  let flushCount = 0;
  let lastFlushAtMs = null;
  const getStats = () => ({
    active: false,
    lastPersistedGeneration: lastGen.toString(),
    persistedFiles,
    deletedFiles: 0,
    flushCount,
    errorCount: 0,
    pendingPaths: 0,
    lastFlushAtMs,
  });
  const walkAndSave = async (fsObj, targetPath) => {
    let st;
    try { st = fsObj.stat(targetPath); } catch { return; }
    if (!st) return;
    if (typeof fsObj.isFile === 'function' ? fsObj.isFile(st.mode) : (st.mode & 0o170000) === 0o100000) {
      const raw = fsObj.readFile(targetPath);
      const bytes = raw instanceof Uint8Array ? new Uint8Array(raw) : new Uint8Array(0);
      await store.saveFile(targetPath, bytes, Date.now());
      persistedFiles += 1;
      return;
    }
    const entries = fsObj.readdir(targetPath);
    if (!Array.isArray(entries)) return;
    for (let i = 0; i < entries.length; i += 1) {
      const name = entries[i];
      if (!name || name === '.' || name === '..') continue;
      await walkAndSave(fsObj, `${targetPath}/${name}`);
    }
  };
  const pollAndPersist = async (pollOpts = {}) => {
    const mod = (pollOpts && pollOpts.module) || attachedMod;
    if (!store || !mod || !mod.FS) return getStats();
    const getGen = mod._playgta6_storage_generation || mod.playgta6_storage_generation;
    const takeChanged = mod._playgta6_storage_take_changed || mod.playgta6_storage_take_changed;
    if (typeof getGen !== 'function' || typeof takeChanged !== 'function') return getStats();
    const rawGen = getGen();
    const gen = typeof rawGen === 'bigint' ? rawGen : BigInt(rawGen || 0);
    if (gen === lastGen) return getStats();
    const text = readWasmCString(mod, takeChanged());
    const paths = text ? text.split('\n').map((s) => s.trim()).filter(Boolean) : [];
    for (let i = 0; i < paths.length; i += 1) {
      await walkAndSave(mod.FS, paths[i]);
    }
    lastGen = gen;
    flushCount += 1;
    lastFlushAtMs = Date.now();
    return getStats();
  };
  return {
    enabled: Boolean(store),
    start(mod) { if (mod) attachedMod = mod; return Boolean(store); },
    stop() { return pollAndPersist(); },
    flush: pollAndPersist,
    pollAndPersist,
    attachModule(mod) { if (mod) attachedMod = mod; },
    setFS() {},
    getStats,
  };
}

function buildRuntimeModuleConfig(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.buildRuntimeModuleConfig(options);
  }
  // Minimal bare-VM fallback when importScripts cannot load loader_wasm_imports.js.
  let boundMod = null;
  const activeStore = options.userdataStore !== undefined ? options.userdataStore : userdataStore;
  const saveSyncController = createSaveSyncController({ userdataStore: activeStore });
  const pipelineDumpSyncer = createMemfsPipelineDumpSyncer(options);
  return {
    mainScriptUrlOrBlob: resolveRuntimeScriptUrl(options.runtimeScriptUrl, options.locationHref),
    locateFile: createRuntimeLocateFile(resolveRuntimeScriptUrl(options.runtimeScriptUrl, options.locationHref)),
    onRuntimeInitialized() {
      boundMod = this || boundMod;
      if (boundMod) saveSyncController.start(boundMod);
    },
    attachGuestMemory: () => false,
    attachSaveSyncController(mod) { if (mod) { boundMod = mod; saveSyncController.start(mod); } },
    attachInputBridge: () => null,
    attachAudioRing: () => null,
    flushUserdata: (opts) => saveSyncController.flush(opts),
    flushPipelineDumps: (opts) => pipelineDumpSyncer.flush(opts),
    getSaveSyncController: () => saveSyncController,
    getPipelineDumpSyncer: () => pipelineDumpSyncer,
    destroy() { saveSyncController.stop().catch(() => {}); },
  };
}

function createRuntimeModuleOptions(overrides = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.createRuntimeModuleOptions(overrides);
  }
  return buildRuntimeModuleConfig(overrides);
}

function normalizeMaxConcurrentPthreadLoads(value, fallback = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS) {
  return loaderEnvHelpersApi
    ? loaderEnvHelpersApi.normalizeMaxConcurrentPthreadLoads(value, fallback)
    : fallback;
}

function isPthreadLoadMessage(msg) {
  if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_LOAD_NUMERIC) return true;
  if (loaderEnvHelpersApi) return loaderEnvHelpersApi.isPthreadLoadMessage(msg);
  return Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_LOAD || msg.cmd === 'CMD_LOAD'));
}
function isPthreadLoadedMessage(msg) {
  if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_LOADED_NUMERIC) return true;
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.isPthreadLoadedMessage(msg) : Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_LOADED || msg.cmd === 'CMD_LOADED'));
}
function isPthreadPostLoadMessage(msg) {
  if (msg && typeof msg === 'object' && msg.cmd === PTHREAD_CMD_RUN_NUMERIC) return true;
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.isPthreadPostLoadMessage(msg) : Boolean(msg && typeof msg === 'object' && (msg.cmd === PTHREAD_CMD_RUN || msg.cmd === 'CMD_RUN' || msg.cmd === PTHREAD_CMD_OBJECT_TRANSFER || msg.cmd === 'CMD_OBJECT_TRANSFER'));
}

function isPthreadBootstrapControlMessage(msg) {
  if (msg && typeof msg === 'object' && (msg.__playgta6_httpfs_sabs || msg.__playgta6_httpfs_lane_sab || msg.__playgta6_gpu_ring_sab || msg.__playgta6_gpu_ring_lock_sab)) return true;
  return loaderEnvHelpersApi ? loaderEnvHelpersApi.isPthreadBootstrapControlMessage(msg) : false;
}


function createPthreadPoolCoordinator(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.createPthreadPoolCoordinator(options);
  }
  return {
    registerWorker: (w) => w,
    getTelemetry: () => ({
      pthreadSpawnedCount: 0,
      pthreadActiveCount: 0,
      pthreadPeakCount: 0,
      pthreadLoadQueueDepth: 0,
      pthreadFailedCount: 0,
      pthreadLoadedCount: 0,
      pthreadActiveLoads: 0,
      pthreadPeakConcurrentLoads: 0,
      maxConcurrentPthreadLoads: DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
      pthreadActiveTxPorts: 0,
      pthreadSharedModulesDelivered: 0,
      httpfsMailboxLanes: 0,
    }),
    getStats() { return this.getTelemetry(); },
    getTrackedCount: () => 0,
    getMaxConcurrentPthreadLoads: () => DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    setMaxConcurrentPthreadLoads: (n) => n,
    notifyWorkerLoaded() {},
    notifyWorkerError() {},
    notifyWorkerTerminated() {},
    closeTxPorts() {},
    isActiveTxPort: () => false,
    getWorkerHttpfsLane: () => null,
    resetHttpfsLaneCursor() {},
    broadcastGpuRing: () => 0,
  };
}

function installPthreadWorkerProxy(options = {}) {
  if (loaderWasmImportsApi) {
    return loaderWasmImportsApi.installPthreadWorkerProxy(options);
  }
  if (!options || typeof options.WorkerCtor !== 'function') return null;
  return { WrappedWorker: options.WorkerCtor, coordinator: options.coordinator || createPthreadPoolCoordinator(options) };
}

let coordinatorFirstPresentEmitted = false;
let configuredSideModuleUrls = null;
let configuredDynamicLibraries = null;
let configuredGuestManifest = null;
let configuredGuestManifestUrl = null;
let configuredMaxConcurrentPthreadLoads = null;
let configuredDumpPipelines = undefined;
let configuredDumpDir = undefined;
let configuredDumpEndpoint = undefined;
let configuredDumpIntervalMs = undefined;
let configuredDumpMaxConcurrentUploads = undefined;
let configuredBcpackTables = null;
let pendingBcpackTablesBytes = null;
let configuredGpuBudgetMb = null, configuredPerfProfile = null, configuredRamProfile = null, configuredDeviceMemoryGb = 0, lastGpuAdapterInfo = null, lastGpuAdapterLimits = null;
let activeCoordinatorPipelineDumpSyncer = null;
let activeCoordinatorSaveSyncController = null;

function flushActiveCoordinatorUserdata(options = {}) {
  const flushOpts = options && typeof options === 'object' ? options : {};
  if (
    activeCoordinatorSaveSyncController &&
    typeof activeCoordinatorSaveSyncController.flush === 'function'
  ) {
    try {
      return Promise.resolve(activeCoordinatorSaveSyncController.flush(flushOpts));
    } catch (err) {
      return Promise.reject(err);
    }
  }
  if (
    activeCoordinatorModuleConfig &&
    typeof activeCoordinatorModuleConfig.flushUserdata === 'function'
  ) {
    try {
      return Promise.resolve(activeCoordinatorModuleConfig.flushUserdata(flushOpts));
    } catch (err) {
      return Promise.reject(err);
    }
  }
  return Promise.resolve({
    active: false,
    lastPersistedGeneration: '0',
    persistedFiles: 0,
    deletedFiles: 0,
    flushCount: 0,
    errorCount: 0,
    pendingPaths: 0,
    lastFlushAtMs: null,
  });
}
let activeGuestManifestSummary = null;
let activeSideModuleProgressGetter = null;
let pendingPreloadedWasmBinary = null;
let pendingPreloadedGuestBuffers = null;
let coordinatorStreamingCompiledSideModules = 0;
let lastObservedAssetStreamingCompiles = 0;
let lastObservedAssetWireBytesReleased = 0;
const coordinatorSharedWasmModules = createSharedWasmModuleCache({ trackGlobalCount: true });
const coordinatorActivePthreadWorkers = new Set();
let coordinatorRawWorkerPostMessage = null;
let activeCoordinatorSharedModuleShimRestore = null;

function postControlMessageToPthreadWorker(worker, payload) {
  if (!worker || typeof worker !== 'object' || !payload) return false;
  try {
    if (typeof coordinatorRawWorkerPostMessage === 'function') { coordinatorRawWorkerPostMessage.call(worker, payload); return true; }
    if (typeof worker.postMessage === 'function') { worker.postMessage(payload); return true; }
  } catch {}
  return false;
}

function broadcastSharedModuleToActivePthreads(name, compiledMod) {
  if (!name || !isCompiledWasmModule(compiledMod) || coordinatorActivePthreadWorkers.size === 0) return 0;
  const payload = { __playgta6_shared_modules: [compiledMod], __playgta6_shared_module_names: [name] };
  let delivered = 0;
  coordinatorActivePthreadWorkers.forEach((w) => { if (postControlMessageToPthreadWorker(w, payload)) delivered += 1; });
  return delivered;
}

function syncLocalMemoryCountersWithTelemetry(wasmMem) {
  if (!wasmMem || typeof wasmMem !== 'object') {
    return;
  }
  const curStream = toNonNegativeInt(wasmMem.streamingCompiles, 0);
  const curReleased = toNonNegativeInt(wasmMem.wireBytesReleased, 0);
  if (
    curStream < lastObservedAssetStreamingCompiles ||
    curReleased < lastObservedAssetWireBytesReleased ||
    (curStream === 0 &&
      curReleased === 0 &&
      toNonNegativeInt(wasmMem.fallbackCompiles, 0) === 0 &&
      (lastObservedAssetStreamingCompiles > 0 || lastObservedAssetWireBytesReleased > 0))
  ) {
    coordinatorStreamingCompiledSideModules = 0;
    if (
      loaderWasmImportsApi &&
      typeof loaderWasmImportsApi.resetWasmImportsMemoryStats === 'function'
    ) {
      loaderWasmImportsApi.resetWasmImportsMemoryStats();
    }
  }
  lastObservedAssetStreamingCompiles = curStream;
  lastObservedAssetWireBytesReleased = curReleased;
}

function estimateRetainedWireBytes() {
  const estimateFn =
    loaderWasmImportsApi && typeof loaderWasmImportsApi.estimateObjectWireBytes === 'function'
      ? loaderWasmImportsApi.estimateObjectWireBytes
      : (val) => {
          const info = getBinaryWireInfo(val);
          return info && !info.isShared ? toNonNegativeInt(info.byteLength, 0) : 0;
        };
  let total = 0;
  if (pendingPreloadedWasmBinary) {
    total += estimateFn(pendingPreloadedWasmBinary);
  }
  if (pendingPreloadedGuestBuffers) {
    total += estimateFn(pendingPreloadedGuestBuffers);
  }
  if (
    loaderWasmImportsApi &&
    typeof loaderWasmImportsApi.getRetainedWireBytesEstimate === 'function'
  ) {
    total += toNonNegativeInt(loaderWasmImportsApi.getRetainedWireBytesEstimate(), 0);
  }
  return toNonNegativeInt(total, 0);
}

function readCoordinatorWasmLinearMemoryBytes() {
  return readLiveWasmMemoryBytes(
    activeCoordinatorRuntimeModule || (typeof self !== 'undefined' ? self : null),
    activeCoordinatorModuleConfig,
  );
}
function emitWasmLinearMemoryTelemetry(force = false, explicitBytes = null) {
  const bytes = typeof explicitBytes === 'number' && Number.isFinite(explicitBytes) && explicitBytes >= 0
    ? Math.floor(explicitBytes)
    : readCoordinatorWasmLinearMemoryBytes();
  if (bytes === null || (!force && bytes === lastEmittedWasmLinearMemoryBytes)) return false;
  lastEmittedWasmLinearMemoryBytes = bytes;
  const payload = { type: 'gpu-stats', gpuMemory: { wasmLinearMemoryBytes: bytes }, memoryStats: { wasmLinearMemoryBytes: bytes }, wasmLinearMemoryBytes: bytes, timestamp: Date.now() };
  if (typeof coordinatorPostToMain === 'function') { try { coordinatorPostToMain(payload); return true; } catch {} }
  return postProgress(payload);
}
// io_worker stats + runtime diagnostics, at most every IO_STATS_POLL_INTERVAL_MS: on each presented
// frame and from the memory heartbeat, so a title that stops presenting (a guest hang ending in its
// watchdog trap, #2419) still leaves a snapshot from its last seconds in the report.
function pollCoordinatorRuntimeStatus() {
  const nowPollMs = Date.now();
  if (
    !ioWorker ||
    typeof ioWorker.postMessage !== 'function' ||
    nowPollMs - lastIoStatsPollMs < IO_STATS_POLL_INTERVAL_MS
  ) {
    return;
  }
  lastIoStatsPollMs = nowPollMs;
  try {
    ioWorker.postMessage({ stats: true });
  } catch {
    // Non-fatal periodic io_worker stats poll error.
  }
  const rtDiag = readRuntimeDiagnostics(activeCoordinatorRuntimeModule);
  if (rtDiag && typeof coordinatorPostToMain === 'function') {
    try {
      coordinatorPostToMain({
        type: 'loader-status',
        mailboxAttached: Boolean(ioWorkerMailboxAttached),
        ioWorkerStats: buildCoordinatorIoWorkerStats(),
        runtimeDiagnostics: rtDiag,
        timestamp: nowPollMs,
      });
    } catch {
      // Non-fatal runtime diagnostics forward error.
    }
  }
}
function stopWasmLinearMemoryHeartbeat() {
  if (wasmLinearMemoryHeartbeatTimer !== null) {
    try { clearInterval(wasmLinearMemoryHeartbeatTimer); } catch {}
    wasmLinearMemoryHeartbeatTimer = null;
  }
  lastEmittedWasmLinearMemoryBytes = null;
  if (threadStateHeartbeatTimer !== null) {
    try { clearInterval(threadStateHeartbeatTimer); } catch {}
    threadStateHeartbeatTimer = null;
  }
  threadStateTable = null;
}
// Stall poller (runtime/os/thread_state_table.h, web/telemetry/thread_state_poller.js, #2419): the page
// reads the runtime's per-thread table straight from shared memory, so it still reports while this
// worker is blocked. The coordinator only posts the table address and stamps its heartbeat (header
// offset 32) and current runtime call (offsets 40/48) there; a stale heartbeat means this worker is stuck.
function attachThreadStateTable(runtimeMod) {
  // Shared memory grows by handing out a longer SharedArrayBuffer: re-read it so the page also sees
  // addresses above the size it had at boot (the read-back counter lives on the heap).
  const memoryBuffer = () => (runtimeMod && runtimeMod.wasmMemory ? runtimeMod.wasmMemory.buffer : runtimeMod && runtimeMod.HEAPU8 ? runtimeMod.HEAPU8.buffer : null);
  try {
    const fn = runtimeMod && typeof runtimeMod._playgta6_thread_state_table === 'function' ? runtimeMod._playgta6_thread_state_table : null;
    const buffer = memoryBuffer();
    if (!fn || !isSharedArrayBuffer(buffer)) return;
    const raw = fn(), ptr = typeof raw === 'bigint' ? Number(raw) : raw;
    if (!Number.isSafeInteger(ptr) || ptr <= 0 || ptr + 128 > buffer.byteLength) return;
    threadStateTable = { ptr, header: new DataView(buffer, ptr, 128), postedBytes: -1, postedRing: undefined };
  } catch { return; }
  const beat = () => {
    const t = threadStateTable;
    if (!t) return;
    try { t.header.setFloat64(32, Date.now(), true); } catch {}
    const ring = coordinatorGpuRingAttached ? coordinatorGpuRingSab : null;
    let buffer = null;
    try { buffer = memoryBuffer(); } catch {}
    if (!isSharedArrayBuffer(buffer) || typeof coordinatorPostToMain !== 'function') return;
    if (t.postedRing !== ring || t.postedBytes !== buffer.byteLength) {
      try { coordinatorPostToMain({ type: 'thread-state-table', buffer, ptr: t.ptr, gpuRingSab: ring }); t.postedRing = ring; t.postedBytes = buffer.byteLength; } catch {}
    }
  };
  beat();
  if (typeof setInterval === 'function') threadStateHeartbeatTimer = setInterval(beat, 500);
}
function markThreadStateActivity(code) {
  const t = threadStateTable;
  if (!t) return;
  try { t.header.setFloat64(48, Date.now(), true); t.header.setUint32(40, code, true); } catch {}
}
function startWasmLinearMemoryHeartbeat() {
  stopWasmLinearMemoryHeartbeat();
  emitWasmLinearMemoryTelemetry(true);
  if (typeof setInterval === 'function') {
    wasmLinearMemoryHeartbeatTimer = setInterval(() => {
      emitWasmLinearMemoryTelemetry(false);
      pollCoordinatorRuntimeStatus();
    }, 2000);
    if (wasmLinearMemoryHeartbeatTimer && typeof wasmLinearMemoryHeartbeatTimer.unref === 'function') {
      try { wasmLinearMemoryHeartbeatTimer.unref(); } catch {}
    }
  }
}
function getLoaderMemoryStats() {
  const wasmMem = getWasmMemoryTelemetry();
  syncLocalMemoryCountersWithTelemetry(wasmMem);
  const importsMem = loaderWasmImportsApi && typeof loaderWasmImportsApi.getWasmImportsMemoryStats === 'function' ? loaderWasmImportsApi.getWasmImportsMemoryStats() : null;
  const streamingSideModules = Math.max(toNonNegativeInt(coordinatorStreamingCompiledSideModules, 0), importsMem ? toNonNegativeInt(importsMem.streamingCompiledSideModules, 0) : 0);
  return Object.assign({}, wasmMem, {
    sharedModuleCount: Math.max(toNonNegativeInt(wasmMem.sharedModuleCount, 0), coordinatorSharedWasmModules.size),
    releasedWireBytesTotal: toNonNegativeInt(wasmMem.wireBytesReleased, 0),
    retainedWireBytesEstimate: estimateRetainedWireBytes(),
    streamingCompiledSideModules: streamingSideModules,
    emscriptenCacheWireBytesReleased: importsMem ? toNonNegativeInt(importsMem.emscriptenCacheWireBytesReleased, 0) : 0,
    emscriptenCacheBuffersReleased: importsMem ? toNonNegativeInt(importsMem.emscriptenCacheBuffersReleased, 0) : 0,
    pthreadWireBytesStripped: importsMem ? toNonNegativeInt(importsMem.pthreadWireBytesStripped, 0) : 0,
    pthreadWireBuffersStripped: importsMem ? toNonNegativeInt(importsMem.pthreadWireBuffersStripped, 0) : 0,
    wasmLinearMemoryBytes: readCoordinatorWasmLinearMemoryBytes(),
  });
}

function releasePreloadedWireBytes(options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  let releasedBytes = 0;
  let droppedBuffers = 0;
  const releasedFields = [];

  if (pendingPreloadedWasmBinary) {
    const binInfo = getBinaryWireInfo(pendingPreloadedWasmBinary);
    pendingPreloadedWasmBinary = null;
    if (binInfo && !binInfo.isShared && binInfo.byteLength > 0) {
      recordDroppedWasmWireBytes(binInfo.byteLength, 1);
      releasedBytes += binInfo.byteLength;
      droppedBuffers += 1;
      releasedFields.push('pendingPreloadedWasmBinary');
    }
  }

  if (pendingPreloadedGuestBuffers) {
    const leftover = pendingPreloadedGuestBuffers;
    pendingPreloadedGuestBuffers = null;
    const relA = releaseWireBytesFromObject(leftover, { assumeWasm: true });
    const relB = scrubEmscriptenModuleWireBytes(leftover, { recordTelemetry: true, mapLike: true });
    releasedBytes += toNonNegativeInt(relA.releasedBytes, 0) + toNonNegativeInt(relB.releasedBytes, 0);
    droppedBuffers +=
      toNonNegativeInt(relA.droppedWasmBuffers, 0) +
      toNonNegativeInt(relA.droppedPreloadBuffers, 0) +
      toNonNegativeInt(relB.droppedBuffers, 0);
    if (Array.isArray(relA.releasedFields)) {
      for (let i = 0; i < relA.releasedFields.length; i += 1) {
        releasedFields.push(`pendingPreloadedGuestBuffers.${relA.releasedFields[i]}`);
      }
    }
    if (Array.isArray(relB.releasedFields)) {
      for (let i = 0; i < relB.releasedFields.length; i += 1) {
        releasedFields.push(`pendingPreloadedGuestBuffers.${relB.releasedFields[i]}`);
      }
    }
    if (leftover instanceof Map) {
      leftover.clear();
    }
  }

  if (
    activeCoordinatorModuleConfig &&
    typeof activeCoordinatorModuleConfig.releasePreloadedWireBytes === 'function'
  ) {
    try {
      const cfgRel = activeCoordinatorModuleConfig.releasePreloadedWireBytes();
      if (cfgRel) {
        releasedBytes += toNonNegativeInt(cfgRel.releasedBytes, 0);
        droppedBuffers += toNonNegativeInt(cfgRel.droppedBuffers, 0);
        if (Array.isArray(cfgRel.releasedFields)) {
          for (let i = 0; i < cfgRel.releasedFields.length; i += 1) {
            releasedFields.push(cfgRel.releasedFields[i]);
          }
        }
      }
    } catch {
      // Non-fatal config wire-bytes release error.
    }
  }

  if (activeCoordinatorRuntimeModule && typeof activeCoordinatorRuntimeModule === 'object') {
    const modRel = scrubEmscriptenModuleWireBytes(activeCoordinatorRuntimeModule, {
      recordTelemetry: true,
    });
    releasedBytes += toNonNegativeInt(modRel.releasedBytes, 0);
    droppedBuffers += toNonNegativeInt(modRel.droppedBuffers, 0);
    if (Array.isArray(modRel.releasedFields)) {
      for (let i = 0; i < modRel.releasedFields.length; i += 1) {
        releasedFields.push(`runtimeModule.${modRel.releasedFields[i]}`);
      }
    }
  }

  if (
    coordinatorPthreadPool &&
    typeof coordinatorPthreadPool.releasePreloadedWireBytes === 'function'
  ) {
    try {
      const pRel = coordinatorPthreadPool.releasePreloadedWireBytes();
      if (pRel) {
        releasedBytes += toNonNegativeInt(pRel.releasedBytes, 0);
        droppedBuffers += toNonNegativeInt(pRel.droppedBuffers, 0);
      }
    } catch {
      // Non-fatal pthread pool wire-bytes release error.
    }
  }

  if (safeOpts.target && typeof safeOpts.target === 'object') {
    const targetRel = scrubEmscriptenModuleWireBytes(safeOpts.target, { recordTelemetry: true });
    releasedBytes += toNonNegativeInt(targetRel.releasedBytes, 0);
    droppedBuffers += toNonNegativeInt(targetRel.droppedBuffers, 0);
    if (Array.isArray(targetRel.releasedFields)) {
      for (let i = 0; i < targetRel.releasedFields.length; i += 1) {
        releasedFields.push(targetRel.releasedFields[i]);
      }
    }
  }

  if (releasedBytes > 0) _ptTel.wire += releasedBytes;
  return {
    releasedBytes,
    droppedBuffers,
    releasedFields,
    retainedWireBytesEstimate: estimateRetainedWireBytes(),
  };
}

function restoreCoordinatorSharedModuleShim() {
  const restore = activeCoordinatorSharedModuleShimRestore;
  activeCoordinatorSharedModuleShimRestore = null;
  if (typeof restore === 'function') {
    try {
      restore();
    } catch {
      // Ignore shim teardown errors.
    }
  }
}

function attachActiveCoordinatorGuestMemory(modOverride) {
  if (
    activeCoordinatorModuleConfig &&
    typeof activeCoordinatorModuleConfig.attachGuestMemory === 'function'
  ) {
    try {
      return activeCoordinatorModuleConfig.attachGuestMemory(
        modOverride !== undefined ? modOverride : activeCoordinatorRuntimeModule,
      );
    } catch {
      return false;
    }
  }
  return false;
}

// G75 (#663): bounded FIFO mapping in-flight recycled command buffers back to the
// originating pthread coordinator `txPort` so warm buffers return to the submitting thread.
const pendingRecycleTxPorts = [];
const MAX_PENDING_RECYCLE_TX_PORTS = 16;

function enqueueRecycleTxPort(port) {
  if (!port || typeof port.postMessage !== 'function') {
    return;
  }
  if (pendingRecycleTxPorts.length >= MAX_PENDING_RECYCLE_TX_PORTS) {
    pendingRecycleTxPorts.shift();
  }
  pendingRecycleTxPorts.push(port);
}

function handleRecycledCmdBuffer(cmdBuffer) {
  if (
    !isTransferableArrayBuffer(cmdBuffer) ||
    cmdBuffer.byteLength < WGPU_CMD_POOL_MIN_BYTES ||
    cmdBuffer.byteLength > WGPU_CMD_POOL_MAX_BYTES
  ) {
    return false;
  }
  while (pendingRecycleTxPorts.length > 0) {
    const port = pendingRecycleTxPorts.shift();
    if (!port || typeof port.postMessage !== 'function') {
      continue;
    }
    if (
      coordinatorPthreadPool &&
      typeof coordinatorPthreadPool.isActiveTxPort === 'function' &&
      !coordinatorPthreadPool.isActiveTxPort(port)
    ) {
      continue;
    }
    try {
      port.postMessage(
        { type: PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER, cmdBuffer },
        [cmdBuffer],
      );
      return true;
    } catch {
      // Port closed while the batch was in flight; drop the buffer cleanly.
    }
  }
  return false;
}

// Orch-32 P0 #2 (#663): Bounded in-flight GPU Present backpressure.
// Prevents hundreds of guest Present command buffers from queuing unboundedly onto
// `gpuWorker` during shader-compile stalls (which otherwise causes multi-hundred-frame
// compositor bursts once compilation completes), while NEVER dropping resource/state
// creation packets and never deadlocking on worker reset/error or dropped acks.
let _inFlightGpuPresents = 0;
let _maxInFlightGpuPresents = DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS;
let _coalescedPresentSubmissions = 0;
let _pendingCoalescedPresent = null;
let _lastGpuPresentProgressAtMs = 0;

function normalizeMaxInFlightGpuPresents(value, fallback = DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS) {
  return loaderEnvHelpersApi
    ? loaderEnvHelpersApi.normalizeMaxInFlightGpuPresents(value, fallback)
    : fallback;
}

function recycleAbandonedCmdBufferToPort(entry) {
  if (
    !entry ||
    !entry.wantRecycle ||
    !entry.sourcePort ||
    typeof entry.sourcePort.postMessage !== 'function' ||
    !isTransferableArrayBuffer(entry.transferBuf)
  ) {
    return false;
  }
  if (
    coordinatorPthreadPool &&
    typeof coordinatorPthreadPool.isActiveTxPort === 'function' &&
    !coordinatorPthreadPool.isActiveTxPort(entry.sourcePort)
  ) {
    return false;
  }
  try {
    entry.sourcePort.postMessage(
      { type: PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER, cmdBuffer: entry.transferBuf },
      [entry.transferBuf],
    );
    return true;
  } catch {
    return false;
  }
}

function resetGpuPresentBackpressure(options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  _inFlightGpuPresents = 0;
  _lastGpuPresentProgressAtMs = 0;
  pendingRecycleTxPorts.length = 0;
  if (_pendingCoalescedPresent) {
    recycleAbandonedCmdBufferToPort(_pendingCoalescedPresent);
    _pendingCoalescedPresent = null;
  }
  if (safeOpts.resetCounters === true) {
    _coalescedPresentSubmissions = 0;
  }
  if (safeOpts.maxInFlightPresents !== undefined) {
    _maxInFlightGpuPresents = normalizeMaxInFlightGpuPresents(
      safeOpts.maxInFlightPresents,
      DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS,
    );
  }
}

function maybeDecayInFlightGpuPresents(nowMs = Date.now()) {
  if (
    _inFlightGpuPresents > 0 &&
    _lastGpuPresentProgressAtMs > 0 &&
    nowMs - _lastGpuPresentProgressAtMs >= DEFAULT_GPU_PRESENT_BACKPRESSURE_DECAY_MS
  ) {
    _inFlightGpuPresents = 0;
    _lastGpuPresentProgressAtMs = nowMs;
  }
}

function flushPendingCoalescedPresent() {
  if (
    !_pendingCoalescedPresent ||
    _inFlightGpuPresents >= _maxInFlightGpuPresents ||
    !gpuWorker ||
    typeof gpuWorker.postMessage !== 'function'
  ) {
    return false;
  }
  const entry = _pendingCoalescedPresent;
  _pendingCoalescedPresent = null;
  attachActiveCoordinatorGuestMemory();
  const gpuMsg = { cmdBuffer: entry.transferBuf, coalescePresent: true };
  if (entry.hasExplicitByteLength) {
    gpuMsg.byteLength = entry.effectiveByteLength;
  }
  if (entry.wantRecycle) {
    gpuMsg.recycleBuffer = true;
    enqueueRecycleTxPort(entry.sourcePort);
  }
  if (_inFlightGpuPresents === 0) {
    _lastGpuPresentProgressAtMs = Date.now();
  }
  _inFlightGpuPresents += 1;
  try {
    gpuWorker.postMessage(gpuMsg, [entry.transferBuf]);
  } catch (err) {
    _inFlightGpuPresents = Math.max(0, _inFlightGpuPresents - 1);
    if (entry.wantRecycle && pendingRecycleTxPorts.length > 0) {
      pendingRecycleTxPorts.pop();
    }
    throw err;
  }
  return true;
}

function ackGpuPresentFromWorkerMessage(data) {
  if (!data || typeof data !== 'object') {
    return false;
  }
  if (data.error) {
    resetGpuPresentBackpressure();
    return false;
  }
  const isAck =
    data.type === 'gpu-present-ack' ||
    data.type === 'frame-stats' ||
    data.type === 'first-present' ||
    data.type === 'first-visible-frame' ||
    data.type === 'visible-frame' ||
    data.type === 'gpu-telemetry' ||
    data.type === 'frame-presented' ||
    (typeof data.frame === 'number' && Number.isFinite(data.frame) && data.frame > 0);
  if (!isAck) {
    return false;
  }
  if (_inFlightGpuPresents > 0) {
    _inFlightGpuPresents = Math.max(0, _inFlightGpuPresents - 1);
  }
  _lastGpuPresentProgressAtMs = Date.now();
  flushPendingCoalescedPresent();
  return true;
}

// W345: Keep pthread GPU submits flowing through the coordinator's multiplexed `txPort`
// so `FIRST_PRESENT` detection (`GPU_OPCODE_PRESENT = 7`), audio-ring milestone delivery,
// and `pthreadActiveTxPorts` telemetry stay intact, while transferring the received
// `ArrayBuffer` straight through to `gpuWorker` with zero extra copy.
function handlePthreadWgpuSubmit(data, options = {}) {
  const isEnvelope = Boolean(
    data &&
      typeof data === 'object' &&
      !isTransferableArrayBuffer(data) &&
      !isSharedArrayBuffer(data) &&
      !ArrayBuffer.isView(data),
  );
  const raw = isEnvelope ? data.cmdBuffer || data.bytes || null : data;
  let transferBuf = null;
  if (options.ownedArrayBuffer !== false && isTransferableArrayBuffer(raw)) {
    if (raw.byteLength === 0) {
      return false;
    }
    transferBuf = raw;
  } else {
    const view = asDataView(raw);
    if (!view || view.byteLength === 0) {
      return false;
    }
    if (options.ownedArrayBuffer !== false) {
      transferBuf = toTransferableArrayBuffer(raw);
    } else {
      const copyBytes = new Uint8Array(view.byteLength);
      copyBytes.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
      transferBuf = copyBytes.buffer;
    }
  }
  if (!transferBuf || transferBuf.byteLength === 0) {
    return false;
  }
  const hasExplicitByteLength = Boolean(
    isEnvelope &&
      typeof data.byteLength === 'number' &&
      Number.isInteger(data.byteLength) &&
      data.byteLength >= 0 &&
      data.byteLength <= transferBuf.byteLength,
  );
  const effectiveByteLength = hasExplicitByteLength ? data.byteLength : transferBuf.byteLength;
  const batchInfo =
    effectiveByteLength > 0
      ? inspectGpuPacketBatchForBackpressure(transferBuf, effectiveByteLength)
      : { packetCount: 0, hasPresent: false, isPurePresent: false, truncated: false };
  if (!coordinatorFirstPresentEmitted && batchInfo.hasPresent) {
    coordinatorFirstPresentEmitted = true;
    if (
      activeCoordinatorModuleConfig &&
      typeof activeCoordinatorModuleConfig.notifyGuestMilestone === 'function'
    ) {
      try {
        activeCoordinatorModuleConfig.notifyGuestMilestone('first_present');
      } catch {
        // Non-fatal audio ring milestone retry failure.
      }
    }
    report('[boot] FIRST_PRESENT');
  }
  if (gpuWorker && typeof gpuWorker.postMessage === 'function') {
    maybeDecayInFlightGpuPresents();
    const maxInFlight =
      options && options.maxInFlightPresents !== undefined
        ? normalizeMaxInFlightGpuPresents(options.maxInFlightPresents, _maxInFlightGpuPresents)
        : _maxInFlightGpuPresents;
    const sourcePort = options && options.sourcePort ? options.sourcePort : null;
    const wantRecycle = Boolean(
      isEnvelope &&
        data.recycleBuffer === true &&
        sourcePort &&
        typeof sourcePort.postMessage === 'function' &&
        transferBuf.byteLength >= WGPU_CMD_POOL_MIN_BYTES &&
        transferBuf.byteLength <= WGPU_CMD_POOL_MAX_BYTES,
    );
    const isBackpressuredPresent = batchInfo.hasPresent && _inFlightGpuPresents >= maxInFlight;
    if (isBackpressuredPresent && batchInfo.isPurePresent) {
      // Pure/keep-alive Present while gpuWorker already has maxInFlight presents queued:
      // coalesce into a single latest pending slot so shader-compile stalls never build
      // an unbounded multi-hundred-frame compositor burst.
      if (_pendingCoalescedPresent) {
        recycleAbandonedCmdBufferToPort(_pendingCoalescedPresent);
      }
      _pendingCoalescedPresent = {
        transferBuf,
        hasExplicitByteLength,
        effectiveByteLength,
        sourcePort,
        wantRecycle,
      };
      _coalescedPresentSubmissions += 1;
      return true;
    }
    attachActiveCoordinatorGuestMemory();
    const gpuMsg = { cmdBuffer: transferBuf };
    if (hasExplicitByteLength) {
      gpuMsg.byteLength = effectiveByteLength;
    }
    if (wantRecycle) {
      gpuMsg.recycleBuffer = true;
      enqueueRecycleTxPort(sourcePort);
    }
    if (isBackpressuredPresent) {
      // Batch contains resource/state/draw packets alongside a Present: NEVER drop it,
      // but signal gpuWorker to coalesce the trailing Present if still saturated.
      gpuMsg.coalescePresent = true;
      _coalescedPresentSubmissions += 1;
    }
    if (batchInfo.hasPresent) {
      if (_inFlightGpuPresents === 0) {
        _lastGpuPresentProgressAtMs = Date.now();
      }
      _inFlightGpuPresents += 1;
    }
    try {
      if (coordinatorGpuRingAttached && coordinatorGpuRing && coordinatorGpuRing.availableBytes() > 0) {
        gpuWorker.postMessage({ type: 'drain-ring' });
      }
      gpuWorker.postMessage(gpuMsg, [transferBuf]);
    } catch (err) {
      if (batchInfo.hasPresent) {
        _inFlightGpuPresents = Math.max(0, _inFlightGpuPresents - 1);
      }
      if (wantRecycle && pendingRecycleTxPorts.length > 0) {
        pendingRecycleTxPorts.pop();
      }
      throw err;
    }
    return true;
  }
  return false;
}

function handlePthreadTxMessage(data, _workerName, sourcePort) {
  if (!data || typeof data !== 'object') {
    return false;
  }
  if (data.type === PTHREAD_TX_MSG_WGPU_SUBMIT) {
    return handlePthreadWgpuSubmit(data, { ownedArrayBuffer: true, sourcePort });
  }
  if (data.type === PTHREAD_TX_MSG_WGPU_RING_DRAIN) {
    if (data.hasPresent === true && !coordinatorFirstPresentEmitted) {
      coordinatorFirstPresentEmitted = true;
      if (activeCoordinatorModuleConfig && typeof activeCoordinatorModuleConfig.notifyGuestMilestone === 'function') {
        try { activeCoordinatorModuleConfig.notifyGuestMilestone('first_present'); } catch {}
      }
      report('[boot] FIRST_PRESENT');
    }
    if (gpuWorker && typeof gpuWorker.postMessage === 'function') {
      attachActiveCoordinatorGuestMemory();
      try { gpuWorker.postMessage({ type: 'drain-ring' }); } catch {}
      return true;
    }
    return false;
  }
  if (data.type === PTHREAD_TX_MSG_FAULT_RECORD) {
    const rawLine =
      typeof data.rawLine === 'string'
        ? data.rawLine
        : typeof data.label === 'string'
          ? data.label
          : '';
    recordCoordinatorFaultRecord(data.faultRecord, {
      rawLine,
      label: typeof data.label === 'string' ? data.label : rawLine,
      source: 'pthread',
      workerName: typeof data.workerName === 'string' ? data.workerName : _workerName,
      consoleEmitted: data.consoleEmitted === true,
    });
    if (data.broadcastSent !== true && rawLine) {
      postProgress({ label: rawLine });
    }
    return true;
  }
  if (data.type === PTHREAD_TX_MSG_PROGRESS) {
    if (data.payload && typeof data.payload === 'object') {
      if (typeof data.payload.label === 'string' && isFaultRecordLine(data.payload.label)) {
        recordCoordinatorFaultRecord(null, {
          rawLine: data.payload.label,
          label: data.payload.label,
          source: 'pthread',
          workerName: _workerName,
        });
      }
      return postProgress(data.payload);
    }
    if (typeof data.label === 'string') {
      if (isFaultRecordLine(data.label)) {
        recordCoordinatorFaultRecord(null, {
          rawLine: data.label,
          label: data.label,
          source: 'pthread',
          workerName: _workerName,
        });
      }
      return postProgress({ label: data.label });
    }
    return false;
  }
  return false;
}

const PTHREAD_TELEMETRY_EMIT_INTERVAL_MS = 100;
const _ptTel = { hits: 0, misses: 0, wire: 0, logged: false, timer: null, at: -Infinity, s: 0, a: 0, p: 0, q: 0, l: 0, h: 0, m: 0, w: 0 };

function resetPthreadTelemetryEmitter() {
  if (_ptTel.timer !== null) { try { clearTimeout(_ptTel.timer); } catch {} _ptTel.timer = null; }
  _ptTel.hits = _ptTel.misses = _ptTel.wire = _ptTel.s = _ptTel.a = _ptTel.p = _ptTel.q = _ptTel.l = _ptTel.h = _ptTel.m = _ptTel.w = 0;
  _ptTel.logged = false; _ptTel.at = -Infinity;
}
function emitPthreadTelemetry(force = false, telemetryOverride = null, hydrated = false) {
  const t = telemetryOverride || coordinatorPthreadPool.getTelemetry();
  if (!t || typeof t !== 'object') return false;
  const s = toNonNegativeInt(t.pthreadSpawnedCount, 0), a = toNonNegativeInt(t.pthreadActiveCount, 0);
  const p = toNonNegativeInt(t.pthreadPeakCount, 0), q = toNonNegativeInt(t.pthreadLoadQueueDepth, 0);
  const l = toNonNegativeInt(t.pthreadLoadedCount, 0), d = toNonNegativeInt(t.pthreadSharedModulesDelivered, 0);
  const h = _ptTel.hits + d, m = _ptTel.misses, w = _ptTel.wire;
  if (!force && s === _ptTel.s && a === _ptTel.a && p === _ptTel.p && q === _ptTel.q && l === _ptTel.l && h === _ptTel.h && m === _ptTel.m && w === _ptTel.w) return false;
  const nowMs = Date.now(), elapsed = nowMs - _ptTel.at;
  if (!force && elapsed >= 0 && elapsed < PTHREAD_TELEMETRY_EMIT_INTERVAL_MS) {
    if (_ptTel.timer === null && typeof setTimeout === 'function') {
      _ptTel.timer = setTimeout(() => { _ptTel.timer = null; emitPthreadTelemetry(false); }, Math.max(1, PTHREAD_TELEMETRY_EMIT_INTERVAL_MS - elapsed));
      if (_ptTel.timer && typeof _ptTel.timer.unref === 'function') { try { _ptTel.timer.unref(); } catch {} }
    }
    return false;
  }
  if (_ptTel.timer !== null) { try { clearTimeout(_ptTel.timer); } catch {} _ptTel.timer = null; }
  const totalWire = Math.max(w, toNonNegativeInt(getWasmMemoryTelemetry().wireBytesReleased, 0));
  _ptTel.at = nowMs; _ptTel.s = s; _ptTel.a = a; _ptTel.p = p; _ptTel.q = q; _ptTel.l = l; _ptTel.h = h; _ptTel.m = m; _ptTel.w = w;
  const payload = {
    type: 'pthread-stats', pthreadSpawnedCount: s, pthreadActiveCount: a, pthreadPeakCount: p, pthreadLoadQueueDepth: q, pthreadLoadedCount: l,
    pthreadFailedCount: toNonNegativeInt(t.pthreadFailedCount, 0), pthreadActiveLoads: toNonNegativeInt(t.pthreadActiveLoads, 0),
    pthreadPeakConcurrentLoads: toNonNegativeInt(t.pthreadPeakConcurrentLoads, 0), maxConcurrentPthreadLoads: toNonNegativeInt(t.maxConcurrentPthreadLoads, DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS),
    pthreadActiveTxPorts: toNonNegativeInt(t.pthreadActiveTxPorts, 0), pthreadSharedModulesDelivered: d,
    sharedHits: h, sharedMisses: m, wireBytesReleased: totalWire, releasedWireBytesTotal: totalWire,
    retainedWireBytesEstimate: estimateRetainedWireBytes(), timestamp: nowMs,
  };
  if (activeGuestManifestSummary && activeGuestManifestSummary.indirectDispatch) payload.indirectDispatch = activeGuestManifestSummary.indirectDispatch;
  if (hydrated) payload.initialPthreadsHydrated = true;
  if (typeof coordinatorPostToMain === 'function') { try { coordinatorPostToMain(payload); return true; } catch {} }
  return postProgress(payload);
}

const coordinatorPthreadPool = createPthreadPoolCoordinator({
  getHttpfsMailboxSab: () => httpfsMailboxSab,
  getHttpfsMailboxSabs: () => httpfsMailboxSabs,
  getGpuRingSab: () => (coordinatorGpuRingAttached ? coordinatorGpuRingSab : null),
  getGpuRingLockSab: () => (coordinatorGpuRingAttached ? coordinatorGpuRingLockSab : null),
  getSharedModules: () => coordinatorSharedWasmModules.getSharedModulesArray(),
  getSharedModuleNames: () => coordinatorSharedWasmModules.getSharedModuleNames(),
  onPthreadTxMessage: handlePthreadTxMessage,
  onTelemetryChange: (telemetry) => { emitPthreadTelemetry(false, telemetry); },
  onInitialPthreadsHydrated: (telemetry) => {
    const rel = releasePreloadedWireBytes();
    if (!_ptTel.logged) {
      _ptTel.logged = true;
      const totalReleased = Math.max(toNonNegativeInt(rel && rel.releasedBytes, 0), toNonNegativeInt(getWasmMemoryTelemetry().wireBytesReleased, 0));
      const loadedCount = telemetry ? toNonNegativeInt(telemetry.pthreadLoadedCount, 0) : 0;
      const line = `[loader] Initial pthreads hydrated (${loadedCount}): released ${(totalReleased / (1024 * 1024)).toFixed(2)} MiB preloaded wire bytes`;
      report(line);
      if (typeof console !== 'undefined' && console && typeof console.log === 'function') { try { console.log(line); } catch {} }
    }
    emitPthreadTelemetry(true, telemetry, true);
  },
});

const coordinatorAudioBridge = createAudioWorkerBridge({
  onResetWorker: (prevWorker) => {
    resetAttachedRuntimeAudioRing(prevWorker);
  },
});

function teardownCoordinatorAudioWorker(options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  const prevAudioWorker = audioWorker;
  audioWorker = null;
  audioWorkerReady = false;
  if (prevAudioWorker) {
    try {
      prevAudioWorker.onmessage = null;
    } catch {
      // Ignore non-writable onmessage on mock workers.
    }
    try {
      prevAudioWorker.onerror = null;
    } catch {
      // Ignore non-writable onerror on mock workers.
    }
    resetAttachedRuntimeAudioRing(prevAudioWorker);
    if (safeOpts.sendStop !== false && typeof prevAudioWorker.postMessage === 'function') {
      try {
        prevAudioWorker.postMessage({ type: 'stop', stop: true });
      } catch {
        // Ignore stop postMessage errors during teardown.
      }
    }
    if (safeOpts.terminate === true && typeof prevAudioWorker.terminate === 'function') {
      try {
        prevAudioWorker.terminate();
      } catch {
        // Ignore terminate errors during teardown.
      }
    }
  }
  if (safeOpts.destroyBridge === true) {
    coordinatorAudioBridge.destroy({ sendStop: false });
  } else {
    coordinatorAudioBridge.reset();
  }
}

function getPthreadTelemetry() {
  const t = coordinatorPthreadPool.getTelemetry();
  return Object.assign({}, t, {
    sharedHits: _ptTel.hits + toNonNegativeInt(t && t.pthreadSharedModulesDelivered, 0),
    sharedMisses: _ptTel.misses,
  });
}

function toSafeIoNonNegInt(val, fallback = 0) {
  if (loaderFaultDiagnosticsApi) {
    return loaderFaultDiagnosticsApi.toSafeIoNonNegInt(val, fallback);
  }
  const n = typeof val === 'bigint' ? Number(val) : Number(val);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

function sanitizeIoWorkerStats(rawStats, mailboxState = null) {
  return loaderFaultDiagnosticsApi
    ? loaderFaultDiagnosticsApi.sanitizeIoWorkerStats(rawStats, mailboxState)
    : {};
}

function buildCoordinatorIoWorkerStats() {
  const lanes =
    ioWorkerMailboxLanes || httpfsMailboxSabs.length || (httpfsMailboxSab ? 1 : 0);
  if (lastIoWorkerStats) {
    return Object.assign({}, lastIoWorkerStats, {
      mailboxAttached: Boolean(ioWorkerMailboxAttached || lastIoWorkerStats.mailboxAttached),
      mailboxLanes: ioWorkerMailboxLanes || lastIoWorkerStats.mailboxLanes || lanes,
    });
  }
  return sanitizeIoWorkerStats(null, {
    mailboxAttached: ioWorkerMailboxAttached,
    mailboxLanes: lanes,
  });
}


function createRuntimePrewarmBridge(moduleOrExports, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.createRuntimePrewarmBridge(moduleOrExports, options)
    : null;
}

function loadPrewarmWarmList(moduleOrExports, bytes, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.loadPrewarmWarmList(moduleOrExports, bytes, options)
    : -1;
}

function readPrewarmProgress(moduleOrExports, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.readPrewarmProgress(moduleOrExports, options)
    : null;
}

function savePrewarmWarmList(moduleOrExports, options = {}) {
  return loaderAssetManifestApi
    ? loaderAssetManifestApi.savePrewarmWarmList(moduleOrExports, options)
    : null;
}

function readRuntimeDiagnostics(moduleOrExports) {
  if (!loaderFaultDiagnosticsApi) return null;
  markThreadStateActivity(1);  // 'runtime_diagnostics' in the stall poller
  try {
    return loaderFaultDiagnosticsApi.readRuntimeDiagnostics(moduleOrExports);
  } finally {
    markThreadStateActivity(0);
  }
}

function handleIoWorkerMessage(data, hooks = {}) {
  if (loaderAssetManifestApi) {
    return loaderAssetManifestApi.handleIoWorkerMessage(data, hooks);
  }
  if (!data || typeof data !== 'object') return false;
  if (data.ready && typeof hooks.onWorkerReady === 'function') {
    hooks.onWorkerReady('io_worker', data.summary);
    return true;
  }
  return false;
}

function getLoaderStatus() {
  const pthread = getPthreadTelemetry();
  const audioBridgeState = coordinatorAudioBridge.getState();
  const sideModules =
    typeof activeSideModuleProgressGetter === 'function'
      ? activeSideModuleProgressGetter()
      : {
          loadedCount: 0,
          totalCount: activeGuestManifestSummary ? activeGuestManifestSummary.sideModuleCount : 0,
          remainingCount: activeGuestManifestSummary
            ? activeGuestManifestSummary.sideModuleCount
            : 0,
          complete: !activeGuestManifestSummary || activeGuestManifestSummary.sideModuleCount === 0,
          pct:
            !activeGuestManifestSummary || activeGuestManifestSummary.sideModuleCount === 0
              ? 100
              : 0,
          loadedModules: [],
          expectedModules: activeGuestManifestSummary
            ? activeGuestManifestSummary.sideModules.slice()
            : [],
        };
  const wasmMem = getLoaderMemoryStats();
  const audioRingTelemetry =
    activeCoordinatorModuleConfig &&
    typeof activeCoordinatorModuleConfig.getAudioRingTelemetry === 'function'
      ? activeCoordinatorModuleConfig.getAudioRingTelemetry()
      : null;
  return {
    pthreadSpawnedCount: pthread.pthreadSpawnedCount,
    pthreadActiveCount: pthread.pthreadActiveCount,
    pthreadPeakCount: pthread.pthreadPeakCount,
    pthreadLoadQueueDepth: pthread.pthreadLoadQueueDepth,
    pthreadFailedCount: pthread.pthreadFailedCount,
    pthreadLoadedCount: pthread.pthreadLoadedCount,
    pthreadActiveLoads: pthread.pthreadActiveLoads,
    pthreadPeakConcurrentLoads: pthread.pthreadPeakConcurrentLoads,
    maxConcurrentPthreadLoads: pthread.maxConcurrentPthreadLoads,
    sharedHits: pthread.sharedHits,
    sharedMisses: pthread.sharedMisses,
    httpfsMailboxLanes: httpfsMailboxSabs.length || (httpfsMailboxSab ? 1 : 0),
    mailboxAttached: Boolean(ioWorkerMailboxAttached),
    ioWorkerStats: buildCoordinatorIoWorkerStats(),
    runtimeDiagnostics: readRuntimeDiagnostics(activeCoordinatorRuntimeModule),
    indirectDispatch: activeGuestManifestSummary
      ? activeGuestManifestSummary.indirectDispatch
      : 'table',
    wasmMetrics:
      activeGuestManifestSummary && activeGuestManifestSummary.wasmMetrics
        ? Object.assign({}, activeGuestManifestSummary.wasmMetrics)
        : null,
    manifest: activeGuestManifestSummary
      ? {
          indirectDispatch: activeGuestManifestSummary.indirectDispatch,
          sideModules: activeGuestManifestSummary.sideModules.slice(),
          sideModuleCount: activeGuestManifestSummary.sideModuleCount,
          wasmMetrics: activeGuestManifestSummary.wasmMetrics
            ? Object.assign({}, activeGuestManifestSummary.wasmMetrics)
            : null,
        }
      : null,
    sideModules,
    firstPresentEmitted: coordinatorFirstPresentEmitted,
    inFlightGpuPresents: _inFlightGpuPresents,
    maxInFlightPresents: _maxInFlightGpuPresents,
    coalescedPresentSubmissions: _coalescedPresentSubmissions,
    audioRingAttached: audioRingTelemetry ? Boolean(audioRingTelemetry.audioRingAttached) : false,
    audioRingRetryCount: audioRingTelemetry ? audioRingTelemetry.audioRingRetryCount : 0,
    audioRingLastReason: audioRingTelemetry ? audioRingTelemetry.audioRingLastReason : null,
    audioRingSabAttached: Boolean(audioBridgeState.ringSabAttached),
    audioContextState: audioBridgeState.outputState,
    renderStateStats: lastRenderStateStats ? Object.assign({}, lastRenderStateStats) : null,
    wireBytesReleased: wasmMem.wireBytesReleased,
    releasedWireBytesTotal: wasmMem.releasedWireBytesTotal,
    retainedWireBytesEstimate: wasmMem.retainedWireBytesEstimate,
    streamingCompiledSideModules: wasmMem.streamingCompiledSideModules,
    droppedWasmBuffers: wasmMem.droppedWasmBuffers,
    droppedPreloadBuffers: wasmMem.droppedPreloadBuffers,
    transferredArrayBuffers: wasmMem.transferredArrayBuffers,
    streamingCompiles: wasmMem.streamingCompiles,
    fallbackCompiles: wasmMem.fallbackCompiles,
    sharedModuleCount: coordinatorSharedWasmModules.size,
    wasmLinearMemoryBytes: wasmMem.wasmLinearMemoryBytes,
    v8SideModuleCapBytes: V8_SIDE_MODULE_CAP_BYTES,
    largestSideModuleBytes: wasmMem.largestSideModuleBytes,
    largestSideModuleName: wasmMem.largestSideModuleName,
    sideModuleHeadroomBytes: Math.max(
      0,
      V8_SIDE_MODULE_CAP_BYTES - wasmMem.largestSideModuleBytes,
    ),
    sideModuleCapWarnings: wasmMem.sideModuleCapWarnings,
    peakWireBytesInFlight: wasmMem.peakWireBytesInFlight,
    sharedModulesDeliveredToPthreads: wasmMem.sharedModulesDeliveredToPthreads,
    lastFaultRecord: getLastFaultRecord(),
    pipelineDumpStats:
      activeCoordinatorPipelineDumpSyncer &&
      typeof activeCoordinatorPipelineDumpSyncer.getStats === 'function'
        ? activeCoordinatorPipelineDumpSyncer.getStats()
        : null,
    saveSyncStats:
      activeCoordinatorSaveSyncController &&
      typeof activeCoordinatorSaveSyncController.getStats === 'function'
        ? activeCoordinatorSaveSyncController.getStats()
        : null,
    runtimeExports:
      activeCoordinatorModuleConfig &&
      typeof activeCoordinatorModuleConfig.getRuntimeExportsSummary === 'function'
        ? activeCoordinatorModuleConfig.getRuntimeExportsSummary()
        : activeCoordinatorRuntimeModule
          ? inspectRuntimeExports(activeCoordinatorRuntimeModule)
          : null,
    prewarmProgress:
      activeCoordinatorModuleConfig &&
      typeof activeCoordinatorModuleConfig.getPrewarmProgress === 'function'
        ? activeCoordinatorModuleConfig.getPrewarmProgress()
        : readPrewarmProgress(activeCoordinatorRuntimeModule),
    prewarmDiagnostics:
      activeCoordinatorModuleConfig &&
      typeof activeCoordinatorModuleConfig.getPrewarmDiagnostics === 'function'
        ? activeCoordinatorModuleConfig.getPrewarmDiagnostics()
        : null,
  };
}

async function tryBootWasmRuntime() {
  try {
    const head = await fetch('./dist/runtime.js', { method: 'HEAD' });
    if (!head.ok) {
      report('No web/dist/runtime.js built yet (running WebGPU command-ring self-test).');
      const pkt = encodeTestFramePacket(0.08, 0.14, 0.24, 1.0);
      gpuWorker.postMessage({ cmdBuffer: pkt }, [pkt]);
      return;
    }

    let manifestSummary = null;
    if (configuredGuestManifest !== null) {
      manifestSummary = parseGuestManifest(configuredGuestManifest);
      const cfgBudget = evaluateV8SideModuleBudget(configuredGuestManifest);
      if (cfgBudget.largestSideModuleBytes > 0) {
        recordSideModuleByteSize(
          cfgBudget.largestSideModuleName || 'guest_part_0.wasm',
          cfgBudget.largestSideModuleBytes,
          report,
        );
      }
    } else if (typeof fetch === 'function') {
      manifestSummary = await loadGuestManifest({
        url: configuredGuestManifestUrl || DEFAULT_GUEST_MANIFEST_RELATIVE,
        fetchFn: fetch,
        reportFn: report,
      });
    }
    if (manifestSummary) {
      activeGuestManifestSummary = manifestSummary;
      if (
        configuredMaxConcurrentPthreadLoads === null &&
        manifestSummary.maxConcurrentPthreadLoads !== null
      ) {
        coordinatorPthreadPool.setMaxConcurrentPthreadLoads(
          manifestSummary.maxConcurrentPthreadLoads,
        );
      }
      postProgress({
        metrics: {
          indirectDispatch: manifestSummary.indirectDispatch,
          sideModuleCount: manifestSummary.sideModuleCount,
          sideModuleUrls: manifestSummary.sideModules.slice(),
          wasmMetrics: manifestSummary.wasmMetrics
            ? Object.assign({}, manifestSummary.wasmMetrics)
            : null,
        },
      });
    }

    report('Loading Emscripten Wasm64 runtime (dist/runtime.js)...');
    loaderMark('runtime_js.load_start');
    importScripts('./dist/runtime.js');
    loaderMark('runtime_js.load_end');
    if (typeof self.createRuntimeModule === 'function') {
      if (pendingPreloadedGuestBuffers) {
        const toIngest = pendingPreloadedGuestBuffers;
        pendingPreloadedGuestBuffers = null;
        try {
          await coordinatorSharedWasmModules.ingestPreloadedBuffers(toIngest, { fetchFn: fetch });
        } finally {
          releaseWireBytesFromObject(toIngest, { assumeWasm: true });
        }
      }

      // Precompile split-module side modules (`guest_part_*.wasm`) ONCE via WebAssembly.compileStreaming
      // so neither the coordinator nor any dynamically spawned pthread worker ever allocates a
      // ~908 MB `ArrayBuffer` during `loadDynamicLibrary` (#663, #1077).
      const candidateSideModules = [];
      const seenSideKeys = new Set();
      const collectSideModule = (rawEntry) => {
        const entryUrl = extractSideModuleEntryUrl(rawEntry);
        if (!entryUrl) {
          return;
        }
        const key = (extractWasmBasename(entryUrl) || entryUrl).toLowerCase();
        if (!key || seenSideKeys.has(key) || coordinatorSharedWasmModules.hasModule(key)) {
          return;
        }
        seenSideKeys.add(key);
        candidateSideModules.push(entryUrl);
      };
      if (Array.isArray(configuredDynamicLibraries)) {
        for (let i = 0; i < configuredDynamicLibraries.length; i += 1) {
          collectSideModule(configuredDynamicLibraries[i]);
        }
      }
      if (Array.isArray(configuredSideModuleUrls)) {
        for (let i = 0; i < configuredSideModuleUrls.length; i += 1) {
          collectSideModule(configuredSideModuleUrls[i]);
        }
      }
      if (manifestSummary && Array.isArray(manifestSummary.sideModules)) {
        for (let i = 0; i < manifestSummary.sideModules.length; i += 1) {
          collectSideModule(manifestSummary.sideModules[i]);
        }
      }

      const resolvedRuntimeUrlForSide = resolveRuntimeScriptUrl(
        manifestSummary && manifestSummary.runtimeScriptUrl
          ? resolveSideModuleUrl(manifestSummary.runtimeScriptUrl, DEFAULT_RUNTIME_SCRIPT_RELATIVE)
          : undefined,
        self.location && typeof self.location.href === 'string' ? self.location.href : '',
      );
      if (
        candidateSideModules.length > 0 &&
        typeof fetch === 'function' &&
        typeof WebAssembly !== 'undefined' &&
        typeof WebAssembly.compile === 'function'
      ) {
        const beforeStreamingCount = toNonNegativeInt(
          getWasmMemoryTelemetry().streamingCompiles,
          0,
        );
        try {
          // Compile side modules sequentially (one at a time) so fallback ArrayBuffer paths never
          // allocate multiple 800+ MiB wire buffers concurrently (#1077, #2419).
          if (typeof coordinatorSharedWasmModules.compileAndShare === 'function') {
            for (let i = 0; i < candidateSideModules.length; i += 1) {
              const entryUrl = candidateSideModules[i];
              const resolvedUrl = resolveSideModuleUrl(entryUrl, resolvedRuntimeUrlForSide);
              await coordinatorSharedWasmModules.compileAndShare(entryUrl, resolvedUrl, {
                fetchFn: fetch,
                reportFn: report,
              });
            }
          } else {
            await coordinatorSharedWasmModules.precompileSideModules(candidateSideModules, {
              fetchFn: fetch,
              reportFn: report,
              resolveUrl: (u) => resolveSideModuleUrl(u, resolvedRuntimeUrlForSide),
            });
          }
          const afterStreamingCount = toNonNegativeInt(
            getWasmMemoryTelemetry().streamingCompiles,
            0,
          );
          if (afterStreamingCount > beforeStreamingCount) {
            coordinatorStreamingCompiledSideModules += afterStreamingCount - beforeStreamingCount;
            if (
              loaderWasmImportsApi &&
              typeof loaderWasmImportsApi.recordStreamingSideModuleCompile === 'function'
            ) {
              loaderWasmImportsApi.recordStreamingSideModuleCompile(
                afterStreamingCount - beforeStreamingCount,
              );
            }
          }
        } catch (precompileErr) {
          report(
            `side-module streaming precompile skipped (falling back to Emscripten loader): ${precompileErr}`,
          );
        }
      }

      restoreCoordinatorSharedModuleShim();
      activeCoordinatorSharedModuleShimRestore = installCoordinatorSharedWasmGuard(self, {
        resolveSharedModule: (urlOrName) => {
          const mod = coordinatorSharedWasmModules.getModule(urlOrName);
          if (mod) { _ptTel.hits += 1; emitPthreadTelemetry(false); }
          return mod;
        },
        onSharedModuleMiss: () => { _ptTel.misses += 1; emitPthreadTelemetry(false); },
        onModuleCompiled: (urlOrName, compiledMod, meta) => {
          const base = extractWasmBasename(urlOrName);
          if (base && GUEST_SIDE_MODULE_BASENAME_RE.test(base)) {
            const wasCached = coordinatorSharedWasmModules.hasModule(base);
            coordinatorSharedWasmModules.setModule(base, compiledMod);
            if (meta && meta.streaming === true) {
              coordinatorStreamingCompiledSideModules += 1;
            }
            if (!wasCached) {
              broadcastSharedModuleToActivePthreads(base, compiledMod);
            }
          }
        },
      });

      let preloadedBcpackBytes = pendingBcpackTablesBytes;
      pendingBcpackTablesBytes = null;
      if (!preloadedBcpackBytes && typeof configuredBcpackTables === 'string' && configuredBcpackTables.length > 0 && typeof fetch === 'function') {
        const fetchedBcpack = await fetchBcpackTablesBuffer(configuredBcpackTables, { fetchFn: fetch });
        if (fetchedBcpack.ok && fetchedBcpack.bytes) preloadedBcpackBytes = fetchedBcpack.bytes;
        else report(formatBcpackWarning('fetch', configuredBcpackTables, fetchedBcpack));
      }

      const runtimeOptions = {
        onFirstPresent: () => {
          coordinatorFirstPresentEmitted = true;
        },
        onExit: (status) => {
          preloadedBcpackBytes = null;
          pendingBcpackTablesBytes = null;
          const relaunch = guestRelaunchPayload(status);
          if (relaunch) {
            postProgress(relaunch);
          }
          restoreCoordinatorSharedModuleShim();
          coordinatorPthreadPool.closeTxPorts();
          resetPthreadTelemetryEmitter();
          coordinatorActivePthreadWorkers.clear();
          coordinatorSharedWasmModules.clear();
          coordinatorAudioBridge.clearPending();
          if (audioWorker) {
            resetAttachedRuntimeAudioRing(audioWorker);
          }
          releasePreloadedWireBytes();
          activeCoordinatorRuntimeModule = null;
          activeCoordinatorModuleConfig = null;
        },
        onAbort: (what) => {
          try { const fct = globalThis.PlayGta6FaultContextTable, line = fct && fct.wasmTrapFaultRecordLine(activeCoordinatorRuntimeModule, String(what), threadStateTable && threadStateTable.ptr); if (line) recordCoordinatorFaultRecord(null, { rawLine: line }); } catch {}
          preloadedBcpackBytes = null;
          pendingBcpackTablesBytes = null;
          if (
            activeCoordinatorPipelineDumpSyncer &&
            typeof activeCoordinatorPipelineDumpSyncer.stop === 'function'
          ) {
            try {
              const p = activeCoordinatorPipelineDumpSyncer.stop();
              if (p && typeof p.catch === 'function') {
                p.catch(() => {});
              }
            } catch {
              // Ignore dump flush errors during abort teardown.
            }
          }
          restoreCoordinatorSharedModuleShim();
          coordinatorPthreadPool.closeTxPorts();
          resetPthreadTelemetryEmitter();
          coordinatorActivePthreadWorkers.clear();
          coordinatorSharedWasmModules.clear();
          coordinatorAudioBridge.clearPending();
          if (audioWorker) {
            resetAttachedRuntimeAudioRing(audioWorker);
          }
          releasePreloadedWireBytes();
          activeCoordinatorRuntimeModule = null;
          activeCoordinatorModuleConfig = null;
          postProgress({ error: `runtime abort: ${what}` });
        },
        getAudioWorker: () => audioWorker,
        isAudioWorkerReady: () => audioWorkerReady,
        onWasmError: (err) => {
          postProgress({ error: `runtime wasm: ${err}` });
        },
      };
      if (pendingPreloadedWasmBinary) {
        runtimeOptions.wasmBinary = pendingPreloadedWasmBinary;
        pendingPreloadedWasmBinary = null;
      }
      const precompiledSharedModules = coordinatorSharedWasmModules.getSharedModulesArray();
      if (precompiledSharedModules.length > 0) {
        runtimeOptions.sharedModules = precompiledSharedModules;
      }
      if (manifestSummary) {
        runtimeOptions.guestManifest = manifestSummary;
      }
      if (configuredSideModuleUrls) {
        runtimeOptions.sideModuleUrls = configuredSideModuleUrls;
      }
      if (configuredDynamicLibraries) {
        runtimeOptions.dynamicLibraries = configuredDynamicLibraries;
      }
      if (configuredDumpPipelines !== undefined) {
        runtimeOptions.dumpPipelines = configuredDumpPipelines;
      }
      if (configuredDumpDir !== undefined) {
        runtimeOptions.dumpDir = configuredDumpDir;
      }
      if (configuredDumpEndpoint !== undefined) {
        runtimeOptions.dumpEndpoint = configuredDumpEndpoint;
      }
      if (configuredDumpIntervalMs !== undefined) {
        runtimeOptions.dumpIntervalMs = configuredDumpIntervalMs;
      }
      if (configuredDumpMaxConcurrentUploads !== undefined) {
        runtimeOptions.dumpMaxConcurrentUploads = configuredDumpMaxConcurrentUploads;
      }
      if (activeCoordinatorPipelineDumpSyncer) {
        try {
          activeCoordinatorPipelineDumpSyncer.stop().catch(() => {});
        } catch {
          // Ignore teardown errors from a previous runtime boot.
        }
        activeCoordinatorPipelineDumpSyncer = null;
      }
      if (activeCoordinatorSaveSyncController) {
        try {
          activeCoordinatorSaveSyncController.stop().catch(() => {});
        } catch {
          // Ignore save sync teardown errors from a previous runtime boot.
        }
        activeCoordinatorSaveSyncController = null;
      }
      if (activeCoordinatorModuleConfig) {
        try {
          if (typeof activeCoordinatorModuleConfig.destroy === 'function') {
            activeCoordinatorModuleConfig.destroy();
          } else if (typeof activeCoordinatorModuleConfig.resetAudioRingAttachment === 'function') {
            activeCoordinatorModuleConfig.resetAudioRingAttachment();
          }
        } catch {
          // Ignore teardown errors from a previous runtime boot.
        }
        activeCoordinatorModuleConfig = null;
      }
      const moduleConfig = createRuntimeModuleOptions(runtimeOptions);
      if (gpuBudgetPolicyApi) {
        const budgetRes = gpuBudgetPolicyApi.resolveGpuBudgetMb({ queryGpuBudgetMb: configuredGpuBudgetMb, perfProfile: configuredPerfProfile, ramProfile: configuredRamProfile, deviceMemoryGb: configuredDeviceMemoryGb, adapterLimits: lastGpuAdapterLimits, gpuAdapter: lastGpuAdapterInfo });
        const budgetArg = gpuBudgetPolicyApi.buildGpuBudgetRuntimeArg(budgetRes);
        if (budgetArg) moduleConfig.arguments = Array.isArray(moduleConfig.arguments) ? [...moduleConfig.arguments, budgetArg] : [budgetArg];
      }
      const loadPreloadedBcpack = (mod) => {
        if (!preloadedBcpackBytes) return;
        const bytes = preloadedBcpackBytes; preloadedBcpackBytes = null;
        const res = loadBcpackTablesIntoWasmModule(mod, bytes);
        if (!res || !res.ok) report(formatBcpackWarning('load', configuredBcpackTables, res));
      };
      if (preloadedBcpackBytes && Array.isArray(moduleConfig.preRun)) moduleConfig.preRun.push(loadPreloadedBcpack);
      // Drop wire-byte references from the temporary runtimeOptions object immediately so this
      // async frame retains zero raw ArrayBuffers while Emscripten initializes.
      runtimeOptions.wasmBinary = null;
      runtimeOptions.sharedModules = null;
      activeCoordinatorModuleConfig = moduleConfig;
      if (typeof moduleConfig.getPipelineDumpSyncer === 'function') {
        activeCoordinatorPipelineDumpSyncer = moduleConfig.getPipelineDumpSyncer();
      }
      if (typeof moduleConfig.getSaveSyncController === 'function') {
        activeCoordinatorSaveSyncController = moduleConfig.getSaveSyncController();
      }
      if (typeof moduleConfig.getSideModuleProgress === 'function') {
        activeSideModuleProgressGetter = moduleConfig.getSideModuleProgress;
      }
      if (activeCoordinatorInputBridge) {
        try {
          activeCoordinatorInputBridge.stop();
        } catch {
          // Ignore teardown errors from a previous runtime boot.
        }
        activeCoordinatorInputBridge = null;
      }
      loaderMark('runtime_module.create_start');
      const runtimeMod = await self.createRuntimeModule(moduleConfig);
      loaderMark('runtime_module.create_end');
      activeCoordinatorRuntimeModule = runtimeMod;
      if (preloadedBcpackBytes) loadPreloadedBcpack(runtimeMod);
      // Scrub any Emscripten Module wire-byte caches (wasmBinary, preloadedImages, sharedModulesByName)
      // and any leftover staging buffers immediately after runtime boot completes (#2391).
      releasePreloadedWireBytes();
      if (typeof moduleConfig.attachGuestMemory === 'function') {
        moduleConfig.attachGuestMemory(runtimeMod);
      }
      startWasmLinearMemoryHeartbeat();
      attachThreadStateTable(runtimeMod);
      if (typeof moduleConfig.attachSaveSyncController === 'function') {
        moduleConfig.attachSaveSyncController(runtimeMod);
      }
      if (typeof moduleConfig.attachInputBridge === 'function') {
        const attached = moduleConfig.attachInputBridge(runtimeMod);
        if (attached && attached.active) {
          activeCoordinatorInputBridge = attached;
        }
      } else if (typeof moduleConfig.getInputBridge === 'function') {
        const existing = moduleConfig.getInputBridge();
        if (existing && existing.active) {
          activeCoordinatorInputBridge = existing;
        }
      }
      if (typeof moduleConfig.attachAudioRing === 'function') {
        moduleConfig.attachAudioRing(runtimeMod);
      }
    }
  } catch (err) {
    emitWasmLinearMemoryTelemetry(true);
    restoreCoordinatorSharedModuleShim();
    // W371 / #2391 (#1077): Release any unconsumed preloaded wire bytes on boot failure so nothing leaks.
    releasePreloadedWireBytes();
    postProgress({ error: `runtime boot: ${err}` });
  }
}

if (typeof self !== 'undefined') {
  const OriginalWorker =
    typeof self.Worker === 'function'
      ? self.Worker
      : typeof Worker === 'function'
        ? Worker
        : null;
  if (OriginalWorker) {
    coordinatorRawWorkerPostMessage =
      OriginalWorker.prototype && typeof OriginalWorker.prototype.postMessage === 'function'
        ? OriginalWorker.prototype.postMessage
        : null;
    const proxyBundle = installPthreadWorkerProxy({
      WorkerCtor: OriginalWorker,
      coordinator: coordinatorPthreadPool,
      getRedirectHref: () => (self.location && typeof self.location.href === 'string' ? self.location.href : ''),
    });
    const BaseWrappedWorker = proxyBundle ? proxyBundle.WrappedWorker : null;
    const WrappedWorker = BaseWrappedWorker
      ? new Proxy(BaseWrappedWorker, {
          construct(target, args, newTarget) {
            const instance = Reflect.construct(target, args, newTarget === WrappedWorker ? target : newTarget);
            const workerOpts = args.length >= 2 ? args[1] : undefined;
            if (instance && workerOpts && typeof workerOpts === 'object' && isEmscriptenPthreadWorkerName(workerOpts.name)) {
              const workerName = workerOpts.name;
              coordinatorActivePthreadWorkers.add(instance);
              if (coordinatorSharedWasmModules.size > 0) {
                const mods = coordinatorSharedWasmModules.getSharedModulesArray();
                if (mods.length > 0) {
                  postControlMessageToPthreadWorker(instance, {
                    __playgta6_shared_modules: mods,
                    __playgta6_shared_module_names: coordinatorSharedWasmModules.getSharedModuleNames(),
                  });
                }
              }
              if (typeof instance.addEventListener === 'function') {
                const onDiagErr = (ev) => {
                  coordinatorActivePthreadWorkers.delete(instance);
                  const wasmMemBytes = readCoordinatorWasmLinearMemoryBytes();
                  const formatted = formatPthreadWorkerErrorEvent(ev, workerName, {
                    sharedModuleCount: coordinatorSharedWasmModules.size,
                    pthreadActiveCount: coordinatorPthreadPool.getTelemetry().pthreadActiveCount,
                    wasmMemoryBytes: wasmMemBytes,
                  });
                  emitWasmLinearMemoryTelemetry(true, wasmMemBytes);
                  emitFaultRecordConsoleError(formatted.formatted);
                  postProgress({ error: formatted.formatted, pthreadError: formatted });
                };
                try { instance.addEventListener('error', onDiagErr, { once: true }); }
                catch { try { instance.addEventListener('error', onDiagErr); } catch {} }
              }
              if (typeof instance.terminate === 'function') {
                const prevTerm = instance.terminate;
                try {
                  instance.terminate = function wrappedPthreadTerm() {
                    coordinatorActivePthreadWorkers.delete(instance);
                    return prevTerm.apply(instance, arguments);
                  };
                } catch {}
              }
            }
            return instance;
          },
        })
      : null;
    if (WrappedWorker) {
      try {
        self.Worker = WrappedWorker;
      } catch {
        // Ignore if self.Worker is non-writable in a custom harness.
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis !== self &&
        globalThis.Worker === OriginalWorker
      ) {
        try {
          globalThis.Worker = WrappedWorker;
        } catch {
          // Ignore if globalThis.Worker is non-writable.
        }
      }
    }
  }

  const postToMain =
    typeof self.postMessage === 'function' ? (payload) => self.postMessage(payload) : null;
  coordinatorPostToMain = postToMain;
  if (loaderMarksApi) {
    loaderMarksApi.configure({ send: (payload) => (postToMain ? postToMain(payload) : postProgress(payload)) });
  }

  const wgpuPthreadChannel =
    typeof BroadcastChannel === 'function'
      ? tryOpenBroadcastChannel(BroadcastChannel, PTHREAD_WGPU_CHANNEL_NAME)
      : null;
  const httpfsSabChannel =
    typeof BroadcastChannel === 'function'
      ? tryOpenBroadcastChannel(BroadcastChannel, PTHREAD_HTTPFS_SAB_CHANNEL_NAME)
      : null;

  const pickBroadcastHttpfsLane = () => {
    if (Array.isArray(httpfsMailboxSabs) && httpfsMailboxSabs.length > 0) {
      const idx = nextHttpfsBroadcastLane % httpfsMailboxSabs.length;
      nextHttpfsBroadcastLane += 1;
      return { sab: httpfsMailboxSabs[idx] || httpfsMailboxSab, lane: idx };
    }
    return { sab: httpfsMailboxSab, lane: 0 };
  };

  const broadcastHttpfsSab = (assignedLaneSab, assignedLaneIndex) => {
    const laneSab = assignedLaneSab || httpfsMailboxSab;
    if (
      !httpfsSabChannel ||
      !laneSab ||
      typeof httpfsSabChannel.postMessage !== 'function'
    ) {
      return;
    }
    try {
      const payload = { type: 'httpfs-sab', sab: laneSab };
      if (Array.isArray(httpfsMailboxSabs) && httpfsMailboxSabs.length > 0) {
        payload.sabs = httpfsMailboxSabs.slice();
        const lane = typeof assignedLaneIndex === 'number' && Number.isFinite(assignedLaneIndex)
          ? Math.floor(assignedLaneIndex) : httpfsMailboxSabs.indexOf(laneSab);
        if (lane >= 0) payload.lane = lane;
      }
      httpfsSabChannel.postMessage(payload);
    } catch {
      // Some runtimes reject SharedArrayBuffer over BroadcastChannel; degrade safely.
    }
  };

  if (wgpuPthreadChannel) {
    wgpuPthreadChannel.onmessage = (ev) => {
      handlePthreadWgpuSubmit(ev && ev.data);
    };
  }

  if (httpfsSabChannel) {
    httpfsSabChannel.onmessage = (ev) => {
      const msg = ev && ev.data;
      if (msg && msg.type === 'request-httpfs-sab') {
        const picked = pickBroadcastHttpfsLane();
        broadcastHttpfsSab(picked.sab, picked.lane);
      }
    };
  }

  self.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === 'release-preloaded-wire-bytes' || msg.releasePreloadedWireBytes === true) {
      const rel = releasePreloadedWireBytes();
      if (postToMain) {
        const payload = Object.assign(
          { type: 'preloaded-wire-bytes-released' },
          rel,
          { memoryStats: getLoaderMemoryStats(), timestamp: Date.now() },
        );
        if (msg.id !== undefined) {
          payload.id = msg.id;
        }
        try {
          postToMain(payload);
        } catch {
          // Non-fatal wire-release reply failure.
        }
      }
      return;
    }
    if (msg.type === 'request-loader-status' || msg.type === 'request-pthread-telemetry') {
      if (ioWorker && typeof ioWorker.postMessage === 'function') {
        try {
          ioWorker.postMessage({ stats: true });
        } catch {
          // Non-fatal io_worker stats refresh failure.
        }
      }
      if (postToMain) {
        const payload = Object.assign({ type: 'loader-status' }, getLoaderStatus(), {
          timestamp: Date.now(),
        });
        if (msg.id !== undefined) {
          payload.id = msg.id;
        }
        try {
          postToMain(payload);
        } catch {
          // Non-fatal status reply failure.
        }
      }
      return;
    }
    if (msg.type === 'request-io-stats') {
      if (ioWorker && typeof ioWorker.postMessage === 'function') {
        const ioReq = { stats: true };
        if (msg.id !== undefined) {
          ioReq.id = msg.id;
        }
        try {
          ioWorker.postMessage(ioReq);
        } catch {
          // Non-fatal io_worker stats query failure.
        }
      } else if (postToMain) {
        const snapshot = buildCoordinatorIoWorkerStats();
        const payload = {
          type: 'io-stats',
          mailboxAttached: snapshot.mailboxAttached,
          mailboxLanes: snapshot.mailboxLanes,
          ioWorkerStats: snapshot,
          stats: snapshot,
          timestamp: Date.now(),
        };
        if (msg.id !== undefined) {
          payload.id = msg.id;
        }
        try {
          postToMain(payload);
        } catch {
          // Non-fatal io-stats reply failure.
        }
      }
      return;
    }
    if (
      msg.type === FLUSH_PIPELINE_DUMPS_MESSAGE_TYPE ||
      msg.type === FLUSH_PIPELINE_DUMP_MESSAGE_TYPE ||
      msg.flushPipelineDumps === true ||
      msg.flushPipelineDump === true
    ) {
      Promise.resolve(flushActiveCoordinatorPipelineDumps({ snapshotFiles: true }))
        .then((stats) => {
          if (postToMain) {
            const payload = {
              type: PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE,
              ok: true,
              stats,
              timestamp: Date.now(),
            };
            if (msg.id !== undefined) {
              payload.id = msg.id;
            }
            try {
              postToMain(payload);
            } catch {
              // Non-fatal dump flush reply failure.
            }
          }
        })
        .catch((err) => {
          if (postToMain) {
            const payload = {
              type: PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE,
              ok: false,
              error: String(err),
              timestamp: Date.now(),
            };
            if (msg.id !== undefined) {
              payload.id = msg.id;
            }
            try {
              postToMain(payload);
            } catch {
              // Non-fatal dump flush error reply failure.
            }
          }
        });
      return;
    }
    if (
      msg.type === FLUSH_USERDATA_MESSAGE_TYPE ||
      msg.flushUserdata === true
    ) {
      Promise.resolve(flushActiveCoordinatorUserdata())
        .then((stats) => {
          if (postToMain) {
            const payload = {
              type: USERDATA_FLUSHED_MESSAGE_TYPE,
              ok: true,
              stats,
              timestamp: Date.now(),
            };
            if (msg.id !== undefined) {
              payload.id = msg.id;
            }
            try {
              postToMain(payload);
            } catch {
              // Non-fatal userdata flush reply failure.
            }
          }
        })
        .catch((err) => {
          if (postToMain) {
            const payload = {
              type: USERDATA_FLUSHED_MESSAGE_TYPE,
              ok: false,
              error: String(err),
              timestamp: Date.now(),
            };
            if (msg.id !== undefined) {
              payload.id = msg.id;
            }
            try {
              postToMain(payload);
            } catch {
              // Non-fatal userdata flush error reply failure.
            }
          }
        });
      return;
    }
    if (msg.type === 'load-bcpack-tables') {
      const res = loadBcpackTablesIntoWasmModule(
        activeCoordinatorRuntimeModule,
        msg.buffer !== undefined ? msg.buffer : msg.bytes !== undefined ? msg.bytes : null,
      );
      if (!res || !res.ok) report(formatBcpackWarning('load', configuredBcpackTables, res));
      if (msg.buffer !== undefined && isWritableOwnProp(msg, 'buffer')) msg.buffer = null;
      if (msg.bytes !== undefined && isWritableOwnProp(msg, 'bytes')) msg.bytes = null;
      if (postToMain) {
        const payload = Object.assign({ type: 'bcpack-tables-loaded' }, res, {
          timestamp: Date.now(),
        });
        if (msg.id !== undefined) {
          payload.id = msg.id;
        }
        try {
          postToMain(payload);
        } catch {
          // Non-fatal reply failure.
        }
      }
      return;
    }
    if (msg.type === 'request-last-fault-record') {
      if (postToMain) {
        const payload = {
          type: FAULT_RECORD_MESSAGE_TYPE,
          faultRecord: getLastFaultRecord(),
          rawLine: lastCoordinatorFaultRecordLine,
          timestamp: Date.now(),
        };
        if (msg.id !== undefined) {
          payload.id = msg.id;
        }
        try {
          postToMain(payload);
        } catch {
          // Non-fatal fault-record query reply failure.
        }
      }
      return;
    }
    if (msg.type === 'request-gpu-telemetry') {
      emitWasmLinearMemoryTelemetry(true);
      if (gpuWorker && typeof gpuWorker.postMessage === 'function') {
        const statsReq = { stats: true };
        if (msg.id !== undefined) {
          statsReq.id = msg.id;
        }
        gpuWorker.postMessage(statsReq);
        if (msg.includeMissingShaders !== false) {
          const missingReq = { missingShaders: true };
          if (msg.id !== undefined) {
            missingReq.id = msg.id;
          }
          if (msg.limit !== undefined) {
            missingReq.limit = msg.limit;
          }
          gpuWorker.postMessage(missingReq);
        }
      }
      if (ioWorker && typeof ioWorker.postMessage === 'function') {
        try {
          ioWorker.postMessage({ stats: true });
        } catch {
          // Non-fatal io_worker stats poll failure.
        }
      }
      return;
    }
    if (msg.resize && gpuWorker) {
      const resizePayload = { resize: true, width: msg.width, height: msg.height };
      if (
        typeof msg.devicePixelRatio === 'number' &&
        Number.isFinite(msg.devicePixelRatio) &&
        msg.devicePixelRatio > 0
      ) {
        resizePayload.devicePixelRatio = msg.devicePixelRatio;
      }
      gpuWorker.postMessage(resizePayload);
      return;
    }
    if (
      (msg.attachRing || msg.drainRing || msg.type === 'attach-ring' || msg.type === 'drain-ring') &&
      gpuWorker && typeof gpuWorker.postMessage === 'function'
    ) {
      if ((msg.attachRing || msg.type === 'attach-ring') && isSharedArrayBuffer(msg.ringSab)) {
        const extProd = createSabGpuRingProducer(msg.ringSab, msg.lockSab || null);
        if (extProd) { coordinatorGpuRingSab = msg.ringSab; coordinatorGpuRingLockSab = msg.lockSab || null; coordinatorGpuRing = extProd; }
      }
      attachActiveCoordinatorGuestMemory();
      gpuWorker.postMessage(msg);
      return;
    }

    if (!msg.canvas) {
      if (msg.type === 'audio-teardown') { teardownCoordinatorAudioWorker({ sendStop: true, terminate: true, destroyBridge: false }); return; }
      if (msg.type === 'teardown' || msg.type === 'destroy') {
        stopWasmLinearMemoryHeartbeat(); restoreCoordinatorSharedModuleShim(); resetGpuPresentBackpressure({ resetCounters: true }); shutdownCoordinatorGpuRing();
        if (activeCoordinatorPipelineDumpSyncer) { try { activeCoordinatorPipelineDumpSyncer.stop().catch(() => {}); } catch {} activeCoordinatorPipelineDumpSyncer = null; }
        if (activeCoordinatorSaveSyncController) { try { activeCoordinatorSaveSyncController.stop().catch(() => {}); } catch {} activeCoordinatorSaveSyncController = null; }
        coordinatorPthreadPool.closeTxPorts(); coordinatorActivePthreadWorkers.clear(); releasePreloadedWireBytes(); resetPthreadTelemetryEmitter(); coordinatorSharedWasmModules.clear();
        if (activeCoordinatorInputBridge) { try { activeCoordinatorInputBridge.stop(); } catch {} activeCoordinatorInputBridge = null; }
        if (activeCoordinatorModuleConfig) {
          try { if (typeof activeCoordinatorModuleConfig.destroy === 'function') activeCoordinatorModuleConfig.destroy(); else if (typeof activeCoordinatorModuleConfig.resetAudioRingAttachment === 'function') activeCoordinatorModuleConfig.resetAudioRingAttachment(); } catch {}
        }
        activeCoordinatorRuntimeModule = null; activeCoordinatorModuleConfig = null; configuredBcpackTables = null; pendingBcpackTablesBytes = null; configuredGpuBudgetMb = null; configuredPerfProfile = null; configuredRamProfile = null; configuredDeviceMemoryGb = 0; lastGpuAdapterInfo = null; lastGpuAdapterLimits = null;
        safeDestroyHttpfsClient(httpfsClient); httpfsClient = null; httpfsMailboxSab = null; httpfsMailboxSabs = []; nextHttpfsBroadcastLane = 0;
        ioWorkerMailboxAttached = false; ioWorkerMailboxLanes = 0; lastIoWorkerStats = null; lastIoStatsPollMs = 0;
        teardownCoordinatorAudioWorker({ sendStop: true, terminate: true, destroyBridge: msg.type === 'destroy' });
        return;
      }
      if (isAudioContextStateMessage(msg)) { coordinatorAudioBridge.handleAudioContextState(msg); return; }
      if (isAudioRingSabMessage(msg)) { coordinatorAudioBridge.handleAttachRingSab(msg); return; }
      return;
    }
    resetLastFaultRecord(); stopWasmLinearMemoryHeartbeat(); restoreCoordinatorSharedModuleShim(); shutdownCoordinatorGpuRing();
    resetGpuPresentBackpressure({ resetCounters: true, maxInFlightPresents: msg.maxInFlightPresents !== undefined ? msg.maxInFlightPresents : DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS });
    coordinatorPthreadPool.closeTxPorts(); resetPthreadTelemetryEmitter();
    if (activeCoordinatorInputBridge) { try { activeCoordinatorInputBridge.stop(); } catch {} activeCoordinatorInputBridge = null; }
    if (activeCoordinatorModuleConfig) {
      try { if (typeof activeCoordinatorModuleConfig.destroy === 'function') activeCoordinatorModuleConfig.destroy(); else if (typeof activeCoordinatorModuleConfig.resetAudioRingAttachment === 'function') activeCoordinatorModuleConfig.resetAudioRingAttachment(); } catch {}
    }
    activeCoordinatorRuntimeModule = null; activeCoordinatorModuleConfig = null;
    if (audioWorker) teardownCoordinatorAudioWorker({ sendStop: true, terminate: true, destroyBridge: false }); else audioWorkerReady = false;
    if (activeCoordinatorPipelineDumpSyncer) { try { activeCoordinatorPipelineDumpSyncer.stop().catch(() => {}); } catch {} activeCoordinatorPipelineDumpSyncer = null; }
    if (activeCoordinatorSaveSyncController) { try { activeCoordinatorSaveSyncController.stop().catch(() => {}); } catch {} activeCoordinatorSaveSyncController = null; }
    inputSab = msg.inputSab || null;
    configuredDumpPipelines = typeof msg.dumpPipelines === 'boolean' ? msg.dumpPipelines : undefined;
    configuredDumpDir = typeof msg.dumpDir === 'string' ? msg.dumpDir : undefined;
    configuredDumpEndpoint = typeof msg.dumpEndpoint === 'string' ? msg.dumpEndpoint : undefined;
    configuredDumpIntervalMs = typeof msg.dumpIntervalMs === 'number' ? msg.dumpIntervalMs : undefined;
    configuredDumpMaxConcurrentUploads = typeof msg.dumpMaxConcurrentUploads === 'number' ? msg.dumpMaxConcurrentUploads : undefined;
    configuredBcpackTables = parseBcpackTablesConfig(msg.bcpackTables);
    pendingBcpackTablesBytes = coerceBcpackBytes(msg.bcpackTablesBuffer);
    if (msg.bcpackTablesBuffer !== undefined && isWritableOwnProp(msg, 'bcpackTablesBuffer')) msg.bcpackTablesBuffer = null;
    configuredSideModuleUrls = Array.isArray(msg.sideModuleUrls) ? msg.sideModuleUrls : null;
    configuredDynamicLibraries = Array.isArray(msg.dynamicLibraries) ? msg.dynamicLibraries : null;
    configuredGuestManifest = msg.guestManifest !== undefined ? msg.guestManifest : msg.manifest !== undefined ? msg.manifest : null;
    configuredGuestManifestUrl = typeof msg.guestManifestUrl === 'string' && msg.guestManifestUrl.trim().length > 0 ? msg.guestManifestUrl.trim() : null;
    configuredMaxConcurrentPthreadLoads = toOptionalNonNegativeInt(msg.maxConcurrentPthreadLoads);
    if (configuredMaxConcurrentPthreadLoads !== null) coordinatorPthreadPool.setMaxConcurrentPthreadLoads(configuredMaxConcurrentPthreadLoads);
    configuredGpuBudgetMb = msg.gpuBudgetMb !== undefined ? msg.gpuBudgetMb : null; configuredPerfProfile = msg.perfProfile !== undefined ? msg.perfProfile : null; configuredRamProfile = msg.ramProfile !== undefined ? msg.ramProfile : msg.memoryProfile !== undefined ? msg.memoryProfile : null; lastGpuAdapterInfo = null; lastGpuAdapterLimits = null;
    configuredDeviceMemoryGb = typeof msg.deviceMemoryGb === 'number' ? msg.deviceMemoryGb : typeof msg.deviceMemory === 'number' ? msg.deviceMemory : (typeof self !== 'undefined' && self.navigator && typeof self.navigator.deviceMemory === 'number' ? self.navigator.deviceMemory : 0);
    if (msg.disableGpuRing !== true) {
      const ringReqCap = isPowerOfTwoInt(msg.gpuRingCapacityBytes) ? msg.gpuRingCapacityBytes : (gpuBudgetPolicyApi ? gpuBudgetPolicyApi.resolveGpuRingCapacityBytes({ queryGpuRingMb: msg.gpuRingMb, perfProfile: configuredPerfProfile, ramProfile: configuredRamProfile, deviceMemoryGb: configuredDeviceMemoryGb }) : undefined);
      const allocGpuRing = gpuBudgetPolicyApi ? gpuBudgetPolicyApi.allocateGpuRingSab(initGpuRingSab, ringReqCap) : initGpuRingSab(ringReqCap);
      if (allocGpuRing) {
        coordinatorGpuRingSab = allocGpuRing.sab; coordinatorGpuRingLockSab = allocGpuRing.lockSab;
        coordinatorGpuRing = allocGpuRing.producer; coordinatorGpuRingAttached = false;
      }
    }

    safeDestroyHttpfsClient(httpfsClient);
    const requestedHttpfsMailboxLanes =
      msg.httpfsMailboxLanes !== undefined
        ? msg.httpfsMailboxLanes
        : DEFAULT_HTTPFS_MAILBOX_LANES;
    const allocatedMailboxPool = allocateHttpfsMailboxPool(
      requestedHttpfsMailboxLanes,
      httpfsMailboxApi,
    );
    httpfsMailboxSabs = allocatedMailboxPool.sabs;
    httpfsMailboxSab = allocatedMailboxPool.sab;
    nextHttpfsBroadcastLane = 0;
    ioWorkerMailboxAttached = false;
    ioWorkerMailboxLanes = 0;
    lastIoWorkerStats = null;
    lastIoStatsPollMs = 0;
    if (typeof coordinatorPthreadPool.resetHttpfsLaneCursor === 'function') {
      coordinatorPthreadPool.resetHttpfsLaneCursor();
    }
    const createdCoordinatorHttpfs = httpfsMailboxSab && httpfsMailboxApi
      ? createHttpfsClientForMailbox(httpfsMailboxApi, httpfsMailboxSab, httpfsMailboxSabs.length > 1 ? httpfsMailboxSabs : null, 0)
      : { client: null };
    if (createdCoordinatorHttpfs.client) {
      httpfsClient = createdCoordinatorHttpfs.client;
      broadcastHttpfsSab(httpfsMailboxSab, 0);
    } else {
      httpfsMailboxSabs = [];
      httpfsMailboxSab = null;
      httpfsClient = null;
    }

    ioWorker = new Worker('./workers/io_worker.js');
    gpuWorker = new Worker('./workers/wgpu_worker.js');
    audioWorker = new Worker('./workers/audio_worker.js');

    let readyCount = 0;
    const onWorkerReady = (name, detail) => {
      report(`${name} ready${detail ? ` (${detail})` : ''}`);
      if (++readyCount === 3) {
        tryBootWasmRuntime();
      }
    };

    ioWorker.onmessage = (e) => {
      handleIoWorkerMessage(e && e.data, {
        onWorkerReady,
        postToMain,
        postProgress,
        requestStats: () => {
          if (ioWorker && typeof ioWorker.postMessage === 'function') {
            ioWorker.postMessage({ stats: true });
          }
        },
      });
    };
    gpuWorker.onerror = () => {
      shutdownCoordinatorGpuRing();
      resetGpuPresentBackpressure();
    };
    gpuWorker.onmessage = (e) => {
      const data = e && e.data;
      if (!data || typeof data !== 'object') return;
      if (data.type === PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER) {
        handleRecycledCmdBuffer(data.cmdBuffer);
        return;
      }
      if (
        prewarmBridgeApi &&
        data.type === prewarmBridgeApi.PREWARM_MSG_RESULT &&
        activeCoordinatorModuleConfig &&
        typeof activeCoordinatorModuleConfig.handlePrewarmMessage === 'function'
      ) {
        activeCoordinatorModuleConfig.handlePrewarmMessage(data);
        return;
      }
      if (data.ready) {
        lastGpuAdapterInfo = data.gpuAdapter || data.adapter || null; lastGpuAdapterLimits = data.adapterLimits && typeof data.adapterLimits === 'object' ? data.adapterLimits : null;
        resetGpuPresentBackpressure();
        attachActiveCoordinatorGuestMemory();
        onWorkerReady('wgpu_worker', data.adapter);
        return;
      }
      ackGpuPresentFromWorkerMessage(data);
      if (data.type === 'gpu-present-ack') {
        return;
      }
      if (data.ringAttached) {
        attachActiveCoordinatorGuestMemory();
        if (coordinatorGpuRingSab) {
          coordinatorGpuRingAttached = true;
          if (typeof coordinatorPthreadPool.broadcastGpuRing === 'function') {
            coordinatorPthreadPool.broadcastGpuRing(coordinatorGpuRingSab, coordinatorGpuRingLockSab);
          }
          if (activeCoordinatorModuleConfig && activeCoordinatorModuleConfig.hostImports && typeof activeCoordinatorModuleConfig.hostImports.setGpuRing === 'function') {
            activeCoordinatorModuleConfig.hostImports.setGpuRing(coordinatorGpuRing, coordinatorGpuRingLockSab);
          }
          if (coordinatorGpuRing && coordinatorGpuRing.availableBytes() > 0 && gpuWorker && typeof gpuWorker.postMessage === 'function') {
            gpuWorker.postMessage({ type: 'drain-ring' });
          }
        }
      }
      if (data.type === 'device-lost' || data.deviceLost === true) {
        shutdownCoordinatorGpuRing();
      }
      if (data.type === 'first-visible-frame' || data.type === 'visible-frame') {
        attachActiveCoordinatorGuestMemory();
        forwardGpuWorkerMessage(data, postToMain);
        return;
      }
      if (data.type === 'gpu-validation-error') {
        postProgress({
          error: `wgpu_worker: ${formatGpuWorkerError(data.error)}`,
          gpuValidationForwarded: true,
        });
        forwardGpuWorkerMessage(data, postToMain);
        return;
      }
      if (data.frame) {
        attachActiveCoordinatorGuestMemory();
        if (
          activeCoordinatorModuleConfig &&
          typeof activeCoordinatorModuleConfig.notifyGuestMilestone === 'function'
        ) {
          try {
            activeCoordinatorModuleConfig.notifyGuestMilestone('frame_presented');
          } catch {
            // Non-fatal audio ring milestone retry failure.
          }
        }
        const presentedFrameNum = Number(data.frame);
        if (
          presentedFrameNum === 1 ||
          presentedFrameNum === 10 ||
          presentedFrameNum === 60 ||
          (presentedFrameNum > 60 && (presentedFrameNum - 60) % 300 === 0)
        ) {
          report(`WebGPU frame #${data.frame} presented`);
        }
        pollCoordinatorRuntimeStatus();
      } else if (data.error) {
        postProgress({ error: `wgpu_worker: ${formatGpuWorkerError(data.error)}` });
      }
      forwardGpuWorkerMessage(data, postToMain);
    };
    audioWorker.onmessage = (e) => {
      const data = e && e.data;
      if (!data || typeof data !== 'object') return;
      if (data.ready) {
        const wasReady = audioWorkerReady;
        audioWorkerReady = true;
        coordinatorAudioBridge.onWorkerReady(audioWorker);
        if (
          activeCoordinatorModuleConfig &&
          typeof activeCoordinatorModuleConfig.onAudioWorkerReady === 'function'
        ) {
          activeCoordinatorModuleConfig.onAudioWorkerReady(audioWorker);
        } else if (
          activeCoordinatorModuleConfig &&
          typeof activeCoordinatorModuleConfig.notifyAudioWorkerReady === 'function'
        ) {
          activeCoordinatorModuleConfig.notifyAudioWorkerReady(audioWorker);
        } else if (activeCoordinatorRuntimeModule) {
          resetAttachedRuntimeAudioRing(audioWorker);
          attachRuntimeAudioRing(activeCoordinatorRuntimeModule, audioWorker);
        }
        if (!wasReady) {
          onWorkerReady('audio_worker');
        }
      }
    };

    const workerInits = createWorkerBootInitPayloadsWithTransfers(msg);
    if (workerInits && workerInits.ioInit) {
      applyBcpackTablesToIoInit(workerInits.ioInit, msg);
    }
    if (workerInits && workerInits.gpuInit) {
      applySkipShadersToGpuInit(workerInits.gpuInit, msg);
    }
    if (workerInits.transferredArrayBufferCount > 0) {
      recordTransferredArrayBuffers(workerInits.transferredArrayBufferCount);
    }

    // Consume preloaded Wasm binary / side-module wire buffers from `msg` and immediately null them.
    coordinatorSharedWasmModules.clear();
    pendingPreloadedWasmBinary = msg.wasmBinary !== undefined && msg.wasmBinary !== null ? msg.wasmBinary : null;
    if (msg.wasmBinary !== undefined && isWritableOwnProp(msg, 'wasmBinary')) msg.wasmBinary = null;
    if (Array.isArray(msg.sharedModules)) {
      stripWireBytesFromSharedModules(msg.sharedModules);
      scrubEmscriptenModuleWireBytes(msg.sharedModules, { recordTelemetry: true });
      for (let i = 0; i < msg.sharedModules.length; i += 1) {
        const entry = msg.sharedModules[i];
        if (isCompiledWasmModule(entry)) coordinatorSharedWasmModules.setModule(`shared_${i}.wasm`, entry);
        else if (entry && typeof entry === 'object' && isCompiledWasmModule(entry.module)) {
          coordinatorSharedWasmModules.setModule(typeof entry.name === 'string' && entry.name.trim() ? entry.name.trim() : `shared_${i}.wasm`, entry.module);
        }
      }
      if (isWritableOwnProp(msg, 'sharedModules')) msg.sharedModules = null;
    }
    if (msg.sharedModulesByName && typeof msg.sharedModulesByName === 'object') {
      scrubEmscriptenModuleWireBytes(msg.sharedModulesByName, { recordTelemetry: true, mapLike: true });
      const addMod = (val, key) => {
        const mod = isCompiledWasmModule(val) ? val : (val && typeof val === 'object' && isCompiledWasmModule(val.module)) ? val.module : null;
        if (mod) coordinatorSharedWasmModules.setModule(String(key), mod);
      };
      if (msg.sharedModulesByName instanceof Map) msg.sharedModulesByName.forEach(addMod);
      else { const keys = Object.keys(msg.sharedModulesByName); for (let i = 0; i < keys.length; i += 1) addMod(msg.sharedModulesByName[keys[i]], keys[i]); }
      if (isWritableOwnProp(msg, 'sharedModulesByName')) msg.sharedModulesByName = null;
    }
    pendingPreloadedGuestBuffers = null;
    for (const k of ['guestModuleBytes', 'sideModuleBytes', 'preloadedBuffers']) {
      if (msg[k] && typeof msg[k] === 'object') {
        pendingPreloadedGuestBuffers = msg[k];
        if (isWritableOwnProp(msg, k)) msg[k] = null;
        break;
      }
    }
    if (workerInits.ioTransferList.length > 0) ioWorker.postMessage(workerInits.ioInit, workerInits.ioTransferList);
    else ioWorker.postMessage(workerInits.ioInit);
    if (httpfsMailboxSab) {
      const attachMailboxMsg = { attachMailbox: true, sab: httpfsMailboxSab };
      if (httpfsMailboxSabs.length > 0) attachMailboxMsg.sabs = httpfsMailboxSabs.slice();
      ioWorker.postMessage(attachMailboxMsg);
    }
    if (workerInits.gpuTransferList.length > 0) gpuWorker.postMessage(workerInits.gpuInit, workerInits.gpuTransferList);
    else gpuWorker.postMessage(workerInits.gpuInit, [msg.canvas]);
    if (coordinatorGpuRingSab) gpuWorker.postMessage({ attachRing: true, ringSab: coordinatorGpuRingSab });
    coordinatorAudioBridge.initWorker(audioWorker, msg);
    releaseWireBytesFromObject(msg, { recordTelemetry: false });
    scrubEmscriptenModuleWireBytes(msg, { recordTelemetry: false });
    workerInits.ioInit = null; workerInits.gpuInit = null; workerInits.ioTransferList = null; workerInits.gpuTransferList = null;
  };
}


const exportedApi = {
  EMSCRIPTEN_PTHREAD_WORKER_NAME,
  PROGRESS_CHANNEL_NAME,
  PTHREAD_WGPU_CHANNEL_NAME,
  PTHREAD_HTTPFS_SAB_CHANNEL_NAME,
  PTHREAD_TX_MSG_WGPU_SUBMIT,
  PTHREAD_TX_MSG_WGPU_RING_DRAIN,
  PTHREAD_TX_MSG_PROGRESS,
  PTHREAD_TX_MSG_RECYCLE_CMD_BUFFER,
  PTHREAD_TX_MSG_FAULT_RECORD,
  FAULT_RECORD_MESSAGE_TYPE,
  FAULT_RECORD_PREFIX,
  FLUSH_PIPELINE_DUMPS_MESSAGE_TYPE,
  FLUSH_PIPELINE_DUMP_MESSAGE_TYPE,
  PIPELINE_DUMPS_FLUSHED_MESSAGE_TYPE,
  FLUSH_USERDATA_MESSAGE_TYPE,
  USERDATA_FLUSHED_MESSAGE_TYPE,
  DEFAULT_SAVE_SYNC_INTERVAL_MS,
  DEFAULT_SAVE_ROOT,
  isFaultRecordLine: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.isFaultRecordLine : isFaultRecordLine,
  parseFaultRecordLine: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.parseFaultRecordLine : parseFaultRecordLine,
  getLastFaultRecord, resetLastFaultRecord,
  flushPipelineDump: flushActiveCoordinatorPipelineDumps,
  flushPipelineDumps: flushActiveCoordinatorPipelineDumps,
  flushUserdata: flushActiveCoordinatorUserdata,
  readWasmCString: loaderAssetManifestApi ? loaderAssetManifestApi.readWasmCString : readWasmCString,
  createSaveSyncController: loaderAssetManifestApi ? loaderAssetManifestApi.createSaveSyncController : createSaveSyncController,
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
  createWarmCmdBufferPool: loaderWasmImportsApi ? loaderWasmImportsApi.createWarmCmdBufferPool : createWarmCmdBufferPool,
  createBoundedFallbackChunkPool: loaderWasmImportsApi ? loaderWasmImportsApi.createBoundedFallbackChunkPool : createBoundedFallbackChunkPool,
  createSabGpuRingProducer: loaderWasmImportsApi ? loaderWasmImportsApi.createSabGpuRingProducer : createSabGpuRingProducer,
  initGpuRingSab: loaderWasmImportsApi ? loaderWasmImportsApi.initGpuRingSab : initGpuRingSab,
  PTHREAD_CMD_LOAD,
  PTHREAD_CMD_LOADED,
  PTHREAD_CMD_RUN,
  PTHREAD_CMD_OBJECT_TRANSFER,
  DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
  DEFAULT_HTTPFS_MAILBOX_LANES,
  V8_SIDE_MODULE_CAP_BYTES,
  V8_SIDE_MODULE_WARN_RATIO,
  FAST_BOOT_EXPORT_NAMES,
  HOST_ABI_IMPORT_NAMES,
  GPU_OPCODE_PRESENT,
  GPU_PACKET_HEADER_BYTES,
  DEFAULT_MAX_IN_FLIGHT_GPU_PRESENTS,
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
  DEFAULT_MEMFS_PIPELINE_DUMP_DIR,
  DEFAULT_MEMFS_PIPELINE_DUMP_ENDPOINT,
  DEFAULT_MEMFS_PIPELINE_DUMP_INTERVAL_MS,
  DEFAULT_MEMFS_PIPELINE_DUMP_MAX_CONCURRENT_UPLOADS,
  BOOT_INIT_FORWARD_KEYS,
  isEmscriptenPthreadWorkerName: loaderEnvHelpersApi ? loaderEnvHelpersApi.isEmscriptenPthreadWorkerName : isEmscriptenPthreadWorkerName,
  isEmscriptenPthreadWorker: loaderEnvHelpersApi ? loaderEnvHelpersApi.isEmscriptenPthreadWorker : isEmscriptenPthreadWorker,
  normalizeHttpfsMailboxLanes: loaderEnvHelpersApi ? loaderEnvHelpersApi.normalizeHttpfsMailboxLanes : normalizeHttpfsMailboxLanes,
  allocateHttpfsMailboxPool: loaderAssetManifestApi ? loaderAssetManifestApi.allocateHttpfsMailboxPool : allocateHttpfsMailboxPool,
  createPatchedPthreadEnv: loaderWasmImportsApi ? loaderWasmImportsApi.createPatchedPthreadEnv : createPatchedPthreadEnv,
  buildSharedWasmModuleDylinkStub: loaderWasmImportsApi ? loaderWasmImportsApi.buildSharedWasmModuleDylinkStub : buildSharedWasmModuleDylinkStub,
  extractSharedWasmStubKey: loaderWasmImportsApi ? loaderWasmImportsApi.extractSharedWasmStubKey : extractSharedWasmStubKey,
  installSharedWasmModuleShim: loaderWasmImportsApi ? loaderWasmImportsApi.installSharedWasmModuleShim : installSharedWasmModuleShim,
  installCoordinatorSharedWasmGuard,
  formatPthreadWorkerErrorEvent: loaderWasmImportsApi ? loaderWasmImportsApi.formatPthreadWorkerErrorEvent : formatPthreadWorkerErrorEvent,
  readLiveWasmMemoryBytes: loaderWasmImportsApi ? loaderWasmImportsApi.readLiveWasmMemoryBytes : readLiveWasmMemoryBytes,
  installPthreadHostImportShim: loaderWasmImportsApi ? loaderWasmImportsApi.installPthreadHostImportShim : installPthreadHostImportShim,
  bootstrapEmscriptenPthreadWorker: loaderWasmImportsApi ? loaderWasmImportsApi.bootstrapEmscriptenPthreadWorker : bootstrapEmscriptenPthreadWorker,
  createPthreadPoolCoordinator: loaderWasmImportsApi ? loaderWasmImportsApi.createPthreadPoolCoordinator : createPthreadPoolCoordinator,
  installPthreadWorkerProxy: loaderWasmImportsApi ? loaderWasmImportsApi.installPthreadWorkerProxy : installPthreadWorkerProxy,
  getPthreadTelemetry,
  emitPthreadTelemetry,
  getLoaderStatus,
  sanitizeIoWorkerStats: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeIoWorkerStats : sanitizeIoWorkerStats,
  createRuntimePrewarmBridge: loaderAssetManifestApi ? loaderAssetManifestApi.createRuntimePrewarmBridge : createRuntimePrewarmBridge,
  loadPrewarmWarmList: loaderAssetManifestApi ? loaderAssetManifestApi.loadPrewarmWarmList : loadPrewarmWarmList,
  readPrewarmProgress: loaderAssetManifestApi ? loaderAssetManifestApi.readPrewarmProgress : readPrewarmProgress,
  savePrewarmWarmList: loaderAssetManifestApi ? loaderAssetManifestApi.savePrewarmWarmList : savePrewarmWarmList,
  readRuntimeDiagnostics: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.readRuntimeDiagnostics : readRuntimeDiagnostics,
  handleIoWorkerMessage: loaderAssetManifestApi ? loaderAssetManifestApi.handleIoWorkerMessage : handleIoWorkerMessage,
  getWasmMemoryTelemetry: loaderAssetManifestApi ? loaderAssetManifestApi.getWasmMemoryTelemetry : getWasmMemoryTelemetry,
  resetWasmMemoryTelemetry: loaderAssetManifestApi ? loaderAssetManifestApi.resetWasmMemoryTelemetry : resetWasmMemoryTelemetry,
  getLoaderMemoryStats,
  getRetainedWireBytesEstimate: estimateRetainedWireBytes,
  releasePreloadedWireBytes,
  scrubEmscriptenModuleWireBytes: loaderWasmImportsApi ? loaderWasmImportsApi.scrubEmscriptenModuleWireBytes : scrubEmscriptenModuleWireBytes,
  collectTransferableArrayBuffers: loaderAssetManifestApi ? loaderAssetManifestApi.collectTransferableArrayBuffers : collectTransferableArrayBuffers,
  releaseWireBytesFromObject: loaderAssetManifestApi ? loaderAssetManifestApi.releaseWireBytesFromObject : releaseWireBytesFromObject,
  stripWireBytesFromSharedModules: loaderAssetManifestApi ? loaderAssetManifestApi.stripWireBytesFromSharedModules : stripWireBytesFromSharedModules,
  compileWasmModuleStreaming: loaderAssetManifestApi ? loaderAssetManifestApi.compileWasmModuleStreaming : compileWasmModuleStreaming,
  createSharedWasmModuleCache: loaderAssetManifestApi ? loaderAssetManifestApi.createSharedWasmModuleCache : createSharedWasmModuleCache,
  parseGuestManifest: loaderEnvHelpersApi ? loaderEnvHelpersApi.parseGuestManifest : parseGuestManifest,
  extractSideModuleEntries: loaderEnvHelpersApi ? loaderEnvHelpersApi.extractSideModuleEntries : extractSideModuleEntries,
  evaluateV8SideModuleBudget: loaderEnvHelpersApi ? loaderEnvHelpersApi.evaluateV8SideModuleBudget : evaluateV8SideModuleBudget,
  inspectRuntimeExports: loaderWasmImportsApi ? loaderWasmImportsApi.inspectRuntimeExports : inspectRuntimeExports,
  auditIndirectTableAndGotFunc: loaderWasmImportsApi ? loaderWasmImportsApi.auditIndirectTableAndGotFunc : auditIndirectTableAndGotFunc,
  ensureIndirectFunctionTableCapacity: loaderWasmImportsApi ? loaderWasmImportsApi.ensureIndirectFunctionTableCapacity : ensureIndirectFunctionTableCapacity,
  loadGuestManifest: loaderAssetManifestApi ? loaderAssetManifestApi.loadGuestManifest : loadGuestManifest,
  inspectGpuPacketBatchForPresent: loaderWasmImportsApi ? loaderWasmImportsApi.inspectGpuPacketBatchForPresent : inspectGpuPacketBatchForPresent,
  normalizeBootHttpfsPath: loaderEnvHelpersApi ? loaderEnvHelpersApi.normalizeBootHttpfsPath : normalizeBootHttpfsPath,
  collectBootBridgeInitFields: loaderEnvHelpersApi ? loaderEnvHelpersApi.collectBootBridgeInitFields : collectBootBridgeInitFields,
  parseSkipShadersQueryOptions,
  parseVisualProbeQueryOption,
  applySkipShadersToGpuInit,
  MAX_BCPACK_TABLES_BYTES,
  parseBcpackTablesConfig,
  applyBcpackTablesToIoInit,
  loadBcpackTablesIntoWasmModule,
  fetchBcpackTablesBuffer,
  formatBcpackWarning,
  createWorkerBootInitPayloads: loaderAssetManifestApi ? loaderAssetManifestApi.createWorkerBootInitPayloads : createWorkerBootInitPayloads,
  createWorkerBootInitPayloadsWithTransfers: loaderAssetManifestApi ? loaderAssetManifestApi.createWorkerBootInitPayloadsWithTransfers : createWorkerBootInitPayloadsWithTransfers,
  forwardGpuWorkerMessage,
  sanitizeFrameStats: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeFrameStats : sanitizeFrameStats,
  sanitizeGpuMemoryStats: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeGpuMemoryStats : sanitizeGpuMemoryStats,
  sanitizeRenderStateStats: loaderFaultDiagnosticsApi ? loaderFaultDiagnosticsApi.sanitizeRenderStateStats : sanitizeRenderStateStats,
  createHostImports: loaderWasmImportsApi ? loaderWasmImportsApi.createHostImports : createHostImports,
  sanitizeAudioRingReason: loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeAudioRingReason : sanitizeAudioRingReason,
  probePlaygta6AudioRingDescriptor: loaderWasmImportsApi ? loaderWasmImportsApi.probePlaygta6AudioRingDescriptor : probePlaygta6AudioRingDescriptor,
  readPlaygta6AudioRingDescriptor: loaderWasmImportsApi ? loaderWasmImportsApi.readPlaygta6AudioRingDescriptor : readPlaygta6AudioRingDescriptor,
  attachRuntimeAudioRing: loaderWasmImportsApi ? loaderWasmImportsApi.attachRuntimeAudioRing : attachRuntimeAudioRing,
  resetAttachedRuntimeAudioRing: loaderWasmImportsApi ? loaderWasmImportsApi.resetAttachedRuntimeAudioRing : resetAttachedRuntimeAudioRing,
  scheduleAudioRingRetry: loaderWasmImportsApi ? loaderWasmImportsApi.scheduleAudioRingRetry : scheduleAudioRingRetry,
  normalizeAudioContextStateValue: loaderEnvHelpersApi ? loaderEnvHelpersApi.normalizeAudioContextStateValue : normalizeAudioContextStateValue,
  extractAudioRingSab: loaderEnvHelpersApi ? loaderEnvHelpersApi.extractAudioRingSab : extractAudioRingSab,
  isAudioContextStateMessage: loaderEnvHelpersApi ? loaderEnvHelpersApi.isAudioContextStateMessage : isAudioContextStateMessage,
  isAudioRingSabMessage: loaderEnvHelpersApi ? loaderEnvHelpersApi.isAudioRingSabMessage : isAudioRingSabMessage,
  createAudioWorkerInitPayload: loaderWasmImportsApi ? loaderWasmImportsApi.createAudioWorkerInitPayload : createAudioWorkerInitPayload,
  createAudioWorkerBridge: loaderWasmImportsApi ? loaderWasmImportsApi.createAudioWorkerBridge : createAudioWorkerBridge,
  startInputSabBridge: loaderWasmImportsApi ? loaderWasmImportsApi.startInputSabBridge : startInputSabBridge,
  resolveDumpPipelinesEnabled: loaderEnvHelpersApi ? loaderEnvHelpersApi.resolveDumpPipelinesEnabled : resolveDumpPipelinesEnabled,
  sanitizeDumpRelPath: loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeDumpRelPath : sanitizeDumpRelPath,
  createMemfsPipelineDumpSyncer: loaderAssetManifestApi ? loaderAssetManifestApi.createMemfsPipelineDumpSyncer : createMemfsPipelineDumpSyncer,
  resolveRuntimeScriptUrl: loaderEnvHelpersApi ? loaderEnvHelpersApi.resolveRuntimeScriptUrl : resolveRuntimeScriptUrl,
  resolveSideModuleUrl: loaderEnvHelpersApi ? loaderEnvHelpersApi.resolveSideModuleUrl : resolveSideModuleUrl,
  sanitizeSideModuleUrls: loaderEnvHelpersApi ? loaderEnvHelpersApi.sanitizeSideModuleUrls : sanitizeSideModuleUrls,
  buildRuntimeModuleConfig: loaderWasmImportsApi ? loaderWasmImportsApi.buildRuntimeModuleConfig : buildRuntimeModuleConfig,
  createRuntimeModuleOptions: loaderWasmImportsApi ? loaderWasmImportsApi.createRuntimeModuleOptions : createRuntimeModuleOptions,
  encodeTestFramePacket: loaderWasmImportsApi ? loaderWasmImportsApi.encodeTestFramePacket : encodeTestFramePacket,
  postBroadcastOnce: loaderEnvHelpersApi ? loaderEnvHelpersApi.postBroadcastOnce : postBroadcastOnce,
  toTransferableArrayBuffer: loaderWasmImportsApi ? loaderWasmImportsApi.toTransferableArrayBuffer : toTransferableArrayBuffer,
  ptrToNumber: loaderEnvHelpersApi ? loaderEnvHelpersApi.ptrToNumber : ptrToNumber,
  RELAUNCH_SELF_EXIT_CODE,
  GUEST_RELAUNCH_MESSAGE_TYPE,
  guestRelaunchPayload: loaderEnvHelpersApi ? loaderEnvHelpersApi.guestRelaunchPayload : guestRelaunchPayload,
};

if (typeof globalThis !== 'undefined') {
  globalThis.PlayGta6Loader = exportedApi;
  if (typeof globalThis.__pg6FlushDumps !== 'function') {
    try {
      globalThis.__pg6FlushDumps = flushActiveCoordinatorPipelineDumps;
    } catch {
      // Ignore non-writable globalThis property.
    }
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = exportedApi;
}
})();
