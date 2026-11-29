import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const faultDiag = require('../web/workers/loader_fault_diagnostics.js');
const envHelpers = require('../web/workers/loader_env_helpers.js');
const loader = require('../web/loader.js');

const FAULT_DIAG_PATH = path.join(repoRoot, 'web/workers/loader_fault_diagnostics.js');
const ENV_HELPERS_PATH = path.join(repoRoot, 'web/workers/loader_env_helpers.js');
const LOADER_PATH = path.join(repoRoot, 'web/loader.js');

function loadInClassicWorkerVm(scriptPaths, extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Int32Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    BigInt,
    TextEncoder,
    TextDecoder,
    URL,
    URLSearchParams,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Date,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    Reflect,
    Proxy,
    Symbol,
    WebAssembly,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    ...extraGlobals,
  };
  sandbox.self = extraGlobals.self || sandbox;
  sandbox.globalThis = sandbox;
  const context = vm.createContext(sandbox);
  for (const scriptPath of scriptPaths) {
    const src = fs.readFileSync(scriptPath, 'utf8');
    vm.runInContext(src, context, { filename: scriptPath });
  }
  return sandbox;
}

test('UMD dual loading: both modules load cleanly in Node CommonJS and isolated classic Worker vm contexts', () => {
  assert.equal(typeof faultDiag.isFaultRecordLine, 'function');
  assert.equal(typeof faultDiag.parseFaultRecordLine, 'function');
  assert.equal(typeof faultDiag.sanitizeFaultText, 'function');
  assert.equal(typeof envHelpers.isEmscriptenPthreadWorker, 'function');
  assert.equal(typeof envHelpers.resolveRuntimeScriptUrl, 'function');
  assert.equal(typeof envHelpers.normalizeBoundedIntOption, 'function');

  // Isolated classic Worker VM for loader_fault_diagnostics.js alone
  const faultVm = loadInClassicWorkerVm([FAULT_DIAG_PATH]);
  assert.ok(faultVm.PlayGta6LoaderFaultDiagnostics, 'expected globalThis.PlayGta6LoaderFaultDiagnostics');
  assert.equal(typeof faultVm.PlayGta6LoaderFaultDiagnostics.parseFaultRecordLine, 'function');
  assert.equal(typeof faultVm.PlayGta6LoaderFaultDiagnostics.sanitizeFaultText, 'function');

  // Isolated classic Worker VM for loader_env_helpers.js alone
  const envVm = loadInClassicWorkerVm([ENV_HELPERS_PATH]);
  assert.ok(envVm.PlayGta6LoaderEnvHelpers, 'expected globalThis.PlayGta6LoaderEnvHelpers');
  assert.equal(typeof envVm.PlayGta6LoaderEnvHelpers.isEmscriptenPthreadWorker, 'function');
  assert.equal(typeof envVm.PlayGta6LoaderEnvHelpers.parseGuestManifest, 'function');

  // Combined classic Worker VM loading loader.js with real importScripts resolution (zero global collisions)
  const imported = [];
  const combinedVm = loadInClassicWorkerVm([], {
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
  });
  combinedVm.importScripts = (scriptPath) => {
    imported.push(scriptPath);
    const resolved = path.resolve(repoRoot, 'web', scriptPath);
    vm.runInContext(fs.readFileSync(resolved, 'utf8'), combinedVm, { filename: resolved });
  };
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), combinedVm, { filename: LOADER_PATH });

  assert.ok(imported.includes('./workers/loader_fault_diagnostics.js'));
  assert.ok(imported.includes('./workers/loader_env_helpers.js'));
  assert.ok(combinedVm.PlayGta6LoaderFaultDiagnostics);
  assert.ok(combinedVm.PlayGta6LoaderEnvHelpers);
  assert.ok(combinedVm.PlayGta6Loader);

  // Exact identity between worker PlayGta6Loader and the two extracted worker globals
  assert.strictEqual(
    combinedVm.PlayGta6Loader.parseFaultRecordLine,
    combinedVm.PlayGta6LoaderFaultDiagnostics.parseFaultRecordLine,
  );
  assert.strictEqual(
    combinedVm.PlayGta6Loader.isFaultRecordLine,
    combinedVm.PlayGta6LoaderFaultDiagnostics.isFaultRecordLine,
  );
  assert.strictEqual(
    combinedVm.PlayGta6Loader.sanitizeFrameStats,
    combinedVm.PlayGta6LoaderFaultDiagnostics.sanitizeFrameStats,
  );
  assert.strictEqual(
    combinedVm.PlayGta6Loader.isEmscriptenPthreadWorker,
    combinedVm.PlayGta6LoaderEnvHelpers.isEmscriptenPthreadWorker,
  );
  assert.strictEqual(
    combinedVm.PlayGta6Loader.resolveRuntimeScriptUrl,
    combinedVm.PlayGta6LoaderEnvHelpers.resolveRuntimeScriptUrl,
  );
  assert.strictEqual(
    combinedVm.PlayGta6Loader.normalizeBootHttpfsPath,
    combinedVm.PlayGta6LoaderEnvHelpers.normalizeBootHttpfsPath,
  );
});

test('Exact Node export identity and parity between web/loader.js and extracted helper modules', () => {
  const faultDiagSharedExports = [
    'isFaultRecordLine',
    'parseFaultRecordLine',
    'sanitizeFrameStats',
    'sanitizeGpuMemoryStats',
    'sanitizeRenderStateStats',
    'sanitizeIoWorkerStats',
    'readRuntimeDiagnostics',
  ];
  for (const name of faultDiagSharedExports) {
    assert.strictEqual(
      loader[name],
      faultDiag[name],
      `loader.${name} must be strictly identical to loader_fault_diagnostics.${name}`,
    );
  }

  const envHelperSharedExports = [
    'isEmscriptenPthreadWorkerName',
    'isEmscriptenPthreadWorker',
    'normalizeHttpfsMailboxLanes',
    'parseGuestManifest',
    'extractSideModuleEntries',
    'evaluateV8SideModuleBudget',
    'normalizeBootHttpfsPath',
    'collectBootBridgeInitFields',
    'sanitizeAudioRingReason',
    'normalizeAudioContextStateValue',
    'extractAudioRingSab',
    'isAudioContextStateMessage',
    'isAudioRingSabMessage',
    'resolveDumpPipelinesEnabled',
    'sanitizeDumpRelPath',
    'resolveRuntimeScriptUrl',
    'resolveSideModuleUrl',
    'sanitizeSideModuleUrls',
    'postBroadcastOnce',
    'ptrToNumber',
    'guestRelaunchPayload',
  ];
  for (const name of envHelperSharedExports) {
    assert.strictEqual(
      loader[name],
      envHelpers[name],
      `loader.${name} must be strictly identical to loader_env_helpers.${name}`,
    );
  }

  // Shared constants also match in value
  assert.equal(loader.FAULT_RECORD_MESSAGE_TYPE, faultDiag.FAULT_RECORD_MESSAGE_TYPE);
  assert.equal(loader.FAULT_RECORD_PREFIX, faultDiag.FAULT_RECORD_PREFIX);
  assert.equal(loader.EMSCRIPTEN_PTHREAD_WORKER_NAME, envHelpers.EMSCRIPTEN_PTHREAD_WORKER_NAME);
  assert.equal(loader.V8_SIDE_MODULE_CAP_BYTES, envHelpers.V8_SIDE_MODULE_CAP_BYTES);
  assert.equal(loader.V8_SIDE_MODULE_WARN_RATIO, envHelpers.V8_SIDE_MODULE_WARN_RATIO);
  assert.strictEqual(loader.BOOT_INIT_FORWARD_KEYS, envHelpers.BOOT_INIT_FORWARD_KEYS);
});

test('loader_fault_diagnostics: fault record parsing, hex normalization, and zero host path leaks', () => {
  // JSON fault record containing Windows, UNC, POSIX, tilde, and file:// host paths
  const rawJsonLine =
    '[wasm] [fault-record] {"kind":"unimplemented_slot","va":"0x000140004321","rip":1234,"winPath":"C:\\\\Users\\\\Alice\\\\SecretGame\\\\runtime.cpp:42","uncPath":"\\\\\\\\fileserver\\\\share\\\\private\\\\dump.bin","posixPath":"/Users/alice/dev/repo/main.rs","linuxPath":"/home/bob/work/keys.txt","fileUrl":"file:///Users/alice/project/foo.wasm","tildePath":"~/secrets/token.json","guestPath":"/userdata/saves/slot0.sav","httpUrl":"http://127.0.0.1:8080/dist/runtime.js","unimplemented_slot":{"interface":"IXStore","slot":71}}';

  assert.equal(faultDiag.isFaultRecordLine(rawJsonLine), true);
  const rec = faultDiag.parseFaultRecordLine(rawJsonLine);
  assert.ok(rec);
  assert.equal(rec.kind, 'unimplemented_slot');
  assert.equal(rec.va, '0x140004321');
  assert.equal(rec.target, '0x140004321');
  assert.equal(rec.rip, '0x4d2');
  assert.equal(rec.unimplemented_slot.slot, 71);

  // Zero host paths survive anywhere in the normalized record
  const serialized = JSON.stringify(rec);
  for (const forbidden of [
    'Alice',
    'alice',
    'bob',
    'SecretGame',
    'fileserver',
    'C:\\\\Users',
    '/Users/',
    '/home/',
    'file://',
    '~/secrets',
  ]) {
    assert.equal(
      serialized.includes(forbidden),
      false,
      `sanitized fault record must not leak "${forbidden}": ${serialized}`,
    );
  }
  assert.ok(rec.winPath.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));
  assert.ok(rec.uncPath.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));
  assert.ok(rec.posixPath.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));
  assert.ok(rec.linuxPath.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));
  assert.ok(rec.fileUrl.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));
  assert.ok(rec.tildePath.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));

  // Guest virtual paths and localhost HTTP URLs are preserved intact
  assert.equal(rec.guestPath, '/userdata/saves/slot0.sav');
  assert.equal(rec.httpUrl, 'http://127.0.0.1:8080/dist/runtime.js');

  // KV fault record parsing with quoted strings, nested JSON, numeric keys, and forbidden prototype keys
  const kvLine =
    '[fault-record] kind=trap va=0x140055555 com_slot=71 hard_stop=true __proto__=evil constructor=bad prototype=nope detail="failed at /home/dev/secret/file.cpp" meta={"frames":[1,2]}';
  const kvRec = faultDiag.parseFaultRecordLine(kvLine);
  assert.ok(kvRec);
  assert.equal(kvRec.kind, 'trap');
  assert.equal(kvRec.va, '0x140055555');
  assert.equal(kvRec.target, '0x140055555');
  assert.equal(kvRec.com_slot, 71);
  assert.equal(kvRec.hard_stop, true);
  assert.deepEqual(kvRec.meta, { frames: [1, 2] });
  assert.equal(Object.prototype.hasOwnProperty.call(kvRec, '__proto__'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(kvRec, 'constructor'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(kvRec, 'prototype'), false);
  assert.equal(kvRec.detail.includes('/home/dev'), false);
  assert.ok(kvRec.detail.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));

  // Console formatting also redacts host paths and bounds console line length
  const consoleLine = faultDiag.formatFaultRecordConsoleLine(
    '[fault-record] kind=trap src=C:\\Users\\Alice\\Desktop\\game.exe',
    null,
  );
  assert.equal(consoleLine.includes('Alice'), false);
  assert.ok(consoleLine.includes(faultDiag.HOST_PATH_REDACTION_TOKEN));

  const emitted = [];
  assert.equal(
    faultDiag.emitFaultRecordConsoleError(
      '[fault-record] kind=trap path=/Users/secret/x.bin',
      { error: (s) => emitted.push(s) },
    ),
    true,
  );
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].includes('/Users/secret'), false);
});

test('loader_fault_diagnostics: bounded string/console lengths, depth, key counts, array caps, and circular safety', () => {
  // Huge string value is bounded
  const hugeMsg = 'A'.repeat(faultDiag.FAULT_RECORD_MAX_STRING_CHARS + 5000);
  const norm = faultDiag.normalizeFaultRecordPayload({
    kind: 'trap',
    va: 0x1000n,
    message: hugeMsg,
  });
  assert.ok(norm);
  assert.equal(norm.va, '0x1000');
  assert.equal(norm.target, '0x1000');
  assert.ok(norm.message.length <= faultDiag.FAULT_RECORD_MAX_STRING_CHARS);
  assert.ok(norm.message.endsWith('...[truncated]'));

  // Huge console line is bounded
  const hugeLine = `[fault-record] ${'X'.repeat(faultDiag.FAULT_RECORD_MAX_CONSOLE_LINE_CHARS + 3000)}`;
  const formatted = faultDiag.formatFaultRecordConsoleLine(hugeLine, null);
  assert.ok(formatted.length <= faultDiag.FAULT_RECORD_MAX_CONSOLE_LINE_CHARS);

  // Circular object does not throw and produces a safe bounded clone
  const circular = { kind: 'circular_fault', va: '0x20' };
  circular.self = circular;
  const cloned = faultDiag.normalizeFaultRecordPayload(circular);
  assert.ok(cloned);
  assert.equal(cloned.self, '[circular]');

  // Excessive depth is capped safely
  let deep = { leaf: 'ok' };
  for (let i = 0; i < 20; i += 1) {
    deep = { nested: deep };
  }
  const clonedDeep = faultDiag.cloneFaultRecord({ kind: 'deep', tree: deep });
  assert.ok(JSON.stringify(clonedDeep).includes('[max-depth]'));

  // Excessive keys and array items are capped cleanly
  const manyKeys = { kind: 'many' };
  for (let i = 0; i < faultDiag.FAULT_RECORD_MAX_KEYS + 50; i += 1) {
    manyKeys[`k_${i}`] = i;
  }
  const clonedKeys = faultDiag.cloneFaultRecord(manyKeys);
  assert.ok(Object.keys(clonedKeys).length <= faultDiag.FAULT_RECORD_MAX_KEYS);

  const manyItems = Array.from({ length: faultDiag.FAULT_RECORD_MAX_ARRAY_ITEMS + 100 }, (_, i) => i);
  const clonedArr = faultDiag.cloneFaultRecord({ kind: 'arr', frames: manyItems });
  assert.equal(clonedArr.frames.length, faultDiag.FAULT_RECORD_MAX_ARRAY_ITEMS);

  // formatGpuWorkerError also redacts host paths
  const gpuErr = faultDiag.formatGpuWorkerError({
    type: 'validation',
    message: 'shader failed at /Users/alice/shader.wgsl',
  });
  assert.equal(gpuErr.includes('alice'), false);
  assert.ok(gpuErr.includes('[validation]'));
});

test('loader_env_helpers: environment detection, pthread worker & message classification, and bounded option parsing', () => {
  // Emscripten pthread worker detection
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName('em-pthread'), true);
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName('em-pthread-0'), true);
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName('em-pthread-51'), true);
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName('em-pthreadx'), false);
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName('wgpu_worker'), false);
  assert.equal(envHelpers.isEmscriptenPthreadWorkerName(null), false);
  assert.equal(envHelpers.isEmscriptenPthreadWorker({ name: 'em-pthread-3' }), true);
  assert.equal(envHelpers.isEmscriptenPthreadWorker({ name: 'loader' }), false);
  assert.equal(envHelpers.isEmscriptenPthreadWorker(null), false);

  // Environment detection across scopes
  const nodeEnv = envHelpers.detectRuntimeEnvironment({});
  assert.equal(nodeEnv.isNode, true);
  assert.equal(nodeEnv.isPthreadWorker, false);
  assert.equal(nodeEnv.hasSharedArrayBuffer, true);
  assert.equal(nodeEnv.hasWebAssembly, true);

  const pthreadEnv = envHelpers.detectRuntimeEnvironment({
    name: 'em-pthread-7',
    importScripts() {},
  });
  assert.equal(pthreadEnv.isWorker, true);
  assert.equal(pthreadEnv.isPthreadWorker, true);

  const windowObj = {};
  windowObj.window = windowObj;
  assert.equal(envHelpers.detectRuntimeEnvironment(windowObj).isWorker, false);

  // Pthread control message classification
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'load' }), true);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'CMD_LOAD' }), true);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'run' }), false);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 'loaded' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'run' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'objectTransfer' }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_httpfs_sab: {} }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_tx_port: {} }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({}), false);

  // Bounded option parsing edge cases
  assert.equal(envHelpers.normalizeBoundedIntOption(5, 2, 1, 10), 5);
  assert.equal(envHelpers.normalizeBoundedIntOption(99, 2, 1, 10), 10);
  assert.equal(envHelpers.normalizeBoundedIntOption(0, 2, 1, 10), 2);
  assert.equal(envHelpers.normalizeBoundedIntOption(-4, 2, 1, 10), 2);
  assert.equal(envHelpers.normalizeBoundedIntOption(NaN, 2, 1, 10), 2);
  assert.equal(envHelpers.normalizeBoundedIntOption(true, 2, 1, 10), 2);
  assert.equal(envHelpers.normalizeBoundedIntOption('7.9', 2, 1, 10), 7);

  assert.equal(envHelpers.normalizeHttpfsMailboxLanes(undefined), 8);
  assert.equal(envHelpers.normalizeHttpfsMailboxLanes('12'), 12);
  assert.equal(envHelpers.normalizeHttpfsMailboxLanes(0, 4), 4);
  assert.equal(envHelpers.normalizeMaxConcurrentPthreadLoads('3'), 3);
  assert.equal(envHelpers.normalizeMaxConcurrentPthreadLoads(true, 2), 2);
  assert.equal(envHelpers.normalizeMaxInFlightGpuPresents(6), 6);
  assert.equal(envHelpers.normalizeMaxInFlightGpuPresents(0, 4), 4);

  // Audio option normalization
  assert.equal(envHelpers.sanitizeAudioRingReason('OK'), 'ok');
  assert.equal(envHelpers.sanitizeAudioRingReason('no-audio-worker'), 'worker_not_ready');
  assert.equal(envHelpers.sanitizeAudioRingReason('bogus'), 'invalid_struct');
  assert.equal(envHelpers.normalizeAudioContextStateValue('PAUSED'), 'suspended');
  assert.equal(envHelpers.normalizeAudioContextStateValue('stopped'), 'closed');
  assert.equal(envHelpers.normalizeAudioContextStateValue('invalid'), null);
  assert.equal(envHelpers.sanitizeAudioBridgeSampleRate(48000.9), 48000);
  assert.equal(envHelpers.sanitizeAudioBridgeSampleRate(-1), null);
  assert.equal(envHelpers.sanitizeAudioBridgeChannels(2), 2);
  assert.equal(envHelpers.sanitizeAudioBridgeChannels(9), null);
});

test('loader_env_helpers: URL, side-module, HTTPFS, manifest, V8 budget, and dump-config edge cases', () => {
  // Runtime script & side module URL resolution
  assert.equal(
    envHelpers.resolveRuntimeScriptUrl(undefined, 'http://127.0.0.1:8080/loader.js'),
    'http://127.0.0.1:8080/dist/runtime.js',
  );
  assert.equal(
    envHelpers.resolveSideModuleUrl('dist/guest_part_0.wasm', 'http://127.0.0.1:8080/dist/runtime.js'),
    'http://127.0.0.1:8080/dist/guest_part_0.wasm',
  );

  // Side module & manifest script URL sanitization blocks traversal, backslashes, NUL, and non-http schemes
  assert.deepEqual(
    envHelpers.sanitizeSideModuleUrls([
      'guest_part_0.wasm',
      'guest_part_0.wasm',
      '../escape.wasm',
      'file:///Users/alice/bad.wasm',
      'javascript:alert(1).wasm',
      'dir\\bad.wasm',
      'good/guest_part_1.wasm?v=2',
      'not_wasm.js',
    ]),
    ['guest_part_0.wasm', 'good/guest_part_1.wasm?v=2'],
  );
  assert.equal(envHelpers.sanitizeManifestScriptUrl('./dist/runtime.js'), './dist/runtime.js');
  assert.equal(envHelpers.sanitizeManifestScriptUrl('../evil.js'), null);
  assert.equal(envHelpers.sanitizeManifestScriptUrl('file:///tmp/evil.js'), null);

  // HTTPFS path routing & traversal blocking
  assert.equal(
    envHelpers.normalizeBootHttpfsPath('boot/guest.pgim', { bootBase: '/boot/', dataBase: '/data/' }),
    '/boot/guest.pgim',
  );
  assert.equal(
    envHelpers.normalizeBootHttpfsPath('G:\\x64\\update.rpf', { gameBase: '/game/', dataBase: '/data/' }),
    '/game/x64/update.rpf',
  );
  assert.throws(() => envHelpers.normalizeBootHttpfsPath('../secret.bin'));

  // Dump pipelines config normalization
  assert.equal(envHelpers.resolveDumpPipelinesEnabled({ locationSearch: '?foo=1&dumpPipelines=true' }), true);
  assert.equal(envHelpers.resolveDumpPipelinesEnabled({ locationHref: 'http://localhost:8080/loader.js?dumpPipelines=1#hash' }), true);
  assert.equal(envHelpers.resolveDumpPipelinesEnabled({ dumpPipelines: false, locationSearch: '?dumpPipelines=1' }), false);
  assert.equal(envHelpers.normalizeMemfsDumpDir('/custom/dump/'), '/custom/dump');
  assert.equal(envHelpers.normalizeMemfsDumpDir('/../escape'), '/pg6_dump');
  assert.equal(envHelpers.normalizeDumpEndpoint('/__pg6_dump'), '/__pg6_dump/');
  assert.equal(envHelpers.normalizeDumpEndpoint('file:///tmp/dump'), '/__pg6_dump/');
  assert.equal(envHelpers.sanitizeDumpRelPath('dxil/shader_0.dxbc'), 'dxil/shader_0.dxbc');
  assert.equal(envHelpers.sanitizeDumpRelPath('../escape.bin'), null);
  assert.equal(envHelpers.sanitizeDumpRelPath('/abs/path.bin'), null);

  // Guest manifest & V8 side-module budget (never leaks host path prefixes in names)
  const manifest = envHelpers.parseGuestManifest({
    indirect_dispatch: 'shard',
    side_modules: [
      { path: 'dist/guest_part_0.wasm', wasm_bytes: 950 * 1024 * 1024 },
      { path: 'dist/guest_part_1.wasm', wasm_bytes: 50 * 1024 * 1024 },
    ],
    wasm_metrics: { total_table_size: 4096, total_got_func_imports: 12 },
  });
  assert.equal(manifest.indirectDispatch, 'shard');
  assert.equal(manifest.sideModuleCount, 2);
  assert.equal(manifest.wasmMetrics.totalTableSize, 4096);

  const budget = envHelpers.evaluateV8SideModuleBudget([
    { path: '/Users/alice/work/guest_part_0.wasm', byteLength: 950 * 1024 * 1024 },
    { path: '/Users/alice/work/guest_part_1.wasm', byteLength: 50 * 1024 * 1024 },
  ]);
  assert.equal(budget.largestSideModuleName, 'guest_part_0.wasm');
  assert.equal(budget.nearCapWarning, true);
  assert.equal(budget.exceedsCap, false);
  assert.equal(budget.splitShape, 'asymmetric');
  assert.equal(budget.warnings.some((w) => w.includes('alice')), false);
});

test('loader.js degrades safely when importScripts throws for helper scripts in a custom harness', () => {
  const attempted = [];
  const vmScope = loadInClassicWorkerVm([], {
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
    importScripts(scriptPath) {
      attempted.push(scriptPath);
      if (
        scriptPath.includes('loader_fault_diagnostics.js') ||
        scriptPath.includes('loader_env_helpers.js') ||
        scriptPath.includes('prewarm_bridge.js')
      ) {
        throw new Error(`blocked in custom harness: ${scriptPath}`);
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), vmScope, { filename: resolved });
    },
  });
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), vmScope, { filename: LOADER_PATH });

  assert.ok(attempted.includes('./workers/loader_fault_diagnostics.js'));
  assert.ok(attempted.includes('./workers/loader_env_helpers.js'));
  assert.ok(vmScope.PlayGta6Loader, 'loader must still export PlayGta6Loader on fallback');
  assert.equal(vmScope.PlayGta6Loader.isEmscriptenPthreadWorkerName('em-pthread-2'), true);
  assert.equal(vmScope.PlayGta6Loader.isFaultRecordLine('[fault-record] {"kind":"trap"}'), true);
  assert.equal(
    vmScope.PlayGta6Loader.parseFaultRecordLine('[fault-record] {"kind":"trap"}').kind,
    'trap',
  );
  assert.equal(
    vmScope.PlayGta6Loader.guestRelaunchPayload(0x52454c4e).type,
    'guest-relaunch',
  );
});
