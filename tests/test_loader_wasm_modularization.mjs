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

const wasmImports = require('../web/workers/loader_wasm_imports.js');
const assetManifest = require('../web/workers/loader_asset_manifest.js');
const loader = require('../web/loader.js');

const WASM_IMPORTS_PATH = path.join(repoRoot, 'web/workers/loader_wasm_imports.js');
const ASSET_MANIFEST_PATH = path.join(repoRoot, 'web/workers/loader_asset_manifest.js');
const LOADER_PATH = path.join(repoRoot, 'web/loader.js');

function loadInClassicWorkerVm(scriptPaths, extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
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
    Response,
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

test('UMD dual loading: loader_wasm_imports.js and loader_asset_manifest.js load standalone in Node and isolated classic Worker VM contexts', () => {
  // Node CommonJS standalone exports
  assert.equal(typeof wasmImports.createHostImports, 'function');
  assert.equal(typeof wasmImports.installPthreadHostImportShim, 'function');
  assert.equal(typeof wasmImports.installSharedWasmModuleShim, 'function');
  assert.equal(typeof wasmImports.buildRuntimeModuleConfig, 'function');
  assert.equal(typeof wasmImports.inspectRuntimeExports, 'function');
  assert.equal(typeof wasmImports.createPthreadPoolCoordinator, 'function');

  assert.equal(typeof assetManifest.createWorkerBootInitPayloadsWithTransfers, 'function');
  assert.equal(typeof assetManifest.loadGuestManifest, 'function');
  assert.equal(typeof assetManifest.compileWasmModuleStreaming, 'function');
  assert.equal(typeof assetManifest.createSharedWasmModuleCache, 'function');
  assert.equal(typeof assetManifest.createMemfsPipelineDumpSyncer, 'function');
  assert.equal(typeof assetManifest.createSaveSyncController, 'function');
  assert.equal(typeof assetManifest.handleIoWorkerMessage, 'function');

  // Isolated classic Worker VM for loader_wasm_imports.js alone (no sibling scripts)
  const wasmVm = loadInClassicWorkerVm([WASM_IMPORTS_PATH]);
  assert.ok(wasmVm.PlayGta6LoaderWasmImports, 'expected globalThis.PlayGta6LoaderWasmImports');
  assert.equal(typeof wasmVm.PlayGta6LoaderWasmImports.createHostImports, 'function');
  assert.equal(typeof wasmVm.PlayGta6LoaderWasmImports.installPthreadHostImportShim, 'function');
  assert.equal(typeof wasmVm.PlayGta6LoaderWasmImports.buildRuntimeModuleConfig, 'function');
  // Re-executing in the same classic Worker scope must not throw lexical collision SyntaxErrors
  assert.doesNotThrow(() => {
    vm.runInContext(fs.readFileSync(WASM_IMPORTS_PATH, 'utf8'), wasmVm, {
      filename: WASM_IMPORTS_PATH,
    });
  });

  // Isolated classic Worker VM for loader_asset_manifest.js alone (no sibling scripts)
  const assetVm = loadInClassicWorkerVm([ASSET_MANIFEST_PATH]);
  assert.ok(
    assetVm.PlayGta6LoaderAssetManifest,
    'expected globalThis.PlayGta6LoaderAssetManifest',
  );
  assert.equal(typeof assetVm.PlayGta6LoaderAssetManifest.loadGuestManifest, 'function');
  assert.equal(typeof assetVm.PlayGta6LoaderAssetManifest.createSharedWasmModuleCache, 'function');
  assert.equal(typeof assetVm.PlayGta6LoaderAssetManifest.createSaveSyncController, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext(fs.readFileSync(ASSET_MANIFEST_PATH, 'utf8'), assetVm, {
      filename: ASSET_MANIFEST_PATH,
    });
  });

  // Combined classic Worker VM loading web/loader.js with real importScripts resolution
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

  assert.ok(imported.includes('./workers/loader_asset_manifest.js'));
  assert.ok(imported.includes('./workers/loader_wasm_imports.js'));
  assert.ok(combinedVm.PlayGta6LoaderAssetManifest);
  assert.ok(combinedVm.PlayGta6LoaderWasmImports);
  assert.ok(combinedVm.PlayGta6Loader);

  // Exact === identity in classic Worker scope
  for (const name of [
    'createHostImports',
    'createPatchedPthreadEnv',
    'buildSharedWasmModuleDylinkStub',
    'extractSharedWasmStubKey',
    'installSharedWasmModuleShim',
    'installPthreadHostImportShim',
    'bootstrapEmscriptenPthreadWorker',
    'inspectRuntimeExports',
    'auditIndirectTableAndGotFunc',
    'ensureIndirectFunctionTableCapacity',
    'createPthreadPoolCoordinator',
    'installPthreadWorkerProxy',
    'buildRuntimeModuleConfig',
    'createRuntimeModuleOptions',
    'createAudioWorkerBridge',
    'startInputSabBridge',
  ]) {
    assert.strictEqual(
      combinedVm.PlayGta6Loader[name],
      combinedVm.PlayGta6LoaderWasmImports[name],
      `Worker PlayGta6Loader.${name} must be === PlayGta6LoaderWasmImports.${name}`,
    );
  }

  for (const name of [
    'allocateHttpfsMailboxPool',
    'createWorkerBootInitPayloads',
    'createWorkerBootInitPayloadsWithTransfers',
    'loadGuestManifest',
    'getWasmMemoryTelemetry',
    'resetWasmMemoryTelemetry',
    'collectTransferableArrayBuffers',
    'releaseWireBytesFromObject',
    'stripWireBytesFromSharedModules',
    'compileWasmModuleStreaming',
    'createSharedWasmModuleCache',
    'createMemfsPipelineDumpSyncer',
    'readWasmCString',
    'createSaveSyncController',
    'createRuntimePrewarmBridge',
    'loadPrewarmWarmList',
    'readPrewarmProgress',
    'savePrewarmWarmList',
    'handleIoWorkerMessage',
  ]) {
    assert.strictEqual(
      combinedVm.PlayGta6Loader[name],
      combinedVm.PlayGta6LoaderAssetManifest[name],
      `Worker PlayGta6Loader.${name} must be === PlayGta6LoaderAssetManifest.${name}`,
    );
  }
});

test('Exact Node CommonJS === export identity between web/loader.js and extracted modules', () => {
  const wasmImportSharedExports = [
    'createWarmCmdBufferPool',
    'inspectGpuPacketBatchForPresent',
    'toTransferableArrayBuffer',
    'encodeTestFramePacket',
    'createHostImports',
    'createPatchedPthreadEnv',
    'buildSharedWasmModuleDylinkStub',
    'extractSharedWasmStubKey',
    'installSharedWasmModuleShim',
    'installPthreadHostImportShim',
    'bootstrapEmscriptenPthreadWorker',
    'inspectRuntimeExports',
    'auditIndirectTableAndGotFunc',
    'ensureIndirectFunctionTableCapacity',
    'probePlaygta6AudioRingDescriptor',
    'readPlaygta6AudioRingDescriptor',
    'attachRuntimeAudioRing',
    'resetAttachedRuntimeAudioRing',
    'scheduleAudioRingRetry',
    'createAudioWorkerInitPayload',
    'createAudioWorkerBridge',
    'startInputSabBridge',
    'createPthreadPoolCoordinator',
    'installPthreadWorkerProxy',
    'buildRuntimeModuleConfig',
    'createRuntimeModuleOptions',
  ];
  for (const name of wasmImportSharedExports) {
    assert.strictEqual(
      loader[name],
      wasmImports[name],
      `loader.${name} must be strictly === to loader_wasm_imports.${name}`,
    );
  }

  const assetManifestSharedExports = [
    'allocateHttpfsMailboxPool',
    'createWorkerBootInitPayloads',
    'createWorkerBootInitPayloadsWithTransfers',
    'loadGuestManifest',
    'getWasmMemoryTelemetry',
    'resetWasmMemoryTelemetry',
    'collectTransferableArrayBuffers',
    'releaseWireBytesFromObject',
    'stripWireBytesFromSharedModules',
    'compileWasmModuleStreaming',
    'createSharedWasmModuleCache',
    'createMemfsPipelineDumpSyncer',
    'readWasmCString',
    'createSaveSyncController',
    'createRuntimePrewarmBridge',
    'loadPrewarmWarmList',
    'readPrewarmProgress',
    'savePrewarmWarmList',
    'handleIoWorkerMessage',
  ];
  for (const name of assetManifestSharedExports) {
    assert.strictEqual(
      loader[name],
      assetManifest[name],
      `loader.${name} must be strictly === to loader_asset_manifest.${name}`,
    );
  }

  // Shared constants also match
  assert.deepEqual(loader.FAST_BOOT_EXPORT_NAMES, wasmImports.FAST_BOOT_EXPORT_NAMES);
  assert.deepEqual(loader.HOST_ABI_IMPORT_NAMES, wasmImports.HOST_ABI_IMPORT_NAMES);
  assert.equal(loader.GPU_OPCODE_PRESENT, wasmImports.GPU_OPCODE_PRESENT);
  assert.equal(loader.DEFAULT_SAVE_ROOT, assetManifest.DEFAULT_SAVE_ROOT);
  assert.equal(
    loader.DEFAULT_MEMFS_PIPELINE_DUMP_DIR,
    assetManifest.DEFAULT_MEMFS_PIPELINE_DUMP_DIR,
  );
});

test('Bare sandbox fallback when importScripts blocks sibling scripts and em-pthread early-return fast-path safety', () => {
  // 1. Coordinator bare VM where importScripts throws for ALL extracted helper scripts
  const attempted = [];
  const bareVm = loadInClassicWorkerVm([], {
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
    importScripts(scriptPath) {
      attempted.push(scriptPath);
      if (
        scriptPath.includes('loader_fault_diagnostics.js') ||
        scriptPath.includes('loader_env_helpers.js') ||
        scriptPath.includes('loader_asset_manifest.js') ||
        scriptPath.includes('loader_wasm_imports.js') ||
        scriptPath.includes('prewarm_bridge.js')
      ) {
        throw new Error(`blocked in bare sandbox: ${scriptPath}`);
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), bareVm, { filename: resolved });
    },
  });
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), bareVm, { filename: LOADER_PATH });

  assert.ok(attempted.includes('./workers/loader_asset_manifest.js'));
  assert.ok(attempted.includes('./workers/loader_wasm_imports.js'));
  assert.ok(bareVm.PlayGta6Loader, 'loader.js must still export PlayGta6Loader on bare fallback');
  assert.equal(typeof bareVm.PlayGta6Loader.createHostImports, 'function');
  assert.equal(typeof bareVm.PlayGta6Loader.createPatchedPthreadEnv, 'function');
  assert.equal(typeof bareVm.PlayGta6Loader.buildRuntimeModuleConfig, 'function');
  assert.equal(typeof bareVm.PlayGta6Loader.createSaveSyncController, 'function');
  assert.equal(
    bareVm.PlayGta6Loader.inspectGpuPacketBatchForPresent(
      bareVm.PlayGta6Loader.encodeTestFramePacket(0.1, 0.2, 0.3, 1.0),
    ).hasPresent,
    true,
  );

  // 2. em-pthread early-return fast-path MUST NOT import loader_wasm_imports.js or loader_asset_manifest.js
  const pthreadImports = [];
  let emscriptenHandler = null;
  const pthreadSelf = {
    name: 'em-pthread-7',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    onmessage: null,
    postMessage() {},
    addEventListener() {},
    removeEventListener() {},
  };
  const pthreadVm = loadInClassicWorkerVm([], {
    self: pthreadSelf,
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      Memory: WebAssembly.Memory,
    },
    importScripts(scriptPath) {
      pthreadImports.push(scriptPath);
      if (scriptPath === './dist/runtime.js') {
        emscriptenHandler = () => {};
        pthreadSelf.onmessage = emscriptenHandler;
        return;
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), pthreadVm, { filename: resolved });
    },
  });
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), pthreadVm, { filename: LOADER_PATH });

  assert.deepEqual(pthreadImports, ['./workers/httpfs_mailbox.js', './dist/runtime.js']);
  assert.equal(pthreadSelf.onmessage, emscriptenHandler);
  assert.equal(pthreadVm.PlayGta6LoaderWasmImports, undefined);
  assert.equal(pthreadVm.PlayGta6LoaderAssetManifest, undefined);
});

test('loader_wasm_imports standalone behaviors: host imports, Instance shim, dylink stub, export audit, and table growth', async () => {
  // Run inside an isolated VM with ZERO sibling scripts to prove standalone self-sufficiency
  const isolated = loadInClassicWorkerVm([WASM_IMPORTS_PATH]).PlayGta6LoaderWasmImports;

  // 1. createHostImports: host_log (Wasm64 BigInt ptr) + host_wgpu_submit Present detection
  const mem = new WebAssembly.Memory({ initial: 1, maximum: 1 });
  const msgBytes = new TextEncoder().encode('hello wasm64');
  const pktBytes = new Uint8Array(isolated.encodeTestFramePacket(0.2, 0.4, 0.6, 1.0));
  const u8 = new Uint8Array(mem.buffer);
  u8.set(msgBytes, 32);
  u8.set(pktBytes, 128);

  const logs = [];
  const presents = [];
  const submits = [];
  const host = isolated.createHostImports({
    memory: mem,
    log: (s) => logs.push(s),
    report: () => {},
    onFirstPresent: (d) => presents.push(d),
    wgpuSubmit: (b) => submits.push(b.byteLength),
  });
  host.env.host_log(32n, BigInt(msgBytes.byteLength));
  host.env.host_wgpu_submit(128n, BigInt(pktBytes.byteLength));
  host.env.host_wgpu_submit(128n, BigInt(pktBytes.byteLength));

  assert.deepEqual(logs, ['hello wasm64']);
  assert.equal(presents.length, 1);
  assert.deepEqual(submits, [40, 40]);

  // 2. createPatchedPthreadEnv: replaces .stub === true on frozen env while preserving real fns
  const stubLog = () => {
    throw new Error('stub');
  };
  stubLog.stub = true;
  const realCustom = () => 123;
  const frozenEnv = Object.freeze({ host_log: stubLog, customFn: realCustom });
  const patched = isolated.createPatchedPthreadEnv(frozenEnv, host.env, new Set(['host_log']));
  assert.strictEqual(patched.host_log, host.env.host_log);
  assert.strictEqual(patched.customFn, realCustom);

  // 3. buildSharedWasmModuleDylinkStub + extractSharedWasmStubKey round-trip
  const minimalWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const compiledMod = new WebAssembly.Module(minimalWasm);
  const stubBytes = isolated.buildSharedWasmModuleDylinkStub(
    compiledMod,
    'guest_part_0.wasm',
    WebAssembly,
  );
  assert.ok(stubBytes instanceof Uint8Array && stubBytes.byteLength > 8);
  assert.equal(isolated.extractSharedWasmStubKey(stubBytes), 'guest_part_0.wasm');

  // 4. installSharedWasmModuleShim intercepts fetch + WebAssembly.compile for cached side module
  const mockScope = {
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      compile: WebAssembly.compile.bind(WebAssembly),
      instantiate: WebAssembly.instantiate.bind(WebAssembly),
    },
    Response,
    fetch: async () => {
      throw new Error('should not hit network');
    },
  };
  const restoreShim = isolated.installSharedWasmModuleShim(mockScope, {
    resolveSharedModule: (key) => (String(key).includes('guest_part_0.wasm') ? compiledMod : null),
  });
  try {
    const resp = await mockScope.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
    const buf = await resp.arrayBuffer();
    const gotMod = await mockScope.WebAssembly.compile(new Uint8Array(buf).slice());
    assert.strictEqual(gotMod, compiledMod);
  } finally {
    restoreShim();
  }

  // 5. inspectRuntimeExports & ensureIndirectFunctionTableCapacity
  const summary = isolated.inspectRuntimeExports({
    _playgta6_audio_ring() {},
    _playgta6_get_input_state_ptr() {},
  });
  assert.equal(summary.hasMain, false);
  assert.equal(summary.mode, 'fast-boot');
  assert.ok(summary.fastBootExports.includes('playgta6_audio_ring'));
  assert.ok(summary.fastBootExports.includes('playgta6_get_input_state_ptr'));

  const table = new WebAssembly.Table({ element: 'anyfunc', initial: 4 });
  const growRes = isolated.ensureIndirectFunctionTableCapacity(
    { env: { __indirect_function_table: table, __table_base: 2 } },
    12,
  );
  assert.equal(growRes.grew, true);
  assert.equal(growRes.currentLength, 12);
});

test('loader_asset_manifest standalone behaviors: boot payloads, manifest/locateFile, wire-byte telemetry, MEMFS dump/save sync, and IO messages', async () => {
  const isolated = loadInClassicWorkerVm([ASSET_MANIFEST_PATH]).PlayGta6LoaderAssetManifest;
  isolated.resetWasmMemoryTelemetry();

  // 1. createWorkerBootInitPayloadsWithTransfers: transfers PGIM + shaderPack ArrayBuffers
  const pgimBuf = new ArrayBuffer(64);
  const shaderBuf = new ArrayBuffer(128);
  const canvas = { id: 'offscreen' };
  const inits = isolated.createWorkerBootInitPayloadsWithTransfers({
    canvas,
    width: 1280,
    height: 720,
    dataBase: '/data/',
    shaderPackUrl: '/boot/shaders.wgpk',
    pgimBuffer: pgimBuf,
    shaderPackBuffer: shaderBuf,
  });
  assert.equal(inits.ioInit.pgimBuffer, pgimBuf);
  assert.equal(inits.ioTransferList.length, 1);
  assert.strictEqual(inits.ioTransferList[0], pgimBuf);
  assert.equal(inits.gpuInit.shaderPackBuffer, shaderBuf);
  assert.equal(inits.gpuInit.streamThresholdBytes, 64 * 1024 * 1024);
  assert.equal('streamShaders' in inits.gpuInit, false);
  assert.equal(inits.gpuTransferList.length, 2);
  assert.strictEqual(inits.gpuTransferList[0], canvas);
  assert.strictEqual(inits.gpuTransferList[1], shaderBuf);
  assert.equal(inits.transferredArrayBufferCount, 2);

  // 2. loadGuestManifest + createRuntimeLocateFile progress tracking
  const manifest = await isolated.loadGuestManifest({
    url: './dist/guest_manifest.json',
    fetchFn: async () => ({
      ok: true,
      json: async () => ({
        indirect_dispatch: 'shard',
        side_modules: [
          { path: 'dist/guest_part_0.wasm', wasm_bytes: 1024 * 1024 },
          { path: 'dist/guest_part_1.wasm', wasm_bytes: 512 * 1024 },
        ],
        wasm_metrics: { total_table_size: 5200 },
      }),
    }),
  });
  assert.ok(manifest);
  assert.equal(manifest.indirectDispatch, 'shard');
  assert.equal(manifest.sideModuleCount, 2);

  const progressEvents = [];
  const locateFile = isolated.createRuntimeLocateFile(
    'http://127.0.0.1:8080/dist/runtime.js',
    undefined,
    {
      sideModuleNames: manifest.sideModules,
      onProgress: (ev) => progressEvents.push(ev),
    },
  );
  locateFile('guest_part_0.wasm');
  locateFile('guest_part_1.wasm');
  assert.equal(locateFile.getProgress().loadedCount, 2);
  assert.equal(locateFile.getProgress().complete, true);
  assert.equal(progressEvents.length, 2);

  // 3. Shared Wasm module cache deduplicates compiles & drops raw wire bytes
  const minimalWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const cache = isolated.createSharedWasmModuleCache();
  const holder = { raw: minimalWasm.slice().buffer };
  const m1 = await cache.compileAndShare('guest_part_0.wasm', holder.raw, {
    owner: holder,
    ownerKey: 'raw',
  });
  const m2 = await cache.compileAndShare('guest_part_0.wasm', minimalWasm.slice().buffer);
  assert.strictEqual(m1, m2);
  assert.equal(holder.raw, null);
  assert.ok(isolated.getWasmMemoryTelemetry().wireBytesReleased >= 8);

  // 4. readWasmCString + createSaveSyncController standalone
  const heap = new Uint8Array(256);
  const pathBytes = new TextEncoder().encode('/userdata/saves/slot0');
  heap.set(pathBytes, 16);
  assert.equal(isolated.readWasmCString({ HEAPU8: heap }, 16n), '/userdata/saves/slot0');

  const saved = new Map();
  const saveCtrl = isolated.createSaveSyncController({
    userdataStore: {
      saveFile: async (p, bytes) => {
        saved.set(p, new Uint8Array(bytes));
      },
      listFiles: async () => Array.from(saved.keys()),
      deleteFile: async (p) => saved.delete(p),
    },
    setIntervalFn: null,
  });
  const mockFs = {
    isDir: (m) => m === 0o040755,
    isFile: (m) => m === 0o100644,
    stat: (p) =>
      p === '/userdata/saves/slot0'
        ? { mode: 0o040755, mtime: 1000 }
        : p === '/userdata/saves/slot0/a.bin'
          ? { mode: 0o100644, mtime: 1000 }
          : (() => {
              const e = new Error('ENOENT');
              e.code = 'ENOENT';
              throw e;
            })(),
    readdir: (p) => (p === '/userdata/saves/slot0' ? ['.', '..', 'a.bin'] : []),
    readFile: () => new Uint8Array([9, 8, 7]),
  };
  const stats = await saveCtrl.flush({
    module: {
      HEAPU8: heap,
      FS: mockFs,
      _playgta6_storage_generation: () => 1n,
      _playgta6_storage_take_changed: () => 16n,
    },
  });
  assert.equal(stats.lastPersistedGeneration, '1');
  assert.equal(stats.persistedFiles, 1);
  assert.deepEqual(saved.get('/userdata/saves/slot0/a.bin'), new Uint8Array([9, 8, 7]));

  // 5. handleIoWorkerMessage standalone
  const ioState = { mailboxAttached: false, mailboxLanes: 0, lastStats: null };
  const forwarded = [];
  assert.equal(
    isolated.handleIoWorkerMessage(
      { mailboxAttached: true, mailboxLanes: 8 },
      { state: ioState, postToMain: (m) => forwarded.push(m) },
    ),
    true,
  );
  assert.equal(ioState.mailboxAttached, true);
  assert.equal(ioState.mailboxLanes, 8);
  assert.equal(forwarded.length, 1);
  assert.equal(forwarded[0].type, 'io-stats');
});

test('web/loader.js line count stays well below 7,000 lines after modularization', () => {
  const lineCount = fs.readFileSync(LOADER_PATH, 'utf8').split(/\r?\n/).length;
  assert.ok(
    lineCount < 7000,
    `Expected web/loader.js to be < 7000 lines after extraction, got ${lineCount}`,
  );
});
