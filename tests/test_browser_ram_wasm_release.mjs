import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');

const loaderMod = require('../web/loader.js');
const wasmImportsMod = require('../web/workers/loader_wasm_imports.js');
const preloaderMod = require('../web/runtime/pgim_preloader.js');

const {
  PTHREAD_CMD_LOAD,
  getLoaderStatus,
  getLoaderMemoryStats,
  getWasmMemoryTelemetry,
  resetWasmMemoryTelemetry,
  getRetainedWireBytesEstimate,
  releasePreloadedWireBytes,
  scrubEmscriptenModuleWireBytes,
  compileWasmModuleStreaming,
  createSharedWasmModuleCache,
  buildRuntimeModuleConfig,
  createPthreadPoolCoordinator,
  installSharedWasmModuleShim,
  bootstrapEmscriptenPthreadWorker,
} = loaderMod;

const {
  PgimPreloader,
  isDetachedArrayBuffer,
  releaseBootBundleBytes,
} = preloaderMod;

function makeMinimalWasmBytes(extraPayload = 0) {
  if (extraPayload <= 0) {
    return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  }
  const payloadLen = Math.min(100, extraPayload);
  const secLen = 2 + payloadLen;
  const out = new Uint8Array(8 + 2 + secLen);
  out.set([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x00, secLen, 0x01, 0x78], 0);
  return out;
}

function makeMemoryImportWasmBytes() {
  const sec = (id, payload) => [id, payload.length, ...payload];
  const importSec = sec(0x02, [
    0x01,
    0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x01, 0x01, 0x01,
  ]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...importSec]);
}

function buildValidPgimBytes(payloadSize = 4096) {
  const headerBytes = 64;
  const sectionBytes = 64;
  const payloadOffset = 4096;
  const totalBytes = payloadOffset + payloadSize;
  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes[0] = 0x50;
  bytes[1] = 0x47;
  bytes[2] = 0x49;
  bytes[3] = 0x4d;
  view.setUint32(4, 1, true);
  view.setUint32(8, headerBytes, true);
  view.setUint32(12, sectionBytes, true);
  view.setUint32(16, 0, true);
  view.setUint32(20, 4096, true);
  view.setBigUint64(24, 0x140000000n, true);
  view.setUint32(32, 0x1000 + payloadSize, true);
  view.setUint32(36, 0x1000, true);
  view.setUint32(40, 0x1000, true);
  view.setUint32(44, 1, true);
  view.setUint32(48, 0, true);
  view.setUint32(52, 0, true);
  view.setBigUint64(56, BigInt(totalBytes), true);
  bytes.set(new TextEncoder().encode('.data'), headerBytes);
  view.setUint32(headerBytes + 16, 0x1000, true);
  view.setUint32(headerBytes + 20, payloadSize, true);
  view.setUint32(headerBytes + 24, 0b011, true);
  view.setUint32(headerBytes + 28, 0, true);
  view.setBigUint64(headerBytes + 32, BigInt(payloadOffset), true);
  view.setBigUint64(headerBytes + 40, BigInt(payloadSize), true);
  view.setBigUint64(headerBytes + 48, 0n, true);
  view.setUint32(headerBytes + 56, 0, true);
  view.setUint32(headerBytes + 60, 0, true);
  for (let i = 0; i < payloadSize; i += 1) {
    bytes[payloadOffset + i] = (i * 17 + 3) & 0xff;
  }
  return bytes;
}

function buildValidWgpkBytes(shaderCount = 1) {
  const wgsl = new TextEncoder().encode('@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }');
  const headerSize = 16;
  const entrySize = 20;
  const dataOffset = headerSize + shaderCount * entrySize;
  const total = dataOffset + shaderCount * wgsl.byteLength;
  const buf = new ArrayBuffer(total);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes.set([0x57, 0x47, 0x50, 0x4b], 0); // WGPK
  view.setUint32(4, 1, true);
  view.setUint32(8, shaderCount, true);
  view.setUint32(12, 0, true);
  for (let i = 0; i < shaderCount; i += 1) {
    const eOff = headerSize + i * entrySize;
    view.setBigUint64(eOff, BigInt(i + 1), true);
    view.setUint32(eOff + 8, dataOffset + i * wgsl.byteLength, true);
    view.setUint32(eOff + 12, wgsl.byteLength, true);
    view.setUint32(eOff + 16, 0, true);
    bytes.set(wgsl, dataOffset + i * wgsl.byteLength);
  }
  return bytes;
}

test('#2391 compileStreaming + fallback compile paths release wire bytes and update loader memory telemetry', async () => {
  resetWasmMemoryTelemetry();
  wasmImportsMod.resetWasmImportsMemoryStats();

  const part0Bytes = makeMinimalWasmBytes(32);
  const part1Bytes = makeMinimalWasmBytes(48);

  // 1. Streaming compile through installSharedWasmModuleShim tracks streamingCompiledSideModules
  //    and never calls arrayBuffer().
  let streamingArrayBufferCalls = 0;
  const compiledByUrl = new Map();
  const mockScope = {
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      compile: WebAssembly.compile.bind(WebAssembly),
      instantiate: WebAssembly.instantiate.bind(WebAssembly),
      compileStreaming: async (respPromise) => {
        const resp = await respPromise;
        assert.ok(resp.url.includes('guest_part_0.wasm'));
        return WebAssembly.compile(part0Bytes);
      },
      instantiateStreaming: async (respPromise, imports) => {
        const resp = await respPromise;
        const mod = await WebAssembly.compile(part1Bytes);
        const instance = await WebAssembly.instantiate(mod, imports || {});
        return { module: mod, instance };
      },
    },
  };

  const restoreShim = installSharedWasmModuleShim(mockScope, {
    onModuleCompiled: (url, mod, meta) => {
      compiledByUrl.set(url, { mod, meta });
    },
  });

  const streamResp0 = {
    url: 'http://127.0.0.1:8080/dist/guest_part_0.wasm',
    bodyUsed: false,
    arrayBuffer: async () => {
      streamingArrayBufferCalls += 1;
      throw new Error('arrayBuffer() must not be called on compileStreaming path');
    },
  };
  const mod0 = await mockScope.WebAssembly.compileStreaming(Promise.resolve(streamResp0));
  assert.ok(mod0 instanceof WebAssembly.Module);
  assert.equal(streamingArrayBufferCalls, 0);
  assert.equal(compiledByUrl.get(streamResp0.url).meta.streaming, true);

  const streamResp1 = {
    url: 'http://127.0.0.1:8080/dist/guest_part_1.wasm',
    bodyUsed: false,
  };
  const inst1 = await mockScope.WebAssembly.instantiateStreaming(Promise.resolve(streamResp1), {});
  assert.ok(inst1.module instanceof WebAssembly.Module);
  assert.equal(compiledByUrl.get(streamResp1.url).meta.streaming, true);
  restoreShim();

  const statsAfterStreaming = getLoaderMemoryStats();
  assert.equal(statsAfterStreaming.streamingCompiledSideModules, 2);
  assert.equal(statsAfterStreaming.retainedWireBytesEstimate, 0);

  // 2. Fallback compile path (non-wasm MIME / Map-owned wire buffer) immediately drops wire bytes.
  const ownerMap = new Map([['guest_part_2.wasm', part1Bytes.buffer.slice(0)]]);
  const fallbackRes = await compileWasmModuleStreaming(ownerMap.get('guest_part_2.wasm'), {
    owner: ownerMap,
    ownerKey: 'guest_part_2.wasm',
  });
  assert.ok(fallbackRes.module instanceof WebAssembly.Module);
  assert.equal(fallbackRes.streaming, false);
  assert.equal(ownerMap.size, 0, 'owner Map must have zero retained ArrayBuffers');

  // 3. createInstantiateWasmHandler falls back cleanly when instantiateStreaming rejects before bodyUsed
  //    and drops wire bytes immediately while updating releasedWireBytesTotal.
  const runtimeWasmBytes = makeMemoryImportWasmBytes();
  let streamingAttempted = 0;
  const mockWasmNs = {
    Module: WebAssembly.Module,
    Instance: WebAssembly.Instance,
    compile: WebAssembly.compile.bind(WebAssembly),
    instantiate: WebAssembly.instantiate.bind(WebAssembly),
    instantiateStreaming: async () => {
      streamingAttempted += 1;
      throw new TypeError('simulated streaming rejection before reading body');
    },
  };
  const fakeResp = new Response(runtimeWasmBytes, {
    status: 200,
    headers: { 'content-type': 'application/wasm' },
  });
  const instantiateHandler = wasmImportsMod.createInstantiateWasmHandler({
    wasmApi: mockWasmNs,
    fetchFn: async () => fakeResp,
  });
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
  const instRes = await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('instantiateWasm fallback timed out')), 2000);
    instantiateHandler({ env: { memory } }, (instance, mod) => {
      clearTimeout(t);
      resolve({ instance, mod });
    });
  });
  assert.equal(streamingAttempted, 1);
  assert.ok(instRes.instance instanceof WebAssembly.Instance);
  assert.ok(instRes.mod instanceof WebAssembly.Module);
  await Promise.resolve();

  const statsAfterFallback = getLoaderMemoryStats();
  assert.equal(
    statsAfterFallback.releasedWireBytesTotal,
    part1Bytes.byteLength + runtimeWasmBytes.byteLength,
  );
  assert.equal(
    statsAfterFallback.releasedWireBytesTotal,
    getWasmMemoryTelemetry().wireBytesReleased,
  );
  assert.equal(statsAfterFallback.retainedWireBytesEstimate, 0);
  assert.equal(getLoaderStatus().releasedWireBytesTotal, statsAfterFallback.releasedWireBytesTotal);
  assert.equal(getLoaderStatus().retainedWireBytesEstimate, 0);
  assert.equal(getLoaderStatus().streamingCompiledSideModules, 2);
});

test('#2391 buildRuntimeModuleConfig scrubs Emscripten caches (preloadedImages, sharedModulesByName, wasmBinary) and tracks retainedWireBytesEstimate', async () => {
  resetWasmMemoryTelemetry();
  wasmImportsMod.resetWasmImportsMemoryStats();

  const compiledSide0 = await WebAssembly.compile(makeMinimalWasmBytes(16));
  const compiledSide1 = await WebAssembly.compile(makeMinimalWasmBytes(24));
  const pendingMainWire = makeMemoryImportWasmBytes().buffer;

  const hybridSharedArray = [
    { name: 'guest_part_0.wasm', module: compiledSide0, bytes: new Uint8Array(256) },
    new ArrayBuffer(128),
  ];
  const hybridSharedByName = new Map([
    ['guest_part_1.wasm', { module: compiledSide1, wireBytes: new ArrayBuffer(512) }],
    ['stray.wasm', new Uint8Array(64)],
  ]);

  const cfg = buildRuntimeModuleConfig({
    runtimeScriptUrl: 'http://127.0.0.1:8080/dist/runtime.js',
    wasmBinary: pendingMainWire,
    sharedModules: hybridSharedArray,
    sharedModulesByName: hybridSharedByName,
  });

  // Wire bytes attached to sharedModules & sharedModulesByName were stripped immediately,
  // while compiled WebAssembly.Module handles remain intact.
  assert.equal(cfg.sharedModules.length, 1);
  assert.equal(cfg.sharedModules[0], compiledSide0);
  assert.equal(hybridSharedArray[0].bytes, null);
  assert.equal(hybridSharedArray[1], null);
  assert.equal(cfg.sharedModulesByName['guest_part_1.wasm'], compiledSide1);
  assert.equal(hybridSharedByName.has('stray.wasm'), false);
  assert.equal(hybridSharedByName.get('guest_part_1.wasm').wireBytes, null);

  // Unconsumed pendingMainWire is accurately reflected in retainedWireBytesEstimate.
  assert.equal(cfg.getRetainedWireBytes(), pendingMainWire.byteLength);
  assert.equal(getRetainedWireBytesEstimate(), pendingMainWire.byteLength);
  assert.equal(getLoaderMemoryStats().retainedWireBytesEstimate, pendingMainWire.byteLength);

  // Simulate Emscripten Module carrying wasmBinary, preloadedImages, preloadedAudios, and sharedModulesByName.
  const fakeMemory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
  const fakeEmscriptenModule = {
    wasmMemory: fakeMemory,
    HEAPU8: new Uint8Array(fakeMemory.buffer),
    wasmBinary: new Uint8Array(1024),
    preloadedImages: {
      'splash.png': new ArrayBuffer(2048),
      'icon.png': { data: new Uint8Array(512), width: 16 },
    },
    preloadedAudios: new Map([['boot.wav', new ArrayBuffer(4096)]]),
    sharedModules: [compiledSide0, new ArrayBuffer(384)],
    sharedModulesByName: {
      'guest_part_0.wasm': { module: compiledSide0, buffer: new ArrayBuffer(768) },
      'orphan.wasm': new Uint8Array(128),
    },
  };

  cfg.onRuntimeInitialized.call(fakeEmscriptenModule);

  // Every raw wire/preload buffer on Module is nulled/deleted, while wasmMemory & compiled Modules stay intact!
  assert.equal(fakeEmscriptenModule.wasmBinary, null);
  assert.equal(fakeEmscriptenModule.preloadedImages['splash.png'], null);
  assert.equal(fakeEmscriptenModule.preloadedImages['icon.png'].data, null);
  assert.equal(fakeEmscriptenModule.preloadedImages['icon.png'].width, 16);
  assert.equal(fakeEmscriptenModule.preloadedAudios.size, 0);
  assert.equal(fakeEmscriptenModule.sharedModules[0], compiledSide0);
  assert.equal(fakeEmscriptenModule.sharedModules[1], null);
  assert.equal(fakeEmscriptenModule.sharedModulesByName['guest_part_0.wasm'].module, compiledSide0);
  assert.equal(fakeEmscriptenModule.sharedModulesByName['guest_part_0.wasm'].buffer, null);
  assert.equal(fakeEmscriptenModule.sharedModulesByName['orphan.wasm'], null);
  assert.equal(fakeEmscriptenModule.wasmMemory, fakeMemory, 'wasmMemory must never be stripped');
  assert.ok(fakeEmscriptenModule.HEAPU8 instanceof Uint8Array, 'HEAPU8 must never be stripped');

  // Pending wire bytes were also released on init so retained estimate drops to 0.
  assert.equal(cfg.getRetainedWireBytes(), 0);
  assert.equal(getRetainedWireBytesEstimate(), 0);

  const memStats = getLoaderMemoryStats();
  assert.equal(memStats.retainedWireBytesEstimate, 0);
  assert.ok(
    memStats.releasedWireBytesTotal >=
      256 + 128 + 512 + 64 + pendingMainWire.byteLength + 1024 + 2048 + 512 + 4096 + 384 + 768 + 128,
  );

  // Idempotent explicit releasePreloadedWireBytes() does not throw and keeps estimate at 0.
  const secondRel = cfg.releasePreloadedWireBytes();
  assert.equal(secondRel.releasedBytes, 0);
  assert.equal(getRetainedWireBytesEstimate(), 0);
  cfg.destroy();
});

test('#2391 pthread postMessage NEVER sends raw side-module ArrayBuffers and releases staging maps on initial hydration or releasePreloadedWireBytes()', async () => {
  resetWasmMemoryTelemetry();
  wasmImportsMod.resetWasmImportsMemoryStats();

  const sideMod0 = await WebAssembly.compile(makeMinimalWasmBytes(16));
  const sideMod1 = await WebAssembly.compile(makeMinimalWasmBytes(32));
  const mainMod = await WebAssembly.compile(makeMinimalWasmBytes(8));

  const cache = createSharedWasmModuleCache();
  cache.setModule('guest_part_0.wasm', sideMod0, 990 * 1024 * 1024);
  cache.setModule('guest_part_1.wasm', sideMod1, 304 * 1024 * 1024);

  let hydratedNotifications = 0;
  const stagingMap = new Map([
    ['guest_part_0.wasm', new ArrayBuffer(1024)],
    ['guest_part_1.wasm', new Uint8Array(2048)],
  ]);

  const coordinator = createPthreadPoolCoordinator({
    maxConcurrentPthreadLoads: 2,
    getSharedModules: () => cache.getSharedModulesArray(),
    getSharedModuleNames: () => cache.getSharedModuleNames(),
    onInitialPthreadsHydrated: () => {
      hydratedNotifications += 1;
    },
  });
  coordinator.registerTemporaryStagingMap(stagingMap);

  const makeMockWorker = () => {
    const received = [];
    return {
      received,
      postMessage(msg, transfer) {
        received.push({ msg, transfer: Array.isArray(transfer) ? transfer.slice() : [] });
      },
      terminate() {},
    };
  };

  const w1 = coordinator.registerWorker(makeMockWorker(), { name: 'em-pthread-1' });
  const w2 = coordinator.registerWorker(makeMockWorker(), { name: 'em-pthread-2' });

  const strayWasmBinary = new ArrayBuffer(4096);
  const straySideWire = new ArrayBuffer(8192);
  const strayGuestWire = new ArrayBuffer(16384);
  const keepNonWireTransfer = new ArrayBuffer(64);

  w1.postMessage(
    {
      cmd: PTHREAD_CMD_LOAD,
      wasmModule: mainMod,
      wasmBinary: strayWasmBinary,
      sharedModules: [{ name: 'guest_part_0.wasm', module: sideMod0, buffer: straySideWire }],
      sharedModulesByName: { 'guest_part_1.wasm': { module: sideMod1, bytes: new Uint8Array(512) } },
      guestModuleBytes: new Map([['guest_part_0.wasm', strayGuestWire]]),
      sideModuleBytes: { 'guest_part_1.wasm': new ArrayBuffer(256) },
      preloadedImages: { 'tex.bin': new ArrayBuffer(128) },
      customPayload: keepNonWireTransfer,
    },
    [strayWasmBinary, straySideWire, strayGuestWire, keepNonWireTransfer],
  );

  w2.postMessage({
    cmd: PTHREAD_CMD_LOAD,
    wasmModule: mainMod,
  });

  // Verify w1 received ONLY compiled WebAssembly.Module handles, ZERO raw side-module wire ArrayBuffers,
  // and stripped wire ArrayBuffers were pruned from the transferList while keeping unrelated buffers.
  const load1 = w1.received.find((r) => r.msg && r.msg.cmd === PTHREAD_CMD_LOAD);
  assert.ok(load1);
  assert.equal(load1.msg.wasmBinary, null);
  assert.equal(load1.msg.sharedModules.length, 2);
  assert.equal(load1.msg.sharedModules[0], sideMod0);
  assert.equal(load1.msg.sharedModules[1], sideMod1);
  assert.equal(load1.msg.sharedModulesByName['guest_part_1.wasm'].module, sideMod1);
  assert.equal(load1.msg.sharedModulesByName['guest_part_1.wasm'].bytes, null);
  assert.equal(load1.msg.guestModuleBytes.size, 0);
  assert.equal(load1.msg.sideModuleBytes['guest_part_1.wasm'], null);
  assert.equal(load1.msg.preloadedImages['tex.bin'], null);
  assert.deepEqual(load1.transfer, [keepNonWireTransfer], 'stripped wire buffers must be pruned from transferList');

  // Temporary staging map stays alive until all initial pthreads finish loading.
  assert.equal(hydratedNotifications, 0);
  coordinator.notifyWorkerLoaded(w1);
  assert.equal(hydratedNotifications, 0, 'must wait for all spawned initial pthreads to load');
  coordinator.notifyWorkerLoaded(w2);
  assert.equal(hydratedNotifications, 1, 'onInitialPthreadsHydrated fires once all initial pthreads load');
  assert.equal(stagingMap.size, 0, 'temporary staging map must be cleared automatically on hydration');

  // Even post-load messages to a loaded pthread must strip stray side-module wire bytes.
  const postLoadStray = new ArrayBuffer(512);
  w1.postMessage({ cmd: 'run', sideModuleBytes: { 'guest_part_0.wasm': postLoadStray } }, [postLoadStray]);
  const postDelivery = w1.received[w1.received.length - 1];
  assert.equal(postDelivery.msg.sideModuleBytes['guest_part_0.wasm'], null);
  assert.deepEqual(postDelivery.transfer, []);

  // Verify pthread-side bootstrapEmscriptenPthreadWorker also scrubs incoming sharedModulesByName wire bytes.
  const listeners = [];
  const pthreadScope = {
    name: 'em-pthread-1',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    WebAssembly: { Module: WebAssembly.Module, Instance: WebAssembly.Instance },
    addEventListener(type, fn) {
      if (type === 'message') listeners.push(fn);
    },
    removeEventListener(type, fn) {
      const idx = listeners.indexOf(fn);
      if (idx >= 0) listeners.splice(idx, 1);
    },
  };
  const handle = bootstrapEmscriptenPthreadWorker({ scope: pthreadScope, importScriptsFn: () => {} });
  const incomingByName = { 'guest_part_0.wasm': { module: sideMod0, buffer: new ArrayBuffer(256) } };
  listeners[0]({
    data: {
      __playgta6_shared_modules_by_name: incomingByName,
    },
  });
  assert.equal(handle.getSharedModuleByName('guest_part_0.wasm'), sideMod0);
  assert.equal(incomingByName['guest_part_0.wasm'].buffer, null);
  handle.cleanup();
});

test('#2391 loader.js VM self.onmessage handles release-preloaded-wire-bytes and sharedModulesByName cleanly', async () => {
  const loaderPath = path.join(repoRoot, 'web/loader.js');
  const loaderSource = fs.readFileSync(loaderPath, 'utf8');
  const mainMessages = [];
  const workersByScript = new Map();

  class MockBroadcastChannel {
    postMessage() {}
    close() {}
  }

  class MockWorker {
    constructor(script) {
      this.script = script;
      this.onmessage = null;
      this.posted = [];
      workersByScript.set(script, this);
    }
    postMessage(msg, transfer) {
      this.posted.push({ msg, transfer: transfer || [] });
    }
  }

  const workerSelf = {
    name: '',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    Worker: MockWorker,
    onmessage: null,
    postMessage(msg) {
      mainMessages.push(msg);
    },
  };

  const sandbox = {
    self: workerSelf,
    globalThis: null,
    URL,
    BroadcastChannel: MockBroadcastChannel,
    Worker: MockWorker,
    WebAssembly,
    indexedDB: null,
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
    setTimeout,
    clearTimeout,
    queueMicrotask,
    fetch: async () => ({ ok: false, status: 404 }),
    importScripts(scriptPath) {
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), context, { filename: resolved });
    },
  };
  sandbox.globalThis = sandbox;
  const context = vm.createContext(sandbox);
  vm.runInContext(loaderSource, context, { filename: loaderPath });

  const compiledSide = await WebAssembly.compile(makeMinimalWasmBytes(16));
  const pendingWasm = makeMemoryImportWasmBytes().buffer;
  const sideBytesMap = new Map([['guest_part_1.wasm', new ArrayBuffer(2048)]]);
  const sharedByName = {
    'guest_part_0.wasm': { module: compiledSide, bytes: new Uint8Array(512) },
  };
  const initMsg = {
    canvas: { id: 'offscreen' },
    width: 1280,
    height: 720,
    dataBase: '/data/',
    wasmBinary: pendingWasm,
    sideModuleBytes: sideBytesMap,
    sharedModulesByName: sharedByName,
    preloadedImages: { 'boot.png': new ArrayBuffer(256) },
  };

  // Deliver init without letting child workers report ready yet, so pending buffers are staged.
  workerSelf.onmessage({ data: initMsg });
  assert.equal(initMsg.wasmBinary, null);
  assert.equal(initMsg.sideModuleBytes, null);
  assert.equal(initMsg.sharedModulesByName, null);
  assert.equal(initMsg.preloadedImages['boot.png'], null);
  assert.equal(sharedByName['guest_part_0.wasm'].bytes, null);
  assert.equal(sharedByName['guest_part_0.wasm'].module, compiledSide);

  // Retained wire bytes should reflect the pending staging buffers before release.
  const beforeRelease = sandbox.PlayGta6Loader.getLoaderMemoryStats();
  assert.equal(beforeRelease.retainedWireBytesEstimate, pendingWasm.byteLength + 2048);

  // Send explicit release-preloaded-wire-bytes message.
  workerSelf.onmessage({ data: { type: 'release-preloaded-wire-bytes', id: 77 } });
  const reply = mainMessages.find((m) => m.type === 'preloaded-wire-bytes-released' && m.id === 77);
  assert.ok(reply, 'loader must reply with preloaded-wire-bytes-released');
  assert.equal(reply.retainedWireBytesEstimate, 0);
  assert.equal(reply.releasedBytes, pendingWasm.byteLength + 2048);
  assert.equal(sideBytesMap.size, 0);
  assert.equal(reply.memoryStats.retainedWireBytesEstimate, 0);
  assert.ok(reply.memoryStats.releasedWireBytesTotal >= pendingWasm.byteLength + 2048 + 512);
});

test('#2391 PgimPreloader releaseBuffer(), dispose(), auto transfer-detachment check, and zero-copy single-chunk / chunk cleanup', async () => {
  const pgimBytes = buildValidPgimBytes(8192);
  const pgimByteLen = pgimBytes.byteLength;
  const pgimOriginalBuf = pgimBytes.buffer;

  // 1. Single-chunk 206 Range response reuses backing ArrayBuffer zero-copy (no duplicate slice on Window).
  const singleRangePreloader = new PgimPreloader({
    chunkSize: pgimByteLen * 2,
    fetchImpl: async (url, init) => {
      if (init && init.method === 'HEAD') {
        return {
          ok: true,
          status: 200,
          headers: {
            get: (k) => {
              const lower = k.toLowerCase();
              if (lower === 'accept-ranges') return 'bytes';
              if (lower === 'content-length') return String(pgimByteLen);
              if (lower === 'etag') return '"v1-single"';
              return null;
            },
          },
        };
      }
      return {
        ok: true,
        status: 206,
        headers: {
          get: (k) => {
            const lower = k.toLowerCase();
            if (lower === 'content-range') {
              return `bytes 0-${pgimByteLen - 1}/${pgimByteLen}`;
            }
            if (lower === 'content-length') return String(pgimByteLen);
            if (lower === 'etag') return '"v1-single"';
            return null;
          },
        },
        arrayBuffer: async () => pgimOriginalBuf,
      };
    },
  });

  const singleRes = await singleRangePreloader.preloadPgim('/boot/single.pgim');
  assert.equal(singleRes.transport, 'range');
  assert.equal(singleRes.buffer, pgimOriginalBuf, 'single-chunk 206 must reuse ArrayBuffer zero-copy');
  assert.equal(singleRangePreloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, pgimByteLen);

  // Simulate Window -> Worker zero-copy transfer detaching `singleRes.buffer` via structuredClone transfer.
  const cloned = structuredClone(singleRes.buffer, { transfer: [singleRes.buffer] });
  assert.equal(cloned.byteLength, pgimByteLen);
  assert.equal(isDetachedArrayBuffer(singleRes.buffer, pgimByteLen), true);

  // Automatic detachment pruning clears stale detached references on `singleRes` while preserving metadata.
  const pruned = singleRangePreloader.pruneDetachedBuffers();
  assert.equal(pruned.detachedBuffersCleared, 1);
  assert.equal(pruned.releasedBytes, pgimByteLen);
  assert.equal(singleRes.buffer, null, 'detached buffer reference must be cleared on result');
  assert.equal(singleRes.bytes, null, 'detached bytes view reference must be cleared on result');
  assert.equal(singleRes.header.magic, 'PGIM', 'metadata must remain intact');
  const afterPruneTel = singleRangePreloader.getMemoryDropTelemetry();
  assert.equal(afterPruneTel.detachedBuffersCleared, 1);
  assert.equal(afterPruneTel.pgimBuffersReleased, 1);
  assert.equal(afterPruneTel.pgimBytesReleased, pgimByteLen);
  assert.equal(afterPruneTel.retainedPgimBytesEstimate, 0);

  // 2. targetBuffer detachment + explicit releaseBuffer() / dispose() lifecycle.
  const targetBuf = new ArrayBuffer(pgimByteLen);
  const targetPreloader = new PgimPreloader({
    targetBuffer: targetBuf,
    fetchImpl: async (url, init) => {
      if (init && init.method === 'HEAD') {
        return {
          ok: true,
          status: 200,
          headers: {
            get: (k) => (k.toLowerCase() === 'accept-ranges' ? 'none' : null),
          },
        };
      }
      return {
        ok: true,
        status: 200,
        headers: { get: () => null },
        arrayBuffer: async () => buildValidPgimBytes(8192).buffer,
      };
    },
  });
  const targetRes = await targetPreloader.preloadPgim('/boot/target.pgim');
  assert.equal(targetRes.buffer, targetBuf);
  assert.equal(targetPreloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, pgimByteLen);

  const relRes = targetPreloader.releaseBuffer(targetRes);
  assert.equal(targetRes.buffer, null);
  assert.equal(targetRes.bytes, null);
  assert.equal(relRes.releasedBytes, pgimByteLen);
  // targetBuffer is still held until dispose() or releaseBuffer() with no target:
  assert.equal(targetPreloader.targetBuffer, targetBuf);

  const dispRes = targetPreloader.dispose();
  assert.equal(targetPreloader.targetBuffer, null, 'dispose() must clear targetBuffer');
  assert.equal(dispRes.clearedTargetBuffer, true);
  assert.equal(targetPreloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, 0);

  // 3. Streaming ReadableStream chunk assembly in _consumeFullBody and _fetchAsset (shader pack)
  //    reassembles exact bytes and releases cleanly via releaseBuffer().
  const streamPgimBytes = buildValidPgimBytes(4096);
  const wgpkBytes = buildValidWgpkBytes(2);
  const makeChunkedStream = (srcBytes, step) =>
    new ReadableStream({
      start(controller) {
        for (let off = 0; off < srcBytes.byteLength; off += step) {
          controller.enqueue(srcBytes.slice(off, Math.min(srcBytes.byteLength, off + step)));
        }
        controller.close();
      },
    });

  const streamPreloader = new PgimPreloader({
    fetchImpl: async (url, init) => {
      if (init && init.method === 'HEAD') {
        return {
          ok: true,
          status: 200,
          headers: { get: (k) => (k.toLowerCase() === 'accept-ranges' ? 'none' : null) },
        };
      }
      if (url.endsWith('.wgsl.pack')) {
        return {
          ok: true,
          status: 200,
          headers: { get: () => null },
          body: makeChunkedStream(wgpkBytes, 31),
        };
      }
      return {
        ok: true,
        status: 200,
        headers: { get: () => null },
        body: makeChunkedStream(streamPgimBytes, 29),
      };
    },
  });

  const bundle = await streamPreloader.preloadBootBundle({
    pgimUrl: '/boot/streamed.pgim',
    shaderPackUrl: '/shaders/test.wgsl.pack',
    streamShaders: false,
  });
  assert.deepEqual(bundle.pgimBytes, streamPgimBytes);
  assert.deepEqual(bundle.shaderPackBytes, wgpkBytes);

  // Calling release() with no args releases tracked bundle buffers cleanly.
  const bundleRel = streamPreloader.release();
  assert.equal(bundle.pgimBytes, null);
  assert.equal(bundle.buffer, null);
  assert.equal(bundle.pgim.bytes, null);
  assert.equal(bundle.shaderPackBytes, null);
  assert.equal(bundleRel.releasedBytes, streamPgimBytes.byteLength + wgpkBytes.byteLength);
  assert.equal(streamPreloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, 0);

  // releaseBootBundleBytes also scrubs sharedModulesByName & preloadedImages while keeping WebAssembly.Module.
  const compiledMod = await WebAssembly.compile(makeMinimalWasmBytes(16));
  const extraBundle = {
    sharedModulesByName: { 'guest_part_0.wasm': { module: compiledMod, buffer: new ArrayBuffer(256) } },
    preloadedImages: { 'bg.png': new Uint8Array(128) },
  };
  const extraRel = releaseBootBundleBytes(extraBundle);
  assert.equal(extraBundle.sharedModulesByName['guest_part_0.wasm'].module, compiledMod);
  assert.equal(extraBundle.sharedModulesByName['guest_part_0.wasm'].buffer, null);
  assert.equal(extraBundle.preloadedImages['bg.png'], null);
  assert.equal(extraRel.releasedBytes, 384);
});

test('#2391 dual classic-Worker (importScripts + PlayGta6* globals) and Node CommonJS compatibility', () => {
  // Node CommonJS exports check
  assert.equal(typeof loaderMod.releasePreloadedWireBytes, 'function');
  assert.equal(typeof loaderMod.getLoaderMemoryStats, 'function');
  assert.equal(typeof loaderMod.getRetainedWireBytesEstimate, 'function');
  assert.strictEqual(
    loaderMod.scrubEmscriptenModuleWireBytes,
    wasmImportsMod.scrubEmscriptenModuleWireBytes,
  );
  assert.equal(typeof wasmImportsMod.stripWireBytesFromPthreadMessage, 'function');
  assert.equal(typeof wasmImportsMod.getWasmImportsMemoryStats, 'function');
  assert.equal(typeof preloaderMod.isDetachedArrayBuffer, 'function');
  assert.equal(typeof preloaderMod.PgimPreloader.prototype.releaseBuffer, 'function');
  assert.equal(typeof preloaderMod.PgimPreloader.prototype.pruneDetachedBuffers, 'function');
  assert.equal(typeof preloaderMod.PgimPreloader.prototype.dispose, 'function');

  // Classic Web Worker VM context check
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
    WeakRef,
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
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (scriptPath) => {
    const resolved = path.resolve(repoRoot, 'web', scriptPath);
    vm.runInContext(fs.readFileSync(resolved, 'utf8'), ctx, { filename: resolved });
  };

  vm.runInContext(
    fs.readFileSync(path.join(repoRoot, 'web/loader.js'), 'utf8'),
    ctx,
    { filename: path.join(repoRoot, 'web/loader.js') },
  );
  vm.runInContext(
    fs.readFileSync(path.join(repoRoot, 'web/runtime/pgim_preloader.js'), 'utf8'),
    ctx,
    { filename: path.join(repoRoot, 'web/runtime/pgim_preloader.js') },
  );

  assert.ok(sandbox.PlayGta6Loader);
  assert.ok(sandbox.PlayGta6LoaderWasmImports);
  assert.ok(sandbox.PlayGta6PgimPreloader);
  assert.equal(typeof sandbox.PlayGta6Loader.releasePreloadedWireBytes, 'function');
  assert.equal(typeof sandbox.PlayGta6Loader.getLoaderMemoryStats, 'function');
  assert.strictEqual(
    sandbox.PlayGta6Loader.scrubEmscriptenModuleWireBytes,
    sandbox.PlayGta6LoaderWasmImports.scrubEmscriptenModuleWireBytes,
  );
  assert.equal(typeof sandbox.PlayGta6PgimPreloader.isDetachedArrayBuffer, 'function');
  assert.equal(typeof sandbox.PlayGta6PgimPreloader.PgimPreloader.prototype.releaseBuffer, 'function');
});
