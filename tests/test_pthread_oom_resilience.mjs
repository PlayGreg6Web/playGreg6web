import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const loader = require('../web/loader.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');
const { WgpuReplayShadows } = require('../web/workers/wgpu_replay_shadows.js');
const { RenderTargetPool, TEXTURE_USAGE } = require('../web/workers/rt_pool.js');
const { GpuResourceRegistry, RESOURCE_KIND } = require('../web/workers/resource_registry.js');
const { WgpuResourceOps } = require('../web/workers/wgpu_resource_ops.js');

const LOADER_PATH = path.resolve(import.meta.dirname, '..', 'web', 'loader.js');
const WASM_IMPORTS_PATH = path.resolve(import.meta.dirname, '..', 'web', 'workers', 'loader_wasm_imports.js');
const LOADER_SRC = fs.readFileSync(LOADER_PATH, 'utf8');
const WASM_IMPORTS_SRC = fs.readFileSync(WASM_IMPORTS_PATH, 'utf8');

function encodeUleb128(value) {
  const out = [];
  let v = value >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return Uint8Array.from(out);
}

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function makeCustomSection(name, payload) {
  const nameBytes = new TextEncoder().encode(name);
  const body = concatBytes([encodeUleb128(nameBytes.byteLength), nameBytes, payload]);
  return concatBytes([Uint8Array.from([0x00]), encodeUleb128(body.byteLength), body]);
}

function buildMinimalSideModuleWasmBytes(dylinkPayload = Uint8Array.from([0x01, 0x04, 0x00, 0x00, 0x00, 0x00])) {
  const header = Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  return concatBytes([header, makeCustomSection('dylink.0', dylinkPayload)]);
}

function makeFakeWasmModule(id = 1) {
  const raw = buildMinimalSideModuleWasmBytes();
  const mod = new WebAssembly.Module(raw);
  Object.defineProperty(mod, '__testId', { value: id, configurable: true });
  return { mod, raw };
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createMockGpuDevice() {
  let nextId = 1;
  const created = [];
  return {
    created,
    createTexture(desc) {
      const tex = {
        id: nextId++,
        desc,
        destroyed: false,
        destroyCount: 0,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', texId: tex.id, viewDesc: viewDesc || null };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      created.push(tex);
      return tex;
    },
  };
}

// =============================================================================
// 1. Coordinator & Pthread Shared Wasm Guard (fetch + XHR + non-streaming capture)
// =============================================================================

test('#1077/#2419 installCoordinatorSharedWasmGuard captures non-streaming fetch->arrayBuffer->compile and blocks 808 MiB re-fetches across fetch, clone, and XHR', async () => {
  const { raw } = makeFakeWasmModule(1);
  const cachedByName = new Map();
  const capturedEvents = [];
  let networkFetchCount = 0;
  let xhrNetworkSendCount = 0;

  class FakeXHR {
    constructor() {
      this.responseType = '';
      this.status = 0;
      this.readyState = 0;
      this.response = null;
      this.onload = null;
      this.onreadystatechange = null;
    }
    open(method, url, asyncFlag = true) {
      this._method = method;
      this._url = url;
      this._async = asyncFlag;
    }
    send() {
      xhrNetworkSendCount += 1;
      this.status = 200;
      this.readyState = 4;
      this.response = raw.slice().buffer;
      if (typeof this.onload === 'function') this.onload();
    }
  }

  const fakeScope = {
    fetch: async (url) => {
      networkFetchCount += 1;
      return {
        ok: true,
        status: 200,
        url: String(url),
        bodyUsed: false,
        arrayBuffer: async () => raw.slice().buffer,
        bytes: async () => raw.slice(),
        body: { cancel: async () => {} },
      };
    },
    XMLHttpRequest: FakeXHR,
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      compile: WebAssembly.compile.bind(WebAssembly),
      instantiate: WebAssembly.instantiate.bind(WebAssembly),
      compileStreaming: WebAssembly.compileStreaming
        ? WebAssembly.compileStreaming.bind(WebAssembly)
        : undefined,
      instantiateStreaming: WebAssembly.instantiateStreaming
        ? WebAssembly.instantiateStreaming.bind(WebAssembly)
        : undefined,
    },
  };

  const normalizeName = (u) => {
    const s = String(u || '').split('?')[0].split('#')[0];
    const parts = s.split('/');
    return parts[parts.length - 1] || '';
  };

  const restore = loader.installCoordinatorSharedWasmGuard(fakeScope, {
    resolveSharedModule: (url) => cachedByName.get(normalizeName(url)) || null,
    onModuleCompiled: (url, compiledMod, meta) => {
      const name = normalizeName(url);
      cachedByName.set(name, compiledMod);
      capturedEvents.push({ name, streaming: meta.streaming, mod: compiledMod });
    },
  });

  try {
    // 1. Initial non-streaming fetch -> arrayBuffer -> WebAssembly.compile (libdylink.js path)
    const resp1 = await fakeScope.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
    const ab1 = await resp1.arrayBuffer();
    const compiled0 = await fakeScope.WebAssembly.compile(ab1);
    assert.equal(networkFetchCount, 1);
    assert.equal(capturedEvents.length, 1);
    assert.equal(capturedEvents[0].name, 'guest_part_0.wasm');
    assert.equal(capturedEvents[0].streaming, false);
    assert.equal(cachedByName.get('guest_part_0.wasm'), compiled0);

    // 2. Non-streaming fetch -> arrayBuffer -> new WebAssembly.Module (sync dylink path)
    const resp2 = await fakeScope.fetch('http://127.0.0.1:8080/dist/guest_part_1.wasm');
    const ab2 = await resp2.arrayBuffer();
    const compiled1 = new fakeScope.WebAssembly.Module(ab2);
    assert.equal(networkFetchCount, 2);
    assert.equal(cachedByName.get('guest_part_1.wasm'), compiled1);
    assert.ok(compiled1 instanceof WebAssembly.Module);

    // 3. Subsequent fetch + clone + compile + instantiate reuse cached module with 0 network fetches
    const cachedResp = await fakeScope.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm?v=2');
    assert.equal(networkFetchCount, 2, 'cached side module must NOT hit network fetch');
    const clonedResp = cachedResp.clone();
    const stubBuf = await clonedResp.arrayBuffer();
    assert.ok(stubBuf.byteLength < 256, `expected tiny dylink stub, got ${stubBuf.byteLength} bytes`);
    const reusedCompile = await fakeScope.WebAssembly.compile(stubBuf);
    assert.equal(reusedCompile, compiled0, 'compile(cloned stub) must return cached WebAssembly.Module');
    const reusedCtor = new fakeScope.WebAssembly.Module(new Uint8Array(stubBuf));
    assert.equal(reusedCtor, compiled0, 'new WebAssembly.Module(stub) must return cached WebAssembly.Module');
    const reusedInst = await fakeScope.WebAssembly.instantiate(stubBuf, {});
    assert.equal(reusedInst.module, compiled0, 'instantiate(stub) must return cached WebAssembly.Module');

    // 4. Synchronous and async XMLHttpRequest (Emscripten readBinary / readAsync) serve tiny stub
    const syncXhr = new fakeScope.XMLHttpRequest();
    syncXhr.responseType = 'arraybuffer';
    syncXhr.open('GET', 'http://127.0.0.1:8080/dist/guest_part_0.wasm', false);
    syncXhr.send(null);
    assert.equal(xhrNetworkSendCount, 0, 'sync XHR for cached side module must not hit network');
    assert.equal(syncXhr.status, 200);
    assert.ok(syncXhr.response instanceof ArrayBuffer);
    assert.ok(syncXhr.response.byteLength < 256);
    assert.equal(new fakeScope.WebAssembly.Module(syncXhr.response), compiled0);

    const asyncXhr = new fakeScope.XMLHttpRequest();
    let asyncLoaded = false;
    asyncXhr.responseType = 'arraybuffer';
    asyncXhr.onload = () => {
      asyncLoaded = true;
    };
    asyncXhr.open('GET', 'http://127.0.0.1:8080/dist/guest_part_1.wasm', true);
    asyncXhr.send(null);
    await Promise.resolve();
    assert.equal(asyncLoaded, true);
    assert.equal(xhrNetworkSendCount, 0, 'async XHR for cached side module must not hit network');
    assert.equal(new fakeScope.WebAssembly.Module(asyncXhr.response), compiled1);
  } finally {
    restore();
  }

  assert.equal(fakeScope.XMLHttpRequest, FakeXHR, 'restore() must restore XMLHttpRequest');
  assert.equal(fakeScope.WebAssembly.Module, WebAssembly.Module, 'restore() must restore WebAssembly.Module');
});

test('#1077/#2419 formatPthreadWorkerErrorEvent formats ErrorEvent cleanly and flags ArrayBuffer OOM', () => {
  const errEv = {
    message: 'Uncaught RangeError: Array buffer allocation failed',
    filename: 'http://127.0.0.1:8080/dist/runtime.js',
    lineno: 30806,
    colno: 9,
    toString() {
      return '[object ErrorEvent]';
    },
  };
  const out = loader.formatPthreadWorkerErrorEvent(errEv, 'em-pthread', {
    sharedModuleCount: 2,
    sharedModuleHits: 120,
    pthreadActiveCount: 64,
  });
  assert.equal(out.isArrayBufferOom, true);
  assert.equal(out.lineno, 30806);
  assert.equal(out.colno, 9);
  assert.ok(!out.formatted.includes('[object ErrorEvent]'));
  assert.ok(out.formatted.includes('Array buffer allocation failed'));
  assert.ok(out.formatted.includes('runtime.js:30806:9'));
  assert.ok(out.formatted.includes('sharedModules=2'));
  assert.ok(out.formatted.includes('sharedHits=120'));
  assert.ok(out.formatted.includes('activePthreads=64'));

  const innerErrOut = loader.formatPthreadWorkerErrorEvent(
    { error: new RangeError('Array buffer allocation failed'), filename: 'dist/runtime.js', lineno: 870, colno: 5 },
    'em-pthread',
  );
  assert.equal(innerErrOut.isArrayBufferOom, true);
  assert.equal(innerErrOut.errorName, 'RangeError');
  assert.ok(innerErrOut.formatted.includes('RangeError: Array buffer allocation failed'));
});

test('#1077/#2419 em-pthread early-return VM infers shared module names from dynamicLibraries, resolves dist/ URLs, survives 64+ dynamic pthreads with 0 fetches/XHRs, and reports unhandledrejection diagnostics', async () => {
  const { mod: mod0 } = makeFakeWasmModule(10);
  const { mod: mod1 } = makeFakeWasmModule(11);
  let totalNetworkFetches = 0;
  let totalXhrNetworkSends = 0;

  for (let workerIdx = 0; workerIdx < 64; workerIdx += 1) {
    const listeners = new Map();
    const consoleErrors = [];
    const txMessages = [];
    let importedScript = null;

    class MockXhr {
      open() {}
      send() {
        totalXhrNetworkSends += 1;
      }
    }

    const sandbox = {
      name: 'em-pthread',
      location: { href: 'http://127.0.0.1:8080/loader.js' },
      console: {
        log: () => {},
        warn: () => {},
        error: (...args) => consoleErrors.push(args.join(' ')),
      },
      fetch: async () => {
        totalNetworkFetches += 1;
        throw new Error('unexpected network fetch in pthread worker');
      },
      XMLHttpRequest: MockXhr,
      WebAssembly: {
        Module: WebAssembly.Module,
        Instance: WebAssembly.Instance,
        Memory: WebAssembly.Memory,
        Table: WebAssembly.Table,
        compile: WebAssembly.compile.bind(WebAssembly),
        instantiate: WebAssembly.instantiate.bind(WebAssembly),
        compileStreaming: WebAssembly.compileStreaming
          ? WebAssembly.compileStreaming.bind(WebAssembly)
          : undefined,
        instantiateStreaming: WebAssembly.instantiateStreaming
          ? WebAssembly.instantiateStreaming.bind(WebAssembly)
          : undefined,
      },
      importScripts: (url) => {
        importedScript = url;
      },
      addEventListener: (type, fn) => {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      removeEventListener: (type, fn) => {
        const arr = listeners.get(type);
        if (!arr) return;
        const idx = arr.indexOf(fn);
        if (idx >= 0) arr.splice(idx, 1);
      },
      postMessage: () => {},
      Uint8Array,
      Int32Array,
      BigInt,
      BigInt64Array,
      BigUint64Array,
      ArrayBuffer,
      SharedArrayBuffer,
      DataView,
      Map,
      Set,
      WeakMap,
      Proxy,
      Reflect,
      Promise,
      URL,
      URLSearchParams,
      TextEncoder,
      TextDecoder,
      Error,
      RangeError,
      TypeError,
      Object,
      Array,
      Math,
      Number,
      String,
      Boolean,
      JSON,
      setTimeout,
      clearTimeout,
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;

    vm.runInNewContext(LOADER_SRC, sandbox, { filename: 'web/loader.js' });
    assert.equal(importedScript, './dist/runtime.js');
    assert.ok(sandbox.Module && typeof sandbox.Module.locateFile === 'function');
    assert.equal(
      sandbox.Module.locateFile('guest_part_0.wasm', ''),
      'http://127.0.0.1:8080/dist/guest_part_0.wasm',
      'em-pthread locateFile must resolve side modules under dist/ even without loader_env_helpers.js',
    );

    // Emscripten CMD_LOAD arrives with sharedModules + dynamicLibraries (no __playgta6_shared_module_names)
    const msgListeners = listeners.get('message') || [];
    let stopImmediateCalled = false;
    const cmdLoadEvent = {
      data: {
        cmd: 'load',
        sharedModules: [mod0, mod1],
        dynamicLibraries: ['guest_part_0.wasm', 'guest_part_1.wasm'],
      },
      stopImmediatePropagation() {
        stopImmediateCalled = true;
      },
    };
    for (const fn of msgListeners) fn(cmdLoadEvent);
    assert.equal(stopImmediateCalled, false, 'CMD_LOAD must not be swallowed by bootstrap message listener');

    // Simulate Emscripten libdylink.js loading both side modules via fetch AND XHR
    const r0 = await sandbox.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
    const b0 = await r0.arrayBuffer();
    assert.ok(b0.byteLength < 256);
    assert.equal(await sandbox.WebAssembly.compile(b0), mod0);

    const xhr = new sandbox.XMLHttpRequest();
    xhr.responseType = 'arraybuffer';
    xhr.open('GET', 'http://127.0.0.1:8080/dist/guest_part_1.wasm', false);
    xhr.send(null);
    assert.equal(xhr.status, 200);
    assert.ok(xhr.response.byteLength < 256);
    assert.equal(new sandbox.WebAssembly.Module(xhr.response), mod1);

    // On first worker, also verify unhandledrejection diagnostic reporting + cleanup
    if (workerIdx === 0) {
      const txPort = { postMessage: (m) => txMessages.push(m), close: () => {} };
      for (const fn of msgListeners) {
        fn({ data: { __playgta6_tx_port: txPort }, stopImmediatePropagation() {} });
      }
      const rejListeners = listeners.get('unhandledrejection') || [];
      assert.ok(rejListeners.length >= 1, 'em-pthread must install unhandledrejection diagnostic listener');
      for (const fn of rejListeners) {
        fn({ reason: new RangeError('Array buffer allocation failed') });
      }
      assert.ok(
        consoleErrors.some((line) => line.includes('Array buffer allocation failed') && line.includes('sharedModules=2')),
        `expected structured OOM diagnostic log, got: ${JSON.stringify(consoleErrors)}`,
      );
      assert.ok(
        txMessages.some((m) => m && m.payload && typeof m.payload.label === 'string' && m.payload.label.includes('Array buffer allocation failed')),
      );
      if (sandbox.__playgta6PthreadBootstrap && typeof sandbox.__playgta6PthreadBootstrap.cleanup === 'function') {
        sandbox.__playgta6PthreadBootstrap.cleanup();
        assert.equal((listeners.get('unhandledrejection') || []).length, 0, 'cleanup() must detach unhandledrejection listener');
      }
    }
  }

  assert.equal(totalNetworkFetches, 0, '64 dynamic pthreads must make 0 network fetches for shared side modules');
  assert.equal(totalXhrNetworkSends, 0, '64 dynamic pthreads must make 0 XHR network sends for shared side modules');
});

// =============================================================================
// 2. WgpuReplayShadows: Pre-Eviction Before Alloc + Immediate Buffer Detach + Pressure
// =============================================================================

test('#1077/#2419 WgpuReplayShadows pre-evicts before allocating, detaches CPU ArrayBuffers immediately, and trims under memory pressure', () => {
  let trackedBytes = 0;
  // Budget = 4096 bytes. Recording 4 x 2048-byte buffers must pre-evict before allocating so trackedBytes <= 4096.
  const shadows = new WgpuReplayShadows({
    maxTotalBytes: 4096,
    maxEntryBytes: 4096,
    onBytesChanged: (_delta, total) => {
      trackedBytes = total;
    },
  });
  const payload = new Uint8Array(2048).fill(0xab);

  shadows.recordWrite(1, 0, payload);
  const entry1Ref = shadows.get(1);
  assert.ok(entry1Ref && entry1Ref.data instanceof Uint8Array);
  assert.equal(shadows.totalBytes, 2048);

  shadows.recordWrite(2, 0, payload);
  assert.equal(shadows.totalBytes, 4096);

  // Adding buffer 3 must pre-evict buffer 1 AND null entry1Ref.data immediately
  shadows.recordWrite(3, 0, payload);
  assert.equal(entry1Ref.data, null, 'evicted shadow entry must immediately detach its Uint8Array');
  assert.equal(entry1Ref.dirtyEnd, 0);
  assert.ok(shadows.totalBytes <= 4096, `totalBytes exceeded budget: ${shadows.totalBytes}`);
  assert.equal(trackedBytes, shadows.totalBytes);

  // delete() immediately detaches CPU backing buffer
  const entry2Ref = shadows.get(2);
  shadows.delete(2);
  assert.equal(entry2Ref.data, null, 'deleted shadow entry must immediately detach its Uint8Array');
  assert.equal(shadows.totalBytes, 2048);

  // onMemoryPressure levels trim losslessly
  shadows.recordWrite(4, 0, payload);
  assert.equal(shadows.totalBytes, 4096);
  const modRes = shadows.onMemoryPressure('moderate');
  assert.ok(shadows.totalBytes <= 2048, `moderate pressure should trim to <=50% budget, got ${shadows.totalBytes}`);
  assert.ok(modRes.reclaimedBytes >= 2048);

  const critRes = shadows.onMemoryPressure('critical');
  assert.equal(shadows.totalBytes, 0, 'critical pressure must release 100% of replay shadows');
  assert.equal(shadows.size, 0);
  assert.ok(critRes.reclaimedBytes >= 0);

  // Subsequent writes still record cleanly after critical pressure trim
  shadows.recordWrite(5, 0, new Uint8Array([1, 2, 3, 4]));
  assert.equal(shadows.size, 1);
  assert.deepEqual(Array.from(shadows.get(5).data.subarray(0, 4)), [1, 2, 3, 4]);
});

// =============================================================================
// 3. RenderTargetPool: reclaimUnused + onMemoryPressure (100% lossless)
// =============================================================================

test('#1077/#2419 RenderTargetPool reclaimUnused and onMemoryPressure destroy idle targets without touching active targets', () => {
  const device = createMockGpuDevice();
  const pool = new RenderTargetPool({ device, maxPoolBytes: 128 * 1024 * 1024, idleFrameTtl: 16 });
  const usage = TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING;

  // Frame 1: acquire two targets that become idle at endFrame()
  const idleTargetA = pool.acquire({ width: 1920, height: 1080, format: 'rgba8unorm', usage });
  const idleTargetB = pool.acquire({ width: 1280, height: 720, format: 'rgba8unorm', usage });
  pool.release(idleTargetA);
  pool.release(idleTargetB);
  pool.endFrame();

  // Frame 2: acquire an active target (still leased during this frame)
  const activeTarget = pool.acquire({ width: 1920, height: 1080, format: 'rgba16float', usage });

  // Idle targets are alive until reclaimed; active target is still in use
  assert.equal(idleTargetA.texture.destroyed, false);
  assert.equal(idleTargetB.texture.destroyed, false);
  assert.equal(activeTarget.texture.destroyed, false);

  // reclaimUnused(0) immediately destroys idle targets and keeps activeTarget intact
  const reclaimed = pool.reclaimUnused(0);
  assert.equal(reclaimed.reclaimedCount, 2);
  assert.ok(reclaimed.reclaimedBytes > 0);
  assert.equal(idleTargetA.texture.destroyed, true);
  assert.equal(idleTargetB.texture.destroyed, true);
  assert.equal(activeTarget.texture.destroyed, false, 'active render target must NEVER be destroyed');

  // Release an idle target while activeTarget remains active, then test onMemoryPressure('critical')
  const idleC = pool.acquire({ width: 1024, height: 1024, format: 'rgba8unorm', usage });
  pool.release(idleC);

  const critRes = pool.onMemoryPressure('critical');
  assert.equal(critRes.evictedCount, 1);
  assert.equal(idleC.texture.destroyed, true);
  assert.equal(activeTarget.texture.destroyed, false, 'critical pressure must never destroy active render targets');
});

// =============================================================================
// 4. GpuResourceRegistry: collectFenceDone + trimPendingRetire + onMemoryPressure
// =============================================================================

test('#1077/#2419 GpuResourceRegistry collectFenceDone and onMemoryPressure destroy completed-fence textures without waiting for beginFrame', async () => {
  const registry = new GpuResourceRegistry({ maxFramesInFlight: 3, collectIdleFrames: 4 });
  const fence = createDeferred();

  const makeMockTex = (id) => ({
    id,
    destroyed: false,
    destroy() {
      this.destroyed = true;
    },
  });

  const t1 = makeMockTex(1);
  const t2 = makeMockTex(2);
  const tLive = makeMockTex(3);

  registry.beginFrame();
  registry.register(RESOURCE_KIND.TEXTURE, 101, t1, { byteSize: 64 * 1024 * 1024, tag: 'churn_tex_1' });
  registry.register(RESOURCE_KIND.TEXTURE, 102, t2, { byteSize: 64 * 1024 * 1024, tag: 'churn_tex_2' });
  registry.register(RESOURCE_KIND.TEXTURE, 103, tLive, { byteSize: 32 * 1024 * 1024, tag: 'live_tex' });

  registry.retire(RESOURCE_KIND.TEXTURE, 101);
  registry.retire(RESOURCE_KIND.TEXTURE, 102);
  registry.endFrame(fence.promise);

  // Before fence resolves, collectFenceDone() must NOT destroy in-flight GPU textures
  const preFence = registry.collectFenceDone();
  assert.equal(preFence.destroyedCount, 0);
  assert.equal(t1.destroyed, false);
  assert.equal(t2.destroyed, false);

  // Fence resolves during a multi-second world-loading stall (no beginFrame called)
  fence.resolve();
  await fence.promise;
  await Promise.resolve();

  // collectFenceDone() immediately destroys both retired textures while keeping tLive untouched
  const postFence = registry.collectFenceDone();
  assert.equal(postFence.destroyedCount, 2);
  assert.equal(postFence.freedBytes, 128 * 1024 * 1024);
  assert.equal(t1.destroyed, true);
  assert.equal(t2.destroyed, true);
  assert.equal(tLive.destroyed, false);

  // Also test onMemoryPressure('high') with fence-done pending retire
  const fence2 = createDeferred();
  const t3 = makeMockTex(4);
  registry.beginFrame();
  registry.register(RESOURCE_KIND.TEXTURE, 104, t3, { byteSize: 48 * 1024 * 1024, tag: 'churn_tex_3' });
  registry.retire(RESOURCE_KIND.TEXTURE, 104);
  registry.endFrame(fence2.promise);
  fence2.resolve();
  await fence2.promise;
  await Promise.resolve();

  const mp = registry.onMemoryPressure('high');
  assert.equal(mp.destroyedCount, 1);
  assert.equal(mp.freedBytes, 48 * 1024 * 1024);
  assert.equal(t3.destroyed, true);
  assert.equal(tLive.destroyed, false, 'onMemoryPressure must never destroy active live resources');
});

// =============================================================================
// 5. WgpuResourceOps: High-VRAM Pressure Flush + _queuedCopyTextures Cleanup + Coordinated onMemoryPressure
// =============================================================================

test('#1077/#2419 WgpuResourceOps tightens deferred destroy cap above 1 GiB live VRAM, clears _queuedCopyTextures on destroy, and coordinates onMemoryPressure', async () => {
  const destroyedResources = [];
  let flushCalls = 0;
  let drainCalls = 0;

  const registry = new GpuResourceRegistry({ maxFramesInFlight: 3, collectIdleFrames: 4 });
  const device = createMockGpuDevice();
  const rtPool = new RenderTargetPool({ device, maxPoolBytes: 128 * 1024 * 1024 });

  const processor = {
    device: {
      queue: {
        writeTexture: () => {},
        submit: () => {},
      },
    },
    textures: new Map(),
    _textureMeta: new Map(),
    textureViews: new Map(),
    textureViewsByHandle: new Map(),
    buffers: new Map(),
    _bufferMeta: new Map(),
    _deferredGpuDestroys: [],
    _deferredGpuDestroysSet: new Set(),
    _inFlightDeferredDestroys: new Set(),
    _deferredResourceBytes: new WeakMap(),
    _pendingDeferredDestroyBytes: 0,
    _maxDeferredGpuDestroys: 512,
    _maxDeferredGpuDestroyBytes: 256 * 1024 * 1024,
    _deferredHighWaterFlushes: 0,
    _liveTextureBytes: 1200 * 1024 * 1024, // 1.20 GiB live textures (from live crash report!)
    _liveBufferBytes: 302 * 1024 * 1024, // 302 MiB live buffers
    get _shadowBufferBytes() {
      return this.replayShadows ? this.replayShadows.totalBytes : 0;
    },
    _directWriteScratch: new Uint8Array(4 * 1024 * 1024),
    _cachedCmdBuffer: new ArrayBuffer(16 * 1024 * 1024),
    _cachedCmdView: null,
    _pendingEncoder: {},
    _hasPendingUploadCommands: true,
    _passCommands: [],
    stagingPool: null,
    resourceTable: null,
    pipelineCache: null,
    rtPool,
    resourceRegistry: registry,
    _isFrameOrBatchActive() {
      return this._pendingEncoder !== null || this._passCommands.length > 0;
    },
    _flushPendingUploads() {
      flushCalls += 1;
      this._pendingEncoder = null;
      this._hasPendingUploadCommands = false;
    },
    _drainDeferredGpuDestroys() {
      drainCalls += 1;
      const count = this._deferredGpuDestroys.length;
      for (const r of this._deferredGpuDestroys) {
        if (r && typeof r.destroy === 'function') r.destroy();
      }
      this._deferredGpuDestroys.length = 0;
      this._deferredGpuDestroysSet.clear();
      this._pendingDeferredDestroyBytes = 0;
      return count;
    },
    _retireOrDestroyGpuResource(res, byteSize) {
      return ops.retireOrDestroyGpuResource(this, res, byteSize);
    },
    _invalidateTextureViews() {},
    _invalidateBindGroupsForTexture() {},
    _recordLiveTextureBytesDelta(delta) {
      this._liveTextureBytes = Math.max(0, this._liveTextureBytes + delta);
    },
  };
  processor.replayShadows = new WgpuReplayShadows({
    maxTotalBytes: 64 * 1024 * 1024,
    maxEntryBytes: 32 * 1024 * 1024,
  });
  // Seed 20 MiB of replay shadow bytes
  processor.replayShadows.recordWrite(9001, 0, new Uint8Array(20 * 1024 * 1024));

  const ops = new WgpuResourceOps({});
  ops._fallbackWriteScratch = new Uint8Array(2 * 1024 * 1024);

  // 1. Under >= 1 GiB live VRAM, 64 MiB of deferred destroys (below 256 MiB normal cap) must trigger flush + drain + shadow trim
  const fakeTexA = {
    destroyed: false,
    destroy() {
      this.destroyed = true;
      destroyedResources.push('A');
    },
  };
  const fakeTexB = {
    destroyed: false,
    destroy() {
      this.destroyed = true;
      destroyedResources.push('B');
    },
  };
  ops.retireOrDestroyGpuResource(processor, fakeTexA, 32 * 1024 * 1024);
  assert.equal(processor._deferredGpuDestroys.length, 1);
  assert.equal(flushCalls, 0);

  // Push over 64 MiB high-pressure threshold -> flushes uploads AND drains deferred destroys immediately
  ops.retireOrDestroyGpuResource(processor, fakeTexB, 36 * 1024 * 1024);
  assert.equal(flushCalls, 1, 'high live VRAM must tighten deferred destroy high-water cap to 64 MiB');
  assert.equal(drainCalls, 1, 'high-water flush must immediately drain deferred GPU destroys');
  assert.equal(fakeTexA.destroyed, true);
  assert.equal(fakeTexB.destroyed, true);
  assert.equal(ops._fallbackWriteScratch, null, 'high-water pressure must drop fallback write scratch');
  assert.ok(processor._shadowBufferBytes <= 16 * 1024 * 1024, 'high-water pressure must trim replay shadows to <= 16 MiB');

  // 2. destroyTextureIfPresent immediately removes destroyed texture from _queuedCopyTextures and collects fence-done registry entries
  const fence = createDeferred();
  const deadRegTex = { destroyed: false, destroy() { this.destroyed = true; } };
  registry.beginFrame();
  registry.register(RESOURCE_KIND.TEXTURE, 777, deadRegTex, { byteSize: 32 * 1024 * 1024 });
  registry.retire(RESOURCE_KIND.TEXTURE, 777);
  registry.endFrame(fence.promise);
  fence.resolve();
  await fence.promise;
  await Promise.resolve();

  const liveTex = { destroyed: false, destroy() { this.destroyed = true; } };
  processor.textures.set(500, liveTex);
  processor._textureMeta.set(500, { width: 1024, height: 1024, depthOrArrayLayers: 1, mipLevelCount: 1, format: 'rgba8unorm', byteSize: 4 * 1024 * 1024 });
  ops._queuedCopyTextures.add(liveTex);

  ops.destroyTextureIfPresent(processor, 500);
  assert.equal(ops._queuedCopyTextures.has(liveTex), false, 'destroyTextureIfPresent must remove destroyed texture from _queuedCopyTextures');
  assert.equal(liveTex.destroyed, true);
  assert.equal(deadRegTex.destroyed, true, 'destroyTextureIfPresent must collect already-completed-fence registry entries');

  // 3. Coordinated onMemoryPressure('critical') trims rtPool, resourceRegistry, replayShadows, _directWriteScratch, oversized _cachedCmdBuffer
  const usage = TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING;
  const idleRt = rtPool.acquire({ width: 1280, height: 720, format: 'rgba8unorm', usage });
  rtPool.release(idleRt);
  rtPool.endFrame();

  const res = ops.onMemoryPressure(processor, 'critical');
  assert.equal(idleRt.texture.destroyed, true, 'onMemoryPressure must reclaim idle rtPool targets');
  assert.equal(processor._directWriteScratch, null, 'onMemoryPressure must release _directWriteScratch');
  assert.equal(processor._cachedCmdBuffer, null, 'onMemoryPressure must release oversized _cachedCmdBuffer (>4 MiB)');
  assert.equal(processor._shadowBufferBytes, 0, 'critical onMemoryPressure must release replay shadows');
  assert.ok(res.bytesReclaimed >= 20 * 1024 * 1024);
});

// =============================================================================
// 5. Pthread Error Stack + Live Wasm64 Linear Memory Telemetry + OOM Recovery
// =============================================================================

test('#1077/#2419 formatPthreadWorkerErrorEvent captures compact stack frames and wasmMemMiB with strict === export identity', () => {
  assert.strictEqual(
    loader.formatPthreadWorkerErrorEvent,
    wasmImports.formatPthreadWorkerErrorEvent,
    'loader.formatPthreadWorkerErrorEvent must preserve === identity with loader_wasm_imports',
  );
  assert.strictEqual(
    loader.readLiveWasmMemoryBytes,
    wasmImports.readLiveWasmMemoryBytes,
    'loader.readLiveWasmMemoryBytes must preserve === identity with loader_wasm_imports',
  );

  const errWithStack = new RangeError('Array buffer allocation failed');
  errWithStack.stack = [
    'RangeError: Array buffer allocation failed',
    '    at new ArrayBuffer (<anonymous>)',
    '    at host_wgpu_submit (http://127.0.0.1:8080/workers/loader_wasm_imports.js:1749:29)',
    '    at invokeSubmit (http://127.0.0.1:8080/dist/runtime.js:30806:5)',
    '    at frameTick (http://127.0.0.1:8080/dist/runtime.js:29100:11)',
    '    at workerLoop (http://127.0.0.1:8080/dist/runtime.js:1020:3)',
    '    at onmessage (http://127.0.0.1:8080/dist/runtime.js:890:7)',
    '    at extraFrame7ShouldBeCapped (http://127.0.0.1:8080/dist/runtime.js:100:1)',
  ].join('\n');

  const out = loader.formatPthreadWorkerErrorEvent(
    { reason: errWithStack, filename: 'http://127.0.0.1:8080/dist/runtime.js', lineno: 30806, colno: 5 },
    'em-pthread',
    {
      sharedModuleCount: 2,
      sharedModuleHits: 12,
      pthreadActiveCount: 67,
      wasmMemoryBytes: 2560 * 1024 * 1024,
    },
  );
  assert.equal(out.isArrayBufferOom, true);
  assert.equal(out.wasmMemoryBytes, 2560 * 1024 * 1024);
  assert.ok(out.formatted.includes('wasmMemMiB=2560.0'), out.formatted);
  assert.ok(out.formatted.includes('activePthreads=67'), out.formatted);
  assert.ok(typeof out.stack === 'string' && out.stack.includes('host_wgpu_submit'), out.stack);
  assert.ok(out.stack.includes('invokeSubmit'), out.stack);
  assert.equal(out.stack.includes('extraFrame7ShouldBeCapped'), false, 'stack snippet must cap to top 6 frames');
  assert.ok(out.formatted.includes('| stack: ') && out.formatted.includes('host_wgpu_submit'), out.formatted);

  // Direct Error instance also captures stack and wasmMemMiB
  const direct = loader.formatPthreadWorkerErrorEvent(errWithStack, 'em-pthread-4', {
    wasmMemoryBytes: 512 * 1024 * 1024,
  });
  assert.equal(direct.wasmMemoryBytes, 512 * 1024 * 1024);
  assert.ok(direct.formatted.includes('wasmMemMiB=512.0'));
  assert.ok(direct.formatted.includes('host_wgpu_submit'));
});

test('#1077/#2419 em-pthread unhandledrejection logs live wasmMemMiB and JS stack trace into console and txPort report', () => {
  const listeners = new Map();
  const consoleErrors = [];
  const txMessages = [];
  const fakeWasmMem = { buffer: new SharedArrayBuffer(128 * 1024 * 1024) };

  const pthreadSelf = {
    name: 'em-pthread-9',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    wasmMemory: fakeWasmMem,
    onmessage: null,
    postMessage() {},
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const arr = listeners.get(type);
      if (arr) listeners.set(type, arr.filter((x) => x !== fn));
    },
    importScripts() {},
  };

  const sandbox = {
    self: pthreadSelf,
    globalThis: null,
    console: { log() {}, warn() {}, error: (m) => consoleErrors.push(String(m)) },
    Uint8Array, Int32Array, Uint32Array, DataView, ArrayBuffer, SharedArrayBuffer,
    Atomics, BigInt, TextEncoder, TextDecoder, URL, URLSearchParams,
    Map, Set, WeakMap, Promise, Error, TypeError, RangeError, Number, Math, Date,
    Object, Array, String, Boolean, JSON, Reflect, Proxy, Symbol, WebAssembly,
    setTimeout, clearTimeout, setInterval, clearInterval,
    importScripts: pthreadSelf.importScripts,
  };
  sandbox.globalThis = sandbox;
  vm.runInContext(LOADER_SRC, vm.createContext(sandbox), { filename: LOADER_PATH });

  // Attach txPort via bootstrap message listener
  const msgListeners = listeners.get('message') || [];
  assert.ok(msgListeners.length >= 1);
  msgListeners[0]({
    data: {
      __playgta6_tx_port: {
        postMessage(m) { txMessages.push(m); },
        close() {},
      },
    },
    stopImmediatePropagation() {},
  });

  // Trigger unhandledrejection with a RangeError carrying a stack trace
  const rejListeners = listeners.get('unhandledrejection') || [];
  assert.ok(rejListeners.length >= 1, 'em-pthread must attach unhandledrejection listener');
  const oomErr = new RangeError('Array buffer allocation failed');
  oomErr.stack = 'RangeError: Array buffer allocation failed\n    at allocateScratch (http://127.0.0.1:8080/dist/runtime.js:30806:5)';
  rejListeners[0]({ reason: oomErr });

  const combined = [...consoleErrors, ...txMessages.map((m) => String(m.label || ''))].join('\n');
  assert.ok(combined.includes('[pthread-unhandledrejection]'), combined);
  assert.ok(combined.includes('wasmMemMiB=128.0'), `expected live wasmMemMiB=128.0 in log: ${combined}`);
  assert.ok(combined.includes('allocateScratch'), `expected JS stack frame in log: ${combined}`);
});

test('#1077/#2419 coordinator loader.js emits live wasmLinearMemoryBytes in gpu-telemetry, gpu-stats, status, and pthread error reports', async () => {
  const postedToMain = [];
  const progressMessages = [];
  const createdWorkers = [];
  const wasmMem = new WebAssembly.Memory({ initial: 256, maximum: 512, shared: true }); // 16 MiB

  class FakeWorker {
    constructor(url, opts) {
      this.url = url;
      this.opts = opts || {};
      this.listeners = new Map();
      this.posted = [];
      createdWorkers.push(this);
    }
    postMessage(msg) { this.posted.push(msg); }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    removeEventListener() {}
    terminate() {}
  }

  class FakeBroadcastChannel {
    constructor(name) { this.name = name; }
    postMessage(msg) {
      if (this.name === 'game-progress') progressMessages.push(msg);
    }
    close() {}
  }

  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array, Int32Array, Uint32Array, Float32Array, DataView, ArrayBuffer, SharedArrayBuffer,
    Atomics, BigInt, TextEncoder, TextDecoder, URL, URLSearchParams,
    Map, Set, WeakMap, Promise, Error, TypeError, RangeError, Number, Math, Date,
    Object, Array, String, Boolean, JSON, Reflect, Proxy, Symbol, WebAssembly,
    Worker: FakeWorker,
    BroadcastChannel: FakeBroadcastChannel,
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
    postMessage: (msg) => postedToMain.push(msg),
    setTimeout, clearTimeout, setInterval, clearInterval,
    importScripts(scriptPath) {
      const resolved = path.resolve(path.dirname(LOADER_PATH), scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), ctx, { filename: resolved });
    },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(LOADER_SRC, ctx, { filename: LOADER_PATH });

  // Simulate live runtime module wasmMemory on coordinator scope
  sandbox.wasmMemory = wasmMem;

  // 1. getLoaderMemoryStats & getLoaderStatus expose live wasmLinearMemoryBytes
  assert.equal(sandbox.PlayGta6Loader.getLoaderMemoryStats().wasmLinearMemoryBytes, 16 * 1024 * 1024);
  assert.equal(sandbox.PlayGta6Loader.getLoaderStatus().wasmLinearMemoryBytes, 16 * 1024 * 1024);

  // 2. forwardGpuWorkerMessage injects live wasmLinearMemoryBytes into gpu-telemetry
  const forwarded = [];
  sandbox.PlayGta6Loader.forwardGpuWorkerMessage(
    {
      type: 'gpu-telemetry',
      frameStats: { framesPresented: 1, gpuMemory: { liveBufferBytes: 1024, liveTextureBytes: 2048 } },
    },
    (m) => forwarded.push(m),
  );
  assert.equal(forwarded.length, 1);
  assert.equal(forwarded[0].gpuMemory.wasmLinearMemoryBytes, 16 * 1024 * 1024);
  assert.equal(forwarded[0].frameStats.wasmLinearMemoryBytes, 16 * 1024 * 1024);
  assert.equal(forwarded[0].frameStats.gpuMemory.wasmLinearMemoryBytes, 16 * 1024 * 1024);

  // 3. request-gpu-telemetry emits live gpu-stats with wasmLinearMemoryBytes even when no gpuWorker is attached
  sandbox.self.onmessage({ data: { type: 'request-gpu-telemetry' } });
  const memStatMsg = postedToMain.find((m) => m && m.type === 'gpu-stats' && m.gpuMemory && m.gpuMemory.wasmLinearMemoryBytes === 16 * 1024 * 1024);
  assert.ok(memStatMsg, 'request-gpu-telemetry must emit live gpu-stats with wasmLinearMemoryBytes');
  assert.equal(memStatMsg.memoryStats.wasmLinearMemoryBytes, 16 * 1024 * 1024);

  // 4. Coordinator pthread worker error event includes wasmMemMiB + stack AND emits wasmLinearMemoryBytes
  const pw = new sandbox.self.Worker('dist/runtime.js', { name: 'em-pthread' });
  const errListeners = pw.listeners.get('error') || [];
  assert.ok(errListeners.length >= 1);
  const boom = new RangeError('Array buffer allocation failed');
  boom.stack = 'RangeError: Array buffer allocation failed\n    at coordAlloc (http://127.0.0.1:8080/dist/runtime.js:30806:5)';
  for (const fn of errListeners) {
    fn({ error: boom, filename: 'http://127.0.0.1:8080/dist/runtime.js', lineno: 30806, colno: 5 });
  }
  const errProgress = progressMessages.find((m) => m && typeof m.error === 'string' && m.pthreadError);
  assert.ok(errProgress, 'coordinator must forward pthreadError progress on worker error');
  assert.ok(errProgress.error.includes('wasmMemMiB=16.0'), errProgress.error);
  assert.ok(errProgress.error.includes('coordAlloc'), errProgress.error);
  assert.equal(errProgress.pthreadError.wasmMemoryBytes, 16 * 1024 * 1024);

  // Clean up any timers cleanly
  sandbox.self.onmessage({ data: { type: 'destroy' } });
});

test('#1077/#2419 loader_wasm_imports OOM pool-flush retry + exact byteLength/wasmMemBytes context in host_wgpu_submit, copyMemoryBytes, and toTransferableArrayBuffer', () => {
  function createOomVm({ failArrayBufferCount = 0, failUint8ArrayCount = 0, stackLabel = 'mockAllocSite' } = {}) {
    let abFailsLeft = failArrayBufferCount;
    let u8FailsLeft = failUint8ArrayCount;

    class FaultingArrayBuffer extends ArrayBuffer {
      constructor(len) {
        if (abFailsLeft > 0) {
          abFailsLeft -= 1;
          const e = new RangeError('Array buffer allocation failed');
          e.stack = `RangeError: Array buffer allocation failed\n    at ${stackLabel} (mock:42:9)`;
          throw e;
        }
        super(len);
      }
    }

    class FaultingUint8Array extends Uint8Array {
      constructor(a, b, c) {
        if (typeof a === 'number' && u8FailsLeft > 0) {
          u8FailsLeft -= 1;
          const e = new RangeError('Array buffer allocation failed');
          e.stack = `RangeError: Array buffer allocation failed\n    at ${stackLabel} (mock:99:13)`;
          throw e;
        }
        if (arguments.length === 1) super(a);
        else if (arguments.length === 2) super(a, b);
        else super(a, b, c);
      }
    }

    const sandbox = {
      console: { log() {}, warn() {}, error() {} },
      ArrayBuffer: FaultingArrayBuffer,
      Uint8Array: FaultingUint8Array,
      Int32Array, Uint32Array, Float32Array, DataView, SharedArrayBuffer,
      Atomics, BigInt, TextEncoder, TextDecoder, URL, URLSearchParams,
      Map, Set, WeakMap, Promise, Error, TypeError, RangeError, Number, Math, Date,
      Object, Array, String, Boolean, JSON, Reflect, Proxy, Symbol, WebAssembly,
      setTimeout, clearTimeout, setInterval, clearInterval,
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;
    vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
    return sandbox.PlayGta6LoaderWasmImports;
  }

  // 1. host_wgpu_submit pooled path: first new ArrayBuffer fails -> clears cmdBufferPool -> retry succeeds!
  {
    const api = createOomVm({ failArrayBufferCount: 1, stackLabel: 'pooledSubmitAlloc' });
    let clearCalls = 0;
    const submitted = [];
    const pool = {
      acquire: () => null,
      clear: () => { clearCalls += 1; },
    };
    const wasmBuf = new ArrayBuffer(1024 * 1024);
    const imports = api.createHostImports({
      memory: wasmBuf,
      cmdBufferPool: pool,
      wgpuSubmit: (view, meta) => submitted.push({ len: view.byteLength, meta }),
    });
    const batchBytes = 300 * 1024; // >= 256 KiB (pooled range)
    imports.env.host_wgpu_submit(0n, BigInt(batchBytes));
    assert.equal(clearCalls, 1, 'host_wgpu_submit must clear cmdBufferPool on RangeError OOM');
    assert.equal(submitted.length, 1, 'host_wgpu_submit retry after pool clear must succeed');
    assert.equal(submitted[0].len, batchBytes);
  }

  // 2. host_wgpu_submit pooled path: retry ALSO fails -> rethrows RangeError with exact context + original stack
  {
    const api = createOomVm({ failArrayBufferCount: 2, stackLabel: 'pooledSubmitExhausted' });
    let clearCalls = 0;
    const pool = { acquire: () => null, clear: () => { clearCalls += 1; } };
    const wasmBuf = new ArrayBuffer(2 * 1024 * 1024);
    const imports = api.createHostImports({ memory: wasmBuf, cmdBufferPool: pool });
    const batchBytes = 512 * 1024;
    let caught = null;
    try {
      imports.env.host_wgpu_submit(0n, BigInt(batchBytes));
    } catch (e) {
      caught = e;
    }
    assert.equal(clearCalls, 1);
    assert.ok(caught && caught.name === 'RangeError');
    assert.ok(caught.message.includes('Array buffer allocation failed'), caught.message);
    assert.ok(
      caught.message.includes(`(context=host_wgpu_submit, bytes=${batchBytes}, wasmMemBytes=${wasmBuf.byteLength})`),
      caught.message,
    );
    assert.ok(String(caught.stack || '').includes('pooledSubmitExhausted'), caught.stack);
  }

  // 3. copyMemoryBytes: OOM appends (context=copyMemoryBytes, bytes=..., wasmMemBytes=...) and preserves stack
  {
    const api = createOomVm({ failUint8ArrayCount: 1, stackLabel: 'copyMemOomSite' });
    const wasmBuf = new ArrayBuffer(4096);
    let caught = null;
    try {
      api.copyMemoryBytes(wasmBuf, 16n, 1024n);
    } catch (e) {
      caught = e;
    }
    assert.ok(caught && caught.name === 'RangeError');
    assert.ok(caught.message.includes('Array buffer allocation failed'), caught.message);
    assert.ok(
      caught.message.includes('(context=copyMemoryBytes, bytes=1024, wasmMemBytes=4096)'),
      caught.message,
    );
    assert.ok(String(caught.stack || '').includes('copyMemOomSite'), caught.stack);
  }

  // 4. toTransferableArrayBuffer (subview & SharedArrayBuffer): OOM appends context and preserves stack
  {
    const api = createOomVm({ failUint8ArrayCount: 2, stackLabel: 'transferableOomSite' });
    const sab = new SharedArrayBuffer(8192);
    const sabView = new Uint8Array(sab, 64, 512);
    let caughtView = null;
    try {
      api.toTransferableArrayBuffer(sabView);
    } catch (e) {
      caughtView = e;
    }
    assert.ok(caughtView && caughtView.name === 'RangeError');
    assert.ok(caughtView.message.includes('Array buffer allocation failed'), caughtView.message);
    assert.ok(
      caughtView.message.includes('(context=toTransferableArrayBuffer, bytes=512, wasmMemBytes=8192)'),
      caughtView.message,
    );
    assert.ok(String(caughtView.stack || '').includes('transferableOomSite'), caughtView.stack);

    let caughtSab = null;
    try {
      api.toTransferableArrayBuffer(sab);
    } catch (e) {
      caughtSab = e;
    }
    assert.ok(caughtSab && caughtSab.name === 'RangeError');
    assert.ok(
      caughtSab.message.includes('(context=toTransferableArrayBuffer, bytes=8192, wasmMemBytes=8192)'),
      caughtSab.message,
    );
    assert.ok(String(caughtSab.stack || '').includes('transferableOomSite'), caughtSab.stack);
  }

  // 5. Out-of-bounds read RangeError in host_wgpu_submit is NOT misclassified as ArrayBuffer OOM
  {
    const api = createOomVm();
    const wasmBuf = new ArrayBuffer(128);
    const imports = api.createHostImports({ memory: wasmBuf });
    assert.throws(
      () => imports.env.host_wgpu_submit(64n, 256n),
      (err) => err && err.name === 'RangeError' && /Wasm memory read out of bounds/.test(err.message) && !/Array buffer allocation failed/.test(err.message),
    );
  }
});
