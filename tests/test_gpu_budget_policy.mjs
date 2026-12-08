import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const policy = require('../web/bootstrap/gpu_budget_policy.js');
const { bootstrapPlayGta6App } = await import('../web/app_bootstrap.js');

const MiB = 1024 * 1024;
const GiB = 1024 * 1024 * 1024;

test('low-RAM, software/integrated, small maxBufferSize, and <=4 GB devices stay at 768 MiB & 4 MiB ring', () => {
  const highAdapter = { maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 2 * GiB, maxTextureDimension2D: 16384 };
  const cases = [
    { ramProfile: 'low', perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { ramProfile: 'low-ram', perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { perfProfile: 'low', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { perfProfile: { name: 'low' }, deviceMemoryGb: 8, adapterLimits: highAdapter },
    { isSoftwareOrIntegrated: true, perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { gpuAdapter: { vendor: 'google', description: 'SwiftShader Software' }, perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { gpuAdapter: { vendor: 'intel', description: 'Integrated iGPU', isIntegrated: true }, perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: highAdapter },
    { adapterLimits: { maxBufferSize: 256 * MiB }, perfProfile: 'high', deviceMemoryGb: 8 },
    { deviceMemoryGb: 4, perfProfile: 'high', adapterLimits: highAdapter },
    {},
  ];
  for (const input of cases) assert.deepEqual(policy.resolveGpuBudgetMb(input), { budgetMb: 768, forced: false });
  assert.equal(policy.resolveGpuRingCapacityBytes({ ramProfile: 'low', deviceMemoryGb: 8 }), 4 * MiB);
  assert.equal(policy.resolveGpuRingCapacityBytes({ ramProfile: 'low-ram', perfProfile: 'high' }), 4 * MiB);
  assert.equal(policy.resolveGpuRingCapacityBytes({ perfProfile: 'low', deviceMemoryGb: 8 }), 4 * MiB);
  assert.equal(policy.resolveGpuRingCapacityBytes({ deviceMemoryGb: 4, perfProfile: 'high' }), 4 * MiB);
  assert.equal(policy.resolveGpuRingCapacityBytes({}), 4 * MiB);
});

test('16gb RAM profile resolves to 1024 MiB budget & 8 MiB ring', () => {
  assert.deepEqual(
    policy.resolveGpuBudgetMb({ ramProfile: '16gb', perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: { maxBufferSize: 4 * GiB } }),
    { budgetMb: 1024, forced: false }
  );
  assert.equal(policy.resolveGpuRingCapacityBytes({ ramProfile: '16gb', perfProfile: 'high', deviceMemoryGb: 8 }), 8 * MiB);
});

test('balanced profile or <=1 GiB maxBufferSize resolves to 1536 MiB budget & 8 MiB ring', () => {
  assert.deepEqual(policy.resolveGpuBudgetMb({ perfProfile: 'balanced', deviceMemoryGb: 8, adapterLimits: { maxBufferSize: 4 * GiB } }), { budgetMb: 1536, forced: false });
  assert.deepEqual(policy.resolveGpuBudgetMb({ perfProfile: { name: 'balanced' }, deviceMemoryGb: 8, adapterLimits: { maxBufferSize: 2 * GiB } }), { budgetMb: 1536, forced: false });
  assert.deepEqual(policy.resolveGpuBudgetMb({ perfProfile: 'high', deviceMemoryGb: 8, adapterLimits: { maxBufferSize: 1 * GiB } }), { budgetMb: 1536, forced: false });
  assert.equal(policy.resolveGpuRingCapacityBytes({ perfProfile: 'balanced', deviceMemoryGb: 8 }), 8 * MiB);
});

test('desktop discrete GPUs resolve to 2048 MiB mid-range and 3072 MiB high-RAM with 16 MiB ring', () => {
  assert.deepEqual(policy.resolveGpuBudgetMb({ adapterLimits: { maxBufferSize: 1536 * MiB }, perfProfile: 'high', deviceMemoryGb: 8 }), { budgetMb: 2048, forced: false });
  assert.deepEqual(policy.resolveGpuBudgetMb({ adapterLimits: { maxBufferSize: 2 * GiB }, perfProfile: null, deviceMemoryGb: 0 }), { budgetMb: 2048, forced: false });
  assert.deepEqual(policy.resolveGpuBudgetMb({ adapterLimits: { maxBufferSize: 2 * GiB }, perfProfile: 'high', deviceMemoryGb: 8 }), { budgetMb: 3072, forced: false });
  assert.deepEqual(policy.resolveGpuBudgetMb({ adapterLimits: { maxBufferSize: 4 * GiB }, deviceMemoryGb: 8 }), { budgetMb: 3072, forced: false });
  assert.equal(policy.resolveGpuRingCapacityBytes({ perfProfile: 'high', deviceMemoryGb: 8 }), 16 * MiB);
  assert.equal(policy.resolveGpuRingCapacityBytes({ deviceMemoryGb: 8 }), 16 * MiB);
});

test('explicit ?gpuBudgetMb= override forces budget and clamps [256..8192]', () => {
  assert.equal(policy.parseGpuBudgetMbQuery('?gpuBudgetMb=4096'), 4096);
  assert.equal(policy.parseGpuBudgetMbQuery('?gpu_budget_mb=2048'), 2048);
  assert.equal(policy.parseGpuBudgetMbQuery(new URLSearchParams('gpuBudgetMb=128')), 256);
  assert.equal(policy.parseGpuBudgetMbQuery('?gpuBudgetMb=16384'), 8192);
  for (const bad of ['0', '-1024', 'abc']) assert.equal(policy.parseGpuBudgetMbQuery(`?gpuBudgetMb=${bad}`), null);

  assert.deepEqual(policy.resolveGpuBudgetMb({ queryGpuBudgetMb: 4096, ramProfile: 'low', isSoftwareOrIntegrated: true }), { budgetMb: 4096, forced: true });
  assert.deepEqual(policy.resolveGpuBudgetMb({ queryGpuBudgetMb: 64 }), { budgetMb: 256, forced: true });
  assert.deepEqual(policy.resolveGpuBudgetMb({ queryGpuBudgetMb: 20000 }), { budgetMb: 8192, forced: true });
  assert.equal(policy.buildGpuBudgetRuntimeArg({ budgetMb: 4096, forced: true }), '--gpu-budget-mb-force=4096');
  assert.equal(policy.buildGpuBudgetRuntimeArg({ budgetMb: 3072, forced: false }), '--gpu-budget-mb=3072');
});

test('explicit ?gpuRingMb= accepts power-of-two [1..64] and rejects non-power-of-two', () => {
  for (const mb of [1, 2, 4, 8, 16, 32, 64]) {
    assert.equal(policy.parseGpuRingMbQuery(`?gpuRingMb=${mb}`), mb);
    assert.equal(policy.resolveGpuRingCapacityBytes({ queryGpuRingMb: mb, ramProfile: 'low' }), mb * MiB);
  }
  for (const bad of ['0', '-4', '3', '6', '12', '24', '128', 'abc', '']) {
    assert.equal(policy.parseGpuRingMbQuery(`?gpuRingMb=${bad}`), null);
  }
  assert.equal(policy.resolveGpuRingCapacityBytes({ queryGpuRingMb: 12, perfProfile: 'high', deviceMemoryGb: 8 }), 16 * MiB);
});

test('SAB ring fallback ladder degrades cleanly on RangeError and never grows above explicit cap', () => {
  assert.deepEqual(policy.buildGpuRingFallbackCandidates(16 * MiB), [16 * MiB, 8 * MiB, 4 * MiB, 2 * MiB, 1 * MiB]);
  assert.deepEqual(policy.buildGpuRingFallbackCandidates(8 * MiB), [8 * MiB, 4 * MiB, 2 * MiB, 1 * MiB]);
  assert.deepEqual(policy.buildGpuRingFallbackCandidates(256 * 1024), [256 * 1024]);

  const tried = [];
  const res = policy.allocateGpuRingSab((cap) => {
    tried.push(cap);
    return cap <= 4 * MiB ? { capacityBytes: cap } : null;
  }, 16 * MiB);
  assert.deepEqual(tried, [16 * MiB, 8 * MiB, 4 * MiB]);
  assert.deepEqual(res, { capacityBytes: 4 * MiB });
});

test('classic Web Worker VM + Node CommonJS UMD idempotency', () => {
  const src = fs.readFileSync(path.join(repoRoot, 'web', 'bootstrap', 'gpu_budget_policy.js'), 'utf8');
  const sandbox = { URLSearchParams, console };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, { filename: 'gpu_budget_policy.js' });
  assert.equal(typeof sandbox.PlayGta6GpuBudgetPolicy.resolveGpuBudgetMb, 'function');
  assert.equal(typeof sandbox.PlayGta6GpuBudgetPolicy.resolveGpuRingCapacityBytes, 'function');
  // Reloading in the same classic worker must stay idempotent and never throw.
  vm.runInContext(src, sandbox, { filename: 'gpu_budget_policy.js' });
  const vmRes = sandbox.PlayGta6GpuBudgetPolicy.resolveGpuBudgetMb({
    adapterLimits: { maxBufferSize: 2 * GiB },
    perfProfile: 'high',
    deviceMemoryGb: 8,
  });
  assert.equal(vmRes.budgetMb, 3072);
  assert.equal(vmRes.forced, false);
});

test('app_bootstrap forwards ?gpuBudgetMb= and ?gpuRingMb= query overrides to loader worker', async () => {
  const posted = [];
  const offscreen = { width: 1280, height: 720 };
  const app = bootstrapPlayGta6App({
    canvas: { clientWidth: 1280, clientHeight: 720, transferControlToOffscreen: () => offscreen },
    windowObj: {
      location: { href: 'http://127.0.0.1:8080/?gpuBudgetMb=4096&gpuRingMb=8', search: '?gpuBudgetMb=4096&gpuRingMb=8', origin: 'http://127.0.0.1:8080' },
      devicePixelRatio: 1,
      crossOriginIsolated: true,
      SharedArrayBuffer,
      WebAssembly,
      addEventListener() {},
      removeEventListener() {},
    },
    navigatorObj: { gpu: {}, deviceMemory: 8, hardwareConcurrency: 16 },
    createWasmWorker: () => ({ postMessage(p) { posted.push(p); }, terminate() {} }),
    fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ ok: true, coopCoep: true, hasWasmBinary: true }) }),
    enableAudio: false, enableStorage: false, enableInput: false, enableBootOrchestrator: false, enableSplashOverlay: false,
  });
  const started = await app.start();
  assert.equal(started.ok, true);
  assert.ok(posted.length >= 1, 'expected loader init postMessage');
  assert.equal(posted[0].gpuBudgetMb, 4096);
  assert.equal(posted[0].gpuRingCapacityBytes, 8 * MiB);
  await app.destroy();
});

test('wgpu_worker_init posts adapterLimits in its ready message', async () => {
  const { createWgpuWorkerHandler } = require('../web/workers/wgpu_worker.js');
  const posted = [];
  const fakeDevice = {
    limits: { maxBufferSize: 2 * GiB, maxStorageBufferBindingSize: 1 * GiB, maxTextureDimension2D: 16384 },
    features: new Set(),
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: async () => {} },
    lost: new Promise(() => {}),
    addEventListener() {}, pushErrorScope() {}, popErrorScope: async () => null,
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
    createBuffer: () => ({ destroy() {} }),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
  };
  const fakeAdapter = {
    info: { vendor: 'desktop', architecture: 'discrete' },
    limits: { maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 2 * GiB, maxTextureDimension2D: 16384 },
    features: new Set(),
    requestDevice: async () => fakeDevice,
  };
  const desc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { gpu: { requestAdapter: async () => fakeAdapter, getPreferredCanvasFormat: () => 'bgra8unorm' } },
  });
  const handler = createWgpuWorkerHandler({ postMessage(m) { posted.push(m); }, enableSwapchain: false, enableRtBvhPrelude: false });
  try {
    await handler.handleMessage({
      init: true,
      canvas: { width: 640, height: 360, getContext: () => ({ configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) }) },
      width: 640,
      height: 360,
    });
  } finally {
    if (desc) Object.defineProperty(globalThis, 'navigator', desc);
    else delete globalThis.navigator;
  }
  const ready = posted.find((m) => m && m.ready === true);
  assert.ok(ready, 'expected ready message from wgpu_worker_init');
  assert.deepEqual(ready.adapterLimits, {
    maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 2 * GiB, maxTextureDimension2D: 16384,
  });
});

test('loader.js classic worker uses 16 MiB ring and passes adaptive/forced --gpu-budget-mb arg to createRuntimeModule', async () => {
  const loaderSrc = fs.readFileSync(path.join(repoRoot, 'web', 'loader.js'), 'utf8');

  async function runLoaderScenario(initMsg, gpuReadyMsg) {
    let capturedModuleConfig = null;
    const spawned = [];
    class FakeWorker {
      constructor(url) { this.url = url; this.posted = []; this.onmessage = null; this.onerror = null; spawned.push(this); }
      postMessage(msg) { this.posted.push(msg); }
      terminate() {}
    }

    const sandbox = {
      console, URL, URLSearchParams, TextDecoder, TextEncoder, SharedArrayBuffer, Atomics,
      Int32Array, Uint32Array, Uint8Array, DataView, ArrayBuffer, BigInt, WebAssembly,
      performance: { now: () => 0 }, navigator: { deviceMemory: 8 },
      location: { href: 'http://127.0.0.1:8080/loader.js', origin: 'http://127.0.0.1:8080' },
      Worker: FakeWorker, setTimeout, clearTimeout, setInterval: () => 0, clearInterval() {}, postMessage() {},
      fetch: async (url) => (String(url).includes('runtime.js') ? { ok: true, status: 200 } : { ok: false, status: 404, json: async () => ({}) }),
      importScripts(rel) {
        if (String(rel).includes('runtime.js')) {
          sandbox.createRuntimeModule = async (cfg) => { capturedModuleConfig = cfg; return { HEAPU8: new Uint8Array(64) }; };
          return;
        }
        vm.runInContext(fs.readFileSync(path.resolve(repoRoot, 'web', rel), 'utf8'), sandbox, { filename: rel });
      },
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;
    vm.createContext(sandbox);
    vm.runInContext(loaderSrc, sandbox, { filename: 'loader.js' });

    sandbox.onmessage({ data: initMsg });
    const ioW = spawned.find((w) => w.url.includes('io_worker'));
    const gpuW = spawned.find((w) => w.url.includes('wgpu_worker'));
    const audW = spawned.find((w) => w.url.includes('audio_worker'));
    assert.ok(ioW && gpuW && audW, 'expected io, gpu, and audio workers');

    const attachRingMsg = gpuW.posted.find((m) => m && m.attachRing && m.ringSab);
    const ringCapacityBytes = attachRingMsg ? new Uint32Array(attachRingMsg.ringSab, 0, 16)[2] : 0;

    ioW.onmessage({ data: { ready: true } });
    audW.onmessage({ data: { ready: true } });
    gpuW.onmessage({ data: gpuReadyMsg });

    for (let i = 0; i < 20 && !capturedModuleConfig; i += 1) await new Promise((r) => setTimeout(r, 5));
    return { ringCapacityBytes, capturedModuleConfig };
  }

  const desktop = await runLoaderScenario(
    { canvas: { id: 'c' }, width: 1280, height: 720, dataBase: '/data/', perfProfile: { name: 'high' } },
    {
      ready: true,
      adapter: 'discrete desktop gpu',
      gpuAdapter: { vendor: 'desktop', architecture: 'discrete' },
      adapterLimits: { maxBufferSize: 2 * GiB, maxStorageBufferBindingSize: 2 * GiB, maxTextureDimension2D: 16384 },
    }
  );
  assert.equal(desktop.ringCapacityBytes, 16 * MiB);
  assert.ok(desktop.capturedModuleConfig && desktop.capturedModuleConfig.arguments.includes('--gpu-budget-mb=3072'));

  const forced = await runLoaderScenario(
    { canvas: { id: 'c' }, width: 1280, height: 720, dataBase: '/data/', gpuBudgetMb: 4096, gpuRingCapacityBytes: 8 * MiB, ramProfile: 'low' },
    {
      ready: true,
      adapter: 'SwiftShader Software',
      gpuAdapter: { vendor: 'google', description: 'SwiftShader' },
      adapterLimits: { maxBufferSize: 256 * MiB },
    }
  );
  assert.equal(forced.ringCapacityBytes, 8 * MiB);
  assert.ok(forced.capturedModuleConfig && forced.capturedModuleConfig.arguments.includes('--gpu-budget-mb-force=4096'));
});
