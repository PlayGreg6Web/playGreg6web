import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

const prewarmBridgeMod = require('../web/workers/prewarm_bridge.js');
const {
  PREWARM_KIND_GRAPHICS,
  PREWARM_KIND_COMPUTE,
  formatShaderKeyHex,
  executePrewarmTask,
  attachPrewarmBridge,
} = prewarmBridgeMod;

const { PsoPrewarmer } = require('../web/workers/pso_prewarmer.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { SplashFrameBridge, SPLASH_FRAME_SOURCE } = require('../web/workers/splash_frame_bridge.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeComputeRecipe(index) {
  return {
    kind: 'compute',
    csHash: `0x${index.toString(16).padStart(16, '0')}`,
    computeEntry: 'cs_main',
    layoutKey: 'auto',
  };
}

// ============================================================================
// 1. prewarm_bridge.js: real shader cache wiring & zero getCompilationInfo stall
// ============================================================================

test('prewarm_bridge: compileShaderEntry populates shaderModuleLru & pipelineCache without getCompilationInfo() stall', async () => {
  let createShaderCalls = 0;
  let compilationInfoCalls = 0;

  const device = {
    createShaderModule(desc) {
      createShaderCalls += 1;
      return {
        label: desc.label,
        code: desc.code,
        async getCompilationInfo() {
          compilationInfoCalls += 1;
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync(desc) {
      return { label: desc.label };
    },
  };

  const lruMap = new Map();
  const shaderModuleLru = {
    get: (k) => lruMap.get(k),
    set: (k, mod) => lruMap.set(k, mod),
  };

  const csHash = 0x1111222233334444n;
  const shaderPack = new Map([
    [formatShaderKeyHex(csHash), { wgsl: '@compute @workgroup_size(1) fn main() {}' }],
  ]);

  const processor = { device, shaderPack, shaderModuleLru };

  // First prewarm populates shaderModuleLru without stalling on getCompilationInfo().
  const res1 = await executePrewarmTask(processor, {
    id: 1,
    kind: PREWARM_KIND_COMPUTE,
    key0: csHash,
    key1: 0n,
  });
  assert.equal(res1.ok, true);
  assert.equal(createShaderCalls, 1);
  assert.equal(compilationInfoCalls, 0, 'getCompilationInfo() must not stall prewarm hot path');
  assert.ok(lruMap.has(formatShaderKeyHex(csHash)), 'compiled GPUShaderModule must populate shaderModuleLru');

  // Second task reuses the cached GPUShaderModule from shaderModuleLru (0 new createShaderModule calls).
  const res2 = await executePrewarmTask(processor, {
    id: 2,
    kind: PREWARM_KIND_COMPUTE,
    key0: csHash,
    key1: 0n,
  });
  assert.equal(res2.ok, true);
  assert.equal(createShaderCalls, 1, 'second prewarm should hit shaderModuleLru');
  assert.equal(compilationInfoCalls, 0);

  // Opt-in debug flag checkCompilationInfo: true runs getCompilationInfo() and surfaces WGSL errors.
  const badHash = 0xdeadbeef00000001n;
  shaderPack.set(formatShaderKeyHex(badHash), { wgsl: '@compute fn bad() {}' });
  const errDevice = {
    createShaderModule(desc) {
      return {
        label: desc.label,
        async getCompilationInfo() {
          compilationInfoCalls += 1;
          return { messages: [{ type: 'error', message: 'synthetic wgsl syntax error' }] };
        },
      };
    },
  };
  const errRes = await executePrewarmTask(
    { device: errDevice, shaderPack },
    { id: 3, kind: PREWARM_KIND_COMPUTE, key0: badHash, key1: 0n },
    { checkCompilationInfo: true, buildComputePipeline: false },
  );
  assert.equal(errRes.ok, false);
  assert.match(errRes.error, /synthetic wgsl syntax error/);
  assert.equal(compilationInfoCalls, 1);

  // Also verify _getOrCreatePackShaderModule and getOrCreate hooks are honored when present.
  let packHookCalls = 0;
  const packCachedMod = { label: 'from-pack-hook' };
  const resPackHook = await executePrewarmTask(
    {
      device,
      shaderPack,
      _getOrCreatePackShaderModule(key, code) {
        packHookCalls += 1;
        assert.equal(key, formatShaderKeyHex(csHash));
        assert.ok(code.includes('@compute'));
        return packCachedMod;
      },
    },
    { id: 4, kind: PREWARM_KIND_COMPUTE, key0: csHash, key1: 0n },
    { buildComputePipeline: false },
  );
  assert.equal(resPackHook.ok, true);
  assert.equal(packHookCalls, 1);
});

// ============================================================================
// 2. prewarm_bridge.js: compute & graphics routing through asyncPipelineCache
// ============================================================================

test('prewarm_bridge: compute & graphics tasks route through asyncPipelineCache with PRIORITY.LOW', async () => {
  let directComputeCalls = 0;
  let directRenderCalls = 0;
  const asyncComputeCalls = [];
  const asyncRenderCalls = [];

  const device = {
    createShaderModule(desc) {
      return { label: desc.label, code: desc.code };
    },
    async createComputePipelineAsync() {
      directComputeCalls += 1;
      return { direct: true };
    },
    async createRenderPipelineAsync() {
      directRenderCalls += 1;
      return { direct: true };
    },
  };

  const asyncPipelineCache = {
    PRIORITY: { CRITICAL: 100, HIGH: 20, NORMAL: 10, LOW: 0 },
    async getOrCreateComputePipelineAsync(desc, dedupeKey, priority) {
      asyncComputeCalls.push({ desc, dedupeKey, priority });
      return { kind: 'compute', dedupeKey };
    },
    async getOrCreateRenderPipelineAsync(desc, dedupeKey, priority) {
      asyncRenderCalls.push({ desc, dedupeKey, priority });
      return { kind: 'render', dedupeKey };
    },
    getStats() {
      return { inFlight: 0, queued: 0 };
    },
  };

  const csHash = 0xa001n;
  const vsHash = 0xb001n;
  const fsHash = 0xc001n;
  const shaderPack = new Map([
    [formatShaderKeyHex(csHash), { wgsl: '@compute @workgroup_size(1) fn main() {}' }],
    [formatShaderKeyHex(vsHash), { wgsl: '@vertex fn main() -> @builtin(position) vec4f { return vec4f(0.0); }' }],
    [formatShaderKeyHex(fsHash), { wgsl: '@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }' }],
  ]);

  const shaderModules = new Map();
  const processor = {
    device,
    shaderPack,
    asyncPipelineCache,
    shaderModuleLru: {
      get: (k) => shaderModules.get(k),
      set: (k, v) => shaderModules.set(k, v),
    },
  };

  // Compute task routes via asyncPipelineCache.getOrCreateComputePipelineAsync(..., PRIORITY.LOW)
  const csRes = await executePrewarmTask(processor, {
    id: 10,
    kind: PREWARM_KIND_COMPUTE,
    key0: csHash,
    key1: 0n,
  });
  assert.equal(csRes.ok, true);
  assert.equal(directComputeCalls, 0, 'must not bypass asyncPipelineCache to device.createComputePipelineAsync');
  assert.equal(asyncComputeCalls.length, 1);
  assert.equal(asyncComputeCalls[0].priority, asyncPipelineCache.PRIORITY.LOW);
  assert.ok(asyncComputeCalls[0].dedupeKey.includes(formatShaderKeyHex(csHash)));

  // Graphics task with layout routes via asyncPipelineCache.getOrCreateRenderPipelineAsync(..., PRIORITY.LOW)
  const gfxRes = await executePrewarmTask(processor, {
    id: 11,
    kind: PREWARM_KIND_GRAPHICS,
    key0: vsHash,
    key1: fsHash,
    layout: 'auto',
  });
  assert.equal(gfxRes.ok, true);
  assert.equal(directRenderCalls, 0);
  assert.equal(asyncRenderCalls.length, 1);
  assert.equal(asyncRenderCalls[0].priority, asyncPipelineCache.PRIORITY.LOW);
  assert.ok(shaderModules.has(formatShaderKeyHex(vsHash)));
  assert.ok(shaderModules.has(formatShaderKeyHex(fsHash)));

  // Verify real AsyncPipelineCache (compileComputePipeline) populates its actual ready cache!
  const realDevice = {
    createShaderModule: (desc) => ({ label: desc.label }),
    createComputePipelineAsync: async (desc) => ({ label: desc.label, kind: 'real-compute' }),
  };
  const realAsyncCache = new AsyncPipelineCache({ device: realDevice, maxConcurrent: 2 });
  const realRes = await executePrewarmTask(
    { device: realDevice, shaderPack, asyncPipelineCache: realAsyncCache },
    { id: 12, kind: PREWARM_KIND_COMPUTE, key0: csHash, key1: 0n },
  );
  assert.equal(realRes.ok, true);
  const expectedKey = `prewarm:cs:${formatShaderKeyHex(csHash)}:main`;
  assert.equal(realAsyncCache.hasReady(expectedKey), true, 'real AsyncPipelineCache must retain compiled compute PSO');
  realAsyncCache.destroy();
});

// ============================================================================
// 3. prewarm_bridge.js & wgpu_worker.js: real idle probing + completedKeys LRU
// ============================================================================

test('prewarm_bridge: defaultIsProcessorIdle probes asyncPipelineCache.getStats(), _renderStateExt, and _presentState.activePass', async () => {
  let asyncStats = { inFlight: 1, queued: 0 };
  const pendingRender = new Map();
  const pendingCompute = new Map();
  const presentState = { activePass: null };
  let compiled = 0;

  const proc = {
    asyncPipelineCache: { getStats: () => asyncStats },
    _renderStateExt: {
      pendingAsyncRenderPipelines: pendingRender,
      pendingAsyncComputePipelines: pendingCompute,
    },
    _presentState: presentState,
  };

  const bridge = attachPrewarmBridge(proc, {
    yieldRetryMs: 8,
    buildTask: async () => {
      compiled += 1;
      return { ok: true, buildNs: 100 };
    },
  });

  // 1) Busy via asyncPipelineCache.getStats().inFlight > 0
  const p1 = bridge.executeTask({ id: 1, kind: PREWARM_KIND_COMPUTE, key0: 0x101n, key1: 0n });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(compiled, 0, 'must yield when asyncPipelineCache inFlight > 0');

  // 2) Busy via asyncPipelineCache.getStats().queued > 0
  asyncStats = { inFlight: 0, queued: 2 };
  bridge.pump();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 0, 'must yield when asyncPipelineCache queued > 0');

  // 3) Busy via _renderStateExt.pendingAsyncRenderPipelines
  asyncStats = { inFlight: 0, queued: 0 };
  pendingRender.set(1, { token: true });
  bridge.pump();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 0, 'must yield when pendingAsyncRenderPipelines.size > 0');

  // 4) Busy via _renderStateExt.pendingAsyncComputePipelines
  pendingRender.clear();
  pendingCompute.set(2, { token: true });
  bridge.pump();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 0, 'must yield when pendingAsyncComputePipelines.size > 0');

  // 5) Busy via _presentState.activePass
  pendingCompute.clear();
  presentState.activePass = { kind: 'renderPass' };
  bridge.pump();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 0, 'must yield when _presentState.activePass is active');

  // Clear activePass -> prewarm immediately drains and completes!
  presentState.activePass = null;
  bridge.pump();
  const r1 = await p1;
  assert.equal(r1.ok, true);
  assert.equal(compiled, 1);

  // Also verify WgpuCommandProcessor.prototype.isPrewarmIdle() checks activePass & _renderStateExt!
  const isPrewarmIdle = wgpuWorkerMod.WgpuCommandProcessor.prototype.isPrewarmIdle;
  const fakeWgpuProc = {
    _destroyed: false,
    _deviceLost: false,
    _deviceRecovering: false,
    _hasPendingUploadCommands: false,
    _presentState: { activePass: null },
    _renderStateExt: {
      pendingAsyncRenderPipelines: new Map(),
      pendingAsyncComputePipelines: new Map(),
    },
    _passCommands: [],
    _pendingShaderCompiles: 0,
    _inFlightPipelineCompiles: 0,
    _activeRangedShaderCompiles: 0,
    asyncPipelineCache: { getStats: () => ({ inFlight: 0, queued: 0 }) },
  };
  assert.equal(isPrewarmIdle.call(fakeWgpuProc), true);
  fakeWgpuProc._presentState.activePass = { pass: 1 };
  assert.equal(isPrewarmIdle.call(fakeWgpuProc), false, 'isPrewarmIdle must be false during activePass');
  fakeWgpuProc._presentState.activePass = null;
  fakeWgpuProc._renderStateExt.pendingAsyncRenderPipelines.set(7, {});
  assert.equal(isPrewarmIdle.call(fakeWgpuProc), false, 'isPrewarmIdle must be false with pending async render pipelines');
  fakeWgpuProc._renderStateExt.pendingAsyncRenderPipelines.clear();
  fakeWgpuProc._renderStateExt.pendingAsyncComputePipelines.set(8, {});
  assert.equal(isPrewarmIdle.call(fakeWgpuProc), false, 'isPrewarmIdle must be false with pending async compute pipelines');
  fakeWgpuProc._renderStateExt.pendingAsyncComputePipelines.clear();
  assert.equal(isPrewarmIdle.call(fakeWgpuProc), true);

  bridge.destroy();
});

test('prewarm_bridge: bounded LRU completedKeys makes repeat tasks O(1) no-ops and clears on reset/device-lost/pack-reload', async () => {
  let compileCount = 0;
  const pack1 = new Map();
  const proc = { shaderPack: pack1 };

  const bridge = attachPrewarmBridge(proc, {
    completedKeysCap: 3,
    buildTask: async () => {
      compileCount += 1;
      return { ok: true, buildNs: 500 };
    },
  });

  // First compile executes buildTask; repeat is an O(1) no-op!
  const a1 = await bridge.executeTask({ id: 1, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(a1.ok, true);
  assert.equal(compileCount, 1);

  const a2 = await bridge.executeTask({ id: 2, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(a2.ok, true);
  assert.equal(a2.buildNs, 0);
  assert.equal(compileCount, 1, 'already-warmed key must be an O(1) no-op');

  // Fill LRU to cap (keys 1, 2, 3), refresh key 1, then insert key 4 -> evicts oldest (key 2)!
  await bridge.executeTask({ id: 3, kind: PREWARM_KIND_COMPUTE, key0: 2n, key1: 0n });
  await bridge.executeTask({ id: 4, kind: PREWARM_KIND_COMPUTE, key0: 3n, key1: 0n });
  assert.equal(compileCount, 3);
  await bridge.executeTask({ id: 5, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n }); // refresh key 1
  assert.equal(compileCount, 3);
  await bridge.executeTask({ id: 6, kind: PREWARM_KIND_COMPUTE, key0: 4n, key1: 0n }); // evicts key 2
  assert.equal(compileCount, 4);

  // Key 1 is still warm; key 2 was evicted and recompiles!
  await bridge.executeTask({ id: 7, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(compileCount, 4);
  await bridge.executeTask({ id: 8, kind: PREWARM_KIND_COMPUTE, key0: 2n, key1: 0n });
  assert.equal(compileCount, 5);

  // reset() clears completedKeys -> key 1 recompiles.
  bridge.reset();
  await bridge.executeTask({ id: 9, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(compileCount, 6);

  // onDeviceLost() clears completedKeys -> key 1 recompiles.
  bridge.onDeviceLost();
  await bridge.executeTask({ id: 10, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(compileCount, 7);

  // Pack reload (new shaderPack reference on processor) clears completedKeys -> key 1 recompiles.
  proc.shaderPack = new Map();
  await bridge.executeTask({ id: 11, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(compileCount, 8);

  // Explicit onPackReload() clears completedKeys -> key 1 recompiles.
  bridge.onPackReload();
  await bridge.executeTask({ id: 12, kind: PREWARM_KIND_COMPUTE, key0: 1n, key1: 0n });
  assert.equal(compileCount, 9);

  bridge.destroy();
});

// ============================================================================
// 4. pso_prewarmer.js: idle-before-slot, preemption release & non-dropping pool
// ============================================================================

test('PsoPrewarmer: waits for idle BEFORE acquiring slot and releases slot if preempted on acquire', async () => {
  let idle = false;
  let compileCount = 0;
  const device = { createComputePipelineAsync: async () => ({ ok: true }) };
  const resolver = (recipe) => ({ layout: 'auto', compute: { module: { h: recipe.csHash }, entryPoint: 'cs_main' } });

  const prewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 2,
    isIdle: () => idle,
    yieldRetryMs: 8,
    compile: async (_kind, _desc, recipe) => {
      compileCount += 1;
      return { key: recipe.key };
    },
  });

  const p = prewarmer.prewarm([makeComputeRecipe(1), makeComputeRecipe(2)], resolver);
  await new Promise((r) => setTimeout(r, 20));

  // While busy (idle === false), prewarm must hold ZERO concurrency slots!
  assert.equal(prewarmer._activeCompiles, 0, 'prewarm must not hold concurrency slots while busy');
  assert.equal(prewarmer.getStats().inFlight, 0);
  assert.equal(compileCount, 0);

  idle = true;
  const summary = await p;
  assert.equal(summary.succeeded, 2);
  assert.equal(compileCount, 2);

  // Test post-acquire preemption: isIdle() returns true once (passing _waitForIdle), then false
  // immediately on the post-acquire re-check -> slot is released and retried when idle returns!
  let idleChecks = 0;
  let sawReleasedWhileBusy = false;
  const preemptPrewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 1,
    yieldRetryMs: 8,
    isIdle: () => {
      idleChecks += 1;
      if (idleChecks === 1) return true; // passes _waitForIdle
      if (idleChecks === 2) return false; // preempted right after _acquireSlot!
      if (idleChecks === 3) {
        // Verify slot was actually released before entering the second waitForIdle!
        if (preemptPrewarmer._activeCompiles === 0) {
          sawReleasedWhileBusy = true;
        }
        return false;
      }
      return true;
    },
    compile: async (_kind, _desc, recipe) => ({ key: recipe.key }),
  });

  const res = await preemptPrewarmer.prewarm([makeComputeRecipe(99)], resolver);
  assert.equal(res.succeeded, 1);
  assert.equal(sawReleasedWhileBusy, true, 'preempted task must release slot before waiting for idle again');
  assert.equal(preemptPrewarmer._activeCompiles, 0);
});

test('PsoPrewarmer: bounded worker-pool cursor processes bursts > maxQueueSize lazily without dropping recipes', async () => {
  let active = 0;
  let peakActive = 0;
  let peakPending = 0;
  const device = { createComputePipelineAsync: async () => ({ ok: true }) };
  const resolver = (recipe) => ({ layout: 'auto', compute: { module: { h: recipe.csHash }, entryPoint: 'cs_main' } });

  // maxQueueSize=4 with rejectOnQueueFull: false, burst of 120 recipes (30x maxQueueSize!)
  const prewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 3,
    maxQueueSize: 4,
    rejectOnQueueFull: false,
    compile: async (_kind, _desc, recipe) => {
      active += 1;
      if (active > peakActive) peakActive = active;
      if (prewarmer._pendingByKey.size > peakPending) peakPending = prewarmer._pendingByKey.size;
      await Promise.resolve();
      active -= 1;
      return { key: recipe.key };
    },
  });

  const burst = [];
  for (let i = 1; i <= 120; i += 1) {
    burst.push(makeComputeRecipe(i));
  }

  const summary = await prewarmer.prewarm(burst, resolver);
  assert.equal(summary.ok, true);
  assert.equal(summary.total, 120);
  assert.equal(summary.succeeded, 120, 'burst > maxQueueSize must process every recipe lazily with zero drops');
  assert.equal(summary.failed, 0);
  assert.ok(peakActive <= 3, `peakActive ${peakActive} exceeded maxConcurrency 3`);
  assert.ok(peakPending <= 3, `peakPending ${peakPending} exceeded maxConcurrency 3 (no Promise storm)`);

  // Also test default constructor (no explicit maxQueueSize) with burst > DEFAULT_MAX_MANIFEST_ENTRIES (2048):
  const defaultPrewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 4,
    maxEntries: 64,
    compile: async (_kind, _desc, recipe) => ({ key: recipe.key }),
  });
  const bigBurst = [];
  for (let i = 1; i <= 2100; i += 1) {
    bigBurst.push(makeComputeRecipe(10000 + i));
  }
  const bigSummary = await defaultPrewarmer.prewarm(bigBurst, resolver);
  assert.equal(bigSummary.succeeded, 2100);
  assert.equal(bigSummary.failed, 0, 'default PsoPrewarmer must never drop large bursts with prewarm_queue_full');
});

// ============================================================================
// 5. splash_frame_bridge.js: zero-copy copyExternalImageToTexture & fallbacks
// ============================================================================

function createSplashMockDevice(options = {}) {
  const copyCalls = [];
  const writeTextureCalls = [];
  const createdTextures = [];

  const queue = {
    submit() {},
    writeBuffer() {},
    writeTexture(dest, data) {
      writeTextureCalls.push({ dest, data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) });
    },
  };
  if (options.supportCopyExternal !== false) {
    queue.copyExternalImageToTexture = (source, dest, size) => {
      if (options.throwOnCopyExternal) {
        throw new Error('simulated copyExternalImageToTexture failure');
      }
      copyCalls.push({ source: source.source, texture: dest.texture, width: size.width, height: size.height });
    };
  }

  return {
    queue,
    copyCalls,
    writeTextureCalls,
    createdTextures,
    createTexture(desc) {
      const tex = {
        ...desc,
        destroyed: false,
        createView() {
          return { kind: 'GPUTextureView', texture: tex };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler() {
      return { kind: 'GPUSampler' };
    },
    createShaderModule() {
      return { kind: 'GPUShaderModule' };
    },
    createBindGroupLayout() {
      return { kind: 'GPUBindGroupLayout' };
    },
    createPipelineLayout() {
      return { kind: 'GPUPipelineLayout' };
    },
    createRenderPipeline() {
      return { kind: 'GPURenderPipeline' };
    },
    createBindGroup() {
      return { kind: 'GPUBindGroup' };
    },
    createBuffer(desc) {
      return { ...desc, destroy() {} };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            draw() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };
}

test('SplashFrameBridge: pushExternalImage uses zero-copy copyExternalImageToTexture without OffscreenCanvas getImageData() stall', () => {
  let offscreenCtorCalls = 0;
  let getImageDataCalls = 0;
  const origOffscreenCanvas = globalThis.OffscreenCanvas;

  globalThis.OffscreenCanvas = class MockOffscreenCanvas {
    constructor(w, h) {
      offscreenCtorCalls += 1;
      this.width = w;
      this.height = h;
    }
    getContext() {
      return {
        drawImage() {},
        getImageData: (_x, _y, w, h) => {
          getImageDataCalls += 1;
          const data = new Uint8ClampedArray(w * h * 4);
          data.fill(0x77);
          return { data };
        },
      };
    }
  };

  try {
    // 1) Happy path: device supports copyExternalImageToTexture -> ZERO OffscreenCanvas / getImageData calls!
    const device = createSplashMockDevice({ supportCopyExternal: true });
    const bridge = new SplashFrameBridge({ device, targetFps: 1000 });
    const gpuBitmap = { width: 16, height: 16, closeCalls: 0, close() { this.closeCalls += 1; } };

    bridge.pushExternalImage(gpuBitmap, { timestampMs: 0 });
    assert.equal(offscreenCtorCalls, 0, 'pushExternalImage must NOT create OffscreenCanvas when copyExternalImageToTexture is supported');
    assert.equal(getImageDataCalls, 0, 'pushExternalImage must NOT call getImageData() when copyExternalImageToTexture is supported');

    const r0 = bridge.renderFrame(device, { kind: 'GPUTextureView' }, 128, 128, 0);
    assert.equal(r0.presented, true);
    assert.equal(r0.source, SPLASH_FRAME_SOURCE.EXTERNAL);
    assert.equal(r0.zeroCopy, true);
    assert.equal(device.copyCalls.length, 1);
    assert.equal(device.copyCalls[0].source, gpuBitmap);
    assert.equal(offscreenCtorCalls, 0, 'renderFrame must NOT fall back to OffscreenCanvas when copyExternalImageToTexture succeeds');
    assert.equal(getImageDataCalls, 0);
    assert.equal(gpuBitmap.closeCalls, 1);
    bridge.dispose();

    // 2) Fallback when copyExternalImageToTexture is absent -> extracts RGBA via OffscreenCanvas!
    const noCopyDevice = createSplashMockDevice({ supportCopyExternal: false });
    const fallbackBridge = new SplashFrameBridge({ device: noCopyDevice, targetFps: 1000 });
    const bmpFallback = { width: 8, height: 8, closeCalls: 0, close() { this.closeCalls += 1; } };
    fallbackBridge.pushExternalImage(bmpFallback, { timestampMs: 0 });
    assert.equal(offscreenCtorCalls, 1);
    assert.equal(getImageDataCalls, 1);
    const r1 = fallbackBridge.renderFrame(noCopyDevice, { kind: 'GPUTextureView' }, 128, 128, 0);
    assert.equal(r1.presented, true);
    assert.ok(noCopyDevice.writeTextureCalls.some((c) => c.data[0] === 0x77));
    fallbackBridge.dispose();

    // 3) Fallback when copyExternalImageToTexture throws -> catches and falls back to extractRgbaFromExternal!
    const throwingDevice = createSplashMockDevice({ supportCopyExternal: true, throwOnCopyExternal: true });
    const throwBridge = new SplashFrameBridge({ device: throwingDevice, targetFps: 1000 });
    const bmpThrow = { width: 8, height: 8, closeCalls: 0, close() { this.closeCalls += 1; } };
    throwBridge.pushExternalImage(bmpThrow, { timestampMs: 0 });
    assert.equal(getImageDataCalls, 1, 'still deferred until renderFrame tries copyExternalImageToTexture');
    const r2 = throwBridge.renderFrame(throwingDevice, { kind: 'GPUTextureView' }, 128, 128, 0);
    assert.equal(r2.presented, true);
    assert.equal(getImageDataCalls, 2, 'must fall back to extractRgbaFromExternal when copyExternalImageToTexture throws');
    assert.ok(throwingDevice.writeTextureCalls.some((c) => c.data[0] === 0x77));
    throwBridge.dispose();
  } finally {
    if (origOffscreenCanvas === undefined) {
      delete globalThis.OffscreenCanvas;
    } else {
      globalThis.OffscreenCanvas = origOffscreenCanvas;
    }
  }
});

// ============================================================================
// 6. Classic Web Worker (double importScripts) dual-compatibility check
// ============================================================================

test('modified W5 worker modules load cleanly twice via classic Web Worker importScripts', () => {
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    performance,
    TextEncoder,
    TextDecoder,
    URL,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);

  for (const rel of [
    'web/workers/prewarm_bridge.js',
    'web/workers/pso_prewarmer.js',
    'web/workers/splash_frame_bridge.js',
  ]) {
    const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
    vm.runInContext(src, sandbox, { filename: rel });
    vm.runInContext(src, sandbox, { filename: `${rel}#2` });
  }

  assert.equal(typeof sandbox.PlayGta6PrewarmBridge.attachPrewarmBridge, 'function');
  assert.equal(typeof sandbox.PlayGta6PsoPrewarmer.PsoPrewarmer, 'function');
  assert.equal(typeof sandbox.PlayGta6SplashFrameBridge.SplashFrameBridge, 'function');
});
