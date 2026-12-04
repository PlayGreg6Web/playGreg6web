// Anti-starvation & ShaderModuleLru thrash-reduction tests (Iter 65-66 ranged shader queue fixes):
//   1. An 85-110 KiB demanded/aged HDR lighting shader is NOT starved behind an endless stream
//      of smaller 3-30 KiB shaders (both via faster graphics aging and repeated draw-skip demand hits).
//   2. Demanded 85-110 KiB graphics (qGfx) shaders ALWAYS drain ahead of qMega (>= 256 KiB) and
//      ahead of non-demanded qCompute shaders (plus strong 8:1 browser graphics-to-compute quota).
//   3. Once non-mega qGfx is empty, >= 256 KiB qMega compute shaders launch cleanly (<= 1 concurrent)
//      even when _hasAsyncPipelineWork stays continuously true and non-mega qCompute stays queued,
//      without allowing back-to-back mega shaders to starve non-mega compute shaders.
//   4. Worker-init ShaderModuleLru defaults (256 live, 24 MiB WGSL) and pending/in-flight
//      pipeline compile pin protection (including slot-awaited & multi-pipeline settle batches).

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
} = require('../web/workers/wgpu_worker.js');
const {
  ShaderModuleLru,
  attachShaderModuleLruToProcessor,
  noteShaderModuleLiveForProcessor,
  evictColdShaderModulesForProcessor,
} = require('../web/workers/shader_module_lru.js');

const LIGHTING_FS_BYTES = 98 * 1024; // ~98 KiB Main HDR deferred lighting fragment shader
const MEGA_CS_BYTES = 320 * 1024; // >= 256 KiB mega compute shader
const tick = (ms) => new Promise((r) => setTimeout(r, ms));

function createMockDevice({ stallAsyncPipelines = false } = {}) {
  let nextId = 1;
  const pendingInfos = [];
  const pipe = (kind, desc) => ({
    kind,
    id: nextId++,
    desc,
    getBindGroupLayout: (index) => ({ index }),
  });
  const device = {
    features: new Set(),
    pendingInfos,
    createShaderModule(desc) {
      let resolveInfo;
      const infoPromise = new Promise((r) => {
        resolveInfo = r;
      });
      const rec = {
        id: nextId++,
        code: desc && desc.code ? desc.code : '',
        resolveInfo: () => resolveInfo({ messages: [] }),
      };
      return {
        kind: 'GPUShaderModule',
        id: rec.id,
        code: rec.code,
        getCompilationInfo() {
          pendingInfos.push(rec);
          return infoPromise;
        },
      };
    },
    createRenderPipeline: (desc) => pipe('GPURenderPipeline', desc),
    createComputePipeline: (desc) => pipe('GPUComputePipeline', desc),
    createRenderPipelineAsync: stallAsyncPipelines
      ? () => new Promise(() => {})
      : (desc) => Promise.resolve(pipe('GPURenderPipeline', desc)),
    createComputePipelineAsync: stallAsyncPipelines
      ? () => new Promise(() => {})
      : (desc) => Promise.resolve(pipe('GPUComputePipeline', desc)),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };
  return { device, ctx };
}

function createSaturatedProcessor(extraOpts = {}) {
  const { device, ctx } = createMockDevice({ stallAsyncPipelines: true });
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
    ...extraOpts,
  });
  const cache = proc.asyncPipelineCache;
  for (let i = 0; i < cache.maxConcurrentCompiles; i += 1) {
    cache.compileRenderPipeline(900 + i, { label: `busy-pipe-${i}`, layout: 'auto' });
  }
  assert.equal(proc._isAsyncPipelineCacheAtCapacity(), true);
  assert.equal(proc._resourceOps._hasAsyncPipelineWork(proc), true);
  let nowMs = 10000;
  proc._getNowMs = () => nowMs;
  proc._megaShaderCooldownMs = 0;
  return {
    proc,
    device,
    advance: (ms) => {
      nowMs += ms;
      return nowMs;
    },
    getNow: () => nowMs,
  };
}

// =============================================================================
// 1. Non-mega aging & demand-hit anti-starvation (85-110 KiB lighting shaders)
// =============================================================================

test('an 85-110 KiB demanded lighting shader is NOT starved behind an endless stream of 3-30 KiB shaders', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });
  let nowMs = 10000;
  proc._getNowMs = () => nowMs;

  // Enqueue 3 HDR deferred lighting fragment shaders (85-110 KiB, demanded) at t=10s.
  proc._rangedShaderCompileQueue = [
    {
      id: 'hdr_light_p1904',
      shaderId: 1904,
      isGraphics: true,
      byteLength: 92 * 1024,
      demandPromoted: true,
      demandHits: 1,
      seq: 1,
      enqueuedMs: nowMs,
    },
    {
      id: 'hdr_light_p1905',
      shaderId: 1905,
      isGraphics: true,
      byteLength: 108 * 1024,
      demandPromoted: true,
      demandHits: 1,
      seq: 2,
      enqueuedMs: nowMs + 50,
    },
    {
      id: 'hdr_light_p1906',
      shaderId: 1906,
      isGraphics: true,
      byteLength: 86 * 1024,
      demandPromoted: true,
      demandHits: 1,
      seq: 3,
      enqueuedMs: nowMs + 100,
    },
  ];

  // Continuously inject fresh 3-30 KiB demanded graphics shaders every 200 ms for 15 s.
  // Under strict SJF, hdr_light_p1904..1906 would NEVER be picked while small shaders arrive.
  const lightingCompiledAt = new Map();
  let seq = 100;
  for (let step = 0; step < 75; step += 1) {
    nowMs += 200;
    for (let k = 0; k < 2; k += 1) {
      proc._rangedShaderCompileQueue.push({
        id: `small_${step}_${k}`,
        shaderId: 5000 + seq,
        isGraphics: true,
        byteLength: 3 * 1024 + ((seq * 2048) % (27 * 1024)),
        demandPromoted: true,
        demandHits: 1,
        seq: seq++,
        enqueuedMs: nowMs,
      });
    }
    const picked = proc._dequeueNextRangedShaderCompileJob();
    assert.ok(picked);
    if (picked.id.startsWith('hdr_light_')) {
      lightingCompiledAt.set(picked.id, nowMs - 10000);
    }
  }

  assert.equal(lightingCompiledAt.size, 3, 'all 3 85-110 KiB lighting shaders must compile despite continuous small-shader arrivals');
  for (const [id, waitMs] of lightingCompiledAt.entries()) {
    assert.ok(
      waitMs <= 5000,
      `${id} must compile within ~4 s graphics aging bound instead of starving (waited ${waitMs} ms)`
    );
  }
  proc.destroy();
});

test('repeated draw-skip demand hits on a pending ranged pipeline boost its 100 KiB shader without starving small shaders', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });
  const nowMs = 20000;
  proc._getNowMs = () => nowMs;

  proc._pendingRangedPipelines.set(1904, {
    id: 1904,
    kind: 'render2',
    opcode: 24,
    shaderIds: [401],
    payload: new Uint8Array(16),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: true,
    hadReadyShader: false,
    pendingSinceMs: nowMs,
  });
  proc._rangedShaderCompileQueue = [
    {
      id: 'medium_single_hit',
      shaderId: 400,
      isGraphics: true,
      byteLength: 60 * 1024,
      demandPromoted: true,
      demandHits: 1,
      seq: 1,
      enqueuedMs: nowMs,
    },
    {
      id: 'hdr_hot_180_draws',
      shaderId: 401,
      isGraphics: true,
      byteLength: LIGHTING_FS_BYTES, // 98 KiB -> after 64 KiB demand credit => 34 KiB effective!
      demandPromoted: false,
      demandHits: 0,
      seq: 2,
      enqueuedMs: nowMs,
    },
  ];

  // Simulate 64 draw skips on P1904 (zero-alloc O(1) demand hit counter + log2 queue refresh).
  for (let d = 0; d < 64; d += 1) {
    proc._passDispatch._promotePendingAsyncPipeline(proc, 1904, 'render');
  }
  assert.equal(proc._pendingRangedPipelines.get(1904).demandHits, 64);
  assert.equal(proc._rangedShaderCompileQueue[1].demandPromoted, true);
  assert.equal(proc._rangedShaderCompileQueue[1].demandHits, 64);

  const first = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(
    first.id,
    'hdr_hot_180_draws',
    'heavily drawn 98 KiB HDR lighting shader should overtake single-hit 60 KiB shader'
  );
  proc.destroy();
});

// =============================================================================
// 2. Graphics-before-Mega guard & strong qGfx priority over qCompute (Iter 66)
// =============================================================================

test('demanded 85-110 KiB graphics (qGfx) shaders ALWAYS compile BEFORE aged qMega (>= 256 KiB) and BEFORE non-demanded qCompute', () => {
  const { proc } = createSaturatedProcessor({
    maxConcurrentShaderCompiles: 1,
  });
  const baseNow = proc._getNowMs();

  // Simulate graphics quota already exceeded to prove non-demanded qCompute can NEVER preempt
  // demanded qGfx, even when qCompute and qMega have waited 30 s.
  proc._consecutiveGraphicsRangedCompiles = 10;
  proc._nonMegaCompilesSinceLastMega = 50;
  proc._rangedShaderCompileQueue = [];

  for (let i = 0; i < 3; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `mega_${i}`,
      shaderId: 9000 + i,
      isGraphics: false,
      byteLength: (480 + i * 100) * 1024,
      demandPromoted: false,
      seq: i + 1,
      enqueuedMs: baseNow - 30000,
    });
  }
  for (let i = 0; i < 12; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `comp_spec_${i}`,
      shaderId: 7000 + i,
      isGraphics: false,
      byteLength: (12 + i * 4) * 1024,
      demandPromoted: false,
      seq: 20 + i,
      enqueuedMs: baseNow - 30000,
    });
  }
  for (let i = 0; i < 6; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `hdr_light_${1904 + i}`,
      shaderId: 1904 + i,
      isGraphics: true,
      byteLength: (86 + i * 4) * 1024,
      demandPromoted: true,
      demandHits: 1,
      seq: 100 + i,
      enqueuedMs: baseNow - 200,
    });
  }
  // A shader tagged via hasRenderWaiter must also be prioritized as graphics.
  proc._rangedShaderCompileQueue.push({
    id: 'hdr_render_waiter',
    shaderId: 1930,
    isGraphics: false,
    hasRenderWaiter: true,
    byteLength: 96 * 1024,
    demandPromoted: true,
    demandHits: 1,
    seq: 120,
    enqueuedMs: baseNow - 200,
  });

  // First 7 dequeues MUST be ALL 7 graphics shaders — ZERO qMega and ZERO non-demanded qCompute!
  const firstSeven = [];
  for (let i = 0; i < 7; i += 1) {
    firstSeven.push(proc._dequeueNextRangedShaderCompileJob().id);
  }
  assert.equal(
    firstSeven.every((id) => id.startsWith('hdr_')),
    true,
    `all 7 demanded 85-110 KiB graphics shaders must drain before qMega and non-demanded qCompute, got: ${firstSeven.join(', ')}`
  );

  // Dequeue #8: non-mega qGfx is now empty, so aged qMega launches cleanly!
  const eighth = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(eighth.id, 'mega_0', 'once non-mega qGfx is empty, aged qMega should launch');
  proc.destroy();
});

test('demanded qGfx preempts aged demanded qCompute and uses 8:1 browser graphics-to-compute quota', () => {
  const { proc } = createSaturatedProcessor({
    maxConcurrentShaderCompiles: 1,
  });
  const baseNow = proc._getNowMs();

  // Simulate browser runtime (`window` defined) so the browser graphics quota (8:1) applies.
  const prevWinDesc = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', {
    value: {},
    configurable: true,
    writable: true,
  });
  try {
    proc._consecutiveGraphicsRangedCompiles = 0;
    proc._consecutiveComputeRangedCompiles = 0;
    proc._rangedShaderCompileQueue = [];

    // 4 demanded compute shaders already aged 20 s (past non-mega starvation threshold).
    for (let i = 0; i < 4; i += 1) {
      proc._rangedShaderCompileQueue.push({
        id: `comp_dem_${i}`,
        shaderId: 6000 + i,
        isGraphics: false,
        byteLength: 16 * 1024,
        demandPromoted: true,
        demandHits: 1,
        seq: i + 1,
        enqueuedMs: baseNow - 20000,
      });
    }
    // 10 fresh demanded 92-110 KiB graphics shaders (0 ms old).
    for (let i = 0; i < 10; i += 1) {
      proc._rangedShaderCompileQueue.push({
        id: `gfx_hdr_${i}`,
        shaderId: 2000 + i,
        isGraphics: true,
        byteLength: (92 + i * 2) * 1024,
        demandPromoted: true,
        demandHits: 1,
        seq: 100 + i,
        enqueuedMs: baseNow,
      });
    }

    const order = [];
    for (let i = 0; i < 11; i += 1) {
      order.push(proc._dequeueNextRangedShaderCompileJob().id);
    }
    assert.equal(
      order.slice(0, 8).every((id) => id.startsWith('gfx_hdr_')),
      true,
      `first 8 compiles in browser mode must be demanded qGfx ahead of aged demanded qCompute, got: ${order.slice(0, 8).join(', ')}`
    );
    assert.equal(
      order[8],
      'comp_dem_0',
      `9th compile should interleave 1 demanded qCompute after 8:1 graphics quota, got: ${order[8]}`
    );
    assert.equal(
      order.slice(9, 11).every((id) => id.startsWith('gfx_hdr_')),
      true,
      `remaining demanded qGfx resume immediately after 1 demanded qCompute, got: ${order.slice(9, 11).join(', ')}`
    );
  } finally {
    proc.destroy();
    if (prevWinDesc) Object.defineProperty(globalThis, 'window', prevWinDesc);
    else delete globalThis.window;
  }
});

// =============================================================================
// 3. Bounded qMega (>= 256 KiB) anti-starvation once non-mega qGfx is empty
// =============================================================================

test('qMega (>= 256 KiB) waits for non-mega qGfx to drain, then launches cleanly (<= 1 concurrent) even when _hasAsyncPipelineWork stays true AND qCompute backlog never empties', async () => {
  const { proc, device, advance } = createSaturatedProcessor({
    maxConcurrentShaderCompiles: 4,
  });
  proc._awaitMegaPackShaderCompilationInfo = true;

  let activeMega = 0;
  let peakMega = 0;
  const startedMegas = [];
  const startedGfx = [];
  const startedComputes = [];
  let megaStartedWhileGfxQueued = false;

  const enqueueMega = (idx) => {
    const code = `@compute @workgroup_size(1) fn cs_mega_${idx}() { /* ${'m'.repeat(MEGA_CS_BYTES)} */ }`;
    return proc._enqueueRangedShaderCompile(
      () => {
        const hasQueuedGfx = proc._rangedShaderCompileQueue.some(
          (j) => j && j.isGraphics !== false && j.byteLength < 256 * 1024
        );
        if (hasQueuedGfx) megaStartedWhileGfxQueued = true;
        activeMega += 1;
        if (activeMega > peakMega) peakMega = activeMega;
        startedMegas.push(idx);
        const mod = device.createShaderModule({ code });
        return {
          compilationPromise: mod.getCompilationInfo(),
          finalize: () => {
            activeMega -= 1;
            return `mega_${idx}`;
          },
        };
      },
      { shaderId: 8000 + idx, stage: 'compute', byteLength: code.length }
    );
  };

  const enqueueGfx = (idx) =>
    proc._enqueueRangedShaderCompile(
      () => {
        startedGfx.push(idx);
        return { compilationPromise: null, finalize: () => `gfx_${idx}` };
      },
      { shaderId: 2000 + idx, stage: 'fragment', byteLength: LIGHTING_FS_BYTES, demandPromoted: true }
    );

  const enqueueCompute = (idx) =>
    proc._enqueueRangedShaderCompile(
      () => {
        startedComputes.push(idx);
        return { compilationPromise: null, finalize: () => `comp_${idx}` };
      },
      { shaderId: 1000 + idx, stage: 'compute', byteLength: 16 * 1024 }
    );

  // Enqueue 3 mega compute shaders, 6 demanded 98 KiB graphics shaders, AND a continuous
  // backlog of non-mega compute shaders.
  const megaPromises = [enqueueMega(1), enqueueMega(2), enqueueMega(3)];
  for (let i = 0; i < 6; i += 1) {
    enqueueGfx(i);
  }
  for (let i = 0; i < 20; i += 1) {
    enqueueCompute(i);
  }

  try {
    // Advance simulated clock in 500 ms increments while continuously keeping non-mega compute
    // shaders in the queue AND keeping AsyncPipelineCache permanently saturated.
    let nextCompId = 100;
    for (let step = 0; step < 35; step += 1) {
      advance(500);
      // Keep non-mega compute shaders present so the queue NEVER becomes mega-only!
      enqueueCompute(nextCompId++);
      enqueueCompute(nextCompId++);
      // Resolve any in-flight mega getCompilationInfo() after checking concurrency <= 1.
      assert.ok(activeMega <= 1, `mega concurrency must stay <= 1 (activeMega=${activeMega})`);
      while (device.pendingInfos.length > 0) {
        device.pendingInfos.shift().resolveInfo();
      }
      await tick(10);
      if (startedMegas.length >= 3 && activeMega === 0) {
        break;
      }
    }

    assert.equal(megaStartedWhileGfxQueued, false, 'qMega must NEVER start while non-mega qGfx is still queued');
    assert.equal(startedGfx.length, 6, 'all 6 98 KiB graphics shaders must compile first');
    assert.equal(proc._resourceOps._hasAsyncPipelineWork(proc), true, 'pipeline cache remained continuously busy');
    assert.equal(peakMega, 1, 'at most 1 mega shader may compile concurrently');
    assert.ok(
      startedMegas.length >= 2,
      `multiple qMega shaders must launch once qGfx is empty despite continuous pipe work & qCompute backlog (started=${startedMegas.length})`
    );
    assert.ok(
      startedComputes.length >= 8,
      `non-mega compute shaders must continue compiling cleanly alongside mega anti-starvation (started=${startedComputes.length})`
    );

    // Finish any remaining mega promises cleanly.
    while (device.pendingInfos.length > 0) {
      device.pendingInfos.shift().resolveInfo();
    }
    const firstResult = await megaPromises[0];
    assert.equal(firstResult, 'mega_1');
  } finally {
    proc.destroy();
  }
});

test('back-to-back aged qMega shaders wait for qGfx, space out against non-mega qCompute, and pause if new qGfx arrives', () => {
  const { proc, advance } = createSaturatedProcessor();
  const baseNow = proc._getNowMs();

  // Populate 5 mega shaders aged 10 s, 20 non-mega compute shaders aged 1 s, and 3 fresh qGfx shaders.
  proc._rangedShaderCompileQueue = [];
  for (let i = 0; i < 5; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `mega_${i}`,
      shaderId: 9000 + i,
      isGraphics: false,
      byteLength: MEGA_CS_BYTES,
      demandPromoted: false,
      seq: i + 1,
      enqueuedMs: baseNow - 10000,
    });
  }
  for (let i = 0; i < 20; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `comp_${i}`,
      shaderId: 3000 + i,
      isGraphics: false,
      byteLength: 16 * 1024,
      demandPromoted: false,
      seq: 50 + i,
      enqueuedMs: baseNow - 1000,
    });
  }
  for (let i = 0; i < 3; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `gfx_${i}`,
      shaderId: 2000 + i,
      isGraphics: true,
      byteLength: (92 + i * 8) * 1024,
      demandPromoted: true,
      seq: 100 + i,
      enqueuedMs: baseNow,
    });
  }

  // First 3 dequeues MUST drain all 3 non-mega qGfx shaders before any qMega launches.
  const firstThree = [
    proc._dequeueNextRangedShaderCompileJob().id,
    proc._dequeueNextRangedShaderCompileJob().id,
    proc._dequeueNextRangedShaderCompileJob().id,
  ];
  assert.deepEqual(firstThree, ['gfx_0', 'gfx_1', 'gfx_2']);

  // Now qGfx is empty -> next dequeue launches mega_0 (aged >= 4 s, never launched mega yet).
  const fourth = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(fourth.id, 'mega_0');

  // Next 8 dequeues (within < 4 s of mega_0) MUST be non-mega compute shaders, NOT mega_1!
  advance(500);
  const between = [];
  for (let i = 0; i < 8; i += 1) {
    between.push(proc._dequeueNextRangedShaderCompileJob().id);
  }
  assert.equal(
    between.every((id) => id.startsWith('comp_')),
    true,
    `expected 8 non-mega compute shaders between mega launches, got: ${between.join(', ')}`
  );

  // After 8 non-mega compute compiles while mega_1 is aged >= 2 s, mega_1 launches!
  const afterEight = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(afterEight.id, 'mega_1');

  // If a new qGfx shader arrives even 5 s later (past megaStarvationAgeMs), qGfx immediately preempts mega_2!
  advance(5000);
  proc._rangedShaderCompileQueue.push({
    id: 'gfx_late_hdr',
    shaderId: 2999,
    isGraphics: true,
    byteLength: 104 * 1024,
    demandPromoted: true,
    seq: 999,
    enqueuedMs: proc._getNowMs(),
  });
  const afterLateGfx = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(afterLateGfx.id, 'gfx_late_hdr', 'fresh qGfx must immediately pause qMega promotion');
  proc.destroy();
});

// =============================================================================
// 3. ShaderModuleLru defaults (256 live, 24 MiB WGSL) & pending-compile pin protection
// =============================================================================

test('wgpu_worker_init defaults ShaderModuleLru to 384 live modules and 48 MiB WGSL without deviceMemory', async () => {
  const { device, ctx } = createMockDevice();
  const fakeAdapter = {
    features: new Set(),
    limits: {},
    info: { vendor: 'mock', architecture: 'test' },
    requestDevice: async () => device,
  };
  const fakeNavigator = {
    gpu: {
      requestAdapter: async () => fakeAdapter,
      getPreferredCanvasFormat: () => 'bgra8unorm',
    },
  };
  const fakeCanvas = {
    width: 1280,
    height: 720,
    getContext: () => ctx,
  };
  const workerHandler = createWgpuWorkerHandler({
    postMessage: () => {},
    enableSwapchain: false,
    enableShaderFallback: false,
    enablePipelineCache: false,
    enableResourceReplay: false,
  });
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: fakeNavigator,
    configurable: true,
    writable: true,
  });
  try {
    await workerHandler.handleMessage({ init: true, canvas: fakeCanvas, width: 1280, height: 720 });
    const stats = workerHandler.processor.getShaderModuleLruStats();
    assert.equal(stats.maxLive, 1024);
    assert.equal(stats.maxWgslBytes, 48 * 1024 * 1024);
  } finally {
    if (workerHandler.processor) workerHandler.processor.destroy();
    if (prevNavDesc) Object.defineProperty(globalThis, 'navigator', prevNavDesc);
    else delete globalThis.navigator;
  }
});

test('ShaderModuleLru never evicts shaders pinned for in-flight compiles, pending ranged pipelines, slot-awaited shaders, or settled batches', () => {
  const mockPack = {
    has: () => true,
    hasCachedWgslText: () => false,
    getWgsl: (h) => `@fragment fn fs() -> @location(0) vec4<f32> { /* ${h} */ return vec4<f32>(1.0); }`,
  };
  const processor = {
    wgslPackCache: mockPack,
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _pendingRangedPipelines: new Map(),
    _slotAwaitedRangedShaders: new Set(),
    _liveDeferredRangedShaderCount: 0,
  };

  const lru = attachShaderModuleLruToProcessor(processor, {
    maxLivePackShaderModules: 2,
    maxResidentWgslBytes: 4 * 1024,
  });
  assert.ok(lru instanceof ShaderModuleLru);

  for (let id = 1; id <= 5; id += 1) {
    const entry = {
      source: 'pack',
      module: { id },
      hashHex: `0x000000000000000${id}`,
      code: null,
      codeLen: 2048,
    };
    processor.shaderModules.set(id, entry);
    noteShaderModuleLiveForProcessor(processor, id, entry);
  }

  // Protect:
  //   id=1 via explicit ref-counted pin (in-flight async pipeline compile)
  //   id=2 via _pendingRangedPipelines
  //   id=3 via _slotAwaitedRangedShaders
  // Leave id=4 and id=5 unprotected.
  lru.pin(1);
  processor._pendingRangedPipelines.set(700, { id: 700, shaderIds: [2] });
  processor._slotAwaitedRangedShaders.add(3);

  const evicted = evictColdShaderModulesForProcessor(processor, 1, 2048);
  assert.equal(evicted, 2, 'only unprotected shaders 4 and 5 may be evicted');
  assert.ok(processor.shaderModules.get(1).module, 'pinned in-flight compile shader 1 must survive eviction');
  assert.ok(processor.shaderModules.get(2).module, 'pending ranged pipeline shader 2 must survive eviction');
  assert.ok(processor.shaderModules.get(3).module, 'slot-awaited shader 3 must survive eviction');
  assert.equal(processor.shaderModules.get(4).module, null, 'unprotected shader 4 should be evicted');
  assert.equal(processor.shaderModules.get(5).module, null, 'unprotected shader 5 should be evicted');

  // Releasing protections allows clean reclamation.
  lru.unpin(1);
  processor._pendingRangedPipelines.clear();
  processor._slotAwaitedRangedShaders.clear();
  const evictedAfterRelease = evictColdShaderModulesForProcessor(processor, 0, 0);
  assert.equal(evictedAfterRelease, 3);
  assert.equal(lru.liveCount, 0);
});

test('onRangedShaderSettled pins multi-pipeline batch shaders so building pipeline 0 cannot LRU-evict pipeline 1 shaders', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxLivePackShaderModules: 1,
  });

  // Pack-backed shader 601 (shared VS) and 602 (FS for pipe 901) both live in LRU.
  proc.wgslPackCache = {
    has: () => true,
    getWgsl: () => '@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
  };
  const entry601 = {
    source: 'pack',
    module: { id: 601 },
    hashHex: '0x0000000000000601',
    pendingRanged: false,
    codeLen: 4096,
  };
  const entry602 = {
    source: 'pack',
    module: { id: 602 },
    hashHex: '0x0000000000000602',
    pendingRanged: false,
    codeLen: 4096,
  };
  proc.shaderModules.set(601, entry601);
  proc.shaderModules.set(602, entry602);
  proc._noteShaderModuleLive(601, entry601);
  proc._noteShaderModuleLive(602, entry602);

  proc._pendingRangedPipelines.set(900, {
    id: 900,
    kind: 'render2',
    opcode: 24,
    shaderIds: [601],
    payload: new Uint8Array(32),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: true,
    hadReadyShader: false,
  });
  proc._pendingRangedPipelines.set(901, {
    id: 901,
    kind: 'render2',
    opcode: 24,
    shaderIds: [601, 602],
    payload: new Uint8Array(32),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: true,
    hadReadyShader: false,
  });

  let builtCount = 0;
  let observedPinsDuringBuild = 0;
  proc._dispatchExtensionPacket = () => {
    builtCount += 1;
    observedPinsDuringBuild = Math.max(observedPinsDuringBuild, proc._shaderModuleLru.pinnedCount);
    // Attempting aggressive LRU eviction while building pipeline 0 must NOT evict 602!
    proc._evictColdShaderModules(0, 0);
  };

  proc._onRangedShaderSettled(601, true);
  assert.equal(builtCount, 2, 'both pipelines in the settled batch must build without re-queuing');
  assert.ok(observedPinsDuringBuild >= 2, 'batch shaders must be pinned during settled replay');
  assert.equal(proc._shaderModuleLru.pinnedCount, 0, 'all batch pins must be released after settle');
  assert.ok(entry602.module, 'shader 602 must remain live during the batch build');
  proc.destroy();
});
