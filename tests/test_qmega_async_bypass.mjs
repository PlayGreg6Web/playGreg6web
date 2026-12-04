// Regression tests for Iter 67 mega-compute (>= 256 KiB) scheduler bypass fixes:
//   1. AsyncPipelineCache refuses to launch a >= 256 KiB mega-compute job when
//      hasPendingGraphicsWork() is true even if AsyncPipelineCache's own non-mega queue is
//      momentarily empty (both normal and lazyHold/DEMAND paths), while keeping non-mega
//      and graphics jobs compiling freely, and launches mega-compute immediately (<= 1
//      concurrent) once hasPendingGraphicsWork() becomes false.
//   2. _slotAwaitedRangedShaders on a >= 256 KiB mega-compute shader NEVER preempts waiting
//      non-mega qGfx graphics shaders in _selectNextRangedShaderIndex, while graphics and
//      non-mega _slotAwaitedRangedShaders entries keep their fast boost.
//   3. wgpu_worker_init wires hasPendingGraphicsWork cleanly (zero-alloc) to
//      _rangedShaderCompileQueue and _pendingRangedPipelines (render / render2).

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  AsyncPipelineCache,
  DEFAULT_MEGA_COMPUTE_WGSL_BYTES,
  PIPELINE_STATUS,
} = require('../web/workers/async_pipeline_cache.js');
const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
} = require('../web/workers/wgpu_worker.js');

const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));

function makeTaggedModule(hash, bytes) {
  const mod = { kind: 'GPUShaderModule', hash };
  Object.defineProperty(mod, '__pg6Shader', { value: { hash, bytes }, configurable: true });
  return mod;
}

function makeComputeDesc(label, bytes) {
  return {
    label,
    layout: 'auto',
    compute: { module: makeTaggedModule(label, bytes), entryPoint: 'cs_main' },
  };
}

function makeRenderDesc(label, vsBytes, fsBytes) {
  return {
    label,
    layout: 'auto',
    vertex: { module: makeTaggedModule(`${label}_vs`, vsBytes), entryPoint: 'vs_main' },
    fragment: { module: makeTaggedModule(`${label}_fs`, fsBytes), entryPoint: 'fs_main' },
  };
}

function createManualDevice() {
  const calls = [];
  let inFlight = 0;
  let peakInFlight = 0;
  let nextId = 1;
  const makeAsync = (kind) => (descriptor) => {
    inFlight += 1;
    if (inFlight > peakInFlight) peakInFlight = inFlight;
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
      resolve = (val) => {
        inFlight -= 1;
        res(val || { kind, id: nextId++, label: descriptor.label, getBindGroupLayout: () => ({}) });
      };
      reject = (err) => {
        inFlight -= 1;
        rej(err);
      };
    });
    const entry = { kind, descriptor, resolve, reject };
    calls.push(entry);
    return promise;
  };
  return {
    features: new Set(),
    calls,
    get inFlight() { return inFlight; },
    get peakInFlight() { return peakInFlight; },
    createShaderModule: (desc) => ({ kind: 'GPUShaderModule', id: nextId++, code: desc.code }),
    createRenderPipeline: (desc) => ({ kind: 'GPURenderPipeline', id: nextId++, desc, getBindGroupLayout: () => ({}) }),
    createComputePipeline: (desc) => ({ kind: 'GPUComputePipeline', id: nextId++, desc, getBindGroupLayout: () => ({}) }),
    createRenderPipelineAsync: makeAsync('render'),
    createComputePipelineAsync: makeAsync('compute'),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
}

// =============================================================================
// 1. AsyncPipelineCache: defer >= 256 KiB mega-compute while graphics work is pending
// =============================================================================

test('AsyncPipelineCache refuses >= 256 KiB mega-compute when hasPendingGraphicsWork() is true, compiles non-mega & graphics freely, and resumes once false', async () => {
  assert.equal(DEFAULT_MEGA_COMPUTE_WGSL_BYTES, 256 * 1024);

  const dev = createManualDevice();
  let pendingGfx = true;
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 3,
    deferStartRetryMs: 10,
    hasPendingGraphicsWork: () => pendingGfx,
  });
  assert.equal(cache.megaComputeWgslBytes, 256 * 1024);

  try {
    // Enqueue two huge mega-compute PSOs like Iter 67 (id=1949 786 KiB, id=1943 513 KiB) plus
    // a boundary 256 KiB compute PSO as DEMAND/CRITICAL while AsyncPipelineCache's own non-mega
    // queue is completely empty!
    const p1949 = cache.compileComputePipeline(1949, makeComputeDesc('cs_1949', 786 * 1024), {
      demand: true,
      drawn: true,
    });
    const p1943 = cache.compileComputePipeline(1943, makeComputeDesc('cs_1943', 513 * 1024), {
      demand: true,
      drawn: true,
    });
    const p256k = cache.compileComputePipeline(2000, makeComputeDesc('cs_256k', 256 * 1024), {
      priority: 'critical',
    });

    assert.equal(dev.calls.length, 0, 'mega-compute jobs MUST NOT launch while hasPendingGraphicsWork() is true');
    assert.equal(cache.isAtCapacity(), false, 'deferring mega-compute must not report cache at capacity');

    // Non-mega graphics (165 KiB HDR lighting) and non-mega compute (64 KiB) MUST compile immediately
    // with zero delay even while the mega-compute defer timer is armed!
    const pHdrGfx = cache.compileRenderPipeline(1904, makeRenderDesc('hdr_1904', 20 * 1024, 145 * 1024), {
      drawn: true,
    });
    const pSmallCs = cache.compileComputePipeline(2001, makeComputeDesc('cs_small', 64 * 1024));
    assert.deepEqual(
      dev.calls.map((c) => c.descriptor.label),
      ['hdr_1904', 'cs_small'],
      'graphics and non-mega compute must launch immediately ahead of deferred mega-compute'
    );

    // Finish both non-mega compiles -> queue now has ONLY mega-compute jobs, still deferred!
    dev.calls[0].resolve();
    dev.calls[1].resolve();
    await tick(25);
    assert.equal(dev.calls.length, 2, 'mega-compute must stay deferred across retry ticks while graphics work remains pending');

    // Now graphics work drains -> notifyExternalReady() wakes mega-compute immediately, strictly <= 1 concurrent!
    pendingGfx = false;
    cache.notifyExternalReady();
    assert.equal(dev.calls.length, 3, 'first mega-compute launches immediately once hasPendingGraphicsWork() is false');
    assert.equal(dev.calls[2].descriptor.label, 'cs_1949');
    assert.equal(dev.inFlight, 1, 'strictly <= 1 concurrent mega-compute');

    // If new graphics work arrives while cs_1949 is in flight, cs_1943 MUST pause again after cs_1949 finishes!
    pendingGfx = true;
    dev.calls[2].resolve();
    await tick(25);
    assert.equal(dev.calls.length, 3, 'second mega-compute must defer again when new graphics work is pending');

    // Graphics work finishes -> automatic timer retry launches cs_1943 without even calling notifyExternalReady!
    pendingGfx = false;
    await tick(35);
    assert.equal(dev.calls.length, 4, 'timer retry wakes cs_1943 automatically once graphics work clears');
    assert.equal(dev.calls[3].descriptor.label, 'cs_1943');
    assert.equal(dev.inFlight, 1);

    dev.calls[3].resolve();
    await tick();
    assert.equal(dev.calls.length, 5);
    assert.equal(dev.calls[4].descriptor.label, 'cs_256k');
    assert.equal(dev.inFlight, 1);

    dev.calls[4].resolve();
    const results = await Promise.all([p1949, p1943, p256k, pHdrGfx, pSmallCs]);
    await cache.whenIdle();
    assert.ok(results.every((r) => r.status === PIPELINE_STATUS.READY));
  } finally {
    cache.destroy();
  }
});

test('AsyncPipelineCache refuses >= 256 KiB mega-compute under lazyHold / _pickBestDemandJob while letting graphics compile', async () => {
  const dev = createManualDevice();
  let pendingGfx = true;
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 2,
    maxSpeculativeConcurrent: 1,
    lazyPsoPolicy: {
      enabled: false,
      observe() {},
      holdSpeculative: () => true,
    },
    hasPendingGraphicsWork: () => pendingGfx,
  });

  try {
    const pMega = cache.compileComputePipeline(1949, makeComputeDesc('cs_1949_lazy', 786 * 1024), {
      drawn: true,
    });
    assert.equal(dev.calls.length, 0, 'lazyHold/_pickBestDemandJob must defer DEMAND mega-compute while graphics pending');

    // A DEMAND render pipeline (even a large 300 KiB ubershader render) still launches cleanly!
    const pGfx = cache.compileRenderPipeline(1910, makeRenderDesc('gfx_1910', 100 * 1024, 200 * 1024), {
      drawn: true,
    });
    assert.equal(dev.calls.length, 1);
    assert.equal(dev.calls[0].descriptor.label, 'gfx_1910');

    dev.calls[0].resolve();
    await tick();
    assert.equal(dev.calls.length, 1, 'cs_1949_lazy stays deferred after gfx_1910 finishes while pendingGfx=true');

    pendingGfx = false;
    cache.notifyExternalReady();
    assert.equal(dev.calls.length, 2);
    assert.equal(dev.calls[1].descriptor.label, 'cs_1949_lazy');

    dev.calls[1].resolve();
    const [rMega, rGfx] = await Promise.all([pMega, pGfx]);
    assert.equal(rMega.status, PIPELINE_STATUS.READY);
    assert.equal(rGfx.status, PIPELINE_STATUS.READY);
  } finally {
    cache.destroy();
  }
});

// =============================================================================
// 2. _selectNextRangedShaderIndex: _slotAwaitedRangedShaders never lets mega-compute preempt qGfx
// =============================================================================

test('_slotAwaitedRangedShaders on a >= 256 KiB mega-compute shader NEVER preempts waiting non-mega qGfx shaders', async () => {
  const dev = createManualDevice();
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const proc = new WgpuCommandProcessor(dev, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });

  try {
    const nowMs = 50000;
    proc._getNowMs = () => nowMs;
    proc._rangedShaderCompileQueue = [
      {
        id: 'mega_cs_1949',
        shaderId: 1949,
        stage: 'compute',
        isGraphics: false,
        hasRenderWaiter: false,
        byteLength: 786 * 1024,
        demandPromoted: true,
        demandHits: 10,
        slotAwaited: true,
        seq: 1,
        enqueuedMs: nowMs - 30000,
      },
      {
        id: 'gfx_hdr_1904',
        shaderId: 1904,
        stage: 'fragment',
        isGraphics: true,
        hasRenderWaiter: true,
        byteLength: 108 * 1024,
        demandPromoted: true,
        demandHits: 1,
        slotAwaited: false,
        seq: 10,
        enqueuedMs: nowMs,
      },
      {
        id: 'gfx_hdr_1905',
        shaderId: 1905,
        stage: 'vertex',
        isGraphics: true,
        hasRenderWaiter: false,
        byteLength: 42 * 1024,
        demandPromoted: false,
        demandHits: 0,
        slotAwaited: false,
        seq: 11,
        enqueuedMs: nowMs,
      },
    ];
    proc._slotAwaitedRangedShaders = new Set([1949]);

    // First two dequeues MUST be both non-mega qGfx shaders — mega-compute 1949 MUST NOT jump ahead!
    const first = proc._dequeueNextRangedShaderCompileJob();
    const second = proc._dequeueNextRangedShaderCompileJob();
    assert.deepEqual(
      [first.id, second.id],
      ['gfx_hdr_1904', 'gfx_hdr_1905'],
      'all waiting non-mega qGfx shaders must drain ahead of slot-awaited 786 KiB mega-compute'
    );
    assert.equal(proc._slotAwaitedRangedShaders.has(1949), true, 'slotAwaited mark stays preserved until 1949 is actually picked');

    // Once non-mega qGfx is empty, mega-compute 1949 launches cleanly!
    const third = proc._dequeueNextRangedShaderCompileJob();
    assert.equal(third.id, 'mega_cs_1949');
    assert.equal(proc._slotAwaitedRangedShaders.has(1949), false);

    // Also verify the live markRangedShaderAwaitedBySlot() path end-to-end through the pump:
    const order = [];
    const makeJob = (id) => () => {
      order.push(id);
      return { finalize: () => id };
    };
    proc._rangedShaderCompileYielding = true;
    const pMega = proc._enqueueRangedShaderCompile(makeJob('mega_1949'), {
      shaderId: 1949,
      stage: 'compute',
      byteLength: 786 * 1024,
    });
    const pGfx1 = proc._enqueueRangedShaderCompile(makeJob('gfx_1'), {
      shaderId: 1904,
      stage: 'fragment',
      byteLength: 108 * 1024,
      demandPromoted: true,
    });
    const pGfx2 = proc._enqueueRangedShaderCompile(makeJob('gfx_2'), {
      shaderId: 1905,
      stage: 'vertex',
      byteLength: 42 * 1024,
    });
    proc._resourceOps.markRangedShaderAwaitedBySlot(proc, 1949);
    proc._rangedShaderCompileYielding = false;
    proc._megaShaderCooldownMs = 0;
    proc._pumpRangedShaderCompileQueue();
    await Promise.all([pMega, pGfx1, pGfx2]);
    assert.deepEqual(
      order,
      ['gfx_1', 'gfx_2', 'mega_1949'],
      'end-to-end pump with markRangedShaderAwaitedBySlot(1949) must drain qGfx before 786 KiB mega-compute'
    );
  } finally {
    proc.destroy();
  }
});

test('_slotAwaitedRangedShaders keeps its fast boost for graphics shaders and non-mega compute shaders', () => {
  const dev = createManualDevice();
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const proc = new WgpuCommandProcessor(dev, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });

  try {
    const nowMs = 50000;
    proc._getNowMs = () => nowMs;
    proc._slotAwaitedRangedShaders = new Set([1949, 200]);

    // Case A: slot-awaited non-mega compute (48 KiB) + slot-awaited mega-compute (786 KiB) + qGfx
    proc._rangedShaderCompileQueue = [
      {
        id: 'gfx_small',
        shaderId: 100,
        isGraphics: true,
        hasRenderWaiter: true,
        byteLength: 4 * 1024,
        demandPromoted: true,
        slotAwaited: false,
        seq: 1,
        enqueuedMs: nowMs,
      },
      {
        id: 'mega_cs_1949',
        shaderId: 1949,
        isGraphics: false,
        hasRenderWaiter: false,
        byteLength: 786 * 1024,
        demandPromoted: true,
        slotAwaited: true,
        seq: 2,
        enqueuedMs: nowMs,
      },
      {
        id: 'small_cs_awaited',
        shaderId: 200,
        isGraphics: false,
        hasRenderWaiter: false,
        byteLength: 48 * 1024,
        demandPromoted: false,
        slotAwaited: true,
        seq: 3,
        enqueuedMs: nowMs,
      },
    ];

    // Non-mega compute slotAwaited keeps its fast boost ahead of gfx_small, while mega_cs_1949 does NOT!
    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'small_cs_awaited');
    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'gfx_small');
    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'mega_cs_1949');

    // Case B: slot-awaited graphics shader (even >= 256 KiB mega graphics or hasRenderWaiter) keeps fast boost!
    proc._rangedShaderCompileQueue = [
      {
        id: 'gfx_small_2',
        shaderId: 101,
        isGraphics: true,
        hasRenderWaiter: true,
        byteLength: 4 * 1024,
        demandPromoted: true,
        slotAwaited: false,
        seq: 10,
        enqueuedMs: nowMs,
      },
      {
        id: 'gfx_awaited_fs',
        shaderId: 300,
        isGraphics: true,
        hasRenderWaiter: true,
        byteLength: 140 * 1024,
        demandPromoted: false,
        slotAwaited: true,
        seq: 11,
        enqueuedMs: nowMs,
      },
      {
        id: 'render_waiter_mega',
        shaderId: 301,
        isGraphics: false,
        hasRenderWaiter: true,
        byteLength: 300 * 1024,
        demandPromoted: false,
        slotAwaited: true,
        seq: 12,
        enqueuedMs: nowMs,
      },
    ];
    proc._slotAwaitedRangedShaders.add(300);
    proc._slotAwaitedRangedShaders.add(301);

    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'gfx_awaited_fs');
    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'render_waiter_mega');
    assert.equal(proc._dequeueNextRangedShaderCompileJob().id, 'gfx_small_2');
  } finally {
    proc.destroy();
  }
});

// =============================================================================
// 3. wgpu_worker_init wiring: zero-alloc hasPendingGraphicsWork -> _rangedShaderCompileQueue & _pendingRangedPipelines
// =============================================================================

test('wgpu_worker_init wires hasPendingGraphicsWork to _rangedShaderCompileQueue and _pendingRangedPipelines', async () => {
  const dev = createManualDevice();
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const fakeAdapter = {
    features: new Set(),
    limits: {},
    info: { vendor: 'mock', architecture: 'test' },
    requestDevice: async () => dev,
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
    const proc = workerHandler.processor;
    const cache = proc.asyncPipelineCache;
    assert.ok(cache, 'processor must have an AsyncPipelineCache');
    assert.equal(typeof cache._hasPendingGraphicsWork, 'function', 'wgpu_worker_init must wire hasPendingGraphicsWork');
    assert.equal(cache._hasPendingGraphicsWork(), false, 'idle processor has no pending graphics work');

    // A) Waiting non-mega qGfx shader in _rangedShaderCompileQueue -> returns true & blocks mega-compute!
    proc._rangedShaderCompileQueue.push({
      shaderId: 1904,
      isGraphics: true,
      hasRenderWaiter: true,
      byteLength: 112 * 1024,
      seq: 1,
    });
    assert.equal(cache._hasPendingGraphicsWork(), true);

    const pMega1949 = cache.compileComputePipeline(1949, makeComputeDesc('cs_1949_wired', 786 * 1024), {
      drawn: true,
    });
    assert.equal(dev.calls.length, 0, 'wired hasPendingGraphicsWork must defer 786 KiB compute while qGfx waits');

    // Clearing qGfx but having a pending render2 pipeline in _pendingRangedPipelines -> STILL returns true!
    proc._rangedShaderCompileQueue.length = 0;
    proc._pendingRangedPipelines.set(500, { id: 500, kind: 'render2', shaderIds: [1904] });
    assert.equal(cache._hasPendingGraphicsWork(), true);
    cache.notifyExternalReady();
    assert.equal(dev.calls.length, 0, 'pending render2 in _pendingRangedPipelines must keep mega-compute deferred');

    // Replacing render2 with compute2 + mega-compute shader in _rangedShaderCompileQueue -> returns false!
    proc._pendingRangedPipelines.clear();
    proc._pendingRangedPipelines.set(501, { id: 501, kind: 'compute2', shaderIds: [1943] });
    proc._rangedShaderCompileQueue.push({
      shaderId: 1943,
      isGraphics: false,
      hasRenderWaiter: false,
      byteLength: 513 * 1024,
      seq: 2,
    });
    assert.equal(cache._hasPendingGraphicsWork(), false, 'compute-only pending work must NOT block mega-compute');

    cache.notifyExternalReady();
    assert.equal(dev.calls.length, 1, 'mega-compute launches immediately once graphics queues are empty');
    assert.equal(dev.calls[0].descriptor.label, 'cs_1949_wired');

    dev.calls[0].resolve();
    const res = await pMega1949;
    assert.equal(res.status, PIPELINE_STATUS.READY);
  } finally {
    if (workerHandler.processor) workerHandler.processor.destroy();
    if (prevNavDesc) Object.defineProperty(globalThis, 'navigator', prevNavDesc);
    else delete globalThis.navigator;
  }
});
