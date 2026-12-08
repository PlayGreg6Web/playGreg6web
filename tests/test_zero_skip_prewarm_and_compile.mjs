// PR Z1 (#2419): Zero-skip synchronous warm-list handoff (P0), warm-list coverage &
// LazyPso isDemandBusy (P1), and in-world DEMAND compile throughput fixes (P2).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));

const {
  DEFAULTS: WARM_DEFAULTS,
  PipelineWarmList,
  encodeWarmList,
  decodeWarmList,
} = require('../web/workers/pipeline_warm_list.js');
const warmHandoff = require('../web/workers/pipeline_warm_handoff.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { LazyPsoPolicy } = require('../web/workers/lazy_pso_compile.js');
const {
  AsyncPipelineCache,
  DEFAULT_MAX_CACHED_PIPELINES,
  PIPELINE_PRIORITY_LANE,
  PIPELINE_STATUS,
} = require('../web/workers/async_pipeline_cache.js');
const gateMod = require('../web/workers/compile_concurrency_gate.js');

const tick = () => new Promise((r) => setImmediate(r));

const VS_CODE = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const FS_CODE = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }';
const CS_CODE = '@compute @workgroup_size(1) fn cs_main() {}';

function makeClock() {
  let now = 0;
  const timers = [];
  return {
    now: () => now,
    setTimeout(fn, ms) {
      const t = { at: now + ms, fn };
      timers.push(t);
      return t;
    },
    clearTimeout(t) {
      const i = timers.indexOf(t);
      if (i >= 0) timers.splice(i, 1);
    },
    async advance(ms) {
      const end = now + ms;
      for (;;) {
        await tick();
        timers.sort((a, b) => a.at - b.at);
        if (timers.length === 0 || timers[0].at > end) break;
        const t = timers.shift();
        now = Math.max(now, t.at);
        t.fn();
      }
      now = end;
      await tick();
    },
  };
}

function makeMockGpuDevice(tag = 'dev') {
  let nextId = 1;
  const pending = [];
  const calls = {
    shaderModules: 0,
    renderSync: 0,
    renderAsync: 0,
    computeSync: 0,
    computeAsync: 0,
  };
  const proto = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxColorAttachments: 8,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createShaderModule(desc) {
      calls.shaderModules += 1;
      return {
        tag,
        id: nextId++,
        kind: 'module',
        code: desc.code,
        getCompilationInfo: () => Promise.resolve({ messages: [] }),
      };
    },
    createBindGroupLayout(desc) {
      return { tag, id: nextId++, kind: 'bgl', entries: desc.entries || [] };
    },
    createPipelineLayout(desc) {
      return { tag, id: nextId++, kind: 'layout', bindGroupLayouts: desc.bindGroupLayouts || [] };
    },
    createBindGroup(desc) {
      return { tag, id: nextId++, kind: 'bg', layout: desc.layout, entries: desc.entries || [] };
    },
    createRenderPipeline(desc) {
      calls.renderSync += 1;
      return {
        tag,
        id: nextId++,
        kind: 'render',
        desc,
        getBindGroupLayout: (g) => ({ tag, owner: 'render', group: g, layout: desc.layout }),
      };
    },
    createComputePipeline(desc) {
      calls.computeSync += 1;
      return {
        tag,
        id: nextId++,
        kind: 'compute',
        desc,
        getBindGroupLayout: (g) => ({ tag, owner: 'compute', group: g, layout: desc.layout }),
      };
    },
    createRenderPipelineAsync(desc) {
      calls.renderAsync += 1;
      return new Promise((resolve) =>
        pending.push(() =>
          resolve({
            tag,
            id: nextId++,
            kind: 'render',
            desc,
            getBindGroupLayout: (g) => ({ tag, owner: 'render', group: g, layout: desc.layout }),
          })
        )
      );
    },
    createComputePipelineAsync(desc) {
      calls.computeAsync += 1;
      return new Promise((resolve) =>
        pending.push(() =>
          resolve({
            tag,
            id: nextId++,
            kind: 'compute',
            desc,
            getBindGroupLayout: (g) => ({ tag, owner: 'compute', group: g, layout: desc.layout }),
          })
        )
      );
    },
    createBuffer(desc) {
      return { tag, id: nextId++, size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return { tag, id: nextId++, desc, createView: () => ({ tag, id: nextId++ }), destroy() {} };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
        },
        beginComputePass() {
          return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
        },
        finish() {
          return { tag };
        },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  const device = Object.create(proto);
  return {
    device,
    calls,
    pending,
    releaseAll() {
      while (pending.length > 0) pending.shift()();
    },
  };
}

function makeRenderPipeline2Payload({ id, vsId, fsId = 0, layoutId = 0, colorFormat = 1 /* rgba8unorm */ }) {
  const buf = new ArrayBuffer(pipelineCodec.CREATE_RENDER_PIPELINE2_MIN_BYTES);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, layoutId, true);
  const keyBase = pipelineCodec.KEY_OFFSET;
  dv.setUint8(keyBase + 0, 1); // colorTargetCount = 1
  dv.setUint8(keyBase + 1, 0); // topology = triangle-list
  dv.setUint8(keyBase + 5, 1); // sampleCount = 1
  dv.setUint8(keyBase + 16, colorFormat); // target[0].format
  dv.setUint8(keyBase + 17, 0); // blend disabled
  dv.setUint8(keyBase + 18, 0xf); // writeMask = ALL
  return new DataView(buf);
}

function makeComputePipeline2Payload({ id, csId, layoutId = 0 }) {
  const buf = new ArrayBuffer(pipelineCodec.CREATE_COMPUTE_PIPELINE2_MIN_BYTES);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return new DataView(buf);
}

function makeTestProcessorAndHandler(gpu, { lazyPso = false } = {}) {
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 64, height: 64, format: 'bgra8unorm', createView: () => ({}) }),
  };
  const proc = new WgpuCommandProcessor(gpu.device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  const cacheOpts = {
    device: gpu.device,
    maxConcurrentCompiles: 3,
    maxSpeculativeConcurrent: 1,
  };
  if (lazyPso) {
    cacheOpts.lazyPsoPolicy = new LazyPsoPolicy({ enabled: true, logger: null });
  }
  proc.asyncPipelineCache = new AsyncPipelineCache(cacheOpts);
  const handler = installRenderStatePackets(proc);
  return { proc, handler };
}

// =============================================================================
// P0: Synchronous Zero-Skip Handoff from PipelineWarmList._built
// =============================================================================

test('P0: prewarmed explicit and layout:auto render/compute pipelines hand off synchronously in 0ms with duplicate PSO reuse and device isolation', async () => {
  // Run 1: record explicit-layout + layout:'auto' render and compute pipelines into PG6W.
  const gpu1 = makeMockGpuDevice('run1');
  const warm1 = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
  warm1.instrumentDevice(gpu1.device);
  const { proc: proc1, handler: handler1 } = makeTestProcessorAndHandler(gpu1);

  const bgl1 = gpu1.device.createBindGroupLayout({ entries: [] });
  const pl1 = gpu1.device.createPipelineLayout({ bindGroupLayouts: [bgl1] });
  handler1.pipelineLayouts.set(7, pl1);
  handler1.pipelineLayoutMeta.set(7, { bglIds: [], bglEntriesByGroup: [[]], isSingleGroup0: true });

  const vs1 = gpu1.device.createShaderModule({ code: VS_CODE });
  const fs1 = gpu1.device.createShaderModule({ code: FS_CODE });
  const cs1 = gpu1.device.createShaderModule({ code: CS_CODE });
  proc1.shaderModules.set(1, { module: vs1, stage: 0, code: VS_CODE, entryPoint: 'vs_main', source: 'pack' });
  proc1.shaderModules.set(2, { module: fs1, stage: 1, code: FS_CODE, entryPoint: 'fs_main', source: 'pack' });
  proc1.shaderModules.set(3, { module: cs1, stage: 2, code: CS_CODE, entryPoint: 'cs_main', source: 'pack' });

  // Create 4 pipelines: explicit render, auto render, explicit compute, auto compute.
  assert.equal(handler1._createRenderPipeline(makeRenderPipeline2Payload({ id: 10, vsId: 1, fsId: 2, layoutId: 7 }), 0), true);
  assert.equal(handler1._createRenderPipeline(makeRenderPipeline2Payload({ id: 11, vsId: 1, fsId: 2, layoutId: 0 }), 0), true);
  assert.equal(handler1._createComputePipeline(makeComputePipeline2Payload({ id: 20, csId: 3, layoutId: 7 }), 0), true);
  assert.equal(handler1._createComputePipeline(makeComputePipeline2Payload({ id: 21, csId: 3, layoutId: 0 }), 0), true);
  for (let i = 0; i < 10 && (gpu1.pending.length > 0 || proc1.asyncPipelineCache._queue.length > 0); i += 1) {
    gpu1.releaseAll();
    await tick();
  }
  await proc1.asyncPipelineCache.whenIdle();
  await tick();

  assert.equal(warm1.stats.recorded, 4, 'all 4 pipelines (including layout:auto) recorded');
  assert.equal(warm1.stats.unrecordedAuto, 0);
  const bytes = encodeWarmList(warm1.buildWarmList().entries);
  warm1.destroy();
  proc1.destroy();

  // Run 2: prewarm all 4 pipelines on a fresh GPUDevice, then create title PSOs (with lazyPso ON!).
  const clock = makeClock();
  const gpu2 = makeMockGpuDevice('run2');
  const warm2 = new PipelineWarmList({
    store: { load: async () => bytes, save: async () => {} },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    startDelayMs: 100,
    maxInFlight: 4,
  });
  warm2.instrumentDevice(gpu2.device);
  assert.equal(gpu2.device.__playgta6WarmList, warm2);
  await warm2._loadPromise;
  await clock.advance(200);
  gpu2.releaseAll();
  await clock.advance(100);
  assert.equal(warm2.stats.prewarmed, 4);
  assert.equal(warm2.getStats().held, 4);

  const callsBeforeTitle = { ...gpu2.calls };
  const { proc: proc2, handler: handler2 } = makeTestProcessorAndHandler(gpu2, { lazyPso: true });

  const bgl2 = gpu2.device.createBindGroupLayout({ entries: [] });
  const pl2 = gpu2.device.createPipelineLayout({ bindGroupLayouts: [bgl2] });
  handler2.pipelineLayouts.set(7, pl2);
  handler2.pipelineLayoutMeta.set(7, { bglIds: [], bglEntriesByGroup: [[]], isSingleGroup0: true });

  // Lazy uncompiled pack shader entries (module: null, source: 'pack', code present) — exact browser lazyPso state!
  proc2.shaderModules.set(1, { module: null, stage: 0, code: VS_CODE, entryPoint: 'vs_main', source: 'pack' });
  proc2.shaderModules.set(2, { module: null, stage: 1, code: FS_CODE, entryPoint: 'fs_main', source: 'pack' });
  proc2.shaderModules.set(3, { module: null, stage: 2, code: CS_CODE, entryPoint: 'cs_main', source: 'pack' });

  // First-hit creates (explicit + auto, render + compute): MUST install synchronously in 0 ms!
  assert.equal(handler2._createRenderPipeline(makeRenderPipeline2Payload({ id: 100, vsId: 1, fsId: 2, layoutId: 7 }), 0), true);
  assert.equal(handler2._createRenderPipeline(makeRenderPipeline2Payload({ id: 101, vsId: 1, fsId: 2, layoutId: 0 }), 0), true);
  assert.equal(handler2._createComputePipeline(makeComputePipeline2Payload({ id: 200, csId: 3, layoutId: 7 }), 0), true);
  assert.equal(handler2._createComputePipeline(makeComputePipeline2Payload({ id: 201, csId: 3, layoutId: 0 }), 0), true);

  // Immediately available synchronously BEFORE any microtask/async settlement!
  assert.ok(proc2.pipelines.get(100), 'explicit render PSO 100 ready synchronously in 0ms');
  assert.ok(proc2.pipelines.get(101), 'auto render PSO 101 ready synchronously in 0ms');
  assert.ok(proc2.computePipelines.get(200), 'explicit compute PSO 200 ready synchronously in 0ms');
  assert.ok(proc2.computePipelines.get(201), 'auto compute PSO 201 ready synchronously in 0ms');
  assert.equal(handler2.pendingAsyncRenderPipelines.size, 0, 'zero pending async render pipelines');
  assert.equal(handler2.pendingAsyncComputePipelines.size, 0, 'zero pending async compute pipelines');
  assert.equal(gpu2.calls.renderAsync, callsBeforeTitle.renderAsync, 'zero async render IPC calls on warm hit');
  assert.equal(gpu2.calls.computeAsync, callsBeforeTitle.computeAsync, 'zero async compute IPC calls on warm hit');
  assert.equal(warm2.stats.hits, 4);
  assert.equal(warm2.stats.titleHits, 4);
  assert.equal(warm2.stats.titleSyncHits, 4);

  // Duplicate PSO IDs with identical canonical descriptors ALSO hit synchronously (same cached pipeline object)!
  assert.equal(handler2._createRenderPipeline(makeRenderPipeline2Payload({ id: 102, vsId: 1, fsId: 2, layoutId: 7 }), 0), true);
  assert.equal(handler2._createRenderPipeline(makeRenderPipeline2Payload({ id: 103, vsId: 1, fsId: 2, layoutId: 0 }), 0), true);
  assert.equal(handler2._createComputePipeline(makeComputePipeline2Payload({ id: 202, csId: 3, layoutId: 0 }), 0), true);
  assert.equal(proc2.pipelines.get(102), proc2.pipelines.get(100), 'duplicate explicit render PSO reuses built pipeline');
  assert.equal(proc2.pipelines.get(103), proc2.pipelines.get(101), 'duplicate auto render PSO reuses built pipeline');
  assert.equal(proc2.computePipelines.get(202), proc2.computePipelines.get(201), 'duplicate auto compute PSO reuses built pipeline');
  assert.equal(warm2.stats.titleHits, 7);
  assert.equal(warm2.stats.titleSyncHits, 7);
  assert.equal(gpu2.calls.renderAsync, callsBeforeTitle.renderAsync);
  assert.equal(gpu2.calls.computeAsync, callsBeforeTitle.computeAsync);
  assert.ok(proc2.pipelines.get(101).getBindGroupLayout(0), 'auto-layout built pipeline exposes getBindGroupLayout');

  // Device isolation: trying to acquire against a DIFFERENT device must return null.
  const gpuOther = makeMockGpuDevice('other');
  const probeDesc = { layout: 'auto', compute: { module: proc2.shaderModules.get(3).module, entryPoint: 'cs_main' } };
  assert.equal(warm2.tryAcquireBuiltPipeline('compute', probeDesc, gpuOther.device), null, 'wrong device rejected');

  // Device recovery clears _built cleanly and removes __playgta6WarmList from the old device.
  warm2.instrumentDevice(gpuOther.device);
  assert.equal(gpu2.device.__playgta6WarmList, undefined);
  assert.equal(gpuOther.device.__playgta6WarmList, warm2);
  assert.equal(warm2.getStats().held, 0, 'built cache cleared on device change');

  warm2.destroy();
  proc2.destroy();
});

// =============================================================================
// P1: Warm-List Defaults, Always-Merge Pack List, LazyPso isDemandBusy, LRU Cap
// =============================================================================

test('P1: warm-list defaults, always-merge missing pack entries when store >= packCount, LazyPso isDemandBusy, and 4096 pipeline cache cap', async () => {
  assert.equal(WARM_DEFAULTS.startDelayMs, 1500);
  assert.equal(WARM_DEFAULTS.quietMs, 100);
  assert.equal(DEFAULT_MAX_CACHED_PIPELINES, 4096);

  // Build two disjoint warm lists: store has 3 entries, pack has 2 different entries (store >= packCount!).
  function makeListWithSuffixes(suffixes) {
    const gpu = makeMockGpuDevice('rec');
    const w = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
    w.instrumentDevice(gpu.device);
    for (const s of suffixes) {
      const cs = gpu.device.createShaderModule({ code: `@compute @workgroup_size(1) fn cs_${s}() {}` });
      gpu.device.createComputePipelineAsync({ layout: 'auto', compute: { module: cs, entryPoint: `cs_${s}` } });
    }
    gpu.releaseAll();
    const out = encodeWarmList(w.buildWarmList().entries);
    w.destroy();
    return out;
  }

  const storeBytes = makeListWithSuffixes(['s1', 's2', 's3']);
  const packBytes = makeListWithSuffixes(['p1', 'p2']);
  const clock = makeClock();
  const gpu = makeMockGpuDevice('merge');
  const warm = new PipelineWarmList({
    store: { load: async () => storeBytes, save: async () => {} },
    packUrl: '/shaders/test.wgsl.pack.prewarm.pg6w',
    fetch: async () => ({
      ok: true,
      arrayBuffer: async () => packBytes.buffer.slice(packBytes.byteOffset, packBytes.byteOffset + packBytes.byteLength),
    }),
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    maxPipelines: 4, // cap: 3 from store + 1 from pack = 4
  });
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  assert.equal(warm.stats.loadedFrom, 'store+pack', 'pack merged even though storeCount (3) >= packCount (2)');
  assert.equal(warm.stats.packLoaded, 1, 'merged missing pack entries up to maxPipelines');
  assert.equal(warm.stats.loaded, 4);
  warm.destroy();

  // LazyPsoPolicy.isDemandBusy: speculative-only in flight does NOT block proven warm-list prewarming.
  const policy = new LazyPsoPolicy({ enabled: true, logger: null });
  assert.equal(
    policy.isDemandBusy({ _queuedDemandCount: 0, _inFlight: 1, _speculativeInFlight: 1, _queue: [{}] }),
    false,
    'in-flight speculative PSO must not report isDemandBusy'
  );
  assert.equal(
    policy.isDemandBusy({ _queuedDemandCount: 1, _inFlight: 0, _speculativeInFlight: 0, _queue: [{}] }),
    true,
    'queued DEMAND job reports isDemandBusy'
  );
  assert.equal(
    policy.isDemandBusy({ _queuedDemandCount: 0, _inFlight: 2, _speculativeInFlight: 1, _queue: [] }),
    true,
    'in-flight DEMAND job reports isDemandBusy'
  );
});

// =============================================================================
// P2: Readback Demand Cap = 2, Zero interCompileYieldMs Stall for DEMAND,
//     Demand Ranged Shader Bypass, lazyRanged Pack-Hash Dedupe, LazyPso Mega Anti-Starvation
// =============================================================================

test('P2: AsyncPipelineCache skips interCompileYieldMs stall when DEMAND jobs have a free slot while keeping speculative pacing', async () => {
  let fakeNow = 1000;
  const timers = [];
  const gpu = makeMockGpuDevice('pacing');
  const cache = new AsyncPipelineCache({
    device: gpu.device,
    maxConcurrentCompiles: 2,
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 4,
    slowCompileThresholdMs: 100,
    slowCompileYieldMs: 96,
    nowFn: () => fakeNow,
    setTimeoutFn(fn, ms) {
      timers.push({ fn, ms });
      return timers.length;
    },
  });

  // 3 DEMAND compiles: 2 start immediately, 3rd starts IMMEDIATELY when #1 finishes (0ms delay, no timer!).
  const d1 = cache.compileOnDraw('d1', { label: 'd1' });
  const d2 = cache.compileOnDraw('d2', { label: 'd2' });
  const d3 = cache.compileOnDraw('d3', { label: 'd3' });
  assert.equal(gpu.calls.renderAsync, 2);
  fakeNow += 250; // slow compile (> 100 ms threshold)
  gpu.pending.shift()();
  assert.equal((await d1).status, PIPELINE_STATUS.READY);
  await tick();

  assert.equal(gpu.calls.renderAsync, 3, '3rd DEMAND job launches immediately without 4ms or 96ms timer stall');
  assert.equal(timers.length, 0, 'no interCompileYieldMs timer armed while DEMAND backlog has a free slot');
  gpu.releaseAll();
  await Promise.all([d2, d3]);

  // Speculative-only backlog still honors interCompileYieldMs (4ms) and slowCompileYieldMs (96ms).
  const s1 = cache.compileRenderPipeline('s1', { label: 's1' }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  const s2 = cache.compileRenderPipeline('s2', { label: 's2' }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  fakeNow += 10;
  gpu.pending.shift()();
  await s1;
  await tick();
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 4, 'speculative compile still uses interCompileYieldMs');
  timers.shift().fn();
  gpu.releaseAll();
  await s2;
  cache.destroy();
});

test('P2: createReadbackDeferPredicate defaults to 2 concurrent DEMAND slots during blocking readbacks', () => {
  const host = {
    _inFlightBlockingReadbackMaps: 1,
    _inFlightReadbackMaps: 1,
    _recordedReadbacks: [],
    asyncPipelineCache: {
      _queuedDemandCount: 3,
      _queuedDemandNonMegaCount: 3,
      _inFlight: 0,
      _speculativeInFlight: 0,
    },
  };
  const pred = gateMod.createReadbackDeferPredicate(host);
  assert.equal(pred(), false, '0 in-flight demand -> allowed');
  host.asyncPipelineCache._inFlight = 1;
  assert.equal(pred(), false, '1 in-flight demand -> 2nd slot allowed');
  host.asyncPipelineCache._inFlight = 2;
  assert.equal(pred(), true, '2 in-flight demand -> capped at default maxDemandInFlight=2');
});

test('P2: fresh non-mega demandPromoted render & compute ranged shaders bypass capacityYields up to concurrency 2', async () => {
  const gpu = makeMockGpuDevice('ranged');
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const proc = new WgpuCommandProcessor(gpu.device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    shaderCompileInfoTimeoutMs: 0,
    maxConcurrentShaderCompiles: 4,
  });
  try {
  const now = 50000;
  proc._getNowMs = () => now;
  // Saturated AsyncPipelineCache, no readbacks.
  proc.asyncPipelineCache = {
    _inFlight: 3,
    maxConcurrentCompiles: 3,
    _queue: new Array(100),
    whenIdle: () => new Promise(() => {}),
  };

  const started = [];
  const resolvers = [];
  const enqueueAsync = (tag, stage, byteLength, demandPromoted) => {
    const p = proc._enqueueRangedShaderCompile(
      () => {
        started.push(tag);
        let done;
        const compilationPromise = new Promise((r) => {
          done = r;
        });
        resolvers.push(done);
        return { compilationPromise, finalize: () => tag };
      },
      { stage, byteLength, shaderId: tag }
    );
    const job = proc._rangedShaderCompileQueue.find((j) => j.shaderId === tag);
    if (job && demandPromoted) job.demandPromoted = true;
    return p;
  };

  // Hold pump while queuing 3 fresh (age = 0) demandPromoted non-mega shaders (render + compute) + 1 mega.
  proc._rangedShaderCompileYielding = true;
  const pGfx1 = enqueueAsync('gfx1', 1, 8192, true);
  const pCs1 = enqueueAsync('cs1', 2, 8192, true);
  const pGfx2 = enqueueAsync('gfx2', 1, 8192, true);
  const pMega = enqueueAsync('mega', 1, 300 * 1024, true);
  proc._rangedShaderCompileYielding = false;
  proc._pumpRangedShaderCompileQueue();

  assert.equal(started.length, 2, 'up to 2 fresh demandPromoted non-mega shaders bypass capacityYields concurrently');
  assert.ok(started.includes('gfx1') || started.includes('gfx2'), 'fresh render demand shader bypassed capacityYields');
  assert.ok(proc._rangedPumpStats.urgentBypasses >= 2);
  assert.equal(proc._rangedPumpStats.capacityYields, 1, '3rd shader yields once active bypass concurrency reaches 2');
  assert.equal(started.includes('mega'), false, 'mega shader never takes demand capacity bypass');

  // Release active compiles -> remaining queued shaders drain cleanly once capacity frees.
  proc.asyncPipelineCache._inFlight = 0;
  proc.asyncPipelineCache._queue = [];
  for (let i = 0; i < 20 && (resolvers.length > 0 || proc._rangedShaderCompileQueue.length > 0); i += 1) {
    while (resolvers.length > 0) resolvers.shift()();
    if (proc._rangedShaderCompileQueue.length > 0) {
      proc._rangedShaderCompileYielding = false;
      proc._pumpRangedShaderCompileQueue();
    }
    await tick();
  }
  while (resolvers.length > 0) resolvers.shift()();
  await Promise.all([pGfx1, pCs1, pGfx2, pMega]);
  } finally {
    proc.destroy();
  }
});

test('P2: encodeStageShaderDedupeKey emits P:<packHash>:<ep> for lazyRanged shaders and matches resolved pack shaders', () => {
  const layout = { kind: 'layout' };
  const proc = {
    shaderModules: new Map([
      [10, { source: 'builtin', pendingRanged: true, requestedHash: '0x00000000deadbeef', lazyRanged: { lookupHashHex: '0x00000000deadbeef' }, entryPoint: 'vs_main' }],
      [11, { source: 'hash', pendingRanged: true, requestedHash: null, lazyRanged: { lookupHashHex: '0x00000000deadbeef' }, entryPoint: 'vs_main' }],
      [12, { source: 'pack', pendingRanged: false, lazyRanged: null, resolvedHash: '0x00000000deadbeef', entryPoint: 'vs_main' }],
      [20, { source: 'pack', pendingRanged: false, lazyRanged: null, resolvedHash: '0x00000000cafebabe', entryPoint: 'fs_main' }],
    ]),
  };
  const handler = { processor: proc };
  const k10 = pipelineCodec.buildComputePipelineDedupeKey(handler, layout, 10, null, 'cs_main');
  const k11 = pipelineCodec.buildComputePipelineDedupeKey(handler, layout, 11, null, 'cs_main');
  const k12 = pipelineCodec.buildComputePipelineDedupeKey(handler, layout, 12, null, 'cs_main');
  assert.equal(k10, k11, 'duplicate lazyRanged shader IDs produce identical pack-hash dedupe key');
  assert.equal(k10, k12, 'lazyRanged shader dedupe key matches resolved pack shader key');
  assert.match(k10, /\|cs:P:0x00000000deadbeef:cs_main$/);

  // Oversized/failed lazyRanged shaders do NOT emit P: pack hash.
  assert.equal(warmHandoff.encodeLazyRangedPackHash({ lazyRanged: { lookupHashHex: '0x1234' }, oversizedRejected: true }), '');
  assert.equal(warmHandoff.encodeLazyRangedPackHash({ lazyRanged: { lookupHashHex: '0x1234' }, rangedFailed: true }), '');
});

test('P2: under lazyPso (lazyHold), drawn critical mega-shaders are NOT starved by non-mega DEMAND streams', async () => {
  const clock = { now: 1000 };
  const device = {
    createRenderPipelineAsync: () => Promise.resolve({ kind: 'render' }),
    createComputePipelineAsync: () => Promise.resolve({ kind: 'compute' }),
    createRenderPipeline: () => ({ kind: 'render' }),
    createComputePipeline: () => ({ kind: 'compute' }),
  };
  const policy = new LazyPsoPolicy({
    enabled: true,
    idleMs: 1000,
    now: () => clock.now,
    setTimeoutFn: () => 1,
    logger: null,
  });
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 1,
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 0,
    slowCompileYieldMs: 0,
    megaShaderWgslBytes: 192 * 1024,
    lazyPsoPolicy: policy,
    nowFn: () => clock.now,
  });

  // Hold the single slot so all jobs queue while lazyHold is active.
  let release;
  const gate = new Promise((r) => {
    release = r;
  });
  const order = [];
  cache.compileOnDraw('holder', { label: 'holder' }, { onStart: () => gate.then(() => undefined) });

  // Drawn critical mega-shader + 40 non-mega DEMAND jobs + 5 speculative jobs.
  cache.compileOnDraw('mega_draw', { label: 'mega_draw' }, { wgslBytes: 300 * 1024 }).then((r) => {
    if (r.status === 'ready') order.push('mega_draw');
  });
  for (let i = 0; i < 40; i += 1) {
    cache.compileOnDraw(`dem_${i}`, { label: `dem_${i}` }, { wgslBytes: 16 * 1024 }).then((r) => {
      if (r.status === 'ready') order.push(`dem_${i}`);
    });
  }
  for (let i = 0; i < 5; i += 1) {
    cache.compileRenderPipeline(`spec_${i}`, { label: `spec_${i}` }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  }

  release();
  for (let i = 0; i < 500 && order.length < 41; i += 1) await tick();
  assert.equal(order.length, 41);
  const megaIdx = order.indexOf('mega_draw');
  assert.ok(
    megaIdx >= 0 && megaIdx <= cache._maxCriticalMegaBypasses,
    `drawn mega-shader must compile within _maxCriticalMegaBypasses (${cache._maxCriticalMegaBypasses}) under lazyPso, got index ${megaIdx}`
  );
  assert.equal(cache._criticalMegaBypasses, 0, 'bypass counter resets after critical mega runs');
  cache.destroy();
});

test('pipeline_warm_handoff.js works in classic Web Worker importScripts global scope without lexical collisions', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'web', 'workers', 'pipeline_warm_handoff.js'), 'utf8');
  const sandbox = { Object, Boolean };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox);
  vm.runInContext(src, sandbox); // repeated importScripts must not throw
  assert.equal(typeof sandbox.PlayGta6PipelineWarmHandoff.tryAcquireWarmBuilt, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWarmHandoff.hasBuiltForStages, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWarmHandoff.encodeLazyRangedPackHash, 'function');
});
