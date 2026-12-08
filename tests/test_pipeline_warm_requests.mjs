import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { KIND_RENDER, KIND_COMPUTE, encodeWarmList, decodeWarmList, PipelineWarmList } = require('../web/workers/pipeline_warm_list.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const warmUse = require('../web/workers/pipeline_warm_use.js');

// Warm list recording at request time (pipeline_warm_use.js): synthetic descriptors and WGSL only.

// GPUDevice double: *Async creates stay pending until release(); entry points listed in `failing` reject.
function makeDevice(failing = new Set()) {
  const pending = [];
  const calls = [];
  const device = {
    createShaderModule: (desc) => ({ kind: 'module', code: desc.code }),
    createBindGroupLayout: (desc) => ({ kind: 'bgl', desc }),
    createPipelineLayout: (desc) => ({ kind: 'layout', desc }),
    createRenderPipeline: (desc) => ({ kind: 'render', desc }),
    createComputePipeline: (desc) => ({ kind: 'compute', desc }),
    createRenderPipelineAsync(desc) {
      if (!desc.vertex.module) return Promise.reject(new TypeError('synthetic: vertex.module required'));
      calls.push(desc.vertex.entryPoint);
      return new Promise((resolve, reject) =>
        pending.push(() => (failing.has(desc.vertex.entryPoint) ? reject(new Error('synthetic compile error')) : resolve({ kind: 'render', desc })))
      );
    },
    createComputePipelineAsync(desc) {
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'compute', desc })));
    },
  };
  return {
    device,
    calls,
    async release() {
      while (pending.length > 0) {
        pending.shift()();
        await new Promise((r) => setImmediate(r));
      }
    },
  };
}

function newWarm(opts = {}) {
  return new PipelineWarmList({ store: null, logger: null, setTimeout: () => null, ...opts });
}

// `n` render pipeline descriptors over shared modules and one explicit layout (one entry point each).
function syntheticDescriptors(device, n, prefix = 'v') {
  const vs = device.createShaderModule({ code: '@vertex fn v() {}' });
  const fs = device.createShaderModule({ code: '@fragment fn f() {}' });
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, buffer: {} }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const out = [];
  for (let i = 0; i < n; i += 1) {
    out.push({
      layout,
      vertex: { module: vs, entryPoint: `${prefix}${i}` },
      fragment: { module: fs, entryPoint: 'f', targets: [{ format: 'rgba8unorm' }] },
    });
  }
  return out;
}

function savedKeys(warm) {
  const parsed = decodeWarmList(encodeWarmList(warm.buildWarmList().entries));
  assert.equal(parsed.ok, true);
  return parsed.entries.filter((e) => e.kind === KIND_RENDER || e.kind === KIND_COMPUTE).map((e) => e.key);
}

// The keys a plain create-only run records for the same descriptors, in order.
function referenceKeys(n, prefix = 'v') {
  const gpu = makeDevice();
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  for (const d of syntheticDescriptors(gpu.device, n, prefix)) gpu.device.createRenderPipelineAsync(d);
  return savedKeys(warm);
}

test('pipelines still waiting in the executor compile queue are saved, in request order', async () => {
  const gpu = makeDevice();
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  const cache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const descs = syntheticDescriptors(gpu.device, 40);
  for (let i = 0; i < descs.length; i += 1) cache.compileRenderPipeline(`p${i}`, descs[i]);
  // One compile started; the other 39 wait in the queue (in game: 1,100-1,400 for minutes).
  assert.ok(gpu.calls.length <= 1, `compiles started: ${gpu.calls.length}`);
  assert.equal(warm.stats.recorded, 40);
  const expected = referenceKeys(40);
  assert.deepEqual(savedKeys(warm), expected);
  assert.equal(warm.stats.titleCreates, gpu.calls.length, 'requests are not counted as title creates');

  // Draining the queue keeps the same entries and order (no duplicates once the creates arrive).
  await gpu.release();
  await cache.whenIdle();
  await gpu.release();
  assert.equal(gpu.calls.length, 40);
  assert.equal(warm.stats.recorded, 40);
  assert.deepEqual(savedKeys(warm), expected);
  for (const e of warm._pipelines.values()) assert.equal(e.use, 'compiled');
  cache.destroy();
  warm.destroy();
});

test('caps: requests stop at maxPipelines; a created pipeline replaces the latest requested-only one', () => {
  const gpu = makeDevice();
  const warm = newWarm({ maxPipelines: 5 });
  warm.instrumentDevice(gpu.device);
  const req = syntheticDescriptors(gpu.device, 8, 'r');
  for (const d of req) warm.noteRequestedPipeline('render', d);
  assert.equal(warm.stats.recorded, 5);
  assert.equal(warm.stats.overBudget, 3);
  const reqKeys = referenceKeys(5, 'r');
  assert.deepEqual(savedKeys(warm), reqKeys);

  // Two created pipelines (never requested through the queue) evict r4, then r3.
  const created = syntheticDescriptors(gpu.device, 2, 'c');
  for (const d of created) gpu.device.createRenderPipelineAsync(d);
  assert.equal(warm.stats.recorded, 5);
  assert.deepEqual(savedKeys(warm), [...reqKeys.slice(0, 3), ...referenceKeys(2, 'c')]);

  // Once every slot is a created pipeline, further ones are over budget.
  for (const d of syntheticDescriptors(gpu.device, 4, 'd')) gpu.device.createRenderPipelineAsync(d);
  assert.equal(warm.stats.recorded, 5);
  assert.equal(warm.stats.overBudget, 3 + 1);
  assert.equal(savedKeys(warm).length, 5);
  warm.destroy();
});

test('save priority under the cap: compiled first, then requested; output stays in request order', () => {
  const pipelines = new Map();
  const order = [];
  const add = (key, use, extra = {}) => {
    pipelines.set(key, { kind: KIND_RENDER, use, state: 'title', loaded: false, titleSeen: true, age: 0, ...extra });
    order.push(key);
  };
  add('a', 'requested');
  add('b', 'compiled');
  add('c', 'created');
  add('d', 'compiled');
  add('e', 'failed');
  add('f', 'requested', { state: 'failed', loaded: true }); // its prewarm failed and the title never compiled it
  add('g', 'compiled');
  pipelines.set('old', { kind: KIND_RENDER, state: 'queued', loaded: true, titleSeen: false, age: 0 });
  const keys = (max) => warmUse.pickEntriesForSave(order, pipelines, max, 3).map((p) => p.key);
  assert.deepEqual(keys(100), ['a', 'b', 'c', 'd', 'g', 'old']);
  assert.deepEqual(keys(4), ['a', 'b', 'd', 'g']);
  assert.deepEqual(keys(3), ['b', 'd', 'g']);
  assert.deepEqual(keys(2), ['b', 'd']);
});

test('a pipeline whose compile failed is left out of the save, so the next prewarm never tries it', async () => {
  const gpu = makeDevice(new Set(['v2', 'v5']));
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  const cache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1, failRetry: false });
  const descs = syntheticDescriptors(gpu.device, 8);
  for (let i = 0; i < descs.length; i += 1) cache.compileRenderPipeline(`p${i}`, descs[i]);
  assert.equal(savedKeys(warm).length, 8, 'queued ones are saved before their compile ran');
  for (let i = 0; i < 4; i += 1) {
    await gpu.release();
    await cache.whenIdle();
  }
  const all = referenceKeys(8);
  const kept = savedKeys(warm);
  assert.deepEqual(kept, all.filter((_, i) => i !== 2 && i !== 5));

  // Next run: the list it loads holds only the pipelines that compiled; all of them are prewarmable.
  const next = newWarm();
  assert.equal(next.loadWarmList(encodeWarmList(warm.buildWarmList().entries)), 6);
  for (const e of next._pipelines.values()) assert.equal(warmUse.prewarmable(e), true);
  assert.equal(warmUse.prewarmable({ state: 'failed', titleSeen: false }), false);
  cache.destroy();
  warm.destroy();
});

test('a loaded entry the title only requested stays prewarmable; the later create takes the prewarmed pipeline', async () => {
  const first = makeDevice();
  const rec = newWarm();
  rec.instrumentDevice(first.device);
  for (const d of syntheticDescriptors(first.device, 3)) first.device.createRenderPipelineAsync(d);
  const bytes = encodeWarmList(rec.buildWarmList().entries);

  const gpu = makeDevice();
  const warm = newWarm({ startDelayMs: 0, quietMs: 0, setTimeout: (fn) => (setImmediate(fn), 1), clearTimeout: () => {} });
  warm.instrumentDevice(gpu.device);
  assert.equal(warm.loadWarmList(bytes), 3);
  const descs = syntheticDescriptors(gpu.device, 3);
  warm.noteRequestedPipeline('render', descs[1]);
  const requested = [...warm._pipelines.values()].filter((e) => e.use === 'requested');
  assert.equal(requested.length, 1);
  assert.equal(warmUse.prewarmable(requested[0]), true);
  warm._loaded = true;
  warm._tick();
  await gpu.release();
  await new Promise((r) => setImmediate(r));
  assert.equal(warm.stats.prewarmed, 3);
  const pipeline = await gpu.device.createRenderPipelineAsync(descs[1]);
  assert.equal(pipeline.kind, 'render');
  assert.equal(warm.stats.hits, 1);
  assert.equal(requested[0].use, 'compiled');
  warm.destroy();
});

// Prewarms every pipeline of `bytes` on a fresh device; returns the warm list's stats.
async function prewarmList(bytes) {
  const gpu = makeDevice();
  const warm = newWarm({ startDelayMs: 0, quietMs: 0, setTimeout: (fn) => (setImmediate(fn), 1), clearTimeout: () => {} });
  warm.instrumentDevice(gpu.device);
  warm.loadWarmList(bytes);
  warm._loaded = true;
  warm._tick();
  for (let i = 0; i < 8; i += 1) {
    await gpu.release();
    await new Promise((r) => setImmediate(r));
  }
  const stats = { ...warm.stats };
  warm.destroy();
  return stats;
}

test('a job queued with a detached stage module (reattached by onStart) is saved with the module it compiles with', async () => {
  const gpu = makeDevice();
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  const cache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const descs = syntheticDescriptors(gpu.device, 12);
  // Executor at capacity (pipeline_deferred_stage_waiter.js): vertex modules are detached while queued.
  for (let i = 0; i < descs.length; i += 1) {
    const vs = descs[i].vertex.module;
    descs[i].vertex.module = null;
    cache.compileRenderPipeline(`p${i}`, descs[i], { onStart: () => { descs[i].vertex.module = vs; } });
  }
  // A save while the backlog waits (in game: the periodic save) holds only what has started.
  const midRun = encodeWarmList(warm.buildWarmList().entries);
  for (let i = 0; i < 4; i += 1) {
    await gpu.release();
    await cache.whenIdle();
  }
  assert.deepEqual(savedKeys(warm), referenceKeys(12));
  // Neither list has an entry that fails to prewarm (before: every queued one was saved with module: null).
  for (const bytes of [midRun, encodeWarmList(warm.buildWarmList().entries)]) {
    const stats = await prewarmList(bytes);
    assert.equal(stats.prewarmFailed, 0);
    assert.equal(stats.prewarmed, stats.loaded);
  }
  assert.equal(warm.stats.requestDetached, 12, 'queue-time placeholders are not recorded');
  cache.destroy();
  warm.destroy();
});

test('a request whose onStart swaps the descriptor is replaced by the one that compiles; a loaded one is not saved again', async () => {
  const gpu = makeDevice();
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  const cache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const queued = syntheticDescriptors(gpu.device, 6, 'q');
  const final = syntheticDescriptors(gpu.device, 6, 'v');
  for (let i = 0; i < queued.length; i += 1) {
    cache.compileRenderPipeline(`p${i}`, queued[i], { onStart: () => ({ descriptor: final[i] }) });
  }
  assert.equal(warm.stats.recorded, 6);
  for (let i = 0; i < 4; i += 1) {
    await gpu.release();
    await cache.whenIdle();
  }
  assert.equal(warm.stats.superseded, 6);
  assert.deepEqual(savedKeys(warm), referenceKeys(6, 'v'));
  assert.deepEqual(gpu.calls, final.map((d) => d.vertex.entryPoint));
  cache.destroy();
  warm.destroy();

  // An older list still holding the queued descriptors: requested again and swapped, they leave the save.
  const next = makeDevice();
  const loaded = newWarm();
  loaded.instrumentDevice(next.device);
  const bytes = encodeWarmList(warm.buildWarmList().entries);
  assert.equal(loaded.loadWarmList(encodeWarmList(newWarmWith(queued.length).buildWarmList().entries)), 6);
  const cache2 = new AsyncPipelineCache({ device: next.device, maxConcurrentCompiles: 1 });
  const q2 = syntheticDescriptors(next.device, 6, 'q');
  const f2 = syntheticDescriptors(next.device, 6, 'v');
  for (let i = 0; i < q2.length; i += 1) cache2.compileRenderPipeline(`p${i}`, q2[i], { onStart: () => ({ descriptor: f2[i] }) });
  for (let i = 0; i < 4; i += 1) {
    await next.release();
    await cache2.whenIdle();
  }
  assert.deepEqual(savedKeys(loaded), decodeWarmList(bytes).entries.filter((e) => e.kind === KIND_RENDER).map((e) => e.key));
  cache2.destroy();
  loaded.destroy();
});

// A list recorded from `n` created 'q' pipelines.
function newWarmWith(n) {
  const gpu = makeDevice();
  const warm = newWarm();
  warm.instrumentDevice(gpu.device);
  for (const d of syntheticDescriptors(gpu.device, n, 'q')) gpu.device.createRenderPipelineAsync(d);
  return warm;
}
