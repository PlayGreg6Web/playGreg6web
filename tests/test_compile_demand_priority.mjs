// Demand-scored compile order (#2419): web/workers/compile_demand_priority.js + its AsyncPipelineCache hooks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { create, isDemandMode } = require('../web/workers/compile_demand_priority.js');
const { applyWorkerAsyncCachePacing } = require('../web/workers/compile_concurrency_gate.js');
const { notePassOpened } = require('../web/workers/wgpu_pass_perf_helpers.js');

const tick = () => new Promise((resolve) => setImmediate(resolve));

/** Mock device: compiles stay pending until finishNext(); `started` lists labels in issue order. */
function createDevice() {
  const started = [];
  const pending = [];
  const make = (kind) => (descriptor) =>
    new Promise((resolve) => {
      started.push(descriptor.label);
      pending.push(() => resolve({ kind, label: descriptor.label }));
    });
  return {
    started,
    createRenderPipelineAsync: make('render'),
    createComputePipelineAsync: make('compute'),
    async finishNext() {
      const done = pending.shift();
      if (done) done();
      await tick();
      await tick();
    },
  };
}

function createCache(demand = true) {
  const device = createDevice();
  const demandPriority = demand ? create({ compilePriority: 'demand' }) : null;
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1, demandPriority });
  return { device, cache, demandPriority };
}

function record(cache, ids, kind = 'render') {
  for (const id of ids) {
    if (kind === 'compute') cache.compileComputePipeline(id, { label: id });
    else cache.compileRenderPipeline(id, { label: id });
  }
}

/** One frame: `demand` maps id -> draws (or { draws, swapchain, kind }); then the frame is presented. */
function frame(cache, demand = {}) {
  for (const [id, d] of Object.entries(demand)) {
    const spec = typeof d === 'number' ? { draws: d } : d;
    const opts = spec.swapchain ? { isSwapchainPass: true } : null;
    for (let i = 0; i < spec.draws; i += 1) cache.promoteOnDraw(id, spec.kind || null, opts);
  }
  if (cache.demandPriority) cache.demandPriority.onFrame(cache);
}

test('flag: only compilePriority=demand creates the policy (default off)', () => {
  assert.equal(isDemandMode('demand'), true);
  assert.equal(isDemandMode(' DEMAND '), true);
  assert.equal(isDemandMode('fifo'), false);
  assert.equal(create({}), null);
  assert.equal(create({ compilePriority: 'fifo' }), null);
  assert.equal(applyWorkerAsyncCachePacing({}, {}).demandPriority, undefined);
  const opts = applyWorkerAsyncCachePacing({}, { compilePriority: 'demand' });
  assert.equal(typeof opts.demandPriority.onFrame, 'function');
  assert.equal(new AsyncPipelineCache({ device: createDevice() }).demandPriority, null);
});

test('default (off): DEMAND jobs keep first-request FIFO no matter how often they are drawn', async () => {
  const { device, cache } = createCache(false);
  record(cache, ['busy', 'a', 'b', 'hot']);
  frame(cache, { a: 1, b: 1, hot: 40 });
  frame(cache, { hot: 40 });
  await device.finishNext();
  await device.finishNext();
  assert.deepEqual(device.started.slice(0, 3), ['busy', 'a', 'b']);
});

test('demand: a pipeline wanted by many draws per frame jumps ahead of older requests', async () => {
  const { device, cache, demandPriority } = createCache();
  record(cache, ['busy', 'a', 'b', 'warm', 'hot']);
  for (let f = 0; f < 5; f += 1) frame(cache, { a: 1, b: 1, warm: 6, hot: 40 });
  for (let i = 0; i < 4; i += 1) await device.finishNext();
  assert.deepEqual(device.started, ['busy', 'hot', 'warm', 'a', 'b']);
  const stats = cache.getTelemetry().compileDemand;
  assert.equal(stats.mode, 'demand');
  assert.equal(stats.frame, 5);
  assert.ok(stats.demandNotes > 0);
  assert.equal(demandPriority, cache.demandPriority);
});

test('demand: draws in the swapchain/final-composite pass outrank more draws offscreen', async () => {
  const { device, cache } = createCache();
  record(cache, ['busy', 'offscreen', 'composite']);
  frame(cache, { offscreen: 12, composite: { draws: 1, swapchain: true } });
  await device.finishNext();
  await device.finishNext();
  assert.deepEqual(device.started, ['busy', 'composite', 'offscreen']);
  assert.ok(cache.getTelemetry().compileDemand.finalPassNotes >= 1);
});

test('demand: compute dispatched ahead of a render pass outranks compute that is not', async () => {
  const { device, cache, demandPriority } = createCache();
  record(cache, ['busy']);
  record(cache, ['cs-late', 'cs-feeds'], 'compute');
  const ps = { activePassId: 0, compileDemand: demandPriority };
  cache.promoteOnDraw('cs-feeds', 'compute');
  cache.promoteOnDraw('cs-feeds', 'compute');
  notePassOpened(ps); // a render pass opens after cs-feeds was dispatched
  cache.promoteOnDraw('cs-late', 'compute');
  cache.promoteOnDraw('cs-late', 'compute');
  demandPriority.onFrame(cache);
  await device.finishNext();
  assert.deepEqual(device.started, ['busy', 'cs-feeds']);
  assert.equal(cache.getTelemetry().compileDemand.feedsRenderMarks, 1);
});

test('demand: stale demand decays, so a pipeline nobody draws anymore loses to a current one', async () => {
  const { device, cache } = createCache();
  record(cache, ['busy', 'old', 'now']);
  for (let f = 0; f < 4; f += 1) frame(cache, { old: 10 });
  for (let f = 0; f < 30; f += 1) frame(cache, { now: 3 });
  await device.finishNext();
  assert.deepEqual(device.started, ['busy', 'now']);
});

test('demand: a rarely drawn pipeline is not starved by a steady stream of hot ones (aging)', async () => {
  const { device, cache } = createCache();
  record(cache, ['busy', 'cold']);
  frame(cache, { cold: 1 });
  const hot = [];
  let coldStartFrame = -1;
  // ~4.6 compiles/s at 30 fps (one every 7 frames) while a new hot pipeline arrives every 3 frames.
  for (let f = 0; f < 3000 && coldStartFrame < 0; f += 1) {
    if (f % 3 === 0) {
      hot.push(`hot${f}`);
      record(cache, [`hot${f}`]);
    }
    const demand = {};
    for (const id of hot) if (cache.isPending(id)) demand[id] = 5;
    frame(cache, demand);
    if (f % 7 === 6) await device.finishNext();
    if (device.started.includes('cold')) coldStartFrame = f;
  }
  assert.ok(coldStartFrame > 0, 'cold pipeline must eventually compile');
  assert.ok(coldStartFrame < 600, `cold pipeline waited too long (${coldStartFrame} frames)`);
  assert.notEqual(device.started[1], 'cold', 'hot pipelines still jump ahead first');
});
