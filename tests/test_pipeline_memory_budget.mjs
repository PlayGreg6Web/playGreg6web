// Compiled-pipeline memory budget (#2419): web/workers/pipeline_memory_budget.js + its AsyncPipelineCache hooks.
import test from 'node:test';
import assert from 'node:assert/strict';
import v8 from 'node:v8';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const {
  DEFAULT_BUDGET,
  resolveBudget,
  replayKey,
  PipelineMemoryBudget,
  releaseGuestPipeline,
  isReleased,
  requestRebuild,
  createForProcessor,
} = require('../web/workers/pipeline_memory_budget.js');

const tick = () => new Promise((resolve) => setImmediate(resolve));

function createManualDevice() {
  const calls = [];
  const make = (kind) => (descriptor) =>
    new Promise((resolve) => {
      calls.push({ kind, label: descriptor && descriptor.label, resolve: () => resolve({ kind, label: descriptor.label }) });
    });
  return {
    calls,
    createRenderPipelineAsync: make('render'),
    createComputePipelineAsync: make('compute'),
    createRenderPipeline: (d) => ({ kind: 'render', label: d.label }),
    createComputePipeline: (d) => ({ kind: 'compute', label: d.label }),
  };
}

async function settle(device, label) {
  const call = device.calls.find((c) => c.label === label);
  assert.ok(call, `${label} was started`);
  call.resolve();
  await tick();
  await tick();
}

const started = (device) => device.calls.map((c) => c.label);

/** A cache wired like the worker: the budget sees every ready pipeline (the codec install point). */
function createBudgetedCache(budgetOpts, cacheOpts = {}) {
  const frame = { now: 0 };
  const device = createManualDevice();
  const budget = new PipelineMemoryBudget({ frameFn: () => frame.now, logger: null, ...budgetOpts });
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    pipelineBudget: budget,
    onReady: (id, pipeline, meta) => budget.noteReady(meta.kind, id, pipeline),
    ...cacheOpts,
  });
  return { frame, device, budget, cache };
}

test('pipelineBudget option -> budget (opt-in, 0/off disables, clamped)', () => {
  assert.equal(resolveBudget(undefined), DEFAULT_BUDGET);
  assert.equal(resolveBudget(null), DEFAULT_BUDGET);
  assert.equal(resolveBudget(true), DEFAULT_BUDGET);
  assert.equal(resolveBudget('on'), DEFAULT_BUDGET);
  assert.equal(resolveBudget(false), 0);
  assert.equal(resolveBudget(0), 0);
  assert.equal(resolveBudget('0'), 0);
  assert.equal(resolveBudget('off'), 0);
  assert.equal(resolveBudget('x'), 0);
  assert.equal(resolveBudget(1), DEFAULT_BUDGET);
  assert.equal(resolveBudget(250), 250);
  assert.equal(resolveBudget('4'), 16);
  assert.equal(resolveBudget(1e9), 100000);
  assert.equal(createForProcessor({}, {}, { isBrowser: false }), null, 'Node default: off');
  assert.equal(createForProcessor({}, { pipelineBudget: 0 }, { isBrowser: true }), null);
  assert.equal(createForProcessor({}, {}, { isBrowser: true }), null, 'opt-in in browsers too');
  assert.equal(createForProcessor({}, { pipelineBudget: 1 }, { isBrowser: true }).budget, DEFAULT_BUDGET);
});

test('speculative compiles stop at the budget; compiled-but-unused + in flight never exceed it', async () => {
  const { device, budget, cache } = createBudgetedCache({ budget: 16 });
  for (let i = 0; i < 40; i += 1) cache.compileRenderPipeline(`s_${i}`, { label: `s_${i}` });
  for (let round = 0; round < 40; round += 1) {
    const open = device.calls.filter((c) => !c.done);
    if (open.length === 0) break;
    for (const c of open) {
      c.done = true;
      c.resolve();
    }
    await tick();
    await tick();
    assert.ok(budget.snapshot().neverDrawn + cache._inFlight <= 16, 'cap holds at every step');
  }
  assert.equal(device.calls.length, 16, 'only 16 of 40 speculative compiles ran');
  assert.equal(budget.snapshot().neverDrawn, 16);
  assert.ok(budget.stats.holdsBudget > 0);
});

test('demand is never blocked: a draw in the current frame compiles while the budget holds', async () => {
  const { frame, device, budget, cache } = createBudgetedCache({ budget: 16 });
  for (let i = 0; i < 40; i += 1) cache.compileRenderPipeline(`s_${i}`, { label: `s_${i}` });
  for (let i = 0; i < 16; i += 1) await settle(device, `s_${i}`);
  const before = device.calls.length;
  assert.equal(before, 16);
  assert.equal(budget.shouldHold(cache), true);
  frame.now = 50;
  cache.promoteOnDraw('s_39', 'render');
  await tick();
  assert.equal(device.calls.length, before + 1);
  assert.equal(device.calls[device.calls.length - 1].label, 's_39', 'the drawn pipeline started right away');
});

test('stale demand counts as speculative; fresh demand goes first while the demand queue is deep', async () => {
  const { frame, device, cache } = createBudgetedCache({ budget: 1000, deepQueue: 3 }, { maxConcurrentCompiles: 1 });
  cache.compileRenderPipeline('busy', { label: 'busy' }); // occupies the only slot
  for (let i = 0; i < 6; i += 1) cache.compileRenderPipeline(`old_${i}`, { label: `old_${i}` });
  for (let i = 0; i < 6; i += 1) cache.promoteOnDraw(`old_${i}`, 'render'); // drawn at frame 0
  cache.compileRenderPipeline('now', { label: 'now' });
  frame.now = 10; // the frame-0 requests are stale now
  cache.promoteOnDraw('now', 'render');
  await settle(device, 'busy');
  assert.equal(started(device)[1], 'now', 'fresh demand beats six stale demand jobs');
  await settle(device, 'now');
  assert.equal(device.calls.length, 2, 'stale demand is held while more than deepQueue demand jobs wait');
  cache.promoteOnDraw('old_3', 'render'); // the title draws it again
  await tick();
  assert.equal(started(device)[2], 'old_3');
});

test('eviction: never-drawn pipelines over the budget are released oldest first, after the grace window', () => {
  const frame = { now: 0 };
  const released = [];
  const budget = new PipelineMemoryBudget({
    budget: 16,
    graceFrames: 10,
    frameFn: () => frame.now,
    release: (kind, id) => {
      released.push(id);
      return true;
    },
    logger: null,
  });
  for (let i = 0; i < 24; i += 1) budget.noteReady('render', i, { id: i });
  budget.noteUsed('render', 0);
  budget.noteUsed('render', 2);
  frame.now = 9;
  budget.onFrame();
  assert.deepEqual(released, [], 'inside the grace window nothing is released');
  frame.now = 30;
  budget.onFrame();
  // 22 never drawn, budget 16 -> 6 released: the oldest never-drawn ones, skipping the drawn 0 and 2.
  assert.deepEqual(released, [1, 3, 4, 5, 6, 7]);
  const snap = budget.snapshot();
  assert.equal(snap.neverDrawn, 16);
  assert.equal(snap.released, 6);
  assert.equal(snap.recent, 2);
  assert.equal(snap.live, 18);
  assert.equal(snap.firstUse, 2);
  // A pipeline that was used is never released, however idle.
  frame.now = 5000;
  for (let i = 100; i < 120; i += 1) budget.noteReady('render', i, null);
  frame.now = 6000;
  budget.onFrame();
  assert.ok(!released.includes(0) && !released.includes(2));
  assert.equal(budget.snapshot().idle, budget.snapshot().live, 'nothing used in the last 600 frames');
});

test('eviction keeps a pipeline it cannot rebuild (no replay packet) and stops counting it', () => {
  const frame = { now: 100 };
  const budget = new PipelineMemoryBudget({ budget: 16, graceFrames: 0, frameFn: () => frame.now, release: () => false, logger: null });
  for (let i = 0; i < 20; i += 1) budget.noteReady('compute', i, null);
  const snap = budget.snapshot();
  assert.equal(snap.neverDrawn, 16);
  assert.equal(snap.pinned, 4);
  assert.equal(snap.unreleasable, 4);
  assert.equal(snap.released, 0);
});

function createProc(cache) {
  const opcode = 24;
  const proc = {
    pipelines: new Map(),
    computePipelines: new Map(),
    _replayLog: new Map(),
    _replayingResources: false,
    asyncPipelineCache: cache,
    dispatched: [],
    _dispatchPacket(op, view, offset, bytes) {
      this.dispatched.push({ op, id: view.getUint32(offset, true), bytes, replaying: this._replayingResources });
    },
  };
  proc.record = (id) => {
    const payload = new Uint8Array(8);
    new DataView(payload.buffer).setUint32(0, id, true);
    proc._replayLog.set(replayKey('render', id), { opcode, payload });
  };
  return proc;
}

test('release drops every JS reference (guest table, async cache entry + dedupe record) so GC frees the pipeline', async () => {
  v8.setFlagsFromString('--expose-gc');
  const gc = vm.runInNewContext('gc');
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1 });
  const proc = createProc(cache);
  let ref = null;
  await (async () => {
    const p = cache.compileRenderPipeline(7, { label: 'p7' }, { dedupeKey: 'shared-desc' });
    await settle(device, 'p7');
    device.calls.length = 0; // the manual device's resolve closures would keep the result alive
    const res = await p;
    proc.pipelines.set(7, res.pipeline);
    proc.record(7);
    ref = new WeakRef(res.pipeline);
  })();
  assert.equal(releaseGuestPipeline(proc, 'render', 7), true);
  assert.equal(proc.pipelines.has(7), false);
  assert.equal(cache.get(7), null);
  assert.equal(cache._dedupe.size, 0, 'completed dedupe record dropped');
  assert.equal(isReleased(proc, 7), true);
  for (let i = 0; i < 5 && ref.deref() !== undefined; i += 1) {
    await tick();
    gc();
  }
  assert.equal(ref.deref(), undefined, 'the pipeline object was garbage collected');
  // The released record holds the replay packet only.
  const rec = proc._releasedPipelines.get(7);
  assert.ok(rec.payload instanceof Uint8Array);
  assert.equal(Object.values(rec).some((v) => v && typeof v === 'object' && v.kind === 'render' && v.label), false);
});

test('release refuses a pipeline with no replay packet (cannot rebuild)', () => {
  const proc = createProc(null);
  proc.pipelines.set(3, { label: 'p3' });
  assert.equal(releaseGuestPipeline(proc, 'render', 3), false);
  assert.equal(proc.pipelines.has(3), true);
  assert.equal(isReleased(proc, 3), false);
});

test('the next draw rebuilds a released pipeline from its packet as a DEMAND compile', async () => {
  const promoted = [];
  const cache = { delete() {}, promoteOnDraw: (id, kind) => promoted.push([id, kind]) };
  const proc = createProc(cache);
  proc.pipelines.set(9, { label: 'p9' });
  proc.record(9);
  assert.equal(releaseGuestPipeline(proc, 'render', 9), true);
  assert.equal(requestRebuild(proc, 9), true);
  assert.equal(requestRebuild(proc, 9), false, 'one rebuild per release');
  assert.equal(isReleased(proc, 9), true, 'still pending until the packet loop ends');
  assert.equal(proc.dispatched.length, 0);
  await tick();
  assert.deepEqual(proc.dispatched, [{ op: 24, id: 9, bytes: 8, replaying: true }], 'not recorded again in the replay log');
  assert.equal(proc._replayingResources, false);
  assert.deepEqual(promoted, [[9, 'render']]);
  assert.equal(isReleased(proc, 9), false);
});
