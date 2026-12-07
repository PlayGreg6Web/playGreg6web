// #2419 compile backlog opt-ins: ?compileSlots=N and ?coldExit=demand (web/workers/lazy_pso_compile.js),
// driven with synthetic request streams through AsyncPipelineCache and the submit-chunk cold check.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { LazyPsoPolicy, applyLazyPsoCompile, resolveCompileSlots, MAX_COMPILE_SLOTS } = require('../web/workers/lazy_pso_compile.js');
const { isProcessorColdCompileActive } = require('../web/workers/wgpu_pass_perf_helpers.js');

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

// A browser-shaped cache built through the same option glue as the worker.
function createCache(options) {
  const device = createManualDevice();
  const clock = { now: 1000 };
  const asyncCacheOpts = applyLazyPsoCompile({ device, maxSpeculativeConcurrent: undefined }, { ...options, now: () => clock.now }, { isBrowser: true });
  asyncCacheOpts.lazyPsoPolicy._logger = null;
  asyncCacheOpts.lazyPsoPolicy._setTimeoutFn = () => 0;
  const cache = new AsyncPipelineCache({ ...asyncCacheOpts, nowFn: () => clock.now });
  return { device, cache, clock, policy: asyncCacheOpts.lazyPsoPolicy };
}

test('compileSlots: parsed 1..8, unset/invalid keeps the current cap, explicit concurrency wins', () => {
  assert.equal(MAX_COMPILE_SLOTS, 8);
  assert.equal(resolveCompileSlots(6), 6);
  assert.equal(resolveCompileSlots('5'), 5);
  assert.equal(resolveCompileSlots(12), 8);
  for (const v of [undefined, null, 0, -1, 2.5, '', 'x', true]) assert.equal(resolveCompileSlots(v), 0, String(v));

  const today = applyLazyPsoCompile({}, {}, { isBrowser: true });
  assert.equal(today.maxConcurrentCompiles, 3, 'default unchanged');
  assert.equal(today.lazyPsoPolicy.demandColdExit, false, 'cold exit default unchanged');
  const six = applyLazyPsoCompile({}, { compileSlots: 6 }, { isBrowser: true });
  assert.equal(six.maxConcurrentCompiles, 6);
  assert.equal(six.maxConcurrent, 6);
  assert.equal(six.maxSpeculativeConcurrent, 1, 'extra slots go to DEMAND compiles');
  const lazyOff = applyLazyPsoCompile({}, { lazyPso: false, compileSlots: 5 }, { isBrowser: true });
  assert.equal(lazyOff.maxConcurrentCompiles, 5, 'also applies with lazy PSO off');
  const explicit = applyLazyPsoCompile({ maxConcurrentCompiles: 2 }, { compileSlots: 6 }, { isBrowser: true, hasExplicitConcurrency: true });
  assert.equal(explicit.maxConcurrentCompiles, 2);
});

test('slot limit: 6 slots run 6 DEMAND compiles at once, the 7th waits for a free slot', async () => {
  const { device, cache } = createCache({ compileSlots: 6 });
  const done = [];
  for (let i = 0; i < 8; i += 1) done.push(cache.compileOnDraw(`draw_${i}`, { label: `draw_${i}` }));
  assert.equal(device.calls.length, 6);
  await settle(device, 'draw_0');
  assert.equal(device.calls.length, 7);
  assert.equal(device.calls[6].label, 'draw_6');
  for (let i = 1; i < 8; i += 1) await settle(device, `draw_${i}`);
  assert.ok((await Promise.all(done)).every((r) => r.status === 'ready'));
});

test('priority: pipelines a draw needs start before an older speculative backlog', async () => {
  const { device, cache } = createCache({ compileSlots: 4 });
  for (let i = 0; i < 20; i += 1) cache.compileRenderPipeline(`spec_${i}`, { label: `spec_${i}` });
  assert.deepEqual(device.calls.map((c) => c.label), ['spec_0'], 'speculative stays one at a time');
  cache.compileOnDraw('draw_a', { label: 'draw_a' });
  assert.equal(cache.promoteOnDraw('spec_15'), true);
  cache.compileOnDraw('draw_b', { label: 'draw_b' });
  assert.deepEqual(device.calls.map((c) => c.label), ['spec_0', 'draw_a', 'spec_15', 'draw_b']);
  await settle(device, 'spec_0');
  assert.equal(device.calls.length, 4, 'freed speculative slot is held while DEMAND compiles run');
});

test('dedup: identical queued and in-flight requests compile once', async () => {
  const { device, cache } = createCache({ compileSlots: 6 });
  const a = cache.compileOnDraw('pso_a', { label: 'same' }, { dedupeKey: 'layout1|cs7' });
  const b = cache.compileOnDraw('pso_b', { label: 'same' }, { dedupeKey: 'layout1|cs7' });
  assert.equal(device.calls.length, 1);
  await settle(device, 'same');
  const [ra, rb] = await Promise.all([a, b]);
  assert.equal(ra.status, 'ready');
  assert.equal(rb.status, 'ready');
  assert.equal(device.calls.length, 1);
});

test('coldExit=demand: a held speculative backlog alone no longer keeps submit chunking cold', async () => {
  for (const coldExit of [undefined, 'demand']) {
    const { device, cache, policy } = createCache({ compileSlots: 4, coldExit });
    const processor = { asyncPipelineCache: cache };
    assert.equal(policy.demandColdExit, coldExit === 'demand');
    for (let i = 0; i < 30; i += 1) cache.compileRenderPipeline(`spec_${i}`, { label: `spec_${i}` });
    cache.compileOnDraw('draw_a', { label: 'draw_a' });
    assert.equal(isProcessorColdCompileActive(processor), true, 'DEMAND in flight -> cold in both modes');

    await settle(device, 'draw_a');
    await settle(device, 'spec_0');
    assert.ok(cache._queue.length > 0, 'speculative backlog still queued');
    assert.equal(cache._inFlight, 0, 'speculative held by the idle window');
    assert.equal(isProcessorColdCompileActive(processor), coldExit !== 'demand');

    // A new draw needing a queued pipeline makes it cold again.
    cache.promoteOnDraw('spec_9');
    assert.equal(isProcessorColdCompileActive(processor), true);
  }
});
