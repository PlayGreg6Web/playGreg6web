// Lazy PSO compile policy (#2419): web/workers/lazy_pso_compile.js + its AsyncPipelineCache hooks.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const {
  DEFAULT_DEMAND_SLOTS,
  DEFAULT_IDLE_MS,
  resolveDemandSlots,
  LazyPsoPolicy,
  applyLazyPsoCompile,
} = require('../web/workers/lazy_pso_compile.js');
const { applyWorkerAsyncCachePacing } = require('../web/workers/compile_concurrency_gate.js');
const { parseBooleanQueryFlag } = await import('../web/bootstrap/config_and_urls.js');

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

function createClock() {
  const clock = { now: 1000, timers: [] };
  clock.setTimeoutFn = (fn, ms) => {
    clock.timers.push({ fn, ms });
    return clock.timers.length;
  };
  clock.fire = () => {
    const pending = clock.timers.splice(0);
    for (const t of pending) t.fn();
  };
  return clock;
}

async function settle(device, label) {
  const call = device.calls.find((c) => c.label === label);
  assert.ok(call, `${label} was started`);
  call.resolve();
  await tick();
  await tick();
}

test('lazyPso option -> DEMAND slot count (default on when omitted; explicit false/0/off disables)', () => {
  assert.equal(resolveDemandSlots(undefined), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots(null), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots(false), 0);
  assert.equal(resolveDemandSlots(0), 0);
  assert.equal(resolveDemandSlots('0'), 0);
  assert.equal(resolveDemandSlots('false'), 0);
  assert.equal(resolveDemandSlots('off'), 0);
  assert.equal(resolveDemandSlots('no'), 0);
  assert.equal(resolveDemandSlots(''), 0);
  assert.equal(resolveDemandSlots(true), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots('1'), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots(1), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots('on'), DEFAULT_DEMAND_SLOTS);
  assert.equal(resolveDemandSlots(2), 2);
  assert.equal(resolveDemandSlots('4'), 4);
  assert.equal(resolveDemandSlots(9), 4);
});

test('applyLazyPsoCompile: default ON in browser (3 DEMAND slots), opt-out via false/0/off, eager default in Node', () => {
  // Node default (unset) stays eager/synchronous to match compile_concurrency_gate browser-only pacing.
  const nodeUnset = applyLazyPsoCompile({}, {}, { isBrowser: false });
  assert.equal(nodeUnset.lazyPsoPolicy, undefined);
  assert.equal(applyLazyPsoCompile({}, { lazyPso: false }, { isBrowser: false }).lazyPsoPolicy, undefined);
  assert.equal(applyLazyPsoCompile({}, { lazyPso: 0 }, { isBrowser: false }).lazyPsoPolicy, undefined);

  // Browser default (omitted): enabled with DEFAULT_DEMAND_SLOTS (3) and speculative concurrency 1.
  const browserDefault = applyLazyPsoCompile({ maxConcurrent: 1 }, {}, { isBrowser: true });
  assert.equal(browserDefault.lazyPsoPolicy.enabled, true, 'browser default: lazy PSO policy enabled');
  assert.equal(browserDefault.maxConcurrent, DEFAULT_DEMAND_SLOTS);
  assert.equal(browserDefault.maxConcurrentCompiles, DEFAULT_DEMAND_SLOTS);
  assert.equal(browserDefault.maxSpeculativeConcurrent, 1);
  assert.equal(browserDefault.lazyPsoPolicy.idleMs, DEFAULT_IDLE_MS);

  // Browser explicit opt-out (?lazyPso=0 / ?lazyPso=false / ?lazyPso=off): logging-only policy, keeps maxConcurrent.
  for (const offVal of [false, 0, '0', 'false', 'off']) {
    const browserOff = applyLazyPsoCompile({ maxConcurrent: 1 }, { lazyPso: offVal }, { isBrowser: true });
    assert.equal(browserOff.lazyPsoPolicy.enabled, false, `browser opt-out with ${JSON.stringify(offVal)}`);
    assert.equal(browserOff.maxConcurrent, 1);
    assert.equal(browserOff.maxSpeculativeConcurrent, undefined);
  }

  // Explicit opt-in / slot count in browser.
  const on = applyLazyPsoCompile({ maxConcurrent: 1, maxSpeculativeConcurrent: 1 }, { lazyPso: true }, { isBrowser: true });
  assert.equal(on.lazyPsoPolicy.enabled, true);
  assert.equal(on.maxConcurrent, DEFAULT_DEMAND_SLOTS);
  assert.equal(on.maxConcurrentCompiles, DEFAULT_DEMAND_SLOTS);
  assert.equal(on.maxSpeculativeConcurrent, 1);
  assert.equal(on.lazyPsoPolicy.idleMs, DEFAULT_IDLE_MS);

  const explicit = applyLazyPsoCompile({ maxConcurrent: 1 }, { lazyPso: 2 }, { isBrowser: true, hasExplicitConcurrency: true });
  assert.equal(explicit.maxConcurrent, 1);

  // The worker glue goes through compile_concurrency_gate.applyWorkerAsyncCachePacing.
  const viaGate = applyWorkerAsyncCachePacing({}, { lazyPso: 2 });
  assert.equal(viaGate.lazyPsoPolicy.enabled, true);
  assert.equal(viaGate.maxConcurrent, 2);
  assert.equal(applyWorkerAsyncCachePacing({}, {}).lazyPsoPolicy, undefined);
  assert.equal(applyWorkerAsyncCachePacing({}, { lazyPso: false }).lazyPsoPolicy, undefined);
});

test('LazyPsoPolicy defaults enabled=true and ?lazyPso=0 / ?lazyPso=false query flags disable cleanly', () => {
  const defaultPolicy = new LazyPsoPolicy({ logger: null });
  assert.equal(defaultPolicy.enabled, true);
  const disabledPolicy = new LazyPsoPolicy({ enabled: false, logger: null });
  assert.equal(disabledPolicy.enabled, false);

  // Mirror app_bootstrap.js URL query parsing -> loader.js forwarding -> applyLazyPsoCompile.
  for (const qs of ['?lazyPso=0', '?lazyPso=false', '?lazyPso=off']) {
    const params = new URLSearchParams(qs.slice(1));
    const v = params.get('lazyPso');
    const parsed = /^[2-4]$/.test(v) ? Number(v) : parseBooleanQueryFlag(v);
    assert.equal(parsed, false, `${qs} parses to boolean false`);
    const opts = applyLazyPsoCompile({ maxConcurrent: 1 }, { lazyPso: parsed }, { isBrowser: true });
    assert.equal(opts.lazyPsoPolicy.enabled, false, `${qs} cleanly disables LazyPsoPolicy in browser`);
    assert.equal(opts.maxConcurrent, 1);
  }

  // Omitted query parameter -> undefined -> enabled by default with 3 DEMAND slots.
  const omitted = applyLazyPsoCompile({ maxConcurrent: 1 }, { lazyPso: undefined }, { isBrowser: true });
  assert.equal(omitted.lazyPsoPolicy.enabled, true);
  assert.equal(omitted.maxConcurrent, DEFAULT_DEMAND_SLOTS);
});

test('lazy_pso_compile.js works in classic Web Worker importScripts global scope without lexical collisions', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'web', 'workers', 'lazy_pso_compile.js'), 'utf8');
  const sandbox = { console, Math, Number, Object, String, Boolean };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox);
  vm.runInContext(src, sandbox); // repeated importScripts must not throw
  assert.equal(typeof sandbox.PlayGta6LazyPsoCompile.resolveDemandSlots, 'function');
  assert.equal(sandbox.PlayGta6LazyPsoCompile.resolveDemandSlots(undefined), DEFAULT_DEMAND_SLOTS);
  assert.equal(sandbox.PlayGta6LazyPsoCompile.resolveDemandSlots(0), 0);
});

test('lazy policy: created PSOs wait, DEMAND compiles run 3-wide, speculative fills in one at a time after the idle window', async () => {
  const device = createManualDevice();
  const clock = createClock();
  const policy = new LazyPsoPolicy({
    enabled: true,
    idleMs: 1000,
    now: () => clock.now,
    setTimeoutFn: clock.setTimeoutFn,
    logger: null,
  });
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 3,
    maxSpeculativeConcurrent: 1,
    lazyPsoPolicy: policy,
    nowFn: () => clock.now,
  });
  assert.equal(cache.isAtCapacity(), true, 'creation always records (deferred descriptor) while lazy');

  const done = [];
  for (let i = 0; i < 5; i += 1) done.push(cache.compileRenderPipeline(`pso_${i}`, { label: `pso_${i}` }));
  // Nothing was demanded yet, so the idle queue fills in one speculative compile.
  assert.deepEqual(device.calls.map((c) => c.label), ['pso_0']);

  // Draws need pso_3 and pso_4 and a brand-new pipeline: DEMAND gets the two free slots right away.
  assert.equal(cache.promoteOnDraw('pso_3'), true);
  assert.equal(cache.promoteOnDraw('pso_4'), true);
  done.push(cache.compileOnDraw('draw_5', { label: 'draw_5' }));
  assert.deepEqual(device.calls.map((c) => c.label), ['pso_0', 'pso_3', 'pso_4']);
  assert.equal(policy.isDemandBusy(cache), true);

  // The speculative compile finishing hands its slot to the queued DEMAND job, not to pso_1.
  await settle(device, 'pso_0');
  assert.deepEqual(device.calls.map((c) => c.label), ['pso_0', 'pso_3', 'pso_4', 'draw_5']);

  await settle(device, 'pso_3');
  await settle(device, 'pso_4');
  await settle(device, 'draw_5');
  // DEMAND just ended: pso_1 / pso_2 stay recorded until the idle window passes.
  assert.equal(device.calls.length, 4);
  assert.equal(policy.isDemandBusy(cache), false, 'held speculative PSOs are not title work for the warm list');
  assert.equal(clock.timers.length, 1);
  assert.equal(clock.timers[0].ms, 1000);

  clock.now += 1000;
  clock.fire();
  assert.deepEqual(device.calls.map((c) => c.label).slice(4), ['pso_1'], 'one speculative compile at a time');
  await settle(device, 'pso_1');
  assert.deepEqual(device.calls.map((c) => c.label).slice(4), ['pso_1', 'pso_2']);
  await settle(device, 'pso_2');

  const results = await Promise.all(done);
  assert.ok(results.every((r) => r.status === 'ready'));
  const stats = cache.getTelemetry().lazyPso;
  assert.equal(stats.enabled, true);
  assert.ok(stats.peakDemandInFlight >= 2, "sampled at pump entry");
  assert.ok(stats.holds > 0);
  assert.equal(stats.wakes, 1);
});

test('lazy policy off: eager order unchanged; observe() logs a throttled [pso_compile] line', async () => {
  const device = createManualDevice();
  const clock = createClock();
  const lines = [];
  const policy = new LazyPsoPolicy({
    enabled: false,
    logIntervalMs: 15000,
    now: () => clock.now,
    setTimeoutFn: clock.setTimeoutFn,
    logger: { log: (line) => lines.push(line) },
  });
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1, lazyPsoPolicy: policy, nowFn: () => clock.now });
  assert.equal(cache.isAtCapacity(), false);
  const done = [];
  for (let i = 0; i < 3; i += 1) done.push(cache.compileRenderPipeline(`e_${i}`, { label: `e_${i}` }));
  clock.now += 20000;
  for (let i = 0; i < 3; i += 1) await settle(device, `e_${i}`);
  await Promise.all(done);
  assert.deepEqual(device.calls.map((c) => c.label), ['e_0', 'e_1', 'e_2']);
  assert.equal(clock.timers.length, 0);
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^\[pso_compile\] mode=eager slots=1 queued=\d+ demandQueued=0 .*peakQueued=2 /);
});
