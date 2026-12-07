import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const slotPolicy = require('../web/workers/async_pipeline_slot_policy.js');
const { applyWorkerAsyncCachePacing } = require('../web/workers/compile_concurrency_gate.js');

const MEGA_BYTES = 300 * 1024;

function createFakeTimers() {
  let now = 0;
  let nextId = 1;
  const timers = new Map();
  return {
    now: () => now,
    advance(ms) {
      now += ms;
      for (const [id, entry] of Array.from(timers.entries())) {
        if (entry.at <= now) {
          timers.delete(id);
          entry.fn();
        }
      }
    },
    setTimeoutFn(fn, delay) {
      const id = nextId++;
      timers.set(id, { fn, at: now + Math.max(0, delay) });
      return id;
    },
    clearTimeoutFn(id) {
      timers.delete(id);
    },
  };
}

function createManualDevice() {
  const pending = [];
  const make = (kind) => (desc) => new Promise((resolve, reject) => pending.push({ kind, desc, resolve, reject }));
  return { pending, createComputePipelineAsync: make('compute'), createRenderPipelineAsync: make('render') };
}

const flush = () => new Promise((r) => setImmediate(r));

function makeCache(timers, device, policyOpts, extra = {}) {
  return new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 3,
    megaComputeWgslBytes: 256 * 1024,
    setTimeoutFn: timers.setTimeoutFn,
    clearTimeoutFn: timers.clearTimeoutFn,
    nowFn: timers.now,
    slotPolicy: policyOpts === null ? null : { attach: slotPolicy.attach, options: policyOpts },
    ...extra,
  });
}

let nextModule = 1;
function compute(cache, id, bytes = 4096, opts = { drawn: true }) {
  const module = { __pg6Shader: { hash: `0x${(nextModule++).toString(16)}`, bytes } };
  return cache.compileComputePipeline(id, { layout: 'auto', compute: { module, entryPoint: 'cs_main' } }, opts);
}

function isMegaDesc(p) {
  return p.desc.compute.module.__pg6Shader.bytes >= 256 * 1024;
}

async function settle(device, pick = 0) {
  const [p] = device.pending.splice(pick, 1);
  p.resolve({});
  await flush();
  return p;
}

test('legacy: a mega compile waits for idle slots and then runs alone', () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, null);
  compute(cache, 1, MEGA_BYTES);
  for (let i = 2; i <= 5; i += 1) compute(cache, i);
  assert.equal(device.pending.length, 1);
  assert.equal(cache._megaInFlight, 1);
  assert.equal(cache.isAtCapacity(), true);
});

test('mega lane: small compiles keep the other slots while a mega compiles; one mega at a time', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 3 });
  compute(cache, 1, MEGA_BYTES);
  compute(cache, 2, MEGA_BYTES);
  for (let i = 3; i <= 8; i += 1) compute(cache, i);
  assert.equal(cache._megaInFlight, 1);
  assert.equal(device.pending.length, 3, 'mega + 2 small in flight');
  assert.equal(device.pending.filter(isMegaDesc).length, 1, 'second mega waits for the lane');
  const firstSmall = device.pending.findIndex((p) => !isMegaDesc(p));
  await settle(device, firstSmall);
  assert.equal(device.pending.length, 3);
  assert.equal(device.pending.filter(isMegaDesc).length, 1);
  assert.equal(cache.getStats().inFlight, 3);
});

test('mega lane closes once a mega has compiled for megaSoloAfterMs (old exclusive rule)', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 3, megaSoloAfterMs: 10000 });
  compute(cache, 1, MEGA_BYTES);
  for (let i = 2; i <= 8; i += 1) compute(cache, i);
  assert.equal(device.pending.length, 3);
  timers.advance(10001);
  assert.equal(cache._slotPolicy.megaLane, false);
  await settle(device, device.pending.findIndex((p) => !isMegaDesc(p)));
  assert.equal(device.pending.length, 2, 'no new start next to a long mega');
  assert.equal(cache.isAtCapacity(), true);
  await settle(device, device.pending.findIndex(isMegaDesc));
  assert.equal(device.pending.length, 3, 'slots refill once the mega is done');
});

test('adaptive slots: raise while device latency stays low, lower when it grows, never below base', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 5, windowJobs: 4, minBacklogPerSlot: 2 });
  for (let i = 1; i <= 200; i += 1) compute(cache, i);
  assert.equal(cache._concurrencyLimit, 3);
  for (let i = 0; i < 8; i += 1) {
    timers.advance(100);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 5);
  assert.equal(device.pending.length, 5);
  for (let i = 0; i < 12; i += 1) {
    timers.advance(1500);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 3);
  const s = cache._slotPolicy.snapshot();
  assert.equal(s.counters.raises, 2);
  assert.equal(s.counters.lowers, 2);
  assert.equal(s.counters.peakLimit, 5);
});

test('no raise without a backlog', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 5, windowJobs: 4, minBacklogPerSlot: 4 });
  for (let i = 1; i <= 8; i += 1) compute(cache, i);
  for (let i = 0; i < 4; i += 1) {
    timers.advance(50);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 3);
});

test('hang signal: a compile over hangRiskMs drops to the base limit and closes the mega lane for the cooldown', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 5, windowJobs: 4, minBacklogPerSlot: 2, cooldownMs: 60000 });
  for (let i = 1; i <= 100; i += 1) compute(cache, i);
  for (let i = 0; i < 4; i += 1) {
    timers.advance(100);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 4);
  timers.advance(11000);
  await settle(device);
  assert.equal(cache._concurrencyLimit, 3);
  assert.equal(cache._slotPolicy.megaLane, false);
  assert.equal(cache._slotPolicy.counters.hangBackoffs, 1);
  for (let i = 0; i < 8; i += 1) {
    timers.advance(100);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 3, 'no raise during the cooldown');
  timers.advance(60000);
  assert.equal(cache._slotPolicy.megaLane, true);
});

test('a watchdog mega hold timeout is a hang signal', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 3, hangRiskMs: 1e9 }, { megaHoldTimeoutMs: 30000 });
  compute(cache, 1, MEGA_BYTES);
  for (let i = 2; i <= 6; i += 1) compute(cache, i);
  timers.advance(30001);
  assert.equal(cache._watchdog.holdTimeouts, 1);
  await settle(device, device.pending.findIndex((p) => !isMegaDesc(p)));
  assert.equal(cache._slotPolicy.counters.hangBackoffs, 1);
  assert.equal(cache._slotPolicy.megaLane, false);
});

test('device loss: after a cache reset the policy stays at the base limit with no mega lane', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 5, windowJobs: 4, minBacklogPerSlot: 2 });
  for (let i = 1; i <= 100; i += 1) compute(cache, i);
  for (let i = 0; i < 4; i += 1) {
    timers.advance(100);
    await settle(device);
  }
  assert.equal(cache._concurrencyLimit, 4);
  const device2 = createManualDevice();
  cache.reset(device2);
  assert.equal(cache._concurrencyLimit, 3);
  assert.equal(cache._slotPolicy.megaLane, false);
  compute(cache, 500, MEGA_BYTES);
  compute(cache, 501);
  assert.equal(device2.pending.length, 1, 'legacy exclusive mega after a device loss');
});

test('aged demand bounds the readback defer at agedDeferMs instead of maxDeferStartMs', () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const opts = { shouldDeferStart: () => true, maxDeferStartMs: 250, deferStartRetryMs: 10 };
  const legacy = makeCache(timers, device, null, opts);
  const cache = makeCache(timers, device, { maxLimit: 3, agedDemandMs: 2000, agedDeferMs: 50 }, opts);
  compute(legacy, 1);
  compute(cache, 2);
  timers.advance(60);
  assert.equal(device.pending.length, 0, 'fresh demand still waits for the readback defer');
  // Age the demand jobs past 2 s with the predicate stuck: both bounds have expired by now.
  timers.advance(250);
  assert.equal(device.pending.length, 2);
  compute(legacy, 3);
  compute(cache, 4);
  compute(legacy, 5);
  compute(cache, 6);
  timers.advance(2000);
  const before = device.pending.length;
  compute(legacy, 7);
  compute(cache, 8);
  timers.advance(60);
  // Only the policy cache cut the defer short (aged demand at 50 ms); legacy waits the full 250 ms.
  assert.ok(cache._slotPolicy.counters.agedDeferBounds > 0);
  assert.ok(device.pending.length >= before);
});

test('occupancy: legacy mega time is charged as solo and idle-by-mega; latency is bucketed by device concurrency', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { enabled: false });
  compute(cache, 1, MEGA_BYTES);
  for (let i = 2; i <= 6; i += 1) compute(cache, i);
  timers.advance(2000);
  await settle(device);
  assert.equal(device.pending.length, 3);
  timers.advance(300);
  await settle(device);
  timers.advance(100);
  const s = cache._slotPolicy.snapshot(true);
  assert.equal(s.enabled, false);
  assert.equal(s.megaSoloMs, 2000);
  assert.equal(s.idleSlotMs.mega, 4000, '2 idle slots x 2 s behind the mega');
  assert.equal(s.lat[0].n, 2, 'the mega and the first small were each issued alone');
  assert.equal(s.lat[0].p95, 2000);
  assert.equal(s.lat[2].n, 0);
  assert.equal(s.done, 2);
  const line = slotPolicy.formatFragment(s);
  assert.match(line, /^occ\{policy=0 limit=3 lane=0 /);
  assert.match(line, /lat@inflight=1:2:2000\/2000,2:0:0\/0,3:0:0\/0/);
  assert.equal(cache._slotPolicy.snapshot().done, 0, 'snapshot(true) starts a new interval');
});

test('compile gate attaches the policy in the browser path only, and slotPolicy:false opts out', () => {
  const node = applyWorkerAsyncCachePacing({}, {}, null);
  assert.equal(node.slotPolicy, undefined);
  const explicit = applyWorkerAsyncCachePacing({}, { slotPolicy: { maxLimit: 4 } }, null);
  assert.equal(typeof explicit.slotPolicy.attach, 'function');
  assert.equal(explicit.slotPolicy.options.maxLimit, 4);
  const off = applyWorkerAsyncCachePacing({}, { slotPolicy: false }, null);
  assert.equal(off.slotPolicy, undefined);
});

test('enabled follows DEFAULTS unless the options say otherwise', () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  assert.equal(makeCache(timers, device, {})._slotPolicy.cfg.enabled, slotPolicy.DEFAULTS.enabled);
  assert.equal(makeCache(timers, device, { enabled: false })._slotPolicy.cfg.enabled, false);
});

test('the mega lane only closes for a mega that still holds its slot', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 3, megaSoloAfterMs: 10000, hangRiskMs: 1e9 });
  compute(cache, 1, MEGA_BYTES);
  for (let i = 2; i <= 8; i += 1) compute(cache, i);
  timers.advance(10001);
  assert.equal(cache._slotPolicy.megaLane, false);
  await settle(device, device.pending.findIndex(isMegaDesc));
  timers.advance(20000);
  assert.equal(cache._megaInFlight, 0);
  assert.equal(cache._slotPolicy.megaLane, true);
});

test('mega lane launches a bypass-bounded critical mega alongside a running non-mega while swapchain targets still preempt', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const cache = makeCache(timers, device, { maxLimit: 3 }, { maxConcurrentCompiles: 2, megaShaderWgslBytes: 256 * 1024 });
  const render = (id, bytes, opts = { drawn: true }) => {
    const module = { __pg6Shader: { hash: `0x${(nextModule++).toString(16)}`, bytes } };
    const desc = { layout: 'auto', vertex: { module, entryPoint: 'vs_main' }, fragment: { module, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] }, depthStencil: { format: 'depth32float' } };
    return cache.compileRenderPipeline(id, desc, opts);
  };
  const isRenderMega = (p) => p.kind === 'render' && p.desc.vertex.module.__pg6Shader.bytes >= 256 * 1024;
  // Fill both slots with small non-mega compute jobs.
  compute(cache, 1, 1024);
  compute(cache, 2, 1024);
  assert.equal(device.pending.length, 2);
  // Queue a swapchain target (priority 140), a non-swapchain small render (priority 120),
  // and a critical render mega (priority 100), with bypass bound already reached.
  render(3, 1024, { drawn: true, swapchainTarget: true });
  render(4, 1024, { drawn: true });
  render(5, MEGA_BYTES, { drawn: true });
  cache._criticalMegaBypasses = cache._maxCriticalMegaBypasses;
  // First open slot must still go to the swapchain target (#3287).
  await settle(device, 0);
  assert.equal(device.pending.length, 2);
  assert.equal(device.pending.filter(isRenderMega).length, 0);
  // Next open slot (with 1 non-mega still in flight) runs the critical mega in the mega lane ahead of the non-swapchain small render.
  await settle(device, 0);
  assert.equal(device.pending.length, 2);
  assert.equal(device.pending.filter(isRenderMega).length, 1);
});
