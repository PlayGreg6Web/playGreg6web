import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { createWatchdog, DEFAULT_BROWSER_MEGA_HOLD_TIMEOUT_MS } = require('../web/workers/async_pipeline_watchdog.js');
const { LazyPsoPolicy } = require('../web/workers/lazy_pso_compile.js');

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
    get pending() {
      return timers.size;
    },
  };
}

function createManualDevice() {
  const pending = [];
  return {
    pending,
    createComputePipelineAsync(desc) {
      return new Promise((resolve, reject) => {
        pending.push({ kind: 'compute', desc, resolve, reject });
      });
    },
    createRenderPipelineAsync(desc) {
      return new Promise((resolve, reject) => {
        pending.push({ kind: 'render', desc, resolve, reject });
      });
    },
  };
}

test('mega-hold watchdog releases stalled mega slot after timeout and still caches late completion without double-release', async () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const logs = [];
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 3,
    megaComputeWgslBytes: 256 * 1024,
    megaHoldTimeoutMs: 30000,
    setTimeoutFn: timers.setTimeoutFn,
    clearTimeoutFn: timers.clearTimeoutFn,
    nowFn: timers.now,
    logger: {
      warn: (msg, detail) => logs.push({ msg, detail }),
      debug: () => {},
      info: () => {},
    },
  });

  const megaMod = { __pg6Shader: { hash: '0x346266c48db34018', bytes: 1345244 } };
  const smallMod = { __pg6Shader: { hash: '0x1111111111111111', bytes: 8192 } };

  const pMega = cache.compileComputePipeline(100, { layout: 'auto', compute: { module: megaMod, entryPoint: 'cs_main' } }, { drawn: true });
  const pSmall1 = cache.compileComputePipeline(101, { layout: 'auto', compute: { module: smallMod, entryPoint: 'cs_main' } }, { drawn: true });
  const pSmall2 = cache.compileComputePipeline(102, { layout: 'auto', compute: { module: smallMod, entryPoint: 'cs_main' } }, { drawn: true });

  // Before timeout: mega holds exclusive slot, small1 & small2 wait.
  assert.equal(device.pending.length, 1);
  assert.equal(cache._inFlight, 1);
  assert.equal(cache._megaInFlight, 1);
  assert.equal(cache._queue.length, 2);

  // Advance 29s: still holding.
  timers.advance(29000);
  assert.equal(device.pending.length, 1);
  assert.equal(cache._megaInFlight, 1);

  // Advance past 30s timeout: watchdog releases mega slot and pumps small1 & small2 immediately!
  timers.advance(1000);
  assert.equal(cache._watchdog.holdTimeouts, 1);
  assert.equal(logs.length, 1);
  assert.match(logs[0].msg, /mega hold timeout/);
  assert.equal(logs[0].detail.id, 100);
  assert.equal(logs[0].detail.phase, 'device');
  assert.equal(logs[0].detail.shaders, 'cs=0x346266c48db34018:1345244');
  assert.equal(device.pending.length, 3, 'both queued small pipelines launch immediately after watchdog release');
  assert.equal(cache._megaInFlight, 0);
  assert.equal(cache._inFlight, 2);

  // Resolve small1 & small2 first.
  device.pending[1].resolve({ tag: 'small1' });
  device.pending[2].resolve({ tag: 'small2' });
  const r1 = await pSmall1;
  const r2 = await pSmall2;
  assert.equal(r1.status, 'ready');
  assert.equal(r2.status, 'ready');
  assert.equal(cache._inFlight, 0);

  // Later, the slow mega pipeline finally resolves: must still become READY without driving _inFlight negative.
  device.pending[0].resolve({ tag: 'mega' });
  const rMega = await pMega;
  assert.equal(rMega.status, 'ready');
  assert.equal(rMega.pipeline.tag, 'mega');
  assert.equal(cache._inFlight, 0);
  assert.equal(cache._megaInFlight, 0);
  assert.equal(cache._watchdog.activeCount, 0);
});

test('watchdog formats active in-flight jobs for LazyPsoPolicy [pso_compile] logs', () => {
  const timers = createFakeTimers();
  const device = createManualDevice();
  const lines = [];
  const policy = new LazyPsoPolicy({
    enabled: true,
    logIntervalMs: 1,
    now: timers.now,
    logger: { log: (s) => lines.push(s) },
  });
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 3,
    megaComputeWgslBytes: 256 * 1024,
    megaHoldTimeoutMs: DEFAULT_BROWSER_MEGA_HOLD_TIMEOUT_MS,
    lazyPsoPolicy: policy,
    setTimeoutFn: timers.setTimeoutFn,
    clearTimeoutFn: timers.clearTimeoutFn,
    nowFn: timers.now,
  });

  const megaMod = { __pg6Shader: { hash: '0xdeadbeef00000001', bytes: 900000 } };
  cache.compileComputePipeline(77, { layout: 'auto', compute: { module: megaMod, entryPoint: 'cs_main' } }, { drawn: true });
  timers.advance(5000);
  policy.observe(cache);

  assert.equal(lines.length, 1);
  assert.match(lines[0], /active=\[77\(compute,mega,device,5000ms,cs=0xdeadbeef00000001:900000\)\]/);
  cache.destroy();
  assert.equal(timers.pending, 0);
});

test('createWatchdog with disabled timeout (0) never arms timers but still tracks active jobs', () => {
  const timers = createFakeTimers();
  const wd = createWatchdog({ megaHoldTimeoutMs: 0 }, timers.setTimeoutFn, timers.clearTimeoutFn, timers.now);
  const job = { ownerId: 1, kind: 'compute', isMegaShader: true, startedAtMs: 0, wgslBytes: 500000, shaders: null };
  wd.trackStart({ generation: 0 }, job);
  assert.equal(timers.pending, 0);
  assert.equal(wd.activeCount, 1);
  wd.trackEnd(job);
  assert.equal(wd.activeCount, 0);
});
