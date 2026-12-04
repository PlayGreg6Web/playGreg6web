// Unit tests for the 3 interlocking Iter 69 starvation fixes:
//   1. RingDrainSlicer periodic setTimeout(0) yield + counter reset + settleBefore/dispose cleanup
//   2. AsyncPipelineCache full concurrency slot launch on maxDeferStartMs expiry with stuck shouldDeferStart
//   3. io_worker / io_range_cache default maxConcurrentSlabFetches === 4 (< 6 HTTP/1.1 per-origin cap)
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const {
  RingDrainSlicer,
  install,
  resolveTimerYieldEvery,
  DEFAULT_TIMER_YIELD_EVERY,
} = require('../web/workers/ring_drain_slicer.js');
const { AsyncPipelineCache, PIPELINE_STATUS } = require('../web/workers/async_pipeline_cache.js');
const ioWorker = require('../web/workers/io_worker.js');
const ioRangeCache = require('../web/workers/io_range_cache.js');

function createManualDevice(labelPrefix = 'dev') {
  const calls = [];
  const makeAsync = (kind) => (descriptor) =>
    new Promise((resolve, reject) => {
      const entry = {
        kind,
        descriptor,
        resolved: false,
        resolve: (pipe) => {
          entry.resolved = true;
          resolve(pipe || { __kind: kind, label: descriptor?.label || `${labelPrefix}-${calls.length}` });
        },
        reject: (err) => {
          entry.resolved = true;
          reject(err);
        },
      };
      calls.push(entry);
    });
  return {
    calls,
    createRenderPipelineAsync: makeAsync('render'),
    createComputePipelineAsync: makeAsync('compute'),
  };
}

function tick() {
  return new Promise((resolve) => setImmediate(resolve));
}

function createFakeTimers() {
  let nextId = 1;
  const active = new Map();
  const scheduled = [];
  const cleared = [];
  return {
    scheduled,
    cleared,
    active,
    setTimeoutFn(fn, ms) {
      if (this !== undefined && this !== globalThis) {
        throw new TypeError('Illegal invocation');
      }
      const id = nextId++;
      const rec = { id, fn, ms, cleared: false };
      active.set(id, rec);
      scheduled.push(rec);
      return id;
    },
    clearTimeoutFn(id) {
      if (this !== undefined && this !== globalThis) {
        throw new TypeError('Illegal invocation');
      }
      cleared.push(id);
      const rec = active.get(id);
      if (rec) {
        rec.cleared = true;
        active.delete(id);
      }
    },
    fireNext() {
      const first = active.entries().next();
      if (first.done) return false;
      const [id, rec] = first.value;
      active.delete(id);
      rec.fn();
      return true;
    },
  };
}

function createMockRing(initialBytes) {
  let bytes = initialBytes;
  return {
    availableBytes: () => bytes,
    setBytes: (n) => {
      bytes = n;
    },
    consume: (n) => {
      const drained = Math.min(bytes, n);
      bytes -= drained;
      return drained;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. RingDrainSlicer periodic setTimeout(0) yield & cleanup
// ---------------------------------------------------------------------------

test('RingDrainSlicer: yields via setTimeout(0) every timerYieldEvery slices under sustained load', () => {
  assert.equal(DEFAULT_TIMER_YIELD_EVERY, 4);
  assert.equal(resolveTimerYieldEvery(undefined), 4);
  assert.equal(resolveTimerYieldEvery(0), 0);
  assert.equal(resolveTimerYieldEvery(false), 0);
  assert.equal(resolveTimerYieldEvery(3), 3);

  const ring = createMockRing(900);
  const channelQueue = [];
  const timers = createFakeTimers();
  const yieldLog = [];
  const proc = { ring, _destroyed: false };
  const slicer = new RingDrainSlicer(proc, 6, {
    timerYieldEvery: 4,
    schedule: (fn) => {
      yieldLog.push('channel');
      channelQueue.push(fn);
    },
    setTimeout: timers.setTimeoutFn,
    clearTimeout: timers.clearTimeoutFn,
  });

  let drains = 0;
  const continueDrain = () => {
    drains += 1;
    const bytesDrained = ring.consume(100);
    slicer.afterDrain({ bytesDrained }, continueDrain);
  };

  // Start initial slice (100 of 900 drained -> 800 remaining).
  continueDrain();
  assert.equal(drains, 1);
  assert.deepEqual(yieldLog, ['channel']);
  assert.equal(timers.scheduled.length, 0);

  // Slices 2 & 3 stay on the fast MessageChannel path (1..3 slices = short burst).
  channelQueue.shift()();
  assert.equal(drains, 2);
  assert.deepEqual(yieldLog, ['channel', 'channel']);
  assert.equal(timers.scheduled.length, 0);

  channelQueue.shift()();
  assert.equal(drains, 3);
  assert.deepEqual(yieldLog, ['channel', 'channel', 'channel']);
  assert.equal(timers.scheduled.length, 0);

  // Slice 4 (4th consecutive cut drain) MUST yield via setTimeout(fn, 0) instead of channel!
  channelQueue.shift()();
  assert.equal(drains, 4);
  assert.equal(channelQueue.length, 0);
  assert.equal(timers.scheduled.length, 1);
  assert.equal(timers.scheduled[0].ms, 0);
  assert.equal(slicer.stats.timerYields, 0);

  // Firing the timer resets _consecutiveChannelYields and starts a fresh 3-channel + 1-timer cycle.
  assert.equal(timers.fireNext(), true);
  assert.equal(drains, 5);
  assert.equal(slicer.stats.timerYields, 1);
  assert.equal(channelQueue.length, 1);
  assert.equal(timers.scheduled.length, 1);

  channelQueue.shift()(); // slice 6 -> channel
  channelQueue.shift()(); // slice 7 -> channel
  channelQueue.shift()(); // slice 8 -> timer #2
  assert.equal(drains, 8);
  assert.equal(timers.scheduled.length, 2);
  assert.equal(timers.scheduled[1].ms, 0);
  assert.equal(channelQueue.length, 0);

  // Firing timer #2 drains the final 100 bytes (ring now empty -> no further schedule).
  assert.equal(timers.fireNext(), true);
  assert.equal(drains, 9);
  assert.equal(ring.availableBytes(), 0);
  assert.equal(slicer.pending, false);
  assert.equal(slicer.stats.yields, 8);
  assert.equal(slicer.stats.timerYields, 2);
  assert.equal(slicer.summary().timerYieldEvery, 4);
});

test('RingDrainSlicer: resets consecutive channel counter when the ring drains empty', () => {
  const ring = createMockRing(300);
  const channelQueue = [];
  const timers = createFakeTimers();
  const proc = { ring, _destroyed: false };
  const slicer = new RingDrainSlicer(proc, 6, {
    timerYieldEvery: 4,
    schedule: (fn) => channelQueue.push(fn),
    setTimeout: timers.setTimeoutFn,
    clearTimeout: timers.clearTimeoutFn,
  });

  const continueDrain = () => {
    const bytesDrained = ring.consume(100);
    slicer.afterDrain({ bytesDrained }, continueDrain);
  };

  // Burst 1: 3 slices (2 channel yields, 3rd slice drains ring empty -> counter resets to 0).
  continueDrain();
  channelQueue.shift()();
  channelQueue.shift()();
  assert.equal(ring.availableBytes(), 0);
  assert.equal(timers.scheduled.length, 0);
  assert.equal(channelQueue.length, 0);

  // Burst 2: another 3 slices should STILL stay on MessageChannel without tripping timer yield.
  ring.setBytes(300);
  continueDrain();
  channelQueue.shift()();
  channelQueue.shift()();
  assert.equal(ring.availableBytes(), 0);
  assert.equal(timers.scheduled.length, 0, 'short bursts separated by empty ring never hit setTimeout');
});

test('RingDrainSlicer: settleBefore cancels pending setTimeout and avoids double-firing on stale ticks', () => {
  const ring = createMockRing(400);
  const channelQueue = [];
  const timers = createFakeTimers();
  const proc = { ring, _destroyed: false };
  const slicer = new RingDrainSlicer(proc, 6, {
    timerYieldEvery: 2,
    schedule: (fn) => channelQueue.push(fn),
    setTimeout: timers.setTimeoutFn,
    clearTimeout: timers.clearTimeoutFn,
  });

  let drains = 0;
  const continueDrain = () => {
    drains += 1;
    const bytesDrained = ring.consume(100);
    slicer.lastBytesDrained = bytesDrained;
    slicer.afterDrain({ bytesDrained }, continueDrain);
  };

  // Slice 1 -> channel; Slice 2 -> setTimeout (timer #1).
  continueDrain();
  channelQueue.shift()();
  assert.equal(drains, 2);
  assert.equal(slicer.pending, true);
  assert.equal(timers.scheduled.length, 1);

  // Ordered cmdBuffer arrives while setTimeout is pending -> must cancel timer and drain unsliced.
  const flushed = slicer.settleBefore({ cmdBuffer: new ArrayBuffer(8) }, continueDrain);
  assert.equal(flushed, true);
  assert.deepEqual(timers.cleared, [timers.scheduled[0].id]);
  assert.equal(ring.availableBytes(), 0);
  assert.equal(slicer.pending, false);
  const drainsAfterSettle = drains;

  // Even if a host fires the stale timer callback anyway, continueDrain must not double-fire.
  timers.scheduled[0].fn();
  assert.equal(drains, drainsAfterSettle);
  assert.equal(slicer.stats.timerYields, 0);
});

test('RingDrainSlicer: settleBefore prevents stale in-flight MessageChannel tick from double-firing', () => {
  const ring = createMockRing(300);
  const channelQueue = [];
  const timers = createFakeTimers();
  const proc = { ring, _destroyed: false };
  const slicer = new RingDrainSlicer(proc, 6, {
    timerYieldEvery: 4,
    schedule: (fn) => channelQueue.push(fn),
    setTimeout: timers.setTimeoutFn,
    clearTimeout: timers.clearTimeoutFn,
  });

  let drains = 0;
  const continueDrain = () => {
    drains += 1;
    const bytesDrained = ring.consume(100);
    slicer.lastBytesDrained = bytesDrained;
    slicer.afterDrain({ bytesDrained }, continueDrain);
  };

  // Slice 1 schedules a channel continuation.
  continueDrain();
  assert.equal(channelQueue.length, 1);
  assert.equal(slicer.pending, true);

  // settleBefore drains the rest synchronously while channelQueue[0] is still in flight.
  assert.equal(slicer.settleBefore({ type: 'submit' }, continueDrain), true);
  assert.equal(ring.availableBytes(), 0);
  assert.equal(slicer.pending, false);
  const drainsAfterSettle = drains;

  // When the in-flight channel tick arrives later, it must be ignored (no double-fire).
  channelQueue.shift()();
  assert.equal(drains, drainsAfterSettle);
  assert.equal(slicer.stats.yields, 0);

  // Subsequent slices still schedule cleanly after the stale in-flight tick drains.
  ring.setBytes(200);
  continueDrain();
  assert.equal(channelQueue.length, 1);
  channelQueue.shift()();
  assert.equal(ring.availableBytes(), 0);
  assert.equal(slicer.stats.yields, 1);
});

test('RingDrainSlicer: dispose cancels pending timer, closes owned MessageChannel, and blocks further ticks', () => {
  const ring = createMockRing(400);
  const timers = createFakeTimers();
  let drains = 0;
  const proc = {
    ring,
    _destroyed: false,
    drainRing() {
      drains += 1;
      return { bytesDrained: ring.consume(100) };
    },
  };
  const slicer = install(proc, 6, {
    timerYieldEvery: 1,
    setTimeout: timers.setTimeoutFn,
    clearTimeout: timers.clearTimeoutFn,
  });
  assert.ok(slicer instanceof RingDrainSlicer);

  const continueDrain = () => {
    const res = proc.drainRing();
    slicer.afterDrain(res, continueDrain);
  };
  continueDrain();
  assert.equal(drains, 1);
  assert.equal(timers.scheduled.length, 1);
  assert.equal(slicer.pending, true);

  slicer.dispose();
  assert.deepEqual(timers.cleared, [timers.scheduled[0].id]);
  assert.equal(slicer.pending, false);

  // Late timer firing or further afterDrain/settleBefore calls are no-ops after dispose().
  timers.scheduled[0].fn();
  assert.equal(slicer.afterDrain({ bytesDrained: 100 }, continueDrain), false);
  assert.equal(slicer.settleBefore({ cmdBuffer: new ArrayBuffer(8) }, continueDrain), false);
  assert.equal(drains, 1);
});

test('RingDrainSlicer: real MessageChannel + setTimeout(0) lets concurrent timers run under sustained load', async () => {
  const ring = createMockRing(1200);
  const proc = { ring, _destroyed: false };
  const slicer = new RingDrainSlicer(proc, 6, { timerYieldEvery: 4 });

  let slices = 0;
  let timerFiredAtSlice = -1;
  const done = new Promise((resolve) => {
    const continueDrain = () => {
      slices += 1;
      const bytesDrained = ring.consume(100);
      if (!slicer.afterDrain({ bytesDrained }, continueDrain)) {
        resolve();
      }
    };
    setTimeout(() => {
      timerFiredAtSlice = slices;
    }, 0);
    continueDrain();
  });

  try {
    await done;
  } finally {
    slicer.dispose();
  }
  assert.equal(slices, 12);
  assert.ok(slicer.stats.timerYields >= 2, `expected >= 2 timer yields, got ${slicer.stats.timerYields}`);
  assert.ok(timerFiredAtSlice > 0, 'concurrent setTimeout(0) callback ran during sustained ring drain');
});

test('RingDrainSlicer: queued MessageChannel yields keep Node alive past timer boundaries and unref when idle', () => {
  const slicerPath = path.resolve(__dirname, '../web/workers/ring_drain_slicer.js');
  const script = `
    const { RingDrainSlicer } = require(${JSON.stringify(slicerPath)});
    let bytes = 1200;
    const ring = {
      availableBytes: () => bytes,
      consume: (n) => { const d = Math.min(bytes, n); bytes -= d; return d; },
    };
    const slicer = new RingDrainSlicer({ ring, _destroyed: false }, 6, { timerYieldEvery: 4 });
    // Also verify a second completely idle slicer without dispose() does not hold the process open.
    new RingDrainSlicer({ ring: { availableBytes: () => 0 }, _destroyed: false }, 6);
    let slices = 0;
    let exitedEarly = false;
    process.on('beforeExit', () => {
      if (slices < 12) exitedEarly = true;
    });
    const continueDrain = () => {
      slices += 1;
      const bytesDrained = ring.consume(100);
      slicer.afterDrain({ bytesDrained }, continueDrain);
    };
    continueDrain();
    process.on('exit', () => {
      process.stdout.write(JSON.stringify({ slices, timerYields: slicer.stats.timerYields, exitedEarly }));
    });
  `;
  const raw = execFileSync(process.execPath, ['-e', script], { encoding: 'utf8', timeout: 10000 });
  const out = JSON.parse(raw);
  assert.equal(out.exitedEarly, false, 'event loop must not exit early while MessageChannel yield is queued');
  assert.equal(out.slices, 12);
  assert.equal(out.timerYields, 2);
});

// ---------------------------------------------------------------------------
// 2. AsyncPipelineCache: maxDeferStartMs fills all concurrency slots (3/3)
// ---------------------------------------------------------------------------

test('AsyncPipelineCache: maxDeferStartMs expiry fills all 3/3 concurrency slots even when shouldDeferStart stays true', async () => {
  let fakeNow = 5000;
  const timers = createFakeTimers();
  let readbacksInFlight = true;
  const dev = createManualDevice('defer-slots');

  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 3,
    shouldDeferStart: () => readbacksInFlight,
    deferStartRetryMs: 16,
    maxDeferStartMs: 250,
    nowFn: () => fakeNow,
    setTimeoutFn: timers.setTimeoutFn,
    clearTimeoutFn: timers.clearTimeoutFn,
  });

  // Enqueue 5 render pipelines while readbacksInFlight stays true.
  const promises = [];
  for (let i = 1; i <= 5; i += 1) {
    promises.push(cache.compileRenderPipeline(`pso_${i}`, { label: `pso_${i}` }));
  }

  // Before maxDeferStartMs (250 ms), deferral still protects short readbacks (0 launched).
  assert.equal(dev.calls.length, 0);
  assert.equal(timers.active.size, 1);
  fakeNow += 120;
  assert.equal(timers.fireNext(), true);
  assert.equal(dev.calls.length, 0, 'still deferred at 120 ms < 250 ms');
  assert.equal(timers.active.size, 1);

  // Advance past maxDeferStartMs (total 260 ms >= 250 ms) and fire the retry timer.
  // All 3/3 concurrency slots must launch in this single _pump() pass (NOT pinned to 1/3!).
  fakeNow += 140;
  assert.equal(timers.fireNext(), true);
  assert.equal(dev.calls.length, 3, 'all 3/3 concurrency slots launched when maxDeferStartMs expired');
  assert.deepEqual(
    dev.calls.map((c) => c.descriptor.label),
    ['pso_1', 'pso_2', 'pso_3'],
  );
  assert.equal(timers.active.size, 0, 'no spurious defer timer blocking slots while 3/3 are running');
  assert.equal(cache.getTelemetry().activeCompiles, 3);
  assert.equal(cache.getStats().inFlight, 3);
  assert.equal(cache.getTelemetry().peakActiveCompiles, 3);

  // When 2 slots finish while readbacksInFlight is still true, deferral re-arms cleanly
  // for the next wave (short readback priority preserved), and expiry again fills BOTH open slots.
  dev.calls[0].resolve();
  dev.calls[1].resolve();
  await Promise.all([promises[0], promises[1]]);
  await tick();
  assert.equal(dev.calls.length, 3, 're-armed deferral protects fresh readbacks after wave 1');
  assert.equal(timers.active.size, 1);

  fakeNow += 260;
  assert.equal(timers.fireNext(), true);
  assert.equal(dev.calls.length, 5, 'both remaining jobs (pso_4, pso_5) launch together after expiry');
  assert.deepEqual(
    dev.calls.slice(3).map((c) => c.descriptor.label),
    ['pso_4', 'pso_5'],
  );

  dev.calls[2].resolve();
  dev.calls[3].resolve();
  dev.calls[4].resolve();
  const results = await Promise.all(promises);
  for (const res of results) {
    assert.equal(res.status, PIPELINE_STATUS.READY);
  }
  await cache.whenIdle();
});

// ---------------------------------------------------------------------------
// 3. io_worker / io_range_cache: default maxConcurrentSlabFetches === 4 (< 6)
// ---------------------------------------------------------------------------

test('io_worker.js: default maxConcurrentSlabFetches is 4 (< 6 Chrome HTTP/1.1 cap) and honors overrides', async () => {
  assert.equal(ioWorker.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES, 4);
  assert.equal(ioRangeCache.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES, 4);
  assert.ok(
    ioWorker.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES <= 4 && ioWorker.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES < 6,
    'leaves at least 2 uncontested HTTP/1.1 sockets on 127.0.0.1 for wgpu_worker shader range fetches',
  );
  assert.equal(ioWorker.SLAB_TUNING_PROFILES.default.maxConcurrentSlabFetches, 4);
  assert.equal(ioWorker.SLAB_TUNING_PROFILES['fast-boot'].maxConcurrentSlabFetches, 4);
  assert.equal(ioWorker.emptyImmutableCacheStats().maxConcurrentSlabFetches, 4);

  // Default controller without explicit override uses 4 lanes.
  const defaultCtrl = new ioWorker.IoWorkerController();
  assert.equal(defaultCtrl.maxConcurrentLanes, 4);
  assert.equal(defaultCtrl.ensureImmutableCache().maxConcurrentSlabFetches, 4);

  // Explicit constructor option override is preserved.
  const ctorOverrideCtrl = new ioWorker.IoWorkerController({ maxConcurrentSlabFetches: 6 });
  assert.equal(ctorOverrideCtrl.maxConcurrentLanes, 6);
  assert.equal(ctorOverrideCtrl.ensureImmutableCache().maxConcurrentSlabFetches, 6);

  // Explicit init() option override is preserved.
  const initOverrideCtrl = new ioWorker.IoWorkerController();
  await initOverrideCtrl.init({
    dataBase: '/data/',
    opfsDir: null,
    opfsL2Enabled: false,
    bootset: [],
    maxConcurrentSlabFetches: 7,
  });
  assert.equal(initOverrideCtrl.immutableCache.maxConcurrentSlabFetches, 7);
  assert.equal(initOverrideCtrl.maxConcurrentLanes, 7);
});
