// W203 / W263 / W305: concurrency throttling, priority-tiered prewarm, canonical coalescing,
// priority-lane scheduling, device-loss recovery, bounded compile-latency percentiles & stall
// telemetry tests for web/workers/async_pipeline_cache.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const {
  AsyncPipelineCache,
  DEFAULT_MAX_CONCURRENT_PIPELINES,
  MIN_CONCURRENT_COMPILES,
  MAX_CONCURRENT_COMPILES,
  DEFAULT_PIPELINE_PRIORITY,
  DEFAULT_COMPILE_STALL_THRESHOLD_MS,
  DEFAULT_COMPILE_LATENCY_RING_SIZE,
  DEFAULT_MAX_QUARANTINED_PIPELINES,
  DEFAULT_MEGA_SHADER_WGSL_BYTES,
  PIPELINE_KIND,
  PIPELINE_PRIORITY_LANE,
  PIPELINE_PRIORITY_TIER,
  PIPELINE_STATUS,
  PIPELINE_FAILURE_REASON,
  canonicalizePipelineKey,
  classifyPriorityTier,
  parsePriorityTier,
  isDeviceLostError,
  classifyCompileFailureReason,
} = require('../web/workers/async_pipeline_cache.js');

const unhandledRejections = [];
process.on('unhandledRejection', (reason) => unhandledRejections.push(reason));

const tick = () => new Promise((resolve) => setImmediate(resolve));

function createManualDevice(name = 'device') {
  const calls = [];
  let inFlight = 0;
  let peakInFlight = 0;

  const makeAsync = (kind) => (descriptor) => {
    inFlight += 1;
    peakInFlight = Math.max(peakInFlight, inFlight);
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
      resolve = res;
      reject = rej;
    });
    const call = {
      kind,
      descriptor,
      settled: false,
      resolve(pipeline = { device: name, kind, label: descriptor?.label }) {
        if (call.settled) return;
        call.settled = true;
        inFlight -= 1;
        resolve(pipeline);
      },
      reject(err = new Error(`compile failed: ${descriptor?.label}`)) {
        if (call.settled) return;
        call.settled = true;
        inFlight -= 1;
        reject(err);
      },
    };
    calls.push(call);
    return promise;
  };

  return {
    name,
    calls,
    createRenderPipelineAsync: makeAsync('render'),
    createComputePipelineAsync: makeAsync('compute'),
    get inFlight() {
      return inFlight;
    },
    get peakInFlight() {
      return peakInFlight;
    },
  };
}

test('W203: configurable maxConcurrentCompiles cap enforcement and dynamic adjustment via setMaxConcurrentCompiles', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 8 });

  assert.equal(DEFAULT_MAX_CONCURRENT_PIPELINES, 4);
  assert.equal(DEFAULT_COMPILE_STALL_THRESHOLD_MS, 16);
  assert.equal(cache.maxConcurrentCompiles, 8);
  assert.equal(cache.maxConcurrent, 8);

  // Burst 20 PSOs under cap = 8: strictly 8 in flight, 12 queued.
  const promises = [];
  for (let i = 0; i < 20; i += 1) {
    promises.push(cache.compileRenderPipeline(`pso_${i}`, { label: `pso_${i}` }));
  }

  assert.equal(device.calls.length, 8);
  assert.equal(device.inFlight, 8);
  assert.equal(device.peakInFlight, 8);

  let tel = cache.getTelemetry();
  assert.equal(tel.maxConcurrentCompiles, 8);
  assert.equal(tel.inFlightCount, 8);
  assert.equal(tel.peakInFlightCount, 8);
  assert.equal(tel.queuedCount, 12);
  assert.equal(tel.peakQueuedCount, 12);
  assert.equal(tel.completedCount, 0);
  assert.equal(tel.failedCount, 0);

  // Throttle down to 2 mid-burst (e.g., during 4K Bink2 intro playback):
  // already in-flight compiles finish naturally, and no new compiles start until inFlight < 2.
  assert.equal(cache.setMaxConcurrentCompiles(2), 2);
  assert.equal(cache.getTelemetry().maxConcurrentCompiles, 2);

  for (let i = 0; i < 6; i += 1) {
    device.calls[i].resolve();
    await tick();
  }
  assert.equal(device.calls.length, 8, 'no new compiles dispatched while inFlight >= 2');
  assert.equal(device.inFlight, 2);
  assert.equal(cache.getTelemetry().inFlightCount, 2);
  assert.equal(cache.getTelemetry().queuedCount, 12);
  assert.equal(cache.getTelemetry().completedCount, 6);

  // One more completes (inFlight drops to 1 < 2) -> exactly 1 queued job starts.
  device.calls[6].resolve();
  await tick();
  assert.equal(device.calls.length, 9);
  assert.equal(device.inFlight, 2);
  assert.equal(cache.getTelemetry().queuedCount, 11);

  // Raise cap to 6 -> immediately drains 4 more jobs into slots (2 -> 6 in flight).
  assert.equal(cache.setMaxConcurrentCompiles(6), 6);
  assert.equal(device.calls.length, 13);
  assert.equal(device.inFlight, 6);
  assert.equal(cache.getTelemetry().inFlightCount, 6);
  assert.equal(cache.getTelemetry().queuedCount, 7);

  // Drain the rest while enforcing the 6-slot cap.
  let idx = 7;
  while (idx < device.calls.length) {
    assert.ok(device.inFlight <= 6, `concurrency cap 6 violated: ${device.inFlight}`);
    device.calls[idx].resolve();
    idx += 1;
    await tick();
  }
  const results = await Promise.all(promises);
  await cache.whenIdle();

  assert.equal(results.length, 20);
  assert.ok(results.every((r) => r.status === PIPELINE_STATUS.READY));
  assert.equal(device.peakInFlight, 8);
  tel = cache.getTelemetry();
  assert.equal(tel.inFlightCount, 0);
  assert.equal(tel.queuedCount, 0);
  assert.equal(tel.completedCount, 20);
  assert.equal(tel.failedCount, 0);
});

test('W203: priority-lane scheduling and promotion of queued pre-warm jobs to urgent on active draw', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1 });

  // Occupy the single compiler slot.
  const active = cache.compileRenderPipeline('active_0', { label: 'active_0' });

  // Enqueue background pre-warm jobs, a low compute job, and a normal render job.
  const prewarmA = cache.compileRenderPipeline(
    'prewarm_a',
    { label: 'prewarm_a' },
    { dedupeKey: 'pso-prewarm-a', priority: 'prewarm' },
  );
  const prewarmB = cache.compileRenderPipeline(
    'prewarm_b',
    { label: 'prewarm_b' },
    { dedupeKey: 'pso-prewarm-b', lane: 'background' },
  );
  const computeLow = cache.compileComputePipeline(
    'compute_low',
    { label: 'compute_low' },
    { priority: 'low' },
  );
  const renderNormal = cache.compileRenderPipeline(
    'render_normal',
    { label: 'render_normal' },
    { priority: 'normal' },
  );

  let tel = cache.getTelemetry();
  assert.equal(tel.inFlightCount, 1);
  assert.equal(tel.queuedCount, 4);
  assert.equal(tel.promotedCount, 0, 'initial enqueueing does not inflate queued-entry promotedCount');
  assert.deepEqual(tel.queueByLane, {
    urgent: 0,
    high: 0,
    normal: 1,
    low: 1,
    background: 2,
  });

  // Active draw call hits prewarm_b via same ID at 'urgent' priority -> promotes to front of queue!
  const drawPromotedSameId = cache.compileRenderPipeline(
    'prewarm_b',
    { label: 'prewarm_b' },
    { priority: 'urgent' },
  );
  assert.strictEqual(drawPromotedSameId, prewarmB, 'returns exact same promise on queued ID hit');

  // Another active draw call hits prewarm_a via dedupeKey at 'high' priority with a fallbackDescriptor!
  const drawPromotedAlias = cache.compileRenderPipeline(
    'draw_alias_a',
    { label: 'prewarm_a' },
    {
      dedupeKey: 'pso-prewarm-a',
      priority: 'high',
      fallbackDescriptor: { label: 'prewarm_a_fallback', layout: 'auto' },
    },
  );

  // Explicit promote() on queued compute job moves it to urgent (behind prewarm_b only if seq is later;
  // prewarm_b had seq=3 < compute_low seq=4, so prewarm_b stays first among urgent jobs).
  assert.equal(cache.promote('compute_low', PIPELINE_PRIORITY_LANE.URGENT), true);

  // Re-promoting at equal or lower priority is a no-op and returns false.
  assert.equal(cache.promote('compute_low', 'high'), false);
  assert.equal(cache.promote('active_0', 'urgent'), false, 'in-flight job cannot be promoted');
  assert.equal(cache.promote('does_not_exist', 'urgent'), false);

  tel = cache.getTelemetry();
  assert.equal(tel.queuedCount, 4, 'promotions never duplicate queued entries');
  assert.equal(tel.promotedCount, 3, 'prewarm_b + prewarm_a + compute_low promoted');
  assert.equal(tel.dedupedCount, 2, 'same-id hit + dedupeKey hit counted');
  assert.equal(tel.queuedDedupedCount, 2);
  assert.equal(tel.inFlightDedupedCount, 0);
  assert.deepEqual(tel.queueByLane, {
    urgent: 2,
    high: 1,
    normal: 1,
    low: 0,
    background: 0,
  });

  // Also test promote() by dedupeKey: elevate prewarm_a from high -> urgent (seq=2 < prewarm_b seq=3!).
  assert.equal(cache.promote('pso-prewarm-a', 'urgent', PIPELINE_KIND.RENDER), true);
  assert.equal(cache.getTelemetry().promotedCount, 4);

  // Resolve active_0 -> prewarm_a must dispatch FIRST (urgent, earliest seq=2).
  device.calls[0].resolve();
  await active;
  assert.equal(device.calls[1].descriptor.label, 'prewarm_a');

  // Reject prewarm_a primary -> verifies adopted fallbackDescriptor from the draw caller is used!
  device.calls[1].reject(new Error('explicit layout rejected'));
  await tick();
  assert.equal(device.calls[2].descriptor.label, 'prewarm_a_fallback');
  device.calls[2].resolve();
  await Promise.all([prewarmA, drawPromotedAlias]);

  // Next in order: prewarm_b (urgent, seq=3), compute_low (urgent, seq=4), render_normal (normal, seq=5).
  assert.equal(device.calls[3].descriptor.label, 'prewarm_b');
  device.calls[3].resolve();
  await prewarmB;

  assert.equal(device.calls[4].descriptor.label, 'compute_low');
  device.calls[4].resolve();
  await computeLow;

  assert.equal(device.calls[5].descriptor.label, 'render_normal');
  device.calls[5].resolve();
  await renderNormal;
  await cache.whenIdle();

  assert.deepEqual(
    device.calls.map((c) => c.descriptor.label),
    ['active_0', 'prewarm_a', 'prewarm_a_fallback', 'prewarm_b', 'compute_low', 'render_normal'],
  );

  tel = cache.getTelemetry();
  assert.equal(tel.inFlightCount, 0);
  assert.equal(tel.queuedCount, 0);
  assert.equal(tel.completedCount, 5);
  assert.equal(tel.failedCount, 0);
  assert.equal(tel.promotedCount, 4);
  assert.equal(tel.dedupedCount, 2);
});

test('W203: in-flight and queued deduplication prevents duplicate create*PipelineAsync calls across repeated draws', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 2 });

  // Launch 2 in-flight compiles (render + compute) and 1 queued render compile.
  const r0 = cache.compileRenderPipeline('r0', { label: 'r0' }, { dedupeKey: 'shared-pso' });
  const c0 = cache.compileComputePipeline('c0', { label: 'c0' }, { dedupeKey: 'shared-pso' });
  const r1 = cache.compileRenderPipeline('r1', { label: 'r1' }, { dedupeKey: 'queued-pso', priority: 'low' });

  // Simulate 5 draw calls referencing r0 while it is in flight (mix of same-id and distinct-id dedupeKey).
  const r0DupId1 = cache.compileRenderPipeline('r0', { label: 'r0' }, { dedupeKey: 'shared-pso' });
  const r0DupId2 = cache.compileRenderPipeline('r0', { label: 'r0' }, { priority: 'urgent' });
  const r0Alias1 = cache.compileRenderPipeline('r0_draw2', { label: 'r0' }, { dedupeKey: 'shared-pso' });
  const r0Alias2 = cache.compileRenderPipeline('r0_draw3', { label: 'r0' }, { dedupeKey: 'shared-pso' });

  // Compute draw referencing c0 while in flight (same dedupeKey string, isolated compute namespace!).
  const c0Alias = cache.compileComputePipeline('c0_dispatch2', { label: 'c0' }, { dedupeKey: 'shared-pso' });

  // Multiple draws referencing queued r1 before it even starts.
  const r1DupId = cache.compileRenderPipeline('r1', { label: 'r1' }, { priority: 'urgent' });
  const r1Alias = cache.compileRenderPipeline('r1_draw2', { label: 'r1' }, { dedupeKey: 'queued-pso' });

  assert.strictEqual(r0DupId1, r0);
  assert.strictEqual(r0DupId2, r0);
  assert.strictEqual(r1DupId, r1);
  assert.equal(device.calls.length, 2, 'only 2 unique in-flight compiles started');

  let tel = cache.getTelemetry();
  assert.equal(tel.inFlightCount, 2);
  assert.equal(tel.queuedCount, 1);
  assert.equal(tel.dedupedCount, 7);
  assert.equal(tel.inFlightDedupedCount, 5);
  assert.equal(tel.queuedDedupedCount, 2);
  assert.equal(tel.promotedCount, 1, 'r1 promoted from low to urgent');

  // Legacy getStats().dedupeHits still tracks distinct-id dedupeKey hits (r0Alias1, r0Alias2, c0Alias, r1Alias = 4).
  const legacyStats = cache.getStats();
  assert.equal(legacyStats.dedupeHits, 4);
  assert.equal(legacyStats.dedupedCount, 7, 'non-enumerable W203 alias available on getStats()');
  assert.equal(legacyStats.inFlightCount, 2);
  assert.equal(legacyStats.queuedCount, 1);
  assert.equal(legacyStats.promotedCount, 1);

  device.calls[0].resolve();
  device.calls[1].resolve();
  await Promise.all([r0, r0DupId1, r0DupId2, r0Alias1, r0Alias2, c0, c0Alias]);

  assert.equal(device.calls.length, 3, 'r1 dispatched once after slot opened');
  device.calls[2].resolve();
  const [resR0, resR0Alias1, resC0, resC0Alias, resR1, resR1Alias] = await Promise.all([
    r0,
    r0Alias1,
    c0,
    c0Alias,
    r1,
    r1Alias,
  ]);
  await cache.whenIdle();

  assert.strictEqual(resR0.pipeline, resR0Alias1.pipeline);
  assert.equal(resR0.pipeline.kind, 'render');
  assert.strictEqual(resC0.pipeline, resC0Alias.pipeline);
  assert.equal(resC0.pipeline.kind, 'compute');
  assert.notStrictEqual(resR0.pipeline, resC0.pipeline, 'render and compute namespaces isolated');
  assert.strictEqual(resR1.pipeline, resR1Alias.pipeline);
  assert.equal(device.calls.length, 3, 'zero duplicate create*PipelineAsync calls');

  tel = cache.getTelemetry();
  assert.equal(tel.completedCount, 3);
  assert.equal(tel.failedCount, 0);
  assert.equal(tel.inFlightCount, 0);
  assert.equal(tel.queuedCount, 0);
});

test('W203: failure cleanup frees slots, clears dedupe keys, preserves priority drain, and records telemetry', async () => {
  const device = createManualDevice();
  const origRender = device.createRenderPipelineAsync;
  device.createRenderPipelineAsync = (desc) => {
    if (desc.label === 'sync-boom') {
      throw new Error('sync driver validation error');
    }
    return origRender(desc);
  };

  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1, quarantineFailed: false });

  const pFail = cache.compileRenderPipeline('bad_1', { label: 'bad_1' }, { dedupeKey: 'bad-key' });
  const pFailAlias = cache.compileRenderPipeline('bad_2', { label: 'bad_1' }, { dedupeKey: 'bad-key' });
  const pBg = cache.compileRenderPipeline('bg_1', { label: 'bg_1' }, { priority: 'background' });
  const pSyncThrow = cache.compileRenderPipeline('sync_1', { label: 'sync-boom' }, {
    dedupeKey: 'sync-key',
    priority: 'urgent',
  });
  const pHigh = cache.compileRenderPipeline('high_1', { label: 'high_1' }, { priority: 'high' });

  // Reject bad_1 -> both bad_1 and bad_2 fail, dedupe key 'bad-key' is cleared, sync_1 runs next (urgent) and throws synchronously,
  // freeing the slot immediately so high_1 runs ahead of bg_1.
  device.calls[0].reject(new Error('WGSL compile failure'));
  const [resBad1, resBad2, resSync] = await Promise.all([pFail, pFailAlias, pSyncThrow]);
  await tick();

  assert.equal(resBad1.status, PIPELINE_STATUS.FAILED);
  assert.equal(resBad2.status, PIPELINE_STATUS.FAILED);
  assert.equal(resSync.status, PIPELINE_STATUS.FAILED);
  assert.match(resSync.error.message, /sync driver validation error/);
  assert.equal(cache.hasFailed('bad_1'), true);
  assert.equal(cache.hasFailed('bad_2'), true);

  assert.equal(device.calls.length, 2);
  assert.equal(device.calls[1].descriptor.label, 'high_1', 'high priority drained ahead of background');

  device.calls[1].resolve();
  await pHigh;
  assert.equal(device.calls[2].descriptor.label, 'bg_1');
  device.calls[2].resolve();
  await pBg;

  // Retrying previously failed dedupeKey succeeds cleanly.
  const retry = cache.compileRenderPipeline('bad_1', { label: 'bad_1_fixed' }, { dedupeKey: 'bad-key' });
  assert.equal(device.calls.length, 4);
  device.calls[3].resolve();
  assert.equal((await retry).status, PIPELINE_STATUS.READY);
  assert.equal(cache.hasFailed('bad_1'), false);
  await cache.whenIdle();

  const tel = cache.getTelemetry();
  assert.equal(tel.inFlightCount, 0);
  assert.equal(tel.queuedCount, 0);
  assert.equal(tel.completedCount, 3);
  assert.equal(tel.failedCount, 2);
  assert.equal(tel.failedAsyncCompiles, 2);
  assert.equal(tel.dedupedCount, 1);

  const stats = cache.getStats();
  assert.equal(stats.completedCount, 3);
  assert.equal(stats.failedCount, 2);
});

test('W203: compile latency, queue wait, and stall telemetry with deterministic clock and onStall callback', async () => {
  let now = 1000;
  const stalls = [];
  const warnings = [];
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 1,
    stallThresholdMs: 20,
    nowFn: () => now,
    onStall: (detail) => {
      stalls.push(detail);
      if (detail.id === 'p_stall_throw') {
        throw new Error('onStall listener bug');
      }
    },
    logger: { warn: (msg) => warnings.push(msg) },
  });

  // t=1000: p0 starts immediately (queueWait=0); p1 queues at t=1000.
  const p0 = cache.compileRenderPipeline('p_fast', { label: 'p_fast' });
  const p1 = cache.compileRenderPipeline('p_stall', { label: 'p_stall' }, { dedupeKey: 'heavy-pso' });
  const p2 = cache.compileComputePipeline('p_stall_throw', { label: 'p_stall_throw' });

  // t=1008: p0 finishes in 8ms (< 20ms threshold, not a stall). p1 starts after 8ms queue wait.
  now = 1008;
  device.calls[0].resolve();
  await p0;

  let tel = cache.getTelemetry();
  assert.equal(tel.completedCount, 1);
  assert.equal(tel.maxCompileMs, 8);
  assert.equal(tel.avgCompileMs, 8);
  assert.equal(tel.lastCompileMs, 8);
  assert.equal(tel.maxQueueWaitMs, 8);
  assert.equal(tel.avgQueueWaitMs, 4); // (0 + 8) / 2 started jobs
  assert.equal(tel.stallCount, 0);
  assert.equal(stalls.length, 0);

  // t=1048: p1 finishes in 40ms (>= 20ms stall threshold). p2 starts after 48ms queue wait.
  now = 1048;
  device.calls[1].resolve();
  await p1;

  tel = cache.getTelemetry();
  assert.equal(tel.completedCount, 2);
  assert.equal(tel.maxCompileMs, 40);
  assert.equal(tel.avgCompileMs, 24); // (8 + 40) / 2
  assert.equal(tel.lastCompileMs, 40);
  assert.equal(tel.maxQueueWaitMs, 48);
  assert.equal(tel.stallCount, 1);
  assert.equal(stalls.length, 1);
  assert.equal(stalls[0].id, 'p_stall');
  assert.equal(stalls[0].dedupeKey, 'heavy-pso');
  assert.equal(stalls[0].elapsedMs, 40);
  assert.equal(stalls[0].thresholdMs, 20);
  assert.equal(stalls[0].failed, false);

  // t=1072: p2 completes in 24ms (stall #2); throwing onStall is contained and logged.
  now = 1072;
  device.calls[2].resolve();
  const r2 = await p2;
  await cache.whenIdle();

  assert.equal(r2.status, PIPELINE_STATUS.READY);
  tel = cache.getTelemetry();
  assert.equal(tel.completedCount, 3);
  assert.equal(tel.failedCount, 0);
  assert.equal(tel.maxCompileMs, 40);
  assert.equal(tel.avgCompileMs, 24); // (8 + 40 + 24) / 3
  assert.equal(tel.lastCompileMs, 24);
  assert.equal(tel.maxQueueWaitMs, 48);
  assert.equal(tel.stallCount, 2);
  assert.equal(stalls.length, 2);
  assert.ok(warnings.some((w) => /onStall callback threw/.test(w)));

  // getStats() preserves exact legacy enumerable shape while exposing non-enumerable telemetry aliases.
  const stats = cache.getStats();
  assert.equal(stats.maxCompileMs, 40);
  assert.equal(stats.avgCompileMs, 24);
  assert.equal(stats.stallCount, 2);
  assert.equal(stats.maxQueueWaitMs, 48);
  assert.equal(stats.completedCount, 3);
  assert.equal(stats.failedCount, 0);
});

test('W203: classic Web Worker UMD export attaches PlayGta6AsyncPipelineCache without module.exports', () => {
  const source = readFileSync(new URL('../web/workers/async_pipeline_cache.js', import.meta.url), 'utf8');
  const workerGlobal = {};
  workerGlobal.self = workerGlobal;
  workerGlobal.globalThis = workerGlobal;
  vm.runInNewContext(source, workerGlobal, { filename: 'async_pipeline_cache.js' });

  const exported = workerGlobal.PlayGta6AsyncPipelineCache;
  assert.ok(exported, 'globalThis.PlayGta6AsyncPipelineCache must be defined in classic Worker');
  assert.equal(typeof exported.AsyncPipelineCache, 'function');
  assert.equal(exported.DEFAULT_MAX_CONCURRENT_PIPELINES, 4);
  assert.equal(exported.DEFAULT_PIPELINE_PRIORITY.render, DEFAULT_PIPELINE_PRIORITY.render);
  assert.equal(exported.PIPELINE_PRIORITY_LANE.URGENT, 100);
  assert.equal(exported.PIPELINE_PRIORITY_LANE.BACKGROUND, -10);

  const instance = new exported.AsyncPipelineCache({ maxConcurrentCompiles: 6 });
  assert.equal(instance.maxConcurrentCompiles, 6);
  assert.equal(typeof instance.getTelemetry, 'function');
  assert.equal(typeof instance.promote, 'function');
  assert.equal(typeof instance.setMaxConcurrentCompiles, 'function');
  assert.equal(typeof instance.resetStats, 'function');
  assert.equal(exported.DEFAULT_COMPILE_LATENCY_RING_SIZE, 128);
  assert.equal(typeof exported.canonicalizePipelineKey, 'function');
  assert.equal(typeof exported.isDeviceLostError, 'function');
  assert.equal(exported.PIPELINE_PRIORITY_LANE.DEMAND, 100);
  assert.equal(exported.PIPELINE_PRIORITY_LANE.WARMUP, -10);
  assert.deepEqual(unhandledRejections, []);
});

test('W263: canonical key coalescing prevents duplicate concurrent render/compute compiles and tracks coalescedCompiles', async () => {
  class MockShaderModule {
    constructor(name) {
      this.name = name;
    }
  }
  const vsMod = new MockShaderModule('vs_main');
  const fsMod = new MockShaderModule('fs_main');
  const csMod = new MockShaderModule('cs_main');
  const otherVsMod = new MockShaderModule('vs_other');

  // Verify deterministic canonicalization regardless of object key order, opaque modules, or cycles.
  const keyA = canonicalizePipelineKey({ vs: vsMod, fs: fsMod, targets: [{ format: 'bgra8unorm', blend: null }] });
  const keyB = canonicalizePipelineKey({ targets: [{ blend: null, format: 'bgra8unorm' }], fs: fsMod, vs: vsMod });
  const keyC = canonicalizePipelineKey({ vs: otherVsMod, fs: fsMod, targets: [{ format: 'bgra8unorm', blend: null }] });
  assert.equal(keyA, keyB);
  assert.notEqual(keyA, keyC);

  const cyclic = { name: 'cycle' };
  cyclic.self = cyclic;
  assert.equal(typeof canonicalizePipelineKey(cyclic), 'string');

  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 4 });

  // Concurrent render compiles using equivalent structured canonicalKey objects (different property order).
  const r1 = cache.compileRenderPipeline(
    'render_1',
    { label: 'draw_1' },
    { canonicalKey: { vs: vsMod, fs: fsMod, format: 'bgra8unorm', topology: 'triangle-list' } },
  );
  const r2 = cache.compileRenderPipeline(
    'render_2',
    { label: 'draw_2' },
    { canonicalKey: { topology: 'triangle-list', format: 'bgra8unorm', fs: fsMod, vs: vsMod } },
  );
  const r1SameId = cache.compileRenderPipeline(
    'render_1',
    { label: 'draw_1_repeat' },
    { canonicalKey: { vs: vsMod, fs: fsMod, format: 'bgra8unorm', topology: 'triangle-list' } },
  );

  // Concurrent compute compiles using the same canonicalKey shape stay isolated in compute namespace.
  const c1 = cache.compileComputePipeline(
    'compute_1',
    { label: 'cs_1' },
    { canonicalKey: { cs: csMod, entry: 'cs_main' } },
  );
  const c2 = cache.compileComputePipeline(
    'compute_2',
    { label: 'cs_2' },
    { canonicalKey: { entry: 'cs_main', cs: csMod } },
  );

  assert.strictEqual(r1SameId, r1);
  assert.equal(device.calls.length, 2, 'Tint only compiles 1 render + 1 compute PSO concurrently');
  assert.equal(cache.getStats().activeCompiles, 2);
  assert.equal(cache.getStats().coalescedCompiles, 3, 'r2 + r1SameId + c2 coalesced');
  assert.equal(cache.getTelemetry().coalescedCompiles, 3);

  device.calls[0].resolve();
  device.calls[1].resolve();
  const [resR1, resR2, resC1, resC2] = await Promise.all([r1, r2, c1, c2]);
  await cache.whenIdle();

  assert.strictEqual(resR1.pipeline, resR2.pipeline);
  assert.strictEqual(resC1.pipeline, resC2.pipeline);
  assert.notStrictEqual(resR1.pipeline, resC1.pipeline);

  // Post-completion cache reuse hits dedupeHits without inflating concurrent coalescedCompiles.
  const r3 = await cache.compileRenderPipeline(
    'render_3',
    { label: 'draw_3' },
    { canonicalKey: { format: 'bgra8unorm', fs: fsMod, topology: 'triangle-list', vs: vsMod } },
  );
  assert.strictEqual(r3.pipeline, resR1.pipeline);
  assert.equal(device.calls.length, 2);
  assert.equal(cache.getStats().coalescedCompiles, 3);
  assert.equal(cache.getStats().dedupeHits, 3);

  // Opt-in coalesceByDescriptor ignores cosmetic top-level label and coalesces identical descriptors.
  const descDevice = createManualDevice();
  const descCache = new AsyncPipelineCache({
    device: descDevice,
    maxConcurrentCompiles: 4,
    coalesceByDescriptor: true,
  });
  const d1 = descCache.compileRenderPipeline('d1', {
    label: 'pass_a',
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  const d2 = descCache.compileRenderPipeline('d2', {
    label: 'pass_b',
    fragment: { targets: [{ format: 'bgra8unorm' }], entryPoint: 'fs_main', module: fsMod },
    vertex: { entryPoint: 'vs_main', module: vsMod },
    layout: 'auto',
  });
  assert.equal(descDevice.calls.length, 1, 'identical descriptors with different labels coalesce');
  assert.equal(descCache.getStats().coalescedCompiles, 1);
  descDevice.calls[0].resolve();
  const [rd1, rd2] = await Promise.all([d1, d2]);
  assert.strictEqual(rd1.pipeline, rd2.pipeline);
});

test('W263: bounded concurrency prioritizes demand draws ahead of background warmups and promotes coalesced warmups', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 2 });

  // Fill both active compile slots.
  const active0 = cache.compileRenderPipeline('active_0', { label: 'active_0' });
  const active1 = cache.compileRenderPipeline('active_1', { label: 'active_1' });

  // Queue 3 speculative/background warmups.
  const warm0 = cache.compileRenderPipeline('warm_0', { label: 'warm_0' }, { warmup: true, canonicalKey: 'warm-0' });
  const warm1 = cache.compileRenderPipeline('warm_1', { label: 'warm_1' }, { priority: 'warmup', canonicalKey: 'warm-1' });
  const warm2 = cache.compileComputePipeline('warm_2', { label: 'warm_2' }, { lane: 'speculative', canonicalKey: 'warm-2' });

  // A visible demand draw arrives for a brand-new PSO AND another demand draw hits queued warm_1!
  const demandNew = cache.compileRenderPipeline('demand_new', { label: 'demand_new' }, { demand: true });
  const demandHitWarm1 = cache.compileRenderPipeline(
    'demand_warm1_draw',
    { label: 'warm_1' },
    { canonicalKey: 'warm-1', priority: 'demand' },
  );

  assert.equal(device.calls.length, 2, 'strictly respects maxConcurrentCompiles=2');
  assert.equal(cache.getStats().activeCompiles, 2);
  assert.equal(cache.getStats().coalescedCompiles, 1);
  assert.equal(cache.getTelemetry().queueByLane.urgent, 2);
  assert.equal(cache.getTelemetry().queueByLane.background, 2);

  // Drain all slots while checking concurrency cap at every step.
  let idx = 0;
  while (idx < device.calls.length) {
    assert.ok(device.inFlight <= 2, `concurrency cap violated: ${device.inFlight}`);
    device.calls[idx].resolve();
    idx += 1;
    await tick();
  }
  await Promise.all([active0, active1, warm0, warm1, warm2, demandNew, demandHitWarm1]);
  await cache.whenIdle();

  // warm_1 (seq 4, promoted to demand) and demand_new (seq 6, demand) MUST dispatch ahead of warm_0 and warm_2!
  assert.deepEqual(
    device.calls.map((c) => c.descriptor.label),
    ['active_0', 'active_1', 'warm_1', 'demand_new', 'warm_0', 'warm_2'],
  );
  assert.equal(device.peakInFlight, 2);
  assert.equal(cache.getStats().activeCompiles, 0);
});

test('W263: device-loss and compile rejections remove failed in-flight keys, increment compileErrors, allow recovery, and leak zero unhandled rejections', async () => {
  assert.equal(isDeviceLostError(new Error('GPUDevice lost during compile')), true);
  assert.equal(isDeviceLostError({ reason: 'destroyed', message: 'destroyed' }), true);
  assert.equal(isDeviceLostError(new Error('WGSL syntax error')), false);

  const errors = [];
  const device = createManualDevice('dev-v1');
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    quarantineFailed: false,
    onError: (id, err) => errors.push({ id, msg: err.message }),
  });

  // Launch a render compile with a coalesced waiter and a fallbackDescriptor; reject with device-loss.
  const lostErr = Object.assign(new Error('GPUDevice was lost'), { name: 'GPUDeviceLostError' });
  const pLost1 = cache.compileRenderPipeline(
    'pso_lost_1',
    { label: 'pso_lost' },
    { canonicalKey: 'key-lost', fallbackDescriptor: { label: 'pso_lost_fallback' } },
  );
  const pLost2 = cache.compileRenderPipeline(
    'pso_lost_2',
    { label: 'pso_lost' },
    { canonicalKey: 'key-lost' },
  );
  const pValErr = cache.compileComputePipeline(
    'pso_bad_wgsl',
    { label: 'pso_bad_wgsl' },
    { canonicalKey: 'key-bad' },
  );

  // Device-lost rejection must NOT trigger fallbackDescriptor retry on the dead device.
  device.calls[0].reject(lostErr);
  device.calls[1].reject(new Error('Tint WGSL validation failed'));
  const [rLost1, rLost2, rValErr] = await Promise.all([pLost1, pLost2, pValErr]);
  await cache.whenIdle();

  assert.equal(device.calls.length, 2, 'device-lost rejection skipped pointless fallbackDescriptor retry');
  assert.equal(rLost1.status, PIPELINE_STATUS.FAILED);
  assert.equal(rLost2.status, PIPELINE_STATUS.FAILED);
  assert.equal(rValErr.status, PIPELINE_STATUS.FAILED);
  assert.equal(cache.getStats().activeCompiles, 0);
  assert.equal(cache.getStats().compileErrors, 2);
  assert.equal(cache.getStats().coalescedCompiles, 1);
  assert.equal(cache.getStats().deviceLostRejections, 1);
  assert.equal(cache.getStats().autoLayoutRetries, 0);
  assert.equal(errors.length, 3);

  // Failed in-flight keys were cleanly evicted so immediate retries on a recovered device succeed!
  const recoveredDevice = createManualDevice('dev-v2');
  cache.device = recoveredDevice;
  const retryLost = cache.compileRenderPipeline('pso_lost_1', { label: 'pso_lost_retry' }, { canonicalKey: 'key-lost' });
  const retryBad = cache.compileComputePipeline('pso_bad_wgsl', { label: 'pso_bad_retry' }, { canonicalKey: 'key-bad' });
  assert.equal(recoveredDevice.calls.length, 2);
  recoveredDevice.calls[0].resolve();
  recoveredDevice.calls[1].resolve();
  const [resRetryLost, resRetryBad] = await Promise.all([retryLost, retryBad]);
  assert.equal(resRetryLost.status, PIPELINE_STATUS.READY);
  assert.equal(resRetryBad.status, PIPELINE_STATUS.READY);
  assert.equal(resRetryLost.pipeline.device, 'dev-v2');

  // Mid-queue device vanishing (device = null) fails queued compiles cleanly without crashing or leaking rejections.
  const activeGood = cache.compileRenderPipeline('g0', { label: 'g0' });
  const activeGood2 = cache.compileRenderPipeline('g1', { label: 'g1' });
  const queuedWhenNull = cache.compileRenderPipeline('g2_null', { label: 'g2_null' }, { canonicalKey: 'key-null' });
  cache.device = null;
  recoveredDevice.calls[2].resolve();
  recoveredDevice.calls[3].resolve();
  const resQueuedNull = await queuedWhenNull;
  await Promise.all([activeGood, activeGood2]);
  await cache.whenIdle();

  assert.equal(resQueuedNull.status, PIPELINE_STATUS.FAILED);
  assert.match(resQueuedNull.error.message, /unavailable or lost/);
  assert.equal(cache.getStats().compileErrors, 3);
  assert.equal(cache.getStats().activeCompiles, 0);

  // Device reset with late old-device rejection never leaks unhandled rejections and allows fresh compile.
  const devV3 = createManualDevice('dev-v3');
  cache.reset(devV3);
  const pReset = cache.compileRenderPipeline('after_reset', { label: 'after_reset' }, { canonicalKey: 'key-null' });
  const devV4 = createManualDevice('dev-v4');
  cache.reset(devV4);
  devV3.calls[0].reject(new Error('GPUDevice lost late'));
  assert.equal((await pReset).status, PIPELINE_STATUS.STALE);

  const pFresh = cache.compileRenderPipeline('after_reset', { label: 'after_reset_v4' }, { canonicalKey: 'key-null' });
  devV4.calls[0].resolve();
  assert.equal((await pFresh).status, PIPELINE_STATUS.READY);
  await tick();
  assert.deepEqual(unhandledRejections, []);
});

test('W263: bounded compile-latency ring computes p50CompileMs/p95CompileMs, wraps cleanly, and resetStats() resets telemetry without dropping live state', async () => {
  let now = 0;
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 1,
    compileLatencyRingSize: 20,
    nowFn: () => now,
  });

  // Initial stats before any samples.
  assert.equal(DEFAULT_COMPILE_LATENCY_RING_SIZE, 128);
  let stats = cache.getStats();
  assert.equal(stats.p50CompileMs, 0);
  assert.equal(stats.p95CompileMs, 0);
  assert.equal(stats.activeCompiles, 0);
  assert.equal(stats.coalescedCompiles, 0);
  assert.equal(stats.compileErrors, 0);
  assert.equal(stats.compileLatencyRingSize, 20);
  assert.equal(stats.compileLatencySampleCount, 0);

  // Record 20 deterministic compiles with latencies [1, 2, ..., 20] ms.
  for (let i = 1; i <= 20; i += 1) {
    const start = now;
    const p = cache.compileRenderPipeline(`lat_${i}`, { label: `lat_${i}` });
    now = start + i;
    device.calls[device.calls.length - 1].resolve();
    await p;
  }

  stats = cache.getStats();
  assert.equal(stats.compileLatencySampleCount, 20);
  assert.equal(stats.p50CompileMs, 10);
  assert.equal(stats.p95CompileMs, 19);
  assert.equal(stats.maxCompileMs, 20);

  let tel = cache.getTelemetry();
  assert.equal(tel.p50CompileMs, 10);
  assert.equal(tel.p95CompileMs, 19);
  assert.equal(tel.compileLatencySampleCount, 20);

  // Overwrite all 20 ring slots with slower/different latencies (ring stays bounded at 20).
  // Push 20 samples of [5, 5, ..., 5, 50] (19 samples of 5ms, 1 sample of 50ms -> p50=5, p95=5, max in ring=50).
  // Wait: nearest-rank p95 of 20 items is index ceil(0.95*20)-1 = 18 (19th item).
  // So pushing 18 samples of 4ms and 2 samples of 40ms yields sorted [4 x 18, 40, 40] -> p50=4, p95=40!
  for (let i = 0; i < 20; i += 1) {
    const dur = i < 18 ? 4 : 40;
    const start = now;
    const p = cache.compileComputePipeline(`wrap_${i}`, { label: `wrap_${i}` });
    now = start + dur;
    device.calls[device.calls.length - 1].resolve();
    await p;
  }

  stats = cache.getStats();
  assert.equal(stats.compileLatencySampleCount, 20, 'ring buffer capacity strictly bounded at 20');
  assert.equal(stats.p50CompileMs, 4);
  assert.equal(stats.p95CompileMs, 40);

  // Verify resetStats() clears all cumulative counters & latency ring while keeping cached pipelines and active work live!
  const inFlightP = cache.compileRenderPipeline('live_inflight', { label: 'live_inflight' }, { canonicalKey: 'live-key' });
  const coalescedLive = cache.compileRenderPipeline('live_alias', { label: 'live_inflight' }, { canonicalKey: 'live-key' });
  assert.equal(cache.getStats().activeCompiles, 1);
  assert.equal(cache.getStats().coalescedCompiles, 1);

  cache.resetStats();

  stats = cache.getStats();
  assert.equal(stats.activeCompiles, 1, 'live activeCompiles preserved across resetStats()');
  assert.equal(stats.coalescedCompiles, 0);
  assert.equal(stats.compileErrors, 0);
  assert.equal(stats.compiled, 0);
  assert.equal(stats.failed, 0);
  assert.equal(stats.p50CompileMs, 0);
  assert.equal(stats.p95CompileMs, 0);
  assert.equal(stats.avgCompileMs, 0);
  assert.equal(stats.maxCompileMs, 0);
  assert.equal(stats.compileLatencySampleCount, 0);
  assert.equal(stats.stallCount, 0);
  assert.equal(stats.deviceLostRejections, 0);
  assert.ok(cache.get('lat_1') !== null, 'cached pipelines preserved across resetStats()');

  // Complete the in-flight compile after resetStats() -> records cleanly into fresh stats.
  now += 12;
  device.calls[device.calls.length - 1].resolve();
  const [rLive, rAlias] = await Promise.all([inFlightP, coalescedLive]);
  await cache.whenIdle();

  assert.strictEqual(rLive.pipeline, rAlias.pipeline);
  stats = cache.getStats();
  assert.equal(stats.activeCompiles, 0);
  assert.equal(stats.compiled, 1);
  assert.equal(stats.compileLatencySampleCount, 1);
  assert.equal(stats.p50CompileMs, 12);
  assert.equal(stats.p95CompileMs, 12);
  assert.deepEqual(unhandledRejections, []);
});

test('W305: priority tiers (CRITICAL=0..BACKGROUND=3) enforce strict ordering under bounded concurrency [1, 16]', async () => {
  assert.deepEqual(PIPELINE_PRIORITY_TIER, {
    CRITICAL: 0,
    HIGH: 1,
    NORMAL: 2,
    BACKGROUND: 3,
  });
  assert.equal(MIN_CONCURRENT_COMPILES, 1);
  assert.equal(MAX_CONCURRENT_COMPILES, 16);
  assert.equal(DEFAULT_MAX_CONCURRENT_PIPELINES, 4);
  assert.equal(parsePriorityTier(PIPELINE_PRIORITY_TIER.CRITICAL), PIPELINE_PRIORITY_LANE.CRITICAL);
  assert.equal(parsePriorityTier(PIPELINE_PRIORITY_TIER.BACKGROUND), PIPELINE_PRIORITY_LANE.BACKGROUND);
  assert.equal(classifyPriorityTier(PIPELINE_PRIORITY_LANE.CRITICAL), 'critical');
  assert.equal(classifyPriorityTier(PIPELINE_PRIORITY_LANE.HIGH), 'high');
  assert.equal(classifyPriorityTier(PIPELINE_PRIORITY_LANE.NORMAL), 'normal');
  assert.equal(classifyPriorityTier(PIPELINE_PRIORITY_LANE.BACKGROUND), 'background');

  // Verify bounded concurrency clamping to [1, 16] (default 4).
  assert.equal(new AsyncPipelineCache().maxConcurrentCompiles, 4);
  assert.equal(new AsyncPipelineCache({ maxConcurrentCompiles: 1 }).maxConcurrentCompiles, 1);
  assert.equal(new AsyncPipelineCache({ maxConcurrentCompiles: 16 }).maxConcurrentCompiles, 16);
  assert.equal(new AsyncPipelineCache({ maxConcurrentCompiles: 32 }).maxConcurrentCompiles, 16);
  assert.equal(new AsyncPipelineCache({ maxConcurrentCompiles: 999 }).maxConcurrentCompiles, 16);
  assert.equal(new AsyncPipelineCache({ maxConcurrent: 64 }).maxConcurrent, 16);

  const clampCache = new AsyncPipelineCache({ device: createManualDevice(), maxConcurrentCompiles: 4 });
  assert.equal(clampCache.setMaxConcurrentCompiles(64), 16);
  assert.equal(clampCache.setMaxConcurrentCompiles(1), 1);
  assert.equal(clampCache.setMaxConcurrentCompiles(-5), 4);

  // Bounded concurrency cap = 2: occupy both slots, then enqueue mixed W305 tiers.
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 2 });

  const active0 = cache.prewarm('active_0', { label: 'active_0' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });
  const active1 = cache.prewarm('active_1', { label: 'active_1' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });

  const bgWorld1 = cache.prewarm('world_far_1', { label: 'world_far_1' }); // default BACKGROUND = 3
  const normProps = cache.prewarm('scene_props', { label: 'scene_props' }, { priority: PIPELINE_PRIORITY_TIER.NORMAL });
  const bgWorld2 = cache.prewarm('world_far_2', { label: 'world_far_2' }, { priority: PIPELINE_PRIORITY_TIER.BACKGROUND });
  const highHud = cache.prewarm('menu_hud', { label: 'menu_hud' }, { priority: PIPELINE_PRIORITY_TIER.HIGH });
  const critStart = cache.prewarm('start_screen', { label: 'start_screen' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });
  const critUiText = cache.compileRenderPipeline('ui_text', { label: 'ui_text' }, {
    priorityTier: PIPELINE_PRIORITY_TIER.CRITICAL,
  });
  const highCompute = cache.prewarm('menu_blur_cs', { label: 'menu_blur_cs' }, {
    kind: PIPELINE_KIND.COMPUTE,
    priority: PIPELINE_PRIORITY_TIER.HIGH,
  });

  assert.equal(device.calls.length, 2, 'bounded concurrency strictly capped at 2');
  const stats = cache.getStats();
  assert.equal(stats.activeCompiles, 2);
  assert.equal(stats.peakActiveCompiles, 2);
  assert.deepEqual(stats.queuedByPriority, {
    critical: 2,
    high: 2,
    normal: 1,
    background: 2,
  });

  // Drain one by one and confirm strict CRITICAL -> HIGH -> NORMAL -> BACKGROUND dispatch order (FIFO within tier).
  for (let i = 0; i < 9; i += 1) {
    assert.ok(device.inFlight <= 2, `concurrency cap violated: ${device.inFlight}`);
    device.calls[i].resolve();
    await tick();
  }
  const settled = await Promise.all([
    active0,
    active1,
    bgWorld1,
    normProps,
    bgWorld2,
    highHud,
    critStart,
    critUiText,
    highCompute,
  ]);
  await cache.whenIdle();

  assert.ok(settled.every((r) => r.status === PIPELINE_STATUS.READY));
  assert.equal(device.peakInFlight, 2);
  assert.deepEqual(
    device.calls.map((c) => c.descriptor.label),
    [
      'active_0',
      'active_1',
      'start_screen',
      'ui_text',
      'menu_hud',
      'menu_blur_cs',
      'scene_props',
      'world_far_1',
      'world_far_2',
    ],
  );
  assert.deepEqual(cache.getStats().queuedByPriority, {
    critical: 0,
    high: 0,
    normal: 0,
    background: 0,
  });

  // Batch prewarm([...]) on an idle cache dispatches CRITICAL/HIGH into active slots first while
  // preserving caller's original index order in the resolved array.
  const batchDev = createManualDevice('batch');
  const batchCache = new AsyncPipelineCache({ device: batchDev, maxConcurrentCompiles: 2 });
  const batchPromise = batchCache.prewarm([
    { id: 'b_bg', descriptor: { label: 'b_bg' }, priority: PIPELINE_PRIORITY_TIER.BACKGROUND },
    { id: 'b_norm', descriptor: { label: 'b_norm' }, priority: PIPELINE_PRIORITY_TIER.NORMAL },
    { id: 'b_crit', descriptor: { label: 'b_crit' }, priority: PIPELINE_PRIORITY_TIER.CRITICAL },
    { id: 'b_high', descriptor: { label: 'b_high' }, priority: PIPELINE_PRIORITY_TIER.HIGH },
  ]);

  assert.deepEqual(
    batchDev.calls.map((c) => c.descriptor.label),
    ['b_crit', 'b_high'],
    'batch prewarm fills initial slots with CRITICAL and HIGH ahead of NORMAL/BACKGROUND',
  );
  assert.deepEqual(batchCache.getStats().queuedByPriority, {
    critical: 0,
    high: 0,
    normal: 1,
    background: 1,
  });

  for (let i = 0; i < 4; i += 1) {
    batchDev.calls[i].resolve();
    await tick();
  }
  const batchResults = await batchPromise;
  assert.deepEqual(
    batchResults.map((r) => r.id),
    ['b_bg', 'b_norm', 'b_crit', 'b_high'],
    'batch prewarm resolves results aligned 1:1 with caller request order',
  );
  assert.deepEqual(
    batchDev.calls.map((c) => c.descriptor.label),
    ['b_crit', 'b_high', 'b_norm', 'b_bg'],
  );
});

test('W305: coalescing duplicate keys elevates queued BACKGROUND request to CRITICAL without double-queuing', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1 });

  // Occupy the single compiler slot.
  const active = cache.prewarm('active_slot', { label: 'active_slot' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });

  // Queue BACKGROUND, NORMAL, and HIGH prewarm jobs behind the active compile.
  const bgWorld = cache.prewarm('world_mesh_bg', { label: 'world_mesh' }, {
    canonicalKey: 'pso-world-mesh',
    priority: PIPELINE_PRIORITY_TIER.BACKGROUND,
  });
  const bgSameId = cache.prewarm('menu_bg_shader', { label: 'menu_bg_shader' }, {
    priority: PIPELINE_PRIORITY_TIER.BACKGROUND,
  });
  const normTerrain = cache.prewarm('terrain_norm', { label: 'terrain_norm' }, {
    canonicalKey: 'pso-terrain',
    priority: PIPELINE_PRIORITY_TIER.NORMAL,
  });
  const highUi = cache.prewarm('hud_high', { label: 'hud_high' }, {
    priority: PIPELINE_PRIORITY_TIER.HIGH,
  });

  assert.deepEqual(cache.getStats().queuedByPriority, {
    critical: 0,
    high: 1,
    normal: 1,
    background: 2,
  });

  // Urgent draw needs 'pso-world-mesh' right now -> coalesces onto queued BACKGROUND job & elevates to CRITICAL!
  const urgentDrawAlias = cache.compileRenderPipeline('urgent_world_draw', { label: 'world_mesh' }, {
    canonicalKey: 'pso-world-mesh',
    priorityTier: PIPELINE_PRIORITY_TIER.CRITICAL,
  });

  // Same-id prewarm elevates 'menu_bg_shader' from BACKGROUND -> CRITICAL and returns exact same promise.
  const urgentSameId = cache.prewarm('menu_bg_shader', { label: 'menu_bg_shader' }, {
    priority: PIPELINE_PRIORITY_TIER.CRITICAL,
  });
  assert.strictEqual(urgentSameId, bgSameId);

  // Lower-priority duplicate arriving for already-CRITICAL job must NOT demote it.
  const lowDuplicate = cache.prewarm('world_mesh_low_dup', { label: 'world_mesh' }, {
    canonicalKey: 'pso-world-mesh',
    priority: PIPELINE_PRIORITY_TIER.BACKGROUND,
  });

  // Explicit promoteTier() elevates 'pso-terrain' from NORMAL -> HIGH (after hud_high? no, terrain_norm has earlier seq!).
  assert.equal(cache.promoteTier('pso-terrain', PIPELINE_PRIORITY_TIER.HIGH), true);
  assert.equal(cache.promoteTier('pso-terrain', PIPELINE_PRIORITY_TIER.NORMAL), false, 'never demotes');

  const stats = cache.getStats();
  assert.equal(stats.queued, 4, 'coalesced duplicates never double-queue');
  assert.equal(stats.coalescedCompiles, 3, 'urgentDrawAlias + urgentSameId + lowDuplicate coalesced');
  assert.deepEqual(stats.queuedByPriority, {
    critical: 2,
    high: 2,
    normal: 0,
    background: 0,
  });

  // Drain all 5 unique compiles.
  for (let i = 0; i < 5; i += 1) {
    device.calls[i].resolve();
    await tick();
  }
  const [rActive, rBgWorld, rUrgentAlias, rLowDup, rBgSameId, rNormTerrain, rHighUi] = await Promise.all([
    active,
    bgWorld,
    urgentDrawAlias,
    lowDuplicate,
    bgSameId,
    normTerrain,
    highUi,
  ]);
  await cache.whenIdle();

  assert.equal(device.calls.length, 5, 'zero duplicate createRenderPipelineAsync calls');
  assert.deepEqual(
    device.calls.map((c) => c.descriptor.label),
    ['active_slot', 'world_mesh', 'menu_bg_shader', 'terrain_norm', 'hud_high'],
  );
  assert.strictEqual(rBgWorld.pipeline, rUrgentAlias.pipeline);
  assert.strictEqual(rBgWorld.pipeline, rLowDup.pipeline);
  assert.equal(rActive.status, PIPELINE_STATUS.READY);
  assert.equal(rBgSameId.status, PIPELINE_STATUS.READY);
  assert.equal(rNormTerrain.status, PIPELINE_STATUS.READY);
  assert.equal(rHighUi.status, PIPELINE_STATUS.READY);
});

test('W305: error recovery under priority tiers frees slots, evicts failed keys, drains highest priority, and leaks zero rejections', async () => {
  const device = createManualDevice();
  const origRender = device.createRenderPipelineAsync;
  device.createRenderPipelineAsync = (desc) => {
    if (desc.label === 'crit_sync_throw') {
      throw new Error('Tint sync validation error');
    }
    return origRender(desc);
  };

  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1, quarantineFailed: false });

  const failCrit = cache.prewarm('fail_crit', { label: 'fail_crit' }, {
    canonicalKey: 'key-crit-fail',
    priority: PIPELINE_PRIORITY_TIER.CRITICAL,
  });
  const bgQueued = cache.prewarm('bg_after_err', { label: 'bg_after_err' }, {
    priority: PIPELINE_PRIORITY_TIER.BACKGROUND,
  });
  const syncThrowCrit = cache.prewarm('crit_sync', { label: 'crit_sync_throw' }, {
    canonicalKey: 'key-sync-throw',
    priority: PIPELINE_PRIORITY_TIER.CRITICAL,
  });
  const highQueued = cache.prewarm('high_after_err', { label: 'high_after_err' }, {
    priority: PIPELINE_PRIORITY_TIER.HIGH,
  });

  // Reject active CRITICAL compile -> slot frees -> crit_sync throws synchronously -> slot frees -> high_after_err runs ahead of bg!
  device.calls[0].reject(new Error('D3D12 PSO compile rejected'));
  const [resFail, resSync] = await Promise.all([failCrit, syncThrowCrit]);
  await tick();

  assert.equal(resFail.status, PIPELINE_STATUS.FAILED);
  assert.equal(resSync.status, PIPELINE_STATUS.FAILED);
  assert.equal(cache.getStats().compileErrors, 2);
  assert.equal(cache.getStats().activeCompiles, 1);
  assert.equal(device.calls[1].descriptor.label, 'high_after_err');

  device.calls[1].resolve();
  await highQueued;
  assert.equal(device.calls[2].descriptor.label, 'bg_after_err');
  device.calls[2].resolve();
  await bgQueued;

  // Evicted failed dedupe key retries cleanly at CRITICAL tier.
  const retryCrit = cache.prewarm('fail_crit_retry', { label: 'fail_crit_fixed' }, {
    canonicalKey: 'key-crit-fail',
    priority: PIPELINE_PRIORITY_TIER.CRITICAL,
  });
  assert.equal(device.calls.length, 4);
  device.calls[3].resolve();
  assert.equal((await retryCrit).status, PIPELINE_STATUS.READY);

  // Batch prewarm gracefully fails malformed entries without throwing or rejecting.
  const malformedBatch = await cache.prewarm([null]);
  assert.equal(malformedBatch.length, 1);
  assert.equal(malformedBatch[0].status, PIPELINE_STATUS.FAILED);
  await cache.whenIdle();
  assert.deepEqual(unhandledRejections, []);
});

test('W305: sanitized additive telemetry (queuedByPriority, activeCompiles, peakActiveCompiles, compileStallCount, avgCompileMs) and resetStats()', async () => {
  let now = 500;
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    stallThresholdMs: 16,
    nowFn: () => now,
  });

  let stats = cache.getStats();
  assert.deepEqual(stats.queuedByPriority, { critical: 0, high: 0, normal: 0, background: 0 });
  assert.equal(stats.activeCompiles, 0);
  assert.equal(stats.peakActiveCompiles, 0);
  assert.equal(stats.compileStallCount, 0);
  assert.equal(stats.avgCompileMs, 0);

  // Launch 2 active compiles + 2 queued compiles (1 HIGH, 1 BACKGROUND).
  const c0 = cache.prewarm('c0', { label: 'c0' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });
  const c1 = cache.prewarm('c1', { label: 'c1' }, { priority: PIPELINE_PRIORITY_TIER.CRITICAL });
  const qHigh = cache.prewarm('q_high', { label: 'q_high' }, { priority: PIPELINE_PRIORITY_TIER.HIGH });
  const qBg = cache.prewarm('q_bg', { label: 'q_bg' }, { priority: PIPELINE_PRIORITY_TIER.BACKGROUND });

  stats = cache.getStats();
  assert.equal(stats.activeCompiles, 2);
  assert.equal(stats.peakActiveCompiles, 2);
  assert.deepEqual(stats.queuedByPriority, { critical: 0, high: 1, normal: 0, background: 1 });

  // t=510: c0 resolves in 10ms (< 16ms -> no stall); q_high starts at t=510.
  now = 510;
  device.calls[0].resolve();
  await c0;
  stats = cache.getStats();
  assert.equal(stats.compileStallCount, 0);
  assert.equal(stats.avgCompileMs, 10);
  assert.deepEqual(stats.queuedByPriority, { critical: 0, high: 0, normal: 0, background: 1 });

  // t=530: c1 resolves in 30ms (>= 16ms -> stall #1); q_bg starts at t=530.
  now = 530;
  device.calls[1].resolve();
  await c1;
  stats = cache.getStats();
  assert.equal(stats.compileStallCount, 1);
  assert.equal(stats.avgCompileMs, 20); // (10 + 30) / 2
  assert.equal(stats.peakActiveCompiles, 2);

  // Mid-flight resetStats(): clears cumulative stall/latency counters while preserving live active compiles & cached PSOs.
  cache.resetStats();
  stats = cache.getStats();
  assert.equal(stats.activeCompiles, 2);
  assert.equal(stats.peakActiveCompiles, 2, 'live active floor preserved');
  assert.equal(stats.compileStallCount, 0);
  assert.equal(stats.avgCompileMs, 0);
  assert.ok(cache.get('c0') !== null, 'cached pipelines preserved across resetStats()');

  // Complete q_high (550 - 510 = 40ms -> stall #1 post-reset) and q_bg (550 - 530 = 20ms -> stall #2 post-reset).
  now = 550;
  device.calls[2].resolve();
  device.calls[3].resolve();
  await Promise.all([qHigh, qBg]);
  await cache.whenIdle();

  stats = cache.getStats();
  const tel = cache.getTelemetry();
  assert.equal(stats.activeCompiles, 0);
  assert.equal(stats.peakActiveCompiles, 2);
  assert.equal(stats.compileStallCount, 2);
  assert.equal(stats.avgCompileMs, 30); // (40 + 20) / 2
  assert.deepEqual(stats.queuedByPriority, { critical: 0, high: 0, normal: 0, background: 0 });
  assert.equal(tel.peakActiveCompiles, 2);
  assert.equal(tel.compileStallCount, 2);
  assert.deepEqual(tel.queuedByPriority, { critical: 0, high: 0, normal: 0, background: 0 });

  // Idle resetStats() clears peakActiveCompiles, compileStallCount, and avgCompileMs to 0.
  cache.resetStats();
  stats = cache.getStats();
  assert.equal(stats.activeCompiles, 0);
  assert.equal(stats.peakActiveCompiles, 0);
  assert.equal(stats.compileStallCount, 0);
  assert.equal(stats.avgCompileMs, 0);
  assert.deepEqual(stats.queuedByPriority, { critical: 0, high: 0, normal: 0, background: 0 });

  // Verify UMD worker export exposes W305 symbols & prewarm().
  const source = readFileSync(new URL('../web/workers/async_pipeline_cache.js', import.meta.url), 'utf8');
  const workerGlobal = {};
  workerGlobal.self = workerGlobal;
  workerGlobal.globalThis = workerGlobal;
  vm.runInNewContext(source, workerGlobal, { filename: 'async_pipeline_cache.js' });
  const umd = workerGlobal.PlayGta6AsyncPipelineCache;
  assert.deepEqual({ ...umd.PIPELINE_PRIORITY_TIER }, PIPELINE_PRIORITY_TIER);
  assert.equal(umd.MIN_CONCURRENT_COMPILES, 1);
  assert.equal(umd.MAX_CONCURRENT_COMPILES, 16);
  assert.equal(typeof new umd.AsyncPipelineCache().prewarm, 'function');
  assert.equal(typeof new umd.AsyncPipelineCache().promoteTier, 'function');
  assert.deepEqual(unhandledRejections, []);
});

test('W379: 3D scene-transition drawn-first scheduling (compileOnDraw / promoteOnDraw / markDrawn) with bounded concurrency', async () => {
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 2 });

  // Fill active slots and queue a burst of 6 background world-load prewarm shaders.
  const active0 = cache.prewarm('world_slot_0', { label: 'world_slot_0' });
  const active1 = cache.prewarm('world_slot_1', { label: 'world_slot_1' });
  const prewarmList = [];
  for (let i = 0; i < 6; i += 1) {
    prewarmList.push(
      cache.prewarm(`world_bg_${i}`, { label: `world_bg_${i}` }, {
        canonicalKey: `key-world-${i}`,
        priority: PIPELINE_PRIORITY_TIER.BACKGROUND,
      }),
    );
  }

  // Scene enters 3D world: active draw calls need world_bg_4 (via dedupeKey), world_bg_2 (via id),
  // and a brand-new character shader via compileOnDraw.
  assert.equal(cache.promoteOnDraw('key-world-4'), true);
  assert.equal(cache.markDrawn('world_bg_2'), true);
  const drawChar = cache.compileOnDraw('char_skin', { label: 'char_skin' });
  const drawComp = cache.compileOnDraw('cull_cs', { label: 'cull_cs' }, { kind: PIPELINE_KIND.COMPUTE });

  assert.equal(device.calls.length, 2, 'bounded concurrency never exceeded');
  const tel = cache.getTelemetry();
  assert.equal(tel.queuedByPriority.critical, 4);
  assert.equal(tel.queuedByPriority.background, 4);
  assert.equal(tel.drawPreemptions, 4);

  for (let i = 0; i < 10; i += 1) {
    assert.ok(device.inFlight <= 2, `concurrency cap 2 violated: ${device.inFlight}`);
    device.calls[i].resolve();
    await tick();
  }
  await Promise.all([active0, active1, ...prewarmList, drawChar, drawComp]);
  await cache.whenIdle();

  // Drawn-first shaders (world_bg_2 seq=5, world_bg_4 seq=7, char_skin seq=9, cull_cs seq=10)
  // MUST all compile strictly ahead of remaining background prewarm shaders (0, 1, 3, 5).
  assert.deepEqual(
    device.calls.map((c) => c.descriptor.label),
    [
      'world_slot_0',
      'world_slot_1',
      'world_bg_2',
      'world_bg_4',
      'char_skin',
      'cull_cs',
      'world_bg_0',
      'world_bg_1',
      'world_bg_3',
      'world_bg_5',
    ],
  );
  assert.equal(device.peakInFlight, 2);
  assert.deepEqual(unhandledRejections, []);
});

test('W379: sanitized failure-reason classification, quarantine short-circuiting, LRU eviction, clearQuarantine, and UMD exports', async () => {
  assert.equal(DEFAULT_MAX_QUARANTINED_PIPELINES, 512);
  assert.equal(classifyCompileFailureReason(Object.assign(new Error('GPUDevice was lost'), { name: 'GPUDeviceLostError' })), PIPELINE_FAILURE_REASON.DEVICE_LOST);
  assert.equal(classifyCompileFailureReason(new Error('AsyncPipelineCache: createRenderPipelineAsync resolved no pipeline')), PIPELINE_FAILURE_REASON.NULL_PIPELINE);
  assert.equal(classifyCompileFailureReason(new Error('bind group layout mismatch at @group(1)')), PIPELINE_FAILURE_REASON.LAYOUT_MISMATCH);
  assert.equal(classifyCompileFailureReason(new Error('unsupported storage texture format bgra8unorm')), PIPELINE_FAILURE_REASON.UNSUPPORTED_FEATURE);
  assert.equal(classifyCompileFailureReason(new Error('Tint WGSL syntax error in C:\\Users\\dev\\secret.wgsl')), PIPELINE_FAILURE_REASON.WGSL_COMPILE);
  assert.equal(classifyCompileFailureReason(Object.assign(new Error('bad state'), { name: 'GPUValidationError' })), PIPELINE_FAILURE_REASON.VALIDATION);
  assert.equal(classifyCompileFailureReason(new Error('opaque driver glitch')), PIPELINE_FAILURE_REASON.OTHER);

  const device = createManualDevice('quarantine-dev');
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 4, maxQuarantined: 3 });

  const f1 = cache.compileRenderPipeline('q_wgsl', { label: 'q_wgsl' }, { canonicalKey: 'ck-wgsl' });
  const f2 = cache.compileRenderPipeline('q_layout', { label: 'q_layout' }, { canonicalKey: 'ck-layout' });
  const f3 = cache.compileComputePipeline('q_feat', { label: 'q_feat' }, { canonicalKey: 'ck-feat' });
  const fLost = cache.compileRenderPipeline('q_lost', { label: 'q_lost' }, { canonicalKey: 'ck-lost' });

  device.calls[0].reject(new Error('WGSL compile error in /Users/alice/gta6/shader.wgsl'));
  device.calls[1].reject(new Error('pipeline layout mismatch'));
  device.calls[2].reject(new Error('feature shader-f16 not supported'));
  device.calls[3].reject(new Error('GPUDevice was lost'));

  await Promise.all([f1, f2, f3, fLost]);
  await cache.whenIdle();

  assert.equal(cache.isQuarantined('q_wgsl'), true);
  assert.equal(cache.isQuarantined('ck-wgsl', PIPELINE_KIND.RENDER), true);
  assert.equal(cache.isQuarantined('ck-wgsl', PIPELINE_KIND.COMPUTE), false, 'namespaces isolated');
  assert.equal(cache.isQuarantined('q_lost'), false, 'device_lost not quarantined');

  // Hit q_wgsl twice so it refreshes to MRU in the bounded LRU quarantine set!
  const h1 = await cache.compileRenderPipeline('q_wgsl', { label: 'q_wgsl' });
  const h2 = await cache.compileRenderPipeline('q_wgsl_dup', { label: 'q_wgsl' }, { canonicalKey: 'ck-wgsl' });
  assert.equal(h1.status, PIPELINE_STATUS.FAILED);
  assert.equal(h1.quarantined, true);
  assert.equal(h1.reason, PIPELINE_FAILURE_REASON.WGSL_COMPILE);
  assert.equal(h2.quarantined, true);
  assert.equal(h2.reason, PIPELINE_FAILURE_REASON.WGSL_COMPILE);
  assert.equal(device.calls.length, 4, 'zero duplicate device calls for quarantined pipelines');

  // Adding a 4th quarantined pipeline with maxQuarantined=3 must evict q_layout (LRU), keeping q_wgsl (touched!).
  const f4 = cache.compileRenderPipeline('q_null', { label: 'q_null' });
  device.calls[4].resolve(null);
  const r4 = await f4;
  assert.equal(r4.status, PIPELINE_STATUS.FAILED);
  assert.equal(r4.reason, PIPELINE_FAILURE_REASON.NULL_PIPELINE);
  assert.equal(cache.isQuarantined('q_layout'), false, 'LRU entry evicted');
  assert.equal(cache.isQuarantined('q_wgsl'), true, 'recently hit entry protected by LRU');
  assert.equal(cache.isQuarantined('q_feat'), true);
  assert.equal(cache.isQuarantined('q_null'), true);

  const summary = cache.getQuarantineSummary();
  assert.equal(summary.totalQuarantined, 3);
  assert.equal(summary.quarantineHits, 2);
  assert.equal(summary.evictions, 1);
  assert.equal(summary.byReason.wgsl_compile, 1);
  assert.equal(summary.byReason.unsupported_feature, 1);
  assert.equal(summary.byReason.null_pipeline, 1);
  assert.equal(summary.byReason.layout_mismatch, 0);
  assert.equal(summary.hitsByReason.wgsl_compile, 2);
  assert.equal(summary.failuresByReason.device_lost, 1);
  assert.doesNotMatch(JSON.stringify(summary), /Users|alice|gta6|shader\.wgsl/);

  const tel = cache.getTelemetry();
  assert.equal(tel.quarantinedCount, 3);
  assert.equal(tel.quarantineHits, 2);
  assert.equal(tel.quarantineEvictions, 1);
  assert.deepEqual(tel.quarantinedByReason, summary.byReason);

  // resetStats() zeroes hit/eviction counters while keeping active quarantine entries intact.
  cache.resetStats();
  assert.equal(cache.getQuarantineSummary().quarantineHits, 0);
  assert.equal(cache.getQuarantineSummary().totalQuarantined, 3);

  // clearQuarantine() removes all and allows recompilation.
  assert.equal(cache.clearQuarantine(), 3);
  assert.equal(cache.getQuarantineSummary().totalQuarantined, 0);
  const retry = cache.compileRenderPipeline('q_wgsl', { label: 'q_wgsl_ok' }, { canonicalKey: 'ck-wgsl' });
  device.calls[5].resolve();
  assert.equal((await retry).status, PIPELINE_STATUS.READY);

  // UMD classic-worker sandbox check for W379 symbols.
  const source = readFileSync(new URL('../web/workers/async_pipeline_cache.js', import.meta.url), 'utf8');
  const sandbox = {};
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(source, sandbox, { filename: 'async_pipeline_cache.js' });
  const umd = sandbox.PlayGta6AsyncPipelineCache;
  assert.equal(umd.DEFAULT_MAX_QUARANTINED_PIPELINES, 512);
  assert.equal(typeof umd.classifyCompileFailureReason, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.compileOnDraw, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.promoteOnDraw, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.markDrawn, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.isQuarantined, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.clearQuarantine, 'function');
  assert.equal(typeof umd.AsyncPipelineCache.prototype.getQuarantineSummary, 'function');
  assert.deepEqual(unhandledRejections, []);
});

test('#2419/#663: compute pipelines are never starved behind render bursts (quota interleaving & time aging) while DEMAND/HIGH still preempt', async () => {
  // 1) Quota-based interleaving: 3 queued compute jobs + 12 default render jobs under maxConcurrentCompiles=1.
  //    First 4 renders run ahead of compute (preserving short UI bursts), then compute interleaves every 4 renders!
  const devQuota = createManualDevice('quota');
  let nowQuota = 0;
  const cacheQuota = new AsyncPipelineCache({
    device: devQuota,
    maxConcurrentCompiles: 1,
    prioritizeGraphics: true,
    maxConsecutiveRendersBeforeCompute: 4,
    computeStarvationMs: 10000, // isolate count quota
    nowFn: () => nowQuota,
  });

  const pActive = cacheQuota.compileRenderPipeline('active', { label: 'active' });
  const cPromises = [
    cacheQuota.compileComputePipeline('c0', { label: 'c0' }),
    cacheQuota.compileComputePipeline('c1', { label: 'c1' }),
    cacheQuota.compileComputePipeline('c2', { label: 'c2' }),
  ];
  const rPromises = [];
  for (let i = 0; i < 12; i += 1) {
    rPromises.push(cacheQuota.compileRenderPipeline(`r${i}`, { label: `r${i}` }));
  }

  for (let i = 0; i < 16; i += 1) {
    devQuota.calls[i].resolve();
    await tick();
  }
  await Promise.all([pActive, ...cPromises, ...rPromises]);
  await cacheQuota.whenIdle();

  const labels = devQuota.calls.map((c) => c.descriptor.label);
  assert.deepEqual(
    labels,
    ['active', 'r0', 'r1', 'r2', 'r3', 'c0', 'r4', 'r5', 'r6', 'r7', 'c1', 'r8', 'r9', 'r10', 'r11', 'c2'],
    'compute pipelines must interleave after every 4 default renders instead of waiting behind all 12',
  );
  assert.equal(cacheQuota.getTelemetry().computeStarvationBoosts, 2);
  assert.equal(cacheQuota.getStats().computeStarvationBoosts, 2);

  // 2) Time-based aging: slow renders (>= 500ms) immediately yield next freed slot to waiting compute,
  //    while DEMAND/HIGH render pipelines still preempt aged compute and BACKGROUND compute does NOT preempt NORMAL render.
  const devAge = createManualDevice('age');
  let nowAge = 1000;
  const cacheAge = new AsyncPipelineCache({
    device: devAge,
    maxConcurrentCompiles: 1,
    prioritizeGraphics: true,
    maxConsecutiveRendersBeforeCompute: 100, // isolate time-based aging
    computeStarvationMs: 500,
    nowFn: () => nowAge,
  });

  const a0 = cacheAge.compileRenderPipeline('a0', { label: 'a0' });
  const cBg = cacheAge.compileComputePipeline('c_bg', { label: 'c_bg' }, { priority: 'background' });
  const cWait = cacheAge.compileComputePipeline('c_wait', { label: 'c_wait' });
  const rNorm0 = cacheAge.compileRenderPipeline('r_norm0', { label: 'r_norm0' });
  const rNorm1 = cacheAge.compileRenderPipeline('r_norm1', { label: 'r_norm1' });
  const rDemand = cacheAge.compileOnDraw('r_demand', { label: 'r_demand' });

  // Advance clock by 600ms (> 500ms starvation threshold): DEMAND still dispatches FIRST!
  nowAge = 1600;
  devAge.calls[0].resolve(); // finish a0
  await tick();
  assert.equal(devAge.calls[1].descriptor.label, 'r_demand', 'DEMAND render must still preempt aged compute');

  // Next slot freed at t=1700ms: aged normal compute c_wait MUST preempt r_norm0/r_norm1!
  nowAge = 1700;
  devAge.calls[1].resolve(); // finish r_demand
  await tick();
  assert.equal(devAge.calls[2].descriptor.label, 'c_wait', 'aged compute must preempt normal renders after 500ms');

  // Remaining queue has r_norm0, r_norm1, and c_bg (BACKGROUND): normal renders MUST run ahead of BACKGROUND compute!
  nowAge = 3000;
  devAge.calls[2].resolve(); // finish c_wait
  await tick();
  assert.equal(devAge.calls[3].descriptor.label, 'r_norm0');
  devAge.calls[3].resolve();
  await tick();
  assert.equal(devAge.calls[4].descriptor.label, 'r_norm1');
  devAge.calls[4].resolve();
  await tick();
  assert.equal(devAge.calls[5].descriptor.label, 'c_bg');
  devAge.calls[5].resolve();
  await Promise.all([a0, cBg, cWait, rNorm0, rNorm1, rDemand]);
  assert.equal(cacheAge.getTelemetry().computeStarvationBoosts, 1);
  assert.deepEqual(unhandledRejections, []);
});

test('#2419/#663: dedupeKey coalescing propagates retried flag after completion and preserves onStart/onSettle across owner deletion', async () => {
  const device = createManualDevice('dedupe-lifecycle');
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1 });

  // Part A: Primary fails, fallback succeeds (retried=true) -> BOTH in-flight waiter B and post-completion waiter C receive retried=true!
  const pA = cache.compileRenderPipeline(
    'retry_a',
    { label: 'primary_explicit' },
    { dedupeKey: 'k-retry', fallbackDescriptor: { label: 'fallback_auto' } },
  );
  const pB = cache.compileRenderPipeline(
    'retry_b',
    { label: 'primary_explicit_b' },
    { dedupeKey: 'k-retry', fallbackDescriptor: { label: 'fallback_auto_b' } },
  );
  assert.equal(device.calls.length, 1);
  device.calls[0].reject(new Error('explicit layout rejected'));
  await tick();
  assert.equal(device.calls.length, 2);
  assert.equal(device.calls[1].descriptor.label, 'fallback_auto');
  device.calls[1].resolve({ tag: 'shared-auto-pipeline' });

  const [resA, resB] = await Promise.all([pA, pB]);
  assert.equal(resA.status, PIPELINE_STATUS.READY);
  assert.equal(resA.retried, true);
  assert.equal(resB.status, PIPELINE_STATUS.READY);
  assert.equal(resB.dedupe, true);
  assert.equal(resB.retried, true);
  assert.strictEqual(resB.pipeline, resA.pipeline);

  // Waiter C arrives AFTER completion -> completed dedupe hit MUST still propagate retried=true with zero extra compiles!
  const resC = await cache.compileRenderPipeline(
    'retry_c',
    { label: 'primary_explicit_c' },
    { dedupeKey: 'k-retry', fallbackDescriptor: { label: 'fallback_auto_c' } },
  );
  assert.equal(device.calls.length, 2, 'completed dedupe hit must not recompile');
  assert.equal(resC.status, PIPELINE_STATUS.READY);
  assert.equal(resC.dedupe, true);
  assert.equal(resC.retried, true, 'completed dedupe hit must propagate retried=true from fallback compile');
  assert.strictEqual(resC.pipeline, resA.pipeline);

  // Part B: Queued owner A with onStart/onSettle is deleted while coalesced waiter B is still waiting ->
  // ownership transfers cleanly to B's onStart/onSettle instead of cancelling B!
  const blocker = cache.compileRenderPipeline('blocker', { label: 'blocker' });
  const events = [];
  const qA = cache.compileRenderPipeline('q_a', null, {
    dedupeKey: 'k-xfer',
    onStart: (ownerId) => {
      events.push(`startA:${ownerId}`);
      return { descriptor: { label: 'built_by_a' } };
    },
    onSettle: (ownerId) => events.push(`settleA:${ownerId}`),
  });
  const qB = cache.compileRenderPipeline('q_b', null, {
    dedupeKey: 'k-xfer',
    onStart: (ownerId) => {
      events.push(`startB:${ownerId}`);
      return { descriptor: { label: 'built_by_b' } };
    },
    onSettle: (ownerId) => events.push(`settleB:${ownerId}`),
  });

  // Delete owner q_a BEFORE blocker finishes.
  assert.equal(cache.delete('q_a'), true);
  assert.equal((await qA).status, PIPELINE_STATUS.DELETED);

  // Finish blocker -> q_b's onStart must run and compile once!
  device.calls[2].resolve();
  await tick();
  assert.equal(device.calls.length, 4);
  assert.equal(device.calls[3].descriptor.label, 'built_by_b');
  device.calls[3].resolve({ tag: 'compiled-by-b' });
  const resQB = await qB;
  await blocker;
  await cache.whenIdle();

  assert.equal(resQB.status, PIPELINE_STATUS.READY);
  assert.equal(resQB.pipeline.tag, 'compiled-by-b');
  assert.deepEqual(events, ['startB:q_b', 'settleB:q_b']);
  assert.deepEqual(unhandledRejections, []);
});

test('#2419/#663: mega-shader (>= 512 KiB) deprioritization and strict two-way serialization', async () => {
  assert.equal(DEFAULT_MEGA_SHADER_WGSL_BYTES, 512 * 1024);

  const makeTaggedMod = (hash, bytes) => {
    const mod = { kind: 'GPUShaderModule', hash };
    Object.defineProperty(mod, '__pg6Shader', { value: { hash, bytes }, configurable: true });
    return mod;
  };
  const makeComputeDesc = (label, bytes) => ({
    label,
    layout: 'auto',
    compute: { module: makeTaggedMod(label, bytes), entryPoint: 'cs_main' },
  });
  const makeRenderDesc = (label, vsBytes, fsBytes) => ({
    label,
    layout: 'auto',
    vertex: { module: makeTaggedMod(`${label}_vs`, vsBytes), entryPoint: 'vs_main' },
    fragment: { module: makeTaggedMod(`${label}_fs`, fsBytes), entryPoint: 'fs_main' },
  });

  // 1) Mega waits for in-flight normal compiles to drain, AND normal shaders deprioritize mega!
  const dev = createManualDevice('mega-serial');
  const cache = new AsyncPipelineCache({ device: dev, maxConcurrentCompiles: 4 });
  assert.equal(cache.megaShaderWgslBytes, 512 * 1024);

  // Start 1 normal render shader (occupies 1 of 4 slots).
  const pNorm0 = cache.compileRenderPipeline('norm0', makeRenderDesc('norm0', 8192, 16384));
  assert.equal(dev.calls.length, 1);
  assert.equal(dev.inFlight, 1);

  // Enqueue a 1.08 MiB mega compute shader while norm0 is in-flight (3 slots are still free!).
  // Strict serialization: mega MUST NOT launch while inFlight > 0!
  const pMega0 = cache.compileComputePipeline('mega0', makeComputeDesc('mega0', 1_081_797));
  assert.equal(dev.calls.length, 1, 'mega-shader must wait until inFlight === 0 even with free slots');
  assert.equal(cache.getTelemetry().queuedMegaCount, 1);
  assert.equal(cache.getTelemetry().megaInFlight, 0);

  // Enqueue normal shaders (both render and compute, plus explicit options.wgslBytes) behind mega0:
  // they MUST bypass mega0 and run concurrently with norm0!
  const pNorm1 = cache.compileComputePipeline('norm1', makeComputeDesc('norm1', 32 * 1024));
  const pNorm2 = cache.compileRenderPipeline('norm2', makeRenderDesc('norm2', 12 * 1024, 24 * 1024));
  assert.equal(dev.calls.length, 3, 'normal shaders must bypass queued mega-shader and run concurrently');
  assert.deepEqual(
    dev.calls.map((c) => c.descriptor.label),
    ['norm0', 'norm1', 'norm2'],
  );
  assert.equal(dev.inFlight, 3);

  // Finish norm0 and norm1 (inFlight drops 3 -> 1): mega0 MUST STILL WAIT while norm2 is in-flight!
  dev.calls[0].resolve();
  dev.calls[1].resolve();
  await tick();
  assert.equal(dev.inFlight, 1);
  assert.equal(dev.calls.length, 3, 'mega-shader must still wait while any normal compile is in-flight');

  // Finish norm2 (inFlight drops 1 -> 0): NOW mega0 launches ALONE!
  dev.calls[2].resolve();
  await tick();
  assert.equal(dev.calls.length, 4);
  assert.equal(dev.calls[3].descriptor.label, 'mega0');
  assert.equal(dev.inFlight, 1);
  assert.equal(cache.getTelemetry().megaInFlight, 1);
  assert.equal(cache.getTelemetry().megaShaderCompiles, 1);
  assert.equal(cache.isAtCapacity(), true, 'isAtCapacity must be true while a mega-shader is in-flight');

  // 2) Reverse direction: while mega0 is in-flight, newly arriving normal & mega shaders MUST WAIT!
  const pAfterMegaA = cache.compileRenderPipeline('after_a', makeRenderDesc('after_a', 4096, 4096));
  const pAfterMegaB = cache.compileComputePipeline('after_b', makeComputeDesc('after_b', 8192));
  const pMega1 = cache.compileComputePipeline('mega1', { label: 'mega1' }, { wgslBytes: 600 * 1024 });
  assert.equal(dev.calls.length, 4, 'no new compiles may launch concurrently while a mega-shader is in-flight');
  assert.equal(dev.inFlight, 1);
  assert.equal(cache.getTelemetry().queuedCount, 3);
  assert.equal(cache.getTelemetry().queuedMegaCount, 1);

  // Finish mega0 -> normal shaders after_a and after_b launch concurrently ahead of mega1!
  dev.calls[3].resolve();
  await tick();
  assert.equal(cache.getTelemetry().megaInFlight, 0);
  assert.equal(dev.calls.length, 6, 'both normal shaders launch concurrently after mega0 finishes');
  assert.deepEqual(
    dev.calls.slice(4).map((c) => c.descriptor.label),
    ['after_a', 'after_b'],
  );
  assert.equal(dev.inFlight, 2);

  // Finish after_a and after_b -> mega1 runs alone and completes cleanly!
  dev.calls[4].resolve();
  dev.calls[5].resolve();
  await tick();
  assert.equal(dev.calls.length, 7);
  assert.equal(dev.calls[6].descriptor.label, 'mega1');
  assert.equal(dev.inFlight, 1);
  assert.equal(cache.getTelemetry().megaInFlight, 1);

  dev.calls[6].resolve();
  const settled = await Promise.all([pNorm0, pMega0, pNorm1, pNorm2, pAfterMegaA, pAfterMegaB, pMega1]);
  await cache.whenIdle();
  assert.ok(settled.every((r) => r.status === PIPELINE_STATUS.READY));
  assert.equal(cache.getTelemetry().megaInFlight, 0);
  assert.equal(cache.getTelemetry().queuedMegaCount, 0);
  assert.equal(cache.getTelemetry().megaShaderCompiles, 2);

  // 3) DEMAND/CRITICAL mega-shader drains current in-flight work then preempts non-critical normal shaders,
  //    while still running strictly serialized alone!
  const devCrit = createManualDevice('mega-crit');
  const cacheCrit = new AsyncPipelineCache({ device: devCrit, maxConcurrentCompiles: 4 });
  const cActive = cacheCrit.compileRenderPipeline('c_active', makeRenderDesc('c_active', 4096, 4096));
  const cMegaCrit = cacheCrit.compileOnDraw('c_mega_crit', makeRenderDesc('c_mega_crit', 300 * 1024, 300 * 1024));
  const cNormLow = cacheCrit.compileRenderPipeline('c_norm_low', makeRenderDesc('c_norm_low', 4096, 4096));
  assert.equal(devCrit.calls.length, 1, 'CRITICAL mega-shader drains active compile without launching lower-priority work ahead');
  devCrit.calls[0].resolve();
  await tick();
  assert.equal(devCrit.calls.length, 2);
  assert.equal(devCrit.calls[1].descriptor.label, 'c_mega_crit');
  assert.equal(devCrit.inFlight, 1);
  devCrit.calls[1].resolve();
  await tick();
  assert.equal(devCrit.calls.length, 3);
  assert.equal(devCrit.calls[2].descriptor.label, 'c_norm_low');
  devCrit.calls[2].resolve();
  await Promise.all([cActive, cMegaCrit, cNormLow]);
  await cacheCrit.whenIdle();

  // 4) Disabling via megaShaderWgslBytes: 0 (or Infinity) restores full concurrent execution.
  for (const disabledThreshold of [0, Infinity]) {
    const devOff = createManualDevice(`mega-off-${disabledThreshold}`);
    const cacheOff = new AsyncPipelineCache({
      device: devOff,
      maxConcurrentCompiles: 4,
      megaShaderWgslBytes: disabledThreshold,
    });
    assert.equal(cacheOff.megaShaderWgslBytes, Infinity);
    const a = cacheOff.compileComputePipeline('m_a', makeComputeDesc('m_a', 1_200_000));
    const b = cacheOff.compileRenderPipeline('n_b', makeRenderDesc('n_b', 4096, 4096));
    assert.equal(devOff.calls.length, 2, `threshold=${disabledThreshold} disables mega serialization`);
    assert.equal(devOff.inFlight, 2);
    devOff.calls[0].resolve();
    devOff.calls[1].resolve();
    await Promise.all([a, b]);
  }

  // 5) Failing mega-shader cleanly releases _megaInFlight so subsequent compiles proceed.
  const devFail = createManualDevice('mega-fail');
  const cacheFail = new AsyncPipelineCache({ device: devFail, maxConcurrentCompiles: 4 });
  const pBadMega = cacheFail.compileComputePipeline('bad_mega', makeComputeDesc('bad_mega', 900 * 1024));
  const pGoodNorm = cacheFail.compileRenderPipeline('good_norm', makeRenderDesc('good_norm', 4096, 4096));
  assert.equal(devFail.calls.length, 1);
  assert.equal(cacheFail.getTelemetry().megaInFlight, 1);
  devFail.calls[0].reject(new Error('WGSL compile error'));
  const badRes = await pBadMega;
  await tick();
  assert.equal(badRes.status, PIPELINE_STATUS.FAILED);
  assert.equal(cacheFail.getTelemetry().megaInFlight, 0);
  assert.equal(devFail.calls.length, 2);
  assert.equal(devFail.calls[1].descriptor.label, 'good_norm');
  devFail.calls[1].resolve();
  assert.equal((await pGoodNorm).status, PIPELINE_STATUS.READY);
  await cacheFail.whenIdle();

  assert.deepEqual(unhandledRejections, []);
});

test('AsyncPipelineCache: maxSpeculativeConcurrent caps speculative compiles while reserving slots for DEMAND/drawn pipelines', async () => {
  const dev = createManualDevice('spec-cap');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 3,
    maxSpeculativeConcurrent: 1,
  });

  const p1 = cache.compileRenderPipeline('spec_1', { label: 'spec_1' });
  const p2 = cache.compileRenderPipeline('spec_2', { label: 'spec_2' });
  const p3 = cache.compileComputePipeline('spec_3', { label: 'spec_3' });

  // Only 1 speculative compile runs at a time even though maxConcurrent is 3.
  assert.equal(dev.calls.length, 1);
  assert.equal(dev.calls[0].descriptor.label, 'spec_1');
  assert.equal(cache.isAtCapacity(), true);
  assert.equal(cache.getTelemetry().speculativeInFlight, 1);
  assert.equal(cache.getTelemetry().maxSpeculativeConcurrent, 1);

  // Promoting spec_2 on active draw immediately uses a reserved demand slot.
  assert.equal(cache.promoteOnDraw('spec_2', 'render'), true);
  assert.equal(dev.calls.length, 2);
  assert.equal(dev.calls[1].descriptor.label, 'spec_2');
  assert.equal(cache.getTelemetry().inFlightCount, 2);
  assert.equal(cache.getTelemetry().speculativeInFlight, 1);

  // Promoting actively-dispatched compute to HIGH (20) also uses the remaining demand slot.
  assert.equal(cache.promote('spec_3', 20, 'compute'), true);
  assert.equal(dev.calls.length, 3);
  assert.equal(dev.calls[2].descriptor.label, 'spec_3');
  assert.equal(cache.getTelemetry().inFlightCount, 3);

  // Settle all three and verify speculative counter drains cleanly to 0.
  dev.calls[0].resolve();
  dev.calls[1].resolve();
  dev.calls[2].resolve();
  const res = await Promise.all([p1, p2, p3]);
  assert.ok(res.every((r) => r.status === PIPELINE_STATUS.READY));
  assert.equal(cache.getTelemetry().speculativeInFlight, 0);
  assert.equal(cache.isAtCapacity(), false);
  await cache.whenIdle();
});

test('AsyncPipelineCache: macrotask inter-compile pacing yields between compiles and cleans up timers on reset', async () => {
  let fakeNow = 1000;
  let nextTimerId = 1;
  const scheduled = [];
  const cleared = [];
  const dev = createManualDevice('paced');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 2,
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 16,
    slowCompileThresholdMs: 100,
    slowCompileYieldMs: 48,
    nowFn: () => fakeNow,
    setTimeoutFn: function (fn, ms) {
      if (this !== undefined && this !== globalThis) {
        throw new TypeError('Illegal invocation');
      }
      const id = nextTimerId++;
      scheduled.push({ id, fn, ms, cancelled: false });
      return id;
    },
    clearTimeoutFn: function (id) {
      if (this !== undefined && this !== globalThis) {
        throw new TypeError('Illegal invocation');
      }
      cleared.push(id);
      const rec = scheduled.find((t) => t.id === id);
      if (rec) rec.cancelled = true;
    },
  });

  const p1 = cache.compileRenderPipeline('fast_1', { label: 'fast_1' });
  const p2 = cache.compileRenderPipeline('slow_2', { label: 'slow_2' });
  const p3 = cache.compileRenderPipeline('tail_3', { label: 'tail_3' });

  assert.equal(dev.calls.length, 1);
  // Fast compile (20 ms < 100 ms threshold) -> yields 16 ms instead of pumping synchronously.
  fakeNow += 20;
  dev.calls[0].resolve();
  await p1;
  await tick();

  assert.equal(dev.calls.length, 1, 'next queued compile must wait for macrotask pacing timer');
  assert.equal(scheduled.length, 1);
  assert.equal(scheduled[0].ms, 16);
  assert.equal(cache.isAtCapacity(), true);
  assert.equal(cache.getTelemetry().interCompileYields, 1);

  // Fire timer -> launches slow_2.
  fakeNow += 16;
  scheduled[0].fn();
  assert.equal(dev.calls.length, 2);
  assert.equal(dev.calls[1].descriptor.label, 'slow_2');

  // Slow compile (250 ms >= 100 ms threshold) -> yields 48 ms.
  fakeNow += 250;
  dev.calls[1].resolve();
  await p2;
  await tick();

  assert.equal(dev.calls.length, 2);
  assert.equal(scheduled.length, 2);
  assert.equal(scheduled[1].ms, 48);
  assert.equal(cache.getTelemetry().interCompileYields, 2);

  // reset() while pacing timer is pending must cancel timer cleanly and mark tail_3 stale.
  cache.reset(null);
  assert.deepEqual(cleared, [scheduled[1].id]);
  assert.equal((await p3).status, PIPELINE_STATUS.STALE);
  // Firing stale timer callback after reset is a safe no-op.
  scheduled[1].fn();
  assert.equal(dev.calls.length, 2);
  await cache.whenIdle();
});

test('compile_concurrency_gate.applyWorkerAsyncCachePacing honors explicit overrides in Node', async () => {
  const { default: gateMod } = await import('../web/workers/compile_concurrency_gate.js');
  const defaultOpts = gateMod.applyWorkerAsyncCachePacing({}, {});
  assert.equal(defaultOpts.interCompileYieldMs, undefined, 'Node tests keep synchronous default when unset');
  assert.equal(defaultOpts.maxSpeculativeConcurrent, undefined);

  const explicitOpts = gateMod.applyWorkerAsyncCachePacing({}, {
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 16,
    slowCompileYieldMs: 48,
    slowCompileThresholdMs: 100,
  });
  assert.equal(explicitOpts.maxSpeculativeConcurrent, 1);
  assert.equal(explicitOpts.interCompileYieldMs, 16);
  assert.equal(explicitOpts.slowCompileYieldMs, 48);
  assert.equal(explicitOpts.slowCompileThresholdMs, 100);
});

test('AsyncPipelineCache: shouldDeferStart pauses compile starts during in-flight readbacks, wakes on notifyExternalReady, and respects maxDeferStartMs', async () => {
  let fakeNow = 2000;
  let nextTimerId = 1;
  const scheduled = [];
  const cleared = [];
  let readbacksInFlight = true;
  const dev = createManualDevice('defer-readback');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    shouldDeferStart: () => readbacksInFlight,
    deferStartRetryMs: 16,
    maxDeferStartMs: 250,
    nowFn: () => fakeNow,
    setTimeoutFn: function (fn, ms) {
      if (this !== undefined && this !== globalThis) throw new TypeError('Illegal invocation');
      const id = nextTimerId++;
      scheduled.push({ id, fn, ms });
      return id;
    },
    clearTimeoutFn: function (id) {
      if (this !== undefined && this !== globalThis) throw new TypeError('Illegal invocation');
      cleared.push(id);
    },
  });

  const p1 = cache.compileRenderPipeline('rb_1', { label: 'rb_1' });
  const p2 = cache.compileRenderPipeline('rb_2', { label: 'rb_2' });

  // While readback is in flight, no compile launches yet; retry timer is scheduled.
  assert.equal(dev.calls.length, 0);
  assert.equal(scheduled.length, 1);
  assert.equal(scheduled[0].ms, 16);
  assert.equal(cache.getTelemetry().externalDeferYields, 1);

  // Readback completes -> notifyExternalReady cancels defer timer and starts rb_1 immediately.
  readbacksInFlight = false;
  cache.notifyExternalReady();
  assert.deepEqual(cleared, [scheduled[0].id]);
  assert.equal(dev.calls.length, 1);
  assert.equal(dev.calls[0].descriptor.label, 'rb_1');

  // Re-engage stuck readback predicate before rb_1 finishes; verify maxDeferStartMs safety bound.
  readbacksInFlight = true;
  dev.calls[0].resolve();
  await p1;
  await tick();
  assert.equal(dev.calls.length, 1, 'rb_2 defers while readbacksInFlight is true');
  assert.equal(scheduled.length, 2);

  // Advance clock past maxDeferStartMs (250 ms) and fire timer -> safety bound starts rb_2.
  fakeNow += 260;
  scheduled[1].fn();
  assert.equal(dev.calls.length, 2);
  assert.equal(dev.calls[1].descriptor.label, 'rb_2');
  dev.calls[1].resolve();
  assert.equal((await p2).status, PIPELINE_STATUS.READY);
  await cache.whenIdle();
});

test('#2419/#663: DEMAND/HIGH compute pipelines interleave every 4 DEMAND renders without starving behind 3D material bursts', async () => {
  const dev = createManualDevice('demand-compute-fairness');
  let now = 1000;
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    prioritizeGraphics: true,
    maxConsecutiveRendersBeforeCompute: 4,
    computeStarvationMs: 10000, // isolate count quota
    nowFn: () => now,
  });

  const pActive = cache.compileRenderPipeline('active', { label: 'active' });
  const rPromises = [];
  for (let i = 0; i < 10; i += 1) {
    rPromises.push(cache.compileRenderPipeline(`r${i}`, { label: `r${i}` }));
    cache.promoteOnDraw(`r${i}`, 'render');
  }
  const cDemand = cache.compileComputePipeline('c_demand', { label: 'c_demand' });
  cache.promoteOnDraw('c_demand', 'compute');
  const cHigh = cache.compileComputePipeline('c_high', { label: 'c_high' });
  cache.promote('c_high', 20, 'compute');
  const cNormal = cache.compileComputePipeline('c_normal', { label: 'c_normal' });

  for (let i = 0; i < 14; i += 1) {
    dev.calls[i].resolve();
    await tick();
  }
  await Promise.all([pActive, ...rPromises, cDemand, cHigh, cNormal]);
  await cache.whenIdle();

  const labels = dev.calls.map((c) => c.descriptor.label);
  assert.deepEqual(
    labels,
    ['active', 'r0', 'r1', 'r2', 'r3', 'c_demand', 'r4', 'r5', 'r6', 'r7', 'c_high', 'r8', 'r9', 'c_normal'],
    'DEMAND and HIGH compute must interleave every 4 DEMAND renders, while NORMAL compute stays after DEMAND renders',
  );
  assert.equal(cache.getTelemetry().computeStarvationBoosts, 2);
});

test('#2419/#663: symmetric 2-way fairness interleaves DEMAND renders after 2 DEMAND computes and prioritizes non-mega DEMAND ahead of mega DEMAND', async () => {
  const dev = createManualDevice('sym-fairness-and-mega');
  let now = 2000;
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    prioritizeGraphics: true,
    maxConsecutiveRendersBeforeCompute: 4,
    maxConsecutiveComputesBeforeRender: 2,
    computeStarvationMs: 10000,
    megaShaderWgslBytes: 192 * 1024,
    nowFn: () => now,
  });

  const makeDesc = (label, bytes) => ({
    label,
    compute: { module: { code: 'x'.repeat(bytes) }, entryPoint: 'cs_main' },
  });
  const makeRenderDesc = (label, bytes) => ({
    label,
    vertex: { module: { code: 'x'.repeat(bytes) }, entryPoint: 'vs_main' },
  });

  const pActive = cache.compileRenderPipeline('active', makeRenderDesc('active', 1024));
  // Enqueue a 234 KiB mega compute FIRST and promote it to DEMAND, then 6 normal DEMAND computes, then 4 normal DEMAND renders.
  const pMega = cache.compileComputePipeline('c_mega', makeDesc('c_mega', 234 * 1024));
  cache.promoteOnDraw('c_mega', 'compute');
  const cPromises = [];
  for (let i = 0; i < 6; i += 1) {
    cPromises.push(cache.compileComputePipeline(`c${i}`, makeDesc(`c${i}`, 48 * 1024)));
    cache.promoteOnDraw(`c${i}`, 'compute');
  }
  const rPromises = [];
  for (let i = 0; i < 4; i += 1) {
    rPromises.push(cache.compileRenderPipeline(`r${i}`, makeRenderDesc(`r${i}`, 48 * 1024)));
    cache.promoteOnDraw(`r${i}`, 'render');
  }
  const pNorm = cache.compileRenderPipeline('r_normal', makeRenderDesc('r_normal', 4096));

  for (let i = 0; i < 13; i += 1) {
    dev.calls[i].resolve();
    await tick();
  }
  await Promise.all([pActive, pMega, ...cPromises, ...rPromises, pNorm]);
  await cache.whenIdle();

  const labels = dev.calls.map((c) => c.descriptor.label);
  assert.deepEqual(
    labels,
    ['active', 'c0', 'c1', 'r0', 'c2', 'c3', 'r1', 'c4', 'c5', 'r2', 'r3', 'c_mega', 'r_normal'],
    'non-mega DEMAND jobs must run ahead of DEMAND mega-shaders, computes must yield to renders every 2 dispatches, and DEMAND mega still preempts NORMAL render',
  );
});
