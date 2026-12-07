// Track W2: Swapchain & small-shader compile priority + 96 ms speculative pacing freeze fix tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const priorityMod = require('../web/workers/swapchain_compile_priority.js');
const { AsyncPipelineCache, PIPELINE_STATUS } = require('../web/workers/async_pipeline_cache.js');
const { WebGpuPipelineCache } = require('../web/workers/pipeline_cache.js');

const {
  SWAPCHAIN_DEMAND,
  SMALL_RENDER_DEMAND,
  SMALL_COMPUTE_DEMAND,
  DEMAND,
  SMALL_WGSL_BYTES_THRESHOLD,
  isSwapchainTargetRenderMeta,
  wgslSizeBucket,
  resolveDemandPriority,
  jobHasHigherPriority,
} = priorityMod;

const tick = () => new Promise((r) => setImmediate(r));

function createManualDevice(tag = 'dev') {
  let nextId = 1;
  const calls = [];
  const makeCall = (kind, descriptor) => {
    let resolveFn;
    let rejectFn;
    const promise = new Promise((res, rej) => {
      resolveFn = res;
      rejectFn = rej;
    });
    const rec = {
      id: nextId++,
      kind,
      descriptor,
      settled: false,
      resolve(pipe) {
        if (rec.settled) return;
        rec.settled = true;
        resolveFn(pipe || { tag, kind, label: descriptor && descriptor.label, id: rec.id });
      },
      reject(err) {
        if (rec.settled) return;
        rec.settled = true;
        rejectFn(err instanceof Error ? err : new Error(String(err)));
      },
    };
    calls.push(rec);
    return promise;
  };
  return {
    calls,
    createRenderPipelineAsync(desc) { return makeCall('render', desc); },
    createComputePipelineAsync(desc) { return makeCall('compute', desc); },
    createRenderPipeline(desc) { return { tag, kind: 'render', label: desc && desc.label }; },
    createComputePipeline(desc) { return { tag, kind: 'compute', label: desc && desc.label }; },
  };
}

test('W2: exports constants and supports classic Web Worker UMD global', () => {
  assert.equal(SWAPCHAIN_DEMAND, 140);
  assert.equal(SMALL_RENDER_DEMAND, 120);
  assert.equal(SMALL_COMPUTE_DEMAND, 110);
  assert.equal(DEMAND, 100);
  assert.equal(SMALL_WGSL_BYTES_THRESHOLD, 32768);

  const src = fs.readFileSync(path.resolve('web/workers/swapchain_compile_priority.js'), 'utf8');
  const sandbox = {};
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(src, sandbox);
  assert.ok(sandbox.PlayGta6SwapchainCompilePriority, 'attaches globalThis.PlayGta6SwapchainCompilePriority');
  assert.equal(sandbox.PlayGta6SwapchainCompilePriority.SWAPCHAIN_DEMAND, 140);
  assert.equal(typeof sandbox.PlayGta6SwapchainCompilePriority.jobHasHigherPriority, 'function');
});

test('W2: isSwapchainTargetRenderMeta classifies single-RT depthless swapchain formats cleanly', () => {
  for (const fmt of ['bgra8unorm', 'bgra8unorm-srgb', 'rgba8unorm', 'rgba8unorm-srgb', 'rgba16float', 'rgb10a2unorm']) {
    assert.equal(isSwapchainTargetRenderMeta([fmt], false), true, `${fmt} without depth is swapchain`);
    assert.equal(isSwapchainTargetRenderMeta([fmt], true), false, `${fmt} with depth is not swapchain`);
  }

  assert.equal(isSwapchainTargetRenderMeta([], false), false);
  assert.equal(isSwapchainTargetRenderMeta(['bgra8unorm', 'rgba8unorm'], false), false);
  assert.equal(isSwapchainTargetRenderMeta(['r32float'], false), false);
  assert.equal(isSwapchainTargetRenderMeta(['rg16float'], false), false);
  assert.equal(isSwapchainTargetRenderMeta(['rgba32float'], false), false);
  assert.equal(isSwapchainTargetRenderMeta(null, false), false);
  assert.equal(isSwapchainTargetRenderMeta(undefined, false), false);

  // Explicit swapchainFormats (Array, Set, string) narrow or customize accepted formats.
  assert.equal(isSwapchainTargetRenderMeta(['bgra8unorm'], false, ['bgra8unorm']), true);
  assert.equal(isSwapchainTargetRenderMeta(['rgba16float'], false, ['bgra8unorm']), false);
  assert.equal(isSwapchainTargetRenderMeta(['bgra8unorm'], false, new Set(['bgra8unorm', 'bgra8unorm-srgb'])), true);
  assert.equal(isSwapchainTargetRenderMeta(['rgba8unorm'], false, new Set(['bgra8unorm'])), false);
  assert.equal(isSwapchainTargetRenderMeta(['rgba16float'], false, 'rgba16float'), true);
  assert.equal(isSwapchainTargetRenderMeta(['bgra8unorm'], false, 'rgba16float'), false);
});

test('W2: wgslSizeBucket maps byte sizes into 4 monotonic buckets', () => {
  assert.equal(wgslSizeBucket(1), 0);
  assert.equal(wgslSizeBucket(16384), 0);
  assert.equal(wgslSizeBucket(16385), 1);
  assert.equal(wgslSizeBucket(32768), 1);
  assert.equal(wgslSizeBucket(49152), 1);
  assert.equal(wgslSizeBucket(49153), 2);
  assert.equal(wgslSizeBucket(131072), 2);
  assert.equal(wgslSizeBucket(131073), 3);
  assert.equal(wgslSizeBucket(512 * 1024), 3);
  assert.equal(wgslSizeBucket(0), 3);
  assert.equal(wgslSizeBucket(-10), 3);
  assert.equal(wgslSizeBucket(null), 3);
  assert.equal(wgslSizeBucket(undefined), 3);
  assert.equal(wgslSizeBucket(NaN), 3);
});

test('W2: resolveDemandPriority orders swapchain > small render > small compute > large DEMAND and honors higher floors', () => {
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 80000, isSwapchainTarget: true, priority: -10 }), SWAPCHAIN_DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 80000, priority: -10 }, { swapchainTarget: true }), SWAPCHAIN_DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 80000, priority: -10 }, { isSwapchainPass: true }), SWAPCHAIN_DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 32768, priority: -10 }), SMALL_RENDER_DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'compute', wgslBytes: 32768, priority: -10 }), SMALL_COMPUTE_DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 32769, priority: -10 }), DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'compute', wgslBytes: 32769, priority: -10 }), DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: null, priority: -10 }), DEMAND);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 80000, priority: 155 }), 155);
  assert.equal(resolveDemandPriority({ kind: 'render', wgslBytes: 80000, priority: -10 }, { minPriority: 130 }), 130);
});

test('W2: jobHasHigherPriority enforces primary priority, DEMAND SJF bucket tie-breaking, and FIFO within bucket', () => {
  // Primary numeric priority
  assert.equal(jobHasHigherPriority({ priority: 140, seq: 10 }, { priority: 120, seq: 1 }), true);
  assert.equal(jobHasHigherPriority({ priority: 110, seq: 1 }, { priority: 120, seq: 10 }), false);

  // Secondary swapchain flag when equal priority >= DEMAND
  assert.equal(
    jobHasHigherPriority({ priority: 100, isSwapchainTarget: true, seq: 5 }, { priority: 100, isSwapchainTarget: false, seq: 1 }),
    true,
  );

  // Secondary SJF bucket when equal priority >= DEMAND and positive wgslBytes
  assert.equal(
    jobHasHigherPriority({ priority: 100, wgslBytes: 40000, seq: 9 }, { priority: 100, wgslBytes: 100000, seq: 1 }),
    true,
    'bucket 1 (40 KiB) beats bucket 2 (100 KiB)',
  );
  assert.equal(
    jobHasHigherPriority({ priority: 100, wgslBytes: 120000, seq: 1 }, { priority: 100, wgslBytes: 60000, seq: 2 }),
    true,
    'same bucket 2 preserves FIFO by seq',
  );

  // Below DEMAND: strict FIFO regardless of wgslBytes or swapchain flag
  assert.equal(
    jobHasHigherPriority({ priority: 10, wgslBytes: 4096, isSwapchainTarget: true, seq: 2 }, { priority: 10, wgslBytes: 120000, seq: 1 }),
    false,
  );

  // Unknown wgslBytes: strict FIFO (backward compatibility)
  assert.equal(
    jobHasHigherPriority({ priority: 100, wgslBytes: null, seq: 1 }, { priority: 100, wgslBytes: null, seq: 2 }),
    true,
  );

  // Mega mismatch skips secondary and falls back to FIFO
  assert.equal(
    jobHasHigherPriority({ priority: 100, isMega: true, wgslBytes: 600000, seq: 1 }, { priority: 100, isMega: false, wgslBytes: 40000, seq: 2 }),
    true,
  );
});

test('W2: AsyncPipelineCache schedules swapchain (140) > small render (120) > small compute (110) > large DEMAND (100) > speculative', async () => {
  const dev = createManualDevice('prio-order');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    prioritizeGraphics: true,
    maxConsecutiveRendersBeforeCompute: 10,
    computeStarvationMs: 60000,
  });

  // Occupy the single compile slot.
  const pActive = cache.compileRenderPipeline('active', { label: 'active' });
  assert.equal(dev.calls.length, 1);

  // Enqueue in reverse urgency order as speculative (-10), then promote via promoteOnDraw / compileOnDraw.
  const pSpec = cache.compileRenderPipeline('spec_bg', { label: 'spec_bg' }, { priority: -10, wgslBytes: 4096 });
  const pLarge = cache.compileRenderPipeline('large_demand', { label: 'large_demand' }, { priority: -10, wgslBytes: 100 * 1024 });
  const pSmallComp = cache.compileComputePipeline('small_comp', { label: 'small_comp' }, { priority: -10, wgslBytes: 16 * 1024 });
  const pSmallRend = cache.compileRenderPipeline('small_rend', { label: 'small_rend' }, { priority: -10, wgslBytes: 12 * 1024 });
  const pSwapPromoted = cache.compileRenderPipeline('swap_promoted', { label: 'swap_promoted' }, { priority: -10, wgslBytes: 64 * 1024 });

  assert.equal(cache.promoteOnDraw('large_demand', 'render'), true);
  assert.equal(cache.promoteOnDraw('small_comp', 'compute'), true);
  assert.equal(cache.promoteOnDraw('small_rend', 'render'), true);
  assert.equal(cache.promoteOnDraw('swap_promoted', 'render', { swapchainTarget: true }), true);
  const pSwapDirect = cache.compileOnDraw('swap_direct', { label: 'swap_direct' }, { swapchainTarget: true, wgslBytes: 80 * 1024 });

  for (let i = 0; i < 7; i += 1) {
    dev.calls[i].resolve();
    await tick();
  }
  const results = await Promise.all([pActive, pSpec, pLarge, pSmallComp, pSmallRend, pSwapPromoted, pSwapDirect]);
  assert.ok(results.every((r) => r.status === PIPELINE_STATUS.READY));

  assert.deepEqual(
    dev.calls.map((c) => c.descriptor.label),
    ['active', 'swap_promoted', 'swap_direct', 'small_rend', 'small_comp', 'large_demand', 'spec_bg'],
  );
});

test('W2: AsyncPipelineCache breaks DEMAND ties by WGSL size bucket with FIFO inside each bucket', async () => {
  const dev = createManualDevice('sjf-bucket');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    megaShaderWgslBytes: 512 * 1024,
  });

  const pActive = cache.compileRenderPipeline('active', { label: 'active' });
  // All > 32 KiB so all receive DEMAND = 100, spanning buckets 3, 2, 2, 1.
  const pB3 = cache.compileOnDraw('b3_big', { label: 'b3_big' }, { wgslBytes: 180 * 1024 });
  const pB2First = cache.compileOnDraw('b2_first', { label: 'b2_first' }, { wgslBytes: 120 * 1024 });
  const pB2Second = cache.compileOnDraw('b2_second', { label: 'b2_second' }, { wgslBytes: 60 * 1024 });
  const pB1 = cache.compileOnDraw('b1_med', { label: 'b1_med' }, { wgslBytes: 40 * 1024 });

  for (let i = 0; i < 5; i += 1) {
    dev.calls[i].resolve();
    await tick();
  }
  await Promise.all([pActive, pB3, pB2First, pB2Second, pB1]);

  assert.deepEqual(
    dev.calls.map((c) => c.descriptor.label),
    ['active', 'b1_med', 'b2_first', 'b2_second', 'b3_big'],
    'bucket 1 runs before bucket 2 (FIFO within bucket 2), which runs before bucket 3',
  );
});

test('W2: promoteOnDraw and compileOnDraw cancel 96 ms speculative pacing timer immediately (no 96 ms freeze)', async () => {
  let fakeNow = 1000;
  let nextTimerId = 1;
  const timers = [];
  const clearedIds = [];
  const dev = createManualDevice('pacing-fix');

  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 16,
    slowCompileThresholdMs: 100,
    slowCompileYieldMs: 96,
    nowFn: () => fakeNow,
    setTimeoutFn: function (fn, ms) {
      const id = nextTimerId++;
      timers.push({ id, fn, ms, cancelled: false });
      return id;
    },
    clearTimeoutFn: function (id) {
      clearedIds.push(id);
      const t = timers.find((x) => x.id === id);
      if (t) t.cancelled = true;
    },
  });

  // Start slow speculative compile #1 with speculative #2 and swapchain candidate #3 queued.
  const p1 = cache.compileRenderPipeline('spec_slow_1', { label: 'spec_slow_1' }, { priority: -10 });
  const p2 = cache.compileRenderPipeline('spec_tail_2', { label: 'spec_tail_2' }, { priority: -10 });
  const p3 = cache.compileRenderPipeline('swap_ui_3', { label: 'swap_ui_3' }, { priority: -10, wgslBytes: 8192 });
  assert.equal(dev.calls.length, 1);

  // Slow speculative compile finishes after 250 ms -> arms 96 ms speculative backoff timer.
  fakeNow += 250;
  dev.calls[0].resolve();
  await p1;
  await tick();

  assert.equal(dev.calls.length, 1, 'speculative tail waits for 96 ms pacing timer');
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 96);
  assert.equal(timers[0].cancelled, false);

  // Active swapchain draw promotes swap_ui_3 -> MUST cancel the 96 ms timer and launch immediately!
  assert.equal(cache.promoteOnDraw('swap_ui_3', 'render', { swapchainTarget: true }), true);
  assert.deepEqual(clearedIds, [timers[0].id], '96 ms speculative pacing timer must be cancelled');
  assert.equal(timers[0].cancelled, true);
  assert.equal(dev.calls.length, 2, 'swapchain compile must start immediately without waiting 96 ms');
  assert.equal(dev.calls[1].descriptor.label, 'swap_ui_3');

  // Finish swap_ui_3 slowly (250 ms) while only speculative spec_tail_2 remains -> arms another 96 ms timer.
  fakeNow += 250;
  dev.calls[1].resolve();
  await p3;
  await tick();

  assert.equal(timers.length, 2);
  assert.equal(timers[1].ms, 96);
  assert.equal(dev.calls.length, 2);

  // Brand-new compileOnDraw must ALSO cancel the 96 ms speculative pacing timer and launch immediately!
  const p4 = cache.compileOnDraw('swap_fresh_4', { label: 'swap_fresh_4' }, { swapchainTarget: true, wgslBytes: 4096 });
  assert.equal(timers[1].cancelled, true, 'compileOnDraw cancels speculative 96 ms timer');
  assert.equal(dev.calls.length, 3);
  assert.equal(dev.calls[2].descriptor.label, 'swap_fresh_4');

  // Clean up remaining compiles.
  fakeNow += 5;
  dev.calls[2].resolve();
  await p4;
  await tick();
  // Fire the 16 ms inter-compile timer for spec_tail_2.
  const activeTimer = timers.find((t) => !t.cancelled);
  assert.ok(activeTimer);
  activeTimer.fn();
  assert.equal(dev.calls.length, 4);
  assert.equal(dev.calls[3].descriptor.label, 'spec_tail_2');
  dev.calls[3].resolve();
  await p2;
  await cache.whenIdle();
});

test('W2: promoteOnDraw does NOT cancel external shouldDeferStart readback defer timer', async () => {
  let deferring = true;
  let nextTimerId = 1;
  const timers = [];
  const clearedIds = [];
  const dev = createManualDevice('defer-safe');

  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
    shouldDeferStart: () => deferring,
    deferStartRetryMs: 12,
    maxDeferStartMs: 500,
    setTimeoutFn: function (fn, ms) {
      const id = nextTimerId++;
      timers.push({ id, fn, ms, cancelled: false });
      return id;
    },
    clearTimeoutFn: function (id) {
      clearedIds.push(id);
      const t = timers.find((x) => x.id === id);
      if (t) t.cancelled = true;
    },
  });

  const p1 = cache.compileRenderPipeline('ui_1', { label: 'ui_1' }, { priority: -10 });
  assert.equal(dev.calls.length, 0);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 12);

  // Promoting while readback defer timer is active must NOT cancel the defer timer.
  assert.equal(cache.promoteOnDraw('ui_1', 'render', { swapchainTarget: true }), true);
  assert.deepEqual(clearedIds, []);
  assert.equal(dev.calls.length, 0);

  // Once external readback clears, notifyExternalReady launches ui_1.
  deferring = false;
  cache.notifyExternalReady();
  assert.equal(dev.calls.length, 1);
  assert.equal(dev.calls[0].descriptor.label, 'ui_1');
  dev.calls[0].resolve();
  await p1;
  await cache.whenIdle();
});

test('W2: WebGpuPipelineCache.promoteOnDraw forwards swapchain opts to AsyncPipelineCache', async () => {
  const dev = createManualDevice('pc-forward');
  const asyncCache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 1,
  });
  const pc = new WebGpuPipelineCache({ device: dev, asyncPipelineCache: asyncCache });

  const pActive = asyncCache.compileRenderPipeline('slot_0', { label: 'slot_0' });
  const pSmall = asyncCache.compileRenderPipeline('small_r', { label: 'small_r' }, { priority: -10, wgslBytes: 8 * 1024 });
  const pSwap = asyncCache.compileRenderPipeline('swap_r', { label: 'swap_r' }, { priority: -10, wgslBytes: 96 * 1024 });

  // Promote small_r normally (gets SMALL_RENDER_DEMAND = 120), then swap_r via PipelineCache with swapchainTarget (140).
  assert.equal(pc.promoteOnDraw('small_r', 'render'), true);
  assert.equal(pc.promoteOnDraw('swap_r', 'render', { swapchainTarget: true }), true);

  for (let i = 0; i < 3; i += 1) {
    dev.calls[i].resolve();
    await tick();
  }
  await Promise.all([pActive, pSmall, pSwap]);

  assert.deepEqual(
    dev.calls.map((c) => c.descriptor.label),
    ['slot_0', 'swap_r', 'small_r'],
    'PipelineCache.promoteOnDraw forwards swapchainTarget opts so swap_r (140) preempts small_r (120)',
  );
});
