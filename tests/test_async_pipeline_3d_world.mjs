// Focused 3D-world hardening unit tests for:
//   - web/workers/async_pipeline_cache.js
//   - web/workers/compile_concurrency_gate.js
//   - web/workers/pipeline_key_codec.js
//
// Covers burst 3D-world compilation (200+ concurrent requests), deduplication,
// active-draw priority over background prewarm, bounded LRU eviction, failure and
// sync-throw permit recovery, device-lost epoch invalidation, zero-alloc key
// canonicalization/round-trips, and classic Web Worker + Node CJS dual compatibility.
// Refs: #2419, #663

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const asyncCacheMod = require('../web/workers/async_pipeline_cache.js');
const compileGateMod = require('../web/workers/compile_concurrency_gate.js');
const keyCodecMod = require('../web/workers/pipeline_key_codec.js');

const {
  AsyncPipelineCache,
  DEFAULT_MAX_CACHED_PIPELINES,
  PIPELINE_STATUS,
  PIPELINE_PRIORITY_TIER,
  canonicalizePipelineKey,
} = asyncCacheMod;

const {
  CompileConcurrencyGate,
  MAX_HARD_CONCURRENT,
  GATE_PRIORITY,
} = compileGateMod;

const unhandledRejections = [];
process.on('unhandledRejection', (reason) => unhandledRejections.push(reason));

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function flushMicrotasks(turns = 6) {
  let p = Promise.resolve();
  for (let i = 0; i < turns; i += 1) {
    p = p.then(() => Promise.resolve());
  }
  return p;
}

function createManualAsyncDevice(name = 'gpu', { withLostPromise = false } = {}) {
  const calls = [];
  let inFlight = 0;
  let peakInFlight = 0;
  const lostDeferred = withLostPromise ? createDeferred() : null;

  const makeAsync = (kind) => (descriptor) => {
    if (descriptor && descriptor._syncThrow) {
      throw new Error(`sync throw on ${descriptor.label}`);
    }
    inFlight += 1;
    if (inFlight > peakInFlight) peakInFlight = inFlight;
    const d = createDeferred();
    const call = {
      kind,
      descriptor,
      settled: false,
      resolve(pipeline = { device: name, kind, label: descriptor && descriptor.label }) {
        if (call.settled) return;
        call.settled = true;
        inFlight -= 1;
        d.resolve(pipeline);
      },
      reject(err = new Error(`compile failed: ${descriptor && descriptor.label}`)) {
        if (call.settled) return;
        call.settled = true;
        inFlight -= 1;
        d.reject(err);
      },
    };
    calls.push(call);
    return d.promise;
  };

  const device = {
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
  if (lostDeferred) {
    device.lost = lostDeferred.promise;
    device.triggerLost = (info = { reason: 'destroyed', message: 'GPUDevice was lost' }) => {
      lostDeferred.resolve(info);
    };
  }
  return device;
}

function createAutoBurstDevice({ failIndices = new Set(), syncThrowIndices = new Set() } = {}) {
  let inFlight = 0;
  let peakInFlight = 0;
  let renderCalls = 0;
  let computeCalls = 0;

  const makeAsync = (kind) => (descriptor) => {
    if (kind === 'render') renderCalls += 1;
    else computeCalls += 1;
    if (descriptor && syncThrowIndices.has(descriptor.index)) {
      throw new Error(`sync-throw-${descriptor.index}`);
    }
    inFlight += 1;
    if (inFlight > peakInFlight) peakInFlight = inFlight;
    return new Promise((resolve, reject) => {
      const hops = (descriptor && typeof descriptor.index === 'number' ? descriptor.index : 0) % 3;
      const step = (rem) => {
        if (rem > 0) {
          setImmediate(() => step(rem - 1));
          return;
        }
        inFlight -= 1;
        if (descriptor && failIndices.has(descriptor.index)) {
          reject(new Error(`async-fail-${descriptor.index}`));
        } else {
          resolve({ kind, label: descriptor && descriptor.label, index: descriptor && descriptor.index });
        }
      };
      step(hops);
    });
  };

  return {
    createRenderPipelineAsync: makeAsync('render'),
    createComputePipelineAsync: makeAsync('compute'),
    get inFlight() {
      return inFlight;
    },
    get peakInFlight() {
      return peakInFlight;
    },
    get renderCalls() {
      return renderCalls;
    },
    get computeCalls() {
      return computeCalls;
    },
  };
}

// =============================================================================
// 1. 3D-world burst compilation (240+ concurrent requests) & hard concurrency caps
// =============================================================================

test('3D-world burst: 240+ concurrent render & compute compiles stay strictly bounded and deduplicated', async () => {
  const failIndices = new Set([13, 77, 149]);
  const syncThrowIndices = new Set([29, 101]);
  const device = createAutoBurstDevice({ failIndices, syncThrowIndices });
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 4,
    quarantineFailed: false,
  });

  const promises = [];
  // Submit 240 requests: 160 unique (render + compute) + 80 duplicate aliases sharing dedupeKeys.
  for (let i = 0; i < 160; i += 1) {
    const isCompute = i % 4 === 3;
    const desc = { label: `world_pso_${i}`, index: i };
    const opts = {
      dedupeKey: `world_key_${i}`,
      priorityTier: i % 5 === 0 ? PIPELINE_PRIORITY_TIER.CRITICAL : PIPELINE_PRIORITY_TIER.NORMAL,
    };
    promises.push(
      isCompute
        ? cache.compileComputePipeline(`id_${i}`, desc, opts)
        : cache.compileRenderPipeline(`id_${i}`, desc, opts)
    );
  }
  // 80 duplicate concurrent requests targeting keys 0..79 (must coalesce, never double-compile).
  for (let i = 0; i < 80; i += 1) {
    const isCompute = i % 4 === 3;
    const desc = { label: `world_pso_dup_${i}`, index: i };
    const opts = { dedupeKey: `world_key_${i}` };
    promises.push(
      isCompute
        ? cache.compileComputePipeline(`alias_${i}`, desc, opts)
        : cache.compileRenderPipeline(`alias_${i}`, desc, opts)
    );
  }

  const results = await Promise.all(promises);
  await cache.whenIdle();

  assert.equal(results.length, 240);
  assert.ok(device.peakInFlight <= 4, `peakInFlight ${device.peakInFlight} exceeded cap 4`);
  assert.equal(device.inFlight, 0);
  assert.equal(device.renderCalls + device.computeCalls, 160, '80 duplicate requests must coalesce without extra compiles');
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);

  // Verify coalesced aliases received the exact same pipeline object as primary IDs.
  for (let i = 0; i < 80; i += 1) {
    if (failIndices.has(i) || syncThrowIndices.has(i)) {
      assert.equal(results[i].status, PIPELINE_STATUS.FAILED);
      assert.equal(results[160 + i].status, PIPELINE_STATUS.FAILED);
    } else {
      assert.equal(results[i].status, PIPELINE_STATUS.READY);
      assert.equal(results[160 + i].status, PIPELINE_STATUS.READY);
      assert.strictEqual(results[160 + i].pipeline, results[i].pipeline);
    }
  }
});

test('CompileConcurrencyGate: 220-pipeline active-draw 3D-world burst respects bounded hardCap and strictCap', async () => {
  // 1) Default RAM-aware mode (32 GiB -> cap=3, hardCap=4 with +1 forced headroom): even 220 forced/drawn compiles never exceed hardCap!
  const defaultGate = new CompileConcurrencyGate({ deviceMemory: 32 });
  assert.equal(defaultGate.cap, 3);
  assert.equal(defaultGate.hardCap, 4);
  assert.ok(defaultGate.hardCap <= MAX_HARD_CONCURRENT);

  let active = 0;
  let peak = 0;
  const runBurst = async (gate, count) => {
    active = 0;
    peak = 0;
    const tasks = [];
    for (let i = 0; i < count; i += 1) {
      tasks.push(
        gate.run(
          `draw_pso_${i}`,
          () => {
            active += 1;
            if (active > peak) peak = active;
            return new Promise((resolve) => {
              setImmediate(() => {
                active -= 1;
                resolve(i);
              });
            });
          },
          { drawn: true, kind: i % 5 === 0 ? 'compute' : 'render' }
        )
      );
    }
    const vals = await Promise.all(tasks);
    assert.equal(vals.length, count);
    assert.equal(gate.inFlight, 0);
    assert.equal(gate.queuedCount, 0);
    return peak;
  };

  const defaultPeak = await runBurst(defaultGate, 220);
  assert.ok(
    defaultPeak <= defaultGate.hardCap,
    `default hardCap must prevent Dawn/Tint RAM spikes (got peak=${defaultPeak}, hardCap=${defaultGate.hardCap})`
  );

  // 2) strictCap: true mode (cap=3): even 220 drawn/critical requests NEVER exceed cap=3!
  const strictGate = new CompileConcurrencyGate({ maxConcurrentCompiles: 3, strictCap: true });
  assert.equal(strictGate.cap, 3);
  assert.equal(strictGate.hardCap, 3);
  assert.equal(strictGate.strictCap, true);

  const strictPeak = await runBurst(strictGate, 220);
  assert.equal(strictPeak, 3, 'strictCap mode must never exceed cap even on drawn/critical bursts');
});

// =============================================================================
// 2. Active-draw priority over background prewarm (Gate + AsyncPipelineCache)
// =============================================================================

test('CompileConcurrencyGate: active-draw and high-priority compiles preempt background prewarm and shed prewarm when full', async () => {
  const gate = new CompileConcurrencyGate({ maxConcurrentCompiles: 2, strictCap: true });
  const started = [];
  const deferreds = new Map();

  const makeTask = (id) => () => {
    started.push(id);
    const d = createDeferred();
    deferreds.set(id, d);
    return d.promise;
  };

  // Saturate cap=2 with two initial compiles.
  const pInit0 = gate.run('init0', makeTask('init0'));
  const pInit1 = gate.run('init1', makeTask('init1'));
  assert.deepEqual(started, ['init0', 'init1']);

  // Enqueue 4 background prewarm pipelines first.
  const pPre0 = gate.run('pre0', makeTask('pre0'), { prewarm: true });
  const pPre1 = gate.run('pre1', makeTask('pre1'), { priority: 'background' });
  const pPre2 = gate.run('pre2', makeTask('pre2'), { priorityTier: 3 });
  const pPre3 = gate.run('pre3', makeTask('pre3'), { warmup: true });

  // Now enqueue normal, high, and active-draw (critical) pipelines AFTER the prewarms.
  const pNormal = gate.run('norm0', makeTask('norm0'), { priority: 'normal' });
  const pHigh = gate.run('high0', makeTask('high0'), { priority: 'high' });
  const pDraw = gate.run('draw0', makeTask('draw0'), { drawn: true });

  // Also promote pre2 to critical via promote() while cap is saturated (strictCap queues it at top!).
  assert.equal(gate.promote('pre2'), true);
  // And coalesce onto pre3 with 'high' priority so pre3 rises above norm0 & pre0/pre1!
  const pPre3Coalesced = gate.run('pre3', makeTask('pre3-dup'), { priority: 'high' });
  assert.strictEqual(pPre3Coalesced, pPre3);
  assert.equal(gate.inFlight, 2, 'strictCap must never launch above cap=2');
  assert.ok(gate.getStats().priorityPromotions >= 2);

  // Release slots one-by-one and record exact dispatch order.
  const settle = async (id) => {
    deferreds.get(id).resolve(id);
    await flushMicrotasks(4);
  };

  await settle('init0');
  await settle('init1');
  // Top two in priority order: pre2 (promoted CRITICAL, earlier seq) and draw0 (CRITICAL)
  assert.deepEqual(started.slice(2, 4), ['pre2', 'draw0']);

  await settle('pre2');
  await settle('draw0');
  // Next two: pre3 (promoted HIGH, earlier seq) and high0 (HIGH)
  assert.deepEqual(started.slice(4, 6), ['pre3', 'high0']);

  await settle('pre3');
  await settle('high0');
  // Next: norm0 (NORMAL), then pre0 (BACKGROUND FIFO)
  assert.deepEqual(started.slice(6, 8), ['norm0', 'pre0']);

  await settle('norm0');
  await settle('pre0');
  // Last: pre1 (BACKGROUND FIFO)
  assert.deepEqual(started.slice(8), ['pre1']);

  await settle('pre1');
  await Promise.all([pInit0, pInit1, pPre0, pPre1, pPre2, pPre3, pNormal, pHigh, pDraw]);
  assert.equal(gate.inFlight, 0);
  assert.equal(gate.queuedCount, 0);

  // Queue-full shedding: active draw sheds lowest-priority background prewarm cleanly instead of rejecting!
  const shedGate = new CompileConcurrencyGate({ maxConcurrentCompiles: 1, strictCap: true, maxQueueSize: 2 });
  const hold = createDeferred();
  const pHold = shedGate.run('hold', () => hold.promise);
  const pBgA = shedGate.run('bgA', () => Promise.resolve('bgA'), { prewarm: true });
  const pBgB = shedGate.run('bgB', () => Promise.resolve('bgB'), { prewarm: true });
  // Queue is full [bgA, bgB]. An active draw arrives -> sheds one prewarm (resolving it to null)!
  const pUrgentDraw = shedGate.run('urgentDraw', () => Promise.resolve('urgentDraw'), { drawn: true });
  assert.equal(shedGate.getStats().prewarmDropped, 1);
  assert.equal(await pBgB, null, 'shed background prewarm resolves cleanly to null with zero unhandled rejections');

  hold.resolve('hold-done');
  assert.equal(await pHold, 'hold-done');
  assert.equal(await pUrgentDraw, 'urgentDraw');
  assert.equal(await pBgA, 'bgA');
  assert.equal(shedGate.inFlight, 0);
});

test('AsyncPipelineCache: compileOnDraw preempts 30 queued background prewarm shaders without exceeding concurrency cap', async () => {
  const device = createManualAsyncDevice('prio-dev');
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 2 });

  const bgBatch = [];
  for (let i = 0; i < 30; i += 1) {
    bgBatch.push({
      id: `bg_${i}`,
      descriptor: { label: `bg_${i}` },
      priorityTier: PIPELINE_PRIORITY_TIER.BACKGROUND,
    });
  }
  const bgAll = cache.prewarm(bgBatch);
  assert.equal(device.calls.length, 2);

  // Active 3D draw needs 2 brand-new pipelines + promotes bg_25!
  const pDraw1 = cache.compileOnDraw('draw_1', { label: 'draw_1' });
  const pDraw2 = cache.compileOnDraw('draw_2', { label: 'draw_2' });
  assert.equal(cache.promoteOnDraw('bg_25'), true);
  assert.equal(device.calls.length, 2, 'cap=2 must be strictly respected');

  // Settle first 2 bg compiles -> all 3 DEMAND jobs (bg_25, draw_1, draw_2 by seq ASC) dispatch ahead of bg_2..bg_29!
  device.calls[0].resolve();
  device.calls[1].resolve();
  await flushMicrotasks();
  assert.equal(device.calls[2].descriptor.label, 'bg_25');
  assert.equal(device.calls[3].descriptor.label, 'draw_1');

  // Settle bg_25 -> draw_2 dispatches ahead of all remaining background prewarms!
  device.calls[2].resolve();
  await flushMicrotasks();
  assert.equal(device.calls[4].descriptor.label, 'draw_2');

  // Drain the rest cleanly.
  let idx = 3;
  while (idx < device.calls.length) {
    device.calls[idx].resolve();
    idx += 1;
    await flushMicrotasks(2);
  }
  await Promise.all([bgAll, pDraw1, pDraw2]);
  assert.equal(device.peakInFlight, 2);
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);
});

// =============================================================================
// 3. Bounded LRU eviction for compiled render & compute pipelines
// =============================================================================

test('AsyncPipelineCache: bounded LRU eviction protects pending compiles, refreshes MRU on hit, and frees evicted pipelines', async () => {
  assert.equal(DEFAULT_MAX_CACHED_PIPELINES, 4096);

  const device = createManualAsyncDevice('lru-dev');
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 4,
    maxCachedPipelines: 3,
  });

  // Compile 3 pipelines (2 render + 1 compute) -> fills LRU capacity = 3.
  const p0 = cache.compileRenderPipeline('r0', { label: 'r0' }, { dedupeKey: 'k0' });
  const p1 = cache.compileComputePipeline('c1', { label: 'c1' }, { dedupeKey: 'k1' });
  const p2 = cache.compileRenderPipeline('r2', { label: 'r2' }, { dedupeKey: 'k2' });
  device.calls[0].resolve();
  device.calls[1].resolve();
  device.calls[2].resolve();
  await Promise.all([p0, p1, p2]);

  assert.equal(cache.getTelemetry().cachedPipelineCount, 3);
  assert.equal(cache.getTelemetry().maxCachedPipelines, 3);
  assert.equal(cache.getTelemetry().pipelineEvictions, 0);

  // Touch r0 via get() so LRU order becomes [c1 (oldest), r2, r0 (MRU)].
  assert.ok(cache.get('r0'));

  // Verify MRU tail-hit performs zero Set mutations on _readyLruIds!
  let lruDeletes = 0;
  const origDelete = cache._readyLruIds.delete.bind(cache._readyLruIds);
  cache._readyLruIds.delete = (...args) => {
    lruDeletes += 1;
    return origDelete(...args);
  };
  for (let i = 0; i < 20; i += 1) {
    assert.ok(cache.get('r0'));
    await cache.compileRenderPipeline('r0', { label: 'r0' });
  }
  cache._readyLruIds.delete = origDelete;
  assert.equal(lruDeletes, 0, 'MRU tail hit must perform zero Set.delete mutations');

  // Start an in-flight compile pPending (PENDING must NEVER be evicted) AND complete r3 -> evicts c1!
  const pPending = cache.compileRenderPipeline('r_pending', { label: 'r_pending' });
  const p3 = cache.compileRenderPipeline('r3', { label: 'r3' }, { dedupeKey: 'k3' });
  device.calls[4].resolve(); // resolve r3 while r_pending is still in flight
  await p3;

  assert.equal(cache.hasReady('c1'), false, 'oldest LRU pipeline c1 must be evicted');
  assert.equal(cache.get('c1'), null);
  assert.equal(cache.hasReady('r0'), true, 'recently used r0 must stay cached');
  assert.equal(cache.hasReady('r2'), true);
  assert.equal(cache.hasReady('r3'), true);
  assert.equal(cache.isPending('r_pending'), true, 'pending in-flight compile must never be evicted');
  assert.equal(cache.getTelemetry().cachedPipelineCount, 3);
  assert.equal(cache.getTelemetry().pipelineEvictions, 1);
  assert.equal(cache.getStats().pipelineEvictions, 1);
  assert.equal(cache._dedupe.has('compute\0k1'), false, 'evicted pipeline dedupe ref must be released for GC');

  // Complete r_pending -> evicts r2 (next oldest), keeping [r0, r3, r_pending].
  device.calls[3].resolve();
  await pPending;
  assert.equal(cache.hasReady('r2'), false);
  assert.equal(cache.hasReady('r_pending'), true);
  assert.equal(cache.getTelemetry().cachedPipelineCount, 3);
  assert.equal(cache.getTelemetry().pipelineEvictions, 2);

  // Re-compiling evicted c1 compiles cleanly again without stale state.
  const p1Recompile = cache.compileComputePipeline('c1', { label: 'c1_again' }, { dedupeKey: 'k1' });
  device.calls[5].resolve();
  const c1Res = await p1Recompile;
  assert.equal(c1Res.status, PIPELINE_STATUS.READY);
  assert.equal(c1Res.pipeline.label, 'c1_again');

  // resetStats resets eviction counter without dropping cached entries.
  cache.resetStats();
  assert.equal(cache.getTelemetry().pipelineEvictions, 0);
  assert.equal(cache.getTelemetry().cachedPipelineCount, 3);
});

// =============================================================================
// 4. Failure & sync-throw permit recovery (zero leaks, zero cache poisoning)
// =============================================================================

test('Failure & sync-throw permit recovery: AsyncPipelineCache and CompileConcurrencyGate never leak permits or poison keys', async () => {
  // 1) AsyncPipelineCache: sync throw, async rejection, null pipeline resolution, and callback throw
  const device = createManualAsyncDevice('err-dev');
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    quarantineFailed: false,
    onReady: () => {
      throw new Error('throwing onReady callback');
    },
    onError: () => {
      throw new Error('throwing onError callback');
    },
  });

  const pSyncThrow = cache.compileRenderPipeline('sync_bad', { label: 'sync_bad', _syncThrow: true }, { dedupeKey: 'k_sync' });
  const pReject = cache.compileRenderPipeline('rej_bad', { label: 'rej_bad' }, { dedupeKey: 'k_rej' });
  const pNull = cache.compileComputePipeline('null_bad', { label: 'null_bad' }, { dedupeKey: 'k_null' });
  const pGood = cache.compileRenderPipeline('good_after', { label: 'good_after' }, { dedupeKey: 'k_good' });

  await flushMicrotasks();
  // pSyncThrow failed synchronously and released its slot; render (good_after) preempts compute (null_bad)!
  assert.equal(device.calls.length, 2);
  assert.equal(device.calls[0].descriptor.label, 'rej_bad');
  assert.equal(device.calls[1].descriptor.label, 'good_after');
  device.calls[0].reject(new Error('Tint WGSL error'));
  device.calls[1].resolve();
  await flushMicrotasks();

  // pNull (compute) now dispatches using the freed slot and resolves null -> fails cleanly!
  assert.equal(device.calls.length, 3);
  assert.equal(device.calls[2].descriptor.label, 'null_bad');
  device.calls[2].resolve(null);

  const [rSync, rRej, rNull, rGood] = await Promise.all([pSyncThrow, pReject, pNull, pGood]);
  await cache.whenIdle();

  assert.equal(rSync.status, PIPELINE_STATUS.FAILED);
  assert.equal(rRej.status, PIPELINE_STATUS.FAILED);
  assert.equal(rNull.status, PIPELINE_STATUS.FAILED);
  assert.equal(rGood.status, PIPELINE_STATUS.READY);
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);

  // None of the failed dedupe keys are poisoned: retrying all 3 succeeds cleanly!
  const retrySync = cache.compileRenderPipeline('sync_bad', { label: 'sync_ok' }, { dedupeKey: 'k_sync' });
  const retryRej = cache.compileRenderPipeline('rej_bad', { label: 'rej_ok' }, { dedupeKey: 'k_rej' });
  const retryNull = cache.compileComputePipeline('null_bad', { label: 'null_ok' }, { dedupeKey: 'k_null' });
  await flushMicrotasks();
  device.calls[3].resolve();
  device.calls[4].resolve();
  await flushMicrotasks();
  device.calls[5].resolve();
  const [rs1, rs2, rs3] = await Promise.all([retrySync, retryRej, retryNull]);
  assert.equal(rs1.status, PIPELINE_STATUS.READY);
  assert.equal(rs2.status, PIPELINE_STATUS.READY);
  assert.equal(rs3.status, PIPELINE_STATUS.READY);
  assert.equal(cache.getStats().inFlight, 0);

  // 2) CompileConcurrencyGate: interleaved 200 sync throws, rejections, and successes under strictCap=2
  const gate = new CompileConcurrencyGate({ maxConcurrentCompiles: 2, strictCap: true });
  const outcomes = [];
  for (let i = 0; i < 200; i += 1) {
    const mode = i % 3;
    outcomes.push(
      gate
        .run(
          `mix_${i}`,
          () => {
            if (mode === 0) throw new Error(`sync_${i}`);
            if (mode === 1) return Promise.reject(new Error(`rej_${i}`));
            return Promise.resolve(`ok_${i}`);
          },
          { priority: mode === 2 ? 'high' : 'normal' }
        )
        .then(
          (v) => ({ ok: true, v }),
          (e) => ({ ok: false, msg: e.message })
        )
    );
  }
  const settled = await Promise.all(outcomes);
  assert.equal(settled.length, 200);
  assert.equal(gate.inFlight, 0, 'zero leaked permits after 200 mixed sync-throw/rejection/success tasks');
  assert.equal(gate.queuedCount, 0);
  assert.ok(gate.getStats().compileInflightMax <= 2);

  // Previously failed key can be retried cleanly without poisoning!
  assert.equal(await gate.run('mix_0', () => Promise.resolve('recovered_0')), 'recovered_0');
  assert.equal(await gate.run('mix_1', () => Promise.resolve('recovered_1')), 'recovered_1');
  assert.equal(gate.inFlight, 0);
});

// =============================================================================
// 5. Device-lost epoch invalidation (reset / onDeviceLost / destroy)
// =============================================================================

test('Device-lost epoch invalidation: stale resolutions/rejections never corrupt new generation across Cache and Gate', async () => {
  // 1) AsyncPipelineCache epoch invalidation
  const dev1 = createManualAsyncDevice('dev1');
  const dev2 = createManualAsyncDevice('dev2');
  const cache = new AsyncPipelineCache({ device: dev1, maxConcurrentCompiles: 2 });

  const oldInFlight = cache.compileRenderPipeline('hero', { label: 'hero_v1' }, { dedupeKey: 'k_hero' });
  const oldInFlight2 = cache.compileComputePipeline('cull', { label: 'cull_v1' }, { dedupeKey: 'k_cull' });
  const oldQueued = cache.compileRenderPipeline('sky', { label: 'sky_v1' }, { dedupeKey: 'k_sky' });
  assert.equal(dev1.calls.length, 2);

  // Device loss -> switch to dev2
  cache.onDeviceLost(dev2);
  assert.equal(cache.generation, 1);
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);
  assert.equal(cache.getTelemetry().cachedPipelineCount, 0);

  const [s1, s2, s3] = await Promise.all([oldInFlight, oldInFlight2, oldQueued]);
  assert.equal(s1.status, PIPELINE_STATUS.STALE);
  assert.equal(s2.status, PIPELINE_STATUS.STALE);
  assert.equal(s3.status, PIPELINE_STATUS.STALE);

  // Start fresh generation-1 compile for the exact same ID & dedupeKey on dev2
  const newHero = cache.compileRenderPipeline('hero', { label: 'hero_v2' }, { dedupeKey: 'k_hero' });
  assert.equal(dev2.calls.length, 1);

  // Now settle old dev1 promises (one resolves, one rejects) -> must be discarded as stale!
  dev1.calls[0].resolve({ stale: true });
  dev1.calls[1].reject(new Error('GPUDevice was lost'));
  await flushMicrotasks();

  assert.equal(cache.getStats().discardedStale, 2);
  assert.equal(cache.getStats().inFlight, 1, 'stale settlements must never decrement dev2 inFlight');
  assert.equal(cache.get('hero'), null, 'stale pipeline must never overwrite dev2 pending entry');

  dev2.calls[0].resolve({ device: 'dev2', label: 'hero_v2' });
  const freshRes = await newHero;
  assert.equal(freshRes.status, PIPELINE_STATUS.READY);
  assert.equal(freshRes.pipeline.device, 'dev2');
  assert.strictEqual(cache.get('hero'), freshRes.pipeline);

  // destroy() is idempotent and clears all state cleanly
  cache.destroy();
  cache.destroy();
  assert.equal(cache.get('hero'), null);
  assert.equal(cache.getTelemetry().cachedPipelineCount, 0);
  const afterDestroy = await cache.compileRenderPipeline('after', { label: 'after' });
  assert.equal(afterDestroy.status, PIPELINE_STATUS.FAILED);

  // 2) CompileConcurrencyGate automatic device.lost listener + epoch isolation + destroy
  const gateDev = createManualAsyncDevice('gate-dev1', { withLostPromise: true });
  const gate = new CompileConcurrencyGate({ device: gateDev, maxConcurrentCompiles: 1, strictCap: true });
  const oldTaskDef = createDeferred();
  const pGateOldActive = gate.run('k_shared', () => oldTaskDef.promise);
  let neverRan = false;
  const pGateOldQueued = gate.run('k_queued', () => {
    neverRan = true;
    return Promise.resolve('nope');
  });
  assert.equal(gate.generation, 0);

  // Trigger device.lost promise -> gate automatically resets generation 0 -> 1!
  gateDev.triggerLost();
  await flushMicrotasks();
  assert.equal(gate.generation, 1);
  assert.equal(gate.inFlight, 0);
  assert.equal(gate.queuedCount, 0);
  assert.equal(await pGateOldQueued, null);
  assert.equal(neverRan, false);

  // Start generation-1 compile for same key 'k_shared'
  const newTaskDef = createDeferred();
  const pGateNew = gate.run('k_shared', () => newTaskDef.promise);
  assert.equal(gate.inFlight, 1);

  // Stale generation-0 resolve must NOT touch generation-1 inFlight or _inFlightByKey!
  oldTaskDef.resolve('stale-val');
  assert.equal(await pGateOldActive, 'stale-val');
  assert.equal(gate.inFlight, 1);
  assert.equal(gate.isInFlight('k_shared'), true);

  newTaskDef.resolve('fresh-val');
  assert.equal(await pGateNew, 'fresh-val');
  assert.equal(gate.inFlight, 0);

  gate.destroy();
  assert.equal(await gate.run('post_destroy', () => Promise.resolve('x')), null);
});

// =============================================================================
// 6. Zero-alloc key canonicalization, round-trips, and classic Worker VM parity
// =============================================================================

test('Zero-alloc pipeline key round-trips: ZERO JSON.stringify and ZERO Object.keys across codec and async cache', async () => {
  const vsMod = { wgpkHash: 0x0123456789abcdef1n & ((1n << 64n) - 1n), label: 'wgpk:vertex:0x123456789abcdef1' };
  const fsMod = { wgpkHash: 0xfedcba9876543210n, label: 'wgpk:fragment:0xfedcba9876543210' };
  const csMod = { wgpkHash: 0x0011223344556677n, label: 'wgpk:compute:0x0011223344556677' };
  const customLayout = { getCompilationInfo() {}, label: 'explicit-layout' };

  const renderDescA = {
    label: 'mesh_pbr_A',
    layout: 'auto',
    vertex: {
      module: vsMod,
      entryPoint: 'vs_main',
      constants: { HAS_NORMAL_MAP: true, CASCADE_COUNT: 4 },
      buffers: [
        {
          arrayStride: 32,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
          ],
        },
      ],
    },
    fragment: {
      module: fsMod,
      entryPoint: 'fs_main',
      constants: { ALPHA_CUTOFF: 0.5, USE_IBL: true },
      targets: [
        {
          format: 'rgba16float',
          writeMask: 0x0f,
          blend: {
            color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
            alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
          },
        },
      ],
    },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
    multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
  };

  // Same render descriptor with reversed object key insertion order everywhere (including constants)
  const renderDescB = {
    multisample: { alphaToCoverageEnabled: false, mask: 0xffffffff, count: 1 },
    depthStencil: { depthCompare: 'greater-equal', depthWriteEnabled: true, format: 'depth32float' },
    primitive: { cullMode: 'back', frontFace: 'ccw', topology: 'triangle-list' },
    fragment: {
      targets: [
        {
          blend: {
            alpha: { dstFactor: 'one-minus-src-alpha', srcFactor: 'one', operation: 'add' },
            color: { dstFactor: 'one-minus-src-alpha', srcFactor: 'src-alpha', operation: 'add' },
          },
          writeMask: 0x0f,
          format: 'rgba16float',
        },
      ],
      constants: { USE_IBL: true, ALPHA_CUTOFF: 0.5 },
      entryPoint: 'fs_main',
      module: fsMod,
    },
    vertex: {
      buffers: renderDescA.vertex.buffers,
      constants: { CASCADE_COUNT: 4, HAS_NORMAL_MAP: true },
      entryPoint: 'vs_main',
      module: vsMod,
    },
    layout: 'auto',
    label: 'mesh_pbr_A',
  };

  const computeDescA = {
    label: 'cull_clusters',
    layout: 'auto',
    compute: { module: csMod, entryPoint: 'cs_main', constants: { WG_SIZE: 64, HI_Z: true } },
  };
  const computeDescB = {
    compute: { constants: { HI_Z: true, WG_SIZE: 64 }, entryPoint: 'cs_main', module: csMod },
    layout: 'auto',
    label: 'cull_clusters',
  };

  // Generic non-standard object with nested TypedArray & custom extra field (exercises fallback serializer too!)
  const customFallbackA = {
    extraMeta: 'world_lod_0',
    bytes: new Uint8Array([0x00, 0x0f, 0xa5, 0xff]),
    nested: { b: 2, a: 'x,b=1' },
  };
  const customFallbackB = {
    nested: { a: 'x,b=1', b: 2 },
    bytes: new Uint8Array([0x00, 0x0f, 0xa5, 0xff]),
    extraMeta: 'world_lod_0',
  };

  // Guard Object.keys & JSON.stringify to fail immediately if ANY hot or fallback key path calls them!
  const origKeys = Object.keys;
  const origStringify = JSON.stringify;
  let keysCalls = 0;
  let stringifyCalls = 0;
  Object.keys = (...args) => {
    keysCalls += 1;
    return origKeys(...args);
  };
  JSON.stringify = (...args) => {
    stringifyCalls += 1;
    return origStringify(...args);
  };

  try {
    // 1) pipeline_key_codec fast keys, FNV-1a round-trip, 53-bit int hash with constants, and snapshots
    const fastKeyA = keyCodecMod.buildFastPipelineKey(renderDescA);
    const fastKeyB = keyCodecMod.buildFastPipelineKey(renderDescB);
    assert.equal(fastKeyA, fastKeyB);
    assert.equal(keyCodecMod.hashDescriptorKey(renderDescA), keyCodecMod.fnv1a64Hex(fastKeyA));
    assert.equal(keyCodecMod.hashDescriptorKey(renderDescB), keyCodecMod.fnv1a64Hex(fastKeyB));

    const intHashA = keyCodecMod.computeFastDescriptorHash(renderDescA);
    const intHashB = keyCodecMod.computeFastDescriptorHash(renderDescB);
    assert.equal(typeof intHashA, 'number');
    assert.equal(intHashA, intHashB);

    const renderSnap = keyCodecMod.captureRenderSnapshot(renderDescA);
    assert.ok(renderSnap);
    assert.equal(keyCodecMod.matchesRenderSnapshot(renderDescB, renderSnap), true);
    const mutatedRender = {
      ...renderDescB,
      fragment: { ...renderDescB.fragment, constants: { USE_IBL: true, ALPHA_CUTOFF: 0.75 } },
    };
    assert.equal(keyCodecMod.matchesRenderSnapshot(mutatedRender, renderSnap), false);
    assert.notEqual(keyCodecMod.computeFastDescriptorHash(mutatedRender), intHashA);

    const csKeyA = keyCodecMod.buildFastPipelineKey(computeDescA);
    const csKeyB = keyCodecMod.buildFastPipelineKey(computeDescB);
    assert.equal(csKeyA, csKeyB);
    assert.equal(keyCodecMod.hashDescriptorKey(computeDescA), keyCodecMod.fnv1a64Hex(csKeyA));
    const csIntA = keyCodecMod.computeFastComputeIntHash(computeDescA);
    const csIntB = keyCodecMod.computeFastComputeIntHash(computeDescB);
    assert.equal(typeof csIntA, 'number');
    assert.equal(csIntA, csIntB);
    const csSnap = keyCodecMod.captureComputeSnapshot(computeDescA);
    assert.ok(csSnap);
    assert.equal(keyCodecMod.matchesComputeSnapshot(computeDescB, csSnap), true);

    // Fallback plain-object + TypedArray canonicalization also uses zero Object.keys & zero JSON.stringify!
    assert.equal(
      keyCodecMod.buildFastPipelineKey(customFallbackA),
      keyCodecMod.buildFastPipelineKey(customFallbackB)
    );
    assert.equal(
      keyCodecMod.hashDescriptorKey(customFallbackA),
      keyCodecMod.fnv1a64Hex(keyCodecMod.buildFastPipelineKey(customFallbackA))
    );

    // setRegisteredObjectIdDirect invalidates cached handle token immediately
    const tokBefore = keyCodecMod.resolveGpuHandleToken(customLayout);
    keyCodecMod.setRegisteredObjectIdDirect(customLayout, 'direct-layout-42');
    const tokAfter = keyCodecMod.resolveGpuHandleToken(customLayout);
    assert.notEqual(tokBefore, tokAfter);
    assert.equal(tokAfter, 'reg:direct-layout-42');

    // 2) async_pipeline_cache.canonicalizePipelineKey: zero JSON.stringify, zero Object.keys, 100% injective
    const ckA = canonicalizePipelineKey(renderDescA, { ignoreTopLevelLabel: true });
    const ckB = canonicalizePipelineKey({ ...renderDescB, label: 'different_label' }, { ignoreTopLevelLabel: true });
    assert.equal(ckA, ckB);

    // Delimiter injection test: { a: "x,1:b=n:1" } MUST NOT collide with { a: "x", b: 1 }!
    const inj1 = canonicalizePipelineKey({ a: 'x,1:b=n:1' });
    const inj2 = canonicalizePipelineKey({ a: 'x', b: 1 });
    assert.notEqual(inj1, inj2, 'length-prefixed canonical keys must be 100% injective');

    // Cycles and TypedArrays/ArrayBuffers
    const cyc = { name: 'loop', bytes: new Uint8Array([1, 2, 255]) };
    cyc.self = cyc;
    assert.equal(typeof canonicalizePipelineKey(cyc), 'string');
    assert.equal(
      canonicalizePipelineKey(new Uint8Array([0x0a, 0xbc]).buffer),
      canonicalizePipelineKey(new Uint8Array([0x0a, 0xbc]).buffer)
    );

    // Full AsyncPipelineCache coalesceByDescriptor round-trip under zero-Object.keys / zero-JSON.stringify guard
    const dev = createManualAsyncDevice('zero-alloc-dev');
    const cache = new AsyncPipelineCache({ device: dev, coalesceByDescriptor: true, maxConcurrentCompiles: 4 });
    const c1 = cache.compileRenderPipeline('za_1', renderDescA);
    const c2 = cache.compileRenderPipeline('za_2', { ...renderDescB, label: 'ignored_top_label' });
    assert.equal(dev.calls.length, 1, 'equivalent descriptors with different labels must coalesce');
    dev.calls[0].resolve();
    const [res1, res2] = await Promise.all([c1, c2]);
    assert.strictEqual(res1.pipeline, res2.pipeline);

    assert.equal(keysCalls, 0, 'zero Object.keys calls allowed on pipeline key encoding & async cache paths');
    assert.equal(stringifyCalls, 0, 'zero JSON.stringify calls allowed on pipeline key encoding & async cache paths');
  } finally {
    Object.keys = origKeys;
    JSON.stringify = origStringify;
  }
});

test('Classic Web Worker VM + Node CJS dual compatibility and zero unhandled rejections', () => {
  const modules = [
    ['pipeline_key_codec.js', 'PlayGta6PipelineKeyCodec', keyCodecMod],
    ['compile_concurrency_gate.js', 'PlayGta6CompileConcurrencyGate', compileGateMod],
    ['async_pipeline_cache.js', 'PlayGta6AsyncPipelineCache', asyncCacheMod],
  ];

  const sandbox = {
    console,
    Promise,
    Map,
    Set,
    WeakMap,
    Float64Array,
    Uint32Array,
    Uint8Array,
    ArrayBuffer,
    BigInt,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    RangeError,
    RegExp,
    Date,
    performance,
    navigator: { deviceMemory: 16 },
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  const beforeKeys = new Set(Object.keys(sandbox));

  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const full = path.join(WORKERS_DIR, path.basename(rel));
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: path.basename(rel) });
    }
  };

  for (const [filename, globalName, cjsMod] of modules) {
    assert.strictEqual(globalThis[globalName], cjsMod);
    ctx.importScripts(`./${filename}`);
    ctx.importScripts(`./${filename}`); // idempotent reload
    assert.ok(ctx[globalName], `classic Worker must expose globalThis.${globalName}`);
  }

  const addedGlobals = Object.keys(sandbox).filter((k) => !beforeKeys.has(k)).sort();
  assert.deepEqual(addedGlobals, [
    'PlayGta6AsyncPipelineCache',
    'PlayGta6AsyncPipelineOomRetry',
    'PlayGta6AsyncPipelineWatchdog',
    'PlayGta6CompileConcurrencyGate',
    'PlayGta6PipelineKeyCodec',
    'PlayGta6SwapchainCompilePriority',
    'globalThis',
    'importScripts',
    'self',
  ].filter((k) => !beforeKeys.has(k)).sort());

  const smoke = vm.runInContext(
    `(() => {
      const gate = new PlayGta6CompileConcurrencyGate.CompileConcurrencyGate({ strictCap: true });
      const cache = new PlayGta6AsyncPipelineCache.AsyncPipelineCache({ maxCachedPipelines: 8 });
      const hash = PlayGta6PipelineKeyCodec.hashDescriptorKey({
        layout: 'auto',
        compute: { module: { wgpkHash: 42n }, entryPoint: 'cs_main', constants: { X: 8 } },
      });
      return {
        gateCap: gate.cap,
        gateHardCap: gate.hardCap,
        gatePriorityHigh: PlayGta6CompileConcurrencyGate.GATE_PRIORITY.HIGH,
        cacheDefaultMax: PlayGta6AsyncPipelineCache.DEFAULT_MAX_CACHED_PIPELINES,
        cacheMax: cache.getTelemetry().maxCachedPipelines,
        hashOk: typeof hash === 'string' && hash.startsWith('0x') && hash.length === 18,
      };
    })()`,
    ctx
  );

  assert.equal(smoke.gateCap, 2);
  assert.equal(smoke.gateHardCap, 2);
  assert.equal(smoke.gatePriorityHigh, GATE_PRIORITY.HIGH);
  assert.equal(smoke.cacheDefaultMax, DEFAULT_MAX_CACHED_PIPELINES);
  assert.equal(smoke.cacheMax, 8);
  assert.equal(smoke.hashOk, true);
  assert.deepEqual(unhandledRejections, [], 'zero unhandled rejections across entire 3D-world test suite');
});

test('#2419/#663 CompileConcurrencyGate: GATE_PRIORITY.COMPUTE matches RENDER/NORMAL and low-priority compute is never starved', async () => {
  assert.equal(GATE_PRIORITY.COMPUTE, GATE_PRIORITY.NORMAL);
  assert.equal(GATE_PRIORITY.COMPUTE, GATE_PRIORITY.RENDER);

  // Even when a caller passes explicit priority=0 (LOW) with kind='compute', anti-starvation
  // interleaving prevents permanent starvation behind normal render compiles while DEMAND/drawn still wins.
  let now = 100;
  const gate = new CompileConcurrencyGate({
    maxConcurrentCompiles: 1,
    strictCap: true,
    maxConsecutiveRendersBeforeCompute: 4,
    computeStarvationMs: 500,
    nowFn: () => now,
  });
  const started = [];
  const deferreds = new Map();
  const makeTask = (id) => () => {
    started.push(id);
    const d = createDeferred();
    deferreds.set(id, d);
    return d.promise;
  };

  const pInit = gate.run('init', makeTask('init'), { kind: 'render' });
  const pComp0 = gate.run('cs_0', makeTask('cs_0'), { kind: 'compute', priority: GATE_PRIORITY.LOW });
  const pComp1 = gate.run('cs_1', makeTask('cs_1'), { kind: 'compute', priority: GATE_PRIORITY.LOW });
  const renders = [];
  for (let i = 0; i < 6; i += 1) {
    renders.push(gate.run(`rs_${i}`, makeTask(`rs_${i}`), { kind: 'render', priority: 'normal' }));
  }
  const pDrawn = gate.run('draw_urgent', makeTask('draw_urgent'), { kind: 'render', drawn: true });

  const settle = async (id, dt = 50) => {
    now += dt;
    deferreds.get(id).resolve(id);
    await flushMicrotasks(4);
  };

  // After 600ms (> 500ms), draw_urgent STILL preempts aged compute; then cs_0 preempts remaining renders!
  await settle('init', 600);
  assert.equal(started[1], 'draw_urgent', 'drawn/critical compile must preempt aged compute');
  await settle('draw_urgent', 10);
  assert.equal(started[2], 'cs_0', 'aged compute compile must preempt normal renders');
  await settle('cs_0', 10);
  assert.equal(started[3], 'cs_1', 'second aged compute compile must not starve behind normal renders');

  for (let i = 0; i < 6; i += 1) {
    const cur = started[started.length - 1];
    await settle(cur, 10);
  }
  await settle(started[started.length - 1], 10);
  await Promise.all([pInit, pComp0, pComp1, pDrawn, ...renders]);
  assert.equal(gate.inFlight, 0);
  assert.equal(gate.queuedCount, 0);
  assert.ok(gate.getStats().computeStarvationBoosts >= 2);
  assert.deepEqual(unhandledRejections, []);
});
