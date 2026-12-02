// Hardening & optimization tests for Chrome 3D-world WebGPU shader module LRU and async pipeline compilation:
//   - web/workers/shader_module_lru.js
//   - web/workers/compile_concurrency_gate.js
//   - web/workers/async_pipeline_cache.js
//   - web/workers/pso_prewarmer.js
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

const shaderLruMod = require('../web/workers/shader_module_lru.js');
const compileGateMod = require('../web/workers/compile_concurrency_gate.js');
const asyncCacheMod = require('../web/workers/async_pipeline_cache.js');
const psoPrewarmerMod = require('../web/workers/pso_prewarmer.js');

const {
  DEFAULT_MAX_LIVE_SHADER_MODULES,
  DEFAULT_MAX_WGSL_BYTES,
  ShaderModuleLru,
  createShaderModuleLru,
  attachShaderModuleLruToProcessor,
  noteShaderModuleLiveForProcessor,
  evictColdShaderModulesForProcessor,
  rematerializeEvictedShaderEntry,
} = shaderLruMod;

const { CompileConcurrencyGate } = compileGateMod;
const {
  AsyncPipelineCache,
  DEFAULT_MAX_COMPLETED_DEDUPE_ENTRIES,
  PIPELINE_STATUS,
} = asyncCacheMod;
const { PsoPrewarmer, sanitizePsoRecipe } = psoPrewarmerMod;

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

function createManualAsyncDevice(name = 'gpu') {
  const calls = [];
  let inFlight = 0;
  let peakInFlight = 0;
  const makeAsync = (kind) => (descriptor) => {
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

// =============================================================================
// 1. ShaderModuleLru: WGSL byte budget + entry count + pinned protection + O(1) zero-alloc hit path
// =============================================================================

test('#2419/#663 ShaderModuleLru: dual count & WGSL byte-budget eviction with pinned-module protection and telemetry', () => {
  assert.equal(DEFAULT_MAX_LIVE_SHADER_MODULES, 256);
  assert.equal(DEFAULT_MAX_WGSL_BYTES, 64 * 1024 * 1024);

  const lru = createShaderModuleLru({ maxLive: 10, maxWgslBytes: 4096 });
  assert.equal(lru.maxLive, 10);
  assert.equal(lru.maxWgslBytes, 4096);
  assert.equal(lru.residentWgslBytes, 0);

  // Insert 4 modules of 1500 bytes each (count 4 <= 10, bytes 6000 > 4096).
  lru.touch(1, 1500);
  lru.touch(2, 1500);
  lru.touch(3, 1500);
  lru.touch(4, 1500);
  assert.equal(lru.misses, 4);
  assert.equal(lru.hits, 0);
  assert.equal(lru.residentCount, 4);
  assert.equal(lru.residentWgslBytes, 6000);
  assert.equal(lru.peakWgslBytes, 6000);

  // Pin oldest module (1) to simulate an in-flight async pipeline compile.
  lru.pin(1);

  const evicted = [];
  const n1 = lru.evictIfNeeded({
    onEvict: (id) => evicted.push(id),
  });
  // Skips pinned 1, evicts oldest unpinned 2 and 3 to drop bytes from 6000 -> 3000 <= 4096!
  assert.equal(n1, 2);
  assert.deepEqual(evicted, [2, 3]);
  assert.equal(lru.contains(1), true, 'pinned shader 1 must never be evicted under byte pressure');
  assert.equal(lru.contains(4), true);
  assert.equal(lru.residentCount, 2);
  assert.equal(lru.residentWgslBytes, 3000);
  assert.equal(lru.peakWgslBytes, 6000);
  assert.equal(lru.byteEvictions, 2);

  // Update byte size of existing entry 4 (hit) and verify resident & peak bytes track accurately.
  lru.touch(4, 3500);
  assert.equal(lru.hits, 1);
  assert.equal(lru.getEntryBytes(4), 3500);
  assert.equal(lru.residentWgslBytes, 5000); // 1500 + 3500
  assert.equal(lru.peakWgslBytes, 6000);

  // Unpin 1 -> now evicting under byte budget evicts oldest 1 (1500 bytes -> 3500 <= 4096).
  lru.unpin(1);
  evicted.length = 0;
  assert.equal(lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) }), 1);
  assert.deepEqual(evicted, [1]);
  assert.equal(lru.residentWgslBytes, 3500);

  // Re-entrant pin inside onEvict callback must protect the newly pinned entry in the same pass!
  lru.touch(10, 1000);
  lru.touch(11, 1000);
  lru.touch(12, 1000);
  // Resident: [4 (3500), 10 (1000), 11 (1000), 12 (1000)] = 6500 bytes.
  evicted.length = 0;
  lru.evictIfNeeded({
    maxLive: 1,
    maxBytes: 1000,
    onEvict: (id) => {
      evicted.push(id);
      if (id === 4) {
        // Re-entrantly pin 10 before the loop reaches it!
        lru.pin(10);
      }
    },
  });
  assert.equal(lru.contains(10), true, 're-entrantly pinned shader 10 must be protected immediately');
  assert.deepEqual(evicted, [4, 11, 12]);
  assert.equal(lru.residentCount, 1);
  assert.equal(lru.residentWgslBytes, 1000);

  // Verify getStats() preserves legacy enumerable keys while exposing additive non-enumerable telemetry.
  const stats = lru.getStats();
  assert.deepEqual(Object.keys(stats).sort(), [
    'evictedPendingCount',
    'evictions',
    'liveCount',
    'maxLive',
    'peakLiveCount',
    'pinnedCount',
    'rematerializations',
  ]);
  assert.equal(stats.hits, 1);
  assert.equal(stats.misses, 7);
  assert.equal(stats.residentCount, 1);
  assert.equal(stats.residentWgslBytes, 1000);
  assert.equal(stats.peakBytes, 6500);
  assert.equal(stats.maxWgslBytes, 4096);

  const tel = lru.getTelemetry();
  assert.equal(tel.hits, 1);
  assert.equal(tel.misses, 7);
  assert.equal(tel.residentWgslBytes, 1000);
  assert.equal(tel.peakWgslBytes, 6500);

  // delete() subtracts bytes accurately; onDeviceLost() clears all live/pin/byte state cleanly.
  assert.equal(lru.delete(10), true);
  assert.equal(lru.residentWgslBytes, 0);
  assert.equal(lru.pinnedCount, 0);

  lru.touch(99, 2048);
  lru.pin(99);
  lru.onDeviceLost({ resetCounters: true });
  assert.equal(lru.empty, true);
  assert.equal(lru.residentWgslBytes, 0);
  assert.equal(lru.peakWgslBytes, 0);
  assert.equal(lru.pinnedCount, 0);
  assert.equal(lru.hits, 0);
  assert.equal(lru.misses, 0);
});

test('#2419/#663 ShaderModuleLru: O(1) tail-hit touch performs zero Map mutations and processor helpers enforce byte budget + throw cleanup', () => {
  const lru = new ShaderModuleLru({ maxLive: 8, maxWgslBytes: 4096 });
  lru.touch('sh_a', 512);
  lru.touch('sh_b', 1024);

  // Spy on underlying Map.delete / Map.set on repeat tail hit ('sh_b') -> ZERO mutations!
  let mapDeletes = 0;
  let mapSets = 0;
  const origDelete = lru._entries.delete.bind(lru._entries);
  const origSet = lru._entries.set.bind(lru._entries);
  lru._entries.delete = (...args) => {
    mapDeletes += 1;
    return origDelete(...args);
  };
  lru._entries.set = (...args) => {
    mapSets += 1;
    return origSet(...args);
  };

  for (let i = 0; i < 100; i += 1) {
    lru.touch('sh_b');
    lru.touch('sh_b', 1024);
  }
  assert.equal(mapDeletes, 0, 'MRU tail hit must perform zero Map.delete mutations');
  assert.equal(mapSets, 0, 'MRU tail hit with unchanged byte size must perform zero Map.set mutations');
  assert.equal(lru.hits, 200);
  assert.equal(lru.misses, 2);

  // Processor wiring: byte budget triggers eviction even when liveCount <= maxLive,
  // and throwing _compileShaderModuleEntry restores entry.code cleanly without leaking WGSL RAM.
  const releasedKeys = [];
  const mockPack = {
    has: (h) => h === '0x0001' || h === '0x0002' || h === '0x0003',
    hasCachedWgslText: () => false,
    getWgsl: (h) => `// wgsl for ${h} ${'X'.repeat(1980)}`,
    releaseWgslText: (k) => releasedKeys.push(k),
  };
  const processor = {
    wgslPackCache: mockPack,
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _pendingRangedPipelines: new Map(),
    _liveDeferredRangedShaderCount: 0,
    _compileShaderModuleEntry: () => {
      throw new Error('simulated Dawn createShaderModule throw');
    },
  };
  attachShaderModuleLruToProcessor(processor, { maxLive: 32, maxWgslBytes: 3000 });

  for (let i = 1; i <= 3; i += 1) {
    const entry = {
      source: 'pack',
      module: { id: i },
      hashHex: `0x000${i}`,
      code: null,
      codeLen: 2000,
    };
    processor.shaderModules.set(i, entry);
    assert.equal(noteShaderModuleLiveForProcessor(processor, i, entry), true);
  }
  // 3 entries <= maxLive(32), but 6000 bytes > maxWgslBytes(3000) -> evicts 2 oldest!
  const evictedCount = evictColdShaderModulesForProcessor(processor);
  assert.equal(evictedCount, 2);
  assert.equal(processor.shaderModules.get(1).module, null);
  assert.equal(processor.shaderModules.get(2).module, null);
  assert.ok(processor.shaderModules.get(3).module);
  assert.equal(processor._shaderModuleLru.residentWgslBytes, 2000);

  // Re-materializing evicted shader 1 when _compileShaderModuleEntry throws must restore entry.code=null & release pack text!
  const entry1 = processor.shaderModules.get(1);
  assert.throws(() => rematerializeEvictedShaderEntry(processor, null, 1, entry1), /simulated Dawn/);
  assert.equal(entry1.code, null, 'entry.code must be restored on compile throw to avoid WGSL RAM retention');
  assert.equal(entry1.codeLen, 2000);
  assert.deepEqual(releasedKeys, ['0x0001']);
});

// =============================================================================
// 2. CompileConcurrencyGate: in-flight & queued dedupe, forced promotion, permit recovery, sync-throw stack safety
// =============================================================================

test('#2419/#663 CompileConcurrencyGate: coalesces duplicate in-flight & queued keys, promotes on demand, and never leaks permits or poisons keys', async () => {
  const gate = new CompileConcurrencyGate({ maxConcurrentCompiles: 2 });
  const deferreds = new Map();
  const invoked = [];

  const makeTask = (tag) => () => {
    invoked.push(tag);
    const d = createDeferred();
    deferreds.set(tag, d);
    return d.promise;
  };

  // Start k0 and k1 (saturates cap=2), queue k2.
  const p0a = gate.run('k0', makeTask('k0-first'));
  const p1 = gate.run('k1', makeTask('k1-first'));
  const p2a = gate.run('k2', makeTask('k2-first'));

  // Duplicate in-flight call for 'k0' coalesces without invoking taskFn or taking a second permit!
  const p0b = gate.run('k0', makeTask('k0-dup'));
  assert.strictEqual(p0b, p0a);
  assert.equal(gate.inFlight, 2);
  assert.equal(gate.isInFlight('k0'), true);
  assert.equal(gate.hasPending('k2'), true);

  // Duplicate queued call for 'k2' coalesces without double-queuing!
  const p2b = gate.run('k2', makeTask('k2-dup'));
  assert.strictEqual(p2b, p2a);
  assert.equal(gate.queuedCount, 1);

  // Forced/draw-needed call for ALREADY QUEUED 'k2' promotes the existing queued entry instead of double-compiling!
  const p2c = gate.run('k2', makeTask('k2-forced-dup'), { priorityTier: 0 });
  assert.strictEqual(p2c, p2a);
  assert.deepEqual(invoked, ['k0-first', 'k1-first', 'k2-first']);
  assert.equal(gate.inFlight, 3);
  assert.equal(gate.queuedCount, 0);
  assert.equal(gate.getStats().compileCoalesced, 3);
  assert.equal(gate.getStats().compileGatedForced, 1);

  // While promoted 'k2' is now in-flight, another call for 'k2' STILL coalesces!
  const p2d = gate.run('k2', makeTask('k2-inflight-dup'));
  assert.equal(invoked.length, 3, 'promoted queued entry must register in _inFlightByKey for continued coalescing');

  // Render vs compute namespace isolation via options.kind on identical key!
  // With default +1 forced headroom (hardCap=3), both queue distinctly (not coalesced) while
  // inFlight is at hardCap=3, and start as slots free.
  const pSharedRender = gate.run('same_key', makeTask('render-same'), { kind: 'render', force: true });
  const pSharedCompute = gate.run('same_key', makeTask('compute-same'), { kind: 'compute', force: true });
  assert.notStrictEqual(pSharedRender, pSharedCompute, 'render and compute kinds must remain isolated');
  assert.equal(gate.queuedCount, 2, 'both distinct render/compute keys queue separately at hardCap=3');

  // Reject 'k0' with failure: both p0a and p0b reject, permit is released, and 'k0' is NOT poisoned!
  deferreds.get('k0-first').reject(new Error('Tint compile error'));
  await assert.rejects(p0a, /Tint compile error/);
  await assert.rejects(p0b, /Tint compile error/);
  assert.equal(gate.isInFlight('k0'), false);

  // Resolve k1 and k2 so both isolated render & compute tasks start and resolve cleanly.
  deferreds.get('k1-first').resolve('ok-k1');
  deferreds.get('k2-first').resolve('ok-k2');
  assert.equal(await p1, 'ok-k1');
  assert.equal(await p2a, 'ok-k2');
  assert.equal(await p2b, 'ok-k2');
  assert.equal(await p2c, 'ok-k2');
  assert.equal(await p2d, 'ok-k2');
  assert.equal(invoked.length, 5, 'render and compute kinds must both invoke independently');
  deferreds.get('render-same').resolve('ok-r');
  deferreds.get('compute-same').resolve('ok-c');
  assert.equal(await pSharedRender, 'ok-r');
  assert.equal(await pSharedCompute, 'ok-c');
  assert.equal(gate.inFlight, 0);

  // Retrying previously failed 'k0' succeeds cleanly (no poisoned in-flight promise).
  const p0Retry = gate.run('k0', () => Promise.resolve('k0-recovered'));
  assert.equal(await p0Retry, 'k0-recovered');
  assert.equal(gate.inFlight, 0);

  // Device-lost reset while in-flight: stale rejection MUST NOT delete new-generation entry for same key!
  const staleDef = createDeferred();
  const freshDef = createDeferred();
  const pStale = gate.run('lost_key', () => staleDef.promise);
  assert.equal(gate.inFlight, 1);

  gate.onDeviceLost();
  assert.equal(gate.inFlight, 0);
  assert.equal(gate.isInFlight('lost_key'), false);

  const pFresh1 = gate.run('lost_key', () => freshDef.promise);
  assert.equal(gate.inFlight, 1);

  // Now reject the old pre-reset promise: must NOT touch inFlight or delete 'lost_key' from generation 1!
  staleDef.reject(new Error('GPUDevice was lost'));
  await assert.rejects(pStale, /GPUDevice was lost/);
  assert.equal(gate.inFlight, 1);
  assert.equal(gate.isInFlight('lost_key'), true);

  const pFresh2 = gate.run('lost_key', () => {
    throw new Error('should coalesce onto generation 1 in-flight promise');
  });
  assert.strictEqual(pFresh2, pFresh1);

  freshDef.resolve('fresh-ok');
  assert.equal(await pFresh1, 'fresh-ok');
  assert.equal(gate.inFlight, 0);

  // Burst of 500 synchronously throwing queued tasks drains iteratively with zero stack overflow!
  const burstGate = new CompileConcurrencyGate({ maxConcurrentCompiles: 1, maxQueueSize: 1000 });
  const blocker = createDeferred();
  const pBlock = burstGate.run('blocker', () => blocker.promise);
  const throwPromises = [];
  for (let i = 0; i < 500; i += 1) {
    throwPromises.push(
      burstGate
        .run(`throw_${i}`, () => {
          throw new Error(`sync-fail-${i}`);
        })
        .catch((err) => err.message)
    );
  }
  assert.equal(burstGate.queuedCount, 500);
  blocker.resolve('unblocked');
  assert.equal(await pBlock, 'unblocked');
  const msgs = await Promise.all(throwPromises);
  assert.equal(msgs.length, 500);
  assert.equal(msgs[0], 'sync-fail-0');
  assert.equal(msgs[499], 'sync-fail-499');
  assert.equal(burstGate.inFlight, 0);
  assert.equal(burstGate.queuedCount, 0);
});

// =============================================================================
// 3. AsyncPipelineCache: zero-alloc hit path, bounded dedupe LRU, minPriorityHeap cleanup,
//    onStall reset safety, sync device-lost suppression, orphan quarantine guard
// =============================================================================

test('#2419/#663 AsyncPipelineCache: zero-alloc fast paths on ready & in-flight hits, bounded dedupe LRU, and heap/device-lost hardening', async () => {
  assert.equal(DEFAULT_MAX_COMPLETED_DEDUPE_ENTRIES, 4096);

  const device = createManualAsyncDevice('dev1');
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    coalesceByDescriptor: true,
    maxCompletedDedupeEntries: 3,
  });

  const desc = {
    label: 'hero_pso',
    layout: 'auto',
    vertex: { entryPoint: 'vs_main' },
    fragment: { entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  };

  const p1 = cache.compileRenderPipeline('hero', desc);
  assert.equal(device.calls.length, 1);

  // Spy on Object.keys and JSON.stringify during in-flight repeat hit & ready cache hit -> ZERO calls!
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
    // 1) In-flight repeat hit by same ID skips descriptor canonicalization completely!
    const p1InflightHit = cache.compileRenderPipeline('hero', desc);
    assert.strictEqual(p1InflightHit, p1);
    assert.equal(keysCalls, 0, 'in-flight ID hit must not invoke Object.keys');
    assert.equal(stringifyCalls, 0, 'in-flight ID hit must not invoke JSON.stringify');

    device.calls[0].resolve();
    await p1;
    assert.equal(cache.hasReady('hero'), true);

    // 2) Ready cache hits return the exact cached Promise with ZERO Object.keys / JSON.stringify allocations!
    const hitA = cache.compileRenderPipeline('hero', desc);
    const hitB = cache.compileRenderPipeline('hero', desc);
    assert.strictEqual(hitA, hitB, 'ready hit must reuse cached resolved Promise (zero alloc)');
    assert.strictEqual(cache.get('hero'), (await hitA).pipeline);
    assert.equal(keysCalls, 0, 'ready ID hit must not invoke Object.keys');
    assert.equal(stringifyCalls, 0, 'ready ID hit must not invoke JSON.stringify');
  } finally {
    Object.keys = origKeys;
    JSON.stringify = origStringify;
  }

  // Bounded completed-dedupe LRU (cap = 3) evicts oldest completed dedupe key while preserving MRU & pending jobs!
  const dedupeDevice = createManualAsyncDevice('dedupe-dev');
  const dedupeCache = new AsyncPipelineCache({
    device: dedupeDevice,
    maxConcurrentCompiles: 4,
    maxCompletedDedupeEntries: 3,
  });

  const c0 = dedupeCache.compileRenderPipeline('d0', { label: 'd0' }, { dedupeKey: 'k0' });
  const c1 = dedupeCache.compileRenderPipeline('d1', { label: 'd1' }, { dedupeKey: 'k1' });
  const c2 = dedupeCache.compileRenderPipeline('d2', { label: 'd2' }, { dedupeKey: 'k2' });
  dedupeDevice.calls[0].resolve();
  dedupeDevice.calls[1].resolve();
  dedupeDevice.calls[2].resolve();
  await Promise.all([c0, c1, c2]);

  // Touch k0 via alias so k0 becomes MRU and k1 becomes oldest!
  const c0Alias = await dedupeCache.compileRenderPipeline('d0_alias', { label: 'd0' }, { dedupeKey: 'k0' });
  assert.equal(c0Alias.dedupe, true);

  // Start an in-flight kInflight AND complete k3 -> k1 must be evicted (not k0, not kInflight!).
  const cInflight = dedupeCache.compileRenderPipeline('d_inf', { label: 'd_inf' }, { dedupeKey: 'k_inf' });
  const c3 = dedupeCache.compileRenderPipeline('d3', { label: 'd3' }, { dedupeKey: 'k3' });
  dedupeDevice.calls[4].resolve();
  await c3;

  assert.equal(dedupeCache.getTelemetry().dedupeCacheSize, 3);
  assert.equal(dedupeCache.getTelemetry().dedupeEvictions, 1);

  // k_inf is still pending and coalesces cleanly!
  const cInflightAlias = dedupeCache.compileRenderPipeline('d_inf_alias', { label: 'd_inf' }, { dedupeKey: 'k_inf' });
  assert.equal(dedupeDevice.calls.length, 5, 'pending dedupe entry must never be evicted by completed LRU');
  dedupeDevice.calls[3].resolve();
  const [resInf1, resInf2] = await Promise.all([cInflight, cInflightAlias]);
  assert.strictEqual(resInf1.pipeline, resInf2.pipeline);

  // _minPriorityHeap resets cleanly to 0 when queue drains across many distinct priorities!
  const heapDevice = createManualAsyncDevice('heap-dev');
  const heapCache = new AsyncPipelineCache({ device: heapDevice, maxConcurrentCompiles: 1 });
  const heapPromises = [];
  for (let i = 0; i < 64; i += 1) {
    heapPromises.push(heapCache.compileRenderPipeline(`hp_${i}`, { label: `hp_${i}` }, { priority: i * 3 }));
  }
  for (let i = 0; i < 64; i += 1) {
    heapDevice.calls[i].resolve();
    await flushMicrotasks(2);
  }
  await Promise.all(heapPromises);
  assert.equal(heapCache._minPriorityHeap.length, 0, '_minPriorityHeap must drain cleanly when queue empties');

  // Stall watchdog calling onDeviceLost(newDevice) inside onStall must discard stale result cleanly!
  let now = 100;
  const oldDev = createManualAsyncDevice('stall-old');
  const newDev = createManualAsyncDevice('stall-new');
  let stallTriggered = false;
  const stallCache = new AsyncPipelineCache({
    device: oldDev,
    maxConcurrentCompiles: 1,
    stallThresholdMs: 10,
    nowFn: () => now,
    onStall: () => {
      stallTriggered = true;
      stallCache.onDeviceLost(newDev);
    },
  });
  const pStall = stallCache.compileRenderPipeline('slow_pso', { label: 'slow_pso' }, { dedupeKey: 'k-slow' });
  now = 250;
  oldDev.calls[0].resolve({ stale: true });
  const stallRes = await pStall;
  await flushMicrotasks();
  assert.equal(stallTriggered, true);
  assert.equal(stallRes.status, PIPELINE_STATUS.STALE);
  assert.equal(stallCache.generation, 1);
  assert.equal(stallCache.get('slow_pso'), null);
  assert.equal(stallCache.getStats().compiled, 0, 'stale job after onStall device reset must not increment compiled');
  assert.equal(stallCache.getStats().discardedStale, 1);

  // Sync fallback must NOT retry fallbackDescriptor on device-lost error!
  let syncAttempts = 0;
  const deadSyncDevice = {
    createRenderPipeline() {
      syncAttempts += 1;
      const err = new Error('GPUDevice was lost');
      err.name = 'GPUDeviceLostError';
      throw err;
    },
  };
  const syncCache = new AsyncPipelineCache({ device: deadSyncDevice });
  const syncRes = await syncCache.compileRenderPipeline(
    'sync_lost',
    { label: 'primary' },
    { fallbackDescriptor: { label: 'fallback' } }
  );
  assert.equal(syncRes.status, PIPELINE_STATUS.FAILED);
  assert.equal(syncRes.reason, 'device_lost');
  assert.equal(syncAttempts, 1, 'sync fallback must skip retry on device-lost error');
  assert.equal(syncCache.getTelemetry().deviceLostRejections, 1);
  assert.equal(syncCache.isQuarantined('sync_lost'), false);

  // Deleting an in-flight keyless job that then fails must NOT create an orphan quarantine record!
  const orphanDev = createManualAsyncDevice('orphan-dev');
  const orphanCache = new AsyncPipelineCache({ device: orphanDev, maxConcurrentCompiles: 1 });
  const pOrphan = orphanCache.compileRenderPipeline('ephemeral', { label: 'ephemeral' });
  assert.equal(orphanCache.delete('ephemeral'), true);
  assert.equal((await pOrphan).status, PIPELINE_STATUS.DELETED);
  orphanDev.calls[0].reject(new Error('WGSL syntax error'));
  await orphanCache.whenIdle();
  assert.equal(orphanCache.getQuarantineSummary().totalQuarantined, 0);
});

// =============================================================================
// 4. PsoPrewarmer: mixed-concurrency non-starvation, kind isolation, throwing isCached,
//    re-entrant onCompiled / post-failure recovery, and classic Web Worker VM parity
// =============================================================================

test('#2419/#663 PsoPrewarmer: mixed-concurrency waiter non-starvation, render/compute key isolation, and error/re-entrancy resilience', async () => {
  const deferreds = [];
  const compiledKeys = [];
  const device = {
    createRenderPipelineAsync(desc) {
      const d = createDeferred();
      deferreds.push({ kind: 'render', desc, d });
      return d.promise;
    },
    createComputePipelineAsync(desc) {
      const d = createDeferred();
      deferreds.push({ kind: 'compute', desc, d });
      return d.promise;
    },
  };

  const prewarmer = new PsoPrewarmer({ device, maxConcurrency: 4 });

  // 1) Mixed-concurrency overlap: Call A (maxConcurrency=1) queues waiter W_A; Call B (maxConcurrency=4)
  //    saturates 4 slots and queues waiter W_B behind W_A. When one Call B slot completes (4 -> 3),
  //    W_B (maxConcurrency=4) must wake immediately without starving behind W_A (maxConcurrency=1)!
  const makeR = (n) =>
    sanitizePsoRecipe({
      kind: 'render',
      vsHash: `0x${(0x5000 + n).toString(16).padStart(16, '0')}`,
      psHash: `0x${(0x6000 + n).toString(16).padStart(16, '0')}`,
      vertexEntry: 'vs_main',
      fragmentEntry: 'fs_main',
      targetFormats: ['bgra8unorm'],
      layoutKey: 'auto',
    });
  const resolver = (recipe) => ({
    label: `${recipe.kind}:${recipe.key}`,
    layout: 'auto',
    ...(recipe.kind === 'compute'
      ? { compute: { module: { hashHex: recipe.csHash }, entryPoint: recipe.computeEntry } }
      : {
          vertex: { module: { hashHex: recipe.vsHash }, entryPoint: recipe.vertexEntry },
          fragment: {
            module: { hashHex: recipe.psHash },
            entryPoint: recipe.fragmentEntry,
            targets: [{ format: 'bgra8unorm' }],
          },
        }),
  });

  const aRun = prewarmer.prewarm([makeR(1), makeR(2)], resolver, { maxConcurrency: 1 });
  await flushMicrotasks();
  assert.equal(deferreds.length, 1);

  const bRun = prewarmer.prewarm([makeR(3), makeR(4), makeR(5), makeR(6)], resolver, { maxConcurrency: 4 });
  await flushMicrotasks();
  // Active is now 4 (r1 from A + r3,r4,r5 from B); waiter queue has [r2(cap=1), r6(cap=4)].
  assert.equal(deferreds.length, 4);
  assert.equal(prewarmer.getStats().peakActiveCompiles, 4);

  // Settle r3 (active drops 4 -> 3): r6 (cap=4) MUST wake immediately ahead of r2 (cap=1)!
  deferreds[1].d.resolve({ kind: 'GPURenderPipeline', label: 'r3' });
  await flushMicrotasks(8);
  assert.equal(deferreds.length, 5, 'higher-cap waiter r6 must not starve behind lower-cap waiter r2');
  assert.match(deferreds[4].desc.label, new RegExp(makeR(6).key));

  // Finish remaining compiles (r1, r4, r5, r6 -> active hits 0 -> r2 runs!).
  deferreds[0].d.resolve({ kind: 'GPURenderPipeline', label: 'r1' });
  deferreds[2].d.resolve({ kind: 'GPURenderPipeline', label: 'r4' });
  deferreds[3].d.resolve({ kind: 'GPURenderPipeline', label: 'r5' });
  deferreds[4].d.resolve({ kind: 'GPURenderPipeline', label: 'r6' });
  await flushMicrotasks(8);
  assert.equal(deferreds.length, 6);
  deferreds[5].d.resolve({ kind: 'GPURenderPipeline', label: 'r2' });

  const [aRes, bRes] = await Promise.all([aRun, bRun]);
  assert.equal(aRes.succeeded, 2);
  assert.equal(bRes.succeeded, 4);
  assert.equal(prewarmer.getStats().inFlight, 0);

  // 2) Render and compute recipes sharing an explicit identical `key` must NOT coalesce across kinds!
  deferreds.length = 0;
  const renderExplicit = sanitizePsoRecipe({
    kind: 'render',
    key: '0x000000000000aaaa',
    vsHash: '0x0000000000001111',
    psHash: '0x0000000000002222',
    vertexEntry: 'vs_main',
    fragmentEntry: 'fs_main',
    targetFormats: ['bgra8unorm'],
    layoutKey: 'auto',
  });
  const computeExplicit = sanitizePsoRecipe({
    kind: 'compute',
    key: '0x000000000000aaaa',
    csHash: '0x0000000000003333',
    computeEntry: 'cs_main',
    layoutKey: 'auto',
  });
  const kindRun = prewarmer.prewarm([renderExplicit, computeExplicit], resolver, {
    isCached: () => {
      throw new Error('flaky external isCached must be isolated');
    },
    onCompiled: (rec) => {
      compiledKeys.push(`${rec.kind}:${rec.key}`);
    },
  });
  await flushMicrotasks();
  assert.equal(deferreds.length, 2, 'render and compute with same explicit key must both compile');
  assert.equal(deferreds[0].kind, 'render');
  assert.equal(deferreds[1].kind, 'compute');
  deferreds[0].d.resolve({ kind: 'GPURenderPipeline' });
  deferreds[1].d.resolve({ kind: 'GPUComputePipeline' });
  const kindRes = await kindRun;
  assert.equal(kindRes.ok, true);
  assert.equal(kindRes.succeeded, 2);
  assert.equal(kindRes.deduped, 0);
  assert.equal(compiledKeys.length, 2);
  assert.equal(prewarmer.getStats().inFlight, 0);
});

test('#2419/#663 Classic Web Worker VM + Node CJS dual compatibility across all 4 hardened modules', () => {
  const files = [
    ['shader_module_lru.js', 'PlayGta6ShaderModuleLru', shaderLruMod],
    ['compile_concurrency_gate.js', 'PlayGta6CompileConcurrencyGate', compileGateMod],
    ['async_pipeline_cache.js', 'PlayGta6AsyncPipelineCache', asyncCacheMod],
    ['pso_prewarmer.js', 'PlayGta6PsoPrewarmer', psoPrewarmerMod],
  ];

  const sandbox = {
    console,
    Promise,
    Map,
    Set,
    WeakMap,
    Float64Array,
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
    SyntaxError,
    RegExp,
    JSON,
    Date,
    performance,
    navigator: { deviceMemory: 16 },
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const full = path.join(WORKERS_DIR, path.basename(rel));
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: path.basename(rel) });
    }
  };

  for (const [filename, globalName, cjsMod] of files) {
    assert.strictEqual(globalThis[globalName], cjsMod, `Node globalThis.${globalName} must match CJS export`);
    assert.doesNotThrow(() => ctx.importScripts(`./${filename}`));
    assert.doesNotThrow(
      () => ctx.importScripts(`./${filename}`),
      `double importScripts of ${filename} must not throw`
    );
    assert.ok(ctx[globalName], `classic Worker globalThis.${globalName} must be defined`);
  }

  // Smoke-test all 4 classes inside the classic Worker VM.
  const vmResult = vm.runInContext(
    `(() => {
      const lru = new PlayGta6ShaderModuleLru.ShaderModuleLru({ maxLive: 4, maxWgslBytes: 2048 });
      lru.touch(1, 1500);
      lru.touch(2, 1500);
      lru.evictIfNeeded();
      const gate = new PlayGta6CompileConcurrencyGate.CompileConcurrencyGate();
      const cache = new PlayGta6AsyncPipelineCache.AsyncPipelineCache({ maxConcurrentCompiles: 4 });
      const prewarmer = new PlayGta6PsoPrewarmer.PsoPrewarmer({ maxConcurrency: 4 });
      return {
        lruBytes: lru.residentWgslBytes,
        lruEvictions: lru.evictions,
        gateCap: gate.cap,
        cacheMax: cache.maxConcurrentCompiles,
        prewarmerEpoch: prewarmer.getStats().epoch,
      };
    })()`,
    ctx
  );

  assert.deepEqual({ ...vmResult }, {
    lruBytes: 1500,
    lruEvictions: 1,
    gateCap: 2, // navigator.deviceMemory = 16 -> cap 2
    cacheMax: 4,
    prewarmerEpoch: 0,
  });

  assert.deepEqual(unhandledRejections, []);
});
