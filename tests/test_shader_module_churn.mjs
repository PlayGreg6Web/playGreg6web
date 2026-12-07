// Opt-in shader-module churn profiler (#2419): web/workers/shader_module_churn.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { ShaderModuleChurn, ShadowLru, install, installIfEnabled, contentKey, sizeBucket } = require(
  '../web/workers/shader_module_churn.js'
);
const { ShaderModuleLru, resolveWorkerWgslBudgetBytes, resolveWorkerMaxLiveModules } = require('../web/workers/shader_module_lru.js');

const MIB = 1024 * 1024;

function fakeClock() {
  const clock = { t: 0 };
  clock.now = () => clock.t;
  return clock;
}

test('ShadowLru counts misses and evicts oldest by bytes only', () => {
  const s = new ShadowLru(10);
  s.use(1, 4);
  s.use(2, 4);
  s.use(1, 4); // hit, 1 becomes newest
  s.use(3, 4); // 12 > 10: evict 2
  assert.equal(s.misses, 3);
  assert.equal(s.evictions, 1);
  s.use(1, 4);
  assert.equal(s.misses, 3);
  s.use(2, 4); // re-creation after eviction
  assert.equal(s.misses, 4);
  s.remove(2);
  assert.equal(s.bytes, 4); // use(2) evicted 3, remove(2) leaves only 1
});

test('sizeBucket and contentKey are stable', () => {
  assert.equal(sizeBucket(0), 0);
  assert.equal(sizeBucket(4096), 1);
  assert.equal(sizeBucket(70000), 3);
  assert.equal(sizeBucket(64 * MIB), 7);
  const big = 'x'.repeat(100000) + 'y';
  assert.equal(contentKey(big), contentKey('x'.repeat(100000) + 'y'));
  assert.notEqual(contentKey('fn a() {}'), contentKey('fn b() {}'));
});

test('noteCreate counts re-creations, callers and 45 s windows', () => {
  const clock = fakeClock();
  const lines = [];
  const churn = new ShaderModuleChurn({ now: clock.now, log: (l) => lines.push(l), capsMib: [1], countCaps: [] });
  churn.noteCreate('fn a() {}', undefined, 2);
  churn.noteCreate('fn b() {}', 'abc:interstage-remap', 1);
  clock.t = 46000;
  churn.noteCreate('fn a() {}', undefined, 5); // same source again
  const st = churn.getStats();
  assert.equal(st.creates, 3);
  assert.equal(st.distinctSources, 2);
  assert.equal(st.recreates, 1);
  assert.deepEqual(st.byCaller, { pack: 2, patch: 1, other: 0 });
  assert.equal(st.windows.length, 1);
  assert.equal(st.windows[0].creates, 2);
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^\[shader-churn\] t=0-45s creates=2 recreates=0 /);
  assert.doesNotMatch(lines[0], /fn a|abc/); // no source text or labels in the log
});

test('shadow caps replay the LRU use stream: bigger caps miss less', () => {
  const churn = new ShaderModuleChurn({ now: () => 0, log: null, capsMib: [1, 2, 4], countCaps: [2, 3] });
  // 3 modules of 1 MiB used round-robin: thrashes 1 and 2 MiB (and 2 modules), fits 4 MiB (and 3).
  for (let round = 0; round < 5; round++) {
    for (let id = 1; id <= 3; id++) churn.noteLruUse(id, MIB, false);
  }
  const st = churn.getStats();
  assert.deepEqual(
    st.shadowMisses.map((s) => [s.cap, s.misses]),
    [
      ['1MiB', 15],
      ['2MiB', 15],
      ['4MiB', 3],
      ['96MiB/2', 15],
      ['96MiB/3', 3],
    ]
  );
  assert.equal(st.compulsoryMisses, 3);
  assert.equal(st.lruDistinctModules, 3);
  assert.equal(st.lruDistinctBytes, 3 * MIB);
});

test('install wraps device.createShaderModule and the processor LRU; getStats carries churn', () => {
  const created = [];
  const device = {
    createShaderModule(desc) {
      created.push(desc.code.length);
      return { ok: true };
    },
  };
  const lru = new ShaderModuleLru({ maxLive: 2, maxBytes: 100 });
  const processor = { _shaderModuleLru: lru };
  const churn = install(device, processor, { now: () => 0, log: null, capsMib: [1], countCaps: [] });
  assert.deepEqual(device.createShaderModule({ code: 'abcd' }), { ok: true });
  lru.touch(7, 40);
  lru.touch(8, 40);
  lru.touch(7, 40);
  lru.recordRematerialization(9, 40);
  lru.delete(8);
  assert.deepEqual(created, [4]);
  assert.equal(processor._shaderModuleChurn, churn);
  const stats = lru.getStats();
  assert.equal(stats.churn.creates, 1);
  assert.equal(stats.churn.lruUses, 4);
  assert.equal(stats.churn.lruRemats, 1);
  assert.equal(stats.churn.lruDistinctModules, 2);
  assert.equal(lru.hits, 1); // the wrapped LRU still works
});

test('installIfEnabled is off by default and getStats has no churn field', () => {
  const lru = new ShaderModuleLru();
  assert.equal(installIfEnabled({}, { _shaderModuleLru: lru }, undefined), null);
  assert.equal(lru.getStats().churn, undefined);
});

test('worker budget: 256 MiB / 4096 modules by default (>= 8 GiB), 96 MiB / 1536 at 4..8 GiB, 48 MiB / 1024 below 4 GiB', () => {
  assert.equal(resolveWorkerWgslBudgetBytes(undefined, 8), 256 * MIB);
  assert.equal(resolveWorkerMaxLiveModules(undefined, 8), 4096);
  assert.equal(resolveWorkerWgslBudgetBytes(undefined, 4), 96 * MIB);
  assert.equal(resolveWorkerMaxLiveModules(undefined, 4), 1536);
  assert.equal(resolveWorkerWgslBudgetBytes(undefined, 2), 48 * MIB);
  assert.equal(resolveWorkerMaxLiveModules(undefined, 2), 1024);
  assert.equal(resolveWorkerWgslBudgetBytes(null, undefined), 256 * MIB); // unknown memory: default
  assert.equal(resolveWorkerMaxLiveModules(16, 8), 1024); // never below 1024
  assert.equal(resolveWorkerMaxLiveModules(96, 2), 1536);
});

test('resolveWorkerWgslBudgetBytes: explicit MiB wins and is clamped', () => {
  assert.equal(resolveWorkerWgslBudgetBytes(96), 96 * MIB);
  assert.equal(resolveWorkerWgslBudgetBytes('128'), 128 * MIB);
  assert.equal(resolveWorkerWgslBudgetBytes(2), 8 * MIB);
  assert.equal(resolveWorkerWgslBudgetBytes(99999), 1024 * MIB);
});
