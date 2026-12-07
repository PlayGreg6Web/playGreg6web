// Worker shader-module LRU recency guard, hard ceiling and 10 s counter line (#2419):
// web/workers/shader_module_lru.js. Synthetic module ids and sizes only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  ShaderModuleLru,
  WORKER_LRU_POLICY,
  attachShaderModuleLruToProcessor,
  evictColdShaderModulesForProcessor,
  noteShaderModuleLiveForProcessor,
  pinProcessorShaderIds,
  unpinProcessorShaderIds,
  registerShaderModuleMemoryPressurePool,
} = require('../web/workers/shader_module_lru.js');

const KIB = 1024;
const MIB = 1024 * KIB;

function policyLru(extra = {}) {
  return new ShaderModuleLru({ maxLive: 4, maxWgslBytes: Infinity, protectFrames: 10, hardCeilingFactor: 1.5, ...extra });
}

/** Processor stub whose pack-backed entries are always re-materializable from a sync pack. */
function makeProcessor(policy, caps = { maxLive: 4, maxWgslBytes: Infinity }) {
  const proc = {
    frameCount: 0,
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _liveDeferredRangedShaderCount: 0,
    wgslPackCache: { getWgsl: () => 'x', isRanged: false },
    creates: 0,
    recreated: [],
  };
  attachShaderModuleLruToProcessor(proc, { ...caps, shaderModuleLruPolicy: policy });
  proc.use = (id, bytes = 64 * KIB) => {
    let entry = proc.shaderModules.get(id);
    if (!entry) {
      entry = { source: 'pack', hashHex: `0x${id.toString(16)}`, stage: 'vertex', wgslBytes: bytes, module: null };
      proc.shaderModules.set(id, entry);
    }
    if (!entry.module) {
      if (entry._evictedByLru) proc.recreated.push(id);
      entry.module = { id };
      proc.creates += 1;
    }
    noteShaderModuleLiveForProcessor(proc, id, entry);
  };
  return proc;
}

test('plain LRU (no policy) keeps the old order and caps exactly', () => {
  const lru = new ShaderModuleLru({ maxLive: 3, maxWgslBytes: Infinity });
  for (const id of [1, 2, 3]) lru.touch(id, 10);
  lru.touch(1, 10); // 1 becomes most recent
  lru.touch(4, 10);
  const evicted = [];
  lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) });
  assert.deepEqual(evicted, [2]);
  assert.equal(lru.liveCount, 3);
  assert.equal(lru.protectFrames, 0);
});

test('LRU order among unreferenced modules: oldest use goes first', () => {
  const lru = policyLru();
  for (const id of [1, 2, 3, 4]) lru.touch(id, 10);
  lru.setFrame(100); // all four are now old
  lru.touch(1, 10);
  lru.touch(5, 10); // 1 and 5 are recent
  const evicted = [];
  lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) });
  assert.deepEqual(evicted, [2]);
  lru.touch(6, 10);
  lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) });
  assert.deepEqual(evicted, [2, 3]);
});

test('recently used modules are kept above the cap, up to the hard ceiling', () => {
  const lru = policyLru(); // cap 4, ceiling 6
  for (let id = 1; id <= 8; id++) lru.touch(id, 10);
  const evicted = [];
  lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) });
  // All 8 used this frame: only the hard ceiling binds, oldest first.
  assert.deepEqual(evicted, [1, 2]);
  assert.equal(lru.liveCount, 6);
  assert.ok(lru.protectedSkips > 0);
  // Once they age past protectFrames the normal cap applies again.
  lru.setFrame(10);
  lru.evictIfNeeded({ onEvict: (id) => evicted.push(id) });
  assert.equal(lru.liveCount, 4);
  assert.deepEqual(evicted, [1, 2, 3, 4]);
});

test('byte cap and hard ceiling bind on WGSL bytes too', () => {
  const lru = new ShaderModuleLru({ maxLive: Infinity, maxWgslBytes: 4 * MIB, protectFrames: 10, hardCeilingFactor: 1.5 });
  for (let id = 1; id <= 8; id++) lru.touch(id, MIB);
  lru.evictIfNeeded();
  assert.equal(lru.residentBytes, 6 * MIB);
  lru.setFrame(50);
  lru.evictIfNeeded();
  assert.equal(lru.residentBytes, 4 * MIB);
});

test('pinned (in-flight compile) modules are never evicted, even above the hard ceiling', () => {
  const lru = policyLru();
  for (let id = 1; id <= 8; id++) {
    lru.touch(id, 10);
    lru.pin(id);
  }
  lru.setFrame(1000);
  assert.equal(lru.evictIfNeeded(), 0);
  assert.equal(lru.liveCount, 8);
  for (let id = 1; id <= 8; id++) lru.unpin(id);
  assert.equal(lru.evictIfNeeded(), 4);
});

test('ignoreRecency (memory pressure) evicts recent modules down to the cap', () => {
  const lru = policyLru();
  for (let id = 1; id <= 8; id++) lru.touch(id, 10);
  assert.equal(lru.evictIfNeeded({ ignoreRecency: true }), 4);
  assert.equal(lru.liveCount, 4);
});

test('synthetic stream: no recreate while a module is referenced by a queued compile or a recent pipeline', () => {
  const proc = makeProcessor({ protectFrames: 10, hardCeilingFactor: 1.5, windowMs: 0 });
  // A working set of 5 modules (cap 4) used every frame, plus one module pinned by a queued compile.
  proc.use(100);
  assert.equal(pinProcessorShaderIds(proc, 100, 0), 1);
  for (let frame = 0; frame < 200; frame++) {
    proc.frameCount = frame;
    for (let id = 1; id <= 5; id++) proc.use(id);
    evictColdShaderModulesForProcessor(proc);
  }
  assert.deepEqual(proc.recreated, []);
  assert.equal(proc.creates, 6);
  assert.ok(proc.shaderModules.get(100).module, 'pinned module stays live');
  unpinProcessorShaderIds(proc, 100, 0);
  // Without the policy the same stream recreates on every frame.
  const plain = makeProcessor(null);
  for (let frame = 0; frame < 20; frame++) {
    plain.frameCount = frame;
    for (let id = 1; id <= 5; id++) {
      plain.use(id);
      evictColdShaderModulesForProcessor(plain);
    }
  }
  assert.ok(plain.recreated.length > 50);
});

test('synthetic stream: memory stays bounded by the hard ceiling for a large scan', () => {
  const proc = makeProcessor({ protectFrames: 10, hardCeilingFactor: 1.5, windowMs: 0 });
  for (let frame = 0; frame < 50; frame++) {
    proc.frameCount = frame;
    for (let k = 0; k < 20; k++) proc.use(frame * 20 + k);
    evictColdShaderModulesForProcessor(proc);
    assert.ok(proc._shaderModuleLru.liveCount <= 6);
  }
  proc.frameCount = 1000;
  evictColdShaderModulesForProcessor(proc);
  assert.equal(proc._shaderModuleLru.liveCount, 4);
});

test('memory-pressure pool ignores recency', () => {
  const proc = makeProcessor({ protectFrames: 10, hardCeilingFactor: 1.5, windowMs: 0 });
  for (let id = 1; id <= 6; id++) proc.use(id);
  let pool = null;
  registerShaderModuleMemoryPressurePool(proc, { registerPool: (p) => (pool = p) });
  pool.trimToBytes(2 * 4 * MIB); // two modules' worth of estimated AST bytes
  assert.equal(proc._shaderModuleLru.liveCount, 2);
});

test('10 s counter line: creates, hits, evictions and recreates per window', () => {
  const lines = [];
  const proc = makeProcessor({ protectFrames: 0, windowMs: 10000, log: (l) => lines.push(l) });
  const lru = proc._shaderModuleLru;
  lru.tickWindow(0); // opens the first window
  for (let id = 1; id <= 6; id++) proc.use(id); // 6 creates, 2 evictions at cap 4
  evictColdShaderModulesForProcessor(proc);
  proc.use(5);
  proc.use(6); // 2 hits
  proc.use(1); // recreate of an evicted id (+1 create, +1 eviction)
  evictColdShaderModulesForProcessor(proc);
  assert.equal(lru.tickWindow(9999), false);
  assert.equal(lru.tickWindow(10000), true);
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^\[shader-module-lru\] t=0-10s creates=7 hits=2 evictions=3 recreates=1 protectedSkips=0 live=4 /);
  // A window with only hits is quiet; counters reset per window.
  proc.use(1);
  assert.equal(lru.tickWindow(20000), true);
  assert.equal(lines.length, 1);
  proc.use(2);
  assert.equal(lru.tickWindow(30000), true);
  assert.match(lines[1], /creates=1 hits=0 evictions=0 recreates=1 /);
  assert.equal(lru.rematerializations, 2);
});

test('worker policy defaults are on and bounded', () => {
  assert.ok(WORKER_LRU_POLICY.protectFrames > 0);
  assert.ok(WORKER_LRU_POLICY.hardCeilingFactor >= 1 && WORKER_LRU_POLICY.hardCeilingFactor <= 2);
  assert.equal(WORKER_LRU_POLICY.windowMs, 10000);
  const lru = new ShaderModuleLru({ maxLive: 1536, maxWgslBytes: 96 * MIB, ...WORKER_LRU_POLICY });
  assert.equal(lru.protectFrames, WORKER_LRU_POLICY.protectFrames);
  assert.equal(lru.getTelemetry().protectedSkips, 0);
});

test('recency pass evicts older unprotected entries and stops early at the first protected entry', () => {
  const lru = new ShaderModuleLru({ maxLive: 2, maxWgslBytes: Infinity, protectFrames: 10, hardCeilingFactor: 20 });
  lru.touch(1, 10);
  lru.touch(2, 10);
  lru.setFrame(20);
  for (let id = 3; id <= 22; id++) lru.touch(id, 10);
  const checked = [];
  const evicted = [];
  lru.evictIfNeeded({
    canEvict: (id) => {
      checked.push(id);
      return true;
    },
    onEvict: (id) => evicted.push(id),
  });
  assert.deepEqual(evicted, [1, 2]);
  assert.deepEqual(checked, [1, 2]);
  assert.equal(lru.protectedSkips, 1, 'stops on first protected entry without scanning remaining recent entries');
  assert.equal(lru.liveCount, 20);
});

test('noteShaderModuleLiveForProcessor syncs frameCount before touching so recent uses stay protected', () => {
  const proc = makeProcessor({ protectFrames: 10, hardCeilingFactor: 1.5, windowMs: 0 }, { maxLive: 2, maxWgslBytes: Infinity });
  proc.frameCount = 0;
  proc.use(1);
  // Advance frameCount without calling evictColdShaderModulesForProcessor first.
  proc.frameCount = 50;
  proc.use(2);
  proc.use(3);
  proc.use(4);
  evictColdShaderModulesForProcessor(proc);
  // Old module 1 (frame 0) evicts; modules 2..4 (frame 50) are protected up to hard ceiling 3.
  assert.equal(proc.shaderModules.get(1).module, null);
  assert.ok(proc.shaderModules.get(2).module);
  assert.ok(proc.shaderModules.get(3).module);
  assert.ok(proc.shaderModules.get(4).module);
  assert.equal(proc._shaderModuleLru.liveCount, 3);
  assert.equal(proc._shaderModuleLru.protectedSkips, 1);
});
