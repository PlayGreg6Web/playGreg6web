'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const fastpath = require('../web/workers/bind_group_v2_fastpath.js');
const budgetMod = require('../web/workers/wgpu_bind_group_budget.js');
const fallbackMod = require('../web/workers/bind_group_fallback_resources.js');

const { BindGroupV2DedupCache, clearDummyResources } = fastpath;
const {
  WgpuBindGroupBudget,
  makeBgDepKey,
  BG_DEP_KIND_ALL,
  BG_DEP_KIND_BUFFER,
  BG_DEP_KIND_TEXTURE,
  BG_DEP_KIND_SAMPLER,
  BG_DEP_KIND_LAYOUT,
  BG_DEP_KIND_PIPELINE,
  BG_DEP_KIND_TEXTURE_VIEW,
} = budgetMod;
const { dummyResource, markDestroyedDummyObject } = fallbackMod;

function makeMockDevice(tag = 'dev1') {
  let nextId = 1;
  return {
    tag,
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    createBuffer(desc) {
      const id = nextId++;
      return {
        kind: 'GPUBuffer',
        id,
        deviceTag: tag,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createSampler(desc) {
      const id = nextId++;
      return { kind: 'GPUSampler', id, deviceTag: tag, desc, destroyed: false };
    },
    createTexture(desc) {
      const id = nextId++;
      const tex = {
        kind: 'GPUTexture',
        id,
        deviceTag: tag,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
        createView(vdesc) {
          return {
            kind: 'GPUTextureView',
            id: nextId++,
            texture: tex,
            viewDesc: vdesc,
            destroyed: false,
          };
        },
      };
      return tex;
    },
  };
}

function makeMockHandler(device, maxDummies = 2048) {
  return {
    device,
    dummies: new Map(),
    _maxDummies: maxDummies,
    _dummyMutationEpoch: 0,
    telemetry: { bindGroupValidationFallbacks: 0, fallbackSamplersBound: 0 },
    _resolveStorageFormat(fmt) {
      return { supportsStorageBinding: true, storageFormat: fmt };
    },
    _dummyResource(le, ownerKey) {
      return dummyResource(this, le, ownerKey);
    },
  };
}

function makeCreateBindGroup2Payload(bgId, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const dv = new DataView(buf);
  dv.setUint32(0, bgId >>> 0, true);
  dv.setUint32(4, layoutId >>> 0, true);
  dv.setUint32(8, entries.length >>> 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const eo = 16 + i * 48;
    dv.setUint32(eo, entries[i].binding >>> 0, true);
    dv.setUint32(eo + 4, entries[i].entryType >>> 0, true);
    dv.setUint32(eo + 8, entries[i].resId >>> 0, true);
  }
  return dv;
}

test('BindGroupV2DedupCache: eliminates _byGpuObject and scans cleanly in invalidateObject()', () => {
  const cache = new BindGroupV2DedupCache(16);
  assert.equal('_byGpuObject' in cache, false, '_byGpuObject WeakMap must be eliminated');
  assert.equal(typeof cache._linkSingleGpuObject, 'undefined');
  assert.equal(typeof cache._unlinkSingleGpuObject, 'undefined');

  const dev = { kind: 'GPUDevice' };
  const layoutA = { kind: 'GPUBindGroupLayout', id: 1 };
  const layoutB = { kind: 'GPUBindGroupLayout', id: 2 };
  const buf1 = { kind: 'GPUBuffer', id: 10 };
  const buf2 = { kind: 'GPUBuffer', id: 11 };
  const parentTex = { kind: 'GPUTexture', id: 20 };
  const view1 = { kind: 'GPUTextureView', id: 21, texture: parentTex };
  const extraTex = { kind: 'GPUTexture', id: 30 };
  const extraView = { kind: 'GPUTextureView', id: 31, texture: extraTex };
  const extraObj = { kind: 'GPUBuffer', id: 32 };
  const smp = { kind: 'GPUSampler', id: 40 };

  const bg1 = { kind: 'GPUBindGroup', id: 1 };
  const bg2 = { kind: 'GPUBindGroup', id: 2 };
  const bg3 = { kind: 'GPUBindGroup', id: 3 };
  const bg4 = { kind: 'GPUBindGroup', id: 4 };

  // Mixed non-buffer before buffer before non-buffer tests single-pass backfill of -1 in bufOffs/bufSizes.
  cache.storeParallel(layoutA, [0, 1, 2], [smp, { buffer: buf1, offset: 256, size: 512 }, view1], 3, bg1, dev, 0, [10, 20]);
  cache.storeParallel(layoutA, [0, 1], [{ buffer: buf2 }, smp], 2, bg2, dev, 0, [11], [extraObj]);
  cache.storeParallel(layoutB, [0], [smp], 1, bg3, dev, 0, [40], [extraView]);
  cache.storeParallel(layoutB, [0, 1], [smp, { buffer: buf2, offset: 0, size: 64 }], 2, bg4, dev, 0, [11, 40]);

  assert.strictEqual(cache.lookupParallel(layoutA, [0, 1, 2], [smp, { buffer: buf1, offset: 256, size: 512 }, view1], 3, dev, 0), bg1);
  // Different offset or non-buffer mismatch must miss.
  assert.equal(cache.lookupParallel(layoutA, [0, 1, 2], [smp, { buffer: buf1, offset: 0, size: 512 }, view1], 3, dev, 0), null);

  // 1. Invalidate by parent texture of resource view (view1.texture === parentTex).
  assert.equal(cache.invalidateObject(parentTex), 1);
  assert.equal(cache.lookupParallel(layoutA, [0, 1, 2], [smp, { buffer: buf1, offset: 256, size: 512 }, view1], 3, dev, 0), null);
  assert.equal(cache.size, 3);

  // 2. Invalidate by extraResources direct object.
  assert.equal(cache.invalidateObject(extraObj), 1);
  assert.equal(cache.lookupParallel(layoutA, [0, 1], [{ buffer: buf2 }, smp], 2, dev, 0), null);
  assert.equal(cache.size, 2);

  // 3. Invalidate by extraResources[i].texture.
  assert.equal(cache.invalidateObject(extraTex), 1);
  assert.equal(cache.lookupParallel(layoutB, [0], [smp], 1, dev, 0), null);
  assert.equal(cache.size, 1);

  // 4. Invalidate by layout.
  assert.equal(cache.invalidateObject(layoutB), 1);
  assert.equal(cache.size, 0);
  assert.equal(cache.invalidateObject(layoutB), 0);
});

test('BindGroupV2DedupCache: recycles records/arrays, reuses miss hash safely, no Set thrash in _byResourceId, and second-chance LRU eviction', () => {
  const cache = new BindGroupV2DedupCache(2);
  const dev = { kind: 'GPUDevice' };
  const layout = { kind: 'GPUBindGroupLayout', id: 1 };
  const b1 = { kind: 'GPUBuffer', id: 1 };
  const b2 = { kind: 'GPUBuffer', id: 2 };
  const b3 = { kind: 'GPUBuffer', id: 3 };
  const bg1 = { kind: 'GPUBindGroup', id: 1 };
  const bg2 = { kind: 'GPUBindGroup', id: 2 };
  const bg3 = { kind: 'GPUBindGroup', id: 3 };

  const bindings = [0];
  const res = [{ buffer: b1, offset: 0, size: 256 }];

  // Refcount 1 in _byResourceId stores scalar key (not Set).
  cache.storeParallel(layout, bindings, res, 1, bg1, dev, 0, [100]);
  assert.notEqual(typeof cache._byResourceId.get(100), 'object', 'single ref should store scalar key');
  const bg1Rec = Array.from(cache._entries.values()).find((r) => r.bindGroup === bg1);

  // Refcount 2 upgrades to Set.
  const res2 = [{ buffer: b2, offset: 0, size: 256 }];
  cache.storeParallel(layout, bindings, res2, 1, bg2, dev, 0, [100]);
  const sharedSet = cache._byResourceId.get(100);
  assert.ok(sharedSet instanceof Set);
  assert.equal(sharedSet.size, 2);

  // Mark both entries referenced to test second-chance LRU eviction loop with all ref===true.
  assert.strictEqual(cache.lookupParallel(layout, bindings, res, 1, dev, 0), bg1);
  assert.strictEqual(cache.lookupParallel(layout, bindings, res2, 1, dev, 0), bg2);

  // Miss lookup with reusable scratch array, then immediate storeParallel reuses miss hash.
  const scratchRes = [{ buffer: b3, offset: 0, size: 256 }];
  let hashCalls = 0;
  const origCompute = cache._computeHashParallel.bind(cache);
  cache._computeHashParallel = (...args) => {
    hashCalls += 1;
    return origCompute(...args);
  };
  assert.equal(cache.lookupParallel(layout, bindings, scratchRes, 1, dev, 0), null);
  assert.equal(hashCalls, 1);
  cache.storeParallel(layout, bindings, scratchRes, 1, bg3, dev, 0, [200]);
  assert.equal(hashCalls, 1, 'storeParallel immediately after lookupParallel miss must reuse hash');
  assert.strictEqual(cache.lookupParallel(layout, bindings, scratchRes, 1, dev, 0), bg3);
  const bg3Rec = Array.from(cache._entries.values()).find((r) => r.bindGroup === bg3);
  assert.strictEqual(bg3Rec, bg1Rec, 'pre-insert eviction recycles evicted rec directly into new entry');

  // Evicting bg1 left bg2 on resource 100 -> Set must NOT collapse back to scalar key!
  assert.strictEqual(cache._byResourceId.get(100), sharedSet, 'Set must not collapse at size === 1');
  assert.equal(sharedSet.size, 1);

  // Evicted arrays entered pools and were cleared of object refs.
  assert.ok(cache._bArrPools[1] && cache._bArrPools[1].length >= 1, 'evicted Int32Array should be pooled');
  assert.ok(cache._resArrPools[1] && cache._resArrPools[1].length >= 1, 'evicted resources array should be pooled');
  assert.equal(cache._resArrPools[1][0][0], null, 'pooled resources array must null out GPU object refs');
  assert.ok(cache._f64Pools[1] && cache._f64Pools[1].length >= 2, 'evicted Float64Arrays should be pooled');

  // Next storeParallel pops recycled arrays without fresh allocations.
  const pooledBArr = cache._bArrPools[1][cache._bArrPools[1].length - 1];
  const pooledResArr = cache._resArrPools[1][cache._resArrPools[1].length - 1];
  const b4 = { kind: 'GPUBuffer', id: 4 };
  const bg4 = { kind: 'GPUBindGroup', id: 4 };
  cache.storeParallel(layout, bindings, [{ buffer: b4, offset: 0, size: 256 }], 1, bg4, dev, 0, [300]);
  const insertedRec = Array.from(cache._entries.values()).find((r) => r.bindGroup === bg4);
  assert.strictEqual(insertedRec.bindings, pooledBArr, 'must reuse pooled Int32Array');
  assert.strictEqual(insertedRec.resources, pooledResArr, 'must reuse pooled resources Array');

  // Explicit delete puts rec into _recPool, and clear() empties all pools cleanly.
  assert.equal(cache.deleteByBindGroup(bg4), true);
  assert.ok(cache._recPool.length >= 1);
  cache.clear();
  assert.equal(cache._recPool.length, 0);
  assert.equal(cache._bArrPools[1].length, 0);
  assert.equal(cache._resArrPools[1].length, 0);
  assert.equal(cache._f64Pools[1].length, 0);
  assert.equal(cache._resIdSetPool.length, 0);
});

test('WgpuBindGroupBudget: Smi per-kind dep maps, all 6 kinds, high uint32 IDs, dedup, no Set collapse, and list pooling', () => {
  const prunedEvents = [];
  const budget = new WgpuBindGroupBudget({
    maxLiveBindGroups: 64,
    onPrune: (bgId, layoutId, resId, depKind) => prunedEvents.push({ bgId, layoutId, resId, depKind }),
  });

  assert.equal('_depToBgs' in budget, false, 'legacy single _depToBgs map must be replaced');
  assert.ok(Array.isArray(budget._depToBgsByKind) && budget._depToBgsByKind.length === 7);

  // Register live bind groups 1..7.
  for (let i = 1; i <= 7; i += 1) {
    budget.recordCreate(i, 100 + i, 1);
  }

  // 1. High IDs (> 2^27, > 2^30, > 2^31, 0xffffffff) + all 6 dep kinds + duplicates.
  const highId1 = 0x08000001; // > 2^27 (exceeds single-dep Smi pack)
  const highId2 = 0x40000005; // > 2^30 (exceeds 31-bit Smi)
  const highId3 = 0x80000001; // > 2^31 (signed int32 negative)
  const maxU32 = 0xffffffff;

  assert.equal(
    budget.recordDependencies(1, [
      makeBgDepKey(BG_DEP_KIND_BUFFER, highId1),
      makeBgDepKey(BG_DEP_KIND_BUFFER, highId1), // duplicate
      makeBgDepKey(BG_DEP_KIND_TEXTURE, highId2),
      makeBgDepKey(BG_DEP_KIND_SAMPLER, highId3),
      makeBgDepKey(BG_DEP_KIND_PIPELINE, maxU32),
    ]),
    4
  );
  assert.equal(budget.recordDependencies(2, makeBgDepKey(BG_DEP_KIND_BUFFER, 50)), 1);
  // Single Smi dep stores packed Smi number (no array allocation).
  assert.equal(typeof budget._bgToDeps.get(2), 'number');

  // Share buffer 50 between bg 2 and bg 3 -> upgrades to Set; unlinking bg 2 keeps Set (no collapse).
  assert.equal(budget.recordDependencies(3, makeBgDepKey(BG_DEP_KIND_BUFFER, 50)), 1);
  const depSet = budget._depToBgsByKind[BG_DEP_KIND_BUFFER].get(50);
  assert.ok(depSet instanceof Set && depSet.size === 2);
  budget.unlinkDependencies(2);
  assert.strictEqual(budget._depToBgsByKind[BG_DEP_KIND_BUFFER].get(50), depSet, 'Set must not collapse at size === 1');
  assert.equal(depSet.size, 1);
  budget.unlinkDependencies(3);
  assert.equal(budget._depToBgsByKind[BG_DEP_KIND_BUFFER].has(50), false);
  assert.ok(budget._depSetPool.includes(depSet), 'emptied Set should be recycled in pool');

  // 2. Binary CREATE_BIND_GROUP2 packet with high IDs & duplicate entries.
  const payload = makeCreateBindGroup2Payload(4, 900, [
    { binding: 0, entryType: 0, resId: highId3 }, // buffer
    { binding: 1, entryType: 0, resId: highId3 }, // duplicate buffer
    { binding: 2, entryType: 1, resId: 77 }, // texture
    { binding: 3, entryType: 2, resId: 88 }, // sampler
  ]);
  assert.equal(budget.recordDependenciesFromCreateBindGroup2(4, 900, payload, 0, payload.byteLength), 4);
  const bg4List = budget._bgToDeps.get(4);
  assert.ok(Array.isArray(bg4List));
  budget.unlinkDependencies(4);
  assert.ok(budget._depListPool.includes(bg4List), 'unlinked dep list must be recycled in pool');

  // Re-record bg4 and confirm pooled list is reused!
  assert.equal(budget.recordDependenciesFromCreateBindGroup2(4, 900, payload, 0, payload.byteLength), 4);
  assert.strictEqual(budget._bgToDeps.get(4), bg4List, 'must reuse pooled dep list');

  // 3. TEXTURE <-> TEXTURE_VIEW cross-pruning + descriptor deps.
  assert.equal(budget.recordDependencies(5, makeBgDepKey(BG_DEP_KIND_TEXTURE_VIEW, 77)), 1);
  assert.equal(
    budget.recordDependenciesFromDescriptor(6, 901, [
      { planeTextureId: 77, bufferId: 0, samplerId: 0 },
      { planeTextureId: 77, bufferId: 0, samplerId: 0 }, // dup
    ]),
    2
  );
  // Pruning TEXTURE 77 prunes bg 4 (TEXTURE), bg 5 (TEXTURE_VIEW), and bg 6 (TEXTURE).
  assert.equal(budget.pruneByResource(77, BG_DEP_KIND_TEXTURE), 3);

  // 4. Prune high uint32 IDs & verify callback receives exact unsigned ID.
  prunedEvents.length = 0;
  assert.equal(budget.pruneByResource(maxU32, BG_DEP_KIND_PIPELINE), 1);
  assert.equal(prunedEvents.length, 1);
  assert.equal(prunedEvents[0].bgId, 1);
  assert.equal(prunedEvents[0].resId, maxU32);
  assert.equal(prunedEvents[0].depKind, BG_DEP_KIND_PIPELINE);

  // 5. All remaining deps cleaned up and reset() zeroes everything.
  assert.equal(budget.recordDependencies(7, [{ kind: 'bindGroupLayout', id: 555 }]), 1);
  assert.equal(budget.trackedDependencyCount, 1);
  assert.equal(budget.getStats().trackedDependencies, 1);
  assert.equal(budget.pruneByResource(555, BG_DEP_KIND_ALL), 1);
  assert.equal(budget.trackedDependencyCount, 0);

  budget.reset({ resetCounters: true });
  assert.equal(budget.trackedDependencyCount, 0);
  assert.equal(budget._depSetPool.length, 0);
  assert.equal(budget._depListPool.length, 0);
});

test('bind_group_fallback_resources: cached entry.binding identity, skipped Map churn below cap, WeakMap fast cache & invalidation, and non-aliasing writable slots', () => {
  const dev1 = makeMockDevice('dev1');
  const handler = makeMockHandler(dev1, 16);

  const uniformLe = { binding: 0, buffer: { type: 'uniform', minBindingSize: 512 } };
  const rwStorageLe = { binding: 3, buffer: { type: 'storage', minBindingSize: 256 } };
  const texLe = { binding: 1, texture: { sampleType: 'float', viewDimension: '2d' } };
  const storageTexLe = {
    binding: 2,
    storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
  };
  const smpLe = { binding: 4, sampler: { type: 'filtering' } };

  // 1. Cached entry.binding object identity (zero fresh { buffer } wrapper on repeat hits).
  const u1 = dummyResource(handler, uniformLe, 0);
  const u2 = dummyResource(handler, uniformLe, 0);
  assert.strictEqual(u1, u2, 'repeat uniform dummy lookup must return exact cached { buffer } binding object');

  // 2. WeakMap fast path bypasses handler.dummies.get & Map delete/set mutations below maxDummies!
  const t1 = dummyResource(handler, texLe, 1);
  const s1 = dummyResource(handler, smpLe, 4);
  const st1 = dummyResource(handler, storageTexLe, 2); // ownerKey === layoutEntry.binding -> cacheable!
  const rwDefault = dummyResource(handler, rwStorageLe, 3); // ownerKey === layoutEntry.binding -> cacheable!

  let mapGets = 0;
  let mapDeletes = 0;
  let mapSets = 0;
  const origGet = handler.dummies.get.bind(handler.dummies);
  const origDel = handler.dummies.delete.bind(handler.dummies);
  const origSet = handler.dummies.set.bind(handler.dummies);
  handler.dummies.get = (...a) => { mapGets += 1; return origGet(...a); };
  handler.dummies.delete = (...a) => { mapDeletes += 1; return origDel(...a); };
  handler.dummies.set = (...a) => { mapSets += 1; return origSet(...a); };

  assert.strictEqual(dummyResource(handler, uniformLe, 0), u1);
  assert.strictEqual(dummyResource(handler, uniformLe, 99), u1); // read-only ignores ownerKey
  assert.strictEqual(dummyResource(handler, texLe, 1), t1);
  assert.strictEqual(dummyResource(handler, smpLe, 4), s1);
  assert.strictEqual(dummyResource(handler, storageTexLe, 2), st1);
  assert.strictEqual(dummyResource(handler, rwStorageLe, 3), rwDefault);
  assert.strictEqual(dummyResource(handler, rwStorageLe, ''), rwDefault);
  assert.equal(mapGets, 0, 'WeakMap fast cache must avoid handler.dummies.get on repeat immutable layoutEntry hits');
  assert.equal(mapDeletes, 0, 'must not delete from dummies Map below maxDummies');
  assert.equal(mapSets, 0, 'must not re-insert into dummies Map below maxDummies');

  // Restore Map methods.
  handler.dummies.get = origGet;
  handler.dummies.delete = origDel;
  handler.dummies.set = origSet;

  // 3. Distinct writable storage buffer slots & storageTexture slots NEVER alias each other!
  const rwSlot7 = dummyResource(handler, rwStorageLe, 7);
  const rwSlot8 = dummyResource(handler, rwStorageLe, 8);
  assert.notStrictEqual(rwSlot7.buffer, rwDefault.buffer);
  assert.notStrictEqual(rwSlot7.buffer, rwSlot8.buffer);
  assert.strictEqual(dummyResource(handler, rwStorageLe, 7), rwSlot7);

  const stSlot0 = dummyResource(handler, storageTexLe, ''); // slot ordinal 0 != binding 2
  const stSlot5 = dummyResource(handler, storageTexLe, 5);
  assert.notStrictEqual(stSlot0, st1, 'storageTexture ownerKey="" (slot 0) must not alias binding 2');
  assert.notStrictEqual(stSlot5, st1, 'storageTexture slot 5 must not alias binding 2');
  assert.notStrictEqual(stSlot5, stSlot0);

  // 4. Invalidation on device change!
  const dev2 = makeMockDevice('dev2');
  handler.device = dev2;
  handler.dummies = new Map();
  const uDev2 = dummyResource(handler, uniformLe, 0);
  assert.notStrictEqual(uDev2.buffer, u1.buffer);
  assert.equal(uDev2.buffer.deviceTag, 'dev2');

  // 5. Invalidation on clearDummyResources (handler.reset path) even on same device!
  clearDummyResources(handler.dummies);
  const uAfterReset = dummyResource(handler, uniformLe, 0);
  assert.notStrictEqual(uAfterReset.buffer, uDev2.buffer);
  assert.equal(uAfterReset.buffer.destroyed, false);

  // 6. Invalidation on dummy eviction (_dummyMutationEpoch bump) & direct destroyed flag!
  const hSmall = makeMockHandler(dev2, 2);
  const leA = { binding: 0, buffer: { type: 'uniform', minBindingSize: 256 } };
  const leB = { binding: 1, buffer: { type: 'uniform', minBindingSize: 512 } };
  const leC = { binding: 2, buffer: { type: 'uniform', minBindingSize: 1024 } };
  const a1 = dummyResource(hSmall, leA, 0);
  const b1 = dummyResource(hSmall, leB, 1);
  // Pool is now full (size=2 === maxDummies=2): touching leA promotes it via LRU so leB gets evicted!
  assert.strictEqual(dummyResource(hSmall, leA, 0), a1);
  dummyResource(hSmall, leC, 2);
  assert.equal(b1.buffer.destroyed, true, 'LRU promotion at maxDummies must protect leA and evict leB');
  assert.equal(a1.buffer.destroyed, false);

  // Evicting leB bumped _dummyMutationEpoch; requesting leB again must create a fresh live buffer!
  const b2 = dummyResource(hSmall, leB, 1);
  assert.notStrictEqual(b2.buffer, b1.buffer);
  assert.equal(b2.buffer.destroyed, false);

  // Manual markDestroyedDummyObject + destroyed flag also invalidates WeakMap hit!
  b2.buffer.destroyed = true;
  markDestroyedDummyObject(hSmall, b2.buffer);
  const b3 = dummyResource(hSmall, leB, 1);
  assert.notStrictEqual(b3.buffer, b2.buffer);
  assert.equal(b3.buffer.destroyed, false);
});
