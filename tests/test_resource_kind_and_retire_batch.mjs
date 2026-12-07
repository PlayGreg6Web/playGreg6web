import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const kindMod = require(path.join(WORKERS_DIR, 'resource_kind_index.js'));
const retireMod = require(path.join(WORKERS_DIR, 'retire_batch_queue.js'));
const registryMod = require(path.join(WORKERS_DIR, 'resource_registry.js'));
const opsMod = require(path.join(WORKERS_DIR, 'wgpu_resource_ops.js'));

const {
  FAST_HANDLE_LIMIT,
  KIND_NONE,
  KIND_BUFFER,
  KIND_TEXTURE,
  KIND_SAMPLER,
  KIND_BIND_GROUP,
  KIND_BIND_GROUP_LAYOUT,
  KIND_PIPELINE,
  KIND_SHADER_MODULE,
  KIND_QUERY_SET,
  KIND_SWAPCHAIN,
  KIND_VIEW,
  KIND_EXTRA_META,
  KIND_COMPUTE_PIPELINE,
  KIND_PIPELINE_LAYOUT,
  KIND_PENDING_RANGED_PIPELINE,
  KIND_NAME_TO_MASK,
  kindNameToMask,
  ResourceKindIndex,
  createResourceKindIndex,
} = kindMod;

const {
  StaleHandleRing,
  RetireBatchQueue,
  createStaleHandleRing,
  createRetireBatchQueue,
} = retireMod;

const { GpuResourceRegistry, RESOURCE_KIND, RESOURCE_KINDS } = registryMod;
const { WgpuResourceOps } = opsMod;

function createClassicWorkerVm() {
  const sandbox = {
    console,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint8Array,
    Uint16Array,
    Int32Array,
    Float64Array,
    ArrayBuffer,
    DataView,
    Promise,
    BigInt,
    Error,
    TypeError,
    RangeError,
    RegExp,
    TextEncoder,
    TextDecoder,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  return ctx;
}

function makeBufferPacket(id, usage, byteSize) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(byteSize), true);
  return dv;
}

function makeSamplerPacket(id) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(28, 1, true);
  return dv;
}

function createMockProcessor(ops) {
  const invalidatedDeps = [];
  const registry = new GpuResourceRegistry({ framesInFlight: 3, softBudgetBytes: null });
  const processor = {
    device: {
      createBuffer(desc) {
        return { size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
      },
      createTexture(desc) {
        return {
          desc,
          destroyed: false,
          createView() { return { isView: true }; },
          destroy() { this.destroyed = true; },
        };
      },
      createSampler(desc) {
        return { desc, isSampler: true };
      },
    },
    resourceRegistry: registry,
    buffers: new Map(),
    _bufferMeta: new Map(),
    textures: new Map(),
    textureViews: new Map(),
    _textureMeta: new Map(),
    _textureObjMeta: new WeakMap(),
    _textureViewCache: new WeakMap(),
    samplers: new Map(),
    bindGroups: new Map(),
    _bindGroupKinds: new Map(),
    _bindGroupMeta: new Map(),
    _bindGroupDeps: new Map([['seed', new Set(['sig0'])]]),
    _v2BindGroupLayouts: new Map(),
    _v2PipelineLayouts: new Map(),
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _shaderModuleLru: new Map(),
    _inFlightRangedShaders: new Set(),
    _pendingRangedPipelines: new Map(),
    pipelines: new Map(),
    _pipelineMeta: new Map(),
    computePipelines: new Map(),
    _computePipelineMeta: new Map(),
    _pipelineBindGroupLayouts: new Map(),
    _computePipelineBindGroupLayouts: new Map(),
    _pipelineReflectionGroups: new Map(),
    _computePipelineReflectionGroups: new Map(),
    _shaderReflectionKeys: new Map(),
    _deferredResourceBytes: new WeakMap(),
    _deferredGpuDestroys: [],
    _inFlightDeferredDestroys: new Set(),
    _liveBufferBytes: 0,
    _peakBufferBytes: 0,
    _liveTextureBytes: 0,
    _peakTextureBytes: 0,
    _pendingDeferredDestroyBytes: 0,
    _liveDeferredRangedShaderCount: 0,
    _replayingResources: false,
    _invalidatedDeps: invalidatedDeps,
    _destroyBufferIfPresent(id) { return ops.destroyBufferIfPresent(this, id); },
    _destroyTextureIfPresent(id) { return ops.destroyTextureIfPresent(this, id); },
    _retireOrDestroyGpuResource(res) { if (res && typeof res.destroy === 'function') res.destroy(); },
    _invalidateBindGroupReuseFor(depKey) { invalidatedDeps.push(depKey); },
    _invalidateSpecializedBindGroupsFor() {},
    _invalidateSpecializedPipelinesFor() {},
    _normalizeTextureDescriptor(desc) { return desc; },
    _createSafeTextureView(tex) { return tex.createView(); },
    _recordTextureByteAccounting(id, tex, meta) {
      this._textureMeta.set(id, { ...meta, texture: tex });
      this._liveTextureBytes += meta.byteSize || 0;
    },
  };
  return processor;
}

// ---------------------------------------------------------------------------
// 1. ResourceKindIndex tests
// ---------------------------------------------------------------------------

test('ResourceKindIndex: low-ID Uint16Array fast path, bitmask ops, highWater & clear', () => {
  const idx = createResourceKindIndex();
  assert.equal(idx.fastLimit, FAST_HANDLE_LIMIT);
  assert.equal(idx.overflowSize, 0);
  assert.equal(idx.get(0), KIND_NONE);
  assert.equal(idx.get(1234), KIND_NONE);

  idx.mark(0, KIND_BUFFER);
  idx.mark(42, KIND_TEXTURE | KIND_VIEW);
  idx.mark(65535, KIND_PIPELINE | KIND_EXTRA_META);

  assert.equal(idx.overflowSize, 0);
  assert.equal(idx.highWater, 65536);
  assert.equal(idx.get(0), KIND_BUFFER);
  assert.equal(idx.get(42), KIND_TEXTURE | KIND_VIEW);
  assert.equal(idx.has(42, KIND_TEXTURE), true);
  assert.equal(idx.has(42, KIND_VIEW), true);
  assert.equal(idx.has(42, KIND_BUFFER), false);
  assert.equal(idx.get(65535), KIND_PIPELINE | KIND_EXTRA_META);

  idx.unmark(42, KIND_VIEW);
  assert.equal(idx.get(42), KIND_TEXTURE);
  assert.equal(idx.has(42, KIND_VIEW), false);

  const taken = idx.take(42);
  assert.equal(taken, KIND_TEXTURE);
  assert.equal(idx.get(42), 0);
  assert.equal(idx.take(42), 0);

  idx.clear();
  assert.equal(idx.highWater, 0);
  assert.equal(idx.get(0), 0);
  assert.equal(idx.get(65535), 0);
});

test('ResourceKindIndex: high-ID >= 65536 overflow Map, take, unmark cleanup & invalid inputs', () => {
  const idx = new ResourceKindIndex();
  const hiA = 65536;
  const hiB = 1_000_000;
  const hiMax = Number.MAX_SAFE_INTEGER;

  idx.mark(hiA, KIND_SAMPLER | KIND_BIND_GROUP);
  idx.mark(hiB, KIND_SHADER_MODULE | KIND_QUERY_SET | KIND_SWAPCHAIN);
  idx.mark(hiMax, KIND_COMPUTE_PIPELINE | KIND_PIPELINE_LAYOUT | KIND_PENDING_RANGED_PIPELINE);

  assert.equal(idx.overflowSize, 3);
  assert.equal(idx.get(hiA), KIND_SAMPLER | KIND_BIND_GROUP);
  assert.equal(idx.get(hiB), KIND_SHADER_MODULE | KIND_QUERY_SET | KIND_SWAPCHAIN);
  assert.equal(idx.get(hiMax), KIND_COMPUTE_PIPELINE | KIND_PIPELINE_LAYOUT | KIND_PENDING_RANGED_PIPELINE);

  idx.unmark(hiA, KIND_SAMPLER);
  assert.equal(idx.get(hiA), KIND_BIND_GROUP);
  assert.equal(idx.overflowSize, 3);

  idx.unmark(hiA, KIND_BIND_GROUP);
  assert.equal(idx.get(hiA), 0);
  assert.equal(idx.overflowSize, 2);

  assert.equal(idx.take(hiB), KIND_SHADER_MODULE | KIND_QUERY_SET | KIND_SWAPCHAIN);
  assert.equal(idx.get(hiB), 0);
  assert.equal(idx.overflowSize, 1);

  // Invalid handles never throw or corrupt state.
  idx.mark(-1, KIND_BUFFER);
  idx.mark(1.5, KIND_BUFFER);
  idx.mark(NaN, KIND_BUFFER);
  idx.mark('12', KIND_BUFFER);
  assert.equal(idx.get(-1), 0);
  assert.equal(idx.get(1.5), 0);
  assert.equal(idx.take(-5), 0);
  assert.equal(idx.overflowSize, 1);

  idx.clear();
  assert.equal(idx.overflowSize, 0);
  assert.equal(idx.get(hiMax), 0);

  // Every RESOURCE_KIND maps to a distinct non-zero bitmask.
  const seen = new Set();
  for (const kind of RESOURCE_KINDS) {
    const bit = kindNameToMask(kind);
    assert.ok(bit > 0 && (bit & (bit - 1)) === 0, `kind ${kind} must map to a single bit`);
    assert.equal(KIND_NAME_TO_MASK[kind], bit);
    assert.equal(seen.has(bit), false);
    seen.add(bit);
  }
});

// ---------------------------------------------------------------------------
// 2. RetireBatchQueue & StaleHandleRing tests
// ---------------------------------------------------------------------------

test('RetireBatchQueue: O(1) batch collection with 10,000 retired resources across 4 fences', () => {
  const queue = createRetireBatchQueue();
  const TOTAL = 10_000;
  const PER_FENCE = 2500;
  for (let f = 1; f <= 4; f += 1) {
    for (let i = 0; i < PER_FENCE; i += 1) {
      const id = (f - 1) * PER_FENCE + i;
      queue.push({ id, fence: f, byteSize: 64 }, f, 64, f);
    }
  }
  assert.equal(queue.length, TOTAL);
  assert.equal(queue.batchCount, 4);
  assert.equal(queue.pendingBytes, TOTAL * 64);

  // Pop fence 1 in a single batch.
  const popped1 = [];
  const count1 = queue.collectFenceDone(1, (e) => popped1.push(e.id));
  assert.equal(count1, PER_FENCE);
  assert.equal(popped1.length, PER_FENCE);
  assert.equal(popped1[0], 0);
  assert.equal(popped1[PER_FENCE - 1], PER_FENCE - 1);
  assert.equal(queue.length, TOTAL - PER_FENCE);
  assert.equal(queue.batchCount, 3);

  // Pop fences 2 and 3 together.
  let count23 = 0;
  const ret23 = queue.collectFenceDone(3, (e) => {
    assert.ok(e.fence === 2 || e.fence === 3);
    count23 += 1;
  });
  assert.equal(ret23, PER_FENCE * 2);
  assert.equal(count23, PER_FENCE * 2);
  assert.equal(queue.length, PER_FENCE);
  assert.equal(queue.batchCount, 1);

  // drainAll collects remaining fence 4 entries and resets queue cleanly.
  let drained = 0;
  const drainRet = queue.drainAll((e) => {
    assert.equal(e.fence, 4);
    drained += 1;
  });
  assert.equal(drainRet, PER_FENCE);
  assert.equal(drained, PER_FENCE);
  assert.equal(queue.length, 0);
  assert.equal(queue.batchCount, 0);
  assert.equal(queue.pendingBytes, 0);
  assert.ok(queue._pool.length >= 1, 'completed batches should be pooled for reuse');
});

test('RetireBatchQueue: sealOpenBatch, ABA token guard, fenceFailed epoch fallback & trimOldestUntil', () => {
  const queue = new RetireBatchQueue();
  for (let i = 0; i < 5; i += 1) queue.push({ id: i, byteSize: 100 }, 1, 100, 0);
  assert.equal(queue.hasUnsealed, true);
  const b1 = queue.sealOpenBatch(true, 10);
  const tok1 = b1._token;
  assert.equal(queue.hasUnsealed, false);
  assert.equal(queue.hasFenceDonePending, false);

  // Frame 2 batch with failed fence falls back to epoch expiration.
  for (let i = 5; i < 10; i += 1) queue.push({ id: i, byteSize: 100 }, 2, 100, 0);
  const b2 = queue.sealOpenBatch(true, 11);
  const tok2 = b2._token;
  assert.equal(queue.markBatchFenceFailed(b2, tok2), true);

  // Resolve b1 -> collectFenceDone pops only b1, not b2.
  assert.equal(queue.markBatchFenceDone(b1, tok1), true);
  assert.equal(queue.hasFenceDonePending, true);
  const ids1 = [];
  assert.equal(queue.collectFenceDone((e) => ids1.push(e.id)), 5);
  assert.deepEqual(ids1, [0, 1, 2, 3, 4]);
  assert.equal(queue.hasFenceDonePending, false);
  assert.equal(queue.length, 5);

  // Stale token on recycled b1 must be rejected (ABA guard).
  assert.equal(queue.markBatchFenceDone(b1, tok1), false);

  // Frame 3: b2 (retireFrame 2, framesInFlight 3) not yet elapsed -> 0 collected.
  assert.equal(queue.collect(3, 3, false, () => {}), 0);
  assert.equal(queue.length, 5);

  // Partial trimOldestUntil pops exactly 2 oldest entries from b2 without shift/splice.
  const trimmed = [];
  let budget = 500;
  queue.trimOldestUntil(
    () => budget > 300,
    (e) => { trimmed.push(e.id); budget -= e.byteSize; },
    (e) => e.byteSize
  );
  assert.deepEqual(trimmed, [5, 6]);
  assert.equal(queue.length, 3);
  assert.equal(queue.pendingBytes, 300);

  // Frame 5: b2 epoch elapsed (5 - 2 >= 3) -> remaining 3 collected.
  const rest = [];
  assert.equal(queue.collect(5, 3, false, (e) => rest.push(e.id)), 3);
  assert.deepEqual(rest, [7, 8, 9]);
  assert.equal(queue.length, 0);
  assert.equal(queue.pendingBytes, 0);
});

test('StaleHandleRing: zero-alloc wraparound, recency refresh, mid-ring delete, overflow & cap=1', () => {
  const ring = createStaleHandleRing(4, 65536);
  assert.equal(ring._allocated, false);
  assert.equal(ring.has(1), false);
  assert.equal(ring.size, 0);

  ring.add(10).add(20).add(30).add(40);
  assert.equal(ring.size, 4);
  assert.equal(ring.has(10), true);
  assert.equal(ring.has(40), true);

  // Refresh 10 so 20 becomes oldest, then wraparound with 50 -> 20 evicted, 10 kept.
  ring.add(10);
  ring.add(50);
  assert.equal(ring.size, 4);
  assert.equal(ring.has(20), false);
  assert.equal(ring.has(10), true);
  assert.equal(ring.has(30), true);
  assert.equal(ring.has(40), true);
  assert.equal(ring.has(50), true);

  // Delete middle element 40, then add overflow handle >= 65536.
  assert.equal(ring.delete(40), true);
  assert.equal(ring.delete(40), false);
  assert.equal(ring.size, 3);
  assert.equal(ring.has(40), false);

  const big = 100_000;
  ring.add(big);
  assert.equal(ring.size, 4);
  assert.equal(ring.has(big), true);

  // Next add evicts 30 (oldest remaining).
  ring.add(60);
  assert.equal(ring.has(30), false);
  assert.equal(ring.has(big), true);
  assert.equal(ring.has(60), true);

  ring.clear();
  assert.equal(ring.size, 0);
  assert.equal(ring.has(big), false);
  assert.equal(ring.has(60), false);

  // Capacity 1 edge case.
  const tiny = new StaleHandleRing(1, 65536);
  tiny.add(7);
  assert.equal(tiny.has(7), true);
  tiny.add(7);
  assert.equal(tiny.size, 1);
  tiny.add(8);
  assert.equal(tiny.has(7), false);
  assert.equal(tiny.has(8), true);
  assert.equal(tiny.delete(8), true);
  assert.equal(tiny.size, 0);
});

// ---------------------------------------------------------------------------
// 3. WgpuResourceOps masked handleDestroyResource + safe fallback
// ---------------------------------------------------------------------------

test('WgpuResourceOps.handleDestroyResource skips unrelated maps for known kind AND falls back for untracked test-injected handles', () => {
  const ops = new WgpuResourceOps();
  const processor = createMockProcessor(ops);

  // Create a tracked buffer (id 101) via handleCreateBuffer.
  ops.handleCreateBuffer(processor, makeBufferPacket(101, 0x88, 1024), 0);
  assert.equal(processor.buffers.has(101), true);
  assert.equal(processor._resourceKindIndex.get(101), KIND_BUFFER);

  // Instrument unrelated maps to fail if probed during buffer destroy!
  const touched = [];
  const spyMethod = (obj, name, label) => {
    const orig = obj[name].bind(obj);
    obj[name] = (...args) => {
      touched.push(label);
      return orig(...args);
    };
    return () => { obj[name] = orig; };
  };
  const restores = [
    spyMethod(processor.textures, 'get', 'textures.get'),
    spyMethod(processor.textureViews, 'get', 'textureViews.get'),
    spyMethod(processor.samplers, 'get', 'samplers.get'),
    spyMethod(processor.bindGroups, 'get', 'bindGroups.get'),
    spyMethod(processor.pipelines, 'get', 'pipelines.get'),
    spyMethod(processor.computePipelines, 'get', 'computePipelines.get'),
    spyMethod(processor.shaderModules, 'get', 'shaderModules.get'),
    spyMethod(processor._v2BindGroupLayouts, 'delete', 'bgl.delete'),
    spyMethod(processor._v2PipelineLayouts, 'delete', 'pl.delete'),
  ];

  processor._invalidatedDeps.length = 0;
  ops.handleDestroyResource(processor, 101);
  for (const r of restores) r();

  assert.equal(processor.buffers.has(101), false);
  assert.equal(processor._bufferMeta.has(101), false);
  assert.equal(processor._liveBufferBytes, 0);
  assert.equal(processor._resourceKindIndex.get(101), 0);
  assert.deepEqual(touched, [], 'tracked buffer destroy must not probe unrelated resource maps');
  assert.deepEqual(
    processor._invalidatedDeps,
    ['buf:101'],
    'tracked buffer destroy must not allocate smp:/bg:/pipe:/bgl:/tex: invalidation keys'
  );

  // Tracked texture destroy skips buffer, sampler, bindGroup, pipeline, and shader maps.
  ops.createTrackedTexture(processor, 202, {
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    format: 'rgba8unorm',
    usage: 0x06,
    dimension: '2d',
  });
  const texTouched = [];
  const texRestores = [
    spyMethod(processor.buffers, 'get', 'buffers.get'),
    spyMethod(processor.samplers, 'get', 'samplers.get'),
    spyMethod(processor.bindGroups, 'get', 'bindGroups.get'),
    spyMethod(processor.pipelines, 'get', 'pipelines.get'),
    spyMethod(processor.shaderModules, 'get', 'shaderModules.get'),
  ];
  processor._invalidatedDeps.length = 0;
  ops.handleDestroyResource(processor, 202);
  for (const r of texRestores) r();

  assert.equal(processor.textures.has(202), false);
  assert.equal(processor.textureViews.has(202), false);
  assert.deepEqual(texTouched, [], 'tracked texture destroy must not probe unrelated maps');
  assert.ok(processor._invalidatedDeps.includes('tex:202'));
  assert.ok(!processor._invalidatedDeps.includes('smp:202'));
  assert.ok(!processor._invalidatedDeps.includes('bg:202'));

  // Untracked test-injected handles (kindMask === 0) MUST still be cleaned up via full fallback!
  const fakeBuf = { size: 64, destroyed: false, destroy() { this.destroyed = true; } };
  const fakeTex = { destroyed: false, destroy() { this.destroyed = true; } };
  processor.buffers.set(303, fakeBuf);
  processor._bufferMeta.set(303, { byteSize: 64 });
  processor._liveBufferBytes += 64;
  processor.samplers.set(304, { isSampler: true });
  processor.bindGroups.set(305, { isBg: true });
  processor._v2BindGroupLayouts.set(306, { id: 306 });
  processor._v2PipelineLayouts.set(307, { id: 307 });
  processor.pipelines.set(308, { isPipe: true });
  processor.computePipelines.set(309, { isCompute: true });
  processor.shaderModules.set(310, { module: {} });
  processor.textures.set(311, fakeTex);

  for (const id of [303, 304, 305, 306, 307, 308, 309, 310, 311]) {
    assert.equal(processor._resourceKindIndex.get(id), 0);
    ops.handleDestroyResource(processor, id);
  }
  assert.equal(processor.buffers.has(303), false);
  assert.equal(fakeBuf.destroyed, true);
  assert.equal(processor.samplers.has(304), false);
  assert.equal(processor.bindGroups.has(305), false);
  assert.equal(processor._v2BindGroupLayouts.has(306), false);
  assert.equal(processor._v2PipelineLayouts.has(307), false);
  assert.equal(processor.pipelines.has(308), false);
  assert.equal(processor.computePipelines.has(309), false);
  assert.equal(processor.shaderModules.has(310), false);
  assert.equal(processor.textures.has(311), false);
  assert.equal(fakeTex.destroyed, true);

  // resetForDeviceLoss clears _resourceKindIndex.
  ops.handleCreateSampler(processor, makeSamplerPacket(404), 0);
  assert.equal(processor._resourceKindIndex.get(404), KIND_SAMPLER);
  ops.resetForDeviceLoss(processor);
  assert.equal(processor._resourceKindIndex.get(404), 0);
});

test('WgpuResourceOps: 6,100 buffer create/destroy churn leaves zero live leaks', () => {
  const ops = new WgpuResourceOps();
  const processor = createMockProcessor(ops);
  const dv = new DataView(new ArrayBuffer(16));
  dv.setUint32(4, 0x88, true);
  dv.setBigUint64(8, 256n, true);

  for (let i = 1; i <= 6100; i += 1) {
    dv.setUint32(0, i, true);
    ops.handleCreateBuffer(processor, dv, 0);
  }
  assert.equal(processor.buffers.size, 6100);
  assert.equal(processor._liveBufferBytes, 6100 * 256);

  for (let i = 1; i <= 6100; i += 1) {
    ops.handleDestroyResource(processor, i);
  }
  assert.equal(processor.buffers.size, 0);
  assert.equal(processor._liveBufferBytes, 0);
  assert.equal(processor.resourceRegistry.getStats().pendingRetireCount, 6100);
  const res = processor.resourceRegistry.collect(true);
  assert.equal(res.destroyedCount, 6100);
  assert.equal(res.freedBytes, 6100 * 256);
});

// ---------------------------------------------------------------------------
// 4. GpuResourceRegistry integration (kind-masked retireHandle + batched fences)
// ---------------------------------------------------------------------------

test('GpuResourceRegistry: retireHandle skips unrelated tables when kind is indexed & falls back on direct map poke', () => {
  const reg = new GpuResourceRegistry({ framesInFlight: 3, softBudgetBytes: null });
  reg.register(RESOURCE_KIND.BUFFER, 55, { destroy() {} }, { byteSize: 512 });

  const probedTables = [];
  const restores = [];
  for (const kind of RESOURCE_KINDS) {
    if (kind === RESOURCE_KIND.BUFFER) continue;
    const tbl = reg._tablesByKind[kind];
    const orig = tbl.get.bind(tbl);
    tbl.get = (k) => {
      probedTables.push(kind);
      return orig(k);
    };
    restores.push(() => { tbl.get = orig; });
  }

  assert.equal(reg.retireHandle(55), 1);
  for (const r of restores) r();
  assert.deepEqual(probedTables, [], 'retireHandle must only touch tables matching ResourceKindIndex mask');

  // Direct test poke into _tablesByKind without calling register() (kindMask === 0) still retires via fallback.
  const pokedEntry = {
    kind: RESOURCE_KIND.SAMPLER,
    vramKind: 'sampler',
    handle: 777,
    resource: { destroy() {} },
    byteSize: 0,
    label: 'poked',
    tag: null,
    registeredAtFrame: 0,
    registrationSeq: 99,
    retiredAtFrame: -1,
    sealed: false,
    hasFence: false,
    fenceDone: false,
    fenceFailed: false,
    destroyed: false,
    textureId: null,
    textureGeneration: 0,
  };
  reg._tablesByKind[RESOURCE_KIND.SAMPLER].set(777, pokedEntry);
  assert.equal(reg._kindIndex.get(777), 0);
  assert.equal(reg.retireHandle(777), 1);
  assert.equal(reg._tablesByKind[RESOURCE_KIND.SAMPLER].has(777), false);
});

test('GpuResourceRegistry: 10,000 retired resources across 4 promise fences collect in O(1) batches & destroyAll cleanly', async () => {
  const reg = new GpuResourceRegistry({ framesInFlight: 4, softBudgetBytes: null, maxStaleHandleHistory: 2048 });
  const resolvers = [];
  const makeFence = () => new Promise((resolve) => resolvers.push(resolve));

  let destroyedCount = 0;
  for (let frame = 0; frame < 4; frame += 1) {
    if (frame > 0) reg.beginFrame(frame);
    for (let i = 0; i < 2500; i += 1) {
      const h = frame * 2500 + i + 1;
      reg.register(
        RESOURCE_KIND.BUFFER,
        h,
        { destroyed: false, destroy() { this.destroyed = true; destroyedCount += 1; } },
        { byteSize: 32 }
      );
      reg.retire(RESOURCE_KIND.BUFFER, h);
    }
    const sealed = reg.endFrame(makeFence());
    assert.equal(sealed.sealedCount, 2500);
  }

  assert.equal(reg._retireQueue.batchCount, 4);
  assert.equal(reg.getStats().pendingRetireCount, 10_000);
  assert.equal(reg.getStats().pendingRetireBytes, 10_000 * 32);
  // Stale handle ring stays strictly bounded to maxStaleHandleHistory.
  assert.equal(reg._retiredBuffers.size, 2048);

  // Resolve fences 0 and 1.
  resolvers[0]();
  resolvers[1]();
  await Promise.resolve();
  await Promise.resolve();

  const col = reg.collectFenceDone();
  assert.equal(col.destroyedCount, 5000);
  assert.equal(col.freedBytes, 5000 * 32);
  assert.equal(col.remainingCount, 5000);
  assert.equal(destroyedCount, 5000);
  assert.equal(reg._retireQueue.batchCount, 2);

  // destroyAll cleans up the remaining 5,000 entries across fences 2 & 3.
  const all = reg.destroyAll();
  assert.equal(all.destroyedCount, 5000);
  assert.equal(all.freedBytes, 5000 * 32);
  assert.equal(destroyedCount, 10_000);
  assert.equal(reg.getStats().pendingRetireCount, 0);
  assert.equal(reg.getStats().pendingRetireBytes, 0);
});

// ---------------------------------------------------------------------------
// 5. Classic Web Worker VM dual compatibility (double importScripts)
// ---------------------------------------------------------------------------

test('Classic Web Worker VM: double importScripts loads resource_kind_index.js & retire_batch_queue.js cleanly with zero ES syntax or leaks', () => {
  for (const file of ['resource_kind_index.js', 'retire_batch_queue.js']) {
    const src = fs.readFileSync(path.join(WORKERS_DIR, file), 'utf8');
    assert.equal(/^\s*(?:import|export)\b/m.test(src), false, `${file} must contain zero ES import/export syntax`);
  }

  const ctx = createClassicWorkerVm();
  assert.doesNotThrow(() => {
    ctx.importScripts('./resource_kind_index.js', './retire_batch_queue.js', './resource_registry.js');
    ctx.importScripts('./resource_kind_index.js', './retire_batch_queue.js', './resource_registry.js');
  });

  assert.ok(ctx.PlayGta6ResourceKindIndex);
  assert.ok(ctx.PlayGta6RetireBatchQueue);
  assert.ok(ctx.PlayGta6ResourceRegistry);
  assert.equal(Object.isFrozen(ctx.PlayGta6ResourceKindIndex), true);
  assert.equal(Object.isFrozen(ctx.PlayGta6RetireBatchQueue), true);

  const vmResult = vm.runInContext(
    `
    const reg = new PlayGta6ResourceRegistry.GpuResourceRegistry({ framesInFlight: 2, softBudgetBytes: null });
    reg.register('buffer', 1, { destroy() {} }, { byteSize: 128 });
    const hasKindIdx = reg._kindIndex !== null && reg._kindIndex.get(1) === PlayGta6ResourceKindIndex.KIND_BUFFER;
    const hasBatchQueue = reg._retireQueue instanceof PlayGta6RetireBatchQueue.RetireBatchQueue;
    const hasStaleRing = reg._retiredBuffers instanceof PlayGta6RetireBatchQueue.StaleHandleRing;
    const retired = reg.retireHandle(1);
    const col = reg.collect(true);
    ({ hasKindIdx, hasBatchQueue, hasStaleRing, retired, destroyed: col.destroyedCount });
    `,
    ctx
  );

  assert.deepEqual({ ...vmResult }, {
    hasKindIdx: true,
    hasBatchQueue: true,
    hasStaleRing: true,
    retired: 1,
    destroyed: 1,
  });
});
