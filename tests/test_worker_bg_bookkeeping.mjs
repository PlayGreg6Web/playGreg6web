// Synthetic tests for the cheaper per-bind / per-create bind-group bookkeeping (#2419):
// second-chance LRU in the v2 dedup cache, the device-loss replay journal and the live
// bind-group budget, adaptive dedup admission, and closure-free dependency indexing.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { BindGroupV2DedupCache } = require('../web/workers/bind_group_v2_fastpath.js');
const { WgpuBindGroupBudget, BG_DEP_KIND_BUFFER } = require('../web/workers/wgpu_bind_group_budget.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

// ---- v2 dedup cache ----

const LAYOUT = { kind: 'GPUBindGroupLayout' };
const DEVICE = { kind: 'GPUDevice' };

function makeViews(n) {
  const out = [];
  for (let i = 0; i < n; i += 1) out.push({ kind: 'GPUTextureView', i });
  return out;
}

function lookupOrStore(cache, view) {
  const res = [view];
  const hit = cache.lookupParallel(LAYOUT, [0], res, 1, DEVICE, 0, null);
  if (hit) return true;
  cache.storeParallel(LAYOUT, [0], res, 1, { kind: 'GPUBindGroup', view }, DEVICE, 0, null);
  return false;
}

test('dedup cache: a hit flags the record instead of reordering, eviction gives it a second chance', () => {
  const cache = new BindGroupV2DedupCache(4);
  const views = makeViews(5);
  for (let i = 0; i < 4; i += 1) lookupOrStore(cache, views[i]);
  const orderBefore = [...cache._entries.keys()];
  assert.equal(lookupOrStore(cache, views[0]), true);
  assert.deepEqual([...cache._entries.keys()], orderBefore, 'hit must not reorder the Map');
  lookupOrStore(cache, views[4]);
  assert.equal(cache.size, 4);
  assert.equal(lookupOrStore(cache, views[0]), true, 'referenced oldest entry survives one eviction');
  assert.equal(cache.lookupParallel(LAYOUT, [0], [views[1]], 1, DEVICE, 0, null), null, 'next oldest is evicted');
  const st = cache.getStats();
  assert.equal(st.hits, 2);
  assert.equal(st.evictions, 1);
});

test('dedup cache: no reuse switches to sampled admission, reuse switches it back', () => {
  const cache = new BindGroupV2DedupCache(1024);
  const unique = makeViews(3 * 2048);
  for (const v of unique) lookupOrStore(cache, v);
  let st = cache.getStats();
  assert.equal(st.sampledAdmission, true);
  assert.ok(st.admitSkips > 1500, `admitSkips=${st.admitSkips}`);
  assert.ok(st.evictions < 3 * 2048 - 1024 - 1500, 'skipped misses do not insert + evict');

  // A small working set that is looked up again: skipped hashes land in the ghost table, so their
  // second miss is admitted, later lookups hit, and the next window restores full admission.
  const hot = makeViews(64);
  for (let round = 0; round < 80; round += 1) {
    for (const v of hot) lookupOrStore(cache, v);
  }
  st = cache.getStats();
  assert.equal(st.sampledAdmission, false);
  assert.ok(st.hits > 64 * 70, `hits=${st.hits}`);
});

test('dedup cache: a cyclic working set larger than the cap grows the cap (bounded)', () => {
  const cache = new BindGroupV2DedupCache(64);
  const ring = makeViews(100);
  for (let round = 0; round < 200; round += 1) {
    for (const v of ring) lookupOrStore(cache, v);
  }
  const st = cache.getStats();
  assert.ok(st.ghostHits > 0);
  assert.equal(st.maxEntries, 128);
  assert.ok(st.hits > 100 * 150, `hits=${st.hits}`);

  const big = new BindGroupV2DedupCache(64);
  const wide = makeViews(2000);
  for (let round = 0; round < 20; round += 1) {
    for (const v of wide) lookupOrStore(big, v);
  }
  assert.equal(big.getStats().maxEntries, 128, 'growth is capped at 2x the configured size');
});

// ---- live bind-group budget ----

test('budget: touch does not reorder; evictOverBudget requeues recently used entries and terminates', () => {
  const b = new WgpuBindGroupBudget({ maxLiveBindGroups: 2, minIdleFrames: 0 });
  for (let id = 1; id <= 4; id += 1) b.recordCreate(id, 7, 0);
  assert.equal(b.touch(1, 5), true);
  assert.deepEqual([...b._entries.keys()], [1, 2, 3, 4]);

  const evicted = [];
  const out = b.evictOverBudget(5, { canEvict: () => true, onEvict: (id) => evicted.push(id) });
  assert.deepEqual(evicted, [2, 3]);
  assert.equal(out.remainingLive, 2);
  assert.equal(b.getLastUseFrame(1), 5);
  assert.equal(b.wasEvicted(2), true);

  // Everything recently used: one requeue each, then stop (no endless loop), nothing evicted.
  const c = new WgpuBindGroupBudget({ maxLiveBindGroups: 1, minIdleFrames: 2 });
  for (let id = 1; id <= 5; id += 1) c.recordCreate(id, 1, 9);
  assert.equal(c.evictOverBudget(10, { canEvict: () => true }).evictedCount, 0);
  assert.equal(c.live, 5);
});

test('budget: CreateBindGroup2 dependencies are deduplicated and prune by resource', () => {
  const b = new WgpuBindGroupBudget({ maxLiveBindGroups: 16 });
  const payload = new DataView(new ArrayBuffer(16 + 3 * 48));
  payload.setUint32(0, 50, true);
  payload.setUint32(4, 9, true);
  payload.setUint32(8, 3, true);
  [
    [0, 0, 70],
    [1, 0, 70],
    [2, 1, 80],
  ].forEach(([binding, type, id], i) => {
    payload.setUint32(16 + i * 48, binding, true);
    payload.setUint32(16 + i * 48 + 4, type, true);
    payload.setUint32(16 + i * 48 + 8, id, true);
  });
  b.recordCreate(50, 9, 0);
  assert.equal(b.recordDependenciesFromCreateBindGroup2(50, 9, payload, 0, payload.byteLength), 3);
  assert.equal(b.trackedDependencyCount, 3);
  assert.equal(b.pruneByResource(70, BG_DEP_KIND_BUFFER, () => {}), 1);
  assert.equal(b.live, 0);
  assert.equal(b.trackedDependencyCount, 0, 'pruning a live bind group unlinks all of its edges');
});

// ---- device-loss replay journal ----

function packet(opcode, payload) {
  const out = new Uint8Array(8 + payload.byteLength);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function concat(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.byteLength;
  }
  return out;
}

function createBufferPacket(id, size) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, 0x48, true);
  v.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, p);
}

function layoutPacket(id) {
  const p = new Uint8Array(48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, 1, true);
  v.setUint32(28, 3, true); // visibility
  v.setBigUint64(40, 16n, true); // minBindingSize
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function bindGroup2Packet(id, layoutId, bufferId) {
  const p = new Uint8Array(16 + 48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, 1, true);
  v.setUint32(16 + 8, bufferId, true);
  v.setBigUint64(16 + 24, 64n, true);
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, p);
}

function mockDevice(label) {
  const obj = (kind, extra = {}) => ({ kind, device: label, ...extra });
  return {
    label,
    lost: new Promise(() => {}),
    features: new Set(),
    limits: {},
    queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d) => obj('GPUBuffer', { size: d.size, destroyed: false, destroy() { this.destroyed = true; } }),
    createTexture: (d) => obj('GPUTexture', { desc: d, createView: () => obj('GPUTextureView'), destroy() {} }),
    createSampler: (d) => obj('GPUSampler', { desc: d }),
    createShaderModule: (d) => obj('GPUShaderModule', { code: d.code }),
    createBindGroupLayout: (d) => obj('GPUBindGroupLayout', { desc: d }),
    createPipelineLayout: (d) => obj('GPUPipelineLayout', { desc: d }),
    createBindGroup: (d) => obj('GPUBindGroup', { desc: d }),
    createCommandEncoder: () => ({ finish: () => obj('GPUCommandBuffer') }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
    addEventListener() {},
    removeEventListener() {},
    destroy() {},
  };
}

function mockContext() {
  return { getCurrentTexture: () => ({ createView: () => ({}) }), configure() {} };
}

test('replay journal: touch flags without reordering, eviction spares touched bind groups, replay after a simulated loss restores the live set', () => {
  const proc = new WgpuCommandProcessor(mockDevice('dev1'), mockContext(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
    replayMaxBindGroups: 3,
  });
  installRenderStatePackets(proc);
  proc.executeCommandBuffer(
    concat([
      createBufferPacket(1, 256),
      layoutPacket(2),
      bindGroup2Packet(100, 2, 1),
      bindGroup2Packet(101, 2, 1),
      bindGroup2Packet(102, 2, 1),
    ])
  );
  assert.deepEqual([...proc._replayBindGroupKeys.keys()], [100, 101, 102]);
  proc._touchReplayBindGroup(100);
  assert.deepEqual([...proc._replayBindGroupKeys.keys()], [100, 101, 102], 'touch must not reorder');
  assert.equal(proc._replayLog.get('bindGroup:100').touched, true);

  proc.executeCommandBuffer(bindGroup2Packet(103, 2, 1));
  assert.equal(proc._replayBindGroupKeys.has(100), true, 'touched oldest entry gets a second chance');
  assert.equal(proc._replayBindGroupKeys.has(101), false, 'oldest untouched entry is evicted');
  assert.equal(proc._replayLog.get('bindGroup:100').touched, false);
  assert.equal(proc._replayBindGroupDeps.has(101), false);

  const dev2 = mockDevice('dev2');
  proc.beginDeviceRecovery();
  proc.rebindDevice(dev2, mockContext(), { format: 'bgra8unorm' });
  installRenderStatePackets(proc);
  const summary = proc.replayRecordedResources();
  proc.endDeviceRecovery(true);
  assert.equal(summary.failedResources, 0);
  for (const id of [100, 102, 103]) {
    assert.equal(proc.bindGroups.get(id).device, 'dev2', `bind group ${id} replayed on the new device`);
  }
  assert.equal(proc.buffers.get(1).device, 'dev2');

  // Destroying the shared buffer prunes every recorded bind group and leaves no dependency edges.
  proc.executeCommandBuffer(packet(OPCODES.DESTROY_RESOURCE, new Uint8Array([1, 0, 0, 0])));
  assert.equal(proc._replayBindGroupKeys.size, 0);
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);
  proc.destroy();
});
