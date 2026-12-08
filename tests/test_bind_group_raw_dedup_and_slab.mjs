// Unit tests for CreateBindGroup2 2-hit ghost admission, pre-alloc raw dedup cache,
// and pooled ReplayBgSlab for transient staged CreateBindGroup2 replay packets (#2419 / PR O3).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const rawDedupMod = require('../web/workers/bind_group_v2_raw_dedup.js');
const fastpathMod = require('../web/workers/bind_group_v2_fastpath.js');
const slabMod = require('../web/workers/replay_bg_slab.js');
const rs = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const { V2_OPCODES, TEXTURE_FORMAT_NAMES } = rs;

function fmtCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx <= 0) throw new Error(`unknown format ${name}`);
  return idx;
}

function packet(opcode, payloadBytes) {
  const payload = payloadBytes instanceof Uint8Array
    ? payloadBytes
    : new Uint8Array(payloadBytes.buffer, payloadBytes.byteOffset, payloadBytes.byteLength);
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function concat(...chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out;
}

function bufferPacket(id, usage, size) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, buf);
}

function texture2Packet(id, { width = 32, height = 32, mips = 4, usage = 0x04, format = fmtCode('rgba8unorm') } = {}) {
  const buf = new Uint8Array(40);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, 1, true);
  dv.setUint32(16, mips, true);
  dv.setUint32(20, 1, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, 1); // 2d
  dv.setUint8(29, format);
  return packet(V2_OPCODES.CREATE_TEXTURE2, buf);
}

function sampler2Packet(id) {
  const buf = new Uint8Array(24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint8(7, 1); dv.setUint8(8, 1); dv.setUint8(9, 1);
  dv.setUint16(12, 1, true);
  dv.setFloat32(20, 32, true);
  return packet(V2_OPCODES.CREATE_SAMPLER2, buf);
}

function bglPacket(id, entries) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.visibility ?? 0x7, true);
    dv.setUint8(o + 8, e.type);
    dv.setUint8(o + 9, e.subtype || 0);
    dv.setUint8(o + 10, e.dimension || 0);
    dv.setUint8(o + 11, e.flags || 0);
    dv.setBigUint64(o + 16, BigInt(e.minBindingSize || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function bg2Payload(id, layoutId, entries) {
  const buf = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.type, true);
    dv.setUint32(o + 8, e.id || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(o + 24, BigInt(e.size || 0), true);
    if (e.view) {
      dv.setUint8(o + 32, e.view.format || 0);
      dv.setUint8(o + 33, e.view.dimension || 0);
      dv.setUint8(o + 34, e.view.aspect || 0);
      dv.setUint16(o + 36, e.view.baseMip || 0, true);
      dv.setUint16(o + 38, e.view.mipCount || 0, true);
      dv.setUint32(o + 40, e.view.baseLayer || 0, true);
      dv.setUint32(o + 44, e.view.layerCount || 0, true);
    }
  });
  return buf;
}

function bg2Packet(id, layoutId, entries) {
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, bg2Payload(id, layoutId, entries));
}

function destroyPacket(id) {
  const buf = new Uint8Array(4);
  new DataView(buf.buffer).setUint32(0, id, true);
  return packet(OPCODES.DESTROY_RESOURCE, buf);
}

function makeMockGpu() {
  let nextHandle = 1;
  const stats = { createBindGroup: 0, createView: 0 };
  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) {
      const sz = desc.size || {};
      const tex = {
        kind: 'GPUTexture', handle: nextHandle++, desc,
        width: sz.width || 1, height: sz.height || 1, depthOrArrayLayers: sz.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1, sampleCount: desc.sampleCount || 1,
        format: desc.format, usage: desc.usage, dimension: desc.dimension || '2d',
        destroyed: false,
        createView(vd) {
          stats.createView += 1;
          return { kind: 'GPUTextureView', handle: nextHandle++, texture: tex, viewDesc: vd, destroyed: false };
        },
        destroy() { this.destroyed = true; },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroup() {
      stats.createBindGroup += 1;
      return { kind: 'GPUBindGroup', handle: nextHandle++, destroyed: false };
    },
    createCommandEncoder() {
      return { finish: () => ({}) };
    },
  };
  const ctx = { getCurrentTexture: () => ({ createView: () => ({}) }) };
  return { device, ctx, stats };
}

test('TwoHitGhostFilter: immediate 2nd-hit recognition, 2-way associativity, and zero-hash safety', () => {
  const gf = new rawDedupMod.TwoHitGhostFilter(64);
  assert.equal(gf.check(0), false, 'hash 0 must not falsely match zero-initialized slots');
  gf.record(0);
  assert.equal(gf.check(0), true);

  // Two distinct hashes mapping to the exact same set survive together in 2-way set.
  const h1 = 42;
  const h2 = 42 + 64 * 4096; // same (h ^ (h >>> 12)) & 63
  assert.equal(gf.check(h1), false);
  assert.equal(gf.check(h2), false);
  gf.record(h1);
  gf.record(h2);
  assert.equal(gf.check(h1), true);
  assert.equal(gf.check(h2), true);

  gf.clear();
  assert.equal(gf.check(h1), false);
  assert.equal(gf.check(h2), false);
});

test('BindGroupV2DedupCache: 2-hit ghost filter admits repeating bind group immediately on 2nd occurrence with 0% one-shot LRU pollution', () => {
  const cache = new fastpathMod.BindGroupV2DedupCache(256);
  const layout = { kind: 'GPUBindGroupLayout' };
  const dev = { kind: 'GPUDevice' };

  // Trigger low-reuse filter mode with 2048 unique one-shot bind groups.
  for (let i = 0; i < 2048; i += 1) {
    const v = { kind: 'GPUTextureView', i };
    cache.storeParallel(layout, [0], [v], 1, { kind: 'GPUBindGroup', i }, dev, 0, null);
  }
  assert.equal(cache.getStats().sampledAdmission, true);
  const evictionsBefore = cache.evictions;

  // 500 more one-shots: ZERO should pollute the LRU (all 500 skipped by 2-hit filter!).
  for (let i = 0; i < 500; i += 1) {
    const v = { kind: 'GPUTextureView', u: i };
    cache.storeParallel(layout, [0], [v], 1, { kind: 'GPUBindGroup', u: i }, dev, 0, null);
  }
  assert.equal(cache.evictions, evictionsBefore, 'one-shot misses must NOT evict LRU entries');

  // Repeating bind group: 1st miss enters ghost filter, 2nd miss admits IMMEDIATELY, 3rd hits!
  const hotView = { kind: 'GPUTextureView', hot: true };
  const hotBg = { kind: 'GPUBindGroup', hot: true };
  assert.equal(cache.lookupParallel(layout, [0], [hotView], 1, dev, 0, null), null);
  cache.storeParallel(layout, [0], [hotView], 1, hotBg, dev, 0, null); // 1st -> ghost
  assert.equal(cache.lookupParallel(layout, [0], [hotView], 1, dev, 0, null), null);
  cache.storeParallel(layout, [0], [hotView], 1, hotBg, dev, 0, null); // 2nd -> admitted immediately!
  assert.strictEqual(
    cache.lookupParallel(layout, [0], [hotView], 1, dev, 0, null),
    hotBg,
    'repeating bind group must hit immediately after 2nd occurrence'
  );
});

test('BindGroupV2RawDedupCache: pre-alloc raw dedup shares descriptorResources & GPUBindGroup and invalidates on destroy/recreate', () => {
  const gpu = makeMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableShaderFallback: false, enableAsyncPipelines: false, logger: null });
  const handler = rs.installRenderStatePackets(proc);

  const entries = [
    { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
    { binding: 1, type: 1, id: 20, view: { dimension: 2, baseMip: 1, mipCount: 2 } },
    { binding: 2, type: 2, id: 30 },
  ];
  proc.executeCommandBuffer(
    concat(
      bufferPacket(10, 0x0040 | 0x0008, 256),
      texture2Packet(20),
      sampler2Packet(30),
      bglPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      bg2Packet(50, 40, entries),
      bg2Packet(51, 40, entries),
      bg2Packet(52, 40, entries)
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.stats.createBindGroup, 1, 'only 1 GPUBindGroup created');
  assert.strictEqual(proc.bindGroups.get(50), proc.bindGroups.get(51));
  assert.strictEqual(proc.bindGroups.get(50), proc.bindGroups.get(52));
  assert.equal(handler._v2BindGroupDedupCache.hits, 2);
  assert.ok(handler._v2BindGroupDedupCache._rawIndex);
  assert.equal(handler._v2BindGroupDedupCache._rawIndex.hits, 2, '51 and 52 both hit raw pre-alloc dedup');

  // Shared immutable descriptorResources array & pre-built _livenessPlan (zero per-entry alloc on hit!).
  const desc50 = handler.bindGroupDescriptors.get(50);
  const desc51 = handler.bindGroupDescriptors.get(51);
  assert.strictEqual(desc50.resources, desc51.resources);
  assert.ok(desc51._livenessPlan && desc51._livenessPlan.resources === desc51.resources);

  // Destroy & recreate texture 20 at the SAME ID -> raw dedup MUST invalidate and build a fresh BG!
  proc.executeCommandBuffer(
    concat(
      destroyPacket(20),
      texture2Packet(20),
      bg2Packet(53, 40, entries)
    )
  );
  assert.equal(gpu.stats.createBindGroup, 2, 'recreated texture at same ID must miss raw dedup & rebuild');
  assert.notStrictEqual(proc.bindGroups.get(53), proc.bindGroups.get(50));

  // Subsequent identical packet (54) hits the new raw dedup entry!
  proc.executeCommandBuffer(bg2Packet(54, 40, entries));
  assert.equal(gpu.stats.createBindGroup, 2);
  assert.strictEqual(proc.bindGroups.get(54), proc.bindGroups.get(53));
  assert.equal(handler._v2BindGroupDedupCache._rawIndex.hits, 3);
});

test('ReplayBgSlab: O(1) reset on transient churn, in-place compaction on wrap, oversize fallback, and bit-exact replay parity', () => {
  const gpu = makeMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    replayBgSlabBytes: 4096, // small 4 KiB slab to exercise resets, compaction & oversize fallback!
    logger: null,
  });
  const slab = proc._replayBgSlab;
  assert.ok(slab instanceof slabMod.ReplayBgSlab);
  assert.equal(slab.capacity, 4096);

  const rec = (opcode, bytes) => proc._recordReplayPacket(opcode, new DataView(bytes.buffer), 0, bytes.byteLength);
  const makeBuf = (id) => {
    const b = new Uint8Array(16);
    const v = new DataView(b.buffer);
    v.setUint32(0, id, true); v.setUint32(4, 0x48, true); v.setBigUint64(8, 256n, true);
    return b;
  };
  const makeDestroy = (id) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, id, true);
    return b;
  };
  rec(OPCODES.CREATE_BUFFER, makeBuf(1));

  // 1. Same-frame transient churn: stage 20 bind groups, destroy all 20 -> liveCount hits 0 -> O(1) offset reset!
  for (let i = 0; i < 20; i += 1) {
    rec(OPCODES.CREATE_BIND_GROUP2, bg2Payload(1000 + i, 0, [{ binding: 0, type: 0, id: 1, offset: i * 16, size: 64 }]));
  }
  assert.equal(slab.liveCount, 20);
  assert.ok(slab.offset > 0);
  for (let i = 0; i < 20; i += 1) {
    rec(OPCODES.DESTROY_RESOURCE, makeDestroy(1000 + i));
  }
  assert.equal(slab.liveCount, 0);
  assert.equal(slab.offset, 0, 'slab must reset offset to 0 in O(1) when liveCount drops to 0');
  assert.ok(slab.resets >= 1);
  assert.equal(slab.standaloneFallbacks, 0);

  // 2. Compaction on wrap with surviving entries: 80 x 64B = 5120B > 4096B with 40 live (2560B)!
  const expectedPayloads = new Map();
  for (let i = 0; i < 80; i += 1) {
    const id = 2000 + i;
    const p = bg2Payload(id, 0, [{ binding: 0, type: 0, id: 1, offset: i * 32, size: 128 }]);
    rec(OPCODES.CREATE_BIND_GROUP2, p);
    expectedPayloads.set(id, p);
    if (i > 0 && (i % 2 === 1)) {
      const deadId = 2000 + i - 1;
      rec(OPCODES.DESTROY_RESOURCE, makeDestroy(deadId));
      expectedPayloads.delete(deadId);
    }
  }
  assert.ok(slab.compactions >= 1, `expected in-place compaction on wrap (compactions=${slab.compactions})`);

  // 3. Oversize payload (> maxEntryBytes = 1024 on 4 KiB slab) falls back cleanly to standalone Uint8Array.
  const hugeEntries = Array.from({ length: 24 }, (_, b) => ({ binding: b, type: 0, id: 1, offset: b * 16, size: 64 }));
  const hugePayload = bg2Payload(9999, 0, hugeEntries); // 16 + 24*48 = 1168 > 1024
  rec(OPCODES.CREATE_BIND_GROUP2, hugePayload);
  expectedPayloads.set(9999, hugePayload);
  assert.equal(slab.standaloneFallbacks, 1);

  // 4. getStaged returns bit-exact payload, and full materialize() into _replayLog is bit-exact!
  const staged9999 = proc._deviceRecovery.getReplayBindGroupEntry(proc, 9999);
  assert.deepEqual(staged9999.payload, hugePayload);

  const ordered = proc._collectOrderedReplayEntries();
  assert.equal(slab.liveCount, 0, 'materialize must free every slab entry');
  assert.equal(slab.offset, 0, 'slab offset resets to 0 after full materialization');
  const replayedById = new Map(ordered.filter((e) => e.kind === 'bindGroup').map((e) => [e.id, e.payload]));
  assert.equal(replayedById.size, expectedPayloads.size);
  for (const [id, expected] of expectedPayloads) {
    assert.deepEqual(replayedById.get(id), expected, `bit-exact payload mismatch for bindGroup ${id}`);
  }
});

test('bind_group_v2_raw_dedup.js and replay_bg_slab.js load twice cleanly in classic Web Worker VM with zero lexical leaks', () => {
  for (const [file, globalKey] of [
    ['./bind_group_v2_raw_dedup.js', 'PlayGta6BindGroupV2RawDedup'],
    ['./replay_bg_slab.js', 'PlayGta6ReplayBgSlab'],
  ]) {
    const vmCtx = vm.createContext({ console });
    vmCtx.self = vmCtx;
    const fullPath = path.resolve(WORKERS_DIR, file);
    const source = readFileSync(fullPath, 'utf8');
    assert.doesNotThrow(() => {
      vm.runInContext(source, vmCtx, { filename: fullPath });
      vm.runInContext(source, vmCtx, { filename: fullPath });
    });
    assert.ok(vmCtx[globalKey], `${globalKey} exported in classic Web Worker VM`);
  }
});
