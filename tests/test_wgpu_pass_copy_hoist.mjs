'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const hoistMod = require('../web/workers/wgpu_pass_copy_hoist.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, TEXTURE_FORMAT_NAMES } = require('../web/workers/render_state_packets.js');

const { hoistCopyBuffersAndCoalescePasses, canCoalesceRenderPasses, intervalsOverlap } = hoistMod;

const FMT = {
  RGBA8_UNORM: TEXTURE_FORMAT_NAMES.indexOf('rgba8unorm'),
  BGRA8_UNORM: TEXTURE_FORMAT_NAMES.indexOf('bgra8unorm'),
  DEPTH32_FLOAT: TEXTURE_FORMAT_NAMES.indexOf('depth32float'),
};
const TEX_USAGE = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100 };

function makeBeginPass({ colors = [{ textureId: 10, loadOp: 'load', storeOp: 'store', view: {} }], depthStencil = null, extra = null } = {}) {
  const cmd = {
    type: 'renderState',
    kind: 'beginRenderPass',
    _rsPassOp: 'beginRenderPass',
    _decoded: { colors, depthStencil },
    run() {},
  };
  cmd._wgpuMeta = cmd;
  if (extra) Object.assign(cmd, extra);
  return cmd;
}

function makeEndPass() {
  const cmd = { type: 'renderState', _rsPassOp: 'endRenderPass', _wgpuMeta: { kind: 'endRenderPass' }, run() {} };
  return cmd;
}

function makeSetBg2(groupIndex, bindGroupId, bindGroupDesc = null, offsets = null) {
  const cmd = {
    type: 'renderState',
    kind: 'setBindGroup2',
    groupIndex,
    bindGroupId,
    bindGroupDesc,
    offsets,
    _rsSetBindGroup: null,
    run() {},
  };
  cmd._rsSetBindGroup = cmd;
  cmd._wgpuMeta = cmd;
  return cmd;
}

function makeCopy(dstId, srcId, dstOff, srcOff, size) {
  return { type: 'copyBuffer', bufferId: dstId, srcBufferId: srcId, offset: dstOff, srcOffset: srcOff, size };
}

function makeMockProc(bgDescs = {}) {
  return {
    bindGroupDescriptors: new Map(Object.entries(bgDescs).map(([k, v]) => [Number(k), v])),
    buffers: new Map(),
    textures: new Map(),
  };
}

function concat(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) { out.set(a, off); off += a.byteLength; }
  return out;
}
function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}
function u32Packet(opcode, values) {
  const buf = new Uint8Array(values.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < values.length; i += 1) dv.setUint32(i * 4, values[i] >>> 0, true);
  return packet(opcode, buf);
}
function createBufferPacket(id, usage, byteSize) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, usage, true); dv.setUint32(8, byteSize, true);
  return packet(OPCODES.CREATE_BUFFER, p);
}
function createTexture2Packet(id, { width = 64, height = 64, formatCode = FMT.RGBA8_UNORM, usage = TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST | TEX_USAGE.TEXTURE_BINDING } = {}) {
  const p = new Uint8Array(40);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, width, true); dv.setUint32(8, height, true); dv.setUint32(12, 1, true);
  dv.setUint32(16, 1, true); dv.setUint32(20, 1, true); dv.setUint32(24, usage, true);
  dv.setUint8(28, 1); dv.setUint8(29, formatCode);
  return packet(V2_OPCODES.CREATE_TEXTURE2, p);
}
function createShaderPacket(id, stage, wgsl) {
  const bytes = new TextEncoder().encode(wgsl);
  const p = new Uint8Array(16 + bytes.byteLength);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, stage, true); dv.setUint32(8, bytes.byteLength, true);
  p.set(bytes, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, p);
}
function createBindGroupLayoutPacket(id, entries) {
  const p = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = 24 + i * 24;
    dv.setUint32(b, e.binding, true); dv.setUint32(b + 4, e.visibility ?? 3, true);
    dv.setUint8(b + 8, e.type); dv.setUint8(b + 9, e.subtype || 0); dv.setUint8(b + 10, e.dimension || 0);
    dv.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
    dv.setUint32(b + 12, e.storageFormat || 0, true);
    dv.setBigUint64(b + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}
function createPipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(24 + bglIds.length * 4);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) dv.setUint32(24 + i * 4, bglIds[i], true);
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}
function createBindGroup2Packet(id, layoutId, entries) {
  const p = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, layoutId, true); dv.setUint32(8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = 16 + i * 48;
    dv.setUint32(b, e.binding, true); dv.setUint32(b + 4, e.type, true); dv.setUint32(b + 8, e.id, true);
    dv.setBigUint64(b + 16, BigInt(e.offset || 0), true); dv.setBigUint64(b + 24, BigInt(e.size || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, p);
}
function createRenderPipeline2Packet({ id, vsId, fsId = 0, layoutId = 0, targets = [{ format: FMT.RGBA8_UNORM }], depthFormat = 0 }) {
  const p = new Uint8Array(16 + 376);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, vsId, true); dv.setUint32(8, fsId, true); dv.setUint32(12, layoutId, true);
  const k = 16;
  dv.setUint32(k + 20, targets.length, true);
  for (let i = 0; i < targets.length; i += 1) {
    const tb = k + 24 + i * 12;
    dv.setUint8(tb, targets[i].format); dv.setUint8(tb + 1, 0); dv.setUint8(tb + 2, 0xf);
  }
  dv.setUint8(k + 120, depthFormat); dv.setUint8(k + 122, 2); dv.setUint8(k + 152, 3);
  dv.setUint32(k + 160, 1, true); dv.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}
function beginRenderPassPacket({ colors = [], depthStencil = null }) {
  const p = new Uint8Array(368);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i], o = 8 + i * 40;
    dv.setUint32(o, c.textureId, true);
    dv.setUint8(o + 4, c.loadOp !== undefined ? c.loadOp : 1);
    dv.setUint8(o + 5, c.storeOp !== undefined ? c.storeOp : 1);
    const cv = c.clearValue || [0, 0, 0, 1];
    dv.setFloat32(o + 24, cv[0], true); dv.setFloat32(o + 28, cv[1], true);
    dv.setFloat32(o + 32, cv[2], true); dv.setFloat32(o + 36, cv[3], true);
  }
  if (depthStencil) {
    const d = 328;
    dv.setUint32(d, depthStencil.textureId, true);
    dv.setUint8(d + 4, depthStencil.depthLoadOp ?? 1); dv.setUint8(d + 5, depthStencil.depthStoreOp ?? 1);
    dv.setUint8(d + 6, depthStencil.stencilLoadOp ?? 0); dv.setUint8(d + 7, depthStencil.stencilStoreOp ?? 0);
    dv.setFloat32(d + 24, depthStencil.depthClearValue ?? 1.0, true);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, p);
}
function setBindGroup2Packet(groupIndex, bindGroupId) {
  return u32Packet(V2_OPCODES.SET_BIND_GROUP2, [groupIndex, bindGroupId, 0, 0]);
}
function copyBufferPacket(dstId, srcId, dstOff, srcOff, size) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, dstId, true); dv.setUint32(4, srcId, true);
  dv.setUint32(8, dstOff, true); dv.setUint32(16, srcOff, true); dv.setUint32(24, size, true);
  return packet(57, p);
}

test('intervalsOverlap handles half-open adjacent, overlapping, and infinite ranges accurately', () => {
  assert.equal(intervalsOverlap(0, 256, 256, 512), false);
  assert.equal(intervalsOverlap(256, 512, 0, 256), false);
  assert.equal(intervalsOverlap(0, 256, 128, 384), true);
  assert.equal(intervalsOverlap(0, 256, 255, 256), true);
  assert.equal(intervalsOverlap(0, Infinity, 1024, 1280), true);
  assert.equal(intervalsOverlap(512, Infinity, 0, 512), false);
  assert.equal(intervalsOverlap(512, Infinity, 256, 513), true);
});

test('bare EndRenderPass -> BeginRenderPass(same targets, load) coalesces into 1 pass', () => {
  const proc = makeMockProc();
  const p1 = makeBeginPass({ colors: [{ textureId: 10, loadOp: 'clear', storeOp: 'store', view: {} }] });
  const p2 = makeBeginPass({ colors: [{ textureId: 10, loadOp: 'load', storeOp: 'store', view: {} }] });
  const d1 = { type: 'draw', vertexCount: 3 };
  const d2 = { type: 'draw', vertexCount: 6 };
  const end2 = makeEndPass();
  const cmds = [p1, { type: 'setPipeline', pipelineId: 1 }, d1, makeEndPass(), p2, { type: 'setPipeline', pipelineId: 2 }, d2, end2];

  const merged = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(merged, 1);
  assert.equal(proc._sameTargetPassesCoalesced, 1);
  assert.equal(proc._passCopyHoists, 0);
  assert.equal(cmds[0], p1);
  assert.equal(cmds[cmds.length - 1], end2);
  assert.deepEqual(cmds.map((c) => c.kind || c._rsPassOp || c.type), [
    'beginRenderPass', 'setPipeline', 'draw', 'setPipeline', 'draw', 'endRenderPass',
  ]);
});

test('disjoint copyBuffer on shared ro_pack slab hoists before BeginPass1 and coalesces passes', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2 });
  const p1 = makeBeginPass();
  const p2 = makeBeginPass();
  const copy = makeCopy(100, 99, 256, 0, 256); // dst=slab[256..512), disjoint from Pass 1's [0..256)!
  const cmds = [
    p1, makeSetBg2(3, 1, bg1), { type: 'draw' }, makeEndPass(),
    copy,
    p2, makeSetBg2(3, 2, bg2), { type: 'draw' }, makeEndPass(),
  ];

  const merged = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(merged, 1);
  assert.equal(proc._passCopyHoists, 1);
  assert.equal(proc._sameTargetPassesCoalesced, 1);
  assert.strictEqual(cmds[0], copy, 'copyBuffer hoisted before BeginPass1');
  assert.strictEqual(cmds[1], p1);
  assert.equal(cmds.filter((c) => c._rsPassOp === 'beginRenderPass').length, 1);
  assert.equal(cmds.filter((c) => c._rsPassOp === 'endRenderPass').length, 1);
});

test('chained 3-pass split collapses into 1 pass with hoisted copies in exact original order', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const bg3 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 512, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2, 3: bg3 });
  const p1 = makeBeginPass({ colors: [{ textureId: 10, loadOp: 'clear', storeOp: 'store', view: {} }] });
  const p2 = makeBeginPass();
  const p3 = makeBeginPass();
  const c1a = makeCopy(100, 90, 256, 0, 128);
  const c1b = makeCopy(100, 91, 384, 0, 128);
  const c2 = makeCopy(100, 92, 512, 0, 256);
  const cmds = [
    p1, makeSetBg2(3, 1, bg1), { type: 'draw', vertexCount: 3 }, makeEndPass(),
    c1a, c1b,
    p2, makeSetBg2(3, 2, bg2), { type: 'draw', vertexCount: 6 }, makeEndPass(),
    c2,
    p3, makeSetBg2(3, 3, bg3), { type: 'draw', vertexCount: 9 }, makeEndPass(),
  ];

  const merged = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(merged, 2);
  assert.equal(proc._passCopyHoists, 3);
  assert.equal(proc._sameTargetPassesCoalesced, 2);
  assert.strictEqual(cmds[0], c1a);
  assert.strictEqual(cmds[1], c1b);
  assert.strictEqual(cmds[2], c2);
  assert.strictEqual(cmds[3], p1);
  assert.equal(cmds.filter((c) => c._rsPassOp === 'beginRenderPass').length, 1);
  assert.deepEqual(cmds.filter((c) => c.type === 'draw').map((d) => d.vertexCount), [3, 6, 9]);
});

test('chained split partially merges when copy2 overlaps Pass 2 read range', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2 });
  const c1 = makeCopy(100, 90, 256, 0, 256); // disjoint from Pass 1
  const c2 = makeCopy(100, 91, 256, 0, 256); // OVERLAPS Pass 2's [256..512)!
  const cmds = [
    makeBeginPass(), makeSetBg2(3, 1, bg1), { type: 'draw' }, makeEndPass(),
    c1,
    makeBeginPass(), makeSetBg2(3, 2, bg2), { type: 'draw' }, makeEndPass(),
    c2,
    makeBeginPass(), makeSetBg2(3, 2, bg2), { type: 'draw' }, makeEndPass(),
  ];

  const merged = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(merged, 1, 'Pass 1+2 merge while Pass 3 stays split after conflicting c2');
  assert.equal(proc._passCopyHoists, 1);
  assert.strictEqual(cmds[0], c1);
  assert.equal(cmds.filter((c) => c._rsPassOp === 'beginRenderPass').length, 2);
  const c2Idx = cmds.indexOf(c2);
  assert.ok(c2Idx > 0 && cmds[c2Idx - 1]._rsPassOp === 'endRenderPass' && cmds[c2Idx + 1]._rsPassOp === 'beginRenderPass');
});

test('WAR hazard bailouts: overlapping bind group range, vertex buffer, index buffer, indirect draw buffer, and dynamic offset', () => {
  // 1. Overlapping bind-group read-only-storage range: Pass 1 reads [100, 0..256), copy writes [100, 128..384)
  {
    const bg = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
    const proc = makeMockProc({ 1: bg });
    const cmds = [
      makeBeginPass(), makeSetBg2(3, 1, bg), { type: 'draw' }, makeEndPass(),
      makeCopy(100, 99, 128, 0, 256),
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
  // 2. Vertex buffer overlap (with unknown/undefined size -> whole buffer read)
  {
    const proc = makeMockProc();
    const cmds = [
      makeBeginPass(), { type: 'setVertexBuffer', slot: 0, bufferId: 50, offset: 0, size: undefined }, { type: 'draw' }, makeEndPass(),
      makeCopy(50, 99, 1024, 0, 64),
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
  // 3. Index buffer overlap
  {
    const proc = makeMockProc();
    const cmds = [
      makeBeginPass(), { type: 'setIndexBuffer', bufferId: 51, offset: 0, size: 128 }, { type: 'drawIndexed' }, makeEndPass(),
      makeCopy(51, 99, 64, 0, 64),
      makeBeginPass(), { type: 'drawIndexed' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
  // 4. Indirect draw buffer overlap (drawIndirect reads [offset, offset+16)) vs disjoint (hoists!)
  {
    const proc = makeMockProc();
    const cmdsOverlap = [
      makeBeginPass(), { type: 'drawIndirect', bufferId: 60, offset: 32 }, makeEndPass(),
      makeCopy(60, 99, 40, 0, 16), // overlaps [32..48)
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsOverlap), 0);

    const cmdsDisjoint = [
      makeBeginPass(), { type: 'drawIndexedIndirect', bufferId: 60, offset: 32 }, makeEndPass(),
      makeCopy(60, 99, 64, 0, 20), // disjoint from [32..52)
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsDisjoint), 1);
  }
  // 5. Dynamic offset overlap vs disjoint
  {
    const bgDyn = {
      resources: [{ bufferId: 70, type: 'uniform', offset: 0, size: 256, hasDynamicOffset: true, dynamicOffsetIndex: 0 }],
    };
    const proc = makeMockProc({ 1: bgDyn });
    const cmdsOverlap = [
      makeBeginPass(), makeSetBg2(0, 1, bgDyn, [512]), { type: 'draw' }, makeEndPass(),
      makeCopy(70, 99, 512, 0, 128), // overlaps [512..768)
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsOverlap), 0);

    const cmdsDisjoint = [
      makeBeginPass(), makeSetBg2(0, 1, bgDyn, [512]), { type: 'draw' }, makeEndPass(),
      makeCopy(70, 99, 768, 0, 256), // disjoint from [512..768)
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsDisjoint), 1);
  }
});

test('RAW and WAW hazard bailouts when Pass 1 binds writable storage buffer', () => {
  const bgWriteSrc = { resources: [{ bufferId: 200, type: 'storage', offset: 0, size: 1024 }] };
  const proc = makeMockProc({ 1: bgWriteSrc });

  // RAW: Pass 1 writes buf 200 as writable 'storage', copy reads src=200
  const cmdsRaw = [
    makeBeginPass(), makeSetBg2(0, 1, bgWriteSrc), { type: 'draw' }, makeEndPass(),
    makeCopy(201, 200, 0, 0, 64),
    makeBeginPass(), { type: 'draw' }, makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsRaw), 0);

  // WAW: Pass 1 writes buf 200 as writable 'storage', copy writes dst=200
  const cmdsWaw = [
    makeBeginPass(), makeSetBg2(0, 1, bgWriteSrc), { type: 'draw' }, makeEndPass(),
    makeCopy(200, 202, 0, 0, 64),
    makeBeginPass(), { type: 'draw' }, makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsWaw), 0);
});

test('render-pass descriptor mismatches, loadOp:clear, discard, special flags, and intervening commands bail out', () => {
  const baseColor = { textureId: 10, loadOp: 'load', storeOp: 'store', view: { baseMipLevel: 0, baseArrayLayer: 0 } };
  const baseDs = { textureId: 20, depthLoadOp: 1, depthStoreOp: 1, stencilLoadOp: 0, stencilStoreOp: 0, depthReadOnly: false, stencilReadOnly: false, view: {} };

  // P2 has loadOp: 'clear'
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor] }), makeBeginPass({ colors: [{ ...baseColor, loadOp: 'clear' }] })), false);
  // P2 depthLoadOp: 'clear' (2)
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], depthStencil: baseDs }), makeBeginPass({ colors: [baseColor], depthStencil: { ...baseDs, depthLoadOp: 2 } })), false);
  // P1 storeOp: 'discard'
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [{ ...baseColor, storeOp: 'discard' }] }), makeBeginPass({ colors: [baseColor] })), false);
  // Different color textureId
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor] }), makeBeginPass({ colors: [{ ...baseColor, textureId: 11 }] })), false);
  // Different mipLevel / arrayLayer
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor] }), makeBeginPass({ colors: [{ ...baseColor, view: { baseMipLevel: 1, baseArrayLayer: 0 } }] })), false);
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor] }), makeBeginPass({ colors: [{ ...baseColor, view: { baseMipLevel: 0, baseArrayLayer: 2 } }] })), false);
  // Different depth attachment / depthReadOnly
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], depthStencil: baseDs }), makeBeginPass({ colors: [baseColor], depthStencil: { ...baseDs, textureId: 21 } })), false);
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], depthStencil: baseDs }), makeBeginPass({ colors: [baseColor], depthStencil: { ...baseDs, depthReadOnly: true } })), false);
  // Resolve target, timestampWrites, occlusionQuerySet, proxy flag
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [{ ...baseColor, resolveTextureId: 99 }] }), makeBeginPass({ colors: [{ ...baseColor, resolveTextureId: 99 }] })), false);
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], extra: { timestampWrites: {} } }), makeBeginPass({ colors: [baseColor] })), false);
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], extra: { occlusionQuerySet: {} } }), makeBeginPass({ colors: [baseColor] })), false);
  assert.equal(canCoalesceRenderPasses(makeBeginPass({ colors: [baseColor], extra: { _hasProxies: true } }), makeBeginPass({ colors: [baseColor] })), false);

  // Intervening non-copyBuffer commands (copyTexture, compute dispatch, readback)
  const proc = makeMockProc();
  for (const blocker of [
    { type: 'copyTexture', copyParams: { srcId: 1, dstId: 2 } },
    { type: 'setComputePipeline', pipelineId: 1 },
    { type: 'readback', run() {} },
    { type: 'clearTexture', textureId: 10 },
  ]) {
    const cmds = [
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
      makeCopy(100, 99, 256, 0, 64),
      blocker,
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
});

test('unknown bind group descriptor and cross-pass usage-scope conflicts bail out conservatively', () => {
  // Unknown bind group descriptor in Pass 1 -> bail!
  {
    const proc = makeMockProc();
    const cmds = [
      makeBeginPass(), makeSetBg2(0, 999, null), { type: 'draw' }, makeEndPass(),
      makeCopy(100, 99, 256, 0, 64),
      makeBeginPass(), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
  // Cross-pass UAV -> read-only-storage conflict (WebGPU render pass usage-scope error if merged!)
  {
    const bgWrite = { resources: [{ bufferId: 300, type: 'storage', offset: 0, size: 256 }] };
    const bgRead = { resources: [{ bufferId: 300, type: 'read-only-storage', offset: 0, size: 256 }] };
    const proc = makeMockProc({ 1: bgWrite, 2: bgRead });
    const cmds = [
      makeBeginPass(), makeSetBg2(0, 1, bgWrite), { type: 'draw' }, makeEndPass(),
      makeBeginPass(), makeSetBg2(0, 2, bgRead), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
  // Attachment feedback: Pass 2 samples Pass 1 color target -> bail (let lazy pre-open alias resolve cleanly)
  {
    const bgSampleRt = { resources: [{ planeTextureId: 10, type: 'texture', isSampledTexture: true }] };
    const proc = makeMockProc({ 2: bgSampleRt });
    const cmds = [
      makeBeginPass({ colors: [{ textureId: 10, loadOp: 'clear', storeOp: 'store', view: {} }] }),
      { type: 'draw' }, makeEndPass(),
      makeBeginPass({ colors: [{ textureId: 10, loadOp: 'load', storeOp: 'store', view: {} }] }),
      makeSetBg2(0, 2, bgSampleRt), { type: 'draw' }, makeEndPass(),
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
});

test('fast-skip (<3 cmds), opt-out switch (_disablePassCopyHoist), scratch reuse, and importScripts VM double-load', () => {
  const proc = makeMockProc();
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [makeBeginPass(), makeEndPass()]), 0);

  proc._disablePassCopyHoist = true;
  const disabledCmds = [makeBeginPass(), { type: 'draw' }, makeEndPass(), makeBeginPass(), { type: 'draw' }, makeEndPass()];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, disabledCmds), 0);
  assert.equal(disabledCmds.length, 6);

  // Scratch reuse across calls
  proc._disablePassCopyHoist = false;
  const runOnce = () => {
    const cmds = [makeBeginPass(), { type: 'draw' }, makeEndPass(), makeBeginPass(), { type: 'draw' }, makeEndPass()];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 1);
  };
  runOnce();
  const scratchRef = proc._passCopyHoistScratch;
  for (let i = 0; i < 5; i += 1) {
    runOnce();
    assert.strictEqual(proc._passCopyHoistScratch, scratchRef);
    assert.equal(scratchRef.out.length, 0);
    assert.equal(scratchRef.hoistedCopies.length, 0);
    assert.equal(scratchRef.passBody.length, 0);
  }

  // Classic Web Worker importScripts compatibility & idempotent double-load
  const srcPath = path.resolve(process.cwd(), 'web/workers/wgpu_pass_copy_hoist.js');
  const src = fs.readFileSync(srcPath, 'utf8');
  assert.ok(!/^\s*(?:import|export)\s+/m.test(src), 'must not use ES module syntax');
  const sandbox = { console, Set, Map, Object, Array, Number, Boolean, Math };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const before = new Set(Object.keys(sandbox));
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_pass_copy_hoist.js' });
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_pass_copy_hoist.js' });
  assert.deepEqual(Object.keys(sandbox).filter((k) => !before.has(k)), ['PlayGta6WgpuPassCopyHoist']);
  assert.equal(typeof sandbox.PlayGta6WgpuPassCopyHoist.hoistCopyBuffersAndCoalescePasses, 'function');
});

test('end-to-end WgpuCommandProcessor integration: 3-pass ro_pack slab splits collapse to 1 GPU render pass with copies hoisted before pass', () => {
  let nextHandle = 1;
  const events = [];
  const renderPasses = [];
  const validationErrors = [];
  const makeTex = (desc, isSwap = false) => {
    const tex = {
      handle: nextHandle++, width: desc.size?.width ?? 64, height: desc.size?.height ?? 64,
      depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, dimension: '2d',
      format: desc.format || 'rgba8unorm', usage: desc.usage ?? 0x1f, destroyed: false, isSwapchain: isSwap,
      createView(vDesc) { return { handle: nextHandle++, texture: tex, format: (vDesc && vDesc.format) || tex.format, viewDesc: vDesc || {}, isSwapchain: isSwap }; },
      destroy() { tex.destroyed = true; },
    };
    return tex;
  };
  const swapTex = makeTex({ size: { width: 64, height: 64 }, format: 'bgra8unorm', usage: 0x11 }, true);
  const swapView = swapTex.createView();
  swapTex.createView = () => swapView;
  const device = {
    limits: { maxBindGroups: 4, maxVertexBuffers: 8, maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32, maxTextureDimension2D: 8192 },
    features: new Set(),
    createBuffer(desc) { return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } }; },
    createTexture(desc) { return makeTex(desc); },
    createSampler(desc) { return { handle: nextHandle++, desc }; },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { handle: nextHandle++, desc, entries: desc.entries }; },
    createRenderPipeline(desc) {
      const p = { handle: nextHandle++, desc, destroyed: false, getBindGroupLayout(g) { return { handle: nextHandle++, auto: true, pipe: p, group: g }; } };
      return p;
    },
    createComputePipeline(desc) { return { handle: nextHandle++, desc, destroyed: false }; },
    createCommandEncoder() {
      let openPass = false;
      return {
        beginRenderPass(desc) {
          if (openPass) validationErrors.push('nested beginRenderPass');
          openPass = true;
          const rec = { descriptor: desc, draws: [] };
          renderPasses.push(rec);
          events.push({ op: 'beginRenderPass', loadOp: desc.colorAttachments[0].loadOp });
          return {
            setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setViewport() {}, setScissorRect() {},
            setBlendConstant() {}, setStencilReference() {}, setBindGroup() {},
            draw(vc) { rec.draws.push(vc); events.push({ op: 'draw', vc }); },
            drawIndexed(ic) { rec.draws.push(ic); events.push({ op: 'drawIndexed', ic }); },
            end() { openPass = false; events.push({ op: 'endRenderPass' }); },
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          if (openPass) validationErrors.push('copyBufferToBuffer inside open pass');
          events.push({ op: 'copyBufferToBuffer', srcOff, dstOff, size });
        },
        finish() { if (openPass) validationErrors.push('finish with open pass'); return { handle: nextHandle++ }; },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone() { return Promise.resolve(); } },
  };
  const ctx = { canvas: { width: 64, height: 64 }, configure() {}, getCurrentTexture: () => swapTex };
  const proc = new WgpuCommandProcessor(device, ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  const vs = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fs = '@group(0) @binding(0) var<storage, read> ro_pack: array<u32>; @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(f32(ro_pack[0]), 0.0, 0.0, 1.0); }';

  proc.executeCommandBuffer(concat(
    createBufferPacket(100, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 4096), // shared ro_pack slab
    createBufferPacket(101, BUF_USAGE.COPY_SRC | BUF_USAGE.UNIFORM, 4096), // staging / params ring
    createTexture2Packet(10),
    createShaderPacket(1, 0, vs),
    createShaderPacket(2, 1, fs),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: 2, type: 0, subtype: 2 }]), // read-only-storage
    createPipelineLayoutPacket(30, [20]),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30 }),
    createBindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 100, offset: 0, size: 256 }]),
    createBindGroup2Packet(51, 20, [{ binding: 0, type: 0, id: 100, offset: 256, size: 256 }]),
    createBindGroup2Packet(52, 20, [{ binding: 0, type: 0, id: 100, offset: 512, size: 256 }])
  ));

  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    // Pass 1 (clear, draws with ro_pack slice [0..256))
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0, 0, 0, 1] }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    // prepare_ro_pack copy for Pass 2 -> disjoint slice [256..512)
    copyBufferPacket(100, 101, 256, 0, 256),
    // Pass 2 (load, same RT 10)
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 51),
    u32Packet(OPCODES.DRAW, [6, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    // prepare_ro_pack copy for Pass 3 -> disjoint slice [512..768)
    copyBufferPacket(100, 101, 512, 256, 256),
    // Pass 3 (load, same RT 10)
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 52),
    u32Packet(OPCODES.DRAW, [9, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(validationErrors, []);
  assert.equal(renderPasses.length, 1, '3 same-target passes split by disjoint ro_pack copies must collapse into 1 render pass');
  assert.deepEqual(renderPasses[0].draws, [3, 6, 9]);
  assert.deepEqual(events, [
    { op: 'copyBufferToBuffer', srcOff: 0, dstOff: 256, size: 256 },
    { op: 'copyBufferToBuffer', srcOff: 256, dstOff: 512, size: 256 },
    { op: 'beginRenderPass', loadOp: 'clear' },
    { op: 'draw', vc: 3 },
    { op: 'draw', vc: 6 },
    { op: 'draw', vc: 9 },
    { op: 'endRenderPass' },
  ]);
  assert.equal(proc._passCopyHoists, 2);
  assert.equal(proc._sameTargetPassesCoalesced, 2);

  handler.destroy();
  proc.destroy();
});

test('#3379 dynamic render-state leak guard: refuses coalescing if Pass 1 mutates scissor/viewport/blend/stencil that Pass 2 omits before drawing', () => {
  const proc = makeMockProc();
  // Pass 1 sets a sub-rect scissor; Pass 2 draws without resetting scissor -> MUST NOT coalesce
  const cmdsScissorLeak = [
    makeBeginPass(), { type: 'setScissorRect', x: 0, y: 0, width: 100, height: 40 }, { type: 'draw' }, makeEndPass(),
    makeBeginPass(), { type: 'draw' }, makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsScissorLeak), 0);

  // Same via renderState dynamic command shape (scissor x/y/width/height without minDepth)
  const cmdsRsScissorLeak = [
    makeBeginPass(), { type: 'renderState', x: 10, y: 10, width: 200, height: 50 }, { type: 'draw' }, makeEndPass(),
    makeBeginPass(), { type: 'draw' }, makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsRsScissorLeak), 0);

  // Pass 1 sets viewport + scissor, Pass 2 explicitly resets BOTH before its first draw -> coalesces safely!
  const cmdsResetBoth = [
    makeBeginPass(),
    { type: 'setViewport', x: 0, y: 0, width: 640, height: 360, minDepth: 0, maxDepth: 1 },
    { type: 'setScissorRect', x: 0, y: 0, width: 100, height: 40 },
    { type: 'draw' },
    makeEndPass(),
    makeBeginPass(),
    { type: 'setViewport', x: 0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 },
    { type: 'setScissorRect', x: 0, y: 0, width: 1280, height: 720 },
    { type: 'draw' },
    makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsResetBoth), 1);

  // Pass 1 sets stencilRef; Pass 2 only sets scissor -> stencilRef would still leak -> MUST NOT coalesce
  const cmdsPartialReset = [
    makeBeginPass(), { type: 'setStencilReference', reference: 7 }, { type: 'draw' }, makeEndPass(),
    makeBeginPass(), { type: 'setScissorRect', x: 0, y: 0, width: 1280, height: 720 }, { type: 'draw' }, makeEndPass(),
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsPartialReset), 0);
});
