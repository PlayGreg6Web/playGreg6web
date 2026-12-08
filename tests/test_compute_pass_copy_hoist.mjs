'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { hoistCopyBuffersAndCoalescePasses } = require('../web/workers/wgpu_pass_copy_hoist.js');
const { shouldSkipComputePassReopen } = require('../web/workers/wgpu_pass_buffer_copy_ops.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100 };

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

function makeBeginPass(textureId = 10) {
  const cmd = {
    type: 'renderState',
    kind: 'beginRenderPass',
    _rsPassOp: 'beginRenderPass',
    _decoded: { colors: [{ textureId, loadOp: 'load', storeOp: 'store', view: {} }], depthStencil: null },
    run() {},
  };
  cmd._wgpuMeta = cmd;
  return cmd;
}

function makeEndPass() {
  return { type: 'renderState', _rsPassOp: 'endRenderPass', _wgpuMeta: { kind: 'endRenderPass' }, run() {} };
}

function makeCopy(dstId, srcId, dstOff, srcOff, size) {
  return { type: 'copyBuffer', bufferId: dstId, srcBufferId: srcId, offset: dstOff, srcOffset: srcOff, size };
}

function makeMockProc(bgDescs = {}, presentState = null) {
  return {
    bindGroupDescriptors: new Map(Object.entries(bgDescs).map(([k, v]) => [Number(k), v])),
    buffers: new Map(),
    textures: new Map(),
    _presentState: presentState,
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
    dv.setUint32(b, e.binding, true); dv.setUint32(b + 4, e.visibility ?? 4, true);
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
function createComputePipeline2Packet(id, csId, layoutId) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, csId, true); dv.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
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

test('Dispatch1 -> disjoint ro_pack copyBuffer -> Dispatch2 hoists copy before compute segment start', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2 });
  const pipe = { type: 'setComputePipeline', pipelineId: 10 };
  const sbg1 = makeSetBg2(3, 1, bg1);
  const d1 = { type: 'dispatchCompute', workgroupX: 4, workgroupY: 1, workgroupZ: 1 };
  const copy = makeCopy(100, 99, 256, 0, 256);
  const sbg2 = makeSetBg2(3, 2, bg2);
  const d2 = { type: 'dispatchCompute', workgroupX: 8, workgroupY: 1, workgroupZ: 1 };
  const cmds = [pipe, sbg1, d1, copy, sbg2, d2];

  const hoisted = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(hoisted, 1);
  assert.equal(proc._computeCopyHoists, 1);
  assert.deepEqual(cmds, [copy, pipe, sbg1, d1, sbg2, d2]);
});

test('chained 3-dispatch split collapses into 1 compute segment with hoisted copies in exact original order', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const bg3 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 512, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2, 3: bg3 });
  const pipe = { type: 'setComputePipeline', pipelineId: 10 };
  const c1a = makeCopy(100, 90, 256, 0, 128);
  const c1b = makeCopy(100, 91, 384, 0, 128);
  const c2 = makeCopy(100, 92, 512, 0, 256);
  const d1 = { type: 'dispatchCompute', workgroupX: 1 };
  const d2 = { type: 'dispatchCompute', workgroupX: 2 };
  const d3 = { type: 'dispatchCompute', workgroupX: 3 };
  const cmds = [
    pipe, makeSetBg2(3, 1, bg1), d1,
    c1a, c1b,
    makeSetBg2(3, 2, bg2), d2,
    c2,
    makeSetBg2(3, 3, bg3), d3,
  ];

  const hoisted = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(hoisted, 2);
  assert.equal(proc._computeCopyHoists, 3);
  assert.strictEqual(cmds[0], c1a);
  assert.strictEqual(cmds[1], c1b);
  assert.strictEqual(cmds[2], c2);
  assert.strictEqual(cmds[3], pipe);
  assert.deepEqual(cmds.filter((c) => c.type === 'dispatchCompute').map((d) => d.workgroupX), [1, 2, 3]);
});

test('chained split partially merges when copy2 overlaps Dispatch2 read range', () => {
  const bg1 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const bg2 = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 256, size: 256 }] };
  const proc = makeMockProc({ 1: bg1, 2: bg2 });
  const c1 = makeCopy(100, 90, 256, 0, 256); // disjoint from D1
  const c2 = makeCopy(100, 91, 256, 0, 256); // overlaps D2's [256..512)!
  const d1 = { type: 'dispatchCompute', workgroupX: 1 };
  const d2 = { type: 'dispatchCompute', workgroupX: 2 };
  const d3 = { type: 'dispatchCompute', workgroupX: 3 };
  const cmds = [
    { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(3, 1, bg1), d1,
    c1,
    makeSetBg2(3, 2, bg2), d2,
    c2,
    makeSetBg2(3, 2, bg2), d3,
  ];

  const hoisted = hoistCopyBuffersAndCoalescePasses(proc, cmds);
  assert.equal(hoisted, 1);
  assert.equal(proc._computeCopyHoists, 1);
  assert.strictEqual(cmds[0], c1);
  assert.ok(cmds.indexOf(d2) < cmds.indexOf(c2) && cmds.indexOf(c2) < cmds.indexOf(d3));
});

test('persistent pre-segment bind group (ps.activeGroupIds/Descs or pre-copy setBindGroup2) preserves RAW/WAW hazards', () => {
  const bgWriteB = { resources: [{ bufferId: 200, type: 'storage', offset: 0, size: 1024 }] };
  const bgRo = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };

  // 1. Pre-segment writable bind group already live on processor._presentState (not rebound in C1)
  {
    const proc = makeMockProc({ 1: bgWriteB, 2: bgRo }, {
      activeGroupIds: [1, 0, 0, 0],
      activeGroupDescs: [bgWriteB, null, null, null],
      activeGroupBindGroups: [null, null, null, null],
      activeGroupDynamicOffsets: [null, null, null, null],
    });
    const cmdsRaw = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(3, 2, bgRo), { type: 'dispatchCompute' },
      makeCopy(201, 200, 0, 0, 64), // RAW: src=200 written by persistent slot 0!
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsRaw), 0);

    const cmdsWaw = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(3, 2, bgRo), { type: 'dispatchCompute' },
      makeCopy(200, 202, 0, 0, 64), // WAW: dst=200 written by persistent slot 0!
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsWaw), 0);
  }

  // 2. Persistent bind group bound before an unhoistable copyBuffer stays active for C2!
  {
    const proc = makeMockProc({ 1: bgWriteB, 2: bgRo });
    const cHazard1 = makeCopy(201, 200, 0, 0, 64); // RAW with slot 0 -> not hoisted
    const cHazard2 = makeCopy(202, 200, 0, 0, 64); // RAW with persistent slot 0 -> MUST NOT hoist!
    const cmds = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgWriteB), { type: 'dispatchCompute' },
      cHazard1,
      makeSetBg2(3, 2, bgRo), { type: 'dispatchCompute' },
      cHazard2,
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
  }
});

test('all hazard bailouts: RAW, WAW, WAR (uniform, read-only-storage, dynamic offset, dispatchIndirect), unknown BG, atomic run', () => {
  // 1. RAW & WAW via writable storage
  {
    const bgWrite = { resources: [{ bufferId: 200, type: 'storage', offset: 0, size: 512 }] };
    const proc = makeMockProc({ 1: bgWrite });
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgWrite), { type: 'dispatchCompute' },
      makeCopy(201, 200, 0, 0, 64),
      { type: 'dispatchCompute' },
    ]), 0);
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgWrite), { type: 'dispatchCompute' },
      makeCopy(200, 202, 0, 0, 64),
      { type: 'dispatchCompute' },
    ]), 0);
  }

  // 2. WAR via uniform & read-only-storage overlapping ranges
  {
    const bgUbo = { resources: [{ bufferId: 300, type: 'uniform', offset: 64, size: 128 }] };
    const proc = makeMockProc({ 1: bgUbo });
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgUbo), { type: 'dispatchCompute' },
      makeCopy(300, 99, 128, 0, 64), // overlaps [64..192)
      { type: 'dispatchCompute' },
    ]), 0);
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgUbo), { type: 'dispatchCompute' },
      makeCopy(300, 99, 192, 0, 64), // disjoint from [64..192) -> hoists!
      { type: 'dispatchCompute' },
    ]), 1);
  }

  // 3. WAR via dynamic offset (overlapping bails, disjoint hoists)
  {
    const bgDyn = {
      resources: [{ bufferId: 310, type: 'read-only-storage', offset: 0, size: 256, hasDynamicOffset: true, dynamicOffsetIndex: 0 }],
    };
    const proc = makeMockProc({ 1: bgDyn });
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgDyn, [512]), { type: 'dispatchCompute' },
      makeCopy(310, 99, 640, 0, 128), // overlaps [512..768)
      { type: 'dispatchCompute' },
    ]), 0);
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgDyn, [512]), { type: 'dispatchCompute' },
      makeCopy(310, 99, 768, 0, 256), // disjoint from [512..768) -> hoists!
      { type: 'dispatchCompute' },
    ]), 1);
  }

  // 4. WAR via dispatchIndirect / dispatchWorkgroupsIndirect ([off, off + 12))
  {
    const bgRo = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 64 }] };
    const proc = makeMockProc({ 1: bgRo });
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo),
      { type: 'dispatchIndirect', bufferId: 400, offset: 32 },
      makeCopy(400, 99, 40, 0, 12), // overlaps [32..44)
      { type: 'dispatchCompute' },
    ]), 0);
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo),
      { type: 'dispatchWorkgroupsIndirect', bufferId: 400, offset: 32 },
      makeCopy(400, 99, 44, 0, 12), // disjoint from [32..44) -> hoists!
      { type: 'dispatchCompute' },
    ]), 1);
  }

  // 5. Unknown bind group descriptor & zero-bind-group dispatch -> conservative bailout
  {
    const proc = makeMockProc();
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 999, null), { type: 'dispatchCompute' },
      makeCopy(100, 99, 256, 0, 64),
      { type: 'dispatchCompute' },
    ]), 0);
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
      { type: 'setComputePipeline', pipelineId: 1 }, { type: 'dispatchCompute' },
      makeCopy(100, 99, 256, 0, 64),
      { type: 'dispatchCompute' },
    ]), 0);
  }

  // 6. Partial-hazard copy run [ok, hazard] bails atomically (preserves copy order)
  {
    const bgWrite = { resources: [{ bufferId: 200, type: 'storage', offset: 0, size: 256 }] };
    const proc = makeMockProc({ 1: bgWrite });
    const cOk = makeCopy(100, 99, 256, 0, 64);
    const cBad = makeCopy(201, 200, 0, 0, 64);
    const cmds = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgWrite), { type: 'dispatchCompute' },
      cOk, cBad,
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmds), 0);
    assert.equal(cmds.indexOf(cOk) + 1, cmds.indexOf(cBad));
  }
});

test('intervening barriers reset compute segment and never hoist across barrier or without following dispatch', () => {
  const bgRo = { resources: [{ bufferId: 100, type: 'read-only-storage', offset: 0, size: 256 }] };
  const proc = makeMockProc({ 1: bgRo });
  const barriers = [
    { type: 'copyTexture', _wgpuMeta: { kind: 'CopyTexture' } },
    { type: 'clearTexture', _wgpuMeta: { kind: 'ClearTexture' } },
    { type: 'copyBufferToTexture', _wgpuMeta: { kind: 'OrderedWriteTexture' } },
    { type: 'readback', run() {} },
    { type: 'readbackBuffer', run() {} },
    { type: 'resolveQuerySet' },
  ];

  for (const barrier of barriers) {
    // copy before barrier -> no following dispatch before barrier -> NOT hoisted
    const cmdsBefore = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo), { type: 'dispatchCompute' },
      makeCopy(100, 99, 256, 0, 64),
      barrier,
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsBefore), 0);

    // barrier before copy -> segment reset -> NOT hoisted
    const cmdsAfter = [
      { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo), { type: 'dispatchCompute' },
      barrier,
      makeCopy(100, 99, 256, 0, 64),
      { type: 'dispatchCompute' },
    ];
    assert.equal(hoistCopyBuffersAndCoalescePasses(proc, cmdsAfter), 0);
  }

  // Render pass barrier resets compute segment and does not pollute compute activeSlots
  const rpCmds = [
    { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo), { type: 'dispatchCompute' },
    makeBeginPass(10), makeSetBg2(0, 1, bgRo), { type: 'draw' }, makeEndPass(),
    makeCopy(100, 99, 256, 0, 64),
    { type: 'dispatchCompute' },
  ];
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, rpCmds), 0);

  // Opt-out _disablePassCopyHoist disables compute hoisting too
  proc._disablePassCopyHoist = true;
  assert.equal(hoistCopyBuffersAndCoalescePasses(proc, [
    { type: 'setComputePipeline', pipelineId: 1 }, makeSetBg2(0, 1, bgRo), { type: 'dispatchCompute' },
    makeCopy(100, 99, 256, 0, 64),
    { type: 'dispatchCompute' },
  ]), 0);
});

test('shouldSkipComputePassReopen returns true for texture/query ops (both cmd.type and _wgpuMeta.kind) and false for compute ops', () => {
  for (const type of ['copyTexture', 'clearTexture', 'copyBufferToTexture', 'copyTextureToBuffer', 'resolveQuerySet']) {
    assert.equal(shouldSkipComputePassReopen({ type }, false), true, `cmd.type=${type}`);
  }
  for (const kind of [
    'copyTexture', 'CopyTexture', 'CopyTextureTranscode',
    'clearTexture', 'ClearTexture',
    'copyBufferToTexture', 'OrderedWriteTexture',
    'copyTextureToBuffer',
    'resolveQuerySet', 'ResolveQuerySet',
  ]) {
    assert.equal(shouldSkipComputePassReopen({ type: 'renderState', _wgpuMeta: { kind } }, false), true, `_wgpuMeta.kind=${kind}`);
  }
  for (const cmd of [
    { type: 'dispatchCompute' },
    { type: 'dispatchIndirect' },
    { type: 'setComputePipeline' },
    { type: 'setBindGroup' },
    { type: 'renderState', _wgpuMeta: { kind: 'setBindGroup2' } },
  ]) {
    assert.equal(shouldSkipComputePassReopen(cmd, false), false);
  }
});

test('end-to-end WgpuCommandProcessor integration: 3 compute dispatches split by 2 disjoint ro_pack copies run in 1 compute pass', () => {
  let nextHandle = 1;
  const events = [];
  const computePasses = [];
  const validationErrors = [];
  const makeTex = (desc, isSwap = false) => {
    const tex = {
      handle: nextHandle++, width: desc.size?.width ?? 64, height: desc.size?.height ?? 64,
      depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, dimension: '2d',
      format: desc.format || 'bgra8unorm', usage: desc.usage ?? 0x1f, destroyed: false, isSwapchain: isSwap,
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
    createRenderPipeline(desc) { return { handle: nextHandle++, desc, destroyed: false }; },
    createComputePipeline(desc) {
      const p = { handle: nextHandle++, desc, destroyed: false, getBindGroupLayout(g) { return { handle: nextHandle++, auto: true, pipe: p, group: g }; } };
      return p;
    },
    createCommandEncoder() {
      let openPass = false;
      return {
        beginComputePass() {
          if (openPass) validationErrors.push('nested beginComputePass');
          openPass = true;
          const rec = { dispatches: [] };
          computePasses.push(rec);
          events.push({ op: 'beginComputePass' });
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x) { rec.dispatches.push(x); events.push({ op: 'dispatch', x }); },
            end() { openPass = false; events.push({ op: 'endComputePass' }); },
          };
        },
        beginRenderPass() {
          if (openPass) validationErrors.push('nested beginRenderPass');
          openPass = true;
          return {
            setPipeline() {}, setBindGroup() {}, draw() {},
            end() { openPass = false; },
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
  const proc = new WgpuCommandProcessor(device, ctx, { format: 'bgra8unorm', enableShaderFallback: false, enableAsyncPipelines: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  const cs = '@group(0) @binding(0) var<storage, read> ro_pack: array<u32>; @group(0) @binding(1) var<storage, read_write> out_buf: array<u32>; @compute @workgroup_size(1) fn cs_main() { out_buf[0] = ro_pack[0]; }';
  proc.executeCommandBuffer(concat(
    createBufferPacket(100, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 4096), // shared ro_pack slab
    createBufferPacket(101, BUF_USAGE.COPY_SRC | BUF_USAGE.UNIFORM, 4096), // params ring
    createBufferPacket(102, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 4096), // UAV output
    createShaderPacket(1, 2, cs),
    createBindGroupLayoutPacket(20, [
      { binding: 0, visibility: 4, type: 0, subtype: 2 }, // read-only-storage
      { binding: 1, visibility: 4, type: 0, subtype: 1 }, // storage (writable)
    ]),
    createPipelineLayoutPacket(30, [20]),
    createComputePipeline2Packet(40, 1, 30),
    createBindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 100, offset: 0, size: 256 }, { binding: 1, type: 0, id: 102, offset: 0, size: 256 }]),
    createBindGroup2Packet(51, 20, [{ binding: 0, type: 0, id: 100, offset: 256, size: 256 }, { binding: 1, type: 0, id: 102, offset: 0, size: 256 }]),
    createBindGroup2Packet(52, 20, [{ binding: 0, type: 0, id: 100, offset: 512, size: 256 }, { binding: 1, type: 0, id: 102, offset: 0, size: 256 }])
  ));

  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [4, 1, 1]),
    copyBufferPacket(100, 101, 256, 0, 256), // disjoint ro_pack[256..512)
    setBindGroup2Packet(0, 51),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [8, 1, 1]),
    copyBufferPacket(100, 101, 512, 256, 256), // disjoint ro_pack[512..768)
    setBindGroup2Packet(0, 52),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [12, 1, 1]),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(validationErrors, []);
  assert.equal(computePasses.length, 1, '3 compute dispatches split by 2 disjoint ro_pack copies must collapse into 1 compute pass');
  assert.deepEqual(computePasses[0].dispatches, [4, 8, 12]);
  assert.deepEqual(events, [
    { op: 'copyBufferToBuffer', srcOff: 0, dstOff: 256, size: 256 },
    { op: 'copyBufferToBuffer', srcOff: 256, dstOff: 512, size: 256 },
    { op: 'beginComputePass' },
    { op: 'dispatch', x: 4 },
    { op: 'dispatch', x: 8 },
    { op: 'dispatch', x: 12 },
    { op: 'endComputePass' },
  ]);
  assert.equal(proc._computeCopyHoists, 2);

  // Frame 2: unhoistable RAW copy (reads UAV 102) followed by copyTexture must NOT reopen empty compute pass!
  events.length = 0;
  computePasses.length = 0;
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
    copyBufferPacket(100, 102, 768, 0, 64) // RAW hazard: src=102 written by dispatch!
  ));
  proc._passCommands.push({
    type: 'copyTexture',
    _wgpuMeta: { kind: 'CopyTexture' },
    run(pc) {
      pc.endPass();
      events.push({ op: 'copyTexture' });
    },
  });
  proc.executeCommandBuffer(packet(OPCODES.PRESENT));

  assert.deepEqual(validationErrors, []);
  assert.equal(computePasses.length, 1, 'RAW copyBuffer followed by copyTexture must not reopen a 0-dispatch compute pass');
  assert.deepEqual(events, [
    { op: 'beginComputePass' },
    { op: 'dispatch', x: 2 },
    { op: 'endComputePass' },
    { op: 'copyBufferToBuffer', srcOff: 0, dstOff: 768, size: 64 },
    { op: 'copyTexture' },
  ]);

  handler.destroy();
  proc.destroy();
});
