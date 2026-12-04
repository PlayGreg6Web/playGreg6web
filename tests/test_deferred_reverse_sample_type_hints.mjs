import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const autoRemapMod = require('../web/workers/bind_group_auto_remap.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');
const enumTables = require('../web/workers/wgpu_enum_tables.js');

const { createSampleTypeHints } = sampleTypeHintsMod;
const { V2_OPCODES: OPCODES } = enumTables;

const H_VS_DEF = '0xaaaa00000000de01';
const H_FS_DEF = '0xbbbb00000000de02';
const H_CS_DEF = '0xcccc00000000de03';
const H_VS_LIVE = '0xaaaa000000001101';
const H_FS_LIVE = '0xbbbb000000001102';
const H_FS_AUTO = '0xbbbb00000000aa02';
const H_CS_LIVE = '0xcccc000000001103';
const H_VS_CAP = '0xdddd00000000ca01';
const H_FS_CAP = '0xeeee00000000ca02';
const H_CS_CAP = '0xffff00000000ca03';

function makeMockDevice() {
  let nextId = 1;
  return {
    features: new Set(['texture-compression-bc']),
    limits: {
      maxBindGroups: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, desc };
    },
    createBindGroup(desc) {
      return { id: nextId++, desc };
    },
    createTexture(desc) {
      return {
        id: nextId++,
        desc,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        width: desc.size ? desc.size.width || 1 : 1,
        height: desc.size ? desc.size.height || 1 : 1,
        depthOrArrayLayers: desc.size ? desc.size.depthOrArrayLayers || 1 : 1,
        sampleCount: desc.sampleCount || 1,
        createView(vd) {
          return { kind: 'GPUTextureView', id: nextId++, viewDesc: vd || {} };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createBuffer(desc) {
      return { id: nextId++, desc, size: desc.size, usage: desc.usage, destroy() {} };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', id: nextId++, desc };
    },
  };
}

// BGL texture subtype codes: 0=float, 1=unfilterable-float, 2=depth, 3=sint, 4=uint
function buildCreateBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, entries.length, true);
  view.setUint32(8, 0, true);
  view.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const o = 24 + i * 24;
    const e = entries[i];
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.visibility ?? 7, true);
    view.setUint8(o + 8, e.kind); // 2=texture
    view.setUint8(o + 9, e.subtype ?? 0);
    view.setUint8(o + 10, e.dim ?? 2); // 2=2d
    view.setUint8(o + 11, e.format ?? 0);
  }
  return view;
}

function buildCreateBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, layoutId, true);
  view.setUint32(8, entries.length, true);
  view.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const o = 16 + i * 48;
    const e = entries[i];
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.type, true); // 1=TEXTURE_VIEW
    view.setUint32(o + 8, e.resourceId, true);
  }
  return view;
}

// CREATE_RENDER_PIPELINE2 payload: u32 pipeId, u32 vsId, u32 fsId, u32 layoutId + 376B key (= 392B).
// Optional leading padBytes exercises non-zero payloadOffset handling.
function buildCreateRenderPipeline2Packet(pipeId, vsId, fsId, layoutId, padBytes = 0) {
  const payloadBytes = 16 + 376;
  const buf = new ArrayBuffer(padBytes + payloadBytes);
  const view = new DataView(buf);
  view.setUint32(padBytes + 0, pipeId, true);
  view.setUint32(padBytes + 4, vsId, true);
  view.setUint32(padBytes + 8, fsId, true);
  view.setUint32(padBytes + 12, layoutId, true);
  return { view, payloadOffset: padBytes, payloadBytes };
}

// CREATE_COMPUTE_PIPELINE2 payload: u32 pipeId, u32 csId, u32 layoutId + 20B tail (= 32B).
function buildCreateComputePipeline2Packet(pipeId, csId, layoutId, padBytes = 0) {
  const payloadBytes = 32;
  const buf = new ArrayBuffer(padBytes + payloadBytes);
  const view = new DataView(buf);
  view.setUint32(padBytes + 0, pipeId, true);
  view.setUint32(padBytes + 4, csId, true);
  view.setUint32(padBytes + 8, layoutId, true);
  return { view, payloadOffset: padBytes, payloadBytes };
}

function makeHarness(textureSpecs, options = {}) {
  const device = makeMockDevice();
  const textures = new Map();
  const textureMeta = new Map();
  for (const [id, spec] of textureSpecs) {
    const usage = spec.usage ?? 0x04;
    const tex = device.createTexture({
      size: { width: 16, height: 16, depthOrArrayLayers: 1 },
      format: spec.format,
      usage,
    });
    textures.set(id, tex);
    textureMeta.set(id, {
      format: spec.format,
      usage,
      dimension: '2d',
      width: 16,
      height: 16,
      depthOrArrayLayers: 1,
      sampleCount: 1,
    });
  }
  let handlePacketCalls = 0;
  let deferredOnlyMode = Boolean(options.deferredOnly);
  const processor = {
    device,
    textures,
    _textureMeta: textureMeta,
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map(),
    _pipelineMeta: new Map(),
    _computePipelineMeta: new Map(),
    _bindGroupMeta: new Map(),
    _passCommands: [],
    _activePassState: { bindGroups: [null, null, null, null] },
    _presentState: {
      activeGroupBindGroups: [null, null, null, null],
      activeGroupDescs: [null, null, null, null],
      activeGroupIds: [0, 0, 0, 0],
      autoLayoutBoundGroupsMask: 0,
      specializedActiveKey: null,
    },
    _registerPendingRangedPipeline() {
      return { pending: deferredOnlyMode, deferredOnly: deferredOnlyMode };
    },
    _getRenderStateExtension() {
      return rsHandler;
    },
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, options.rsOptions || {});
  processor._renderStatePackets = rsHandler;
  const origHandlePacket = rsHandler.handlePacket.bind(rsHandler);
  rsHandler.handlePacket = (...args) => {
    handlePacketCalls += 1;
    return origHandlePacket(...args);
  };
  processor.extension = rsHandler;
  const dispatcher = new passDispatchMod.WgpuPassDispatch();
  return {
    device,
    processor,
    rsHandler,
    dispatcher,
    getHandlePacketCalls: () => handlePacketCalls,
    setDeferredOnly: (v) => {
      deferredOnlyMode = Boolean(v);
    },
  };
}

test('deferred CREATE_RENDER_PIPELINE2 (deferredOnly=true) registers _layoutUsers, flushes _layoutNonInteger reverse mismatches, and is idempotent on later compile', () => {
  const { processor, rsHandler, dispatcher, getHandlePacketCalls } = makeHarness(
    [
      [10, { format: 'rgba16float' }],
      [11, { format: 'bc7-rgba-unorm' }],
      [12, { format: 'depth32float' }],
    ],
    { deferredOnly: true }
  );

  // BGL 40: poisoned uint/sint slots at VS binding 5 (< fsGroup0Shift=64) and FS binding 70 (>= 64).
  const bglView = buildCreateBindGroupLayoutPacket(40, [
    { binding: 5, kind: 2, subtype: 4, dim: 2 },  // uint
    { binding: 70, kind: 2, subtype: 3, dim: 2 }, // sint
    { binding: 72, kind: 2, subtype: 4, dim: 2 }, // uint
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.pipelineLayoutMeta.set(400, { groupBglIds: [40], requiredGroupsMask: 1, fsGroup0Shift: 64 });

  // Lazy/pending ranged shaders only have requestedHash set at CreateShaderModule time (no module/code yet).
  processor.shaderModules.set(1, { requestedHash: H_VS_DEF, pendingRanged: true });
  processor.shaderModules.set(2, { requestedHash: H_FS_DEF, pendingRanged: true });

  // 1) CreateBindGroup2 runs BEFORE deferred CREATE_RENDER_PIPELINE2 -> reverse mismatches park in _layoutNonInteger.
  const bg1 = buildCreateBindGroup2Packet(500, 40, [
    { binding: 5, type: 1, resourceId: 10 },  // rgba16float -> uint (VS)
    { binding: 70, type: 1, resourceId: 11 }, // bc7-rgba-unorm -> sint (FS)
  ]);
  assert.equal(rsHandler._createBindGroup(bg1, 0, bg1.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 0, 'orphaned before pipeline registration');
  assert.equal(rsHandler.sampleTypeHints._layoutNonInteger.has(40), true);

  // 2) Dispatch deferred CREATE_RENDER_PIPELINE2 at non-zero payloadOffset=16.
  const pkt = buildCreateRenderPipeline2Packet(9001, 1, 2, 400, 16);
  dispatcher.dispatchExtensionPacket(
    processor,
    OPCODES.CREATE_RENDER_PIPELINE2,
    pkt.view,
    pkt.payloadOffset,
    pkt.payloadBytes
  );
  assert.equal(getHandlePacketCalls(), 0, 'deferredOnly=true must still return before handlePacket');

  // _layoutUsers MUST be registered and _layoutNonInteger MUST be flushed into nonIntegerSlots immediately!
  const usersAfterDefer = rsHandler.sampleTypeHints._layoutUsers.get(40);
  assert.ok(Array.isArray(usersAfterDefer));
  assert.equal(usersAfterDefer.length, 1);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_VS_DEF, stage: 'vertex', group: 0, binding: 5, format: 'rgba16float' },
    { hash: H_FS_DEF, stage: 'fragment', group: 0, binding: 70, format: 'bc7-rgba-unorm' },
  ]);

  // 3) A subsequent CreateBindGroup2 on BGL 40 while pipeline is STILL deferred also flushes immediately!
  const bg2 = buildCreateBindGroup2Packet(501, 40, [
    { binding: 72, type: 1, resourceId: 12 }, // depth32float -> uint (FS)
  ]);
  assert.equal(rsHandler._createBindGroup(bg2, 0, bg2.byteLength), true);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_VS_DEF, stage: 'vertex', group: 0, binding: 5, format: 'rgba16float' },
    { hash: H_FS_DEF, stage: 'fragment', group: 0, binding: 70, format: 'bc7-rgba-unorm' },
    { hash: H_FS_DEF, stage: 'fragment', group: 0, binding: 72, format: 'depth32float' },
  ]);

  // 4) Idempotency: when the pipeline later resolves and _noteSampleTypeHintPipeline runs again,
  // _layoutUsers and nonIntegerSlots must NOT duplicate or double-count.
  rsHandler._noteSampleTypeHintPipeline(pkt.view, pkt.payloadOffset, false);
  assert.equal(rsHandler.sampleTypeHints._layoutUsers.get(40).length, 1);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 3);
  const exported = JSON.parse(rsHandler.sampleTypeHints.toJson());
  assert.deepEqual(exported.nonIntegerSlots, [
    { hash: H_VS_DEF, stage: 'vertex', group: 0, binding: 5, format: 'rgba16float' },
    { hash: H_FS_DEF, stage: 'fragment', group: 0, binding: 70, format: 'bc7-rgba-unorm' },
    { hash: H_FS_DEF, stage: 'fragment', group: 0, binding: 72, format: 'depth32float' },
  ]);
});

test('deferred CREATE_COMPUTE_PIPELINE2 (deferredOnly=true) registers _layoutUsers, flushes _layoutNonInteger reverse mismatches, and is idempotent on later compile', () => {
  const { processor, rsHandler, dispatcher, getHandlePacketCalls } = makeHarness(
    [
      [20, { format: 'rgba16float' }],
      [21, { format: 'rg11b10ufloat' }],
    ],
    { deferredOnly: true }
  );

  const bglView = buildCreateBindGroupLayoutPacket(50, [
    { binding: 3, kind: 2, subtype: 4, dim: 2 }, // uint
    { binding: 9, kind: 2, subtype: 3, dim: 2 }, // sint
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.pipelineLayoutMeta.set(500, { groupBglIds: [50], requiredGroupsMask: 1 });

  // Pending ranged compute shader has requestedHash only.
  processor.shaderModules.set(3, { requestedHash: H_CS_DEF, pendingRanged: true });

  // Reverse mismatch recorded in _layoutNonInteger BEFORE deferred CREATE_COMPUTE_PIPELINE2.
  const bg1 = buildCreateBindGroup2Packet(600, 50, [
    { binding: 3, type: 1, resourceId: 20 }, // rgba16float -> uint
  ]);
  assert.equal(rsHandler._createBindGroup(bg1, 0, bg1.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 0);

  // Dispatch deferred CREATE_COMPUTE_PIPELINE2 at non-zero payloadOffset=8.
  const pkt = buildCreateComputePipeline2Packet(9100, 3, 500, 8);
  dispatcher.dispatchExtensionPacket(
    processor,
    OPCODES.CREATE_COMPUTE_PIPELINE2,
    pkt.view,
    pkt.payloadOffset,
    pkt.payloadBytes
  );
  assert.equal(getHandlePacketCalls(), 0, 'deferredOnly=true must still return before handlePacket');
  assert.equal(rsHandler.sampleTypeHints._layoutUsers.get(50).length, 1);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_DEF, stage: 'compute', group: 0, binding: 3, format: 'rgba16float' },
  ]);

  // Reverse mismatch arriving AFTER deferred CREATE_COMPUTE_PIPELINE2 also exports immediately.
  const bg2 = buildCreateBindGroup2Packet(601, 50, [
    { binding: 9, type: 1, resourceId: 21 }, // rg11b10ufloat -> sint
  ]);
  assert.equal(rsHandler._createBindGroup(bg2, 0, bg2.byteLength), true);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_DEF, stage: 'compute', group: 0, binding: 3, format: 'rgba16float' },
    { hash: H_CS_DEF, stage: 'compute', group: 0, binding: 9, format: 'rg11b10ufloat' },
  ]);

  // Idempotent when _noteSampleTypeHintPipeline is invoked again on later compile.
  rsHandler._noteSampleTypeHintPipeline(pkt.view, pkt.payloadOffset, true);
  assert.equal(rsHandler.sampleTypeHints._layoutUsers.get(50).length, 1);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 2);
  const telemetry = rsHandler.getTelemetry();
  assert.deepEqual(telemetry.nonIntegerSlots, [
    { hash: H_CS_DEF, stage: 'compute', group: 0, binding: 3, format: 'rgba16float' },
    { hash: H_CS_DEF, stage: 'compute', group: 0, binding: 9, format: 'rg11b10ufloat' },
  ]);
});

test('draw-time _noteSampleTypeHintsForActivePass records reverse mismatches for explicit, autoLayoutRemap, fsGroup0Shift, and compute pipelines (even at maxHints)', () => {
  const { processor, rsHandler, dispatcher } = makeHarness([
    [30, { format: 'rgba16float' }],
    [31, { format: 'bc7-rgba-unorm' }],
    [32, { format: 'depth32float' }],
    [33, { format: 'rgba8unorm' }],
  ]);

  // BGL 60: poisoned uint/sint slots at binding 4 (VS < 64) and binding 80 (FS >= 64).
  const bglView = buildCreateBindGroupLayoutPacket(60, [
    { binding: 4, kind: 2, subtype: 4, dim: 2 },  // uint
    { binding: 80, kind: 2, subtype: 3, dim: 2 }, // sint
    { binding: 81, kind: 2, subtype: 0, dim: 2 }, // float (compatible, no reverse mismatch)
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  // Create bind group 700 with 2 reverse mismatches (do NOT register notePipelineLayout so ONLY draw-time runs).
  const bgView = buildCreateBindGroup2Packet(700, 60, [
    { binding: 4, type: 1, resourceId: 30 },  // rgba16float -> uint
    { binding: 80, type: 1, resourceId: 31 }, // bc7-rgba-unorm -> sint
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  const bgObj = processor.bindGroups.get(700);
  const bgDesc = rsHandler.bindGroupDescriptors.get(700);
  assert.equal(bgDesc.sampleTypeReverseMismatches.length, 2);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 0);

  // Compatible bind group 701 has no reverse mismatches and no dummies -> fast-scan no-op.
  const okBgView = buildCreateBindGroup2Packet(701, 60, [
    { binding: 81, type: 1, resourceId: 33 },
  ]);
  assert.equal(rsHandler._createBindGroup(okBgView, 0, okBgView.byteLength), true);
  assert.equal(rsHandler.bindGroupDescriptors.get(701).sampleTypeReverseMismatches, null);

  // 1) Explicit-layout render pipeline 1001 with custom fsGroup0Shift=64 on pipelineLayoutMeta.
  processor.shaderModules.set(10, { resolvedHash: H_VS_LIVE });
  processor.shaderModules.set(11, { resolvedHash: H_FS_LIVE });
  rsHandler.pipelineLayoutMeta.set(600, { groupBglIds: [60], requiredGroupsMask: 1, fsGroup0Shift: 64 });
  processor._pipelineMeta.set(1001, { id: 1001, vsShaderId: 10, fsShaderId: 11, layoutId: 600 });

  // Normal draw with okBg (701) must record nothing.
  processor._presentState.activeGroupBindGroups[0] = processor.bindGroups.get(701);
  processor._presentState.activeGroupDescs[0] = rsHandler.bindGroupDescriptors.get(701);
  processor._presentState.activeGroupIds[0] = 701;
  processor._activePassState.bindGroups[0] = processor.bindGroups.get(701);
  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 1001, rsHandler);
  assert.equal(rsHandler.sampleTypeHints.nonIntegerCount, 0);

  // Reverse-mismatch draw with bg 700 MUST attribute binding 4 to VS and binding 80 to FS (fsGroup0Shift=64)!
  processor._presentState.activeGroupBindGroups[0] = bgObj;
  processor._presentState.activeGroupDescs[0] = bgDesc;
  processor._presentState.activeGroupIds[0] = 700;
  processor._activePassState.bindGroups[0] = bgObj;
  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 1001, rsHandler);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_VS_LIVE, stage: 'vertex', group: 0, binding: 4, format: 'rgba16float' },
    { hash: H_FS_LIVE, stage: 'fragment', group: 0, binding: 80, format: 'bc7-rgba-unorm' },
  ]);

  // 2) autoLayoutRemap: true render pipeline 1002 with fsGroup0Shift=64 on pMeta and real remapped bind group.
  const fakeAutoPipe = {
    layout: 'auto',
    getBindGroupLayout() {
      return { id: 999 };
    },
  };
  processor.pipelines.set(1002, fakeAutoPipe);
  processor.shaderModules.set(12, { resolvedHash: H_FS_AUTO });
  processor._pipelineMeta.set(1002, {
    id: 1002,
    vsShaderId: 10,
    fsShaderId: 12,
    autoLayoutRemap: true,
    fsGroup0Shift: 64,
  });
  const remapRes = autoRemapMod.getOrCreateRemappedBindGroup(
    rsHandler,
    false,
    1002,
    fakeAutoPipe,
    [
      { binding: 4, kind: 'texture', sampleType: 'uint', viewDimension: '2d', multisampled: false },
      { binding: 80, kind: 'texture', sampleType: 'sint', viewDimension: '2d', multisampled: false },
    ],
    700,
    bgDesc,
    null
  );
  assert.equal(remapRes.status, 'ok');
  const remappedBg = remapRes.bindGroup;
  remappedBg._remappedForPipeline = fakeAutoPipe;
  assert.strictEqual(remappedBg._sampleTypeReverseMismatches, bgDesc.sampleTypeReverseMismatches);
  assert.strictEqual(remappedBg._aliasDesc.sampleTypeReverseMismatches, bgDesc.sampleTypeReverseMismatches);

  // Even when activeGroupDescs[0] is replaced with remappedBg._aliasDesc (no raw bgDesc), reverse mismatches still record!
  processor._presentState.activeGroupBindGroups[0] = remappedBg;
  processor._presentState.activeGroupDescs[0] = remappedBg._aliasDesc;
  processor._presentState.activeGroupIds[0] = 700;
  processor._activePassState.bindGroups[0] = remappedBg;
  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 1002, rsHandler);

  // Also test remapped BG that lacks _sampleTypeReverseMismatches on the BG itself (only on desc in activeGroupDescs).
  const bareRemappedBg = { id: 8888, _remappedForPipeline: fakeAutoPipe };
  processor.shaderModules.set(13, { resolvedHash: H_CS_LIVE });
  rsHandler.computePipelineMeta.set(2001, { id: 2001, csId: 13 });
  processor._presentState.activeGroupBindGroups[0] = bareRemappedBg;
  processor._presentState.activeGroupDescs[0] = bgDesc;
  processor._presentState.activeGroupIds[0] = 700;
  processor._activePassState.bindGroups[0] = bareRemappedBg;
  dispatcher._noteSampleTypeHintsForActivePass(processor, true, 2001, rsHandler);

  const keys = new Set(
    rsHandler.sampleTypeHints
      .getNonIntegerSlots()
      .map((s) => `${s.hash}|${s.stage}|${s.group}|${s.binding}|${s.format}`)
  );
  assert.equal(keys.has(`${H_FS_AUTO}|fragment|0|80|bc7-rgba-unorm`), true);
  assert.equal(keys.has(`${H_CS_LIVE}|compute|0|4|rgba16float`), true);
  assert.equal(keys.has(`${H_CS_LIVE}|compute|0|80|bc7-rgba-unorm`), true);

  // 3) Draw-time reverse mismatch still records and demotes when hints.size >= hints.maxHints.
  rsHandler.sampleTypeHints = createSampleTypeHints({ maxHints: 1 });
  assert.equal(rsHandler.sampleTypeHints.note(H_FS_AUTO, 'fragment', 0, 80, 'rgba8sint'), true);
  assert.equal(rsHandler.sampleTypeHints.size, 1);
  assert.equal(rsHandler.sampleTypeHints.size >= rsHandler.sampleTypeHints.maxHints, true);

  processor._presentState.activeGroupBindGroups[0] = remappedBg;
  processor._presentState.activeGroupDescs[0] = remappedBg._aliasDesc;
  processor._presentState.activeGroupIds[0] = 700;
  processor._activePassState.bindGroups[0] = remappedBg;
  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 1002, rsHandler);

  assert.equal(rsHandler.sampleTypeHints.size, 0, 'poisoned hint demoted even when at maxHints');
  assert.equal(rsHandler.sampleTypeHints.getConflictSummary().demotedCount, 1);
  assert.equal(
    rsHandler.sampleTypeHints
      .getNonIntegerSlots()
      .some((s) => s.hash === H_FS_AUTO && s.stage === 'fragment' && s.binding === 80 && s.format === 'bc7-rgba-unorm'),
    true
  );
});

test('_noteSampleTypeHintPipeline still registers _layoutUsers and records nonIntegerSlots when hints.size >= hints.maxHints without exceeding maxHints', () => {
  const { processor, rsHandler, dispatcher } = makeHarness(
    [
      [40, { format: 'rgba16float' }],
      [41, { format: 'r32uint' }],
      [42, { format: 'bc7-rgba-unorm' }],
    ],
    { deferredOnly: true }
  );

  // Cap positive hints at maxHints = 2 and fill it completely before pipeline registration.
  rsHandler.sampleTypeHints = createSampleTypeHints({ maxHints: 2 });
  assert.equal(rsHandler.sampleTypeHints.note(H_VS_CAP, 'vertex', 0, 1, 'r32uint'), true);
  assert.equal(rsHandler.sampleTypeHints.note(H_CS_CAP, 'compute', 0, 2, 'r32uint'), true);
  assert.equal(rsHandler.sampleTypeHints.size, 2);
  assert.equal(rsHandler.sampleTypeHints.size >= rsHandler.sampleTypeHints.maxHints, true);

  // BGL 70: binding 1 = uint (will receive rgba16float -> reverse mismatch & demote),
  // binding 130 = sint (will receive bc7-rgba-unorm -> reverse mismatch),
  // binding 8 = float (will receive r32uint -> forward dummy, must stay capped at maxHints).
  const bglView = buildCreateBindGroupLayoutPacket(70, [
    { binding: 1, kind: 2, subtype: 4, dim: 2 },   // uint
    { binding: 8, kind: 2, subtype: 0, dim: 2 },   // float
    { binding: 130, kind: 2, subtype: 3, dim: 2 }, // sint
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.pipelineLayoutMeta.set(700, { groupBglIds: [70], requiredGroupsMask: 1 });

  processor.shaderModules.set(21, { requestedHash: H_VS_CAP, pendingRanged: true });
  processor.shaderModules.set(22, { requestedHash: H_FS_CAP, pendingRanged: true });
  processor.shaderModules.set(23, { requestedHash: H_CS_CAP, pendingRanged: true });

  // CreateBindGroup2 populates _layoutNonInteger while hints is already at maxHints.
  const bgView = buildCreateBindGroup2Packet(800, 70, [
    { binding: 1, type: 1, resourceId: 40 },   // rgba16float -> uint
    { binding: 8, type: 1, resourceId: 41 },   // r32uint -> float (forward dummy)
    { binding: 130, type: 1, resourceId: 42 }, // bc7-rgba-unorm -> sint
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.size, 2);

  // Call _noteSampleTypeHintPipeline for render (via deferred dispatch) and compute (direct call) while at maxHints!
  const renderPkt = buildCreateRenderPipeline2Packet(9200, 21, 22, 700);
  dispatcher.dispatchExtensionPacket(
    processor,
    OPCODES.CREATE_RENDER_PIPELINE2,
    renderPkt.view,
    renderPkt.payloadOffset,
    renderPkt.payloadBytes
  );
  const computePkt = buildCreateComputePipeline2Packet(9201, 23, 700);
  rsHandler._noteSampleTypeHintPipeline(computePkt.view, computePkt.payloadOffset, true);

  // Positive hints MUST NOT exceed maxHints.
  assert.ok(rsHandler.sampleTypeHints.size <= rsHandler.sampleTypeHints.maxHints);

  // nonIntegerSlots MUST contain both render (VS + FS) and compute reverse mismatches!
  const slots = rsHandler.sampleTypeHints.getNonIntegerSlots();
  const keys = new Set(slots.map((s) => `${s.hash}|${s.stage}|${s.group}|${s.binding}|${s.format}`));
  assert.equal(keys.has(`${H_FS_CAP}|fragment|0|130|bc7-rgba-unorm`), true);
  assert.equal(keys.has(`${H_CS_CAP}|compute|0|1|rgba16float`), true);
  assert.equal(keys.has(`${H_CS_CAP}|compute|0|130|bc7-rgba-unorm`), true);

  // Also verify JSON export includes nonIntegerSlots even when hints is at maxHints.
  const jsonDoc = JSON.parse(rsHandler.sampleTypeHints.toJson());
  assert.ok(Array.isArray(jsonDoc.nonIntegerSlots) && jsonDoc.nonIntegerSlots.length >= 3);
});
