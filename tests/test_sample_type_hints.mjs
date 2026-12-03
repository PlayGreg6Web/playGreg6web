import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHints = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const {
  SAMPLE_TYPE_HINTS_VERSION,
  MAX_SAMPLE_TYPE_HINTS,
  integerSampleTypeOf,
  normalizeStageHash,
  normalizeStageName,
  SampleTypeHintsRecorder,
  createSampleTypeHints,
} = sampleTypeHints;

test('UMD classic Web Worker compatibility: loads via vm into globalThis.PlayGta6SampleTypeHints without leaking globals', () => {
  const src = fs.readFileSync(
    path.resolve(process.cwd(), 'web/workers/sample_type_hints.js'),
    'utf8'
  );
  const sandbox = {};
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'sample_type_hints.js' });

  assert.ok(sandbox.PlayGta6SampleTypeHints);
  assert.equal(sandbox.PlayGta6SampleTypeHints.MAX_SAMPLE_TYPE_HINTS, 4096);
  assert.equal(sandbox.PlayGta6SampleTypeHints.SAMPLE_TYPE_HINTS_VERSION, 1);
  assert.equal(sandbox.PlayGta6SampleTypeHints.integerSampleTypeOf('rg32uint'), 'uint');
  assert.equal(sandbox.PlayGta6SampleTypeHints.integerSampleTypeOf('r32sint'), 'sint');
  assert.equal(sandbox.SampleTypeHintsRecorder, undefined);

  const rec = sandbox.PlayGta6SampleTypeHints.createSampleTypeHints();
  assert.equal(rec.note('0x1234', 'compute', 0, 12, 'rg32uint'), true);
  assert.equal(rec.size, 1);
  assert.deepEqual(JSON.parse(rec.toJson()), {
    version: 1,
    hints: [
      {
        hash: '0x0000000000001234',
        stage: 'compute',
        group: 0,
        binding: 12,
        sample_type: 'uint',
        format: 'rg32uint',
      },
    ],
  });
});

test('integerSampleTypeOf classifies uint, sint, stencil8, and rejects float/depth/BC formats', () => {
  for (const fmt of [
    'r8uint',
    'r16uint',
    'r32uint',
    'rg8uint',
    'rg16uint',
    'rg32uint',
    'rgba8uint',
    'rgba16uint',
    'rgba32uint',
    'rgb10a2uint',
    'stencil8',
    'RG32UINT',
  ]) {
    assert.equal(integerSampleTypeOf(fmt), 'uint', `expected uint for ${fmt}`);
  }
  for (const fmt of [
    'r8sint',
    'r16sint',
    'r32sint',
    'rg8sint',
    'rg16sint',
    'rg32sint',
    'rgba8sint',
    'rgba16sint',
    'rgba32sint',
    'R32SINT',
  ]) {
    assert.equal(integerSampleTypeOf(fmt), 'sint', `expected sint for ${fmt}`);
  }
  for (const fmt of [
    'rgba8unorm',
    'rgba8unorm-srgb',
    'r32float',
    'rg32float',
    'rgba16float',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
    'bc7-rgba-unorm',
    'undefined',
    '',
    null,
    undefined,
  ]) {
    assert.equal(integerSampleTypeOf(fmt), null, `expected null for ${fmt}`);
  }
});

test('normalizeStageHash produces 0x + 16 lowercase hex digits and rejects zero/invalid hashes', () => {
  assert.equal(normalizeStageHash('0xdeadbeef'), '0x00000000deadbeef');
  assert.equal(normalizeStageHash('AABBCCDDEEFF0011'), '0xaabbccddeeff0011');
  assert.equal(normalizeStageHash('wgpk:0x123456789abcdef0'), '0x123456789abcdef0');
  assert.equal(normalizeStageHash('wgpk:compute:0x42'), '0x0000000000000042');
  assert.equal(normalizeStageHash(0x1234n), '0x0000000000001234');
  assert.equal(normalizeStageHash(0x1234), '0x0000000000001234');

  assert.equal(normalizeStageHash('0x0'), null);
  assert.equal(normalizeStageHash('0x0000000000000000'), null);
  assert.equal(normalizeStageHash(0n), null);
  assert.equal(normalizeStageHash(0), null);
  assert.equal(normalizeStageHash(-1), null);
  assert.equal(normalizeStageHash('0x1234567890abcdef0'), null); // 17 hex digits
  assert.equal(normalizeStageHash('not-a-hash'), null);
  assert.equal(normalizeStageHash(null), null);
});

test('normalizeStageName accepts string and numeric Native stage codes', () => {
  assert.equal(normalizeStageName(0), 'vertex');
  assert.equal(normalizeStageName(1), 'fragment');
  assert.equal(normalizeStageName(2), 'compute');
  assert.equal(normalizeStageName('vertex'), 'vertex');
  assert.equal(normalizeStageName('vs'), 'vertex');
  assert.equal(normalizeStageName('fragment'), 'fragment');
  assert.equal(normalizeStageName('fs'), 'fragment');
  assert.equal(normalizeStageName('ps'), 'fragment');
  assert.equal(normalizeStageName('compute'), 'compute');
  assert.equal(normalizeStageName('cs'), 'compute');
  assert.equal(normalizeStageName('mesh'), null);
});

test('SampleTypeHintsRecorder deduplicates by (hash, stage, group, binding) and first view wins', () => {
  const rec = createSampleTypeHints();
  assert.equal(rec.note('0x1111222233334444', 'compute', 0, 12, 'rg32uint'), true);
  // Duplicate slot with different integer type -> ignored, first wins.
  assert.equal(rec.note('0x1111222233334444', 'compute', 0, 12, 'rg32sint'), false);
  // Same hash & binding, different stage -> recorded.
  assert.equal(rec.note('0x1111222233334444', 'fragment', 0, 12, 'rg32sint'), true);
  // Same hash & stage, different group -> recorded.
  assert.equal(rec.note('0x1111222233334444', 'compute', 1, 12, 'r32uint'), true);
  // Non-integer format -> ignored.
  assert.equal(rec.note('0x1111222233334444', 'compute', 0, 13, 'rgba8unorm'), false);
  // Depth format -> ignored.
  assert.equal(rec.note('0x1111222233334444', 'compute', 0, 14, 'depth32float'), false);
  // Zero hash -> ignored.
  assert.equal(rec.note('0x0000000000000000', 'compute', 0, 15, 'rg32uint'), false);

  assert.equal(rec.size, 3);
  const doc = JSON.parse(rec.toJson());
  assert.equal(doc.version, SAMPLE_TYPE_HINTS_VERSION);
  assert.deepEqual(doc.hints, [
    {
      hash: '0x1111222233334444',
      stage: 'compute',
      group: 0,
      binding: 12,
      sample_type: 'uint',
      format: 'rg32uint',
    },
    {
      hash: '0x1111222233334444',
      stage: 'fragment',
      group: 0,
      binding: 12,
      sample_type: 'sint',
      format: 'rg32sint',
    },
    {
      hash: '0x1111222233334444',
      stage: 'compute',
      group: 1,
      binding: 12,
      sample_type: 'uint',
      format: 'r32uint',
    },
  ]);

  rec.clear();
  assert.equal(rec.size, 0);
  assert.equal(rec.toJson(), '{"version": 1, "hints": []}\n');
});

test('SampleTypeHintsRecorder enforces kMax = 4096 cap', () => {
  assert.equal(MAX_SAMPLE_TYPE_HINTS, 4096);
  const rec = new SampleTypeHintsRecorder();
  for (let i = 0; i < MAX_SAMPLE_TYPE_HINTS + 32; i += 1) {
    const ok = rec.note('0x0102030405060708', 'compute', 0, i, 'r32uint');
    assert.equal(ok, i < MAX_SAMPLE_TYPE_HINTS);
  }
  assert.equal(rec.size, MAX_SAMPLE_TYPE_HINTS);
});

test('noteFromBindGroup keys slots in pack numbering: group-0 fragment from 128, one stage per slot, zero-alloc fast path', () => {
  const rec = createSampleTypeHints();
  // Fast path: null or empty dummies returns 0 immediately without calling note().
  let noteCalls = 0;
  const origNote = rec.note.bind(rec);
  rec.note = (...args) => {
    noteCalls += 1;
    return origNote(...args);
  };
  assert.equal(rec.noteFromBindGroup(null, 0, { isCompute: true, csHash: '0x1' }), 0);
  assert.equal(rec.noteFromBindGroup([], 0, { isCompute: true, csHash: '0x1' }), 0);
  assert.equal(noteCalls, 0);

  // Render group 0: bindings below 128 belong to the vertex stage, 128 and up to the fragment stage,
  // both kept as the pack's binding (no shift subtracted, no slot under both stages).
  const g0Dummies = [
    { binding: 3, format: 'r32uint', sampleType: 'uint' },
    { binding: 129, format: 'rg32uint', sampleType: 'uint' },
    { binding: 159, format: 'rgba8sint', sampleType: 'sint' },
  ];
  const renderStages = {
    isCompute: false,
    vsHash: '0xaaaaaaaaaaaaaaaa',
    fsHash: '0xbbbbbbbbbbbbbbbb',
  };
  assert.equal(rec.noteFromBindGroup(g0Dummies, 0, renderStages), 3);
  // A fragment-only slot of a pipeline without a fragment stage records nothing.
  assert.equal(
    rec.noteFromBindGroup([{ binding: 140, format: 'r32uint', sampleType: 'uint' }], 0, {
      isCompute: false,
      vsHash: '0xdddddddddddddddd',
    }),
    0
  );
  // Compute: binding kept as-is in any group (a legacy shift field is ignored).
  assert.equal(
    rec.noteFromBindGroup([{ binding: 2, format: 'r32uint', sampleType: 'uint' }], 1, {
      isCompute: true,
      csHash: '0xcccccccccccccccc',
      csGroup0Shift: 10,
    }),
    1
  );

  assert.deepEqual(rec.toArray(), [
    { hash: '0xaaaaaaaaaaaaaaaa', stage: 'vertex', group: 0, binding: 3, sample_type: 'uint', format: 'r32uint' },
    { hash: '0xbbbbbbbbbbbbbbbb', stage: 'fragment', group: 0, binding: 129, sample_type: 'uint', format: 'rg32uint' },
    { hash: '0xbbbbbbbbbbbbbbbb', stage: 'fragment', group: 0, binding: 159, sample_type: 'sint', format: 'rgba8sint' },
    { hash: '0xcccccccccccccccc', stage: 'compute', group: 1, binding: 2, sample_type: 'uint', format: 'r32uint' },
  ]);
});

function makeMockDevice() {
  let nextId = 1;
  return {
    features: new Set(),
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
        destroy() {},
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
    view.setUint8(o + 8, e.kind); // 2 = texture
    view.setUint8(o + 9, e.subtype ?? 0); // 0 = float
    view.setUint8(o + 10, e.dim ?? 2); // 2 = 2d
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
    view.setUint32(o + 4, e.type, true); // 1 = TEXTURE_VIEW
    view.setUint32(o + 8, e.resourceId, true);
  }
  return view;
}

test('explicit CreateBindGroup2 records sampleTypeDummies on integer mismatch (null when clean) and auto-layout remap records WGSL binding', () => {
  const device = makeMockDevice();
  const intTex = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rg32uint',
    usage: 0x04, // TEXTURE_BINDING
  });
  const sintTex = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'r32sint',
    usage: 0x04,
  });
  const floatTex = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });

  const processor = {
    device,
    textures: new Map([
      [10, intTex],
      [11, floatTex],
      [12, sintTex],
    ]),
    _textureMeta: new Map([
      [10, { format: 'rg32uint', usage: 0x04, dimension: '2d', width: 16, height: 16, depthOrArrayLayers: 1, sampleCount: 1 }],
      [11, { format: 'rgba8unorm', usage: 0x04, dimension: '2d', width: 16, height: 16, depthOrArrayLayers: 1, sampleCount: 1 }],
      [12, { format: 'r32sint', usage: 0x04, dimension: '2d', width: 16, height: 16, depthOrArrayLayers: 1, sampleCount: 1 }],
    ]),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map(),
    _pipelineMeta: new Map(),
    _bindGroupMeta: new Map(),
    _recordOpValidationError() {},
  };

  const rsHandler = new renderStateMod.RenderStatePackets(processor, {});

  // Layout 1: binding 7 = texture_2d<f32>, binding 8 = texture_2d<f32>.
  const bglView = buildCreateBindGroupLayoutPacket(1, [
    { binding: 7, kind: 2, subtype: 0, dim: 2 },
    { binding: 8, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  // Clean bind group (only float textures) -> sampleTypeDummies MUST be null (zero-alloc).
  const cleanBgView = buildCreateBindGroup2Packet(100, 1, [
    { binding: 7, type: 1, resourceId: 11 },
    { binding: 8, type: 1, resourceId: 11 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, cleanBgView, 0, cleanBgView.byteLength), true);
  const cleanDesc = rsHandler.bindGroupDescriptors.get(100);
  assert.equal(cleanDesc.sampleTypeDummies, null);

  // Integer-mismatched bind group -> records binding 7 (rg32uint -> uint) and binding 8 (r32sint -> sint).
  const intBgView = buildCreateBindGroup2Packet(101, 1, [
    { binding: 7, type: 1, resourceId: 10 },
    { binding: 8, type: 1, resourceId: 12 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, intBgView, 0, intBgView.byteLength), true);
  const intDesc = rsHandler.bindGroupDescriptors.get(101);
  assert.deepEqual(intDesc.sampleTypeDummies, [
    { binding: 7, format: 'rg32uint', sampleType: 'uint' },
    { binding: 8, format: 'r32sint', sampleType: 'sint' },
  ]);

  // Auto-layout group 0 remap: WGSL declares texture_2d<f32> at binding 12 (different from title's binding 7!).
  const autoBgl = { id: 999 };
  const fakeComputePipeline = {
    layout: 'auto',
    getBindGroupLayout(g) {
      return g === 0 ? autoBgl : null;
    },
  };
  const wgslBindings = [
    { binding: 12, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
  ];
  const remapRes = bindGroupCodec.getOrCreateRemappedBindGroup(
    rsHandler,
    true,
    55,
    fakeComputePipeline,
    wgslBindings,
    101,
    intDesc,
    null
  );
  assert.equal(remapRes.status, 'ok');
  assert.ok(remapRes.bindGroup);
  // Remapped bind group records WGSL binding 12 (NOT title binding 7!).
  assert.deepEqual(remapRes.bindGroup._sampleTypeDummies, [
    { binding: 12, format: 'rg32uint', sampleType: 'uint' },
  ]);
  assert.deepEqual(remapRes.bindGroup._aliasDesc.sampleTypeDummies, [
    { binding: 12, format: 'rg32uint', sampleType: 'uint' },
  ]);

  // When an already-hinted uint slot ALSO exists in the same auto-layout pipeline, it must claim
  // the real rg32uint view and not be stolen by an earlier float texture slot.
  const mixedWgslBindings = [
    { binding: 0, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
    { binding: 1, kind: 'texture', sampleType: 'uint', viewDimension: '2d', multisampled: false },
  ];
  const singleUintBgView = buildCreateBindGroup2Packet(102, 1, [
    { binding: 7, type: 1, resourceId: 10 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, singleUintBgView, 0, singleUintBgView.byteLength), true);
  const singleUintDesc = rsHandler.bindGroupDescriptors.get(102);
  const mixedRemap = bindGroupCodec.getOrCreateRemappedBindGroup(
    rsHandler,
    true,
    56,
    fakeComputePipeline,
    mixedWgslBindings,
    102,
    singleUintDesc,
    null
  );
  assert.equal(mixedRemap.status, 'ok');
  assert.equal(mixedRemap.bindGroup._sampleTypeDummies, undefined);
});

test('wgpu_pass_dispatch records sample-type hints on explicit render/compute draws, auto-layout remaps, and flows through buildGpuTelemetrySnapshot', () => {
  const dispatcher = new passDispatchMod.WgpuPassDispatch();
  const device = makeMockDevice();
  const processor = {
    device,
    textures: new Map(),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map([
      [1, { resolvedHash: '0x1111000011110001', group0Shift: 2 }],
      [2, { resolvedHash: '0x2222000022220002', group0Shift: 0 }],
      [3, { resolvedHash: '0x3333000033330003', group0Shift: 0 }],
    ]),
    _pipelineMeta: new Map([
      [10, { id: 10, vsShaderId: 1, fsShaderId: 2 }],
    ]),
    _activePassState: {
      bindGroups: [null, null, null, null],
    },
    _presentState: {
      activeGroupBindGroups: [null, null, null, null],
      activeGroupDescs: [null, null, null, null],
      activeGroupIds: [0, 0, 0, 0],
      autoLayoutBoundGroupsMask: 0,
      specializedActiveKey: null,
    },
    getStats() {
      return { frameCount: 1, drawCalls: 2, computeDispatches: 1 };
    },
  };

  const rsHandler = new renderStateMod.RenderStatePackets(processor, {});
  processor._renderStatePackets = rsHandler;
  rsHandler.computePipelineMeta.set(20, { id: 20, csId: 3, autoLayoutRemap: true });

  // 1) Explicit render draw with group 0 sampleTypeDummies (binding 5 -> VS 5, binding 133 -> FS 133).
  const explicitBg = { id: 500 };
  const explicitDesc = {
    id: 500,
    sampleTypeDummies: [
      { binding: 5, format: 'rg32uint', sampleType: 'uint' },
      { binding: 133, format: 'rg32uint', sampleType: 'uint' },
    ],
  };
  rsHandler.bindGroupDescriptors.set(500, explicitDesc);
  processor._presentState.activeGroupBindGroups[0] = explicitBg;
  processor._presentState.activeGroupDescs[0] = explicitDesc;
  processor._presentState.activeGroupIds[0] = 500;
  processor._activePassState.bindGroups[0] = explicitBg;

  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 10, rsHandler);

  // 2) Auto-layout compute dispatch: raw desc has title binding 7, remapped BG has WGSL binding 12.
  const remappedBg = {
    id: 600,
    _remappedForPipeline: { id: 20 },
    _aliasDesc: { id: 500 },
    _sampleTypeDummies: [{ binding: 12, format: 'r32sint', sampleType: 'sint' }],
  };
  processor._presentState.activeGroupBindGroups[0] = remappedBg;
  processor._presentState.activeGroupDescs[0] = explicitDesc; // title's binding 5 MUST be ignored!
  processor._activePassState.bindGroups[0] = remappedBg;

  dispatcher._noteSampleTypeHintsForActivePass(processor, true, 20, rsHandler);

  const telemetry = rsHandler.getTelemetry();
  assert.equal(telemetry.sampleTypeHintsCount, 3);
  assert.deepEqual(telemetry.sampleTypeHints, [
    {
      hash: '0x1111000011110001',
      stage: 'vertex',
      group: 0,
      binding: 5,
      sample_type: 'uint',
      format: 'rg32uint',
    },
    {
      hash: '0x2222000022220002',
      stage: 'fragment',
      group: 0,
      binding: 133,
      sample_type: 'uint',
      format: 'rg32uint',
    },
    {
      hash: '0x3333000033330003',
      stage: 'compute',
      group: 0,
      binding: 12,
      sample_type: 'sint',
      format: 'r32sint',
    },
  ]);

  // Verify wgpu_worker.buildGpuTelemetrySnapshot forwards sampleTypeHintsCount + sampleTypeHints
  // onto renderStateDiagnostics while keeping renderStateStats 4-key contract intact.
  const snap = wgpuWorkerMod.buildGpuTelemetrySnapshot(processor, { timestamp: 123 });
  assert.deepEqual(Object.keys(snap.renderStateStats).sort(), [
    'autoLayoutFallbacks',
    'bindGroupKindMismatches',
    'computeDispatchCount',
    'computePipelineCount',
  ]);
  assert.equal(snap.renderStateDiagnostics.sampleTypeHintsCount, 3);
  assert.deepEqual(snap.renderStateDiagnostics.sampleTypeHints, telemetry.sampleTypeHints);
});

test('wgpu_pass_dispatch records sampleTypeDummies on aliased compute/render bind groups (_aliasDesc set, _remappedForPipeline falsy)', () => {
  const dispatcher = new passDispatchMod.WgpuPassDispatch();
  const device = makeMockDevice();
  const processor = {
    device,
    textures: new Map(),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map([
      [10, { resolvedHash: '0xaaaa0000aaaa0010', group0Shift: 0 }],
      [11, { resolvedHash: '0xbbbb0000bbbb0011', group0Shift: 0 }],
      [12, { resolvedHash: '0xcccc0000cccc0012', group0Shift: 0 }],
    ]),
    _pipelineMeta: new Map([
      [30, { id: 30, vsShaderId: 11, fsShaderId: 12 }],
    ]),
    _activePassState: {
      bindGroups: [null, null, null, null],
    },
    _presentState: {
      activeGroupBindGroups: [null, null, null, null],
      activeGroupDescs: [null, null, null, null],
      activeGroupIds: [0, 0, 0, 0],
      autoLayoutBoundGroupsMask: 0,
      specializedActiveKey: null,
    },
  };

  const rsHandler = new renderStateMod.RenderStatePackets(processor, {});
  processor._renderStatePackets = rsHandler;
  rsHandler.computePipelineMeta.set(40, { id: 40, csId: 10, autoLayoutRemap: false });

  // Case 1: Aliased compute bind group (bg._aliasDesc set by PassAliasResolver, _remappedForPipeline falsy,
  // bg._sampleTypeDummies undefined) -> MUST fall back to desc.sampleTypeDummies!
  const aliasedComputeBg = {
    id: 700,
    _aliasDesc: { id: 700, entries: [] },
  };
  const computeDesc = {
    id: 700,
    sampleTypeDummies: [{ binding: 9, format: 'rg32uint', sampleType: 'uint' }],
  };
  rsHandler.bindGroupDescriptors.set(700, computeDesc);
  processor._presentState.activeGroupBindGroups[0] = aliasedComputeBg;
  processor._presentState.activeGroupDescs[0] = computeDesc;
  processor._presentState.activeGroupIds[0] = 700;
  processor._activePassState.bindGroups[0] = aliasedComputeBg;

  dispatcher._noteSampleTypeHintsForActivePass(processor, true, 40, rsHandler);

  // Case 2: Aliased compute bind group where _aliasDesc itself carries sampleTypeDummies (group 1).
  const aliasedWithOwnDummiesBg = {
    id: 701,
    _aliasDesc: {
      id: 701,
      sampleTypeDummies: [{ binding: 3, format: 'r32sint', sampleType: 'sint' }],
    },
  };
  processor._presentState.activeGroupBindGroups[1] = aliasedWithOwnDummiesBg;
  processor._presentState.activeGroupDescs[1] = { id: 701, sampleTypeDummies: null };
  processor._presentState.activeGroupIds[1] = 701;
  processor._activePassState.bindGroups[1] = aliasedWithOwnDummiesBg;

  dispatcher._noteSampleTypeHintsForActivePass(processor, true, 40, rsHandler);

  // Case 3: Aliased render bind group (bg._aliasDesc set, _remappedForPipeline falsy) -> records VS + FS slots.
  const aliasedRenderBg = {
    id: 702,
    _aliasDesc: { id: 702, entries: [] },
  };
  const renderDesc = {
    id: 702,
    sampleTypeDummies: [
      { binding: 4, format: 'rgba16uint', sampleType: 'uint' },
      { binding: 132, format: 'rgba16uint', sampleType: 'uint' },
    ],
  };
  rsHandler.bindGroupDescriptors.set(702, renderDesc);
  processor._presentState.activeGroupBindGroups = [aliasedRenderBg, null, null, null];
  processor._presentState.activeGroupDescs = [renderDesc, null, null, null];
  processor._presentState.activeGroupIds = [702, 0, 0, 0];
  processor._activePassState.bindGroups = [aliasedRenderBg, null, null, null];

  dispatcher._noteSampleTypeHintsForActivePass(processor, false, 30, rsHandler);

  // Case 4: Remapped bind group (_remappedForPipeline truthy) with NO _sampleTypeDummies MUST STILL ignore raw desc!
  const cleanRemappedBg = {
    id: 703,
    _remappedForPipeline: { id: 40 },
    _aliasDesc: { id: 703 },
  };
  processor._presentState.activeGroupBindGroups = [cleanRemappedBg, null, null, null];
  processor._presentState.activeGroupDescs = [
    { id: 703, sampleTypeDummies: [{ binding: 99, format: 'r32uint', sampleType: 'uint' }] },
    null,
    null,
    null,
  ];
  processor._presentState.activeGroupIds = [703, 0, 0, 0];
  processor._activePassState.bindGroups = [cleanRemappedBg, null, null, null];

  dispatcher._noteSampleTypeHintsForActivePass(processor, true, 40, rsHandler);

  const telemetry = rsHandler.getTelemetry();
  assert.equal(telemetry.sampleTypeHintsCount, 4);
  assert.deepEqual(telemetry.sampleTypeHints, [
    {
      hash: '0xaaaa0000aaaa0010',
      stage: 'compute',
      group: 0,
      binding: 9,
      sample_type: 'uint',
      format: 'rg32uint',
    },
    {
      hash: '0xaaaa0000aaaa0010',
      stage: 'compute',
      group: 1,
      binding: 3,
      sample_type: 'sint',
      format: 'r32sint',
    },
    {
      hash: '0xbbbb0000bbbb0011',
      stage: 'vertex',
      group: 0,
      binding: 4,
      sample_type: 'uint',
      format: 'rgba16uint',
    },
    {
      hash: '0xcccc0000cccc0012',
      stage: 'fragment',
      group: 0,
      binding: 132,
      sample_type: 'uint',
      format: 'rgba16uint',
    },
  ]);
});

test('bind group creation records hints for the pipelines on its layout, before any draw (#2419)', () => {
  const device = makeMockDevice();
  const texMeta = (format) => ({ format, usage: 0x04, dimension: '2d', width: 16, height: 16, depthOrArrayLayers: 1, sampleCount: 1 });
  const mkTex = (format) =>
    device.createTexture({ size: { width: 16, height: 16, depthOrArrayLayers: 1 }, format, usage: 0x04 });
  const processor = {
    device,
    textures: new Map([
      [10, mkTex('rg32uint')],
      [12, mkTex('r32sint')],
    ]),
    _textureMeta: new Map([
      [10, texMeta('rg32uint')],
      [12, texMeta('r32sint')],
    ]),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map([
      [1, { requestedHash: '0x1111000011110001', source: 'pack' }],
      [2, { requestedHash: '0x2222000022220002', source: 'pack' }],
      [3, { requestedHash: '0x3333000033330003', source: 'pack' }],
    ]),
    _pipelineMeta: new Map(),
    _bindGroupMeta: new Map(),
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, {});

  // One bind group layout (vertex texture at 3, fragment texture at 129), used by a render and a compute
  // pipeline layout.
  const bglView = buildCreateBindGroupLayoutPacket(1, [
    { binding: 3, kind: 2, subtype: 0, dim: 2 },
    { binding: 129, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.pipelineLayoutMeta.set(5, { groupBglIds: [1] });
  rsHandler.pipelineLayoutMeta.set(6, { groupBglIds: [1] });
  const pipelineHeader = (words) => {
    const v = new DataView(new ArrayBuffer(16));
    words.forEach((w, i) => v.setUint32(i * 4, w, true));
    return v;
  };

  // Render pipeline 50 (vs 1, fs 2, layout 5) registers before its bind groups exist.
  rsHandler._noteSampleTypeHintPipeline(pipelineHeader([50, 1, 2, 5]), 0, false);
  assert.equal(rsHandler.sampleTypeHints.size, 0);

  const bgView = buildCreateBindGroup2Packet(101, 1, [
    { binding: 3, type: 1, resourceId: 10 },
    { binding: 129, type: 1, resourceId: 12 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
    { hash: '0x1111000011110001', stage: 'vertex', group: 0, binding: 3, sample_type: 'uint', format: 'rg32uint' },
    { hash: '0x2222000022220002', stage: 'fragment', group: 0, binding: 129, sample_type: 'sint', format: 'r32sint' },
  ]);

  // A compute pipeline created later on the same layout picks up the layout's dummies.
  rsHandler._noteSampleTypeHintPipeline(pipelineHeader([60, 3, 6]), 0, true);
  // The same bind group again adds nothing.
  const bgView2 = buildCreateBindGroup2Packet(102, 1, [
    { binding: 3, type: 1, resourceId: 10 },
    { binding: 129, type: 1, resourceId: 12 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgView2, 0, bgView2.byteLength), true);
  const telemetry = rsHandler.getTelemetry();
  assert.equal(telemetry.sampleTypeHintsCount, 4);
  assert.deepEqual(telemetry.sampleTypeHints.slice(2), [
    { hash: '0x3333000033330003', stage: 'compute', group: 0, binding: 3, sample_type: 'uint', format: 'rg32uint' },
    { hash: '0x3333000033330003', stage: 'compute', group: 0, binding: 129, sample_type: 'sint', format: 'r32sint' },
  ]);
});
