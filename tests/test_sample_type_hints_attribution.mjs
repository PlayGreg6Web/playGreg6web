import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const remapPickerMod = require('../web/workers/bind_group_remap_picker.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');

const { createSampleTypeHints } = sampleTypeHintsMod;

const H_VS_A = '0xaaaa000000148791';
const H_FS_A = '0xbbbb000000148791';
const H_VS_B = '0xaaaa000000148555';
const H_FS_B = '0xbbbb000000148555';
const H_VS_DUAL = '0xaaaa000000149999';
const H_FS_DUAL = '0xbbbb000000149999';

function makeMockDevice(options = {}) {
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
          if (options.failCreateViewForFormats && options.failCreateViewForFormats.has(desc.format)) {
            throw new Error(`simulated createView failure for ${desc.format}`);
          }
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
    view.setUint8(o + 9, e.subtype ?? 0); // 0=float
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

function buildPipelineHeader(words) {
  const v = new DataView(new ArrayBuffer(16));
  for (let i = 0; i < words.length; i += 1) {
    v.setUint32(i * 4, words[i], true);
  }
  return v;
}

function makeHarness(textureSpecs, options = {}) {
  const device = makeMockDevice(options.deviceOptions || {});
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
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, options.rsOptions || {});
  processor._renderStatePackets = rsHandler;
  return { device, processor, rsHandler };
}

test('shared BGL: Pipeline B binding rgba8unorm/bc7-rgba-unorm does NOT poison Pipeline A binding r16uint/rgba8uint (both draw orders)', () => {
  // Ordering 1: Pipeline B creates float/BC bind group BEFORE Pipeline A draws with r16uint/rgba8uint.
  {
    const { processor, rsHandler } = makeHarness([
      [10, { format: 'r16uint' }],
      [11, { format: 'rgba8uint' }],
      [12, { format: 'rgba8unorm' }],
      [13, { format: 'bc7-rgba-unorm' }],
    ]);
    const dispatcher = new passDispatchMod.WgpuPassDispatch();

    const bglView = buildCreateBindGroupLayoutPacket(42, [
      { binding: 130, kind: 2, subtype: 0, dim: 2 },
      { binding: 131, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    rsHandler.sampleTypeHints.notePipelineLayout([42], { isCompute: false, vsHash: H_VS_A, fsHash: H_FS_A });
    rsHandler.sampleTypeHints.notePipelineLayout([42], { isCompute: false, vsHash: H_VS_B, fsHash: H_FS_B });

    // Pipeline B binds float + BC on shared BGL 42 first.
    const bgFloat = buildCreateBindGroup2Packet(200, 42, [
      { binding: 130, type: 1, resourceId: 12 },
      { binding: 131, type: 1, resourceId: 13 },
    ]);
    assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);

    // Pipeline A creates its r16uint + rgba8uint bind group on the SAME shared BGL 42.
    const bgInt = buildCreateBindGroup2Packet(201, 42, [
      { binding: 130, type: 1, resourceId: 10 },
      { binding: 131, type: 1, resourceId: 11 },
    ]);
    assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);

    // Speculative BGL fan-out did NOT poison Pipeline B!
    assert.equal(rsHandler.sampleTypeHints.size, 0);

    // Now Pipeline A ACTUALLY DRAWS with bgInt -> direct draw-time attribution MUST succeed!
    processor.shaderModules.set(1, { resolvedHash: H_VS_A });
    processor.shaderModules.set(2, { resolvedHash: H_FS_A });
    processor._pipelineMeta.set(148791, { id: 148791, vsShaderId: 1, fsShaderId: 2 });
    const bgIntObj = processor.bindGroups.get(201);
    const bgIntDesc = rsHandler.bindGroupDescriptors.get(201);
    processor._presentState.activeGroupBindGroups[0] = bgIntObj;
    processor._presentState.activeGroupDescs[0] = bgIntDesc;
    processor._presentState.activeGroupIds[0] = 201;
    processor._activePassState.bindGroups[0] = bgIntObj;

    dispatcher._noteSampleTypeHintsForActivePass(processor, false, 148791, rsHandler);

    // Pipeline A's hints MUST be kept, Pipeline B MUST NOT be poisoned, and Pipeline A MUST NOT be in nonIntegerSlots!
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 130, sample_type: 'uint', format: 'r16uint' },
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 131, sample_type: 'uint', format: 'rgba8uint' },
    ]);
    const nonIntHashes = rsHandler.sampleTypeHints.getNonIntegerSlots().map((s) => s.hash);
    assert.equal(nonIntHashes.includes(H_FS_A), false, 'Pipeline A must not appear in nonIntegerSlots');
    assert.equal(nonIntHashes.includes(H_FS_B), true, 'Pipeline B non-integer slots stay tracked');
  }

  // Ordering 2: Pipeline A draws FIRST with r16uint/rgba8uint, THEN Pipeline B creates float/BC BG on shared BGL 42.
  {
    const { rsHandler } = makeHarness([
      [10, { format: 'r16uint' }],
      [11, { format: 'rgba8uint' }],
      [12, { format: 'rgba8unorm' }],
      [13, { format: 'bc7-rgba-unorm' }],
    ]);

    const bglView = buildCreateBindGroupLayoutPacket(42, [
      { binding: 130, kind: 2, subtype: 0, dim: 2 },
      { binding: 131, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    rsHandler.sampleTypeHints.notePipelineLayout([42], { isCompute: false, vsHash: H_VS_A, fsHash: H_FS_A });
    rsHandler.sampleTypeHints.notePipelineLayout([42], { isCompute: false, vsHash: H_VS_B, fsHash: H_FS_B });

    const bgInt = buildCreateBindGroup2Packet(210, 42, [
      { binding: 130, type: 1, resourceId: 10 },
      { binding: 131, type: 1, resourceId: 11 },
    ]);
    assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);
    const bgIntDesc = rsHandler.bindGroupDescriptors.get(210);

    // Direct draw-time confirmation for Pipeline A (promotes speculative hints to confirmed).
    rsHandler.sampleTypeHints.noteFromBindGroup(bgIntDesc.sampleTypeDummies, 0, {
      isCompute: false,
      vsHash: H_VS_A,
      fsHash: H_FS_A,
    });

    // Later, Pipeline B creates a float/BC bind group on shared BGL 42.
    const bgFloat = buildCreateBindGroup2Packet(211, 42, [
      { binding: 130, type: 1, resourceId: 12 },
      { binding: 131, type: 1, resourceId: 13 },
    ]);
    assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);

    // Pipeline B's speculative hints are demoted, while Pipeline A's confirmed hints remain intact!
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 130, sample_type: 'uint', format: 'r16uint' },
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 131, sample_type: 'uint', format: 'rgba8uint' },
    ]);
    assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
      { hash: H_FS_B, stage: 'fragment', group: 0, binding: 130, format: 'rgba8unorm' },
      { hash: H_FS_B, stage: 'fragment', group: 0, binding: 131, format: 'bc7-rgba-unorm' },
    ]);
  }

  // Ordering 3: Float BG created BEFORE Pipeline A calls notePipelineLayout (pendingNonInt pre-populated).
  {
    const { rsHandler } = makeHarness([
      [10, { format: 'r16uint' }],
      [12, { format: 'rgba8unorm' }],
    ]);

    const bglView = buildCreateBindGroupLayoutPacket(43, [
      { binding: 130, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    // Float BG created before any pipeline registers -> populates _layoutNonInteger.
    const bgFloat = buildCreateBindGroup2Packet(220, 43, [{ binding: 130, type: 1, resourceId: 12 }]);
    assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);

    // Pipelines register later.
    rsHandler.sampleTypeHints.notePipelineLayout([43], { isCompute: false, vsHash: H_VS_A, fsHash: H_FS_A });
    rsHandler.sampleTypeHints.notePipelineLayout([43], { isCompute: false, vsHash: H_VS_B, fsHash: H_FS_B });

    // Pipeline A draws with r16uint -> must NOT be pre-blocked by shared BGL pendingNonInt!
    assert.equal(
      rsHandler.sampleTypeHints.noteFromBindGroup(
        [{ binding: 130, format: 'r16uint', sampleType: 'uint' }],
        0,
        { isCompute: false, vsHash: H_VS_A, fsHash: H_FS_A }
      ),
      1
    );
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 130, sample_type: 'uint', format: 'r16uint' },
    ]);
    assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
      { hash: H_FS_B, stage: 'fragment', group: 0, binding: 130, format: 'rgba8unorm' },
    ]);
  }
});

test('single dual-use shader hash receiving BOTH r16uint and rgba8unorm at the same binding on a shared BGL is still demoted and blocked', () => {
  const { processor, rsHandler } = makeHarness([
    [10, { format: 'r16uint' }],
    [12, { format: 'rgba8unorm' }],
  ]);

  const bglView = buildCreateBindGroupLayoutPacket(50, [
    { binding: 130, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  rsHandler.pipelineLayoutMeta.set(500, { groupBglIds: [50], requiredGroupsMask: 1 });
  processor.shaderModules.set(1, { resolvedHash: H_VS_A });
  processor.shaderModules.set(2, { resolvedHash: H_FS_A });
  processor.shaderModules.set(3, { resolvedHash: H_VS_DUAL });
  processor.shaderModules.set(4, { resolvedHash: H_FS_DUAL });
  processor._pipelineMeta.set(1001, { id: 1001, vsShaderId: 1, fsShaderId: 2, layoutId: 500 });
  processor._pipelineMeta.set(1002, { id: 1002, vsShaderId: 3, fsShaderId: 4, layoutId: 500 });

  rsHandler.sampleTypeHints.notePipelineLayout([50], { isCompute: false, vsHash: H_VS_A, fsHash: H_FS_A });
  rsHandler.sampleTypeHints.notePipelineLayout([50], { isCompute: false, vsHash: H_VS_DUAL, fsHash: H_FS_DUAL });

  const bgInt = buildCreateBindGroup2Packet(300, 50, [{ binding: 130, type: 1, resourceId: 10 }]);
  const bgFloat = buildCreateBindGroup2Packet(301, 50, [{ binding: 130, type: 1, resourceId: 12 }]);
  assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);
  assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);

  const bgIntDesc = rsHandler.bindGroupDescriptors.get(300);
  const bgFloatDesc = rsHandler.bindGroupDescriptors.get(301);
  assert.deepEqual(bgFloatDesc.sampleTypeNonIntegers, [{ binding: 130, format: 'rgba8unorm' }]);

  // Both Pipeline A and Dual Pipeline draw with bgInt first.
  rsHandler.sampleTypeHints.noteFromBindGroup(bgIntDesc.sampleTypeDummies, 0, {
    isCompute: false,
    vsHash: H_VS_A,
    fsHash: H_FS_A,
  });
  rsHandler.sampleTypeHints.noteFromBindGroup(bgIntDesc.sampleTypeDummies, 0, {
    isCompute: false,
    vsHash: H_VS_DUAL,
    fsHash: H_FS_DUAL,
  });
  assert.equal(rsHandler.sampleTypeHints.size, 2);

  // Now ONLY Dual Pipeline (1002) draws with bgFloat (rgba8unorm) via pass command flush!
  processor._passCommands = [
    { type: 'setPipeline', pipelineId: 1002 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 301, bindGroupDesc: bgFloatDesc, offsets: [] },
    },
    { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
  ];
  rsHandler._preparePassCommandsForFlush();

  // Dual Pipeline's hint MUST be demoted and blocked on retry, while Pipeline A stays intact!
  assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
    { hash: H_FS_A, stage: 'fragment', group: 0, binding: 130, sample_type: 'uint', format: 'r16uint' },
  ]);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_FS_DUAL, stage: 'fragment', group: 0, binding: 130, format: 'rgba8unorm' },
  ]);
  assert.equal(
    rsHandler.sampleTypeHints.noteFromBindGroup(bgIntDesc.sampleTypeDummies, 0, {
      isCompute: false,
      vsHash: H_VS_DUAL,
      fsHash: H_FS_DUAL,
    }),
    0,
    'Dual-use shader must stay permanently blocked after direct non-integer draw'
  );
});

test('autoLayoutRemap: captures r16uint/rgba8uint sample_type_mismatch hints even when r.isDummy === true, while skipping resourceId === 0 null dummies', () => {
  // 1) End-to-end through CreateBindGroup2 when createView fails on r16uint/rgba8uint (causing descEntry.isDummy === true).
  {
    const { rsHandler } = makeHarness(
      [
        [10, { format: 'r16uint' }],
        [11, { format: 'rgba8uint' }],
      ],
      { deviceOptions: { failCreateViewForFormats: new Set(['r16uint', 'rgba8uint']) } }
    );

    const bglView = buildCreateBindGroupLayoutPacket(60, [
      { binding: 0, kind: 2, subtype: 0, dim: 2 },
      { binding: 1, kind: 2, subtype: 0, dim: 2 },
      { binding: 2, kind: 2, subtype: 0, dim: 2 }, // null resourceId === 0
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    const bgView = buildCreateBindGroup2Packet(400, 60, [
      { binding: 0, type: 1, resourceId: 10 },
      { binding: 1, type: 1, resourceId: 11 },
      { binding: 2, type: 1, resourceId: 0 }, // true null dummy
    ]);
    assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgView, 0, bgView.byteLength), true);

    const desc = rsHandler.bindGroupDescriptors.get(400);
    assert.equal(desc.resources[0].isDummy, true, 'r16uint entry became isDummy when createView failed');
    assert.equal(desc.resources[0].sampleTypeMismatch, true);
    assert.equal(desc.resources[0].sampleTypeMismatchFormat, 'r16uint');
    assert.equal(desc.resources[0].sampleTypeMismatchType, 'uint');
    assert.equal(desc.resources[1].isDummy, true, 'rgba8uint entry became isDummy when createView failed');
    assert.equal(desc.resources[1].sampleTypeMismatch, true);
    assert.equal(desc.resources[2].isDummy, true);
    assert.equal(desc.resources[2].sampleTypeMismatch, undefined);

    const autoBgl = { id: 901 };
    const fakeRenderPipeline = {
      layout: 'auto',
      getBindGroupLayout(g) {
        return g === 0 ? autoBgl : null;
      },
    };
    const wgslBindings = [
      { binding: 130, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
      { binding: 131, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
      { binding: 132, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
    ];
    const remapRes = bindGroupCodec.getOrCreateRemappedBindGroup(
      rsHandler,
      false,
      148791,
      fakeRenderPipeline,
      wgslBindings,
      400,
      desc,
      null
    );
    assert.equal(remapRes.status, 'ok');
    assert.ok(remapRes.bindGroup);
    assert.deepEqual(remapRes.bindGroup._sampleTypeDummies, [
      { binding: 130, format: 'r16uint', sampleType: 'uint' },
      { binding: 131, format: 'rgba8uint', sampleType: 'uint' },
    ]);
    assert.deepEqual(remapRes.bindGroup._aliasDesc.sampleTypeDummies, [
      { binding: 130, format: 'r16uint', sampleType: 'uint' },
      { binding: 131, format: 'rgba8uint', sampleType: 'uint' },
    ]);
  }

  // 2) Direct unit test on collectRemapSampleTypeDummies: isDummy=true sampleTypeMismatch captured, null resourceId=0 skipped.
  {
    const dummyView = { kind: 'GPUTextureView', id: 1, viewDesc: { dimension: '2d' } };
    const dummyFloatBindings = [
      { binding: 140, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
      { binding: 141, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
      { binding: 142, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
    ];
    const available = [
      // True null dummy (resourceId === 0 / planeTextureId === 0) MUST be skipped even if it has a stray format.
      {
        binding: 140,
        kind: 'texture',
        resource: dummyView,
        isDummy: true,
        planeTextureId: 0,
        textureFormat: 'r16uint',
        viewDimension: '2d',
        multisampled: false,
      },
      // True missing-resource dummy without mismatch metadata MUST be skipped.
      {
        binding: 141,
        kind: 'texture',
        resource: dummyView,
        isDummy: true,
        viewDimension: '2d',
        multisampled: false,
      },
      // Sample-type mismatch dummy (r.isDummy === true, sampleTypeMismatch === true) MUST be captured!
      {
        binding: 142,
        kind: 'texture',
        resource: dummyView,
        isDummy: true,
        sampleTypeMismatch: true,
        sampleTypeMismatchFormat: 'rgba8uint',
        sampleTypeMismatchType: 'uint',
        textureFormat: 'rgba8uint',
        planeTextureId: 77,
        viewDimension: '2d',
        multisampled: false,
      },
    ];
    const used = new Set();
    const collected = remapPickerMod.collectRemapSampleTypeDummies(
      {},
      dummyFloatBindings,
      available,
      used,
      true
    );
    assert.deepEqual(collected, [
      { binding: 142, format: 'rgba8uint', sampleType: 'uint' },
    ]);
  }
});

test('_noteSampleTypeHintPipeline forwards non-default fsGroup0Shift from layoutMeta, pipelineMeta, and fs shader module', () => {
  // 1) Non-default fsGroup0Shift on pipelineLayoutMeta (e.g. 64 instead of default 128).
  {
    const { processor, rsHandler } = makeHarness([
      [10, { format: 'r16uint' }],
      [11, { format: 'rgba8uint' }],
    ]);
    const bglView = buildCreateBindGroupLayoutPacket(70, [
      { binding: 5, kind: 2, subtype: 0, dim: 2 },
      { binding: 70, kind: 2, subtype: 0, dim: 2 }, // >= 64 (fragment), < 128 (would misroute to vertex if shift dropped!)
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
    processor.shaderModules.set(1, { requestedHash: H_VS_A });
    processor.shaderModules.set(2, { requestedHash: H_FS_A });
    rsHandler.pipelineLayoutMeta.set(700, { groupBglIds: [70], fsGroup0Shift: 64 });

    rsHandler._noteSampleTypeHintPipeline(buildPipelineHeader([147425, 1, 2, 700]), 0, false);

    const bgView = buildCreateBindGroup2Packet(500, 70, [
      { binding: 5, type: 1, resourceId: 10 },
      { binding: 70, type: 1, resourceId: 11 },
    ]);
    assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_VS_A, stage: 'vertex', group: 0, binding: 5, sample_type: 'uint', format: 'r16uint' },
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 70, sample_type: 'uint', format: 'rgba8uint' },
    ]);
  }

  // 2) Non-default fsGroup0Shift from fragment shader module (group0Shift / group0_binding_shift).
  {
    const { processor, rsHandler } = makeHarness([[10, { format: 'r16uint' }]]);
    const bglView = buildCreateBindGroupLayoutPacket(71, [
      { binding: 40, kind: 2, subtype: 0, dim: 2 }, // >= 32 (fragment)
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
    processor.shaderModules.set(1, { requestedHash: H_VS_B });
    processor.shaderModules.set(2, { requestedHash: H_FS_B, group0_binding_shift: 32 });
    rsHandler.pipelineLayoutMeta.set(701, { groupBglIds: [71] });

    rsHandler._noteSampleTypeHintPipeline(buildPipelineHeader([147544, 1, 2, 701]), 0, false);

    const bgView = buildCreateBindGroup2Packet(501, 71, [{ binding: 40, type: 1, resourceId: 10 }]);
    assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_FS_B, stage: 'fragment', group: 0, binding: 40, sample_type: 'uint', format: 'r16uint' },
    ]);
  }

  // 3) Non-default fsGroup0Shift from processor._pipelineMeta.
  {
    const { processor, rsHandler } = makeHarness([[10, { format: 'rgba8uint' }]]);
    const bglView = buildCreateBindGroupLayoutPacket(72, [
      { binding: 50, kind: 2, subtype: 0, dim: 2 }, // >= 48 (fragment)
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
    processor.shaderModules.set(1, { requestedHash: H_VS_A });
    processor.shaderModules.set(2, { requestedHash: H_FS_A });
    processor._pipelineMeta.set(149710, { id: 149710, vsShaderId: 1, fsShaderId: 2, fsGroup0Shift: 48 });
    rsHandler.pipelineLayoutMeta.set(702, { groupBglIds: [72] });

    rsHandler._noteSampleTypeHintPipeline(buildPipelineHeader([149710, 1, 2, 702]), 0, false);

    const bgView = buildCreateBindGroup2Packet(502, 72, [{ binding: 50, type: 1, resourceId: 10 }]);
    assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
    assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
      { hash: H_FS_A, stage: 'fragment', group: 0, binding: 50, sample_type: 'uint', format: 'rgba8uint' },
    ]);
  }
});
