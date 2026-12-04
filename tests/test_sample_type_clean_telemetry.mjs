import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const textureTwinsMod = require('../web/workers/wgpu_texture_twins.js');
const diagSummaryMod = require('../web/workers/wgpu_diagnostics_summary.js');

const { createSampleTypeHints } = sampleTypeHintsMod;
const { TextureTwinManager } = textureTwinsMod;
const { WgpuDiagnosticsTracker } = diagSummaryMod;

const H_CS_MAIN = '0x1111222233334444';
const H_VS_MAIN = '0xaaaa0000aaaa0001';
const H_FS_MAIN = '0xbbbb0000bbbb0002';

function makeMockDevice(opts = {}) {
  let nextId = 1;
  const features = new Set(opts.features || ['texture-compression-bc', 'float32-filterable']);
  return {
    features,
    limits: {
      maxBindGroups: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createShaderModule(desc) {
      return { id: nextId++, desc };
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, desc };
    },
    createRenderPipeline(desc) {
      return { id: nextId++, desc };
    },
    createBindGroup(desc) {
      if (typeof opts.onCreateBindGroup === 'function') {
        const res = opts.onCreateBindGroup(desc);
        if (res !== undefined) return res;
      }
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
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        createView(vd) {
          return {
            kind: 'GPUTextureView',
            id: nextId++,
            format: (vd && vd.format) || desc.format,
            dimension: (vd && vd.dimension) || desc.dimension || '2d',
            viewDesc: vd || {},
          };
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

// BGL entry subtype codes (render_pass_packet_codec.js):
// texture: 0=float, 1=unfilterable-float, 2=depth, 3=sint, 4=uint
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
    view.setUint8(o + 8, e.kind); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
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
    view.setUint32(o + 4, e.type, true); // 0=BUFFER, 1=TEXTURE_VIEW, 2=SAMPLER
    view.setUint32(o + 8, e.resourceId, true);
    if (e.aspectCode !== undefined) {
      // TextureViewDesc at o + 32: format(u8), dim(u8), aspect(u8), pad(u8), ...
      view.setUint8(o + 32 + 2, e.aspectCode);
    }
  }
  return view;
}

function makeHarness(textureSpecs, options = {}) {
  const device = makeMockDevice(options.deviceOptions);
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
      mipLevelCount: 1,
      sampleCount: 1,
    });
  }
  const buffers = new Map();
  const bufferMeta = new Map();
  for (const [id, spec] of options.bufferSpecs || []) {
    const usage = spec.usage ?? 0x48;
    const size = spec.size ?? 256;
    buffers.set(id, device.createBuffer({ size, usage }));
    bufferMeta.set(id, { byteSize: size, usage, requestedUsage: usage });
  }
  const processor = {
    device,
    textures,
    _textureMeta: textureMeta,
    buffers,
    _bufferMeta: bufferMeta,
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map(),
    _pipelineMeta: new Map(),
    _bindGroupMeta: new Map(),
    _diagnosticsTracker: options.diagnosticsTracker || null,
    _textureTwins: options.enableTwins ? new TextureTwinManager(device) : null,
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, options.rsOptions || {});
  return { device, processor, rsHandler };
}

test('Fix 1: RenderStatePackets._createBindGroup calls noteBindGroupLayout exactly once (no duplicate call)', () => {
  const realHints = createSampleTypeHints();
  const calls = [];
  const origNoteBgl = realHints.noteBindGroupLayout.bind(realHints);
  realHints.noteBindGroupLayout = function spyNoteBindGroupLayout(bglId, dummies) {
    calls.push({ bglId, dummies: dummies.map((d) => ({ ...d })) });
    return origNoteBgl(bglId, dummies);
  };

  const { rsHandler } = makeHarness(
    [
      [10, { format: 'r16uint' }],
      [11, { format: 'rgba16float' }],
    ],
    { rsOptions: { sampleTypeHints: realHints } }
  );

  const bglView = buildCreateBindGroupLayoutPacket(7, [
    { binding: 4, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  realHints.notePipelineLayout([7], { isCompute: true, csHash: H_CS_MAIN });

  // Bind float first so binding 4 becomes a non-integer slot on this BGL.
  const bgFloat = buildCreateBindGroup2Packet(100, 7, [{ binding: 4, type: 1, resourceId: 11 }]);
  assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);
  assert.equal(calls.length, 0);

  // Now bind r16uint through RenderStatePackets._createBindGroup:
  // noteBindGroupLayout MUST be called exactly ONCE (only from bind_group_v2_builder.js).
  const bgInt = buildCreateBindGroup2Packet(101, 7, [{ binding: 4, type: 1, resourceId: 10 }]);
  assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);
  assert.equal(calls.length, 1, 'noteBindGroupLayout must not be called twice per CreateBindGroup2');
  assert.deepEqual(calls[0], {
    bglId: 7,
    dummies: [{ binding: 4, format: 'r16uint', sampleType: 'uint' }],
  });
  const conflictSummary = realHints.getConflictSummary();
  assert.equal(
    conflictSummary.blockedCount,
    1,
    'blockedCount must be incremented once, not double-counted'
  );
});

test('Fix 2: fallbackDummyCount & drawsWithDummyBindings separate benign resourceId===0 nulls from real validation fallbacks', () => {
  const flagCalls = [];
  const tracker = new WgpuDiagnosticsTracker();
  const origRecordBgFlags = tracker.recordBindGroupFlags.bind(tracker);
  tracker.recordBindGroupFlags = function spyRecordBindGroupFlags(id, dummyBindingCount, zeroPadCount) {
    flagCalls.push({ id, dummyBindingCount, zeroPadCount });
    return origRecordBgFlags(id, dummyBindingCount, zeroPadCount);
  };
  tracker.recordRenderPipeline(50, { vsHash: H_VS_MAIN, fsHash: H_FS_MAIN, colorTargetCount: 1 });
  tracker.recordRenderPipeline(51, { vsHash: H_VS_MAIN, fsHash: H_FS_MAIN, colorTargetCount: 1 });

  const { rsHandler } = makeHarness(
    [
      [20, { format: 'rgba8unorm' }],
      [21, { format: 'r16uint' }],
    ],
    {
      bufferSpecs: [[30, { size: 256, usage: 0x48 }]],
      diagnosticsTracker: tracker,
    }
  );

  // Layout 10: 3 float texture slots at bindings 0, 1, 2
  const bglView = buildCreateBindGroupLayoutPacket(10, [
    { binding: 0, kind: 2, subtype: 0, dim: 2 },
    { binding: 1, kind: 2, subtype: 0, dim: 2 },
    { binding: 2, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  // Case A: Benign null optional texture (resourceId === 0) + valid float textures.
  const bgBenignNull = buildCreateBindGroup2Packet(200, 10, [
    { binding: 0, type: 1, resourceId: 20 },
    { binding: 1, type: 1, resourceId: 0 },
    { binding: 2, type: 1, resourceId: 20 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgBenignNull, 0, bgBenignNull.byteLength), true);
  const descBenign = rsHandler.bindGroupDescriptors.get(200);
  assert.equal(descBenign.resources[1].isDummy, true, 'preserve descEntry.isDummy for null binding');
  assert.equal(descBenign.resources[1].entryUsedDummy, true);
  assert.equal(descBenign.resources[1].isNullBinding, true);
  assert.equal(descBenign.dummyCount, 1, 'preserve desc.dummyCount for backward compatibility');
  assert.equal(descBenign.nullBindingCount, 1);
  assert.equal(descBenign.fallbackDummyCount, 0, 'benign resourceId===0 must NOT count as fallbackDummyCount');
  assert.equal(tracker.getBindGroupFlags(200), 0, 'benign null BG must NOT set dummy draw flag');

  // Record a draw using pipeline 50 + BG 200 -> drawsWithDummyBindings MUST stay 0.
  tracker.recordDraw(50, false, tracker.getBindGroupFlags(200));

  // Case B: Real sample_type_mismatch (r16uint on float slot, no twin -> realResource set, entryUsedDummy=true).
  const bgMismatch = buildCreateBindGroup2Packet(201, 10, [
    { binding: 0, type: 1, resourceId: 21 },
    { binding: 1, type: 1, resourceId: 20 },
    { binding: 2, type: 1, resourceId: 20 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgMismatch, 0, bgMismatch.byteLength), true);
  const descMismatch = rsHandler.bindGroupDescriptors.get(201);
  assert.equal(descMismatch.resources[0].isDummy, false, 'realResource kept for remap compatibility');
  assert.equal(descMismatch.resources[0].entryUsedDummy, true);
  assert.equal(descMismatch.resources[0].isNullBinding, false);
  assert.equal(descMismatch.dummyCount, 0);
  assert.equal(descMismatch.nullBindingCount, 0);
  assert.equal(descMismatch.fallbackDummyCount, 1, 'real sample_type_mismatch MUST increment fallbackDummyCount');
  assert.equal(tracker.getBindGroupFlags(201), 1, 'real sample_type_mismatch MUST set dummy draw flag');

  // Record a draw using pipeline 51 + BG 201 -> drawsWithDummyBindings MUST be 1.
  tracker.recordDraw(51, false, tracker.getBindGroupFlags(201));

  // Case C: Mixed BG with benign null (id=0), missing texture (id=999), and kind mismatch (buffer id=30 on texture slot).
  const bgMixed = buildCreateBindGroup2Packet(202, 10, [
    { binding: 0, type: 1, resourceId: 0 }, // benign null: isDummy=true, isNullBinding=true -> NOT fallbackDummy
    { binding: 1, type: 1, resourceId: 999 }, // missing resource: isDummy=true, isNullBinding=false -> fallbackDummy
    { binding: 2, type: 0, resourceId: 30 }, // kind mismatch: isDummy=false, entryUsedDummy=true, isNullBinding=false -> fallbackDummy
  ]);
  assert.equal(rsHandler._createBindGroup(bgMixed, 0, bgMixed.byteLength), true);
  const descMixed = rsHandler.bindGroupDescriptors.get(202);
  assert.equal(descMixed.dummyCount, 2);
  assert.equal(descMixed.nullBindingCount, 1);
  assert.equal(descMixed.fallbackDummyCount, 2);
  assert.equal(tracker.getBindGroupFlags(202), 1);

  assert.deepEqual(
    flagCalls.map((c) => ({ id: c.id, count: c.dummyBindingCount })),
    [
      { id: 200, count: 0 },
      { id: 201, count: 1 },
      { id: 202, count: 2 },
    ]
  );

  const summary = tracker.buildSummary({ processor: null, renderStateTelemetry: null, stats: null });
  const p50 = summary.topIssuePipelines.find((p) => p.id === 50);
  const p51 = summary.topIssuePipelines.find((p) => p.id === 51);
  assert.equal(p50, undefined, 'pipeline with only benign null bindings must not be flagged as dummy issue');
  assert.ok(p51, 'pipeline with real sample_type_mismatch draw must appear in topIssuePipelines');
  assert.equal(p51.drawsWithDummyBindings, 1);
});

test('Fix 2 (retry fallback): createBindGroup throw -> all-dummy retry sets fallbackDummyCount and diagnostics flag', () => {
  let attempts = 0;
  const tracker = new WgpuDiagnosticsTracker();
  const { rsHandler } = makeHarness([[40, { format: 'rgba8unorm' }]], {
    diagnosticsTracker: tracker,
    deviceOptions: {
      onCreateBindGroup() {
        attempts += 1;
        if (attempts === 1) throw new Error('simulated Dawn bind group creation failure');
        return undefined;
      },
    },
  });

  const bglView = buildCreateBindGroupLayoutPacket(12, [
    { binding: 0, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  const bgPkt = buildCreateBindGroup2Packet(250, 12, [{ binding: 0, type: 1, resourceId: 40 }]);
  assert.equal(rsHandler._createBindGroup(bgPkt, 0, bgPkt.byteLength), true);
  assert.equal(attempts, 2);
  const desc = rsHandler.bindGroupDescriptors.get(250);
  assert.equal(desc.fallbackDummyCount, 1);
  assert.equal(tracker.getBindGroupFlags(250), 1);
});

test('Fix 3: twin-satisfied integer-on-float slots (r32uint, stencil8, depth-stencil stencil-only) record sampleTypeDummies while non-integer twins do not', () => {
  const realHints = createSampleTypeHints();
  let layoutHintCalls = 0;
  const origNoteBgl = realHints.noteBindGroupLayout.bind(realHints);
  realHints.noteBindGroupLayout = function spyNoteBindGroupLayout(bglId, dummies) {
    layoutHintCalls += 1;
    return origNoteBgl(bglId, dummies);
  };

  const tracker = new WgpuDiagnosticsTracker();
  const { rsHandler } = makeHarness(
    [
      [50, { format: 'r32uint' }],
      [51, { format: 'stencil8' }],
      [52, { format: 'depth24plus-stencil8' }],
      [53, { format: 'r16unorm' }],
      [54, { format: 'depth32float' }],
    ],
    {
      enableTwins: true,
      diagnosticsTracker: tracker,
      deviceOptions: {
        features: ['texture-formats-tier1', 'float32-filterable', 'depth32float-stencil8'],
      },
      rsOptions: { sampleTypeHints: realHints },
    }
  );

  // Layout 15: 5 float texture slots (bindings 0..4)
  const bglView = buildCreateBindGroupLayoutPacket(15, [
    { binding: 0, kind: 2, subtype: 0, dim: 2 },
    { binding: 1, kind: 2, subtype: 0, dim: 2 },
    { binding: 2, kind: 2, subtype: 0, dim: 2 },
    { binding: 3, kind: 2, subtype: 0, dim: 2 },
    { binding: 4, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  realHints.notePipelineLayout([15], { isCompute: true, csHash: H_CS_MAIN });

  const bgTwin = buildCreateBindGroup2Packet(300, 15, [
    { binding: 0, type: 1, resourceId: 50 }, // r32uint -> r32float twin (uint hint)
    { binding: 1, type: 1, resourceId: 51 }, // stencil8 -> r32float twin (uint hint)
    { binding: 2, type: 1, resourceId: 52, aspectCode: 2 }, // depth24plus-stencil8 stencil-only -> stencil8 -> r32float twin (uint hint)
    { binding: 3, type: 1, resourceId: 53 }, // r16unorm -> r32float twin (NOT integer -> no hint)
    { binding: 4, type: 1, resourceId: 54 }, // depth32float -> r32float twin (NOT integer -> no hint)
  ]);
  assert.equal(rsHandler._createBindGroup(bgTwin, 0, bgTwin.byteLength), true);

  assert.equal(rsHandler.telemetry.bindGroupValidationFallbacks, 0, 'twins must incur zero dummy fallbacks');
  const desc = rsHandler.bindGroupDescriptors.get(300);
  assert.ok(desc);
  for (let i = 0; i < 5; i += 1) {
    assert.equal(desc.resources[i].isTwinView, true, `binding ${i} must use twin view`);
    assert.equal(desc.resources[i].isDummy, false, `binding ${i} must not be dummy`);
    assert.equal(desc.resources[i].entryUsedDummy, false, `binding ${i} must not mark entryUsedDummy`);
  }
  assert.equal(desc.dummyCount, 0);
  assert.equal(desc.fallbackDummyCount, 0, 'twin-satisfied binds must not inflate fallbackDummyCount');
  assert.equal(tracker.getBindGroupFlags(300), 0, 'twin-satisfied binds must not set dummy draw flag');

  assert.deepEqual(
    desc.sampleTypeDummies,
    [
      { binding: 0, format: 'r32uint', sampleType: 'uint' },
      { binding: 1, format: 'stencil8', sampleType: 'uint' },
      { binding: 2, format: 'stencil8', sampleType: 'uint' },
    ],
    'integer-on-float twins must record sampleTypeDummies while norm16/depth twins must not'
  );
  assert.equal(layoutHintCalls, 1, 'noteBindGroupLayout must be called exactly once');
  assert.deepEqual(realHints.list(), [
    { hash: H_CS_MAIN, stage: 'compute', group: 0, binding: 0, sample_type: 'uint', format: 'r32uint' },
    { hash: H_CS_MAIN, stage: 'compute', group: 0, binding: 1, sample_type: 'uint', format: 'stencil8' },
    { hash: H_CS_MAIN, stage: 'compute', group: 0, binding: 2, sample_type: 'uint', format: 'stencil8' },
  ]);
});
