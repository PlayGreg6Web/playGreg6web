import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const entryResolver = require('../web/workers/bind_group_v2_entry_resolver.js');

const { createSampleTypeHints } = sampleTypeHintsMod;

const H_CS_LIGHT = '0x1111222233334444';
const H_VS_MAIN = '0xaaaa0000aaaa0001';
const H_FS_MAIN = '0xbbbb0000bbbb0002';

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
    view.setUint8(o + 8, e.kind); // 2=texture, 3=storageTexture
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
    if (e.aspectCode !== undefined) {
      // TextureViewDesc at o + 32: format(u8), dim(u8), aspect(u8), pad(u8), ...
      view.setUint8(o + 32 + 2, e.aspectCode);
    }
  }
  return view;
}

function makeHarness(textureSpecs, rsOptions = {}) {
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
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, rsOptions);
  return { device, processor, rsHandler };
}

test('CreateBindGroup2 records uint hint on r32uint and immediately demotes it when rgba16float or rgba8unorm binds to the same (bglId, binding)', () => {
  const { rsHandler } = makeHarness([
    [10, { format: 'r32uint' }],
    [11, { format: 'rg32uint' }],
    [12, { format: 'rgba16float' }],
    [13, { format: 'rgba8unorm' }],
  ]);

  // Layout 7: bindings 4, 5, and 130 all declared texture_2d<f32>.
  const bglView = buildCreateBindGroupLayoutPacket(7, [
    { binding: 4, kind: 2, subtype: 0, dim: 2 },
    { binding: 5, kind: 2, subtype: 0, dim: 2 },
    { binding: 130, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  // Register a compute pipeline and a render pipeline sharing BGL 7.
  rsHandler.sampleTypeHints.notePipelineLayout([7], { isCompute: true, csHash: H_CS_LIGHT });
  rsHandler.sampleTypeHints.notePipelineLayout([7], {
    isCompute: false,
    vsHash: H_VS_MAIN,
    fsHash: H_FS_MAIN,
  });

  // 1) Bind r32uint to binding 4, rg32uint to binding 5, r32uint to binding 130 -> poisons hints.
  const intBg = buildCreateBindGroup2Packet(100, 7, [
    { binding: 4, type: 1, resourceId: 10 },
    { binding: 5, type: 1, resourceId: 11 },
    { binding: 130, type: 1, resourceId: 10 },
  ]);
  assert.equal(rsHandler._createBindGroup(intBg, 0, intBg.byteLength), true);

  // Compute gets bindings 4, 5, 130; render gets VS(4, 5) and FS(130) => 6 hints total.
  assert.equal(rsHandler.sampleTypeHints.size, 6);
  assert.equal(
    rsHandler.sampleTypeHints.toArray().some((h) => h.hash === H_CS_LIGHT && h.binding === 4 && h.sample_type === 'uint'),
    true
  );

  // 2) Bind rgba16float to binding 4 and rgba8unorm to binding 130 via CreateBindGroup2.
  const floatBg = buildCreateBindGroup2Packet(101, 7, [
    { binding: 4, type: 1, resourceId: 12 },
    { binding: 5, type: 1, resourceId: 11 }, // still integer -> untouched
    { binding: 130, type: 1, resourceId: 13 },
  ]);
  assert.equal(rsHandler._createBindGroup(floatBg, 0, floatBg.byteLength), true);

  // Binding 4 (CS + VS) and binding 130 (CS + FS) must be demoted; only binding 5 (CS + VS) remains.
  const exported = rsHandler.sampleTypeHints.toJSON();
  assert.deepEqual(exported.hints, [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 5, sample_type: 'uint', format: 'rg32uint' },
    { hash: H_VS_MAIN, stage: 'vertex', group: 0, binding: 5, sample_type: 'uint', format: 'rg32uint' },
  ]);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 4, format: 'rgba16float' },
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 130, format: 'rgba8unorm' },
    { hash: H_VS_MAIN, stage: 'vertex', group: 0, binding: 4, format: 'rgba16float' },
    { hash: H_FS_MAIN, stage: 'fragment', group: 0, binding: 130, format: 'rgba8unorm' },
  ]);
  assert.deepEqual(exported.nonIntegerSlots, rsHandler.sampleTypeHints.getNonIntegerSlots());

  // 3) Re-binding r32uint to binding 4 later stays blocked.
  const retryIntBg = buildCreateBindGroup2Packet(102, 7, [
    { binding: 4, type: 1, resourceId: 10 },
  ]);
  assert.equal(rsHandler._createBindGroup(retryIntBg, 0, retryIntBg.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.size, 2);
});

test('CreateBindGroup2 against uint/sint BGL slots demotes poisoned hints when float, HDR, depth, or BC textures trigger sample-type mismatch dummy fallback', () => {
  const { rsHandler } = makeHarness([
    [20, { format: 'rgba16float' }],
    [21, { format: 'rg11b10ufloat' }],
    [22, { format: 'depth32float' }],
    [23, { format: 'bc7-rgba-unorm' }],
    [24, { format: 'r32float' }],
    [25, { format: 'r32uint' }],
  ]);

  // Layout 9: poisoned BGL slots declared uint (subtype=4) and sint (subtype=3).
  const bglView = buildCreateBindGroupLayoutPacket(9, [
    { binding: 1, kind: 2, subtype: 4, dim: 2 }, // uint
    { binding: 2, kind: 2, subtype: 3, dim: 2 }, // sint
    { binding: 3, kind: 2, subtype: 4, dim: 2 }, // uint
    { binding: 4, kind: 2, subtype: 3, dim: 2 }, // sint
    { binding: 5, kind: 2, subtype: 4, dim: 2 }, // uint
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.sampleTypeHints.notePipelineLayout([9], { isCompute: true, csHash: H_CS_LIGHT });

  // Pre-seed poisoned uint/sint hints on bindings 1..5.
  for (let b = 1; b <= 5; b += 1) {
    assert.equal(rsHandler.sampleTypeHints.note(H_CS_LIGHT, 'compute', 0, b, 'r32uint'), true);
  }
  assert.equal(rsHandler.sampleTypeHints.size, 5);

  // Bind non-integer HDR/float/depth/BC textures -> all 5 hit sample_type_mismatch dummy fallback
  // against the uint/sint BGL slots, yet MUST demote the poisoned hints!
  const bgView = buildCreateBindGroup2Packet(200, 9, [
    { binding: 1, type: 1, resourceId: 20 }, // rgba16float -> uint slot
    { binding: 2, type: 1, resourceId: 21 }, // rg11b10ufloat -> sint slot
    { binding: 3, type: 1, resourceId: 22 }, // depth32float -> uint slot
    { binding: 4, type: 1, resourceId: 23 }, // bc7-rgba-unorm -> sint slot
    { binding: 5, type: 1, resourceId: 24 }, // r32float -> uint slot
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgView, 0, bgView.byteLength), true);

  assert.equal(rsHandler.sampleTypeHints.size, 0);
  assert.deepEqual(rsHandler.sampleTypeHints.toJSON().hints, []);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 1, format: 'rgba16float' },
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 2, format: 'rg11b10ufloat' },
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 3, format: 'depth32float' },
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 4, format: 'bc7-rgba-unorm' },
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 5, format: 'r32float' },
  ]);
  assert.equal(rsHandler.sampleTypeHints.getConflictSummary().demotedCount, 5);
});

test('combined depth24plus-stencil8 respects aspect: depth-only demotes uint, while stencil-only preserves uint', () => {
  const { rsHandler } = makeHarness([
    [30, { format: 'depth24plus-stencil8' }],
  ]);

  // Layout 11: binding 0 = uint (stencil slot), binding 1 = float (depth slot).
  const bglView = buildCreateBindGroupLayoutPacket(11, [
    { binding: 0, kind: 2, subtype: 4, dim: 2 }, // uint
    { binding: 1, kind: 2, subtype: 0, dim: 2 }, // float
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.sampleTypeHints.notePipelineLayout([11], { isCompute: true, csHash: H_CS_LIGHT });
  assert.equal(rsHandler.sampleTypeHints.note(H_CS_LIGHT, 'compute', 0, 0, 'stencil8'), true);
  assert.equal(rsHandler.sampleTypeHints.note(H_CS_LIGHT, 'compute', 0, 1, 'r32uint'), true);

  // Binding 0 with default aspect (0='all') resolves to stencil8 on uint slot -> stays uint!
  // Binding 1 with default aspect (0='all') resolves to depth24plus on float slot -> demotes uint!
  const bgView = buildCreateBindGroup2Packet(300, 11, [
    { binding: 0, type: 1, resourceId: 30 },
    { binding: 1, type: 1, resourceId: 30 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgView, 0, bgView.byteLength), true);

  assert.deepEqual(rsHandler.sampleTypeHints.toArray(), [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 0, sample_type: 'uint', format: 'stencil8' },
  ]);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 1, format: 'depth24plus' },
  ]);
});

test('steady-state CreateBindGroup2 reuses scratch array and slot pool without per-call allocations', () => {
  const { rsHandler } = makeHarness([
    [40, { format: 'rgba16float' }],
    [41, { format: 'rgba8unorm' }],
  ]);

  const bglView = buildCreateBindGroupLayoutPacket(12, [
    { binding: 0, kind: 2, subtype: 0, dim: 2 },
    { binding: 1, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.sampleTypeHints.notePipelineLayout([12], { isCompute: true, csHash: H_CS_LIGHT });

  const bg1 = buildCreateBindGroup2Packet(400, 12, [
    { binding: 0, type: 1, resourceId: 40 },
    { binding: 1, type: 1, resourceId: 41 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, bg1, 0, bg1.byteLength), true);

  const scratchArr = rsHandler._scratchBgNonIntBindings;
  const scratchPool = rsHandler._scratchBgNonIntPool;
  assert.ok(Array.isArray(scratchArr));
  assert.equal(scratchArr.length, 0);
  assert.equal(scratchPool.length, 2);
  const slot0Ref = scratchPool[0];
  const slot1Ref = scratchPool[1];
  assert.equal(slot0Ref.format, '');
  assert.equal(slot1Ref.format, '');

  const bg2 = buildCreateBindGroup2Packet(401, 12, [
    { binding: 0, type: 1, resourceId: 41 },
    { binding: 1, type: 1, resourceId: 40 },
  ]);
  assert.equal(bindGroupCodec.createBindGroup(rsHandler, bg2, 0, bg2.byteLength), true);

  // Exact same scratch array and pooled slot objects reused.
  assert.strictEqual(rsHandler._scratchBgNonIntBindings, scratchArr);
  assert.strictEqual(rsHandler._scratchBgNonIntPool, scratchPool);
  assert.strictEqual(scratchPool[0], slot0Ref);
  assert.strictEqual(scratchPool[1], slot1Ref);
  assert.equal(scratchArr.length, 0);
  assert.equal(slot0Ref.format, '');
  assert.equal(slot1Ref.format, '');
});

test('rebuildStaleBindGroupForSetBindGroup demotes poisoned uint hint when texture rematerializes as non-integer', () => {
  const { device, processor, rsHandler } = makeHarness([
    [50, { format: 'r32uint' }],
  ]);

  const bglView = buildCreateBindGroupLayoutPacket(14, [
    { binding: 2, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.sampleTypeHints.notePipelineLayout([14], { isCompute: true, csHash: H_CS_LIGHT });

  // Create bind group 500 with r32uint -> poisons binding 2 as uint.
  const bgView = buildCreateBindGroup2Packet(500, 14, [
    { binding: 2, type: 1, resourceId: 50 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.size, 1);

  // Destroy texture 50 and rematerialize texture 50 as rgba16float, then trigger stale rebuild.
  processor.textures.get(50).destroy();
  const floatTex = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba16float',
    usage: 0x04,
  });
  processor.textures.set(50, floatTex);
  processor._textureMeta.set(50, {
    format: 'rgba16float',
    usage: 0x04,
    dimension: '2d',
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    sampleCount: 1,
  });

  const desc = rsHandler.bindGroupDescriptors.get(500);
  const rebuilt = bindGroupCodec.rebuildStaleBindGroupForSetBindGroup(rsHandler, 500, desc);
  assert.ok(rebuilt && rebuilt.bindGroup);
  assert.equal(rsHandler.sampleTypeHints.size, 0);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 2, format: 'rgba16float' },
  ]);
});

test('defensive guards: works when sampleTypeHints is null, an older mock without noteBindGroupLayoutNonInteger, or attached on processor', () => {
  // 1) sampleTypeHints === null
  {
    const { rsHandler } = makeHarness([
      [60, { format: 'rgba16float' }],
      [61, { format: 'r32uint' }],
    ]);
    rsHandler.sampleTypeHints = null;

    const bglView = buildCreateBindGroupLayoutPacket(20, [
      { binding: 0, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    const bgFloat = buildCreateBindGroup2Packet(600, 20, [{ binding: 0, type: 1, resourceId: 60 }]);
    const bgInt = buildCreateBindGroup2Packet(601, 20, [{ binding: 0, type: 1, resourceId: 61 }]);
    assert.equal(rsHandler._createBindGroup(bgFloat, 0, bgFloat.byteLength), true);
    assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);
  }

  // 2) Legacy mock without noteBindGroupLayoutNonInteger
  {
    const legacyCalls = [];
    const legacyHints = {
      noteFromBindGroup() {
        return 0;
      },
      noteBindGroupLayout(bglId, dummies) {
        legacyCalls.push({ bglId, dummies: dummies.map((d) => ({ ...d })) });
      },
    };
    const { rsHandler } = makeHarness(
      [
        [62, { format: 'rgba16float' }],
        [63, { format: 'r32uint' }],
      ],
      { sampleTypeHints: legacyHints }
    );

    const bglView = buildCreateBindGroupLayoutPacket(21, [
      { binding: 3, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

    const bgFloat = buildCreateBindGroup2Packet(602, 21, [{ binding: 3, type: 1, resourceId: 62 }]);
    assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgFloat, 0, bgFloat.byteLength), true);
    assert.equal(legacyCalls.length, 0);

    const bgInt = buildCreateBindGroup2Packet(603, 21, [{ binding: 3, type: 1, resourceId: 63 }]);
    assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgInt, 0, bgInt.byteLength), true);
    assert.deepEqual(legacyCalls, [
      { bglId: 21, dummies: [{ binding: 3, format: 'r32uint', sampleType: 'uint' }] },
    ]);
  }

  // 3) Fallback to processor.sampleTypeHints when handler.sampleTypeHints is undefined
  {
    const { processor, rsHandler } = makeHarness([
      [64, { format: 'r32uint' }],
      [65, { format: 'rgba8unorm' }],
    ]);
    const procHints = createSampleTypeHints();
    delete rsHandler.sampleTypeHints;
    processor.sampleTypeHints = procHints;

    const bglView = buildCreateBindGroupLayoutPacket(22, [
      { binding: 6, kind: 2, subtype: 0, dim: 2 },
    ]);
    assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
    procHints.notePipelineLayout([22], { isCompute: true, csHash: H_CS_LIGHT });

    const bgInt = buildCreateBindGroup2Packet(604, 22, [{ binding: 6, type: 1, resourceId: 64 }]);
    assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgInt, 0, bgInt.byteLength), true);
    assert.equal(procHints.size, 1);

    const bgFloat = buildCreateBindGroup2Packet(605, 22, [{ binding: 6, type: 1, resourceId: 65 }]);
    assert.equal(bindGroupCodec.createBindGroup(rsHandler, bgFloat, 0, bgFloat.byteLength), true);
    assert.equal(procHints.size, 0);
    assert.deepEqual(procHints.getNonIntegerSlots(), [
      { hash: H_CS_LIGHT, stage: 'compute', group: 0, binding: 6, format: 'rgba8unorm' },
    ]);
  }
});

test('missing/null textures do not spuriously record non-integer slots and isKnownNonIntegerTextureFormat rejects invalid/integer strings', () => {
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('rgba16float'), true);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('rg11b10ufloat'), true);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('depth32float'), true);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('bc7-rgba-unorm'), true);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('r32uint'), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('r32sint'), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('stencil8'), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('undefined'), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('UNDEFINED'), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat('   '), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat(''), false);
  assert.equal(entryResolver.isKnownNonIntegerTextureFormat(null), false);

  const { rsHandler } = makeHarness([
    [70, { format: 'r32uint' }],
  ]);
  const bglView = buildCreateBindGroupLayoutPacket(25, [
    { binding: 1, kind: 2, subtype: 0, dim: 2 },
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);
  rsHandler.sampleTypeHints.notePipelineLayout([25], { isCompute: true, csHash: H_CS_LIGHT });

  const bgInt = buildCreateBindGroup2Packet(700, 25, [{ binding: 1, type: 1, resourceId: 70 }]);
  assert.equal(rsHandler._createBindGroup(bgInt, 0, bgInt.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.size, 1);

  // Null texture (resourceId=0) and missing texture (resourceId=999) must NOT demote the uint hint.
  const bgNull = buildCreateBindGroup2Packet(701, 25, [{ binding: 1, type: 1, resourceId: 0 }]);
  const bgMissing = buildCreateBindGroup2Packet(702, 25, [{ binding: 1, type: 1, resourceId: 999 }]);
  assert.equal(rsHandler._createBindGroup(bgNull, 0, bgNull.byteLength), true);
  assert.equal(rsHandler._createBindGroup(bgMissing, 0, bgMissing.byteLength), true);
  assert.equal(rsHandler.sampleTypeHints.size, 1);
  assert.equal(rsHandler.sampleTypeHints.getNonIntegerSlots().length, 0);
});
