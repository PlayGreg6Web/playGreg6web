import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const enumTables = require('../web/workers/wgpu_enum_tables.js');
const twinsMod = require('../web/workers/wgpu_texture_twins.js');
const diagSummary = require('../web/workers/wgpu_diagnostics_summary.js');
const { WgpuCommandProcessor, buildGpuTelemetrySnapshot } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');

const { TextureTwinManager } = twinsMod;
const { FULL_RENDER_STATE_INT_KEYS, MAX_VIEW_DIM_UNFIXABLE_KINDS, extractFullRenderStateStats } = diagSummary;

function createStrictMockGpu(featuresList = ['float32-filterable', 'depth32float-stencil8']) {
  const features = new Set(featuresList);
  let nextHandle = 1;
  const validationErrors = [];
  const createdBindGroups = [];
  const fail = (msg) => validationErrors.push(msg);

  const makeView = (tex, desc) => {
    const d = desc ? { ...desc } : {};
    return {
      kind: 'GPUTextureView',
      handle: nextHandle++,
      texture: tex,
      format: d.format || tex.format,
      dimension: d.dimension || (tex.dimension === '3d' ? '3d' : tex.depthOrArrayLayers > 1 ? '2d-array' : '2d'),
      aspect: d.aspect || 'all',
      baseMipLevel: d.baseMipLevel ?? 0,
      mipLevelCount: d.mipLevelCount ?? tex.mipLevelCount - (d.baseMipLevel ?? 0),
      baseArrayLayer: d.baseArrayLayer ?? 0,
      arrayLayerCount: d.arrayLayerCount ?? (tex.dimension === '3d' ? 1 : tex.depthOrArrayLayers - (d.baseArrayLayer ?? 0)),
      viewDesc: d,
      destroyed: false,
    };
  };

  const device = {
    features,
    limits: {
      maxSampledTexturesPerShaderStage: 16, maxSamplersPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8, maxStorageTexturesPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 12, minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    createTexture(desc) {
      const s = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] ?? 1, depthOrArrayLayers: desc.size[2] ?? 1 }
        : { width: desc.size?.width ?? 1, height: desc.size?.height ?? 1, depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1 };
      const tex = {
        kind: 'GPUTexture', handle: nextHandle++, format: desc.format, dimension: desc.dimension || '2d',
        usage: desc.usage || 0, width: s.width, height: s.height, depthOrArrayLayers: s.depthOrArrayLayers,
        mipLevelCount: desc.mipLevelCount || 1, sampleCount: desc.sampleCount || 1,
        desc: { ...desc, size: s }, destroyed: false, viewsCreated: [],
        createView(vd) {
          if (tex.destroyed) fail(`createView on destroyed texture ${tex.handle}`);
          const v = makeView(tex, vd);
          tex.viewsCreated.push(v);
          return v;
        },
        destroy() { tex.destroyed = true; for (const v of tex.viewsCreated) v.destroyed = true; },
      };
      return tex;
    },
    createBuffer: (d) => ({ kind: 'GPUBuffer', handle: nextHandle++, size: d.size, usage: d.usage, destroyed: false, destroy() { this.destroyed = true; } }),
    createSampler: (d) => ({ kind: 'GPUSampler', handle: nextHandle++, desc: d ? { ...d } : {}, destroyed: false }),
    createShaderModule: (d) => ({ kind: 'GPUShaderModule', handle: nextHandle++, code: d?.code || '' }),
    createBindGroupLayout: (d) => ({ kind: 'GPUBindGroupLayout', handle: nextHandle++, desc: { entries: (d?.entries || []).map((e) => ({ ...e })) } }),
    createPipelineLayout: (d) => ({ kind: 'GPUPipelineLayout', handle: nextHandle++, bindGroupLayouts: d?.bindGroupLayouts || [] }),
    createRenderPipeline(d) {
      const bgl0 = d?.layout?.bindGroupLayouts?.[0] || device.createBindGroupLayout({ entries: [] });
      return { kind: 'GPURenderPipeline', handle: nextHandle++, desc: d, getBindGroupLayout: () => bgl0 };
    },
    createBindGroup(desc) {
      const byBinding = new Map((desc?.layout?.desc?.entries || []).map((e) => [e.binding, e]));
      for (const e of desc?.entries || []) {
        const le = byBinding.get(e.binding);
        if (!le?.texture || e.resource?.kind !== 'GPUTextureView') continue;
        const v = e.resource;
        if (v.destroyed || v.texture?.destroyed) fail(`binding ${e.binding}: destroyed view`);
        const expected = le.texture.sampleType || 'float';
        const effFmt = enumTables.resolveEffectiveViewFormat(v.format, v.aspect);
        if (!enumTables.isTextureSampleTypeCompatible(effFmt, expected, device)) fail(`binding ${e.binding}: ${effFmt} incompatible with ${expected}`);
        if (v.dimension !== (le.texture.viewDimension || '2d')) fail(`binding ${e.binding}: dim ${v.dimension} !== ${le.texture.viewDimension || '2d'}`);
      }
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc: { layout: desc.layout, entries: (desc.entries || []).map((e) => ({ ...e })) } };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const swapTex = device.createTexture({ format: 'bgra8unorm', size: { width: 32, height: 32, depthOrArrayLayers: 1 }, usage: 0x14 });
  return { device, ctx: { configure() {}, getCurrentTexture: () => swapTex }, validationErrors, createdBindGroups };
}

function execPacket(rs, opcode, payloadSize, writer) {
  const buf = new ArrayBuffer(8 + payloadSize);
  const v = new DataView(buf);
  v.setUint32(0, opcode, true);
  v.setUint32(4, payloadSize, true);
  writer(v, 8);
  assert.equal(rs.handlePacket(opcode, v, 8, payloadSize), true);
}

function execBgl(rs, layoutId, entries) {
  execPacket(rs, V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (v, o) => {
    v.setUint32(o, layoutId, true);
    v.setUint32(o + 4, entries.length, true);
    entries.forEach((e, i) => {
      const b = o + 24 + i * 24;
      v.setUint32(b, e.binding, true);
      v.setUint32(b + 4, e.visibility ?? 6, true);
      v.setUint8(b + 8, e.type ?? 2);
      v.setUint8(b + 9, e.subtype ?? 1); // 1 = unfilterable-float
      v.setUint8(b + 10, e.dimension ?? 2); // 2 = 2d, 6 = 3d
      v.setUint8(b + 11, e.flags ?? 0);
      v.setUint8(b + 12, e.storageFormat ?? 0);
    });
  });
}

function execBg2(rs, bgId, layoutId, entries) {
  execPacket(rs, V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (v, o) => {
    v.setUint32(o, bgId, true);
    v.setUint32(o + 4, layoutId, true);
    v.setUint32(o + 8, entries.length, true);
    entries.forEach((e, i) => {
      const b = o + 16 + i * 48;
      v.setUint32(b, e.binding, true);
      v.setUint32(b + 4, e.type ?? 1, true); // 1 = TEXTURE_VIEW
      v.setUint32(b + 8, e.resourceId, true);
      v.setUint8(b + 32, e.viewFormat ?? 0);
      v.setUint8(b + 33, e.viewDimension ?? 0);
      v.setUint8(b + 34, e.aspect ?? 0); // 0=all, 1=depth-only, 2=stencil-only
    });
  });
}

test('TextureTwinManager allows unfilterable-float twins for r32uint & stencil8 only, sharing twins across float/unfilterable-float', () => {
  for (const hasF32 of [true, false]) {
    const gpu = createStrictMockGpu(hasF32 ? ['float32-filterable', 'depth32float-stencil8'] : ['depth32float-stencil8']);
    const mgr = new TextureTwinManager(gpu.device);
    const expectedFmt = hasF32 ? 'r32float' : 'r16float';

    assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'unfilterable-float'), true);
    assert.equal(mgr.canCreateTwinForFormat('stencil8', 'stencil8', 'unfilterable-float'), true);
    assert.equal(mgr.canCreateTwinForFormat('depth24plus-stencil8', 'stencil8', 'unfilterable-float'), true);
    assert.equal(mgr.canCreateTwinForFormat('depth32float-stencil8', 'stencil8', 'unfilterable-float'), true);
    for (const fmt of ['rg16unorm', 'r16unorm', 'depth32float', 'depth24plus', 'r32float', 'r16uint', 'rgba8uint', 'r32sint']) {
      assert.equal(mgr.canCreateTwinForFormat(fmt, fmt, 'unfilterable-float'), false, `${fmt} must not create unfilterable-float twin`);
    }

    const texR32u = gpu.device.createTexture({ format: 'r32uint', dimension: '2d', size: { width: 8, height: 8, depthOrArrayLayers: 1 }, usage: 0x04 });
    const texR32u3d = gpu.device.createTexture({ format: 'r32uint', dimension: '3d', size: { width: 4, height: 4, depthOrArrayLayers: 2 }, usage: 0x04 });
    const texD24s8 = gpu.device.createTexture({ format: 'depth24plus-stencil8', dimension: '2d', size: { width: 8, height: 8, depthOrArrayLayers: 1 }, usage: 0x14 });
    const texNorm16 = gpu.device.createTexture({ format: 'rg16unorm', dimension: '2d', size: { width: 8, height: 8, depthOrArrayLayers: 1 }, usage: 0x04 });

    const vUnfilt = mgr.getOrCreateTwinView(1, texR32u, null, { dimension: '2d' }, 'unfilterable-float');
    assert.ok(vUnfilt && vUnfilt.format === expectedFmt);
    const vFloat = mgr.getOrCreateTwinView(1, texR32u, null, { dimension: '2d' }, 'float');
    assert.equal(vFloat, vUnfilt);
    assert.equal(vUnfilt.destroyed, false);
    assert.equal(mgr.getStats().twinViewHits, 1);

    const v3d = mgr.getOrCreateTwinView(2, texR32u3d, null, { dimension: '3d' }, 'unfilterable-float');
    assert.ok(v3d && v3d.format === expectedFmt && v3d.dimension === '3d');

    const vStencil = mgr.getOrCreateTwinView(3, texD24s8, null, { dimension: '2d', aspect: 'stencil-only' }, 'unfilterable-float');
    assert.ok(vStencil && vStencil.format === expectedFmt && vStencil.aspect === 'all');
    assert.equal(mgr.getOrCreateTwinView(3, texD24s8, null, { dimension: '2d', aspect: 'depth-only' }, 'unfilterable-float'), null);
    assert.equal(mgr.getOrCreateTwinView(4, texNorm16, null, { dimension: '2d' }, 'unfilterable-float'), null);

    assert.equal(mgr.refreshPendingTwins(gpu.device.createCommandEncoder()), 3);
    assert.deepEqual(gpu.validationErrors, []);
    mgr.destroy();
  }
});

test('CreateBindGroup2 uses lossless twin for r32uint & stencil8 on unfilterable-float slots with 0 fallbacks and guards view-dim mismatches', () => {
  for (const hasF32 of [true, false]) {
    const gpu = createStrictMockGpu(hasF32 ? ['float32-filterable', 'depth32float-stencil8'] : ['depth32float-stencil8']);
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false });
    installTexturePackets(proc);
    const rs = installRenderStatePackets(proc);
    const expectedFmt = hasF32 ? 'r32float' : 'r16float';

    const addTex = (id, format, dimension = '2d', layers = 1) => {
      const tex = gpu.device.createTexture({ format, dimension, size: { width: 8, height: 8, depthOrArrayLayers: layers }, usage: 0x04 });
      proc.textures.set(id, tex);
      rs.textureMeta.set(id, { format, dimension, width: 8, height: 8, depthOrArrayLayers: layers, sampleCount: 1, usage: 0x04 });
    };
    addTex(10, 'r32uint', '2d');
    addTex(11, 'r32uint', '3d', 4);
    addTex(12, 'depth24plus-stencil8', '2d');
    addTex(13, 'r16uint', '2d');

    execBgl(rs, 1, [
      { binding: 0, subtype: 1, dimension: 2 },
      { binding: 1, subtype: 1, dimension: 6 },
      { binding: 2, subtype: 1, dimension: 2 },
      { binding: 3, subtype: 1, dimension: 2 },
    ]);
    execBg2(rs, 100, 1, [
      { binding: 0, resourceId: 10 },
      { binding: 1, resourceId: 11, viewDimension: 6 },
      { binding: 2, resourceId: 12, viewDimension: 2, aspect: 2 }, // stencil-only
      { binding: 3, resourceId: 12 }, // all -> depth-only raw
    ]);
    assert.deepEqual(gpu.validationErrors, []);
    assert.equal(rs.telemetry.bindGroupValidationFallbacks, 0);
    const bg100 = new Map(gpu.createdBindGroups[gpu.createdBindGroups.length - 1].desc.entries.map((e) => [e.binding, e.resource]));
    assert.equal(bg100.get(0).format, expectedFmt);
    assert.equal(bg100.get(1).format, expectedFmt);
    assert.equal(bg100.get(2).format, expectedFmt);
    assert.equal(bg100.get(3).aspect, 'depth-only');
    assert.equal(proc._textureTwins.getStats().uint32FloatTwinsCreated, 2);
    assert.equal(proc._textureTwins.getStats().stencilFloatTwinsCreated, 1);

    execBgl(rs, 2, [{ binding: 0, subtype: 1, dimension: 2 }, { binding: 1, subtype: 1, dimension: 2 }]);
    execBg2(rs, 101, 2, [
      { binding: 0, resourceId: 13 }, // r16uint -> sample_type_mismatch_forward
      { binding: 1, resourceId: 11 }, // 3D r32uint on 2D slot -> viewDimDummySubstitutions + 3d->2d
    ]);
    assert.deepEqual(gpu.validationErrors, []);
    assert.equal(rs.telemetry.bindGroupValidationFallbacks, 2);
    assert.equal(rs.telemetry.bindGroupValidationFallbackReasons.sample_type_mismatch_forward, 1);
    assert.equal(rs.telemetry.bindGroupValidationFallbackReasons.texture_dim_mismatch, 1);
    assert.equal(rs.telemetry.viewDimDummySubstitutions, 1);
    assert.equal(rs.telemetry.viewDimUnfixableKinds.get('3d->2d'), 1);

    const snap = buildGpuTelemetrySnapshot(proc);
    assert.equal(snap.renderStateDiagnostics.viewDimDummySubstitutions, 1);
    assert.equal(snap.renderStateDiagnostics.viewDimCoercions, 0);
    assert.deepEqual(snap.renderStateDiagnostics.viewDimUnfixableKinds, { '3d->2d': 1 });

    rs.destroy();
    proc.destroy();
  }
});

test('wgpu_diagnostics_summary exports viewDimDummySubstitutions, viewDimCoercions, and sanitized bounded viewDimUnfixableKinds', () => {
  assert.ok(FULL_RENDER_STATE_INT_KEYS.includes('viewDimDummySubstitutions'));
  assert.ok(FULL_RENDER_STATE_INT_KEYS.includes('viewDimCoercions'));
  assert.equal(MAX_VIEW_DIM_UNFIXABLE_KINDS, 64);

  const rawKinds = {
    '3d->2d': 16567, '2d->cube': 4.9, 'sample:uint->float': -3,
    'C:\\Users\\secret\\bad': 99, '/home/alice/path': 12, 'bad key': 5, constructor: 7, prototype: 8,
  };
  const fromObj = extractFullRenderStateStats({ viewDimDummySubstitutions: 16571, viewDimCoercions: 42, viewDimUnfixableKinds: rawKinds });
  assert.equal(fromObj.viewDimDummySubstitutions, 16571);
  assert.equal(fromObj.viewDimCoercions, 42);
  assert.deepEqual(fromObj.viewDimUnfixableKinds, { '3d->2d': 16567, '2d->cube': 4, 'sample:uint->float': 0 });
  fromObj.viewDimUnfixableKinds['3d->2d'] = 0;
  assert.equal(rawKinds['3d->2d'], 16567);

  const mapKinds = new Map();
  for (let i = 0; i < 80; i += 1) mapKinds.set(`kind_${i}->2d`, i + 1);
  mapKinds.set('__proto__', 999);
  const fromMap = extractFullRenderStateStats({ viewDimUnfixableKinds: mapKinds });
  assert.equal(Object.keys(fromMap.viewDimUnfixableKinds).length, 64);
  assert.equal(fromMap.viewDimUnfixableKinds['kind_0->2d'], 1);
  assert.equal(fromMap.viewDimUnfixableKinds['kind_63->2d'], 64);
  assert.equal(Object.prototype.hasOwnProperty.call(fromMap.viewDimUnfixableKinds, '__proto__'), false);

  const empty = extractFullRenderStateStats({ autoLayoutFallbacks: 1 });
  assert.equal(empty.viewDimDummySubstitutions, 0);
  assert.equal(empty.viewDimCoercions, 0);
  assert.equal(Object.prototype.hasOwnProperty.call(empty, 'viewDimUnfixableKinds'), false);

  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(fs.readFileSync(new URL('../web/workers/wgpu_texture_twins.js', import.meta.url), 'utf8'), sandbox);
  vm.runInNewContext(fs.readFileSync(new URL('../web/workers/wgpu_diagnostics_summary.js', import.meta.url), 'utf8'), sandbox);
  assert.ok(sandbox.globalThis.PlayGta6WgpuTextureTwins.TextureTwinManager);
  assert.ok(sandbox.globalThis.PlayGta6WgpuDiagnosticsSummary.FULL_RENDER_STATE_INT_KEYS.includes('viewDimCoercions'));
});
