import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);

const enumTables = require('../web/workers/wgpu_enum_tables.js');
const twinsMod = require('../web/workers/wgpu_texture_twins.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');

const {
  TextureTwinManager,
  MAX_TWIN_VIEWS_PER_TEXTURE,
  UINT32_TO_FLOAT_COPY_WGSL,
  UINT32_TO_FLOAT_COPY_3D_WGSL,
  STENCIL_TO_FLOAT_COPY_WGSL,
  isFloatDepthSourceFormat,
  isUint32FloatSourceFormat,
  isStencilFloatSourceFormat,
} = twinsMod;

// ---- Minimal strict WebGPU device mock (validates aspect, format, dimension, and sampleType) ----

function createStrictTwinMockGpu(opts = {}) {
  const features = new Set(
    Array.isArray(opts.features)
      ? opts.features
      : ['texture-formats-tier1', 'float32-filterable', 'depth32float-stencil8']
  );
  let nextHandle = 1;
  const validationErrors = [];
  const createdTextures = [];
  const createdBindGroups = [];
  const createdPipelines = [];
  const recordedPasses = [];

  const fail = (msg) => {
    validationErrors.push(msg);
  };

  const makeView = (tex, desc) => {
    const d = desc ? { ...desc } : {};
    const aspect = d.aspect || 'all';
    if (
      (tex.format === 'depth24plus-stencil8' || tex.format === 'depth32float-stencil8') &&
      aspect !== 'all' &&
      aspect !== 'depth-only' &&
      aspect !== 'stencil-only'
    ) {
      fail(`invalid aspect ${aspect} for ${tex.format}`);
    }
    return {
      kind: 'GPUTextureView',
      handle: nextHandle++,
      texture: tex,
      textureHandle: tex.handle,
      format: d.format || tex.format,
      dimension:
        d.dimension ||
        (tex.dimension === '3d' ? '3d' : tex.depthOrArrayLayers > 1 ? '2d-array' : '2d'),
      aspect,
      baseMipLevel: d.baseMipLevel ?? 0,
      mipLevelCount: d.mipLevelCount ?? tex.mipLevelCount - (d.baseMipLevel ?? 0),
      baseArrayLayer: d.baseArrayLayer ?? 0,
      arrayLayerCount:
        d.arrayLayerCount ??
        (tex.dimension === '3d' ? 1 : tex.depthOrArrayLayers - (d.baseArrayLayer ?? 0)),
      viewDesc: d,
      destroyed: false,
    };
  };

  const device = {
    features,
    limits: {
      maxTextureDimension1D: 8192,
      maxTextureDimension2D: 8192,
      maxTextureDimension3D: 2048,
      maxTextureArrayLayers: 256,
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 12,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 32,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createTexture(desc) {
      const size = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] ?? 1, depthOrArrayLayers: desc.size[2] ?? 1 }
        : {
            width: desc.size?.width ?? 1,
            height: desc.size?.height ?? 1,
            depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
          };
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        label: desc.label || '',
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        desc: { ...desc, size },
        destroyed: false,
        destroyCalls: 0,
        viewsCreated: [],
        createView(vDesc) {
          if (tex.destroyed) fail(`createView on destroyed texture ${tex.handle}`);
          const v = makeView(tex, vDesc);
          tex.viewsCreated.push(v);
          return v;
        },
        destroy() {
          tex.destroyCalls += 1;
          tex.destroyed = true;
          for (const v of tex.viewsCreated) v.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createSampler(desc) {
      return {
        kind: 'GPUSampler',
        handle: nextHandle++,
        desc: desc ? { ...desc } : {},
        destroyed: false,
      };
    },
    createShaderModule(desc) {
      return {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        label: desc?.label || '',
        code: desc?.code || '',
      };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        label: desc?.label || '',
        desc: { entries: (desc?.entries || []).map((e) => ({ ...e })) },
        destroyed: false,
      };
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        handle: nextHandle++,
        label: desc?.label || '',
        bindGroupLayouts: desc?.bindGroupLayouts || [],
      };
    },
    createRenderPipeline(desc) {
      const bgl0 =
        desc?.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)
          ? desc.layout.bindGroupLayouts[0]
          : device.createBindGroupLayout({ entries: [] });
      const pipe = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        label: desc?.label || '',
        desc,
        getBindGroupLayout(idx) {
          return idx === 0 ? bgl0 : device.createBindGroupLayout({ entries: [] });
        },
      };
      createdPipelines.push(pipe);
      return pipe;
    },
    createBindGroup(desc) {
      const bglEntries = desc?.layout?.desc?.entries || [];
      const bglByBinding = new Map(bglEntries.map((e) => [e.binding, e]));
      for (const entry of desc?.entries || []) {
        const le = bglByBinding.get(entry.binding);
        if (le && le.texture && entry.resource && entry.resource.kind === 'GPUTextureView') {
          const view = entry.resource;
          if (view.destroyed || (view.texture && view.texture.destroyed)) {
            fail(`bindGroup binding ${entry.binding}: destroyed texture/view`);
          }
          if (
            (view.format === 'depth24plus-stencil8' || view.format === 'depth32float-stencil8') &&
            view.aspect === 'all'
          ) {
            fail(
              `bindGroup binding ${entry.binding}: combined depth-stencil ${view.format} requires depth-only or stencil-only aspect`
            );
          }
          const expected = le.texture.sampleType || 'float';
          const effectiveFmt = enumTables.resolveEffectiveViewFormat(view.format, view.aspect);
          if (!enumTables.isTextureSampleTypeCompatible(effectiveFmt, expected, device)) {
            fail(
              `bindGroup binding ${entry.binding}: format ${effectiveFmt} (aspect=${view.aspect}) incompatible with expected sampleType ${expected}`
            );
          }
          const expectedDim = le.texture.viewDimension || '2d';
          if (view.dimension && view.dimension !== expectedDim) {
            fail(
              `bindGroup binding ${entry.binding}: viewDimension ${view.dimension} mismatches expected ${expectedDim}`
            );
          }
        }
      }
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        desc: {
          layout: desc.layout,
          entries: (desc.entries || []).map((e) => ({ binding: e.binding, resource: e.resource })),
        },
        destroyed: false,
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      const encPasses = [];
      const enc = {
        kind: 'GPUCommandEncoder',
        passes: encPasses,
        beginRenderPass(desc) {
          const rec = {
            kind: 'render',
            colorAttachments: (desc?.colorAttachments || []).map((a) => (a ? { ...a } : null)),
            depthStencilAttachment: desc?.depthStencilAttachment
              ? { ...desc.depthStencilAttachment }
              : null,
            ops: [],
            ended: false,
          };
          encPasses.push(rec);
          recordedPasses.push(rec);
          return {
            setPipeline(p) {
              rec.ops.push({ op: 'setPipeline', pipeline: p });
            },
            setBindGroup(idx, bg, offsets) {
              rec.ops.push({ op: 'setBindGroup', idx, bg, offsets });
            },
            draw(v, i, fv, fi) {
              rec.ops.push({ op: 'draw', v, i, fv, fi });
            },
            end() {
              rec.ended = true;
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encoder: enc };
        },
      };
      return enc;
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const swapchainTex = device.createTexture({
    label: 'swapchain',
    format: 'rgba8unorm',
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    usage: 0x10 | 0x04,
  });
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return swapchainTex;
    },
  };

  return {
    device,
    ctx,
    validationErrors,
    createdTextures,
    createdBindGroups,
    createdPipelines,
    recordedPasses,
  };
}

// ---- Packet encoding helpers matching playgta6_abi.h ----

function makePacket(opcode, payloadBytes, writer) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const dv = new DataView(buf);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payloadBytes, true);
  writer(dv, 8);
  return new Uint8Array(buf);
}

function concat(...parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function formatCodeOf(name) {
  const idx = enumTables.TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown format ${name}`);
  return idx;
}

function createTexture2Packet({
  id,
  width = 16,
  height = 16,
  depthOrArrayLayers = 1,
  mipLevelCount = 1,
  sampleCount = 1,
  dimension = 1, // 0=1d, 1=2d, 2=3d
  format,
  usage = 0x04 | 0x02,
}) {
  return makePacket(V2_OPCODES.CREATE_TEXTURE2, 40, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, width, true);
    dv.setUint32(o + 8, height, true);
    dv.setUint32(o + 12, depthOrArrayLayers, true);
    dv.setUint32(o + 16, mipLevelCount, true);
    dv.setUint32(o + 20, sampleCount, true);
    dv.setUint32(o + 24, usage, true);
    dv.setUint8(o + 28, dimension);
    dv.setUint8(o + 29, format);
    dv.setUint8(o + 30, 0);
    dv.setUint8(o + 31, 0);
  });
}

function bindGroupLayoutPacket(id, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, entries.length, true);
    dv.setUint32(o + 8, 0, true);
    dv.setBigUint64(o + 16, 0n, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 24 + i * 24;
      dv.setUint32(eo + 0, e.binding, true);
      dv.setUint32(eo + 4, e.visibility ?? 6, true);
      dv.setUint8(eo + 8, e.type);
      dv.setUint8(eo + 9, e.subtype ?? 0);
      dv.setUint8(eo + 10, e.dimension ?? 2);
      dv.setUint8(eo + 11, e.flags ?? 0);
      dv.setUint8(eo + 12, e.storageFormat ?? 0);
      dv.setUint16(eo + 14, e.bindingArraySize ?? 0, true);
      dv.setBigUint64(eo + 16, BigInt(e.minBindingSize ?? 0), true);
    }
  });
}

function bindGroup2Packet(id, layoutId, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, layoutId, true);
    dv.setUint32(o + 8, entries.length, true);
    dv.setUint32(o + 12, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 16 + i * 48;
      dv.setUint32(eo + 0, e.binding, true);
      dv.setUint32(eo + 4, e.type, true);
      dv.setUint32(eo + 8, e.id, true);
      dv.setUint32(eo + 12, 0, true);
      dv.setBigUint64(eo + 16, BigInt(e.offset ?? 0), true);
      dv.setBigUint64(eo + 24, BigInt(e.size ?? 0), true);
      dv.setUint8(eo + 32, e.viewFormat ?? 0);
      dv.setUint8(eo + 33, e.viewDimension ?? 0);
      dv.setUint8(eo + 34, e.aspect ?? 0);
      dv.setUint8(eo + 35, 0);
      dv.setUint16(eo + 36, e.baseMip ?? 0, true);
      dv.setUint16(eo + 38, e.mipCount ?? 0, true);
      dv.setUint16(eo + 40, e.baseLayer ?? 0, true);
      dv.setUint16(eo + 42, e.layerCount ?? 0, true);
    }
  });
}

function setBindGroup2Packet(groupIndex, bindGroupId) {
  return makePacket(V2_OPCODES.SET_BIND_GROUP2, 16, (dv, o) => {
    dv.setUint32(o + 0, groupIndex, true);
    dv.setUint32(o + 4, bindGroupId, true);
    dv.setUint32(o + 8, 0, true);
    dv.setUint32(o + 12, 0, true);
  });
}

function beginRenderPassPacket({ colors = [], depthStencil = null }) {
  return makePacket(V2_OPCODES.BEGIN_RENDER_PASS, 368, (dv, o) => {
    dv.setUint32(o + 0, colors.length, true);
    dv.setUint32(o + 4, depthStencil ? 1 : 0, true);
    for (let i = 0; i < colors.length; i += 1) {
      const c = colors[i];
      const co = o + 8 + i * 40;
      dv.setUint32(co + 0, c.textureId, true);
      dv.setUint8(co + 4, c.loadOp ?? 2);
      dv.setUint8(co + 5, c.storeOp ?? 1);
      dv.setUint8(co + 8, c.viewFormat ?? 0);
      dv.setUint8(co + 9, c.viewDimension ?? 0);
      dv.setUint8(co + 10, c.aspect ?? 0);
      dv.setUint16(co + 12, c.baseMip ?? 0, true);
      dv.setUint16(co + 14, c.mipCount ?? 0, true);
      dv.setUint16(co + 16, c.baseLayer ?? 0, true);
      dv.setUint16(co + 18, c.layerCount ?? 0, true);
      dv.setFloat32(co + 24, c.r ?? 0, true);
      dv.setFloat32(co + 28, c.g ?? 0, true);
      dv.setFloat32(co + 32, c.b ?? 0, true);
      dv.setFloat32(co + 36, c.a ?? 1, true);
    }
    if (depthStencil) {
      const d = depthStencil;
      const dsO = o + 328;
      dv.setUint32(dsO + 0, d.textureId, true);
      dv.setUint8(dsO + 4, d.depthLoadOp ?? 2);
      dv.setUint8(dsO + 5, d.depthStoreOp ?? 1);
      dv.setUint8(dsO + 6, d.stencilLoadOp ?? 0);
      dv.setUint8(dsO + 7, d.stencilStoreOp ?? 0);
      dv.setUint8(dsO + 8, d.viewFormat ?? 0);
      dv.setUint8(dsO + 9, d.viewDimension ?? 0);
      dv.setUint8(dsO + 10, d.aspect ?? 0);
      dv.setUint16(dsO + 12, d.baseMip ?? 0, true);
      dv.setUint16(dsO + 14, d.mipCount ?? 0, true);
      dv.setUint16(dsO + 16, d.baseLayer ?? 0, true);
      dv.setUint16(dsO + 18, d.layerCount ?? 0, true);
      dv.setFloat32(dsO + 24, d.depthClearValue ?? 1.0, true);
      dv.setUint32(dsO + 28, d.stencilClearValue ?? 0, true);
      dv.setUint8(dsO + 32, d.depthReadOnly ? 1 : 0);
      dv.setUint8(dsO + 33, d.stencilReadOnly ? 1 : 0);
    }
  });
}

function endRenderPassPacket() {
  return makePacket(V2_OPCODES.END_RENDER_PASS, 0, () => {});
}

function presentPacket() {
  return makePacket(OPCODES.PRESENT, 0, () => {});
}

function createShaderModulePacket(id, code, stage) {
  const bytes = new TextEncoder().encode(code);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, 16 + bytes.byteLength, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, stage, true);
    dv.setUint32(o + 8, bytes.byteLength, true);
    dv.setUint32(o + 12, 0, true);
    new Uint8Array(dv.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function createRenderPipeline2Packet(id, vsId, fsId, targetFormatCode) {
  return makePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, 16 + 376, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, vsId, true);
    dv.setUint32(o + 8, fsId, true);
    dv.setUint32(o + 12, 0, true);
    const k = o + 16;
    dv.setUint32(k + 20, 1, true);
    dv.setUint8(k + 24, targetFormatCode);
    dv.setUint8(k + 25, 0);
    dv.setUint8(k + 26, 0xf);
    dv.setUint8(k + 122, 2);
    dv.setUint8(k + 152, 3);
    dv.setUint32(k + 160, 1, true);
    dv.setUint32(k + 164, 0xffffffff, true);
  });
}

function setPipelinePacket(id) {
  return makePacket(OPCODES.SET_PIPELINE, 4, (dv, o) => { dv.setUint32(o, id, true); });
}

function drawPacket(vertexCount = 3) {
  return makePacket(OPCODES.DRAW, 16, (dv, o) => {
    dv.setUint32(o + 0, vertexCount, true);
    dv.setUint32(o + 4, 1, true);
    dv.setUint32(o + 8, 0, true);
    dv.setUint32(o + 12, 0, true);
  });
}

// ============================================================================
// Tests
// ============================================================================

test('r32uint -> r32float/r16float bitcast twin: 2D array, 3D volume depthSlice, fallback, cache & teardown', () => {
  assert.equal(isUint32FloatSourceFormat('r32uint'), true);
  assert.equal(isUint32FloatSourceFormat('  R32UINT  '), true);
  assert.equal(isUint32FloatSourceFormat('r16uint'), false);
  assert.equal(isUint32FloatSourceFormat('r32float'), false);
  assert.match(UINT32_TO_FLOAT_COPY_WGSL, /texture_2d<u32>/);
  assert.match(UINT32_TO_FLOAT_COPY_WGSL, /bitcast<f32>/);
  assert.match(UINT32_TO_FLOAT_COPY_3D_WGSL, /texture_3d<u32>/);
  assert.match(UINT32_TO_FLOAT_COPY_3D_WGSL, /bitcast<f32>/);

  const gpuF32 = createStrictTwinMockGpu({ features: ['float32-filterable'] });
  const gpuNoF32 = createStrictTwinMockGpu({ features: [] });
  const mgr = new TextureTwinManager(gpuF32.device);

  assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'float'), true);
  assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'depth'), false);
  assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'uint'), false);
  assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'unfilterable-float'), true);

  // 2D-array + 2 mips r32uint
  const tex2d = gpuF32.device.createTexture({
    format: 'r32uint',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 2 },
    mipLevelCount: 2,
    usage: 0x04 | 0x08 | 0x10,
  });
  // Non-float sampleType does not allocate a bitcast twin.
  assert.equal(mgr.getOrCreateTwinView(10, tex2d, null, {}, 'uint'), null);
  assert.equal(mgr.getOrCreateTwinView(10, tex2d, null, {}, 'depth'), null);

  const v2d = mgr.getOrCreateTwinView(10, tex2d, null, { dimension: '2d-array' }, 'float');
  assert.ok(v2d);
  assert.equal(v2d.format, 'r32float');
  assert.equal(v2d.dimension, '2d-array');
  assert.equal(v2d.aspect, 'all');
  // Cached hit
  assert.equal(mgr.getOrCreateTwinView(10, tex2d, null, { dimension: '2d-array' }, 'float'), v2d);
  assert.equal(mgr.getStats().twinViewHits, 1);

  // 3D r32uint volume: 4x4x4, 2 mips -> mip 0 (4 slices) + mip 1 (2 slices) = 6 slice passes
  const tex3d = gpuF32.device.createTexture({
    format: 'r32uint',
    dimension: '3d',
    size: { width: 4, height: 4, depthOrArrayLayers: 4 },
    mipLevelCount: 2,
    usage: 0x04 | 0x08,
  });
  const v3d = mgr.getOrCreateTwinView(11, tex3d, null, { dimension: '3d' }, 'float');
  assert.ok(v3d);
  assert.equal(v3d.format, 'r32float');
  assert.equal(v3d.dimension, '3d');
  assert.equal(mgr.getStats().uint32FloatTwinsCreated, 2);
  assert.equal(mgr.dirtyCount, 2);

  // Unsupported 1D & MSAA return null
  const tex1d = gpuF32.device.createTexture({
    format: 'r32uint',
    dimension: '1d',
    size: { width: 16, height: 1, depthOrArrayLayers: 1 },
    usage: 0x04,
  });
  assert.equal(mgr.getOrCreateTwinView(12, tex1d, null, {}, 'float'), null);
  const texMs = gpuF32.device.createTexture({
    format: 'r32uint',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    sampleCount: 4,
    usage: 0x04,
  });
  assert.equal(mgr.getOrCreateTwinView(13, texMs, null, {}, 'float'), null);

  // Refresh both: 2D (2 mips * 2 layers = 4 passes) + 3D (4 + 2 = 6 passes) = 10 passes
  const enc1 = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc1), 2);
  assert.equal(mgr.dirtyCount, 0);
  assert.equal(enc1.passes.length, 10);
  assert.deepEqual(gpuF32.validationErrors, []);
  assert.equal(mgr.getStats().uint32FloatTwinCopies, 2);

  // Inspect 2D bitcast passes
  const passes2d = enc1.passes.slice(0, 4);
  for (const p of passes2d) {
    const pipe = p.ops.find((o) => o.op === 'setPipeline').pipeline;
    assert.match(pipe.desc.fragment.module.code, /texture_2d<u32>/);
    assert.match(pipe.desc.fragment.module.code, /bitcast<f32>/);
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.format, 'r32uint');
    assert.equal(srcView.dimension, '2d');
    assert.equal(srcView.aspect, 'all');
    assert.equal(p.colorAttachments[0].view.format, 'r32float');
  }

  // Inspect 3D instanced depthSlice bitcast passes
  const passes3d = enc1.passes.slice(4);
  assert.equal(passes3d.length, 6);
  assert.deepEqual(
    passes3d.map((p) => p.colorAttachments[0].depthSlice),
    [0, 1, 2, 3, 0, 1]
  );
  assert.deepEqual(
    passes3d.map((p) => p.ops.find((o) => o.op === 'draw').fi),
    [0, 1, 2, 3, 0, 1]
  );
  for (const p of passes3d) {
    const pipe = p.ops.find((o) => o.op === 'setPipeline').pipeline;
    assert.match(pipe.desc.fragment.module.code, /texture_3d<u32>/);
    assert.match(pipe.desc.fragment.module.code, /bitcast<f32>/);
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.format, 'r32uint');
    assert.equal(srcView.dimension, '3d');
  }

  // Clean fast path & write coalescing
  assert.equal(mgr.refreshPendingTwins(gpuF32.device.createCommandEncoder()), 0);
  mgr.markTextureWritten(11);
  mgr.markTextureObjectWritten(tex3d);
  assert.equal(mgr.dirtyCount, 1);
  const enc2 = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc2), 1);
  assert.equal(enc2.passes.length, 6);
  assert.equal(mgr.getStats().uint32FloatTwinCopies, 3);

  // View cache bounded to MAX_TWIN_VIEWS_PER_TEXTURE
  const texMany = gpuF32.device.createTexture({
    format: 'r32uint',
    dimension: '2d',
    size: { width: 8, height: 8, depthOrArrayLayers: 70 },
    usage: 0x04,
  });
  for (let l = 0; l < 70; l += 1) {
    mgr.getOrCreateTwinView(14, texMany, null, { dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }, 'float');
  }
  assert.equal(mgr._normTwinSources.get(14).views.length, MAX_TWIN_VIEWS_PER_TEXTURE);

  // Fallback without float32-filterable -> r16float (both 2D and 3D)
  const mgrNoF32 = new TextureTwinManager(gpuNoF32.device);
  const t2NoF32 = gpuNoF32.device.createTexture({
    format: 'r32uint',
    dimension: '2d',
    size: { width: 8, height: 8, depthOrArrayLayers: 1 },
    usage: 0x04,
  });
  const t3NoF32 = gpuNoF32.device.createTexture({
    format: 'r32uint',
    dimension: '3d',
    size: { width: 4, height: 4, depthOrArrayLayers: 2 },
    usage: 0x04,
  });
  assert.equal(mgrNoF32.getOrCreateTwinView(20, t2NoF32, null, {}, 'float').format, 'r16float');
  assert.equal(mgrNoF32.getOrCreateTwinView(21, t3NoF32, null, { dimension: '3d' }, 'float').format, 'r16float');
  assert.equal(mgrNoF32.refreshPendingTwins(gpuNoF32.device.createCommandEncoder()), 2);
  assert.deepEqual(gpuNoF32.validationErrors, []);

  // Clean destroyTexture & onDeviceLost
  const twin10 = mgr._normTwinSources.get(10).twinTexture;
  const twin11 = mgr._normTwinSources.get(11).twinTexture;
  assert.equal(mgr.destroyTexture(10), true);
  assert.equal(twin10.destroyed, true);
  assert.equal(twin10.destroyCalls, 1);
  assert.equal(mgr.destroyTexture(10), false);
  mgr.onDeviceLost();
  assert.equal(twin11.destroyed, true);
  assert.equal(twin11.destroyCalls, 1);
  assert.equal(mgr.hasAnyTwins(), false);
  assert.equal(mgr._uint32FloatCopyPipelines.size, 0);
  assert.equal(mgr._uint32FloatShaderModule, null);
  assert.equal(mgr._uint32Float3dShaderModule, null);
});

test('r16unorm -> depth32float shadow twin and coexistence with norm16 float twin on the same texId', () => {
  assert.equal(isFloatDepthSourceFormat('r16unorm'), true);
  assert.equal(isFloatDepthSourceFormat('  R16UNORM '), true);
  assert.equal(isFloatDepthSourceFormat('r32float'), true);
  assert.equal(isFloatDepthSourceFormat('rg16unorm'), false);
  assert.equal(isFloatDepthSourceFormat('r16snorm'), false);

  const gpu = createStrictTwinMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  assert.equal(mgr.canCreateTwinForFormat('r16unorm', 'r16unorm', 'depth'), true);
  assert.equal(mgr.canCreateTwinForFormat('r16unorm', 'r16unorm', 'float'), true);
  assert.equal(mgr.canCreateTwinForFormat('rg16unorm', 'rg16unorm', 'depth'), false);

  // 2D-array r16unorm shadow map
  const r16 = gpu.device.createTexture({
    format: 'r16unorm',
    dimension: '2d',
    size: { width: 32, height: 32, depthOrArrayLayers: 2 },
    mipLevelCount: 2,
    usage: 0x04 | 0x10,
  });

  // 3D r16unorm cannot create a depth twin (WebGPU depth textures are 2D only)
  const r16_3d = gpu.device.createTexture({
    format: 'r16unorm',
    dimension: '3d',
    size: { width: 8, height: 8, depthOrArrayLayers: 4 },
    usage: 0x04,
  });
  assert.equal(mgr.getOrCreateTwinView(31, r16_3d, null, { dimension: '3d' }, 'depth'), null);

  // Request BOTH a depth twin AND a float (norm16) twin for the exact same r16unorm texId!
  const depthView = mgr.getOrCreateTwinView(30, r16, null, { dimension: '2d-array' }, 'depth');
  const floatView = mgr.getOrCreateTwinView(30, r16, null, { dimension: '2d-array' }, 'float');
  assert.ok(depthView && floatView);
  assert.equal(depthView.format, 'depth32float');
  assert.equal(floatView.format, 'r32float');
  assert.equal(mgr.getStats().floatDepthTwinsCreated, 1);
  assert.equal(mgr.getStats().norm16TwinsCreated, 1);
  assert.equal(mgr.dirtyCount, 2);

  const enc1 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc1), 2);
  // 4 depth-only passes + 4 color passes = 8 passes
  assert.equal(enc1.passes.length, 8);
  assert.deepEqual(gpu.validationErrors, []);

  for (const p of enc1.passes.slice(0, 4)) {
    assert.equal(p.colorAttachments.length, 0);
    assert.equal(p.depthStencilAttachment.view.format, 'depth32float');
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.format, 'r16unorm');
    const pipe = p.ops.find((o) => o.op === 'setPipeline').pipeline;
    assert.match(pipe.desc.fragment.module.code, /@builtin\(frag_depth\)/);
  }

  // Writing to texId 30 dirties and refreshes BOTH twins!
  mgr.markTextureWritten(30);
  assert.equal(mgr.dirtyCount, 2);
  assert.equal(mgr.refreshPendingTwins(gpu.device.createCommandEncoder()), 2);
  assert.equal(mgr.getStats().floatDepthTwinCopies, 2);
  assert.equal(mgr.getStats().norm16TwinCopies, 2);

  // Destroying texId 30 destroys BOTH twin textures cleanly.
  const depthTwinTex = mgr._depthTwinSources.get(30).twinTexture;
  const floatTwinTex = mgr._normTwinSources.get(30).twinTexture;
  assert.equal(mgr.destroyTexture(30), true);
  assert.equal(depthTwinTex.destroyed, true);
  assert.equal(floatTwinTex.destroyed, true);
  assert.equal(mgr.hasAnyTwins(), false);
});

test('stencil8 -> r32float/r16float twin: combined depth-stencil stencil-only, standalone stencil8, & coexistence with depth twin', () => {
  assert.equal(isStencilFloatSourceFormat('stencil8'), true);
  assert.equal(isStencilFloatSourceFormat(' STENCIL8 '), true);
  assert.equal(isStencilFloatSourceFormat('depth24plus-stencil8'), false);
  assert.match(STENCIL_TO_FLOAT_COPY_WGSL, /texture_2d<u32>/);
  assert.match(STENCIL_TO_FLOAT_COPY_WGSL, /return f32\(u\)/);

  const gpuF32 = createStrictTwinMockGpu({ features: ['float32-filterable', 'depth32float-stencil8'] });
  const gpuNoF32 = createStrictTwinMockGpu({ features: ['depth32float-stencil8'] });
  const mgr = new TextureTwinManager(gpuF32.device);

  assert.equal(mgr.canCreateTwinForFormat('stencil8', 'stencil8', 'float'), true);
  assert.equal(mgr.canCreateTwinForFormat('depth24plus-stencil8', 'stencil8', 'float'), true);
  assert.equal(mgr.canCreateTwinForFormat('depth32float-stencil8', 'stencil8', 'float'), true);
  assert.equal(mgr.canCreateTwinForFormat('stencil8', 'stencil8', 'depth'), false);
  assert.equal(mgr.canCreateTwinForFormat('stencil8', 'stencil8', 'uint'), false);

  // 1. Combined depth24plus-stencil8 sampled with aspect: 'stencil-only' -> srcView uses aspect: 'stencil-only'
  const d24s8 = gpuF32.device.createTexture({
    format: 'depth24plus-stencil8',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 2 },
    mipLevelCount: 1,
    usage: 0x04 | 0x10,
  });
  const vD24Stencil = mgr.getOrCreateTwinView(
    40,
    d24s8,
    null,
    { dimension: '2d-array', aspect: 'stencil-only' },
    'float'
  );
  assert.ok(vD24Stencil);
  assert.equal(vD24Stencil.format, 'r32float');
  assert.equal(vD24Stencil.aspect, 'all');
  assert.equal(vD24Stencil.dimension, '2d-array');

  // 2. Combined depth32float-stencil8 sampled BOTH as depth-only AND as stencil-only simultaneously!
  const d32s8 = gpuF32.device.createTexture({
    format: 'depth32float-stencil8',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    usage: 0x04 | 0x10,
  });
  const vD32Depth = mgr.getOrCreateTwinView(41, d32s8, null, { dimension: '2d', aspect: 'depth-only' }, 'float');
  const vD32Stencil = mgr.getOrCreateTwinView(41, d32s8, null, { dimension: '2d', aspect: 'stencil-only' }, 'float');
  assert.ok(vD32Depth && vD32Stencil);
  assert.notEqual(vD32Depth.textureHandle, vD32Stencil.textureHandle);
  assert.equal(vD32Depth.format, 'r32float');
  assert.equal(vD32Stencil.format, 'r32float');

  // 3. Standalone stencil8 texture -> srcView uses aspect: 'all'
  const s8 = gpuF32.device.createTexture({
    format: 'stencil8',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    usage: 0x04 | 0x10,
  });
  const vS8 = mgr.getOrCreateTwinView(42, s8, null, { dimension: '2d' }, 'float');
  assert.ok(vS8);
  assert.equal(vS8.format, 'r32float');
  assert.equal(vS8.aspect, 'all');

  assert.equal(mgr.getStats().stencilFloatTwinsCreated, 3);
  assert.equal(mgr.getStats().depthTwinsCreated, 1);

  const enc = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc), 4);
  // 1 depth pass (d32s8 depth-only) + 2 stencil passes (d24s8 2 layers) + 1 (d32s8 stencil-only) + 1 (s8 all) = 5 passes
  assert.equal(enc.passes.length, 5);
  assert.deepEqual(gpuF32.validationErrors, []);
  assert.equal(mgr.getStats().stencilFloatTwinCopies, 3);
  assert.equal(mgr.getStats().depthTwinCopies, 1);

  // Verify exact source view aspects for each pass
  const depthPass = enc.passes[0];
  assert.equal(
    depthPass.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource.aspect,
    'depth-only'
  );
  // d24s8 (2 layers) & d32s8 (1 layer) stencil passes MUST use 'stencil-only'
  for (const p of enc.passes.slice(1, 4)) {
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.aspect, 'stencil-only');
    const pipe = p.ops.find((o) => o.op === 'setPipeline').pipeline;
    assert.match(pipe.desc.fragment.module.code, /return f32\(u\)/);
  }
  // Standalone stencil8 pass MUST use aspect: 'all'
  const s8Pass = enc.passes[4];
  const s8SrcView = s8Pass.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
  assert.equal(s8SrcView.format, 'stencil8');
  assert.equal(s8SrcView.aspect, 'all');

  // Marking d32s8 (texId 41) written refreshes BOTH its depth twin and its stencil twin
  mgr.markTextureWritten(41);
  assert.equal(mgr.dirtyCount, 2);
  assert.equal(mgr.refreshPendingTwins(gpuF32.device.createCommandEncoder()), 2);
  assert.equal(mgr.getStats().depthTwinCopies, 2);
  assert.equal(mgr.getStats().stencilFloatTwinCopies, 4);

  // Fallback without float32-filterable -> r16float
  const mgrNoF32 = new TextureTwinManager(gpuNoF32.device);
  const d32s8NoF32 = gpuNoF32.device.createTexture({
    format: 'depth32float-stencil8',
    dimension: '2d',
    size: { width: 8, height: 8, depthOrArrayLayers: 1 },
    usage: 0x04 | 0x10,
  });
  const vNoF32 = mgrNoF32.getOrCreateTwinView(
    50,
    d32s8NoF32,
    null,
    { dimension: '2d', aspect: 'stencil-only' },
    'float'
  );
  assert.equal(vNoF32.format, 'r16float');
  assert.equal(mgrNoF32.refreshPendingTwins(gpuNoF32.device.createCommandEncoder()), 1);
  assert.deepEqual(gpuNoF32.validationErrors, []);

  // Clean destroyTexture & onDeviceLost
  const d32DepthTwin = mgr._depthTwinSources.get(41).twinTexture;
  const d32StencilTwin = mgr._normTwinSources.get(41).twinTexture;
  assert.equal(mgr.destroyTexture(41), true);
  assert.equal(d32DepthTwin.destroyed, true);
  assert.equal(d32StencilTwin.destroyed, true);
  mgr.onDeviceLost();
  assert.equal(mgr.hasAnyTwins(), false);
  assert.equal(mgr._stencilFloatCopyPipelines.size, 0);
  assert.equal(mgr._stencilFloatShaderModule, null);
});

test('End-to-end worker pipeline: r32uint (2D+3D), r16unorm->depth, and stencil8/stencil-only bind real twins with 0 fallbacks', () => {
  const gpu = createStrictTwinMockGpu({
    features: ['texture-formats-tier1', 'float32-filterable', 'depth32float-stencil8'],
  });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  installTexturePackets(processor);

  const stream = concat(
    createShaderModulePacket(921, '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }', 0),
    createShaderModulePacket(922, '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }', 1),
    createRenderPipeline2Packet(923, 921, 922, formatCodeOf('rgba8unorm')),
    // 200: 2D r32uint, 201: 3D r32uint, 202: r16unorm shadow, 203: depth24plus-stencil8, 204: stencil8, 205: color RT
    createTexture2Packet({ id: 200, width: 16, height: 16, format: formatCodeOf('r32uint'), usage: 0x04 | 0x10 }),
    createTexture2Packet({
      id: 201,
      width: 4,
      height: 4,
      depthOrArrayLayers: 4,
      dimension: 2, // 3d
      format: formatCodeOf('r32uint'),
      usage: 0x04 | 0x08,
    }),
    createTexture2Packet({ id: 202, width: 16, height: 16, format: formatCodeOf('r16unorm'), usage: 0x04 | 0x10 }),
    createTexture2Packet({
      id: 203,
      width: 16,
      height: 16,
      format: formatCodeOf('depth24plus-stencil8'),
      usage: 0x04 | 0x10,
    }),
    createTexture2Packet({ id: 204, width: 16, height: 16, format: formatCodeOf('stencil8'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 205, width: 16, height: 16, format: formatCodeOf('rgba8unorm'), usage: 0x04 | 0x10 }),
    // Layout 300:
    //   binding 0: float 2d (r32uint 2D -> r32float twin)
    //   binding 1: float 3d (r32uint 3D -> r32float 3D twin)
    //   binding 2: depth 2d (r16unorm -> depth32float twin)
    //   binding 3: float 2d (depth24plus-stencil8 stencil-only -> r32float twin)
    //   binding 4: float 2d (stencil8 -> r32float twin)
    bindGroupLayoutPacket(300, [
      { binding: 0, visibility: 6, type: 2, subtype: 0, dimension: 2 },
      { binding: 1, visibility: 6, type: 2, subtype: 0, dimension: 6 }, // 3d
      { binding: 2, visibility: 6, type: 2, subtype: 2, dimension: 2 }, // depth
      { binding: 3, visibility: 6, type: 2, subtype: 0, dimension: 2 },
      { binding: 4, visibility: 6, type: 2, subtype: 0, dimension: 2 },
    ]),
    bindGroup2Packet(400, 300, [
      { binding: 0, type: 1, id: 200 },
      { binding: 1, type: 1, id: 201, viewDimension: 6 },
      { binding: 2, type: 1, id: 202 },
      { binding: 3, type: 1, id: 203, aspect: 2 }, // 2 = stencil-only
      { binding: 4, type: 1, id: 204 },
    ]),
    // Pass 1 writes r16unorm (202) as color target (clear-only skips wasted pre-clear copy)
    beginRenderPassPacket({ colors: [{ textureId: 202, loadOp: 2, storeOp: 1 }] }),
    endRenderPassPacket(),
    // Pass 2 binds group 400 and draws -> refreshes all 5 twins
    beginRenderPassPacket({ colors: [{ textureId: 205, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(923),
    setBindGroup2Packet(0, 400),
    drawPacket(),
    endRenderPassPacket(),
    // Pass 3 writes r16unorm (202) again -> Pass 4 draws -> refreshes floatDepth twin a second time
    beginRenderPassPacket({ colors: [{ textureId: 202, loadOp: 2, storeOp: 1 }] }),
    endRenderPassPacket(),
    beginRenderPassPacket({ colors: [{ textureId: 205, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(923),
    setBindGroup2Packet(0, 400),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors');
  assert.equal(handler.telemetry.bindGroupValidationFallbacks, 0, 'zero dummy fallbacks');

  const bg = processor.bindGroups.get(400);
  const desc = handler.bindGroupDescriptors.get(400);
  assert.ok(bg && desc);
  for (let i = 0; i < 5; i += 1) {
    assert.equal(desc.resources[i].isDummy, false, `binding ${i} must not be dummy`);
    assert.equal(desc.resources[i].isTwinView, true, `binding ${i} must be twin view`);
  }
  assert.equal(bg.desc.entries[0].resource.format, 'r32float');
  assert.equal(bg.desc.entries[0].resource.dimension, '2d');
  assert.equal(bg.desc.entries[1].resource.format, 'r32float');
  assert.equal(bg.desc.entries[1].resource.dimension, '3d');
  assert.equal(bg.desc.entries[2].resource.format, 'depth32float');
  assert.equal(bg.desc.entries[3].resource.format, 'r32float');
  assert.equal(bg.desc.entries[4].resource.format, 'r32float');

  const stats = processor.getTextureTwinStats();
  assert.equal(stats.uint32FloatTwinsCreated, 2);
  assert.equal(stats.uint32FloatTwinCopies, 2);
  assert.equal(stats.floatDepthTwinsCreated, 1);
  assert.equal(stats.floatDepthTwinCopies, 2);
  assert.equal(stats.stencilFloatTwinsCreated, 2);
  assert.equal(stats.stencilFloatTwinCopies, 2);
  assert.equal(stats.dirtyCount, 0);

  processor.destroy();
});

test('Classic Web Worker VM exposes new bitcast, float-depth, and stencil twin helpers', () => {
  const sandbox = { Map, Set, Math, Number, Array, Object, console };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  const filePath = path.join(REPO_ROOT, 'web/workers/wgpu_texture_twins.js');
  vm.runInContext(fs.readFileSync(filePath, 'utf8'), ctx, { filename: filePath });
  const api = sandbox.PlayGta6WgpuTextureTwins;
  assert.ok(api);
  assert.equal(api.isUint32FloatSourceFormat('r32uint'), true);
  assert.equal(api.isStencilFloatSourceFormat('stencil8'), true);
  assert.equal(api.isFloatDepthSourceFormat('r16unorm'), true);
  assert.equal(typeof api.UINT32_TO_FLOAT_COPY_WGSL, 'string');
  assert.equal(typeof api.UINT32_TO_FLOAT_COPY_3D_WGSL, 'string');
  assert.equal(typeof api.STENCIL_TO_FLOAT_COPY_WGSL, 'string');
});
