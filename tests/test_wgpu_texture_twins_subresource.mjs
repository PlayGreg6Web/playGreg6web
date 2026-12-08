// #2419: Deferred / attachment-excluded / subresource-granular texture-twin refresh tests.
// Covers wgpu_texture_twins_refresh.js, wgpu_texture_twins.js, wgpu_lazy_render_pass.js,
// wgpu_twin_lazy_refresh.js (?twinLazy=1), WRITE_TEXTURE, CopyTexture, and classic Worker VM.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

const enumTables = require('../web/workers/wgpu_enum_tables.js');
const refreshMod = require('../web/workers/wgpu_texture_twins_refresh.js');
const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');
const { installIfEnabled } = require('../web/workers/wgpu_twin_lazy_refresh.js');
const { WgpuCommandProcessor, OPCODES, OPCODE_COPY_TEXTURE } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');

const SIMPLE_VS = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const SIMPLE_FS = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const SAMPLE_FS = '@group(0) @binding(0) var t0: texture_2d<f32>; @fragment fn fs_main() -> @location(0) vec4<f32> { return textureLoad(t0, vec2<i32>(0, 0), 0); }';

function createMockGpu() {
  let nextHandle = 1;
  const recordedPasses = [];
  const validationErrors = [];

  const makeView = (tex, desc) => {
    const d = desc ? { ...desc } : {};
    return {
      kind: 'GPUTextureView',
      handle: nextHandle++,
      texture: tex,
      textureHandle: tex.handle,
      format: d.format || tex.format,
      dimension: d.dimension || (tex.dimension === '3d' ? '3d' : tex.depthOrArrayLayers > 1 ? '2d-array' : '2d'),
      aspect: d.aspect || 'all',
      baseMipLevel: d.baseMipLevel ?? 0,
      mipLevelCount: d.mipLevelCount ?? (tex.mipLevelCount - (d.baseMipLevel ?? 0)),
      baseArrayLayer: d.baseArrayLayer ?? 0,
      arrayLayerCount: d.arrayLayerCount ?? (tex.dimension === '3d' ? 1 : tex.depthOrArrayLayers - (d.baseArrayLayer ?? 0)),
      viewDesc: d,
      destroyed: false,
    };
  };

  const device = {
    features: new Set(['texture-formats-tier1', 'float32-filterable', 'depth32float-stencil8']),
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
        createView(vDesc) { return makeView(tex, vDesc); },
        destroy() { tex.destroyed = true; },
      };
      return tex;
    },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createSampler(desc) { return { kind: 'GPUSampler', handle: nextHandle++, desc: desc ? { ...desc } : {} }; },
    createShaderModule(desc) { return { kind: 'GPUShaderModule', handle: nextHandle++, label: desc?.label || '', code: desc?.code || '' }; },
    createBindGroupLayout(desc) { return { kind: 'GPUBindGroupLayout', handle: nextHandle++, label: desc?.label || '', desc: { entries: (desc?.entries || []).map((e) => ({ ...e })) } }; },
    createPipelineLayout(desc) { return { kind: 'GPUPipelineLayout', handle: nextHandle++, label: desc?.label || '', bindGroupLayouts: desc?.bindGroupLayouts || [] }; },
    createRenderPipeline(desc) {
      const bgl0 = desc?.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)
        ? desc.layout.bindGroupLayouts[0]
        : device.createBindGroupLayout({ entries: [] });
      return { kind: 'GPURenderPipeline', handle: nextHandle++, label: desc?.label || '', desc, getBindGroupLayout: () => bgl0 };
    },
    createComputePipeline(desc) {
      const bgl0 = desc?.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)
        ? desc.layout.bindGroupLayouts[0]
        : device.createBindGroupLayout({ entries: [] });
      return { kind: 'GPUComputePipeline', handle: nextHandle++, label: desc?.label || '', desc, getBindGroupLayout: () => bgl0 };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc: { layout: desc.layout, entries: (desc.entries || []).map((e) => ({ binding: e.binding, resource: e.resource })) }, destroyed: false };
    },
    createCommandEncoder() {
      const encPasses = [];
      let openPass = false;
      return {
        kind: 'GPUCommandEncoder',
        passes: encPasses,
        beginRenderPass(desc) {
          if (openPass) validationErrors.push('nested beginRenderPass');
          openPass = true;
          const rec = {
            kind: 'render',
            colorAttachments: (desc?.colorAttachments || []).map((a) => (a ? { ...a } : null)),
            depthStencilAttachment: desc?.depthStencilAttachment ? { ...desc.depthStencilAttachment } : null,
            ops: [],
            pipelineLabel: '',
            ended: false,
          };
          encPasses.push(rec);
          recordedPasses.push(rec);
          return {
            setPipeline(p) { rec.pipelineLabel = (p && p.label) || ''; rec.ops.push({ op: 'setPipeline', pipeline: p }); },
            setBindGroup(idx, bg, offsets) { rec.ops.push({ op: 'setBindGroup', idx, bg, offsets }); },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw(v, i, fv, fi) { rec.ops.push({ op: 'draw', v, i, fv, fi }); },
            drawIndexed(...args) { rec.ops.push({ op: 'drawIndexed', args }); },
            end() { openPass = false; rec.ended = true; },
          };
        },
        beginComputePass() {
          if (openPass) validationErrors.push('nested beginComputePass');
          openPass = true;
          const rec = { kind: 'compute', ops: [], ended: false };
          encPasses.push(rec);
          recordedPasses.push(rec);
          return {
            setPipeline(p) { rec.ops.push({ op: 'setPipeline', pipeline: p }); },
            setBindGroup(idx, bg) { rec.ops.push({ op: 'setBindGroup', idx, bg }); },
            dispatchWorkgroups(x, y, z) { rec.ops.push({ op: 'dispatch', x, y, z }); },
            end() { openPass = false; rec.ended = true; },
          };
        },
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        copyBufferToBuffer() {},
        finish() {
          if (openPass) validationErrors.push('finish with open pass');
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };

  const swapTex = device.createTexture({ label: 'swapchain', format: 'rgba8unorm', size: { width: 32, height: 32, depthOrArrayLayers: 1 }, usage: 0x10 | 0x04 });
  const ctx = { configure() {}, getCurrentTexture: () => swapTex };
  return { device, ctx, swapTex, recordedPasses, validationErrors };
}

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
  for (const p of parts) { out.set(p, off); off += p.byteLength; }
  return out;
}

function formatCodeOf(name) {
  const idx = enumTables.TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown format ${name}`);
  return idx;
}

function createTexture2Packet({ id, width = 16, height = 16, depthOrArrayLayers = 1, mipLevelCount = 1, dimension = 1, format, usage = 0x04 | 0x02 | 0x10 }) {
  return makePacket(V2_OPCODES.CREATE_TEXTURE2, 40, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, width, true);
    dv.setUint32(o + 8, height, true);
    dv.setUint32(o + 12, depthOrArrayLayers, true);
    dv.setUint32(o + 16, mipLevelCount, true);
    dv.setUint32(o + 20, 1, true);
    dv.setUint32(o + 24, usage, true);
    dv.setUint8(o + 28, dimension);
    dv.setUint8(o + 29, format);
  });
}

function writeTexturePacket({ id, mipLevel = 0, originZ = 0, width = 8, height = 8, depth = 1, bpp = 4 }) {
  const bytesPerRow = Math.ceil((width * bpp) / 256) * 256;
  const dataLen = bytesPerRow * height * depth;
  return makePacket(OPCODES.WRITE_TEXTURE, 48 + dataLen, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, mipLevel, true);
    dv.setUint32(o + 8, 0, true);
    dv.setUint32(o + 12, 0, true);
    dv.setUint32(o + 16, originZ, true);
    dv.setUint32(o + 20, width, true);
    dv.setUint32(o + 24, height, true);
    dv.setUint32(o + 28, depth, true);
    dv.setUint32(o + 32, bytesPerRow, true);
    dv.setUint32(o + 36, height, true);
    dv.setUint32(o + 40, dataLen, true);
  });
}

function copyTexturePacket({ srcId, dstId, dstMip = 0, srcMip = 0, dstZ = 0, srcZ = 0, width = 8, height = 8, depth = 1 }) {
  return makePacket(OPCODE_COPY_TEXTURE, 56, (dv, o) => {
    dv.setUint32(o + 0, dstId, true);
    dv.setUint32(o + 4, srcId, true);
    dv.setUint32(o + 8, dstMip, true);
    dv.setUint32(o + 12, srcMip, true);
    dv.setUint32(o + 16, 0, true);
    dv.setUint32(o + 20, 0, true);
    dv.setUint32(o + 24, dstZ, true);
    dv.setUint32(o + 28, 0, true);
    dv.setUint32(o + 32, 0, true);
    dv.setUint32(o + 36, srcZ, true);
    dv.setUint32(o + 40, width, true);
    dv.setUint32(o + 44, height, true);
    dv.setUint32(o + 48, depth, true);
    dv.setUint32(o + 52, 0, true);
  });
}

function createShaderPacket(id, code, stage) {
  const bytes = new TextEncoder().encode(code);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, 16 + bytes.byteLength, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, stage, true);
    dv.setUint32(o + 8, bytes.byteLength, true);
    new Uint8Array(dv.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function createRenderPipeline2Packet(id, vsId, fsId, targetFmt, depthFmt = 0, layoutId = 0) {
  return makePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, 16 + 376, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, vsId, true);
    dv.setUint32(o + 8, fsId, true);
    dv.setUint32(o + 12, layoutId, true);
    const k = o + 16;
    dv.setUint32(k + 20, 1, true);
    dv.setUint8(k + 24, targetFmt);
    dv.setUint8(k + 26, 0xf);
    dv.setUint8(k + 120, depthFmt);
    dv.setUint8(k + 122, 2);
    dv.setUint8(k + 152, 3);
    dv.setUint32(k + 160, 1, true);
    dv.setUint32(k + 164, 0xffffffff, true);
  });
}

function pipelineLayoutPacket(id, bglIds) {
  return makePacket(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + bglIds.length * 4, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, bglIds.length, true);
    for (let i = 0; i < bglIds.length; i += 1) dv.setUint32(o + 24 + i * 4, bglIds[i], true);
  });
}

function bindGroupLayoutPacket(id, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i], eo = o + 24 + i * 24;
      dv.setUint32(eo + 0, e.binding, true);
      dv.setUint32(eo + 4, e.visibility ?? 6, true);
      dv.setUint8(eo + 8, e.type);
      dv.setUint8(eo + 9, e.subtype ?? 0);
      dv.setUint8(eo + 10, e.dimension ?? 2);
    }
  });
}

function bindGroup2Packet(id, layoutId, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, layoutId, true);
    dv.setUint32(o + 8, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i], eo = o + 16 + i * 48;
      dv.setUint32(eo + 0, e.binding, true);
      dv.setUint32(eo + 4, e.type, true);
      dv.setUint32(eo + 8, e.id, true);
      dv.setUint8(eo + 33, e.viewDimension ?? 0);
    }
  });
}

function beginRenderPassPacket({ colors = [], depthStencil = null }) {
  return makePacket(V2_OPCODES.BEGIN_RENDER_PASS, 368, (dv, o) => {
    dv.setUint32(o + 0, colors.length, true);
    dv.setUint32(o + 4, depthStencil ? 1 : 0, true);
    for (let i = 0; i < colors.length; i += 1) {
      const c = colors[i], co = o + 8 + i * 40;
      dv.setUint32(co + 0, c.textureId, true);
      dv.setUint8(co + 4, c.loadOp ?? 2);
      dv.setUint8(co + 5, c.storeOp ?? 1);
      dv.setUint16(co + 12, c.baseMip ?? 0, true);
      dv.setUint16(co + 14, c.mipCount ?? 0, true);
      dv.setUint32(co + 16, c.baseLayer ?? 0, true);
      dv.setUint32(co + 20, c.layerCount ?? 0, true);
    }
    if (depthStencil) {
      const d = depthStencil, dsO = o + 328;
      dv.setUint32(dsO + 0, d.textureId, true);
      dv.setUint8(dsO + 4, d.depthLoadOp ?? 2);
      dv.setUint8(dsO + 5, d.depthStoreOp ?? 1);
      dv.setUint8(dsO + 6, d.stencilLoadOp ?? 0);
      dv.setUint8(dsO + 7, d.stencilStoreOp ?? 0);
      dv.setUint16(dsO + 12, d.baseMip ?? 0, true);
      dv.setUint16(dsO + 14, d.mipCount ?? 0, true);
      dv.setUint32(dsO + 16, d.baseLayer ?? 0, true);
      dv.setUint32(dsO + 20, d.layerCount ?? 0, true);
      dv.setFloat32(dsO + 24, d.depthClearValue ?? 1.0, true);
      dv.setUint8(dsO + 32, d.depthReadOnly ? 1 : 0);
      dv.setUint8(dsO + 33, d.stencilReadOnly ? 1 : 0);
    }
  });
}

function setPipelinePacket(id) { return makePacket(OPCODES.SET_PIPELINE, 4, (dv, o) => { dv.setUint32(o, id, true); }); }
function setBindGroup2Packet(g, id) { return makePacket(V2_OPCODES.SET_BIND_GROUP2, 16, (dv, o) => { dv.setUint32(o, g, true); dv.setUint32(o + 4, id, true); }); }
function drawPacket() { return makePacket(OPCODES.DRAW, 16, (dv, o) => { dv.setUint32(o, 3, true); dv.setUint32(o + 4, 1, true); }); }
function endRenderPassPacket() { return makePacket(V2_OPCODES.END_RENDER_PASS, 0, () => {}); }
function presentPacket() { return makePacket(OPCODES.PRESENT, 0, () => {}); }

// ============================================================================
// 1. Subresource-granular dirty tracking unit tests
// ============================================================================

test('4-mip norm16 texture: writing mip 0 refreshes ONLY mip 0 (1 render pass instead of 4)', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const tex = gpu.device.createTexture({
    format: 'rg16unorm',
    dimension: '2d',
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    mipLevelCount: 4,
    usage: 0x04 | 0x02 | 0x10,
  });
  const view = mgr.getOrCreateTwinView(10, tex, null, {}, 'float');
  assert.ok(view);

  // Initial refresh copies all 4 mips (dirtyAll = true on creation).
  const encInit = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encInit), 1);
  assert.equal(encInit.passes.length, 4, 'initial refresh must copy all 4 mips');
  assert.equal(mgr.dirtyCount, 0);

  // Partial write to mip 0 -> must run ONLY 1 render pass targeting mip 0!
  mgr.markTextureSubresourceWritten(10, 0, 0, 1);
  assert.equal(mgr.dirtyCount, 1);
  const encMip0 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encMip0), 1);
  assert.equal(encMip0.passes.length, 1, 'writing mip 0 must run 1 pass instead of 4');
  assert.equal(encMip0.passes[0].colorAttachments[0].view.baseMipLevel, 0);
  assert.equal(mgr.dirtyCount, 0);
  assert.equal(mgr.getStats().subresourcesSkipped, 3);

  // Partial write to mip 2 -> must run ONLY 1 render pass targeting mip 2!
  mgr.markTextureSubresourceWritten(10, 2, 0, 1);
  const encMip2 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encMip2), 1);
  assert.equal(encMip2.passes.length, 1);
  assert.equal(encMip2.passes[0].colorAttachments[0].view.baseMipLevel, 2);

  // Clean again -> 0 passes.
  const encClean = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encClean), 0);
  assert.equal(encClean.passes.length, 0);
});

test('64-slice 3D LUT and 64-layer 2D-array: writing slice 5 refreshes ONLY slice 5 (1 pass instead of 64)', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const tex3d = gpu.device.createTexture({
    format: 'rgba16unorm',
    dimension: '3d',
    size: { width: 16, height: 16, depthOrArrayLayers: 64 },
    mipLevelCount: 1,
    usage: 0x04 | 0x02,
  });
  const texArr = gpu.device.createTexture({
    format: 'r16unorm',
    dimension: '2d',
    size: { width: 16, height: 16, depthOrArrayLayers: 64 },
    mipLevelCount: 1,
    usage: 0x04 | 0x02,
  });
  assert.ok(mgr.getOrCreateTwinView(20, tex3d, null, { dimension: '3d' }, 'float'));
  assert.ok(mgr.getOrCreateTwinView(21, texArr, null, { dimension: '2d-array' }, 'float'));

  // Initial refresh copies all 64 + 64 slices.
  const encInit = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encInit), 2);
  assert.equal(encInit.passes.length, 128);

  // Write ONLY slice 5 of 3D LUT -> 1 pass with depthSlice = 5 and firstInstance = 5!
  mgr.markTextureSubresourceWritten(20, 0, 5, 1);
  const enc3d = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc3d), 1);
  assert.equal(enc3d.passes.length, 1, '3D LUT single slice write must run 1 pass instead of 64');
  assert.equal(enc3d.passes[0].colorAttachments[0].depthSlice, 5);
  const drawOp = enc3d.passes[0].ops.find((op) => op.op === 'draw');
  assert.equal(drawOp.fi, 5, '3D slice draw must pass instance_index = 5');

  // Write ONLY layer 5 of 2D-array -> 1 pass with baseArrayLayer = 5!
  mgr.markTextureSubresourceWritten(21, 0, 5, 1);
  const encArr = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encArr), 1);
  assert.equal(encArr.passes.length, 1, '2D-array single layer write must run 1 pass instead of 64');
  assert.equal(encArr.passes[0].colorAttachments[0].view.baseArrayLayer, 5);
});

test('multi-slice writes across 32-bit word boundary (slices 2 & 40) refresh exactly those 2 slices and clear dirty state', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const tex3d = gpu.device.createTexture({
    format: 'rgba16unorm',
    dimension: '3d',
    size: { width: 8, height: 8, depthOrArrayLayers: 64 },
    mipLevelCount: 2,
    usage: 0x04 | 0x02,
  });
  assert.ok(mgr.getOrCreateTwinView(30, tex3d, null, { dimension: '3d' }, 'float'));
  mgr.refreshPendingTwins(gpu.device.createCommandEncoder());

  // Mark slice 2 (word 0) and slice 40 (word 1) on mip 0, plus slice 17 on mip 1 (out of 32 slices).
  mgr.markTextureSubresourceWritten(30, 0, 2, 1);
  mgr.markTextureSubresourceWritten(30, 0, 40, 1);
  mgr.markTextureSubresourceWritten(30, 1, 17, 1);

  const enc = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc), 1);
  assert.equal(enc.passes.length, 3);
  assert.deepEqual(
    enc.passes.map((p) => [p.colorAttachments[0].view.baseMipLevel, p.colorAttachments[0].depthSlice]),
    [[0, 2], [0, 40], [1, 17]]
  );
  assert.equal(mgr.dirtyCount, 0);

  // Subsequent refresh is a no-op (dirty bits cleared).
  const enc2 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc2), 0);
  assert.equal(enc2.passes.length, 0);
});

test('legacy markTextureWritten(texId) and newly created twins refresh ALL mips x slices', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const tex = gpu.device.createTexture({
    format: 'rg16unorm',
    dimension: '2d',
    size: { width: 32, height: 32, depthOrArrayLayers: 4 },
    mipLevelCount: 3,
    usage: 0x04 | 0x02,
  });
  assert.ok(mgr.getOrCreateTwinView(40, tex, null, { dimension: '2d-array' }, 'float'));

  // Partial write BEFORE initial refresh must NOT downgrade initial dirtyAll!
  mgr.markTextureSubresourceWritten(40, 0, 1, 1);
  const encInit = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encInit), 1);
  assert.equal(encInit.passes.length, 12, 'initial refresh must copy all 3 mips x 4 layers');

  // Legacy full-texture invalidation refreshes all 12 subresources.
  mgr.markTextureWritten(40);
  const encFull = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encFull), 1);
  assert.equal(encFull.passes.length, 12, 'markTextureWritten must refresh all 3 x 4 subresources');
});

test('float-depth (r32float -> depth32float) twin also honors subresource dirty masks', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const tex = gpu.device.createTexture({
    format: 'r32float',
    dimension: '2d',
    size: { width: 32, height: 32, depthOrArrayLayers: 6 },
    mipLevelCount: 2,
    usage: 0x04 | 0x10,
  });
  assert.ok(mgr.getOrCreateTwinView(50, tex, null, { dimension: '2d-array' }, 'depth'));

  const encInit = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encInit), 1);
  assert.equal(encInit.passes.length, 12);

  mgr.markTextureSubresourceWritten(50, 1, 4, 1);
  const encSub = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(encSub), 1);
  assert.equal(encSub.passes.length, 1);
  assert.equal(encSub.passes[0].depthStencilAttachment.view.baseMipLevel, 1);
  assert.equal(encSub.passes[0].depthStencilAttachment.view.baseArrayLayer, 4);
});

// ============================================================================
// 2. excludeIds active writable attachment exclusion
// ============================================================================

test('refreshPendingTwins(encoder, excludeIds) skips excluded writable attachments while keeping them dirty for the next pass', () => {
  const gpu = createMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  const depthTex = gpu.device.createTexture({ format: 'depth32float', dimension: '2d', size: { width: 16, height: 16, depthOrArrayLayers: 4 }, mipLevelCount: 1, usage: 0x04 | 0x10 });
  const normTex = gpu.device.createTexture({ format: 'rg16unorm', dimension: '2d', size: { width: 16, height: 16, depthOrArrayLayers: 1 }, mipLevelCount: 1, usage: 0x04 | 0x10 });
  assert.ok(mgr.getOrCreateTwinView(60, depthTex, null, { dimension: '2d-array' }, 'float'));
  assert.ok(mgr.getOrCreateTwinView(61, normTex, null, {}, 'float'));
  mgr.refreshPendingTwins(gpu.device.createCommandEncoder());

  // Mark slice 2 of depthTex (60) and normTex (61) dirty.
  mgr.markTextureSubresourceWritten(60, 0, 2, 1);
  mgr.markTextureSubresourceWritten(61, 0, 0, 1);
  assert.equal(mgr.dirtyCount, 2);

  // Exclude 60 (active writable depth attachment): 61 refreshes immediately, 60 stays dirty!
  const enc1 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc1, new Set([60])), 1);
  assert.equal(enc1.passes.length, 1);
  assert.equal(mgr.dirtyCount, 1, 'excluded tex 60 must remain dirty');
  assert.equal(mgr.getStats().excludedFromRefresh, 1);

  // Pass 2 writes slice 3 of depthTex (60) too -> now BOTH slice 2 and slice 3 are dirty!
  mgr.markTextureSubresourceWritten(60, 0, 3, 1);
  const enc2 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc2), 1);
  assert.equal(enc2.passes.length, 2, 'subsequent pass must refresh both accumulated slices 2 & 3');
  assert.deepEqual(
    enc2.passes.map((p) => p.colorAttachments[0].view.baseArrayLayer),
    [2, 3]
  );
  assert.equal(mgr.dirtyCount, 0);
});

// ============================================================================
// 3. End-to-end lazy render pass deferral, attachment exclusion & packet wiring
// ============================================================================

test('Lazy render pass: 0-draw elided passes trigger 0 twin refreshes; sequential writable passes skip redundant copy; aliased & read-only attachments ALWAYS refresh', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  installTexturePackets(processor);

  // Setup: tex 100 = depth16unorm (twin), tex 101 = rgba8unorm RT, tex 102 = rg16unorm 4-mip (twin), tex 103 = rg16unorm copy src
  processor.executeCommandBuffer(concat(
    createShaderPacket(1, SIMPLE_VS, 0),
    createShaderPacket(2, SIMPLE_FS, 1),
    createShaderPacket(3, SAMPLE_FS, 1),
    bindGroupLayoutPacket(20, [{ binding: 0, type: 2, subtype: 0, dimension: 2 }]),
    pipelineLayoutPacket(25, [20]),
    createRenderPipeline2Packet(10, 1, 3, formatCodeOf('rgba8unorm'), 0, 25),
    createRenderPipeline2Packet(11, 1, 2, formatCodeOf('rgba8unorm'), formatCodeOf('depth16unorm'), 0),
    createRenderPipeline2Packet(12, 1, 3, formatCodeOf('rgba8unorm'), formatCodeOf('depth16unorm'), 25),
    createTexture2Packet({ id: 100, width: 16, height: 16, format: formatCodeOf('depth16unorm'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 101, width: 16, height: 16, format: formatCodeOf('rgba8unorm'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 102, width: 16, height: 16, mipLevelCount: 4, format: formatCodeOf('rg16unorm'), usage: 0x04 | 0x02 | 0x10 }),
    createTexture2Packet({ id: 103, width: 16, height: 16, mipLevelCount: 4, format: formatCodeOf('rg16unorm'), usage: 0x01 | 0x04 | 0x02 }),
    bindGroup2Packet(30, 20, [{ binding: 0, type: 1, id: 100 }]),
    bindGroup2Packet(31, 20, [{ binding: 0, type: 1, id: 102 }])
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 0);
  assert.equal(processor.getTextureTwinStats().norm16TwinCopies, 0);

  // A. 0-draw elided pass (loadOp: load, storeOp: store) must trigger ZERO twin refreshes!
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }] }),
    endRenderPassPacket(),
    presentPacket()
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 0, 'elided 0-draw pass must not refresh depth twin');
  assert.equal(processor.getTextureTwinStats().norm16TwinCopies, 0, 'elided 0-draw pass must not refresh norm16 twin');

  // B. Two sequential passes BOTH writing depth 100 (and NOT sampling 100):
  //    Pass 1 (clear + draw) excludes 100 -> 0 depth copies (norm16 102 IS refreshed because it's not an attachment!).
  //    Pass 2 (load + draw) STILL excludes 100 -> STILL 0 depth copies!
  //    Pass 3 (reads 100 on color RT 101) -> refreshes depth 100 ONCE!
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 2, storeOp: 1 }], depthStencil: { textureId: 100, depthLoadOp: 2, depthStoreOp: 1 } }),
    setPipelinePacket(11),
    drawPacket(),
    endRenderPassPacket(),
    // Use color loadOp=clear on Pass 2 so Pass 1 and Pass 2 remain distinct render passes
    // (not coalesced by same-target pass-copy-hoist) while depth 100 stays loadOp=load and writable.
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 2, storeOp: 1 }], depthStencil: { textureId: 100, depthLoadOp: 1, depthStoreOp: 1 } }),
    setPipelinePacket(11),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 0, 'sequential passes writing depth 100 without sampling it skip wasted refresh');
  assert.ok(processor.getTextureTwinStats().excludedFromRefresh >= 2, 'depth 100 excluded before both writing passes');
  assert.equal(processor.getTextureTwinStats().norm16TwinCopies, 1, 'non-attachment norm16 102 refreshed cleanly');

  // Now Pass 3 samples depth 100 (bound via BG 30) on RT 101 -> refreshes depth 100 ONCE!
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(10),
    setBindGroup2Packet(0, 30),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 1, 'Pass 3 reading depth 100 refreshes it once');
  assert.equal(processor.getTextureTwinStats().dirtyCount, 0);

  // C. Attachment SAMPLED via twin in the SAME pass (BG 30 binds depth 100's twin while 100 is writable DSV):
  //    MUST NOT be excluded!
  processor._textureTwins.markTextureWritten(100);
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }], depthStencil: { textureId: 100, depthLoadOp: 1, depthStoreOp: 1 } }),
    setPipelinePacket(12),
    setBindGroup2Packet(0, 30),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 2, 'attachment sampled via twin in aliasDescs MUST NOT be excluded');

  // D. Read-only depth attachment (depthReadOnly: true): MUST NOT be excluded, AND MUST NOT re-dirty 100!
  //    (100 was just dirtied by Pass C above.)
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }], depthStencil: { textureId: 100, depthLoadOp: 0, depthStoreOp: 0, depthReadOnly: true } }),
    setPipelinePacket(11),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 3, 'read-only depth attachment must not be excluded');
  assert.equal(processor.getTextureTwinStats().dirtyCount, 0, 'read-only depth pass must not re-dirty depth twin');

  // E. Subresource-granular WRITE_TEXTURE + CopyTexture on 4-mip norm16 texture 102!
  const beforePasses = gpu.recordedPasses.length;
  processor.executeCommandBuffer(concat(
    writeTexturePacket({ id: 102, mipLevel: 2, width: 4, height: 4, bpp: 4 }),
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(10),
    setBindGroup2Packet(0, 31),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  const wtTwinPasses = gpu.recordedPasses.slice(beforePasses).filter((p) => p.pipelineLabel.includes('norm16-twin'));
  assert.equal(wtTwinPasses.length, 1, 'WRITE_TEXTURE to mip 2 of 4-mip norm16 texture must run ONLY 1 twin copy pass');
  assert.equal(wtTwinPasses[0].colorAttachments[0].view.baseMipLevel, 2);

  const beforeCopyPasses = gpu.recordedPasses.length;
  processor.executeCommandBuffer(concat(
    copyTexturePacket({ srcId: 103, dstId: 102, srcMip: 3, dstMip: 3, width: 2, height: 2, depth: 1 }),
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(10),
    setBindGroup2Packet(0, 31),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  const ctTwinPasses = gpu.recordedPasses.slice(beforeCopyPasses).filter((p) => p.pipelineLabel.includes('norm16-twin'));
  assert.equal(ctTwinPasses.length, 1, 'CopyTexture to mip 3 of 4-mip norm16 texture must run ONLY 1 twin copy pass');
  assert.equal(ctTwinPasses[0].colorAttachments[0].view.baseMipLevel, 3);

  // F. Render-pass color attachment targeting ONLY mip 1 of 4-mip norm16 texture 102 -> refreshes ONLY mip 1!
  const beforeRpMipPasses = gpu.recordedPasses.length;
  processor.executeCommandBuffer(concat(
    beginRenderPassPacket({ colors: [{ textureId: 102, baseMip: 1, mipCount: 1, loadOp: 2, storeOp: 1 }] }),
    endRenderPassPacket(),
    beginRenderPassPacket({ colors: [{ textureId: 101, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(10),
    setBindGroup2Packet(0, 31),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  ));
  const rpMipTwinPasses = gpu.recordedPasses.slice(beforeRpMipPasses).filter((p) => p.pipelineLabel.includes('norm16-twin'));
  assert.equal(rpMipTwinPasses.length, 1, 'render pass writing mip 1 of 4-mip norm16 texture must refresh ONLY mip 1');
  assert.equal(rpMipTwinPasses[0].colorAttachments[0].view.baseMipLevel, 1);

  assert.deepEqual(gpu.validationErrors, []);
  handler.destroy();
  processor.destroy();
});

// ============================================================================
// 4. ?twinLazy=1 + subresource dirty tracking combined
// ============================================================================

test('?twinLazy=1 + subresource dirty tracking: lazy read refresh copies ONLY the dirty slice (1 pass instead of 64)', () => {
  const gpu = createMockGpu();
  const twins = new TextureTwinManager(gpu.device);
  const processor = { _textureTwins: twins };
  const lazy = installIfEnabled(processor, '1');
  assert.ok(lazy);

  const tex3d = gpu.device.createTexture({
    format: 'rgba16unorm',
    dimension: '3d',
    size: { width: 8, height: 8, depthOrArrayLayers: 64 },
    mipLevelCount: 1,
    usage: 0x04 | 0x02,
  });
  const twinView = twins.getOrCreateTwinView(70, tex3d, null, { dimension: '3d' }, 'float');
  assert.ok(twinView);

  // Initial pass begin stamps dirty, does NOT copy; first read copies all 64 slices.
  const enc1 = gpu.device.createCommandEncoder();
  twins.refreshPendingTwins(enc1);
  assert.equal(enc1.passes.length, 0, '?twinLazy=1 skips copy at pass begin');

  const ps = { bindGroupStateGen: 1 };
  const descs = [{ entries: [{ isTwinView: true, boundResource: twinView }] }];
  assert.equal(lazy.needsReadRefresh(ps, descs, 1), true);
  lazy.betweenFn(enc1);
  assert.equal(enc1.passes.length, 64, 'first lazy read copies all 64 slices of new twin');
  assert.equal(twins.dirtyCount, 0);

  // Now update ONLY slice 19 (and then slice 47 before anyone reads it) -> writes coalesce AND stay subresource-granular!
  twins.markTextureSubresourceWritten(70, 0, 19, 1);
  twins.markTextureSubresourceWritten(70, 0, 47, 1);
  const enc2 = gpu.device.createCommandEncoder();
  twins.refreshPendingTwins(enc2);
  assert.equal(enc2.passes.length, 0, 'pass begin still skips copy in ?twinLazy=1');

  ps.bindGroupStateGen += 1;
  assert.equal(lazy.needsReadRefresh(ps, descs, 1), true);
  lazy.betweenFn(enc2);
  assert.equal(enc2.passes.length, 2, '?twinLazy=1 + subresource tracking copies ONLY slices 19 and 47 (2 passes instead of 64!)');
  assert.deepEqual(
    enc2.passes.map((p) => p.colorAttachments[0].depthSlice),
    [19, 47]
  );
  assert.equal(twins.dirtyCount, 0);
  assert.equal(lazy.getStats().readRefreshes, 2);
});

// ============================================================================
// 5. Classic Web Worker VM (importScripts) double-load idempotency
// ============================================================================

test('wgpu_texture_twins_refresh.js: Classic Web Worker VM (importScripts) double-load idempotency & Node CommonJS dual compatibility', () => {
  const src = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/wgpu_texture_twins_refresh.js'), 'utf8');
  assert.equal(/\bexport\s+(default|const|function|class)\b/.test(src), false, 'zero ES module syntax');

  const sandbox = { Map, Set, Math, Number, Array, Object, Uint32Array, console };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (rel) => {
    const filePath = path.join(REPO_ROOT, 'web/workers', rel);
    vm.runInContext(fs.readFileSync(filePath, 'utf8'), ctx, { filename: filePath });
  };
  const ctx = vm.createContext(sandbox);

  sandbox.importScripts('./wgpu_texture_twins_refresh.js');
  const firstExport = sandbox.PlayGta6WgpuTextureTwinsRefresh;
  assert.ok(firstExport && typeof firstExport.createDirtySubresourceState === 'function');

  sandbox.importScripts('./wgpu_texture_twins_refresh.js');
  assert.equal(sandbox.PlayGta6WgpuTextureTwinsRefresh, firstExport, 'double-load must return identical frozen export');
  assert.equal(typeof refreshMod.markDirtySubresource, 'function');
});
