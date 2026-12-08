'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES, INDEX_FORMAT } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, TEXTURE_FORMAT_NAMES } = require('../web/workers/render_state_packets.js');
const lazyMod = require('../web/workers/wgpu_lazy_render_pass.js');

const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
const FMT = {
  RGBA8_UNORM: TEXTURE_FORMAT_NAMES.indexOf('rgba8unorm'),
  BGRA8_UNORM: TEXTURE_FORMAT_NAMES.indexOf('bgra8unorm'),
  DEPTH32_FLOAT: TEXTURE_FORMAT_NAMES.indexOf('depth32float'),
};
const TEX_USAGE = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80 };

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
function createTexture2Packet(id, { width = 64, height = 64, formatCode = FMT.RGBA8_UNORM, usage = TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST | TEX_USAGE.TEXTURE_BINDING, sampleCount = 1 } = {}) {
  const p = new Uint8Array(40);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, width, true); dv.setUint32(8, height, true); dv.setUint32(12, 1, true);
  dv.setUint32(16, 1, true); dv.setUint32(20, sampleCount, true); dv.setUint32(24, usage, true);
  dv.setUint8(28, 1); // 2d
  dv.setUint8(29, formatCode);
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

const SIMPLE_VS = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const SIMPLE_FS = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const SAMPLE_FS = '@group(0) @binding(0) var t0: texture_2d<f32>; @fragment fn fs_main() -> @location(0) vec4<f32> { return textureLoad(t0, vec2<i32>(0, 0), 0); }';
const ALIAS_FS = '@group(0) @binding(0) var t_in: texture_2d<f32>; @group(0) @binding(1) var t_out: texture_storage_2d<rgba8unorm, write>; @fragment fn fs_main() -> @location(0) vec4<f32> { let c = textureLoad(t_in, vec2<i32>(0, 0), 0); textureStore(t_out, vec2<i32>(0, 0), c); return c; }';

function createStrictMockGpu({ asyncRender = false } = {}) {
  let nextHandle = 1;
  const events = [];
  const renderPasses = [];
  const computePasses = [];
  const textureCopies = [];
  const validationErrors = [];
  const pendingRenderResolvers = [];

  function makeTexture(desc, isSwapchain = false) {
    const tex = {
      handle: nextHandle++,
      label: desc.label || '',
      width: desc.size?.width ?? 1280,
      height: desc.size?.height ?? 720,
      depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
      mipLevelCount: desc.mipLevelCount ?? 1,
      sampleCount: desc.sampleCount ?? 1,
      dimension: desc.dimension || '2d',
      format: desc.format || 'rgba8unorm',
      usage: desc.usage ?? 0x1f,
      destroyed: false,
      isSwapchain,
      createView(vDesc) {
        return { handle: nextHandle++, texture: tex, format: (vDesc && vDesc.format) || tex.format, viewDesc: vDesc || {}, isSwapchain };
      },
      destroy() { tex.destroyed = true; },
    };
    return tex;
  }

  const swapTex = makeTexture({ size: { width: 1280, height: 720 }, format: 'bgra8unorm', usage: 0x11 }, true);
  const swapView = swapTex.createView();
  swapTex.createView = () => swapView;

  const device = {
    limits: { maxBindGroups: 4, maxVertexBuffers: 8, maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32, maxTextureDimension2D: 8192 },
    features: new Set(),
    createBuffer(desc) {
      return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) { return makeTexture(desc); },
    createSampler(desc) { return { handle: nextHandle++, desc }; },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { handle: nextHandle++, desc, entries: desc.entries }; },
    createRenderPipeline(desc) {
      const p = { handle: nextHandle++, desc, destroyed: false, getBindGroupLayout(g) { return { handle: nextHandle++, auto: true, pipe: p, group: g }; } };
      return p;
    },
    ...(asyncRender ? {
      createRenderPipelineAsync(desc) {
        return new Promise((resolve) => { pendingRenderResolvers.push(() => resolve(device.createRenderPipeline(desc))); });
      },
    } : {}),
    createComputePipeline(desc) { return { handle: nextHandle++, desc, destroyed: false }; },
    createCommandEncoder() {
      let openPass = false;
      return {
        beginRenderPass(desc) {
          if (openPass) validationErrors.push('nested beginRenderPass');
          openPass = true;
          const rec = { descriptor: desc, ops: [], draws: 0, bindGroups: [] };
          renderPasses.push(rec);
          events.push({ op: 'beginRenderPass', desc });
          return {
            setPipeline(p) { rec.ops.push({ op: 'setPipeline', p }); },
            setVertexBuffer(s, b, o, sz) { rec.ops.push({ op: 'setVertexBuffer', s, b, o, sz }); },
            setIndexBuffer(b, f, o, sz) { rec.ops.push({ op: 'setIndexBuffer', b, f, o, sz }); },
            setViewport(x, y, w, h, mn, mx) { rec.ops.push({ op: 'setViewport', x, y, w, h, mn, mx }); },
            setScissorRect(x, y, w, h) { rec.ops.push({ op: 'setScissorRect', x, y, w, h }); },
            setBlendConstant(c) { rec.ops.push({ op: 'setBlendConstant', c: { ...c } }); },
            setStencilReference(r) { rec.ops.push({ op: 'setStencilReference', r }); },
            setBindGroup(g, bg, dyn) {
              rec.ops.push({ op: 'setBindGroup', g, bg, dyn: dyn ? Array.from(dyn) : null });
              rec.bindGroups.push({ g, bg });
            },
            draw(vc, ic, fv, fi) { rec.draws += 1; rec.ops.push({ op: 'draw', vc, ic, fv, fi }); events.push({ op: 'draw', vc }); },
            drawIndexed(ic, inst, fi, bv, finst) { rec.draws += 1; rec.ops.push({ op: 'drawIndexed', ic, inst, fi, bv, finst }); events.push({ op: 'drawIndexed', ic }); },
            end() { openPass = false; events.push({ op: 'endRenderPass' }); },
          };
        },
        beginComputePass() {
          if (openPass) validationErrors.push('nested beginComputePass');
          openPass = true;
          const rec = { ops: [], dispatches: 0 };
          computePasses.push(rec);
          events.push({ op: 'beginComputePass' });
          return {
            setPipeline(p) { rec.ops.push({ op: 'setPipeline', p }); },
            setBindGroup(g, bg) { rec.ops.push({ op: 'setBindGroup', g, bg }); },
            dispatchWorkgroups(x, y, z) { rec.dispatches += 1; rec.ops.push({ op: 'dispatch', x, y, z }); },
            end() { openPass = false; events.push({ op: 'endComputePass' }); },
          };
        },
        copyTextureToTexture(src, dst, size) {
          if (openPass) validationErrors.push('copyTextureToTexture inside open pass');
          textureCopies.push({ src, dst, size });
          events.push({ op: 'copyTextureToTexture', srcTex: src.texture, dstTex: dst.texture });
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          if (openPass) validationErrors.push('copyBufferToBuffer inside open pass');
          events.push({ op: 'copyBufferToBuffer', src, dst, size });
        },
        finish() {
          if (openPass) validationErrors.push('finish with open pass');
          return { handle: nextHandle++ };
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone() { return Promise.resolve(); } },
  };
  const ctx = { canvas: { width: 1280, height: 720 }, configure() {}, getCurrentTexture: () => swapTex };
  return { device, ctx, swapTex, swapView, events, renderPasses, computePasses, textureCopies, validationErrors, pendingRenderResolvers };
}

test('O4.1: Lazy BeginRenderPass + pre-open alias resolution eliminates Draw #1 alias reopen (1 API pass, copy before beginRenderPass)', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(11, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, ALIAS_FS),
    createShaderPacket(3, 1, SAMPLE_FS),
    createBindGroupLayoutPacket(20, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
      { binding: 1, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
    ]),
    createBindGroupLayoutPacket(21, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]),
    createPipelineLayoutPacket(30, [20]),
    createPipelineLayoutPacket(31, [21]),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30 }),
    createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 3, layoutId: 31 }),
    createBindGroup2Packet(50, 20, [{ binding: 0, type: 1, id: 11 }, { binding: 1, type: 1, id: 11 }]),
    createBindGroup2Packet(51, 21, [{ binding: 0, type: 1, id: 10 }])
  ));

  const rawAliasedBg = proc.bindGroups.get(50);

  // Frame 1: Pass A clears RT 10 while sampling+writing tex 11 (non-cleared alias) -> 1 pass, copy BEFORE beginRenderPass!
  // Pass B loads RT 10 while sampling RT 10 (loadOp:'load' attachment feedback) -> 1 pass, copy BEFORE beginRenderPass!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0.1, 0.2, 0.3, 1] }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    setBindGroup2Packet(0, 51),
    u32Packet(OPCODES.DRAW, [6, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 2, '2 guest passes with Draw #1 aliases must produce ONLY 2 API passes (0 reopens!)');
  assert.equal(gpu.renderPasses[0].draws, 1);
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].loadOp, 'clear');
  assert.equal(gpu.renderPasses[0].bindGroups.some((b) => b.bg === rawAliasedBg), false, 'raw aliased BG never bound');
  assert.equal(gpu.renderPasses[1].draws, 1);
  assert.equal(gpu.renderPasses[1].descriptor.colorAttachments[0].loadOp, 'load');
  assert.equal(gpu.textureCopies.length, 2, 'both alias snapshots must occur before their respective beginRenderPass');
  assert.equal(gpu.events[0].op, 'copyTextureToTexture', 'first alias copy must precede first beginRenderPass');
  assert.equal(gpu.events[1].op, 'beginRenderPass');
  assert.equal(proc._passDispatch._lazyPreOpenAliasAvoidedReopens, 2);

  handler.destroy();
  proc.destroy();
});

test('O4.2: Lossless cleared-attachment alias guard executes clear pass BEFORE copying cleared texture to scratch', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SAMPLE_FS),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]),
    createPipelineLayoutPacket(30, [20]),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30 }),
    createBindGroup2Packet(50, 20, [{ binding: 0, type: 1, id: 10 }])
  ));

  // RT 10 has loadOp:'clear' AND Draw #1 samples RT 10 -> MUST clear RT 10 first, THEN copy RT 10, THEN reopen with loadOp:'load'!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [1, 0, 0, 1] }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 2, 'cleared attachment sampled by Draw #1 must clear first then split');
  const opNames = gpu.events.map((e) => e.op);
  assert.deepEqual(opNames, ['beginRenderPass', 'endRenderPass', 'copyTextureToTexture', 'beginRenderPass', 'draw', 'endRenderPass']);
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].loadOp, 'clear');
  assert.equal(gpu.renderPasses[1].descriptor.colorAttachments[0].loadOp, 'load');
  assert.equal(gpu.renderPasses[1].draws, 1);

  handler.destroy();
  proc.destroy();
});

test('O4.3: Empty 0-draw loadOp:load passes (including all-draws-skipped) are elided while clear/discard/resolve/query passes materialize', () => {
  const gpu = createStrictMockGpu({ asyncRender: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false, enableAsyncPipelines: true });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createTexture2Packet(11, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0 }) // pending async!
  ));

  // Pass 1: loadOp:'clear', 0 draws -> MUST materialize!
  // Pass 2: loadOp:'load', storeOp:'store', 0 draws -> MUST be elided!
  // Pass 3: loadOp:'load', storeOp:'store', Draw #1 skipped (pending async pipeline 40) -> MUST be elided!
  // Pass 4: loadOp:'load', storeOp:'discard', 0 draws -> MUST materialize!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0.5, 0.5, 0.5, 1] }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 11, loadOp: 1, storeOp: 1 }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 11, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 11, loadOp: 1, storeOp: 2 }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 2, 'only Pass 1 (clear) and Pass 4 (discard) materialize; Pass 2 & Pass 3 elided');
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].loadOp, 'clear');
  assert.equal(gpu.renderPasses[1].descriptor.colorAttachments[0].storeOp, 'discard');
  assert.equal(proc._passDispatch._lazyPassesElided, 2);

  // Also verify direct beginExtensionRenderPass with occlusionQuerySet / timestampWrites / resolveTarget always materializes even at 0 draws!
  const ps = proc._presentState;
  ps.encoder = gpu.device.createCommandEncoder();
  const v = gpu.swapView;
  for (const extra of [
    { colorAttachments: [{ view: v, loadOp: 'load', storeOp: 'store', resolveTarget: { handle: 999 } }] },
    { colorAttachments: [{ view: v, loadOp: 'load', storeOp: 'store' }], occlusionQuerySet: { handle: 888 } },
    { colorAttachments: [{ view: v, loadOp: 'load', storeOp: 'store' }], timestampWrites: { querySet: { handle: 777 }, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } },
  ]) {
    proc._beginExtensionRenderPass(extra);
    proc._endPresentActivePass();
  }
  assert.equal(gpu.renderPasses.length, 5, 'resolveTarget, occlusionQuerySet, and timestampWrites passes must always materialize');

  handler.destroy();
  proc.destroy();
});

test('O4.4: Conservative clear-pass fusion merges matching clear+load passes into 1 pass and never fuses across barriers or mismatched views', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(
    createBufferPacket(1, BUF_USAGE.COPY_SRC, 64),
    createBufferPacket(2, BUF_USAGE.COPY_DST, 64),
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createTexture2Packet(11, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0 })
  ));

  // Case A: Clear(tex 10) -> End -> Begin(tex 10, load) -> Draw -> End => FUSED into 1 API pass with loadOp:'clear'!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0.25, 0.5, 0.75, 1] }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 1, 'matching clear-only pass + load draw pass must fuse into 1 pass');
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].loadOp, 'clear');
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].clearValue.r, 0.25);
  assert.equal(gpu.renderPasses[0].draws, 1);
  assert.equal(proc._passDispatch._lazyPassesClearFused, 1);

  // Case B: Clear(tex 10) -> End -> CopyBuffer -> Begin(tex 10, load) -> Draw -> End => MUST NOT fuse across CopyBuffer!
  gpu.renderPasses.length = 0;
  gpu.events.length = 0;
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0.1, 0.1, 0.1, 1] }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    copyBufferPacket(2, 1, 0, 0, 16),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));
  assert.equal(gpu.renderPasses.length, 2, 'must not fuse across CopyBuffer');
  assert.deepEqual(gpu.events.map((e) => e.op), ['beginRenderPass', 'endRenderPass', 'copyBufferToBuffer', 'beginRenderPass', 'draw', 'endRenderPass']);

  // Case C: Clear(tex 10) -> End -> Begin(tex 11, load) -> Draw -> End => MUST NOT fuse mismatched targets!
  gpu.renderPasses.length = 0;
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 11, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));
  assert.equal(gpu.renderPasses.length, 2, 'must not fuse passes with different target textures');

  handler.destroy();
  proc.destroy();
});

test('O4.5: Pre-pass v1 state packets never open 0-draw swapchain passes before BeginRenderPass, and replay cleanly on v1 DrawIndexed', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(
    createBufferPacket(1, BUF_USAGE.VERTEX, 256),
    createBufferPacket(2, BUF_USAGE.INDEX, 256),
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0 }),
    createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 2, layoutId: 0, targets: [{ format: FMT.BGRA8_UNORM }] })
  ));

  // Part A: Pre-pass state packets followed by BeginRenderPass(offscreen 10) -> ZERO swapchain passes opened!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.SET_VERTEX_BUFFER, [0, 1, 0, 0]),
    u32Packet(OPCODES.SET_INDEX_BUFFER, [2, INDEX_FORMAT.UINT16, 0, 0]),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 1, 'pre-pass state before BeginRenderPass must open ZERO 0-draw swapchain passes');
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].view.texture, proc.textures.get(10));
  assert.ok(proc._passDispatch._prePassSwapchainPassesAvoided >= 1);

  // Part B: v1 swapchain draw without BeginRenderPass -> replays ALL buffered state onto swapchain pass cleanly!
  gpu.renderPasses.length = 0;
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    u32Packet(OPCODES.SET_VERTEX_BUFFER, [0, 1, 0, 0]),
    u32Packet(OPCODES.SET_INDEX_BUFFER, [2, INDEX_FORMAT.UINT16, 0, 0]),
    u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
    packet(OPCODES.PRESENT)
  ));
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.renderPasses.length, 1, 'v1 draw must open 1 swapchain pass');
  assert.equal(gpu.renderPasses[0].descriptor.colorAttachments[0].view, gpu.swapView);
  assert.deepEqual(gpu.renderPasses[0].ops.map((o) => o.op), ['setPipeline', 'setVertexBuffer', 'setIndexBuffer', 'drawIndexed']);

  handler.destroy();
  proc.destroy();
});

test('O4.6: Zero-alloc scratch reuse across frames & classic Web Worker importScripts double-load compatibility', () => {
  const srcPath = path.resolve(process.cwd(), 'web/workers/wgpu_lazy_render_pass.js');
  const src = fs.readFileSync(srcPath, 'utf8');
  assert.ok(!/^\s*(?:import|export)\s+/m.test(src), 'must not use ES module syntax');

  const sandbox = { console, Uint32Array, ArrayBuffer, Map, Object, Array, Number, Boolean, Math };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const before = new Set(Object.keys(sandbox));
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_lazy_render_pass.js' });
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_lazy_render_pass.js' }); // idempotent double-load
  const added = Object.keys(sandbox).filter((k) => !before.has(k));
  assert.deepEqual(added, ['PlayGta6WgpuLazyRenderPass']);
  assert.equal(typeof sandbox.PlayGta6WgpuLazyRenderPass.beginLazyExtensionRenderPass, 'function');
  assert.equal(typeof lazyMod.materializeLazyRenderPassForDraw, 'function');

  // Verify steady-state scratch reuse across 10 frames (same descScratch & opLog slots).
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, requireNonBlackFrame: false });
  const handler = installRenderStatePackets(proc);
  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0 })
  ));
  const frame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );
  let scratchRef = null, opLogRef = null, slotCount = 0;
  for (let f = 0; f < 10; f += 1) {
    proc.executeCommandBuffer(frame);
    const st = lazyMod.getLazyState(proc._presentState);
    if (f === 0) {
      scratchRef = st.pending.descScratch;
      opLogRef = st.pending.opLog;
      slotCount = st.pending.opLog.slots.length;
    } else {
      assert.strictEqual(st.pending.descScratch, scratchRef);
      assert.strictEqual(st.pending.opLog, opLogRef);
      assert.equal(st.pending.opLog.slots.length, slotCount);
    }
  }
  assert.equal(gpu.renderPasses.length, 10);
  handler.destroy();
  proc.destroy();
});
