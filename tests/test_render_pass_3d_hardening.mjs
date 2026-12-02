import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const codec = require('../web/workers/render_pass_packet_codec.js');
const rs = require('../web/workers/render_state_packets.js');
const proxyMod = require('../web/workers/attachment_proxy_planner.js');

const {
  installRenderStatePackets,
  V2_OPCODES,
  SWAPCHAIN_TEXTURE_ID,
  TEXTURE_FORMAT_NAMES,
} = rs;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `Unknown texture format: ${name}`);
  return idx;
}

function concat(...arrays) {
  const total = arrays.reduce((sum, a) => sum + a.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const v = new DataView(out.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function createTexture2Packet({
  id,
  width,
  height,
  depthOrArrayLayers = 1,
  mipLevels = 1,
  sampleCount = 1,
  dimension = 1,
  format = formatCodeOf('rgba8unorm'),
  usage = 0x10 | 0x04 | 0x02 | 0x01,
} = {}) {
  const p = new Uint8Array(40);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, width, true);
  v.setUint32(8, height, true);
  v.setUint32(12, depthOrArrayLayers, true);
  v.setUint32(16, mipLevels, true);
  v.setUint32(20, sampleCount, true);
  v.setUint32(24, usage, true);
  v.setUint8(28, dimension);
  v.setUint8(29, format);
  return packet(V2_OPCODES.CREATE_TEXTURE2, p);
}

function writeViewDesc(v, offset, desc = null) {
  if (!desc) return;
  v.setUint8(offset, desc.format ? formatCodeOf(desc.format) : 0);
  v.setUint8(offset + 1, desc.dimensionCode ?? 0);
  v.setUint8(offset + 2, desc.aspectCode ?? 0);
  v.setUint16(offset + 4, desc.baseMipLevel ?? 0, true);
  v.setUint16(offset + 6, desc.mipLevelCount ?? 0, true);
  v.setUint32(offset + 8, desc.baseArrayLayer ?? 0, true);
  v.setUint32(offset + 12, desc.arrayLayerCount ?? 0, true);
}

function beginRenderPassPacket({ colors = [], depthStencil = null } = {}) {
  const p = new Uint8Array(368);
  const v = new DataView(p.buffer);
  v.setUint32(0, colors.length, true);
  colors.forEach((c, idx) => {
    if (!c) return;
    const o = 8 + 40 * idx;
    v.setUint32(o, c.textureId, true);
    v.setUint8(o + 4, c.loadOp ?? 2);
    v.setUint8(o + 5, c.storeOp ?? 1);
    writeViewDesc(v, o + 8, c.view);
    const cv = c.clearValue || [0, 0, 0, 1];
    v.setFloat32(o + 24, cv[0], true);
    v.setFloat32(o + 28, cv[1], true);
    v.setFloat32(o + 32, cv[2], true);
    v.setFloat32(o + 36, cv[3], true);
  });
  if (depthStencil) {
    const d = 328;
    v.setUint32(d, depthStencil.textureId, true);
    v.setUint8(d + 4, depthStencil.depthLoadOp ?? 0);
    v.setUint8(d + 5, depthStencil.depthStoreOp ?? 0);
    v.setUint8(d + 6, depthStencil.stencilLoadOp ?? 0);
    v.setUint8(d + 7, depthStencil.stencilStoreOp ?? 0);
    writeViewDesc(v, d + 8, depthStencil.view);
    v.setFloat32(d + 24, depthStencil.depthClearValue ?? 1.0, true);
    v.setUint32(d + 28, depthStencil.stencilClearValue ?? 0, true);
    v.setUint8(d + 32, depthStencil.depthReadOnly ? 1 : 0);
    v.setUint8(d + 33, depthStencil.stencilReadOnly ? 1 : 0);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, p);
}

function setViewportPacket(x, y, width, height, minDepth = 0, maxDepth = 1) {
  const p = new Uint8Array(24);
  const v = new DataView(p.buffer);
  v.setFloat32(0, x, true);
  v.setFloat32(4, y, true);
  v.setFloat32(8, width, true);
  v.setFloat32(12, height, true);
  v.setFloat32(16, minDepth, true);
  v.setFloat32(20, maxDepth, true);
  return packet(V2_OPCODES.SET_VIEWPORT, p);
}

function setScissorPacket(x, y, width, height) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, width, true);
  v.setUint32(12, height, true);
  return packet(V2_OPCODES.SET_SCISSOR_RECT, p);
}

function createStrictMockWebGpu({
  canvasWidth = 1280,
  canvasHeight = 720,
  limits = {},
  features = ['depth32float-stencil8', 'rg11b10ufloat-renderable'],
} = {}) {
  let nextHandle = 1;
  const events = [];
  const passDescriptors = [];

  const swapchainView = { kind: 'GPUTextureView', isSwapchain: true, handle: 99999, destroyed: false };
  const swapchainTexture = {
    kind: 'GPUTexture',
    isSwapchain: true,
    width: canvasWidth,
    height: canvasHeight,
    format: 'bgra8unorm',
    destroyed: false,
    createView: () => swapchainView,
  };

  const device = {
    features: new Set(features),
    limits: {
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 32,
      maxTextureDimension2D: 8192,
      ...limits,
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        sampleCount: desc.sampleCount || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        desc,
        destroyed: false,
        createView(viewDesc = {}) {
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            viewDesc: { ...viewDesc },
            format: viewDesc.format || tex.format,
            dimension: viewDesc.dimension || tex.dimension,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createCommandEncoder() {
      return {
        copyTextureToTexture(src, dst, extent) {
          events.push({ op: 'copyTextureToTexture', src, dst, extent });
        },
        beginRenderPass(desc) {
          passDescriptors.push(desc);
          events.push({ op: 'beginRenderPass', desc });
          return {
            setViewport(x, y, w, h, minD, maxD) {
              events.push({ op: 'setViewport', x, y, w, h, minD, maxD });
            },
            setScissorRect(x, y, w, h) {
              events.push({ op: 'setScissorRect', x, y, w, h });
            },
            setPipeline() {},
            draw() {},
            end() {
              events.push({ op: 'endRenderPass' });
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
    },
  };

  const ctx = {
    canvas: { width: canvasWidth, height: canvasHeight },
    configure() {},
    getCurrentTexture: () => swapchainTexture,
  };

  return { device, ctx, events, passDescriptors, swapchainTexture, swapchainView };
}

// =============================================================================
// 1. Depth-stencil read-only & aspect-omission rules
// =============================================================================

test('sanitizeRenderPassAttachments strictly enforces depthReadOnly/stencilReadOnly and depth-only/stencil-only aspect omission', () => {
  const { sanitizeRenderPassAttachments } = codec;
  const vColor = { kind: 'GPUTextureView', id: 'c0', format: 'rgba16float', width: 1280, height: 720 };
  const vDepth32 = { kind: 'GPUTextureView', id: 'd32', format: 'depth32float', width: 1280, height: 720 };
  const vDepth16 = { kind: 'GPUTextureView', id: 'd16', format: 'depth16unorm', width: 1280, height: 720 };
  const vD24S8 = { kind: 'GPUTextureView', id: 'd24s8', format: 'depth24plus-stencil8', width: 1280, height: 720 };
  const vS8 = { kind: 'GPUTextureView', id: 's8', format: 'stencil8', width: 1280, height: 720 };

  // Depth-only format (depth32float): strips ALL stencil fields including stencilReadOnly: false
  const resD32 = sanitizeRenderPassAttachments({
    colorAttachments: [{ view: vColor, loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: {
      view: vDepth32,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 1.0,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
      stencilClearValue: 0,
      stencilReadOnly: false,
    },
  });
  const dsD32 = resD32.descriptor.depthStencilAttachment;
  assert.equal(dsD32.depthLoadOp, 'clear');
  assert.equal(dsD32.depthStoreOp, 'store');
  assert.equal('stencilLoadOp' in dsD32, false);
  assert.equal('stencilStoreOp' in dsD32, false);
  assert.equal('stencilClearValue' in dsD32, false);
  assert.equal('stencilReadOnly' in dsD32, false);

  // Depth-only format (depth16unorm) with depthReadOnly: true -> strips depth ops AND stencil ops
  const resD16Ro = sanitizeRenderPassAttachments({
    colorAttachments: [{ view: vColor, loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: {
      view: vDepth16,
      depthReadOnly: true,
      depthLoadOp: 'load',
      depthStoreOp: 'store',
      depthClearValue: 0.5,
      stencilReadOnly: true,
    },
  });
  assert.deepEqual(resD16Ro.descriptor.depthStencilAttachment, {
    view: vDepth16,
    depthReadOnly: true,
  });

  // Combined depth24plus-stencil8: depthReadOnly: true + writable stencil (decal / lighting pass)
  const resDecal = sanitizeRenderPassAttachments({
    colorAttachments: [{ view: vColor, loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: {
      view: vD24S8,
      depthReadOnly: true,
      depthLoadOp: 'load',
      depthStoreOp: 'store',
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
      stencilClearValue: 3,
    },
  });
  assert.deepEqual(resDecal.descriptor.depthStencilAttachment, {
    view: vD24S8,
    depthReadOnly: true,
    stencilLoadOp: 'clear',
    stencilStoreOp: 'store',
    stencilClearValue: 3,
  });

  // Stencil-only format (stencil8): strips ALL depth fields including depthReadOnly
  const resS8 = sanitizeRenderPassAttachments({
    colorAttachments: [{ view: vColor, loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: {
      view: vS8,
      depthReadOnly: true,
      depthLoadOp: 'load',
      depthStoreOp: 'store',
      depthClearValue: 1,
      stencilLoadOp: 'load',
      stencilStoreOp: 'store',
    },
  });
  assert.deepEqual(resS8.descriptor.depthStencilAttachment, {
    view: vS8,
    stencilLoadOp: 'load',
    stencilStoreOp: 'store',
  });
});

// =============================================================================
// 2. MRT maxColorAttachmentBytesPerSample, maxColorAttachments & sparse null slots
// =============================================================================

test('computeColorAttachmentBytesPerSample & sanitizeRenderPassAttachments enforce maxColorAttachmentBytesPerSample and maxColorAttachments with sparse null slots', () => {
  const {
    getColorAttachmentByteCost,
    computeColorAttachmentBytesPerSample,
    sanitizeRenderPassAttachments,
  } = codec;

  // Verify W3C WebGPU spec / Dawn Format.cpp costs & alignment
  assert.deepEqual(getColorAttachmentByteCost('r8unorm'), { bytes: 1, align: 1 });
  assert.deepEqual(getColorAttachmentByteCost('rgba8unorm'), { bytes: 4, align: 1 });
  assert.deepEqual(getColorAttachmentByteCost('rgba8unorm-srgb'), { bytes: 8, align: 1 });
  assert.deepEqual(getColorAttachmentByteCost('rg11b10ufloat'), { bytes: 8, align: 1 });
  assert.deepEqual(getColorAttachmentByteCost('rgb10a2unorm'), { bytes: 8, align: 4 });
  assert.deepEqual(getColorAttachmentByteCost('rgba16float'), { bytes: 8, align: 2 });
  assert.deepEqual(getColorAttachmentByteCost('rgba32float'), { bytes: 16, align: 4 });

  // Alignment padding check: r8unorm (1) + align4 -> 4 + rgba32float (16) = 20
  assert.equal(computeColorAttachmentBytesPerSample(['r8unorm', null, 'rgba32float']), 20);
  // 4 x rgba16float = 32 bytes (fits default 32B limit); 5th overflows to 40 bytes
  assert.equal(
    computeColorAttachmentBytesPerSample(['rgba16float', 'rgba16float', 'rgba16float', 'rgba16float']),
    32
  );

  // Sparse MRT pass: [rgba16float (8), null (0), rgba16float (8), rgba32float (16), rgba8unorm (4 -> 36 > 32)]
  const mkView = (id, format) => ({
    kind: 'GPUTextureView',
    id,
    format,
    width: 1280,
    height: 720,
    sampleCount: 1,
    destroyed: false,
  });
  const res32 = sanitizeRenderPassAttachments(
    {
      colorAttachments: [
        { view: mkView('rt0', 'rgba16float'), loadOp: 'clear', storeOp: 'store' },
        null,
        { view: mkView('rt2', 'rgba16float'), loadOp: 'clear', storeOp: 'store' },
        { view: mkView('rt3', 'rgba32float'), loadOp: 'clear', storeOp: 'store' },
        { view: mkView('rt4', 'rgba8unorm'), loadOp: 'clear', storeOp: 'store' },
      ],
    },
    { maxColorAttachmentBytesPerSample: 32, maxColorAttachments: 8 }
  );
  assert.equal(res32.sanitizedCount, 1);
  assert.ok(res32.descriptor.colorAttachments[0], 'RT0 retained');
  assert.equal(res32.descriptor.colorAttachments[1], null, 'sparse null RT1 preserved');
  assert.ok(res32.descriptor.colorAttachments[2], 'RT2 retained (16B)');
  assert.ok(res32.descriptor.colorAttachments[3], 'RT3 retained (32B exact)');
  assert.equal(res32.descriptor.colorAttachments[4], null, 'RT4 dropped cleanly (36B > 32B)');

  // Same MRT pass on 64B device keeps all 4 active targets cleanly (zero drops)
  const res64 = sanitizeRenderPassAttachments(
    {
      colorAttachments: [
        { view: mkView('rt0', 'rgba16float'), loadOp: 'clear', storeOp: 'store' },
        null,
        { view: mkView('rt2', 'rgba16float'), loadOp: 'clear', storeOp: 'store' },
        { view: mkView('rt3', 'rgba32float'), loadOp: 'clear', storeOp: 'store' },
        { view: mkView('rt4', 'rgba8unorm'), loadOp: 'clear', storeOp: 'store' },
      ],
    },
    { maxColorAttachmentBytesPerSample: 64, maxColorAttachments: 8 }
  );
  assert.equal(res64.sanitizedCount, 0);
  assert.ok(res64.descriptor.colorAttachments[4], 'RT4 retained on 64B device');

  // maxColorAttachments truncation (e.g. device limited to 4 attachments)
  const resMax4 = sanitizeRenderPassAttachments(
    {
      colorAttachments: [
        { view: mkView('a0', 'rgba8unorm'), loadOp: 'load', storeOp: 'store' },
        { view: mkView('a1', 'rgba8unorm'), loadOp: 'load', storeOp: 'store' },
        { view: mkView('a2', 'rgba8unorm'), loadOp: 'load', storeOp: 'store' },
        { view: mkView('a3', 'rgba8unorm'), loadOp: 'load', storeOp: 'store' },
        { view: mkView('a4', 'rgba8unorm'), loadOp: 'load', storeOp: 'store' },
      ],
    },
    { maxColorAttachments: 4 }
  );
  assert.equal(resMax4.descriptor.colorAttachments.length, 4);
  assert.equal(resMax4.sanitizedCount, 1);
});

// =============================================================================
// 3. Destroyed attachment views, invalid slot 0 poisoning guard & depthSlice
// =============================================================================

test('sanitizeRenderPassAttachments drops destroyed views/textures without letting destroyed slot 0 poison referenceSize', () => {
  const { sanitizeRenderPassAttachments, isDestroyedAttachmentView } = codec;
  const destroyedTex = { width: 4096, height: 4096, sampleCount: 4, destroyed: true };
  const destroyedView = { kind: 'GPUTextureView', texture: destroyedTex, destroyed: false };
  const liveTex = { desc: { size: { width: 1280, height: 720 }, sampleCount: 1, format: 'rgba8unorm' }, destroyed: false };
  const liveView = { kind: 'GPUTextureView', texture: liveTex, destroyed: false, dimension: '2d' };
  const destroyedResolve = { kind: 'GPUTextureView', destroyed: true };
  const liveMsaaView = { kind: 'GPUTextureView', width: 1280, height: 720, sampleCount: 4, format: 'rgba8unorm' };

  assert.equal(isDestroyedAttachmentView(null), true);
  assert.equal(isDestroyedAttachmentView(destroyedView), true);
  assert.equal(isDestroyedAttachmentView(liveView), false);

  // Slot 0 is a destroyed 4096x4096 4x MSAA view; slot 1 is a live 1280x720 1x view with stray depthSlice.
  // Slot 0 must be skipped in Pass 1 so slot 1 establishes 1280x720 / 1x reference instead of being dropped!
  const res = sanitizeRenderPassAttachments({
    colorAttachments: [
      { view: destroyedView, loadOp: 'clear', storeOp: 'store' },
      { view: liveView, loadOp: 'load', storeOp: 'store', depthSlice: 2 },
    ],
    depthStencilAttachment: {
      view: { kind: 'GPUTextureView', width: 1280, height: 720, sampleCount: 1, format: 'depth32float' },
      depthLoadOp: 'load',
      depthStoreOp: 'store',
    },
  });
  assert.equal(res.descriptor.colorAttachments[0], null);
  assert.ok(res.descriptor.colorAttachments[1], 'slot 1 must NOT be poisoned by destroyed slot 0');
  assert.equal('depthSlice' in res.descriptor.colorAttachments[1], false, 'depthSlice stripped on 2D view');
  assert.deepEqual(res.referenceSize, { width: 1280, height: 720 });
  assert.ok(res.descriptor.depthStencilAttachment, 'matching depthStencil kept');

  // Destroyed resolveTarget is stripped cleanly while keeping valid MSAA attachment
  const resResolve = sanitizeRenderPassAttachments({
    colorAttachments: [
      { view: liveMsaaView, resolveTarget: destroyedResolve, loadOp: 'clear', storeOp: 'store' },
    ],
  });
  assert.equal('resolveTarget' in resResolve.descriptor.colorAttachments[0], false);
  assert.equal(resResolve.sanitizedCount, 1);

  // Destroyed depthStencil view is dropped cleanly
  const resDsDestroyed = sanitizeRenderPassAttachments({
    colorAttachments: [{ view: liveView, loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: destroyedView, depthLoadOp: 'load', depthStoreOp: 'store' },
  });
  assert.equal('depthStencilAttachment' in resDsDestroyed.descriptor, false);
});

// =============================================================================
// 4. End-to-end 3D render passes: mip-target viewport/scissor clamp, MRT limit, destroyed view before flush
// =============================================================================

test('End-to-end BeginRenderPass clamps viewport/scissor to mip>0 target size, enforces device MRT byte limit, and guards textures destroyed before flush', () => {
  const gpu = createStrictMockWebGpu({
    limits: { maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32 },
  });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Setup:
  // - tex 10: 1024x512 rgba16float mipLevels=4 (mip 2 => 256x128 bloom/shadow target)
  // - tex 11..15: 5 x 640x360 rgba16float (5 * 8 = 40B > 32B limit -> RT4 must be dropped!)
  // - tex 20: 640x360 depth32float (depth-only, bound with depthReadOnly + bogus stencil ops)
  const streamSetup = concat(
    createTexture2Packet({ id: 10, width: 1024, height: 512, mipLevels: 4, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 11, width: 640, height: 360, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 12, width: 640, height: 360, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 13, width: 640, height: 360, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 14, width: 640, height: 360, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 15, width: 640, height: 360, format: formatCodeOf('rgba16float'), usage: 0x10 }),
    createTexture2Packet({ id: 20, width: 640, height: 360, format: formatCodeOf('depth32float'), usage: 0x10 }),
    packet(OPCODES.BEGIN_FRAME),
    // Pass 1: Render to mip 2 (256x128) with oversized viewport/scissor (1024x512) -> must clamp to 256x128
    beginRenderPassPacket({
      colors: [{ textureId: 10, loadOp: 2, storeOp: 1, view: { baseMipLevel: 2, mipLevelCount: 1 } }],
    }),
    setViewportPacket(0, 0, 1024, 512, 0, 1),
    setScissorPacket(0, 0, 1024, 512),
    packet(V2_OPCODES.END_RENDER_PASS),
    // Pass 2: 5x rgba16float G-buffer + depth32float read-only with stencil ops
    beginRenderPassPacket({
      colors: [
        { textureId: 11, loadOp: 2, storeOp: 1 },
        { textureId: 12, loadOp: 2, storeOp: 1 },
        { textureId: 13, loadOp: 2, storeOp: 1 },
        { textureId: 14, loadOp: 2, storeOp: 1 },
        { textureId: 15, loadOp: 2, storeOp: 1 },
      ],
      depthStencil: {
        textureId: 20,
        depthLoadOp: 2,
        depthStoreOp: 1,
        stencilLoadOp: 2,
        stencilStoreOp: 1,
        depthReadOnly: true,
        stencilReadOnly: true,
      },
    }),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(streamSetup);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.passDescriptors.length, 2);

  // Pass 1: viewport & scissor clamped to mip 2 (256x128)
  const vps = gpu.events.filter((e) => e.op === 'setViewport');
  const scs = gpu.events.filter((e) => e.op === 'setScissorRect');
  assert.equal(vps.length, 1);
  assert.deepEqual([vps[0].x, vps[0].y, vps[0].w, vps[0].h], [0, 0, 256, 128]);
  assert.equal(scs.length, 1);
  assert.deepEqual([scs[0].x, scs[0].y, scs[0].w, scs[0].h], [0, 0, 256, 128]);

  // Pass 2: 4x rgba16float kept (32B), 5th dropped; depth32float has depthReadOnly: true and zero depth/stencil ops
  const pass2 = gpu.passDescriptors[1];
  assert.ok(pass2.colorAttachments[0]);
  assert.ok(pass2.colorAttachments[1]);
  assert.ok(pass2.colorAttachments[2]);
  assert.ok(pass2.colorAttachments[3]);
  assert.equal(pass2.colorAttachments[4], null, '5th rgba16float dropped to satisfy 32B limit');
  assert.deepEqual(pass2.depthStencilAttachment, {
    view: pass2.depthStencilAttachment.view,
    depthReadOnly: true,
  });

  // Pass 3: Destroy tex 11 AFTER BeginRenderPass was queued (before Present flush) -> dropped cleanly instead of passing destroyed view!
  proc.executeCommandBuffer(
    concat(
      packet(OPCODES.BEGIN_FRAME),
      beginRenderPassPacket({
        colors: [
          { textureId: 11, loadOp: 1, storeOp: 1 },
          { textureId: 12, loadOp: 1, storeOp: 1 },
        ],
      }),
      packet(V2_OPCODES.END_RENDER_PASS)
    )
  );
  proc.textures.get(11).destroy();
  proc.executeCommandBuffer(packet(OPCODES.PRESENT));

  const pass3 = gpu.passDescriptors[2];
  assert.equal(pass3.colorAttachments[0], null, 'destroyed tex 11 dropped before beginRenderPass');
  assert.ok(pass3.colorAttachments[1], 'live tex 12 retained');

  handler.destroy();
  proc.destroy();
});

// =============================================================================
// 5. AttachmentProxyPlanner atomicity, MSAA depth guard & mip/layer clamping
// =============================================================================

test('AttachmentProxyPlanner refuses MSAA depth, clamps OOB mip/layer, enforces maxTextureDimension2D, and keeps descriptor unmodified on pre-copy failure', () => {
  const { planAttachmentProxies, AttachmentProxyPlanner } = proxyMod;

  const tex = {
    width: 640,
    height: 360,
    destroyed: false,
    createView: () => ({ kind: 'GPUTextureView', destroyed: false }),
    destroy() {
      this.destroyed = true;
    },
  };
  const slot = {
    textureId: 10,
    texture: tex,
    width: 640,
    height: 360,
    dimension: '2d',
    sampleCount: 1,
    textureFormat: 'rgba8unorm',
    viewFormat: 'rgba8unorm',
    usage: 0x10 | 0x02 | 0x01,
    mipLevel: 99,
    mipLevelCount: 3,
    arrayLayer: 50,
    depthOrArrayLayers: 4,
    loadOp: 'load',
    storeOp: 'store',
  };

  // MSAA depth (sampleCount = 4) cannot be matched by 1x proxy
  assert.equal(planAttachmentProxies([slot], { width: 1280, height: 720 }, 4), null);

  // Depth format cannot be color-proxied
  assert.equal(
    planAttachmentProxies([{ ...slot, textureFormat: 'depth32float' }], { width: 1280, height: 720 }, 1),
    null
  );

  // Valid plan clamps OOB mipLevel (99 -> 2) and arrayLayer (50 -> 3)
  const plan = planAttachmentProxies([slot], { width: 1280, height: 720 }, 1);
  assert.ok(plan);
  assert.equal(plan.slots[0].mipLevel, 2);
  assert.equal(plan.slots[0].arrayLayer, 3);

  // acquireProxy guards maxTextureDimension2D
  const planner = new AttachmentProxyPlanner({ maxEntries: 4 });
  let createCalls = 0;
  const mockDev = {
    limits: { maxTextureDimension2D: 2048 },
    createTexture(desc) {
      createCalls += 1;
      return {
        desc,
        destroyed: false,
        createView: () => ({ kind: 'GPUTextureView', destroyed: false }),
        destroy() {
          this.destroyed = true;
        },
      };
    },
  };
  assert.equal(planner.acquireProxy(mockDev, 'rgba8unorm', 'rgba8unorm', 0, 4096, 4096), null);
  assert.equal(createCalls, 0);

  // Atomic pre-copy: if slot 1 copyTextureToTexture throws, descriptor.colorAttachments[0] stays untouched!
  const origAtt0 = { view: { id: 'orig0' }, loadOp: 'load', storeOp: 'store' };
  const origAtt1 = { view: { id: 'orig1' }, loadOp: 'load', storeOp: 'store' };
  const desc = { colorAttachments: [origAtt0, origAtt1] };
  const colorSizes = [
    { width: 640, height: 360 },
    { width: 640, height: 360 },
  ];
  let copyIdx = 0;
  const failingEncoder = {
    copyTextureToTexture() {
      copyIdx += 1;
      if (copyIdx === 2) throw new Error('simulated copy failure on slot 1');
    },
  };
  const prepRes = planner.preparePassProxies(
    mockDev,
    failingEncoder,
    desc,
    [slot, { ...slot, textureId: 11 }],
    { width: 1280, height: 720 },
    colorSizes,
    1
  );
  assert.equal(prepRes, null);
  assert.strictEqual(desc.colorAttachments[0], origAtt0, 'slot 0 must remain unmodified on slot 1 copy failure');
  assert.strictEqual(desc.colorAttachments[1], origAtt1);
  assert.deepEqual(colorSizes[0], { width: 640, height: 360 });

  planner.destroy();
});

// =============================================================================
// 6. destroyResource / _textureViewWeakCache / device-loss cleanup
// =============================================================================

test('RenderStatePackets.destroyResource cleans _textureViewWeakCache even after processor.textures.delete(id) and clears state on device-loss', () => {
  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Simulate v1 CreateTexture where getOrCreateTextureView is called with textureIdForError=77
  const tex77 = gpu.device.createTexture({
    size: { width: 256, height: 256, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x14,
  });
  proc.textures.set(77, tex77);
  const view77 = handler.getOrCreateTextureView(tex77, { dimension: '2d' }, null, 77);
  assert.ok(view77);
  assert.equal(handler._textureViewWeakCache.has(tex77), true);
  assert.strictEqual(handler._textureViewOwners.get(77), tex77);

  // Simulate wgpu_resource_ops.handleDestroyResource deleting from processor.textures BEFORE calling extension.destroyResource(77)
  proc.textures.delete(77);
  const genBefore = handler._textureGenerations.get(77) || 0;
  handler.destroyResource(77);

  assert.equal(handler._textureViewWeakCache.has(tex77), false, 'weak view cache must be evicted even if processor.textures already deleted id');
  assert.equal(handler._textureViewOwners.has(77), false);
  assert.ok((handler._textureGenerations.get(77) || 0) > genBefore, 'texture generation must bump on destroy');

  // Device generation bump clears _textureGenerations, _activePass, and _activePassTargetSize cleanly
  handler._activePass = { fakePass: true };
  handler._activePassTargetSize = { width: 256, height: 256 };
  proc._deviceGeneration = (proc._deviceGeneration || 0) + 1;
  assert.equal(handler._syncDeviceGeneration(), true);
  assert.equal(handler._textureGenerations.size, 0);
  assert.equal(handler._activePass, null);
  assert.equal(handler._activePassTargetSize, null);

  handler.destroy();
  proc.destroy();
});

// =============================================================================
// 7. Classic Web Worker VM dual compatibility
// =============================================================================

test('render_pass_packet_codec.js + attachment_proxy_planner.js + render_state_packets.js load cleanly in classic Web Worker VM via importScripts', () => {
  const loaded = new Set();
  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    Array,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Math,
    Number,
    Object,
    Symbol,
    Error,
    TypeError,
    RangeError,
    BigInt,
    importScripts(...paths) {
      for (const rel of paths) {
        const name = path.basename(rel);
        if (loaded.has(name)) continue;
        loaded.add(name);
        const src = readFileSync(path.join(WORKERS_DIR, name), 'utf8');
        vm.runInContext(src, ctx, { filename: name });
      }
    },
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  ctx.importScripts('./wgpu_enum_tables.js');
  ctx.importScripts('./render_pass_packet_codec.js');
  ctx.importScripts('./attachment_proxy_planner.js');
  ctx.importScripts('./render_state_packets.js');

  assert.equal(typeof ctx.PlayGta6RenderPassPacketCodec.getColorAttachmentByteCost, 'function');
  assert.equal(typeof ctx.PlayGta6RenderPassPacketCodec.computeColorAttachmentBytesPerSample, 'function');
  assert.equal(typeof ctx.PlayGta6RenderPassPacketCodec.isDestroyedAttachmentView, 'function');
  assert.equal(typeof ctx.PlayGta6AttachmentProxyPlanner.planAttachmentProxies, 'function');
  assert.equal(typeof ctx.PlayGta6RenderState.computeColorAttachmentBytesPerSample, 'function');
  assert.equal(typeof ctx.PlayGta6RenderState.isDestroyedAttachmentView, 'function');

  // Verify zero leaked top-level lexical bindings
  assert.doesNotThrow(() => {
    vm.runInContext(
      'const COLOR_ATTACHMENT_BYTE_COSTS = 1; const isDestroyedAttachmentView = 2; const AttachmentProxyPlanner = 3;',
      ctx
    );
  });
});
