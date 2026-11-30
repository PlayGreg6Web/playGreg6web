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
const rs = require('../web/workers/render_state_packets.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const attachmentProxyMod = require('../web/workers/attachment_proxy_planner.js');

const {
  installRenderStatePackets,
  V2_OPCODES,
  SWAPCHAIN_TEXTURE_ID,
  TEXTURE_FORMAT_NAMES,
} = rs;

const encoder = new TextEncoder();

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx < 0) throw new Error(`Unknown texture format: ${name}`);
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

function createBufferPacket(id, usage, size) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, p);
}

function writeBufferPacket(id, dstOffset, bytes) {
  const p = new Uint8Array(16 + bytes.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, dstOffset, true);
  v.setUint32(8, bytes.byteLength, true);
  p.set(bytes, 16);
  return packet(OPCODES.WRITE_BUFFER, p);
}

function createShaderPacket(id, stage, code) {
  const codeBytes = encoder.encode(code);
  const p = new Uint8Array(16 + codeBytes.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, codeBytes.byteLength, true);
  p.set(codeBytes, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, p);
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

function createBindGroupLayoutPacket(id, entries) {
  const p = new Uint8Array(24 + entries.length * 24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, 0, true);
  v.setBigUint64(16, 0n, true);
  entries.forEach((e, idx) => {
    const o = 24 + idx * 24;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.visibility ?? 3, true);
    v.setUint8(o + 8, e.type ?? 0);
    v.setUint8(o + 9, e.subtype ?? 0);
    v.setUint8(o + 10, e.dimension ?? 0);
    v.setUint8(o + 11, e.hasDynamicOffset ? 1 : 0);
    v.setUint8(o + 12, e.storageFormat ?? 0);
    v.setUint16(o + 14, e.bindingArraySize ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function createPipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(24 + bglIds.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, 0, true);
  v.setBigUint64(16, 0n, true);
  bglIds.forEach((bglId, i) => v.setUint32(24 + i * 4, bglId, true));
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}

function createBindGroup2Packet(id, layoutId, entries) {
  const p = new Uint8Array(16 + entries.length * 48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, 0, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.type ?? 0, true);
    v.setUint32(o + 8, e.id ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, p);
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynamicOffsets = []) {
  const p = new Uint8Array(16 + dynamicOffsets.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, groupIndex, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynamicOffsets.length, true);
  dynamicOffsets.forEach((off, i) => v.setUint32(16 + i * 4, off, true));
  return packet(V2_OPCODES.SET_BIND_GROUP2, p);
}

function buildRenderPipelineKey({
  colorFormats = [formatCodeOf('rgba8unorm')],
  writeMask = 0x0f,
  depthFormat = 0,
} = {}) {
  const key = new Uint8Array(376);
  const v = new DataView(key.buffer);
  v.setUint32(20, colorFormats.length, true);
  colorFormats.forEach((fmt, idx) => {
    key[24 + idx * 12] = fmt;
    key[24 + idx * 12 + 1] = 0;
    key[24 + idx * 12 + 2] = writeMask;
  });
  if (depthFormat !== 0) {
    key[120] = depthFormat;
    key[121] = 1;
    key[122] = 2; // less
  }
  v.setUint32(160, 1, true);
  v.setUint32(164, 0xffffffff, true);
  return key;
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId, keyBytes) {
  const p = new Uint8Array(16 + keyBytes.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  p.set(keyBytes, 16);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}

function beginRenderPassPacket({ colors = [], depthStencil = null } = {}) {
  const p = new Uint8Array(368);
  const v = new DataView(p.buffer);
  v.setUint32(0, colors.length, true);
  colors.forEach((c, idx) => {
    if (!c) return;
    const o = 8 + 40 * idx;
    v.setUint32(o, c.textureId, true);
    v.setUint8(o + 4, c.loadOp ?? 2); // 1=load, 2=clear
    v.setUint8(o + 5, c.storeOp ?? 1); // 1=store, 2=discard
    const cv = c.clearValue || [0, 0, 0, 1];
    v.setFloat32(o + 24, cv[0], true);
    v.setFloat32(o + 28, cv[1], true);
    v.setFloat32(o + 32, cv[2], true);
    v.setFloat32(o + 36, cv[3], true);
  });
  if (depthStencil) {
    const d = 328;
    v.setUint32(d, depthStencil.textureId, true);
    v.setUint8(d + 4, depthStencil.depthLoadOp ?? 2);
    v.setUint8(d + 5, depthStencil.depthStoreOp ?? 1);
    v.setUint8(d + 6, depthStencil.depthReadOnly ? 1 : 0);
    v.setFloat32(d + 28, depthStencil.depthClearValue ?? 1.0, true);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, p);
}

function setPipelinePacket(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return packet(OPCODES.SET_PIPELINE, p);
}

function drawPacket(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, vertexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstVertex, true);
  v.setUint32(12, firstInstance, true);
  return packet(OPCODES.DRAW, p);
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

function destroyResourcePacket(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return packet(OPCODES.DESTROY_RESOURCE, p);
}

function createMockWebGpu({
  canvasWidth = 1280,
  canvasHeight = 720,
  onCreateBindGroup = null,
} = {}) {
  let nextHandle = 1;
  const events = [];
  const createdTextures = [];
  const createdBuffers = [];
  const createdPipelines = [];
  const createdBindGroups = [];
  const createdShaders = [];
  const writeBuffers = [];
  let getCurrentTextureCalls = 0;

  const swapchainView = { kind: 'GPUTextureView', isSwapchain: true, handle: 99999 };
  const swapchainTexture = {
    kind: 'GPUTexture',
    isSwapchain: true,
    width: canvasWidth,
    height: canvasHeight,
    format: 'bgra8unorm',
    createView: () => swapchainView,
  };

  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxBindGroups: 4,
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
          events.push({ op: 'buffer.destroy', handle: this.handle, size: this.size });
        },
      };
      createdBuffers.push(buf);
      return buf;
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
            textureHandle: tex.handle,
            viewDesc,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          events.push({ op: 'texture.destroy', handle: this.handle, width: this.width, height: this.height });
        },
      };
      createdTextures.push(tex);
      events.push({ op: 'createTexture', handle: tex.handle, desc });
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createShaderModule(desc) {
      const mod = { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code, label: desc.label || '' };
      createdShaders.push(mod);
      return mod;
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      if (typeof onCreateBindGroup === 'function') {
        const custom = onCreateBindGroup(desc);
        if (custom !== undefined) return custom;
      }
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createRenderPipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', isAuto: true, handle: nextHandle++ };
      const pipe = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => autoBgl,
      };
      createdPipelines.push(pipe);
      return pipe;
    },
    createComputePipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', isAuto: true, handle: nextHandle++ };
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => autoBgl,
      };
    },
    createCommandEncoder() {
      const encId = nextHandle++;
      let openPass = false;
      const enc = {
        id: encId,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          assert.equal(openPass, false, 'copyBufferToBuffer must not run while a pass is active');
          events.push({ op: 'copyBufferToBuffer', encId, src, srcOff, dst, dstOff, size });
        },
        copyTextureToTexture(src, dst, extent) {
          assert.equal(openPass, false, 'copyTextureToTexture must not run while a pass is active');
          events.push({ op: 'copyTextureToTexture', encId, src, dst, extent });
        },
        beginRenderPass(desc) {
          assert.equal(openPass, false, 'nested beginRenderPass is invalid');
          openPass = true;
          events.push({ op: 'beginRenderPass', encId, desc });
          return {
            setPipeline(p) {
              events.push({ op: 'setPipeline', encId, pipeline: p });
            },
            setBindGroup(idx, bg, offs) {
              events.push({ op: 'setBindGroup', encId, idx, bg, offs });
            },
            setVertexBuffer(slot, buf, off, sz) {
              events.push({ op: 'setVertexBuffer', encId, slot, buf, off, sz });
            },
            setIndexBuffer(buf, fmt, off, sz) {
              events.push({ op: 'setIndexBuffer', encId, buf, fmt, off, sz });
            },
            setViewport(x, y, w, h, minD, maxD) {
              events.push({ op: 'setViewport', encId, x, y, w, h, minD, maxD });
            },
            setScissorRect(x, y, w, h) {
              events.push({ op: 'setScissorRect', encId, x, y, w, h });
            },
            setBlendConstant(c) {
              events.push({ op: 'setBlendConstant', encId, c });
            },
            setStencilReference(r) {
              events.push({ op: 'setStencilReference', encId, r });
            },
            draw(vc, ic, fv, fi) {
              events.push({ op: 'draw', encId, vc, ic, fv, fi });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              events.push({ op: 'drawIndexed', encId, ic, inst, fi, bv, finst });
            },
            end() {
              openPass = false;
              events.push({ op: 'endRenderPass', encId });
            },
          };
        },
        beginComputePass() {
          assert.equal(openPass, false, 'nested beginComputePass is invalid');
          openPass = true;
          events.push({ op: 'beginComputePass', encId });
          return {
            setPipeline(p) {
              events.push({ op: 'compute.setPipeline', encId, pipeline: p });
            },
            setBindGroup(idx, bg) {
              events.push({ op: 'compute.setBindGroup', encId, idx, bg });
            },
            dispatchWorkgroups(x, y, z) {
              events.push({ op: 'dispatchWorkgroups', encId, x, y, z });
            },
            end() {
              openPass = false;
              events.push({ op: 'endComputePass', encId });
            },
          };
        },
        finish() {
          assert.equal(openPass, false, 'encoder.finish() called with open pass');
          const cb = { kind: 'GPUCommandBuffer', encId };
          events.push({ op: 'encoder.finish', encId });
          return cb;
        },
      };
      events.push({ op: 'createCommandEncoder', encId });
      return enc;
    },
    queue: {
      writeBuffer(buf, dstOffset, data) {
        writeBuffers.push({ buf, dstOffset, byteLength: data.byteLength });
      },
      writeTexture() {},
      submit(cbs) {
        events.push({ op: 'queue.submit', count: cbs.length, encIds: cbs.map((c) => c.encId) });
      },
    },
  };

  const ctx = {
    canvas: { width: canvasWidth, height: canvasHeight },
    configure() {},
    getCurrentTexture() {
      getCurrentTextureCalls += 1;
      return swapchainTexture;
    },
  };

  return {
    device,
    ctx,
    swapchainTexture,
    swapchainView,
    events,
    createdTextures,
    createdBuffers,
    createdPipelines,
    createdBindGroups,
    createdShaders,
    writeBuffers,
    get getCurrentTextureCalls() {
      return getCurrentTextureCalls;
    },
  };
}

// -----------------------------------------------------------------------------
// Fix A: Preserve Offscreen Render Passes During Present Coalescing
// -----------------------------------------------------------------------------

test('Fix A: coalesceIntermediatePresent executes offscreen RT passes while skipping swapchain pass', () => {
  const gpu = createMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsCode = `@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }`;
  const fsCode = `@group(0) @binding(0) var<uniform> cb0: vec4<f32>;
  @fragment fn fs_main() -> @location(0) vec4<f32> { return cb0; }`;

  // Deliberately mismatch explicit layout (declares binding 5) vs WGSL (declares binding 0) to
  // verify _preparePassCommandsForFlush() remaps group 0 during coalesced offscreen passes too!
  const stream = concat(
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsCode),
    createBufferPacket(10, 0x40 | 0x08 | 0x04, 256),
    createTexture2Packet({ id: 20, width: 512, height: 512, format: formatCodeOf('rgba8unorm') }),
    createBindGroupLayoutPacket(30, [{ binding: 5, visibility: 3, type: 0, subtype: 0 }]),
    createPipelineLayoutPacket(31, [30]),
    createBindGroup2Packet(32, 30, [{ binding: 5, type: 0, id: 10, offset: 0, size: 64 }]),
    createRenderPipeline2Packet(40, 1, 2, 31, buildRenderPipelineKey({ colorFormats: [formatCodeOf('rgba8unorm')] })),
    createRenderPipeline2Packet(41, 1, 2, 31, buildRenderPipelineKey({ colorFormats: [formatCodeOf('bgra8unorm')] })),

    // Frame 1 (superseded intermediate Present): offscreen RT pass + swapchain pass
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 20, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(40),
    setBindGroup2Packet(0, 32),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(6, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),

    // Frame 2 (final Present): swapchain-only pass
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(9, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  const res = proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.equal(res.presents, 1, 'only the final Present should count as a swapchain present');
  assert.equal(proc._coalescedPresents, 1);
  assert.equal(gpu.getCurrentTextureCalls, 1, 'swapchain texture must only be acquired for final Present');
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const begins = gpu.events.filter((e) => e.op === 'beginRenderPass');
  assert.equal(begins.length, 2, 'must execute Frame 1 offscreen pass AND Frame 2 swapchain pass');
  assert.equal(
    begins[0].desc.colorAttachments[0].view.textureHandle,
    proc.textures.get(20).handle,
    'first pass must target offscreen texture 20'
  );
  assert.equal(
    begins[1].desc.colorAttachments[0].view,
    gpu.swapchainView,
    'second pass must target swapchain view on final Present'
  );

  const draws = gpu.events.filter((e) => e.op === 'draw');
  assert.deepEqual(
    draws.map((d) => d.vc),
    [3, 9],
    'must execute offscreen draw (3 verts) and final swapchain draw (9 verts), skipping coalesced swapchain draw (6 verts)'
  );

  // Swapchain-only intermediate Presents keep the zero-encoder fast path
  const encodersBefore = gpu.events.filter((e) => e.op === 'createCommandEncoder').length;
  const swapOnlyStream = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    drawPacket(6, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    drawPacket(12, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(swapOnlyStream, { coalescePresents: true });
  const encodersAfter = gpu.events.filter((e) => e.op === 'createCommandEncoder').length;
  assert.equal(
    encodersAfter - encodersBefore,
    1,
    'swapchain-only coalesced frame must not allocate an extra command encoder'
  );
  assert.equal(proc._coalescedPresents, 2);

  handler.destroy();
  proc.destroy();
});

// -----------------------------------------------------------------------------
// Fix B: layout:'auto' Remapped CBV Widening/Zero-Padding & Silent-Dummy Visibility
// -----------------------------------------------------------------------------

test('Fix B: fillRemapMinBindingSizes populates minBindingSize and remap widens or zero-pads undersized CBVs with WriteBuffer sync & DestroyResource eviction', () => {
  // 1. Pure reflection + WGSL struct/array minBindingSize merging without mutating cached bindings
  const wgsl = `
    struct CalibCb {
      m: mat4x4<f32>,
      params: vec4<f32>,
    };
    @group(0) @binding(0) var<uniform> cb0: CalibCb;
    @group(0) @binding(1) var<uniform> cb1: array<vec4<f32>, 16>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return cb0.params + cb1[0]; }
  `;
  const rawBindings = pipelineCodec.parseWgslGroup0Bindings(wgsl);
  assert.equal('minBindingSize' in rawBindings[0], false, 'parseWgslGroup0Bindings shape stays unchanged');
  const filled = pipelineCodec.fillRemapMinBindingSizes(
    rawBindings,
    [{ bindGroupLayouts: [{ group: 0, entries: [{ binding: 0, buffer: { minBindingSize: 128 } }] }] }],
    [wgsl]
  );
  assert.equal(filled[0].minBindingSize, 128, 'reflection max(128, 80) wins for binding 0');
  assert.equal(filled[1].minBindingSize, 256, 'WGSL array<vec4<f32>, 16> yields 256B for binding 1');
  assert.equal('minBindingSize' in rawBindings[0], false, 'original cached array was not mutated');

  // 2. End-to-end auto-layout remap: widen when remaining >= minBindingSize, zero-pad when buffer < minBindingSize
  const gpu = createMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const bgFlagsRecorded = [];
  const drawsRecorded = [];
  proc._diagnosticsTracker = {
    _bgFlags: new Map(),
    recordRenderPipeline() {},
    recordBindGroupFlags(id, dummyCount, zeroPadCount) {
      const f = (dummyCount > 0 ? 1 : 0) | (zeroPadCount > 0 ? 2 : 0);
      this._bgFlags.set(id, f);
      bgFlagsRecorded.push({ id, dummyCount, zeroPadCount, flags: f });
    },
    getBindGroupFlags(id) {
      return this._bgFlags.get(id) || 0;
    },
    recordDraw(pipeId, skipped, flags) {
      drawsRecorded.push({ pipeId, skipped, flags });
    },
  };
  const handler = installRenderStatePackets(proc);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }`;
  const fsRemapCode = `
    @group(0) @binding(0) var<uniform> cb0: array<vec4<f32>, 16>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return cb0[0]; }
  `;

  // Buffer 100: 512B (bound with size 64 -> should widen to 256B on the same buffer)
  // Buffer 101: 64B with COPY_SRC (bound with size 64 -> must zero-pad copy into 256B twin)
  const setupAndDraw = concat(
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsRemapCode),
    createBufferPacket(100, 0x40 | 0x08 | 0x04, 512),
    createBufferPacket(101, 0x40 | 0x08 | 0x04, 64),
    createBindGroupLayoutPacket(20, [{ binding: 9, visibility: 3, type: 0, subtype: 0 }]),
    createPipelineLayoutPacket(21, [20]),
    createBindGroup2Packet(30, 20, [{ binding: 9, type: 0, id: 100, offset: 0, size: 64 }]),
    createBindGroup2Packet(31, 20, [{ binding: 9, type: 0, id: 101, offset: 0, size: 64 }]),
    createRenderPipeline2Packet(50, 1, 2, 21, buildRenderPipelineKey({ colorFormats: [formatCodeOf('bgra8unorm')] })),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(50),
    setBindGroup2Packet(0, 30),
    drawPacket(3, 1, 0, 0),
    setBindGroup2Packet(0, 31),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(setupAndDraw);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.telemetry.undersizedBufferZeroPads, 1);

  const remappedBgs = gpu.createdBindGroups.filter((bg) => bg.desc.layout && bg.desc.layout.isAuto);
  assert.equal(remappedBgs.length, 2);
  // First remapped BG widened buffer 100 from 64 -> 256 in place
  assert.equal(remappedBgs[0].desc.entries[0].resource.buffer, proc.buffers.get(100));
  assert.equal(remappedBgs[0].desc.entries[0].resource.size, 256);
  // Second remapped BG used a zero-padded 256B twin buffer with copyBufferToBuffer(src101, 0, twin, 0, 64)
  const paddedTwin = remappedBgs[1].desc.entries[0].resource.buffer;
  assert.notEqual(paddedTwin, proc.buffers.get(101));
  assert.equal(paddedTwin.size, 256);
  assert.equal(remappedBgs[1]._hasZeroPadCbv, true);
  const copyEv = gpu.events.find((e) => e.op === 'copyBufferToBuffer');
  assert.ok(copyEv, 'copyBufferToBuffer must preserve real guest CBV bytes in zero-padded twin');
  assert.equal(copyEv.src, proc.buffers.get(101));
  assert.equal(copyEv.dst, paddedTwin);
  assert.equal(copyEv.size, 64);
  assert.equal(drawsRecorded[1].flags & 2, 2, 'diagnostics tracker must receive zeroPad flag on draw');

  // WriteBuffer to source buffer 101 must mirror onto paddedTwin
  const payload = new Uint8Array(16).fill(0x5a);
  proc.executeCommandBuffer(writeBufferPacket(101, 0, payload));
  assert.equal(handler.telemetry.paddedBufferWriteSyncs, 1);
  assert.ok(
    gpu.writeBuffers.some((w) => w.buf === paddedTwin && w.dstOffset === 0 && w.byteLength === 16),
    'WriteBuffer must sync into cached zero-padded twin'
  );

  // DestroyResource(101) must evict and destroy the cached zero-padded twin
  proc.executeCommandBuffer(destroyResourcePacket(101));
  assert.equal(paddedTwin.destroyed, true, 'DestroyResource must destroy cached zero-padded twin');
  assert.equal(handler._paddedBufferCache.size, 0);

  handler.destroy();
  proc.destroy();
});

test('Fix B: getOrCreateRemappedBindGroup catch fallback increments telemetry, records warning, and flags dummy draws', () => {
  let autoAttempts = 0;
  const gpu = createMockWebGpu({
    onCreateBindGroup(desc) {
      if (desc.layout && desc.layout.isAuto) {
        autoAttempts += 1;
        if (autoAttempts === 1) {
          throw new Error('simulated Dawn bind group validation error');
        }
      }
      return undefined;
    },
  });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const drawsRecorded = [];
  proc._diagnosticsTracker = {
    _bgFlags: new Map(),
    recordRenderPipeline() {},
    recordBindGroupFlags(id, dummyCount, zeroPadCount) {
      this._bgFlags.set(id, (dummyCount > 0 ? 1 : 0) | (zeroPadCount > 0 ? 2 : 0));
    },
    getBindGroupFlags(id) {
      return this._bgFlags.get(id) || 0;
    },
    recordDraw(pipeId, skipped, flags) {
      drawsRecorded.push({ pipeId, skipped, flags });
    },
  };
  const handler = installRenderStatePackets(proc);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }`;
  const fsCode = `@group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return cb0; }`;

  const stream = concat(
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsCode),
    createBufferPacket(10, 0x40 | 0x08 | 0x04, 256),
    createBindGroupLayoutPacket(20, [{ binding: 7, visibility: 3, type: 0, subtype: 0 }]),
    createPipelineLayoutPacket(21, [20]),
    createBindGroup2Packet(30, 20, [{ binding: 7, type: 0, id: 10, offset: 0, size: 256 }]),
    createRenderPipeline2Packet(50, 1, 2, 21, buildRenderPipelineKey({ colorFormats: [formatCodeOf('bgra8unorm')] })),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(50),
    setBindGroup2Packet(0, 30),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(autoAttempts, 2, 'must retry with dummy entries after initial createBindGroup failure');
  assert.ok(
    handler.telemetry.bindGroupValidationFallbacks >= 1,
    'fallback catch must increment bindGroupValidationFallbacks'
  );
  assert.ok(
    handler.getTelemetry().warnings.some((w) => w.includes('createBindGroup failed') && w.includes('dummy')),
    'fallback catch must record a bounded diagnostic warning'
  );
  const fallbackBg = gpu.createdBindGroups.find((bg) => bg.desc.layout && bg.desc.layout.isAuto);
  assert.equal(fallbackBg._hasDummyBindings, true);
  assert.equal(drawsRecorded.length, 1);
  assert.equal(drawsRecorded[0].pipeId, 50);
  assert.equal(
    drawsRecorded[0].flags & 1,
    1,
    'diagnostics tracker must attribute drawsWithDummyBindings to pipeline 50'
  );

  handler.destroy();
  proc.destroy();
});

// -----------------------------------------------------------------------------
// Fix C: VS->PS Inter-Stage Compat Patcher + parseWgslFragmentOutputLocations
// -----------------------------------------------------------------------------

test('Fix C: CreateRenderPipeline2 runs patchInterstageWgsl on compacted VS+FS, clears unwritten MRT writeMasks, and propagates interstagePatched', () => {
  const gpu = createMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const trackedPipelines = new Map();
  proc._diagnosticsTracker = {
    recordRenderPipeline(id, meta) {
      trackedPipelines.set(id, meta);
    },
    getBindGroupFlags() {
      return 0;
    },
    recordDraw() {},
  };
  const handler = installRenderStatePackets(proc);

  // Pad both VS and FS past >4 KiB so _compactWgslForMetadata compacts entry.code while
  // _retainGraphicsInterstageCode preserves _interstageCode for both graphics stages.
  const filler = '// ' + 'x'.repeat(4600) + '\n';
  const bigVsCode = `${filler}
    struct VsOut {
      @builtin(position) pos: vec4<f32>,
      @location(0) uv: vec2<f32>,
      @location(2) tag: u32,
    };
    @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
      var o: VsOut;
      o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
      o.uv = vec2<f32>(0.5, 0.5);
      o.tag = vi;
      return o;
    }
  `;
  const bigFsCode = `${filler}
    struct FsIn {
      @location(0) uv: vec2<f32>,
      @location(1) missing_color: vec4<f32>,
      @location(2) @interpolate(flat) tag: u32,
    };
    struct FsOut {
      @location(0) col0: vec4<f32>,
    };
    @fragment fn fs_main(inp: FsIn) -> FsOut {
      var o: FsOut;
      o.col0 = inp.missing_color + vec4<f32>(inp.uv, f32(inp.tag), 1.0);
      return o;
    }
  `;

  const mrtKey = buildRenderPipelineKey({
    colorFormats: [
      formatCodeOf('rgba8unorm'),
      formatCodeOf('rgba16float'),
      formatCodeOf('r32float'),
    ],
    writeMask: 0x0f,
  });

  proc.executeCommandBuffer(
    concat(
      createShaderPacket(10, 0, bigVsCode),
      createShaderPacket(11, 1, bigFsCode),
      createRenderPipeline2Packet(70, 10, 11, 0, mrtKey),
      // Second pipeline with same VS+FS pair should hit the bounded interstage LRU cache
      createRenderPipeline2Packet(71, 10, 11, 0, mrtKey)
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);

  const vsEntry = proc.shaderModules.get(10);
  const fsEntry = proc.shaderModules.get(11);
  assert.ok(vsEntry.code.length < 1024, 'VS entry.code must still be compacted for #1077 memory budget');
  assert.ok(fsEntry.code.length < 1024, 'FS entry.code must still be compacted for #1077 memory budget');
  assert.ok(
    typeof vsEntry._interstageCode === 'string' && vsEntry._interstageCode.includes('struct VsOut'),
    'VS _interstageCode must be retained before compaction'
  );
  assert.ok(
    typeof fsEntry._interstageCode === 'string' && fsEntry._interstageCode.includes('struct FsOut'),
    'FS _interstageCode must be retained before compaction'
  );

  assert.equal(gpu.createdPipelines.length, 2);
  const pipe70 = gpu.createdPipelines[0];
  const pipe71 = gpu.createdPipelines[1];

  // VS was patched to synthesize missing @location(1) and add @interpolate(flat) on @location(2)
  assert.notEqual(pipe70.desc.vertex.module, vsEntry.module, 'VS module must be replaced with patched module');
  assert.ok(pipe70.desc.vertex.module.code.includes('@location(1)'), 'patched VS must synthesize missing @location(1)');
  assert.ok(
    pipe70.desc.vertex.module.code.includes('@interpolate(flat)'),
    'patched VS must add @interpolate(flat) to match PS integer input'
  );
  // Second pipeline reuses the cached patched VS module without compiling a duplicate
  assert.equal(pipe71.desc.vertex.module, pipe70.desc.vertex.module);
  assert.equal(handler.telemetry.interstageRemapCacheHits, 1);
  assert.equal(handler.telemetry.interstagePatchedPipelines, 2);

  // Unwritten MRT color targets 1 and 2 must have writeMask = 0 while written target 0 keeps 0x0f
  assert.equal(pipe70.desc.fragment.targets[0].writeMask, 0x0f);
  assert.equal(pipe70.desc.fragment.targets[1].writeMask, 0);
  assert.equal(pipe70.desc.fragment.targets[2].writeMask, 0);
  assert.equal(handler.telemetry.writeMasksCleared, 4); // 2 unwritten targets x 2 pipelines

  // interstagePatched propagated to _pipelineMeta and _diagnosticsTracker
  assert.equal(proc._pipelineMeta.get(70).interstagePatched, true);
  assert.equal(trackedPipelines.get(70).interstagePatched, true);

  // DestroyResource releases retained _interstageCode cleanly
  proc.executeCommandBuffer(concat(destroyResourcePacket(10), destroyResourcePacket(11)));
  assert.equal(vsEntry._interstageCode, null);
  assert.equal(fsEntry._interstageCode, null);

  handler.destroy();
  proc.destroy();
});

// -----------------------------------------------------------------------------
// Fix D: Mismatched-Size Color/Depth Attachment Proxying (Node CJS + Classic Worker VM)
// -----------------------------------------------------------------------------

test('Fix D: attachment_proxy_planner.js works in classic Web Worker VM with bounded LRU eviction', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'attachment_proxy_planner.js'), 'utf8');
  const sandbox = {
    console,
    Map,
    Set,
    Array,
    Math,
    Number,
    Object,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  vm.runInContext(src, ctx, { filename: 'attachment_proxy_planner.js' });

  const api = ctx.PlayGta6AttachmentProxyPlanner;
  assert.ok(api && typeof api.AttachmentProxyPlanner === 'function');
  assert.equal(typeof api.planAttachmentProxies, 'function');
  // Zero leaked top-level lexical declarations
  assert.doesNotThrow(() => {
    vm.runInContext('const AttachmentProxyPlanner = null; const planAttachmentProxies = null;', ctx);
  });

  // Bounded LRU cache destroys evicted proxy textures
  const destroyedHandles = [];
  let h = 1;
  const mockDev = {
    createTexture(desc) {
      const id = h++;
      return {
        id,
        desc,
        destroyed: false,
        createView: () => ({ id: h++ }),
        destroy() {
          this.destroyed = true;
          destroyedHandles.push(id);
        },
      };
    },
  };
  const planner = new api.AttachmentProxyPlanner({ maxEntries: 2 });
  const p1 = planner.acquireProxy(mockDev, 'rgba8unorm', 'rgba8unorm', 0, 1280, 720);
  const p2 = planner.acquireProxy(mockDev, 'rgba16float', 'rgba16float', 0, 1280, 720);
  // Touch p1 so p2 becomes LRU
  const p1Hit = planner.acquireProxy(mockDev, 'rgba8unorm', 'rgba8unorm', 0, 1280, 720);
  assert.equal(p1Hit.texture, p1.texture);
  // Insert p3 -> evicts p2 and destroys it
  planner.acquireProxy(mockDev, 'bgra8unorm', 'bgra8unorm', 0, 1280, 720);
  assert.equal(planner.cacheSize, 2);
  assert.deepEqual(destroyedHandles, [p2.texture.id]);

  planner.destroy();
  assert.equal(planner.cacheSize, 0);
  assert.equal(destroyedHandles.length, 3);
});

test('Fix D: mismatched color/depth attachment sizes render via cached proxy with pre-copy on load, post-copy on store, skip on discard, viewport/scissor clamp, and cleanup on destroy', () => {
  const gpu = createMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }`;
  const fsCode = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  // Texture 200: 640x360 rgba8unorm with RENDER_ATTACHMENT | COPY_SRC | COPY_DST (0x13)
  // Texture 201: 1280x720 depth32float with RENDER_ATTACHMENT (0x10)
  const stream = concat(
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsCode),
    createTexture2Packet({
      id: 200,
      width: 640,
      height: 360,
      format: formatCodeOf('rgba8unorm'),
      usage: 0x10 | 0x02 | 0x01,
    }),
    createTexture2Packet({
      id: 201,
      width: 1280,
      height: 720,
      format: formatCodeOf('depth32float'),
      usage: 0x10,
    }),
    createRenderPipeline2Packet(
      60,
      1,
      2,
      0,
      buildRenderPipelineKey({
        colorFormats: [formatCodeOf('rgba8unorm')],
        depthFormat: formatCodeOf('depth32float'),
      })
    ),
    packet(OPCODES.BEGIN_FRAME),
    // Pass 1: loadOp=load (1), storeOp=store (1) -> pre-copy IN before beginRenderPass + post-copy OUT after end()
    beginRenderPassPacket({
      colors: [{ textureId: 200, loadOp: 1, storeOp: 1 }],
      depthStencil: { textureId: 201, depthLoadOp: 2, depthStoreOp: 1, depthClearValue: 1.0 },
    }),
    setPipelinePacket(60),
    setViewportPacket(0, 0, 1280, 720, 0, 1),
    setScissorPacket(0, 0, 1280, 720),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // Pass 2: loadOp=clear (2), storeOp=discard (2) -> reuse cached proxy, NO pre-copy, NO post-copy
    beginRenderPassPacket({
      colors: [{ textureId: 200, loadOp: 2, storeOp: 2, clearValue: [0.1, 0.2, 0.3, 1] }],
      depthStencil: { textureId: 201, depthLoadOp: 2, depthStoreOp: 2, depthClearValue: 1.0 },
    }),
    setPipelinePacket(60),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.telemetry.sanitizedAttachments, 0, 'neither color nor depth should be dropped');
  assert.equal(handler.telemetry.attachmentProxiesUsed, 2);
  assert.equal(handler.getStats().attachmentProxiesUsed, 2);
  assert.equal(handler.getTelemetry().attachmentProxiesUsed, 2);

  const realColorTex = proc.textures.get(200);
  const proxyTextures = gpu.createdTextures.filter(
    (t) => t !== realColorTex && t !== proc.textures.get(201)
  );
  assert.equal(proxyTextures.length, 1, 'Pass 2 must reuse cached 1280x720 proxy texture from Pass 1');
  const proxyTex = proxyTextures[0];
  assert.equal(proxyTex.width, 1280);
  assert.equal(proxyTex.height, 720);
  assert.equal(proxyTex.format, 'rgba8unorm');
  assert.equal(proxyTex.usage, attachmentProxyMod.PROXY_TEXTURE_USAGE);

  // Verify exact command order on encoder:
  //   copyTextureToTexture(real -> proxy, 640x360)
  //   beginRenderPass(proxyView + depthView)
  //   setScissorRect(0, 0, 640, 360)
  //   setViewport(0, 0, 640, 360)  (clamped from 1280x720 to intersection 640x360)
  //   draw(3)
  //   endRenderPass
  //   copyTextureToTexture(proxy -> real, 640x360)
  //   beginRenderPass(proxyView + depthView, loadOp=clear, storeOp=discard)
  //   draw(3)
  //   endRenderPass
  //   (NO third copyTextureToTexture because Pass 2 is clear+discard!)
  const copies = gpu.events.filter((e) => e.op === 'copyTextureToTexture');
  assert.equal(copies.length, 2, 'only Pass 1 pre-copy (load) and post-copy (store) should run');
  assert.equal(copies[0].src.texture, realColorTex);
  assert.equal(copies[0].dst.texture, proxyTex);
  assert.deepEqual(copies[0].extent, { width: 640, height: 360, depthOrArrayLayers: 1 });
  assert.equal(copies[1].src.texture, proxyTex);
  assert.equal(copies[1].dst.texture, realColorTex);
  assert.deepEqual(copies[1].extent, { width: 640, height: 360, depthOrArrayLayers: 1 });

  const idxPreCopy = gpu.events.indexOf(copies[0]);
  const begins = gpu.events.filter((e) => e.op === 'beginRenderPass');
  const ends = gpu.events.filter((e) => e.op === 'endRenderPass');
  const idxBegin1 = gpu.events.indexOf(begins[0]);
  const idxEnd1 = gpu.events.indexOf(ends[0]);
  const idxPostCopy = gpu.events.indexOf(copies[1]);
  assert.ok(idxPreCopy < idxBegin1 && idxBegin1 < idxEnd1 && idxEnd1 < idxPostCopy);

  // Both passes kept depthStencilAttachment AND bound proxyView as colorAttachments[0]
  assert.equal(begins.length, 2);
  assert.equal(begins[0].desc.colorAttachments[0].view.texture, proxyTex);
  assert.equal(begins[0].desc.colorAttachments[0].loadOp, 'load');
  assert.ok(begins[0].desc.depthStencilAttachment, 'Pass 1 must keep depthStencilAttachment');
  assert.equal(begins[1].desc.colorAttachments[0].view.texture, proxyTex);
  assert.equal(begins[1].desc.colorAttachments[0].loadOp, 'clear');
  assert.equal(begins[1].desc.colorAttachments[0].storeOp, 'discard');
  assert.ok(begins[1].desc.depthStencilAttachment, 'Pass 2 must keep depthStencilAttachment');

  // Viewport and scissor clamped to intersection rect [0, 0, 640, 360]
  const vps = gpu.events.filter((e) => e.op === 'setViewport');
  assert.equal(vps.length, 1);
  assert.equal(vps[0].w, 640);
  assert.equal(vps[0].h, 360);
  const scissors = gpu.events.filter((e) => e.op === 'setScissorRect');
  assert.ok(scissors.length >= 1);
  for (const sc of scissors) {
    assert.equal(sc.x, 0);
    assert.equal(sc.y, 0);
    assert.equal(sc.w, 640);
    assert.equal(sc.h, 360);
  }

  // Cleanup destroys cached proxy texture
  handler.destroy();
  assert.equal(proxyTex.destroyed, true, 'handler.destroy() must destroy cached proxy textures');
  proc.destroy();
});
