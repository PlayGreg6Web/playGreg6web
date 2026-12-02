import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const { WgpuCommandProcessor, OPCODES, BUFFER_USAGE, INDEX_FORMAT } = require('../web/workers/wgpu_worker.js');
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');
const rs = require('../web/workers/render_state_packets.js');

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
    key[122] = 2;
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

function createComputePipelinePacket(id, csId) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  return packet(OPCODES.CREATE_COMPUTE_PIPELINE, p);
}

function setComputePipelinePacket(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return packet(OPCODES.SET_COMPUTE_PIPELINE, p);
}

function dispatchComputePacket(x, y, z) {
  const p = new Uint8Array(12);
  const v = new DataView(p.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, z, true);
  return packet(OPCODES.DISPATCH_COMPUTE, p);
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

function setVertexBufferPacket(slot, bufferId, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, slot, true);
  v.setUint32(4, bufferId, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.SET_VERTEX_BUFFER, p);
}

function setIndexBufferPacket(bufferId, indexFormat = INDEX_FORMAT.UINT16, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, indexFormat, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.SET_INDEX_BUFFER, p);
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

function drawPacket(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, vertexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstVertex, true);
  v.setUint32(12, firstInstance, true);
  return packet(OPCODES.DRAW, p);
}

function drawIndexedPacket(indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(20);
  const v = new DataView(p.buffer);
  v.setUint32(0, indexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstIndex, true);
  v.setInt32(12, baseVertex, true);
  v.setUint32(16, firstInstance, true);
  return packet(OPCODES.DRAW_INDEXED, p);
}

function drawIndirectPacket(bufferId, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, 0, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.DRAW_INDIRECT, p);
}

function drawIndexedIndirectPacket(bufferId, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, 0, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.DRAW_INDEXED_INDIRECT, p);
}

/**
 * Strict mock WebGPU device that enforces the Dawn/Chrome rule:
 * every RenderPassEncoder draw*() MUST have a pipeline bound on THAT pass,
 * otherwise records a `No pipeline set.` validation error (just like Chrome Iter 12).
 */
function createStrictPipelineMockGpu({ canvasWidth = 1280, canvasHeight = 720 } = {}) {
  let nextHandle = 1;
  const events = [];
  const noPipelineErrors = [];
  const passRecords = [];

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
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const handle = nextHandle++;
      const size = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] ?? 1, depthOrArrayLayers: desc.size[2] ?? 1 }
        : {
            width: desc.size?.width ?? 1,
            height: desc.size?.height ?? 1,
            depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
          };
      return {
        kind: 'GPUTexture',
        handle,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers,
        format: desc.format,
        usage: desc.usage,
        sampleCount: desc.sampleCount ?? 1,
        desc,
        destroyed: false,
        createView(vDesc = {}) {
          return {
            kind: 'GPUTextureView',
            textureHandle: handle,
            width: size.width,
            height: size.height,
            format: vDesc.format || desc.format,
            desc: vDesc,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, entries: desc.entries };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, layout: desc.layout, entries: desc.entries };
    },
    createRenderPipeline(desc) {
      const handle = nextHandle++;
      return {
        kind: 'GPURenderPipeline',
        handle,
        desc,
        getBindGroupLayout(index) {
          return { kind: 'GPUBindGroupLayout', autoFor: handle, index };
        },
      };
    },
    createComputePipeline(desc) {
      const handle = nextHandle++;
      return {
        kind: 'GPUComputePipeline',
        handle,
        desc,
        getBindGroupLayout(index) {
          return { kind: 'GPUBindGroupLayout', autoFor: handle, index };
        },
      };
    },
    createCommandEncoder() {
      events.push({ op: 'createCommandEncoder' });
      return {
        beginRenderPass(desc) {
          const rec = {
            kind: 'render',
            desc,
            boundPipeline: null,
            ops: [],
          };
          passRecords.push(rec);
          events.push({ op: 'beginRenderPass', desc });
          return {
            setPipeline(p) {
              rec.boundPipeline = p;
              rec.ops.push({ op: 'setPipeline', pipeline: p });
              events.push({ op: 'setPipeline', pipeline: p });
            },
            setBindGroup(idx, bg, dynOffsets) {
              rec.ops.push({ op: 'setBindGroup', idx, bg, dynOffsets });
              events.push({ op: 'setBindGroup', idx, bg });
            },
            setVertexBuffer(slot, buf, off, size) {
              rec.ops.push({ op: 'setVertexBuffer', slot, buf, off, size });
              events.push({ op: 'setVertexBuffer', slot, buf });
            },
            setIndexBuffer(buf, fmt, off, size) {
              rec.ops.push({ op: 'setIndexBuffer', buf, fmt, off, size });
              events.push({ op: 'setIndexBuffer', buf, fmt });
            },
            setViewport(x, y, w, h, minD, maxD) {
              rec.ops.push({ op: 'setViewport', x, y, w, h, minD, maxD });
              events.push({ op: 'setViewport', x, y, w, h });
            },
            setScissorRect(x, y, w, h) {
              rec.ops.push({ op: 'setScissorRect', x, y, w, h });
              events.push({ op: 'setScissorRect', x, y, w, h });
            },
            setBlendConstant() {},
            setStencilReference() {},
            draw(vc, ic, fv, fi) {
              if (!rec.boundPipeline) {
                noPipelineErrors.push(`No pipeline set. - RenderPassEncoder.Draw(${vc}, ${ic}, ${fv}, ${fi})`);
              }
              rec.ops.push({ op: 'draw', vc, ic, fv, fi, pipeline: rec.boundPipeline });
              events.push({ op: 'draw', vc, ic, fv, fi, pipeline: rec.boundPipeline });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              if (!rec.boundPipeline) {
                noPipelineErrors.push(`No pipeline set. - RenderPassEncoder.DrawIndexed(${ic})`);
              }
              rec.ops.push({ op: 'drawIndexed', ic, inst, fi, bv, finst, pipeline: rec.boundPipeline });
              events.push({ op: 'drawIndexed', ic, inst, pipeline: rec.boundPipeline });
            },
            drawIndirect(buf, off) {
              if (!rec.boundPipeline) {
                noPipelineErrors.push(`No pipeline set. - RenderPassEncoder.DrawIndirect(${off})`);
              }
              rec.ops.push({ op: 'drawIndirect', buf, off, pipeline: rec.boundPipeline });
              events.push({ op: 'drawIndirect', off, pipeline: rec.boundPipeline });
            },
            drawIndexedIndirect(buf, off) {
              if (!rec.boundPipeline) {
                noPipelineErrors.push(`No pipeline set. - RenderPassEncoder.DrawIndexedIndirect(${off})`);
              }
              rec.ops.push({ op: 'drawIndexedIndirect', buf, off, pipeline: rec.boundPipeline });
              events.push({ op: 'drawIndexedIndirect', off, pipeline: rec.boundPipeline });
            },
            end() {
              rec.ops.push({ op: 'end' });
              events.push({ op: 'endRenderPass' });
            },
          };
        },
        beginComputePass() {
          const rec = {
            kind: 'compute',
            boundPipeline: null,
            ops: [],
          };
          passRecords.push(rec);
          events.push({ op: 'beginComputePass' });
          return {
            setPipeline(p) {
              rec.boundPipeline = p;
              rec.ops.push({ op: 'setComputePipeline', pipeline: p });
              events.push({ op: 'setComputePipeline', pipeline: p });
            },
            setBindGroup(idx, bg) {
              rec.ops.push({ op: 'setComputeBindGroup', idx, bg });
            },
            dispatchWorkgroups(x, y, z) {
              if (!rec.boundPipeline) {
                noPipelineErrors.push(`No compute pipeline set. - Dispatch(${x}, ${y}, ${z})`);
              }
              rec.ops.push({ op: 'dispatchWorkgroups', x, y, z });
              events.push({ op: 'dispatchWorkgroups', x, y, z });
            },
            end() {
              rec.ops.push({ op: 'end' });
              events.push({ op: 'endComputePass' });
            },
          };
        },
        copyTextureToTexture() {},
        copyBufferToTexture() {},
        finish() {
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {
        events.push({ op: 'submit' });
      },
    },
  };

  const ctx = {
    canvas: { width: canvasWidth, height: canvasHeight },
    configure() {},
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  return { device, ctx, events, noPipelineErrors, passRecords, swapchainView };
}

const VS_CODE = `@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}`;
const FS_CODE = `@group(0) @binding(0) var<uniform> cb0: vec4<f32>;
@fragment fn fs_main() -> @location(0) vec4<f32> { return cb0; }`;
const CS_CODE = `@compute @workgroup_size(1) fn cs_main() {}`;

function buildCommonResources() {
  return concat(
    createShaderPacket(1, 0, VS_CODE),
    createShaderPacket(2, 1, FS_CODE),
    createShaderPacket(3, 2, CS_CODE),
    createBufferPacket(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256),
    createBufferPacket(11, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 256),
    createBufferPacket(12, BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST, 256),
    createBufferPacket(13, BUFFER_USAGE.INDIRECT | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 64),
    createTexture2Packet({ id: 20, width: 512, height: 512, format: formatCodeOf('rgba8unorm') }),
    createBindGroupLayoutPacket(30, [{ binding: 0, visibility: 3, type: 0, subtype: 0 }]),
    createPipelineLayoutPacket(31, [30]),
    createBindGroup2Packet(32, 30, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]),
    createRenderPipeline2Packet(40, 1, 2, 31, buildRenderPipelineKey({ colorFormats: [formatCodeOf('rgba8unorm')] })),
    createRenderPipeline2Packet(41, 1, 2, 31, buildRenderPipelineKey({ colorFormats: [formatCodeOf('bgra8unorm')] })),
    createComputePipelinePacket(50, 3)
  );
}

// ---------------------------------------------------------------------------
// 1. Bug 1a: Pre-pass SetPipeline before offscreen BeginRenderPass in coalesceIntermediatePresent
// ---------------------------------------------------------------------------

test('#2419/#663 coalesceIntermediatePresent preserves pre-pass SetPipeline before offscreen BeginRenderPass (Bink Draw(4,1,0,0))', () => {
  const gpu = createStrictPipelineMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const stream = concat(
    buildCommonResources(),
    // Frame 1 (coalesced): SetPipeline(40) emitted BEFORE BeginRenderPass(offscreen 20)
    packet(OPCODES.BEGIN_FRAME),
    setPipelinePacket(40),
    beginRenderPassPacket({ colors: [{ textureId: 20, loadOp: 2, storeOp: 1 }] }),
    setBindGroup2Packet(0, 32),
    drawPacket(4, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // Swapchain pass in Frame 1 (skipped during coalescing)
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(6, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),

    // Frame 2 (final Present)
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  const res = proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.equal(res.presents, 1);
  assert.equal(proc._coalescedPresents, 1);
  assert.deepEqual(gpu.noPipelineErrors, [], 'must emit zero WebGPU "No pipeline set." errors');
  assert.equal(proc._passDispatch.getGuardStats().noPipelineDrawSkips, 0, 'valid pre-pass pipeline draw must NOT be skipped');

  const renderPasses = gpu.passRecords.filter((r) => r.kind === 'render');
  assert.equal(renderPasses.length, 2, 'must execute coalesced offscreen pass + final swapchain pass');
  const offscreenPass = renderPasses[0];
  const offscreenSetPipeIdx = offscreenPass.ops.findIndex((o) => o.op === 'setPipeline');
  const offscreenDrawIdx = offscreenPass.ops.findIndex((o) => o.op === 'draw');
  assert.ok(offscreenSetPipeIdx >= 0, 'offscreen pass must bind pre-pass pipeline');
  assert.ok(offscreenDrawIdx > offscreenSetPipeIdx, 'setPipeline must precede draw(4,1,0,0) on offscreen pass');
  assert.equal(offscreenPass.ops[offscreenDrawIdx].vc, 4);
  assert.strictEqual(offscreenPass.ops[offscreenDrawIdx].pipeline, proc.pipelines.get(40));

  const draws = gpu.events.filter((e) => e.op === 'draw');
  assert.deepEqual(
    draws.map((d) => d.vc),
    [4, 3],
    'must preserve offscreen Draw(4) and final swapchain Draw(3) losslessly'
  );

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 2. Bug 1b: Pre-pass pipeline + VB/IB/BG/Viewport/Scissor after compute pass in coalesceIntermediatePresent
// ---------------------------------------------------------------------------

test('#2419/#663 coalesceIntermediatePresent preserves pre-pass render pipeline, VB, IB, bindGroup2, viewport & scissor after compute pass', () => {
  const gpu = createStrictPipelineMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const stream = concat(
    buildCommonResources(),
    // Frame 1 (coalesced): compute pass followed by pre-pass render state before offscreen BeginRenderPass
    packet(OPCODES.BEGIN_FRAME),
    setComputePipelinePacket(50),
    dispatchComputePacket(1, 1, 1),
    setPipelinePacket(40),
    setVertexBufferPacket(0, 11, 0),
    setIndexBufferPacket(12, INDEX_FORMAT.UINT16, 0),
    setBindGroup2Packet(0, 32),
    setViewportPacket(0, 0, 256, 256, 0, 1),
    setScissorPacket(0, 0, 256, 256),
    beginRenderPassPacket({ colors: [{ textureId: 20, loadOp: 2, storeOp: 1 }] }),
    drawIndexedPacket(6, 1, 0, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),

    // Frame 2 (final Present)
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.deepEqual(gpu.noPipelineErrors, [], 'must emit zero WebGPU "No pipeline set." errors');
  assert.equal(proc._passDispatch.getGuardStats().noPipelineDrawSkips, 0);

  const computePasses = gpu.passRecords.filter((r) => r.kind === 'compute');
  assert.equal(computePasses.length, 1);
  assert.ok(computePasses[0].ops.some((o) => o.op === 'dispatchWorkgroups'));

  const renderPasses = gpu.passRecords.filter((r) => r.kind === 'render');
  assert.equal(renderPasses.length, 2);
  const offOps = renderPasses[0].ops;
  const pipeIdx = offOps.findIndex((o) => o.op === 'setPipeline');
  const vbIdx = offOps.findIndex((o) => o.op === 'setVertexBuffer');
  const ibIdx = offOps.findIndex((o) => o.op === 'setIndexBuffer');
  const vpIdx = offOps.findIndex((o) => o.op === 'setViewport');
  const scIdx = offOps.findIndex((o) => o.op === 'setScissorRect');
  const bgIdx = offOps.findIndex((o) => o.op === 'setBindGroup');
  const drawIdx = offOps.findIndex((o) => o.op === 'drawIndexed');

  assert.ok(pipeIdx >= 0, 'pre-pass pipeline must be bound');
  assert.ok(vbIdx > pipeIdx, 'pre-pass vertex buffer must be replayed onto offscreen pass');
  assert.ok(ibIdx > pipeIdx, 'pre-pass index buffer must be replayed onto offscreen pass');
  assert.ok(vpIdx > pipeIdx, 'pre-pass viewport must be replayed onto offscreen pass');
  assert.ok(scIdx > pipeIdx, 'pre-pass scissor must be replayed onto offscreen pass');
  assert.ok(bgIdx > pipeIdx, 'pre-pass bindGroup2 must be replayed onto offscreen pass');
  assert.ok(drawIdx > bgIdx, 'drawIndexed must execute after pre-pass state replay');
  assert.equal(offOps[drawIdx].ic, 6);

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 3. Bug 1c + Bug 3: Skipped swapchain pass pipeline must NOT leak into offscreen pass
// ---------------------------------------------------------------------------

test('#2419/#663 coalesceIntermediatePresent isolates skipped swapchain pass pipeline and skips offscreen draw without pipeline cleanly', () => {
  const gpu = createStrictPipelineMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const stream = concat(
    buildCommonResources(),
    // Frame 1 (coalesced): skipped swapchain pass sets pipeline 41, then offscreen pass draws with NO pipeline
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(6, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 20, loadOp: 2, storeOp: 1 }] }),
    drawPacket(4, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),

    // Frame 2 (final Present): valid swapchain draw
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(41),
    setBindGroup2Packet(0, 32),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.deepEqual(gpu.noPipelineErrors, [], 'skipped swapchain pass must not cause No pipeline set. in offscreen pass');
  assert.equal(proc._passDispatch.getGuardStats().noPipelineDrawSkips, 1, 'pipeline-less offscreen draw must be skipped');

  const renderPasses = gpu.passRecords.filter((r) => r.kind === 'render');
  assert.equal(renderPasses.length, 2);
  assert.equal(
    renderPasses[0].ops.filter((o) => o.op === 'setPipeline').length,
    0,
    'swapchain pipeline 41 must not leak into subsequent offscreen pass'
  );
  assert.equal(
    renderPasses[0].ops.filter((o) => o.op === 'draw').length,
    0,
    'offscreen draw with no bound pipeline must not reach WebGPU'
  );
  assert.equal(renderPasses[1].ops.filter((o) => o.op === 'draw').length, 1);

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 4. Bug 2: executePresentRenderDraw re-binds pipeline onto freshly opened GPURenderPassEncoder
// ---------------------------------------------------------------------------

test('#2419/#663 executePresentRenderDraw re-binds pipeline onto fresh pass when ps.activePipeline matches but _activePassState.pipeline is null', () => {
  const gpu = createStrictPipelineMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });

  const pipeObj = gpu.device.createRenderPipeline({ label: 'reused-pipe' });
  proc.pipelines.set(40, pipeObj);
  proc._pipelineMeta.set(40, { id: 40, colorFormats: ['rgba8unorm'], depthFormat: null, sampleCount: 1 });

  // Case A: pass-compat check path (activePassFormats present, compatRes.pipeline === ps.activePipeline,
  // but beginRenderPass cleared _activePassState.pipeline = null).
  const encA = gpu.device.createCommandEncoder();
  const passA = encA.beginRenderPass({ colorAttachments: [] });
  proc._presentState.activePass = passA;
  proc._presentState.activePassKind = 'render';
  proc._presentState.activePipelineId = 40;
  proc._presentState.activePipeline = pipeObj;
  proc._presentState.activePipelineMeta = proc._pipelineMeta.get(40);
  proc._presentState.activePassFormats = { colorFormats: ['rgba8unorm'], depthFormat: null, sampleCount: 1 };
  proc._presentState.activePipelinePassFormatsChecked = null;
  proc._presentState.specializedActiveKey = null;
  proc._resetActivePassState(); // simulates beginRenderPass resetting _activePassState.pipeline = null

  proc._passDispatch.executePresentRenderDraw(
    proc,
    'Draw',
    { vertexCount: 4, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    false
  );
  assert.deepEqual(gpu.noPipelineErrors, [], 'pass-compat path must bind pipeline onto fresh pass before draw');
  assert.strictEqual(proc._activePassState.pipeline, pipeObj);
  assert.equal(gpu.passRecords[0].ops.filter((o) => o.op === 'setPipeline').length, 1);
  assert.equal(gpu.passRecords[0].ops.filter((o) => o.op === 'draw').length, 1);

  // Case B: direct re-bind path (activePassFormats is null / already checked, ps.activePipeline === pipeObj,
  // but _activePassState.pipeline === null on a fresh pass).
  const encB = gpu.device.createCommandEncoder();
  const passB = encB.beginRenderPass({ colorAttachments: [] });
  proc._presentState.activePass = passB;
  proc._presentState.activePassKind = 'render';
  proc._presentState.activePipelineId = 40;
  proc._presentState.activePipeline = pipeObj;
  proc._presentState.activePassFormats = null;
  proc._presentState.specializedActiveKey = null;
  proc._resetActivePassState();

  proc._passDispatch.executePresentRenderDraw(
    proc,
    'Draw',
    { vertexCount: 4, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    false
  );
  assert.deepEqual(gpu.noPipelineErrors, [], 'direct re-bind path must bind pipeline onto fresh pass before draw');
  assert.strictEqual(proc._activePassState.pipeline, pipeObj);
  assert.equal(gpu.passRecords[1].ops.filter((o) => o.op === 'setPipeline').length, 1);
  assert.equal(gpu.passRecords[1].ops.filter((o) => o.op === 'draw').length, 1);

  // Case C: throwing setPipeline during re-bind aborts draw cleanly without calling pass.draw()
  let throwingDrawCalls = 0;
  const throwingPass = {
    setPipeline() {
      throw new Error('simulated SetPipeline failure');
    },
    draw() {
      throwingDrawCalls += 1;
    },
  };
  proc._presentState.activePass = throwingPass;
  proc._presentState.activePassKind = 'render';
  proc._presentState.activePipelineId = 40;
  proc._presentState.activePipeline = pipeObj;
  proc._presentState.activePassFormats = null;
  proc._resetActivePassState();

  const errorsBefore = proc._validationErrorCount;
  proc._passDispatch.executePresentRenderDraw(
    proc,
    'Draw',
    { vertexCount: 4, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    false
  );
  assert.equal(throwingDrawCalls, 0, 'failed pipeline re-bind must abort draw');
  assert.equal(proc._presentState.activePipeline, null);
  assert.ok(proc._validationErrorCount > errorsBefore, 'SetPipeline failure must be recorded');

  proc.destroy();
});

// ---------------------------------------------------------------------------
// 5. Bug 3: Hard No-Pipeline guard across all 4 draw opcodes in flushPresent & coalesceIntermediatePresent
// ---------------------------------------------------------------------------

test('#2419/#663 hard No pipeline set. guard skips Draw, DrawIndexed, DrawIndirect, and DrawIndexedIndirect without poisoning CommandBuffer', () => {
  const gpu = createStrictPipelineMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const stream = concat(
    buildCommonResources(),
    // Frame 1 (coalesced): offscreen pass with NO SetPipeline issuing all 4 draw variants
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 20, loadOp: 2, storeOp: 1 }] }),
    setIndexBufferPacket(12, INDEX_FORMAT.UINT16, 0),
    drawPacket(4, 1, 0, 0),
    drawIndexedPacket(6, 1, 0, 0, 0),
    drawIndirectPacket(13, 0),
    drawIndexedIndirectPacket(13, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT),

    // Frame 2 (final flushPresent): swapchain pass with NO SetPipeline issuing Draw + DrawIndexed
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setIndexBufferPacket(12, INDEX_FORMAT.UINT16, 0),
    drawPacket(4, 1, 0, 0),
    drawIndexedPacket(6, 1, 0, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.deepEqual(gpu.noPipelineErrors, [], 'zero No pipeline set. errors across coalesced and final presents');
  assert.equal(proc._passDispatch.getGuardStats().noPipelineDrawSkips, 6, 'all 6 pipeline-less draws must be skipped');
  assert.equal(proc._skippedDrawCount, 6);
  assert.equal(
    gpu.events.filter((e) => e.op === 'draw' || e.op === 'drawIndexed' || e.op === 'drawIndirect' || e.op === 'drawIndexedIndirect').length,
    0,
    'no pipeline-less draw call may reach GPURenderPassEncoder'
  );

  // Also test destroyed activePipeline where _activePassState.pipeline remains null
  const destroyedPipe = gpu.device.createRenderPipeline({ label: 'dead-pipe' });
  destroyedPipe.destroyed = true;
  proc.pipelines.set(99, destroyedPipe);
  const enc = gpu.device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [] });
  proc._presentState.activePass = pass;
  proc._presentState.activePassKind = 'render';
  proc._presentState.activePipelineId = 99;
  proc._presentState.activePipeline = destroyedPipe;
  proc._presentState.activePassFormats = null;
  proc._presentState.specializedActiveKey = null;
  proc._resetActivePassState();

  proc._passDispatch.executePresentRenderDraw(
    proc,
    'Draw',
    { vertexCount: 4, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    false
  );
  assert.deepEqual(gpu.noPipelineErrors, [], 'destroyed pipeline must not trigger No pipeline set.');
  assert.equal(proc._passDispatch.getGuardStats().noPipelineDrawSkips, 7);

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 6. Classic Web Worker importScripts compatibility
// ---------------------------------------------------------------------------

test('#2419/#663 wgpu_pass_dispatch.js loads cleanly via classic Web Worker importScripts and exposes noPipelineDrawSkips', () => {
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    TextEncoder,
    TextDecoder,
    performance,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  const full = path.resolve(WORKERS_DIR, 'wgpu_pass_dispatch.js');
  vm.runInContext(readFileSync(full, 'utf8'), ctx, { filename: full });

  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch?.WgpuPassDispatch, 'function');
  const dispatch = new ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch();
  assert.equal(dispatch.getGuardStats().noPipelineDrawSkips, 0);
  assert.equal(new WgpuPassDispatch().getGuardStats().noPipelineDrawSkips, 0);
});
