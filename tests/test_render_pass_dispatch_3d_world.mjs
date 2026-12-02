import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');
const passCodec = require('../web/workers/render_pass_packet_codec.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const {
  WgpuPassDispatch,
  createWgpuPassDispatch,
  validateIndirectBufferCommand,
  validateBindGroupSlotAndOffsets,
  resolveCommandInputSlice,
  clampViewportValues,
  clampScissorValues,
  BUFFER_USAGE_INDIRECT,
} = passDispatchMod;

const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  SHADER_STAGE,
  INDEX_FORMAT,
} = wgpuWorkerMod;

const {
  RenderStatePackets,
  installRenderStatePackets,
  V2_OPCODES,
  SWAPCHAIN_TEXTURE_ID,
  TEXTURE_FORMAT_NAMES,
} = renderStateMod;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `Unknown texture format: ${name}`);
  return idx;
}

function concat(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function makePacket(opcode, payload = new Uint8Array(0)) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const out = new Uint8Array(8 + bytes.byteLength);
  const v = new DataView(out.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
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

function createBufferPkt(id, size, usage) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(size), true);
  return makePacket(OPCODES.CREATE_BUFFER, p);
}

function createShaderPkt(id, stage, code) {
  const enc = new TextEncoder().encode(code);
  const p = new Uint8Array(16 + enc.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  p.set(enc, 16);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, p);
}

function createRenderPipelinePkt(id, vsId, fsId) {
  const p = new Uint8Array(24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  return makePacket(OPCODES.CREATE_RENDER_PIPELINE, p);
}

function createComputePipelinePkt(id, csId) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  return makePacket(OPCODES.CREATE_COMPUTE_PIPELINE, p);
}

function createTexture2Pkt({
  id,
  width,
  height,
  depthOrArrayLayers = 1,
  mipLevels = 1,
  sampleCount = 1,
  dimension = 1,
  format = formatCodeOf('rgba8unorm'),
  usage = TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_SRC,
}) {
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
  return makePacket(V2_OPCODES.CREATE_TEXTURE2, p);
}

function beginRenderPassPkt({ colors = [], depthStencil = null } = {}) {
  const p = new Uint8Array(368);
  const v = new DataView(p.buffer);
  v.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i];
    if (!c) continue;
    const o = 8 + 40 * i;
    v.setUint32(o, c.textureId, true);
    v.setUint8(o + 4, c.loadOp ?? 2); // 1=load, 2=clear
    v.setUint8(o + 5, c.storeOp ?? 1); // 1=store, 2=discard
    writeViewDesc(v, o + 8, c.view);
    const cv = c.clearValue || [0, 0, 0, 1];
    v.setFloat32(o + 24, cv[0], true);
    v.setFloat32(o + 28, cv[1], true);
    v.setFloat32(o + 32, cv[2], true);
    v.setFloat32(o + 36, cv[3], true);
  }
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
  return makePacket(V2_OPCODES.BEGIN_RENDER_PASS, p);
}

function endRenderPassPkt() {
  return makePacket(V2_OPCODES.END_RENDER_PASS);
}

function setPipelinePkt(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return makePacket(OPCODES.SET_PIPELINE, p);
}

function setComputePipelinePkt(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return makePacket(OPCODES.SET_COMPUTE_PIPELINE, p);
}

function setVertexBufferPkt(slot, bufferId, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, slot, true);
  v.setUint32(4, bufferId, true);
  v.setBigUint64(8, BigInt(offset), true);
  return makePacket(OPCODES.SET_VERTEX_BUFFER, p);
}

function setIndexBufferPkt(bufferId, format = INDEX_FORMAT.UINT16, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, format, true);
  v.setBigUint64(8, BigInt(offset), true);
  return makePacket(OPCODES.SET_INDEX_BUFFER, p);
}

function setViewportPkt(x, y, width, height, minDepth = 0, maxDepth = 1) {
  const p = new Uint8Array(24);
  const v = new DataView(p.buffer);
  v.setFloat32(0, x, true);
  v.setFloat32(4, y, true);
  v.setFloat32(8, width, true);
  v.setFloat32(12, height, true);
  v.setFloat32(16, minDepth, true);
  v.setFloat32(20, maxDepth, true);
  return makePacket(V2_OPCODES.SET_VIEWPORT, p);
}

function setScissorPkt(x, y, width, height) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, width, true);
  v.setUint32(12, height, true);
  return makePacket(V2_OPCODES.SET_SCISSOR_RECT, p);
}

function setBlendConstantPkt(r, g, b, a) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setFloat32(0, r, true);
  v.setFloat32(4, g, true);
  v.setFloat32(8, b, true);
  v.setFloat32(12, a, true);
  return makePacket(V2_OPCODES.SET_BLEND_CONSTANT, p);
}

function setStencilRefPkt(ref) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, ref >>> 0, true);
  return makePacket(V2_OPCODES.SET_STENCIL_REFERENCE, p);
}

function drawPkt(vertexCount = 3, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, vertexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstVertex, true);
  v.setUint32(12, firstInstance, true);
  return makePacket(OPCODES.DRAW, p);
}

function drawIndexedPkt(indexCount = 6, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(20);
  const v = new DataView(p.buffer);
  v.setUint32(0, indexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstIndex, true);
  v.setInt32(12, baseVertex, true);
  v.setUint32(16, firstInstance, true);
  return makePacket(OPCODES.DRAW_INDEXED, p);
}

function dispatchComputePkt(x = 1, y = 1, z = 1) {
  const p = new Uint8Array(12);
  const v = new DataView(p.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, z, true);
  return makePacket(OPCODES.DISPATCH_COMPUTE, p);
}

function createMockGpu({
  canvasWidth = 1280,
  canvasHeight = 720,
  noRetainPassDescriptor = false,
  throwOnBeginRenderPassIdx = -1,
  returnNullOnBeginRenderPassIdx = -1,
  throwOnEncoderFinish = false,
  throwOnPassEnd = false,
} = {}) {
  let nextHandle = 1;
  let beginRenderPassCount = 0;
  const renderPasses = [];
  const computePasses = [];
  const submitted = [];

  const swapchainView = { kind: 'GPUTextureView', isSwapchain: true, handle: 90000, destroyed: false };
  const swapchainTexture = {
    kind: 'GPUTexture',
    isSwapchain: true,
    width: canvasWidth,
    height: canvasHeight,
    format: 'bgra8unorm',
    destroyed: false,
    createView(desc = null) {
      if (!desc || !desc.format) return swapchainView;
      return {
        kind: 'GPUTextureView',
        isSwapchain: true,
        handle: nextHandle++,
        texture: swapchainTexture,
        format: desc.format,
        destroyed: false,
      };
    },
  };

  const device = {
    features: new Set(['depth32float-stencil8', 'rg11b10ufloat-renderable']),
    limits: {
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 64,
      maxTextureDimension2D: 8192,
      maxBindGroups: 4,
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
    createTexture(desc) {
      const size = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] || 1, depthOrArrayLayers: desc.size[2] || 1 }
        : desc.size;
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        sampleCount: desc.sampleCount || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        viewFormats: desc.viewFormats ? desc.viewFormats.slice() : undefined,
        desc,
        destroyed: false,
        createView(viewDesc = {}) {
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            viewDesc: viewDesc ? { ...viewDesc } : {},
            format: (viewDesc && viewDesc.format) || tex.format,
            dimension: (viewDesc && viewDesc.dimension) || tex.dimension,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createRenderPipeline(desc) {
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout', handle: nextHandle++ }),
      };
    },
    createComputePipeline(desc) {
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout', handle: nextHandle++ }),
      };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, entries: desc.entries };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createCommandEncoder() {
      const encoder = {
        _noRetainPassDescriptor: noRetainPassDescriptor,
        beginRenderPass(desc) {
          const idx = beginRenderPassCount;
          beginRenderPassCount += 1;
          if (idx === throwOnBeginRenderPassIdx) {
            throw new Error('simulated beginRenderPass failure');
          }
          if (idx === returnNullOnBeginRenderPassIdx) {
            return null;
          }
          // Snapshot descriptor metadata synchronously (as Dawn does).
          const colorSnapshots = Array.isArray(desc.colorAttachments)
            ? desc.colorAttachments.map((att) =>
                att
                  ? {
                      view: att.view,
                      loadOp: att.loadOp,
                      storeOp: att.storeOp,
                      clearValue: att.clearValue ? { ...att.clearValue } : undefined,
                    }
                  : null
              )
            : [];
          const dsSnapshot = desc.depthStencilAttachment
            ? {
                view: desc.depthStencilAttachment.view,
                depthLoadOp: desc.depthStencilAttachment.depthLoadOp,
                depthStoreOp: desc.depthStencilAttachment.depthStoreOp,
                depthClearValue: desc.depthStencilAttachment.depthClearValue,
                depthReadOnly: desc.depthStencilAttachment.depthReadOnly,
                stencilLoadOp: desc.depthStencilAttachment.stencilLoadOp,
                stencilStoreOp: desc.depthStencilAttachment.stencilStoreOp,
                stencilClearValue: desc.depthStencilAttachment.stencilClearValue,
                stencilReadOnly: desc.depthStencilAttachment.stencilReadOnly,
              }
            : null;
          const log = {
            index: renderPasses.length,
            colorAttachments: colorSnapshots,
            depthStencilAttachment: dsSnapshot,
            rawDescRef: desc,
            setPipeline: [],
            setVertexBuffer: [],
            setIndexBuffer: [],
            setViewport: [],
            setScissorRect: [],
            setBlendConstant: [],
            setStencilReference: [],
            draw: [],
            drawIndexed: [],
            ended: false,
          };
          renderPasses.push(log);
          return {
            setPipeline(p) {
              log.setPipeline.push(p);
            },
            setBindGroup() {},
            setVertexBuffer(slot, buf, off, size) {
              log.setVertexBuffer.push({ slot, buf, off, size });
            },
            setIndexBuffer(buf, fmt, off, size) {
              log.setIndexBuffer.push({ buf, fmt, off, size });
            },
            setViewport(x, y, w, h, minD, maxD) {
              log.setViewport.push({ x, y, w, h, minD, maxD });
            },
            setScissorRect(x, y, w, h) {
              log.setScissorRect.push({ x, y, w, h });
            },
            setBlendConstant(c) {
              log.setBlendConstant.push({ r: c.r, g: c.g, b: c.b, a: c.a });
            },
            setStencilReference(ref) {
              log.setStencilReference.push(ref);
            },
            draw(vc, ic, fv, fi) {
              log.draw.push({ vc, ic, fv, fi });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              log.drawIndexed.push({ ic, inst, fi, bv, finst });
            },
            end() {
              log.ended = true;
              if (throwOnPassEnd) {
                throw new Error('simulated pass.end() failure');
              }
            },
          };
        },
        beginComputePass() {
          const log = {
            index: computePasses.length,
            setPipeline: [],
            dispatchWorkgroups: [],
            ended: false,
          };
          computePasses.push(log);
          return {
            setPipeline(p) {
              log.setPipeline.push(p);
            },
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) {
              log.dispatchWorkgroups.push({ x, y, z });
            },
            end() {
              log.ended = true;
            },
          };
        },
        copyTextureToTexture() {},
        copyBufferToBuffer() {},
        finish() {
          if (throwOnEncoderFinish) {
            throw new Error('simulated encoder.finish() failure');
          }
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
      return encoder;
    },
    queue: {
      submit(cbs) {
        submitted.push(...cbs);
      },
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone: async () => {},
    },
  };

  const ctx = {
    canvas: { width: canvasWidth, height: canvasHeight },
    configure() {},
    getCurrentTexture: () => swapchainTexture,
  };

  return { device, ctx, renderPasses, computePasses, submitted, swapchainTexture, swapchainView };
}

const SIMPLE_VS = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const SIMPLE_FS = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const SIMPLE_CS = '@compute @workgroup_size(1) fn cs_main() {}';

// =============================================================================
// 1. Multi-pass 3D-world MRT state resets, attachment layouts & skipped passes
// =============================================================================

test('3D-world multi-pass MRT pipeline preserves sparse slots, depth/stencil ops, and resets state across every pass boundary (including skipped empty passes)', () => {
  const gpu = createMockGpu({ canvasWidth: 1280, canvasHeight: 720 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Setup 3D world resources: shadow depth, 3 G-buffer MRTs (with sparse slot 1),
  // combined depth-stencil, HDR lighting RT, destroyed RT for skipped pass, VB/IB, pipelines.
  const setup = concat(
    createBufferPkt(1, 4096, BUFFER_USAGE.VERTEX),
    createBufferPkt(2, 4096, BUFFER_USAGE.INDEX),
    createShaderPkt(10, SHADER_STAGE.VERTEX, SIMPLE_VS),
    createShaderPkt(11, SHADER_STAGE.FRAGMENT, SIMPLE_FS),
    createShaderPkt(12, SHADER_STAGE.COMPUTE, SIMPLE_CS),
    createRenderPipelinePkt(100, 10, 11),
    createComputePipelinePkt(200, 12),
    // Shadow map depth-only (2048x2048)
    createTexture2Pkt({ id: 30, width: 2048, height: 2048, format: formatCodeOf('depth32float') }),
    // G-buffer MRTs (1920x1080)
    createTexture2Pkt({ id: 31, width: 1920, height: 1080, format: formatCodeOf('rgba8unorm') }),
    createTexture2Pkt({ id: 32, width: 1920, height: 1080, format: formatCodeOf('rgba16float') }),
    createTexture2Pkt({ id: 33, width: 1920, height: 1080, format: formatCodeOf('rg11b10ufloat') }),
    createTexture2Pkt({ id: 34, width: 1920, height: 1080, format: formatCodeOf('depth24plus-stencil8') }),
    // Post-process RT (1280x720) + soon-to-be-destroyed RT (640x360)
    createTexture2Pkt({ id: 35, width: 1280, height: 720, format: formatCodeOf('rgba16float') }),
    createTexture2Pkt({ id: 36, width: 640, height: 360, format: formatCodeOf('rgba8unorm') })
  );
  proc.executeCommandBuffer(setup);

  // Mark texture 36 destroyed right before frame execution so its pass becomes empty/skipped.
  const tex36 = proc.textures.get(36);
  assert.ok(tex36);

  const frame = concat(
    makePacket(OPCODES.BEGIN_FRAME),
    // Pass 0: Shadow map (depth-only 2048x2048)
    beginRenderPassPkt({
      colors: [],
      depthStencil: {
        textureId: 30,
        depthLoadOp: 2, // clear
        depthStoreOp: 1, // store
        depthClearValue: 1.0,
      },
    }),
    setPipelinePkt(100),
    setVertexBufferPkt(0, 1, 0),
    setIndexBufferPkt(2, INDEX_FORMAT.UINT16, 0),
    setViewportPkt(0, 0, 2048, 2048, 0, 1),
    setScissorPkt(0, 0, 2048, 2048),
    setBlendConstantPkt(0.25, 0.5, 0.75, 1.0),
    setStencilRefPkt(7),
    drawIndexedPkt(36),
    // Duplicate state in same pass -> elided
    setViewportPkt(0, 0, 2048, 2048, 0, 1),
    setScissorPkt(0, 0, 2048, 2048),
    setBlendConstantPkt(0.25, 0.5, 0.75, 1.0),
    setStencilRefPkt(7),
    drawIndexedPkt(36),
    endRenderPassPkt(),

    // Pass 1: G-buffer MRT with sparse slot 1 = null + depth24plus-stencil8
    beginRenderPassPkt({
      colors: [
        { textureId: 31, loadOp: 2, storeOp: 1, clearValue: [0.1, 0.2, 0.3, 1.0] },
        null,
        { textureId: 32, loadOp: 2, storeOp: 1, clearValue: [0, 0, 0, 0] },
        { textureId: 33, loadOp: 1, storeOp: 2 },
      ],
      depthStencil: {
        textureId: 34,
        depthLoadOp: 2,
        depthStoreOp: 1,
        depthClearValue: 0.0,
        stencilLoadOp: 2,
        stencilStoreOp: 1,
        stencilClearValue: 3,
      },
    }),
    // Exact same state values as Pass 0 (except viewport/scissor clamped to 1920x1080) -> MUST re-emit!
    setPipelinePkt(100),
    setVertexBufferPkt(0, 1, 0),
    setIndexBufferPkt(2, INDEX_FORMAT.UINT16, 0),
    setViewportPkt(0, 0, 2048, 2048, 0, 1), // oversized for 1920x1080 -> clamps to 1920x1080
    setScissorPkt(0, 0, 2048, 2048), // oversized -> clamps to 1920x1080
    setBlendConstantPkt(0.25, 0.5, 0.75, 1.0),
    setStencilRefPkt(7),
    drawIndexedPkt(120),
    endRenderPassPkt(),

    // Pass 2: Lighting compute pass
    setComputePipelinePkt(200),
    dispatchComputePkt(16, 9, 1),

    // Pass 3 (SKIPPED): texture 36 will be destroyed before flush -> empty pass must NOT corrupt Pass 4!
    beginRenderPassPkt({
      colors: [{ textureId: 36, loadOp: 2, storeOp: 1 }],
    }),
    // These state calls happen while no render pass is active (skipped) -> safely ignored!
    setViewportPkt(0, 0, 640, 360, 0, 1),
    setScissorPkt(0, 0, 640, 360),
    setBlendConstantPkt(0.9, 0.8, 0.7, 0.6),
    setStencilRefPkt(99),
    endRenderPassPkt(),

    // Pass 4: Post-process / UI pass targeting swapchain with explicit bgra8unorm-srgb format
    beginRenderPassPkt({
      colors: [
        {
          textureId: SWAPCHAIN_TEXTURE_ID,
          loadOp: 2,
          storeOp: 1,
          view: { format: 'bgra8unorm-srgb' },
          clearValue: [0, 0, 0, 1],
        },
      ],
    }),
    setPipelinePkt(100),
    setVertexBufferPkt(0, 1, 0),
    setIndexBufferPkt(2, INDEX_FORMAT.UINT16, 0),
    // Same blend/stencil as skipped pass & Pass 1 -> MUST emit fresh on Pass 4!
    setViewportPkt(0, 0, 3840, 2160, 0, 1), // clamps to 1280x720 swapchain
    setScissorPkt(0, 0, 3840, 2160), // clamps to 1280x720 swapchain
    setBlendConstantPkt(0.9, 0.8, 0.7, 0.6),
    setStencilRefPkt(99),
    drawPkt(6),
    endRenderPassPkt()
  );

  // Queue frame commands first, then destroy texture 36 before PRESENT so Pass 3 is skipped at flush time.
  proc.executeCommandBuffer(frame);
  tex36.destroy();
  proc.executeCommandBuffer(makePacket(OPCODES.PRESENT));

  // Expect 3 real render passes (Shadow, G-buffer MRT, Swapchain UI) + 1 compute pass.
  assert.equal(gpu.renderPasses.length, 3);
  assert.equal(gpu.computePasses.length, 1);
  assert.equal(gpu.computePasses[0].dispatchWorkgroups.length, 1);
  assert.equal(gpu.computePasses[0].ended, true);

  // Verify Pass 0 (Shadow depth-only)
  const p0 = gpu.renderPasses[0];
  assert.equal(p0.colorAttachments.length, 0);
  assert.ok(p0.depthStencilAttachment);
  assert.equal(p0.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(p0.depthStencilAttachment.depthStoreOp, 'store');
  assert.equal(p0.depthStencilAttachment.depthClearValue, 1.0);
  assert.equal(p0.depthStencilAttachment.stencilLoadOp, undefined);
  assert.equal(p0.setViewport.length, 1); // duplicate elided
  assert.deepEqual(p0.setViewport[0], { x: 0, y: 0, w: 2048, h: 2048, minD: 0, maxD: 1 });
  assert.equal(p0.setScissorRect.length, 1);
  assert.equal(p0.setBlendConstant.length, 1);
  assert.equal(p0.setStencilReference.length, 1);
  assert.equal(p0.ended, true);

  // Verify Pass 1 (4-slot MRT with sparse null at slot 1 + combined depth-stencil)
  const p1 = gpu.renderPasses[1];
  assert.equal(p1.colorAttachments.length, 4);
  assert.ok(p1.colorAttachments[0] && p1.colorAttachments[0].loadOp === 'clear' && p1.colorAttachments[0].storeOp === 'store');
  assert.equal(p1.colorAttachments[1], null, 'sparse MRT slot 1 must stay null');
  assert.ok(p1.colorAttachments[2] && p1.colorAttachments[2].loadOp === 'clear' && p1.colorAttachments[2].storeOp === 'store');
  assert.ok(p1.colorAttachments[3] && p1.colorAttachments[3].loadOp === 'load' && p1.colorAttachments[3].storeOp === 'discard');
  assert.equal(p1.colorAttachments[3].clearValue, undefined, 'loadOp:load must not emit clearValue');
  assert.equal(p1.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(p1.depthStencilAttachment.depthClearValue, 0.0);
  assert.equal(p1.depthStencilAttachment.stencilLoadOp, 'clear');
  assert.equal(p1.depthStencilAttachment.stencilClearValue, 3);
  // State reset at pass boundary: all state MUST re-emit on Pass 1, and viewport/scissor clamped to 1920x1080!
  assert.equal(p1.setPipeline.length, 1);
  assert.equal(p1.setVertexBuffer.length, 1);
  assert.equal(p1.setIndexBuffer.length, 1);
  assert.deepEqual(p1.setViewport, [{ x: 0, y: 0, w: 1920, h: 1080, minD: 0, maxD: 1 }]);
  assert.deepEqual(p1.setScissorRect, [{ x: 0, y: 0, w: 1920, h: 1080 }]);
  assert.deepEqual(p1.setBlendConstant, [{ r: 0.25, g: 0.5, b: 0.75, a: 1.0 }]);
  assert.deepEqual(p1.setStencilReference, [7]);
  assert.equal(p1.ended, true);

  // Verify Pass 2 (Swapchain UI after skipped Pass 3)
  const p2 = gpu.renderPasses[2];
  assert.equal(p2.colorAttachments.length, 1);
  assert.deepEqual(p2.setViewport, [{ x: 0, y: 0, w: 1280, h: 720, minD: 0, maxD: 1 }]);
  assert.deepEqual(p2.setScissorRect, [{ x: 0, y: 0, w: 1280, h: 720 }]);
  assert.equal(p2.setBlendConstant.length, 1);
  assert.deepEqual(p2.setStencilReference, [99]);
  assert.equal(p2.draw.length, 1);
  assert.equal(p2.ended, true);

  // Telemetry accounts for elisions on Pass 0 and clamps on Pass 1 + Pass 2
  const tel = handler.getTelemetry();
  assert.equal(tel.elidedViewportSets, 1);
  assert.equal(tel.elidedScissorSets, 1);
  assert.equal(tel.elidedBlendConstantSets, 1);
  assert.equal(tel.elidedStencilRefSets, 1);
  assert.equal(tel.clampedViewports, 2);
  assert.equal(tel.clampedScissors, 2);
});

// =============================================================================
// 2. Viewport & scissor bounds safety (v1 wgpu_pass_dispatch + v2 + codec)
// =============================================================================

test('v1 passSetViewport & passSetScissorRect clamp oversized, negative, NaN, and inverted-depth rects to active target bounds', () => {
  const gpu = createMockGpu({ canvasWidth: 1280, canvasHeight: 720 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  // Intentionally NO render_state_packets extension installed -> exercises v1 wgpu_pass_dispatch path!
  const stream = concat(
    makePacket(OPCODES.BEGIN_FRAME),
    createShaderPkt(1, SHADER_STAGE.VERTEX, SIMPLE_VS),
    createShaderPkt(2, SHADER_STAGE.FRAGMENT, SIMPLE_FS),
    createRenderPipelinePkt(10, 1, 2),
    setPipelinePkt(10),
    // Oversized 4K viewport + inverted depth [1.5, -0.5]
    setViewportPkt(0, 0, 3840, 2160, 1.5, -0.5),
    // Identical post-clamp viewport (different oversized input) -> elided!
    setViewportPkt(0, 0, 1280, 720, 0, 1),
    // Negative origin & f32 rounding edge near targetWidth
    setViewportPkt(-25, 700, 1500, 100, NaN, Infinity),
    // Oversized scissor with offset
    setScissorPkt(1000, 600, 500, 500),
    // Identical clamped scissor -> elided!
    setScissorPkt(1000, 600, 280, 120),
    // Out-of-bounds origin scissor
    setScissorPkt(2000, 900, 400, 400),
    drawPkt(3),
    makePacket(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(stream);

  assert.equal(gpu.renderPasses.length, 1);
  const p = gpu.renderPasses[0];
  assert.deepEqual(p.setViewport, [
    { x: 0, y: 0, w: 1280, h: 720, minD: 0, maxD: 1 },
    { x: 0, y: 700, w: 1280, h: 20, minD: 0, maxD: 1 },
  ]);
  assert.deepEqual(p.setScissorRect, [
    { x: 1000, y: 600, w: 280, h: 120 },
    { x: 1280, y: 720, w: 0, h: 0 },
  ]);
  const stats = proc.getStats();
  assert.equal(stats.redundantStateSkippedBreakdown.viewport, 1);
  assert.equal(stats.redundantStateSkippedBreakdown.scissor, 1);

  // Direct pure-helper checks (f32 sum boundary & NaN safety)
  const vpOut = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
  clampViewportValues(0.6, 0.6, 99.4, 99.4, 0.8, 0.2, { width: 100, height: 100 }, vpOut);
  assert.ok(Math.fround(vpOut.x) + Math.fround(vpOut.width) <= 100);
  assert.ok(Math.fround(vpOut.y) + Math.fround(vpOut.height) <= 100);
  assert.equal(vpOut.minDepth, 0.2);
  assert.equal(vpOut.maxDepth, 0.8);

  const scOut = { x: 0, y: 0, width: 0, height: 0 };
  clampScissorValues(NaN, -5, 0xffffffff, Infinity, { width: 640, height: 480 }, scOut);
  assert.deepEqual(scOut, { x: 0, y: 0, width: 640, height: 0 });
});

test('render_pass_packet_codec rejects NaN, negative, and out-of-bounds offsets cleanly across all hot decoders', () => {
  const buf = new ArrayBuffer(512);
  const dv = new DataView(buf);

  assert.equal(passCodec.decodeViewportPacket(dv, NaN), null);
  assert.equal(passCodec.decodeViewportPacket(dv, -4), null);
  assert.equal(passCodec.decodeViewportPacket(dv, 500), null);
  assert.equal(passCodec.decodeScissorPacket(dv, NaN), null);
  assert.equal(passCodec.decodeBlendConstantsPacket(dv, NaN), null);
  assert.equal(passCodec.decodeStencilRefPacket(dv, NaN), null);
  assert.equal(passCodec.decodePrimitiveTopologyPacket(dv, NaN), null);
  assert.equal(passCodec.decodeSetBindGroup2Packet(dv, NaN), null);
  assert.equal(passCodec.decodeTextureViewDesc(dv, NaN), null);
  assert.equal(passCodec.decodeBeginRenderPass(dv, NaN), null);
  assert.equal(passCodec.decodeCopyTexturePacket(dv, NaN), null);
  assert.equal(passCodec.decodeClearTexturePacket(dv, NaN), null);
});

// =============================================================================
// 3. Zero-alloc hot loops, scratch identity & dangling-ref hygiene
// =============================================================================

test('zero-alloc hot loops: scratch descriptor reuse releases views immediately, swapchain format resolvers cache by identity, and validators/decoders reuse out structs', () => {
  const gpu = createMockGpu({
    canvasWidth: 1280,
    canvasHeight: 720,
    noRetainPassDescriptor: true,
  });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc, {
    reuseRenderPassDescriptorScratch: true,
  });

  // Setup textures & pipeline
  proc.executeCommandBuffer(
    concat(
      createShaderPkt(1, SHADER_STAGE.VERTEX, SIMPLE_VS),
      createShaderPkt(2, SHADER_STAGE.FRAGMENT, SIMPLE_FS),
      createRenderPipelinePkt(10, 1, 2),
      createTexture2Pkt({ id: 50, width: 1280, height: 720, format: formatCodeOf('rgba8unorm') }),
      createTexture2Pkt({ id: 51, width: 1280, height: 720, format: formatCodeOf('depth24plus-stencil8') })
    )
  );

  // Swapchain format resolver caching: identical closure returned on repeated calls (zero closure allocs)
  const r1 = handler._attachmentView(SWAPCHAIN_TEXTURE_ID, { format: 'bgra8unorm-srgb' });
  const r2 = handler._attachmentView(SWAPCHAIN_TEXTURE_ID, { format: 'bgra8unorm-srgb' });
  assert.equal(typeof r1, 'function');
  assert.equal(r1, r2, 'swapchain format resolver must be cached with === identity');

  // Build a multi-pass frame with repeated clamped viewports/scissors and MRT + swapchain passes
  const chunks = [makePacket(OPCODES.BEGIN_FRAME)];
  for (let p = 0; p < 8; p += 1) {
    chunks.push(
      beginRenderPassPkt({
        colors: [{ textureId: 50, loadOp: 2, storeOp: 1 }],
        depthStencil: {
          textureId: 51,
          depthLoadOp: 2,
          depthStoreOp: 1,
          depthClearValue: 1.0,
          stencilLoadOp: 1,
          stencilStoreOp: 1,
        },
      }),
      setPipelinePkt(10)
    );
    for (let s = 0; s < 25; s += 1) {
      // Alternate oversized viewports/scissors to stress clamped warning dedup fast path
      chunks.push(
        setViewportPkt(0, 0, 2560 + (s & 1), 1440, 0, 1),
        setScissorPkt(0, 0, 2560 + (s & 1), 1440),
        setBlendConstantPkt(s * 0.01, 0.5, 0.5, 1.0),
        setStencilRefPkt(s & 7),
        drawPkt(3)
      );
    }
    chunks.push(endRenderPassPkt());
  }
  chunks.push(
    beginRenderPassPkt({
      colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1, view: { format: 'bgra8unorm-srgb' } }],
    }),
    setPipelinePkt(10),
    drawPkt(3),
    endRenderPassPkt(),
    makePacket(OPCODES.PRESENT)
  );
  const heavyFrame = concat(...chunks);

  // Warmup + 20 steady-state frames
  for (let f = 0; f < 20; f += 1) {
    proc.executeCommandBuffer(heavyFrame);
  }

  // Scratch render-pass descriptor MUST release all GPUTextureView references after every pass
  assert.equal(handler._scratchRpColorAttachments.length, 0);
  for (let i = 0; i < handler._scratchRpColorSlots.length; i += 1) {
    assert.equal(handler._scratchRpColorSlots[i].view, null);
    assert.equal(handler._scratchRpColorSlots[i].clearValue, undefined);
  }
  assert.equal(handler._scratchRpDepthSlot.view, null);
  assert.equal(handler._scratchRpDescriptor.depthStencilAttachment, undefined);
  assert.equal(handler._scratchRpDescriptor.timestampWrites, undefined);
  assert.equal(handler._activePass, null);
  assert.equal(handler._activePassTargetSize, null);

  // Clamped viewport/scissor telemetry recorded accurately while deduplicating warnings to 1 per target size
  const tel = handler.getTelemetry();
  assert.equal(tel.clampedViewports, 20 * 8 * 25);
  assert.equal(tel.clampedScissors, 20 * 8 * 25);
  const vpWarnings = tel.warnings.filter((w) => w.includes('clamped viewport'));
  const scWarnings = tel.warnings.filter((w) => w.includes('clamped scissor'));
  assert.equal(vpWarnings.length, 1);
  assert.equal(scWarnings.length, 1);

  // Scratch-identity hot loop checks for validators, slice resolver, and packet decoders
  const scratch = passCodec.createRenderStateScratch();
  const indOut = { valid: false, reason: null, requiredBytes: 0, usage: null, bufferSize: null };
  const bgOut = { valid: false, reason: null, maxBindGroups: null, badOffsetIndex: -1 };
  const sliceOut = { view: null, startOffset: 0, endOffset: 0 };
  const liveIndBuf = { usage: BUFFER_USAGE_INDIRECT, size: 256, destroyed: false };
  const vpBytes = new Uint8Array(24);
  const vpView = new DataView(vpBytes.buffer);
  vpView.setFloat32(8, 1280, true);
  vpView.setFloat32(12, 720, true);
  vpView.setFloat32(20, 1.0, true);
  const scBytes = new Uint8Array(16);
  const scView = new DataView(scBytes.buffer);
  scView.setUint32(8, 1280, true);
  scView.setUint32(12, 720, true);
  const brpBytes = new Uint8Array(368);
  const brpView = new DataView(brpBytes.buffer);
  brpView.setUint32(0, 1, true);
  brpView.setUint32(8, 50, true);
  brpView.setUint8(12, 2);
  brpView.setUint8(13, 1);
  const dynOff = [0, 256];

  for (let i = 0; i < 5000; i += 1) {
    assert.equal(validateIndirectBufferCommand('drawIndexedIndirect', liveIndBuf, 0, null, indOut), indOut);
    assert.equal(indOut.valid, true);
    assert.equal(validateBindGroupSlotAndOffsets(3, dynOff, gpu.device, bgOut), bgOut);
    assert.equal(bgOut.valid, true);
    assert.equal(resolveCommandInputSlice(vpBytes, -1, null, sliceOut), sliceOut);
    assert.equal(passCodec.decodeViewportPacket(vpView, 0, scratch.viewport), scratch.viewport);
    assert.equal(passCodec.decodeScissorPacket(scView, 0, scratch.scissor), scratch.scissor);
    assert.equal(passCodec.decodeBeginRenderPass(brpView, 0, scratch.beginRenderPass), scratch.beginRenderPass);
  }

  // executeCommandBatches pools slices and releases .view references after completion
  const batchRes = proc.executeCommandBatches([makePacket(OPCODES.NOP), makePacket(OPCODES.NOP)]);
  assert.equal(batchRes.presents, 0);
  for (let i = 0; i < proc._passDispatch._batchSlicePool.length; i += 1) {
    assert.equal(proc._passDispatch._batchSlicePool[i].view, null);
  }
});

// =============================================================================
// 4. Pass-error & device-lost hygiene (zero dangling GPU refs, clean recovery)
// =============================================================================

test('pass-boundary errors (throwing/null beginRenderPass, throwing end/finish) never leak dangling encoder/pass/view refs', () => {
  // Case A: beginRenderPass throws on Pass 0, succeeds on Pass 1
  const gpuA = createMockGpu({
    noRetainPassDescriptor: true,
    throwOnBeginRenderPassIdx: 0,
  });
  const procA = new WgpuCommandProcessor(gpuA.device, gpuA.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  const handlerA = installRenderStatePackets(procA, { reuseRenderPassDescriptorScratch: true });
  procA.executeCommandBuffer(
    concat(
      createShaderPkt(1, SHADER_STAGE.VERTEX, SIMPLE_VS),
      createShaderPkt(2, SHADER_STAGE.FRAGMENT, SIMPLE_FS),
      createRenderPipelinePkt(10, 1, 2),
      createTexture2Pkt({ id: 40, width: 512, height: 512, format: formatCodeOf('rgba8unorm') }),
      makePacket(OPCODES.BEGIN_FRAME),
      // Pass 0 throws inside beginRenderPass
      beginRenderPassPkt({ colors: [{ textureId: 40, loadOp: 2, storeOp: 1 }] }),
      setViewportPkt(0, 0, 512, 512, 0, 1),
      endRenderPassPkt(),
      // Pass 1 succeeds cleanly without stale state from Pass 0
      beginRenderPassPkt({ colors: [{ textureId: 40, loadOp: 2, storeOp: 1 }] }),
      setPipelinePkt(10),
      setViewportPkt(0, 0, 512, 512, 0, 1),
      drawPkt(3),
      endRenderPassPkt(),
      makePacket(OPCODES.PRESENT)
    )
  );
  assert.equal(gpuA.renderPasses.length, 1);
  assert.equal(gpuA.renderPasses[0].setViewport.length, 1);
  assert.equal(handlerA._activePass, null);
  assert.equal(handlerA._scratchRpColorSlots[0].view, null);
  assert.equal(procA._presentState.activePass, null);
  assert.equal(procA._presentState.encoder, null);
  assert.equal(procA._presentState.swapchainView, null);
  assert.equal(procA._passControl.encoder, null);
  assert.equal(procA._passControl.swapchainView, null);

  // Case B: beginRenderPass returns null without throwing -> activePassKind must stay null
  const gpuB = createMockGpu({ returnNullOnBeginRenderPassIdx: 0 });
  const procB = new WgpuCommandProcessor(gpuB.device, gpuB.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  const handlerB = installRenderStatePackets(procB);
  procB.executeCommandBuffer(
    concat(
      createTexture2Pkt({ id: 41, width: 256, height: 256, format: formatCodeOf('rgba8unorm') }),
      makePacket(OPCODES.BEGIN_FRAME),
      beginRenderPassPkt({ colors: [{ textureId: 41, loadOp: 2, storeOp: 1 }] }),
      setViewportPkt(0, 0, 256, 256, 0, 1),
      endRenderPassPkt(),
      makePacket(OPCODES.PRESENT)
    )
  );
  assert.equal(handlerB._activePass, null);
  assert.equal(handlerB._activePassTargetSize, null);
  assert.equal(procB._presentState.activePass, null);
  assert.equal(procB._presentState.activePassKind, null);

  // Case C: encoder.finish() throws inside coalesced intermediate present -> finally clears all refs!
  const gpuC = createMockGpu({ throwOnEncoderFinish: true, throwOnPassEnd: true });
  const procC = new WgpuCommandProcessor(gpuC.device, gpuC.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  installRenderStatePackets(procC);
  procC.executeCommandBuffer(
    concat(
      createTexture2Pkt({ id: 42, width: 256, height: 256, format: formatCodeOf('rgba8unorm') }),
      makePacket(OPCODES.BEGIN_FRAME),
      beginRenderPassPkt({ colors: [{ textureId: 42, loadOp: 2, storeOp: 1 }] }),
      makePacket(OPCODES.PRESENT),
      makePacket(OPCODES.BEGIN_FRAME),
      makePacket(OPCODES.PRESENT)
    ),
    { coalescePresents: true }
  );
  assert.equal(procC._presentState.encoder, null);
  assert.equal(procC._presentState.activePass, null);
  assert.equal(procC._presentState.activePassKind, null);
  assert.equal(procC._presentState.swapchainView, null);
  assert.equal(procC._passControl.encoder, null);
  assert.equal(procC._passControl.swapchainView, null);
});

test('WgpuPassDispatch.onDeviceLost() and RenderStatePackets.onDeviceLost() clear all GPU state & allow clean recovery on a fresh device', () => {
  const gpu1 = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu1.device, gpu1.ctx, {
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Populate active state, textures, views, dummies, and simulate mid-pass state before device loss.
  proc.executeCommandBuffer(
    concat(
      createTexture2Pkt({ id: 70, width: 512, height: 512, format: formatCodeOf('rgba8unorm') }),
      makePacket(OPCODES.BEGIN_FRAME),
      beginRenderPassPkt({ colors: [{ textureId: 70, loadOp: 2, storeOp: 1 }] })
    )
  );
  // Simulate an open pass + bound state + pending encoder at the instant device loss fires.
  const fakePass = { end() {} };
  proc._presentState.encoder = gpu1.device.createCommandEncoder();
  proc._presentState.activePass = fakePass;
  proc._presentState.activePassKind = 'render';
  proc._presentState.swapchainView = gpu1.swapchainView;
  proc._passControl.encoder = proc._presentState.encoder;
  proc._passControl.swapchainView = gpu1.swapchainView;
  proc._pendingEncoder = gpu1.device.createCommandEncoder();
  proc._activePassState.pipeline = { kind: 'GPURenderPipeline' };
  proc._activePassState.bindGroups[0] = { kind: 'GPUBindGroup' };
  proc._activePassState.vertexBuffers[0].valid = true;
  proc._activePassState.vertexBuffers[0].buffer = { kind: 'GPUBuffer' };
  proc._activePassState.indexBuffer.valid = true;
  proc._activePassState.indexBuffer.buffer = { kind: 'GPUBuffer' };
  handler._activePass = fakePass;
  handler._activePassTargetSize = { width: 512, height: 512 };
  handler._passState.pass = fakePass;
  handler._passState.hasViewport = true;

  // Trigger onDeviceLost through WgpuPassDispatch (which propagates to processor.extension).
  proc._passDispatch.onDeviceLost(proc);

  // Verify zero dangling references on processor, passDispatch, and RenderStatePackets.
  assert.equal(proc._presentState.encoder, null);
  assert.equal(proc._presentState.activePass, null);
  assert.equal(proc._presentState.activePassKind, null);
  assert.equal(proc._presentState.swapchainView, null);
  assert.equal(proc._passControl.encoder, null);
  assert.equal(proc._passControl.swapchainView, null);
  assert.equal(proc._pendingEncoder, null);
  assert.equal(proc._cachedCmdBuffer, null);
  assert.equal(proc._cachedCmdView, null);
  assert.equal(proc._activePassState.pipeline, null);
  assert.equal(proc._activePassState.bindGroups[0], null);
  assert.equal(proc._activePassState.vertexBuffers[0].valid, false);
  assert.equal(proc._activePassState.vertexBuffers[0].buffer, null);
  assert.equal(proc._activePassState.indexBuffer.valid, false);
  assert.equal(proc._activePassState.indexBuffer.buffer, null);
  assert.equal(proc._passCommands.length, 0);

  assert.equal(handler._activePass, null);
  assert.equal(handler._activePassTargetSize, null);
  assert.equal(handler._passState.pass, null);
  assert.equal(handler._passState.hasViewport, false);
  assert.equal(handler.textureMeta.size, 0);
  assert.equal(handler.textureViews.size, 0);
  assert.equal(handler.bindGroupLayouts.size, 0);
  assert.equal(handler.pipelineLayouts.size, 0);
  assert.equal(handler.layoutsByContent.size, 0);
  assert.equal(handler.device, null);
  assert.equal(handler._destroyed, false, 'onDeviceLost must leave handler reusable after recovery');

  // Rebind to a fresh GPUDevice and confirm recovery executes passes cleanly!
  const gpu2 = createMockGpu({ canvasWidth: 1920, canvasHeight: 1080 });
  proc.device = gpu2.device;
  proc.ctx = gpu2.ctx;
  proc._deviceGeneration = (proc._deviceGeneration || 0) + 1;

  proc.executeCommandBuffer(
    concat(
      createTexture2Pkt({ id: 70, width: 1024, height: 1024, format: formatCodeOf('rgba8unorm') }),
      makePacket(OPCODES.BEGIN_FRAME),
      beginRenderPassPkt({ colors: [{ textureId: 70, loadOp: 2, storeOp: 1 }] }),
      setViewportPkt(0, 0, 2048, 2048, 0, 1),
      endRenderPassPkt(),
      makePacket(OPCODES.PRESENT)
    )
  );
  assert.equal(handler.device, gpu2.device);
  assert.equal(gpu2.renderPasses.length, 1);
  assert.deepEqual(gpu2.renderPasses[0].setViewport, [{ x: 0, y: 0, w: 1024, h: 1024, minD: 0, maxD: 1 }]);
});

// =============================================================================
// 5. Dual classic Web Worker (importScripts + globalThis.PlayGta6*) + Node CJS
// =============================================================================

test('wgpu_pass_dispatch.js, render_pass_packet_codec.js, and render_state_packets.js export cleanly in classic Web Worker (importScripts + double load) and Node CommonJS', () => {
  const loadedScripts = [];
  const sandbox = {
    console,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    Symbol,
    Promise,
    Error,
    TypeError,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigInt,
    TextDecoder,
    TextEncoder,
    performance,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      loadedScripts.push(path.basename(fullPath));
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  const ctx = vm.createContext(sandbox);

  // Load all three target modules + sibling dependencies twice (classic worker reload hygiene).
  sandbox.importScripts(
    './wgpu_enum_tables.js',
    './render_pass_packet_codec.js',
    './pipeline_packet_codec.js',
    './bind_group_packet_codec.js',
    './bind_group_v2_fastpath.js',
    './attachment_proxy_planner.js',
    './render_state_packets.js',
    './bind_group_layout_guards.js',
    './wgpu_pass_dispatch.js'
  );
  sandbox.importScripts(
    './render_pass_packet_codec.js',
    './render_state_packets.js',
    './wgpu_pass_dispatch.js'
  );

  // Verify classic Web Worker globals
  assert.ok(sandbox.PlayGta6RenderPassPacketCodec);
  assert.ok(sandbox.PlayGta6RenderState);
  assert.ok(sandbox.PlayGta6WgpuPassDispatch);

  // Verify key API parity between classic Web Worker global and Node CommonJS exports
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch.prototype.reset, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch.prototype.onDeviceLost, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.clampViewportValues, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.clampScissorValues, 'function');
  assert.equal(typeof sandbox.PlayGta6RenderState.RenderStatePackets.prototype.onDeviceLost, 'function');
  assert.equal(typeof sandbox.PlayGta6RenderPassPacketCodec.decodeBeginRenderPass, 'function');
  assert.equal(typeof sandbox.PlayGta6RenderPassPacketCodec.sanitizeRenderPassAttachments, 'function');

  // Verify Node CommonJS exports match
  assert.equal(typeof WgpuPassDispatch.prototype.reset, 'function');
  assert.equal(typeof WgpuPassDispatch.prototype.onDeviceLost, 'function');
  assert.equal(typeof createWgpuPassDispatch, 'function');
  assert.equal(typeof RenderStatePackets.prototype.onDeviceLost, 'function');
  assert.equal(typeof passCodec.decodeBeginRenderPass, 'function');
  assert.equal(typeof passCodec.clampViewportToTarget, 'function');
  assert.equal(typeof passCodec.clampScissorToTarget, 'function');

  // Smoke-test execution inside the classic Web Worker sandbox
  const workerDispatch = sandbox.PlayGta6WgpuPassDispatch.createWgpuPassDispatch();
  const vpOut = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
  sandbox.PlayGta6WgpuPassDispatch.clampViewportValues(0, 0, 4096, 2160, 0, 1, { width: 1280, height: 720 }, vpOut);
  assert.deepEqual(vpOut, { x: 0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 });
  workerDispatch.onDeviceLost(null);
  assert.ok(loadedScripts.includes('wgpu_pass_dispatch.js'));
  assert.ok(loadedScripts.includes('render_pass_packet_codec.js'));
  assert.ok(loadedScripts.includes('render_state_packets.js'));
});
