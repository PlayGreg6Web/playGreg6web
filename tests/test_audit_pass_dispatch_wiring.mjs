import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  V2_OPCODES,
  SWAPCHAIN_TEXTURE_ID,
} = require('../web/workers/render_state_packets.js');
const {
  PassAliasResolver,
  hasRenderAttachmentTextureConflict,
} = require('../web/workers/wgpu_pass_alias_resolver.js');
const {
  passFormatsEqual,
  canResolverHandleAliasOnEncoder,
  BUFFER_USAGE_INDEX,
  BUFFER_USAGE_VERTEX,
} = require('../web/workers/wgpu_pass_dispatch.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');

const GPU_BUFFER_USAGE = {
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
};

const GPU_TEXTURE_USAGE = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx >= 0, `unknown texture format ${name}`);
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

function packet(opcode, payloadBytes = 0, writeFn = null) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint32(4, payloadBytes, true);
  if (writeFn) writeFn(view, 8);
  return new Uint8Array(buf);
}

function u32Packet(opcode, values) {
  return packet(opcode, values.length * 4, (v, off) => {
    for (let i = 0; i < values.length; i += 1) {
      v.setUint32(off + i * 4, values[i] >>> 0, true);
    }
  });
}

function createBufferPacket(id, usage, size) {
  return packet(OPCODES.CREATE_BUFFER, 16, (v, off) => {
    v.setUint32(off, id, true);
    v.setUint32(off + 4, usage >>> 0, true);
    v.setBigUint64(off + 8, BigInt(size), true);
  });
}

function createTexture2Packet({
  id,
  width,
  height,
  depth = 1,
  mipLevels = 1,
  sampleCount = 1,
  format = 'rgba8unorm',
  dimension = 1,
  usage = GPU_TEXTURE_USAGE.RENDER_ATTACHMENT |
    GPU_TEXTURE_USAGE.TEXTURE_BINDING |
    GPU_TEXTURE_USAGE.COPY_SRC |
    GPU_TEXTURE_USAGE.COPY_DST,
}) {
  return packet(V2_OPCODES.CREATE_TEXTURE2, 40, (v, off) => {
    v.setUint32(off + 0, id, true);
    v.setUint32(off + 4, width, true);
    v.setUint32(off + 8, height, true);
    v.setUint32(off + 12, depth, true);
    v.setUint32(off + 16, mipLevels, true);
    v.setUint32(off + 20, sampleCount, true);
    v.setUint32(off + 24, usage >>> 0, true);
    v.setUint8(off + 28, dimension);
    v.setUint8(off + 29, typeof format === 'number' ? format : formatCodeOf(format));
  });
}

function createShaderPacket(id, stage, wgsl) {
  const bytes = new TextEncoder().encode(wgsl);
  const padded = (bytes.length + 3) & ~3;
  return packet(OPCODES.CREATE_SHADER_MODULE, 16 + padded, (v, off) => {
    v.setUint32(off, id, true);
    v.setUint32(off + 4, stage, true);
    v.setUint32(off + 8, bytes.length, true);
    v.setUint32(off + 12, 0, true);
    new Uint8Array(v.buffer, off + 16, bytes.length).set(bytes);
  });
}

function createBindGroupLayoutPacket(id, entries) {
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (v, off) => {
    v.setUint32(off + 0, id, true);
    v.setUint32(off + 4, entries.length, true);
    v.setUint32(off + 8, 0, true);
    v.setUint32(off + 12, 0, true);
    v.setBigUint64(off + 16, 0n, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const b = off + 24 + i * 24;
      v.setUint32(b + 0, e.binding, true);
      v.setUint32(b + 4, e.visibility ?? 7, true);
      v.setUint8(b + 8, e.type ?? 0);
      v.setUint8(b + 9, e.subtype ?? 0);
      v.setUint8(b + 10, e.dimension ?? 0);
      v.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
      v.setUint32(b + 12, e.storageFormat ?? 0, true);
      v.setBigUint64(b + 16, BigInt(e.minBindingSize ?? 0), true);
    }
  });
}

function createPipelineLayoutPacket(id, bglIds) {
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + bglIds.length * 4, (v, off) => {
    v.setUint32(off + 0, id, true);
    v.setUint32(off + 4, bglIds.length, true);
    v.setUint32(off + 8, 0, true);
    v.setUint32(off + 12, 0, true);
    v.setBigUint64(off + 16, 0n, true);
    for (let i = 0; i < bglIds.length; i += 1) {
      v.setUint32(off + 24 + i * 4, bglIds[i], true);
    }
  });
}

function writeViewDesc(v, off, vd = {}) {
  const fmtCode =
    typeof vd.format === 'number'
      ? vd.format
      : typeof vd.format === 'string'
        ? formatCodeOf(vd.format)
        : 0;
  v.setUint8(off + 0, fmtCode);
  v.setUint8(off + 1, vd.dimension ?? 0);
  v.setUint8(off + 2, vd.aspect ?? 0);
  v.setUint16(off + 4, vd.baseMipLevel ?? 0, true);
  v.setUint16(off + 6, vd.mipLevelCount ?? 0, true);
  v.setUint16(off + 8, vd.baseArrayLayer ?? 0, true);
  v.setUint16(off + 10, vd.arrayLayerCount ?? 0, true);
}

function createBindGroup2Packet(id, layoutId, entries) {
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (v, off) => {
    v.setUint32(off + 0, id, true);
    v.setUint32(off + 4, layoutId, true);
    v.setUint32(off + 8, entries.length, true);
    v.setUint32(off + 12, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const b = off + 16 + i * 48;
      v.setUint32(b + 0, e.binding, true);
      v.setUint32(b + 4, e.type ?? 0, true);
      v.setUint32(b + 8, e.id ?? 0, true);
      v.setUint32(b + 12, 0, true);
      v.setBigUint64(b + 16, BigInt(e.offset ?? 0), true);
      v.setBigUint64(b + 24, BigInt(e.size ?? 0), true);
      if (e.view) {
        writeViewDesc(v, b + 32, e.view);
      }
    }
  });
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynamicOffsets = []) {
  return packet(V2_OPCODES.SET_BIND_GROUP2, 16 + dynamicOffsets.length * 4, (v, off) => {
    v.setUint32(off + 0, groupIndex, true);
    v.setUint32(off + 4, bindGroupId, true);
    v.setUint32(off + 8, dynamicOffsets.length, true);
    v.setUint32(off + 12, 0, true);
    for (let i = 0; i < dynamicOffsets.length; i += 1) {
      v.setUint32(off + 16 + i * 4, dynamicOffsets[i] >>> 0, true);
    }
  });
}

function createRenderPipeline2Packet({
  id,
  vsId,
  fsId = 0,
  layoutId = 0,
  topology = 3, // triangle-list
  stripIndexFormat = 0,
  targets = [{ format: 'rgba8unorm', writeMask: 0xf }],
  depthFormat = 0,
  depthWriteEnabled = false,
  depthCompare = 2, // less
  stencilFrontPassOp = 0, // 0=keep, 2=replace
  stencilWriteMask = 0xff,
  sampleCount = 1,
}) {
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, 16 + 376, (v, off) => {
    v.setUint32(off + 0, id, true);
    v.setUint32(off + 4, vsId, true);
    v.setUint32(off + 8, fsId, true);
    v.setUint32(off + 12, layoutId, true);
    const k = off + 16;
    v.setUint32(k + 20, targets.length, true);
    for (let i = 0; i < targets.length; i += 1) {
      const t = targets[i];
      const tb = k + 24 + i * 12;
      const fmtCode =
        typeof t.format === 'number' ? t.format : formatCodeOf(t.format || 'rgba8unorm');
      v.setUint8(tb + 0, fmtCode);
      v.setUint8(tb + 1, 0);
      v.setUint8(tb + 2, t.writeMask ?? 0xf);
    }
    const dfCode =
      typeof depthFormat === 'number'
        ? depthFormat
        : depthFormat
          ? formatCodeOf(depthFormat)
          : 0;
    v.setUint8(k + 120, dfCode);
    v.setUint8(k + 121, depthWriteEnabled ? 1 : 0);
    v.setUint8(k + 122, depthCompare);
    // stencilFront at k + 124 (compare, failOp, depthFailOp, passOp)
    v.setUint8(k + 124, 8); // always
    v.setUint8(k + 125, 0); // keep
    v.setUint8(k + 126, 0); // keep
    v.setUint8(k + 127, stencilFrontPassOp);
    // stencilBack at k + 128
    v.setUint8(k + 128, 8);
    v.setUint8(k + 129, 0);
    v.setUint8(k + 130, 0);
    v.setUint8(k + 131, 0);
    v.setUint32(k + 132, 0xff, true); // stencilReadMask
    v.setUint32(k + 136, stencilWriteMask, true);
    v.setUint8(k + 152, topology);
    v.setUint8(k + 153, stripIndexFormat);
    v.setUint32(k + 160, sampleCount, true);
    v.setUint32(k + 164, 0xffffffff, true);
  });
}

function beginRenderPassPacket({ colors = [], depthStencil = null }) {
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, 368, (v, off) => {
    v.setUint32(off + 0, colors.length, true);
    for (let i = 0; i < colors.length; i += 1) {
      const c = colors[i];
      const b = off + 8 + i * 40;
      v.setUint32(b + 0, c.textureId >>> 0, true);
      v.setUint8(b + 4, c.loadOp ?? 2); // 1=load, 2=clear
      v.setUint8(b + 5, c.storeOp ?? 1); // 1=store, 2=discard
      if (c.view) writeViewDesc(v, b + 8, c.view);
      v.setFloat32(b + 24, 0, true);
      v.setFloat32(b + 28, 0, true);
      v.setFloat32(b + 32, 0, true);
      v.setFloat32(b + 36, 1, true);
    }
    if (depthStencil) {
      const d = off + 328;
      v.setUint32(d + 0, depthStencil.textureId >>> 0, true);
      v.setUint8(d + 4, depthStencil.depthLoadOp ?? (depthStencil.depthReadOnly ? 0 : 2));
      v.setUint8(d + 5, depthStencil.depthStoreOp ?? (depthStencil.depthReadOnly ? 0 : 1));
      v.setUint8(d + 6, depthStencil.stencilLoadOp ?? 0);
      v.setUint8(d + 7, depthStencil.stencilStoreOp ?? 0);
      if (depthStencil.view) writeViewDesc(v, d + 8, depthStencil.view);
      v.setFloat32(d + 24, depthStencil.depthClearValue ?? 1.0, true);
      v.setUint32(d + 28, depthStencil.stencilClearValue ?? 0, true);
      v.setUint8(d + 32, depthStencil.depthReadOnly ? 1 : 0);
      v.setUint8(d + 33, depthStencil.stencilReadOnly ? 1 : 0);
    }
  });
}

function setViewportPacket(x, y, width, height, minDepth = 0, maxDepth = 1) {
  return packet(V2_OPCODES.SET_VIEWPORT, 24, (v, off) => {
    v.setFloat32(off + 0, x, true);
    v.setFloat32(off + 4, y, true);
    v.setFloat32(off + 8, width, true);
    v.setFloat32(off + 12, height, true);
    v.setFloat32(off + 16, minDepth, true);
    v.setFloat32(off + 20, maxDepth, true);
  });
}

function setScissorRectPacket(x, y, width, height) {
  return packet(V2_OPCODES.SET_SCISSOR_RECT, 16, (v, off) => {
    v.setUint32(off + 0, x, true);
    v.setUint32(off + 4, y, true);
    v.setUint32(off + 8, width, true);
    v.setUint32(off + 12, height, true);
  });
}

function createMockGpu({
  swapchainWidth = 1920,
  swapchainHeight = 1080,
  minUniformBufferOffsetAlignment = 256,
  minStorageBufferOffsetAlignment = 256,
  maxVertexBuffers = 8,
  strictValidation = false,
} = {}) {
  let nextId = 1;
  const renderPasses = [];
  const computePasses = [];
  const copyTextureCalls = [];
  const copyBufferCalls = [];
  const createdRenderPipelines = [];
  const createdBindGroups = [];
  const validationErrors = [];

  const swapchainTexture = {
    kind: 'GPUTexture',
    id: nextId++,
    width: swapchainWidth,
    height: swapchainHeight,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'bgra8unorm',
    usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT | GPU_TEXTURE_USAGE.COPY_SRC,
    destroyed: false,
    createView(desc = {}) {
      return {
        kind: 'GPUTextureView',
        id: nextId++,
        texture: swapchainTexture,
        format: desc.format || swapchainTexture.format,
        viewDesc: { ...desc },
      };
    },
  };

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxVertexBuffers,
      minUniformBufferOffsetAlignment,
      minStorageBufferOffsetAlignment,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    ...(strictValidation
      ? {
          pushErrorScope() {},
          popErrorScope() {
            return Promise.resolve(null);
          },
        }
      : {}),
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        desc: { ...desc },
        destroyed: false,
        destroy() {
          buf.destroyed = true;
        },
      };
      return buf;
    },
    createTexture(desc) {
      const size = desc.size || {};
      const tex = {
        kind: 'GPUTexture',
        id: nextId++,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format || 'rgba8unorm',
        usage: desc.usage || 0,
        desc: { ...desc, size: { ...size } },
        destroyed: false,
        createView(vd = {}) {
          return {
            kind: 'GPUTextureView',
            id: nextId++,
            texture: tex,
            format: vd.format || tex.format,
            viewDesc: { ...vd },
          };
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', id: nextId++, desc: { ...desc } };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', id: nextId++, code: desc.code || '' };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        id: nextId++,
        entries: desc.entries ? desc.entries.slice() : [],
      };
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        id: nextId++,
        bindGroupLayouts: desc.bindGroupLayouts ? desc.bindGroupLayouts.slice() : [],
      };
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        id: nextId++,
        layout: desc.layout,
        entries: desc.entries ? desc.entries.map((e) => ({ ...e })) : [],
        desc: { layout: desc.layout, entries: desc.entries ? desc.entries.map((e) => ({ ...e })) : [] },
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createRenderPipeline(desc) {
      const pipe = {
        kind: 'GPURenderPipeline',
        id: nextId++,
        desc,
        getBindGroupLayout(group) {
          if (desc.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)) {
            return desc.layout.bindGroupLayouts[group];
          }
          return { kind: 'GPUBindGroupLayout', autoFor: pipe.id, group };
        },
      };
      createdRenderPipelines.push(pipe);
      return pipe;
    },
    createComputePipeline(desc) {
      const pipe = {
        kind: 'GPUComputePipeline',
        id: nextId++,
        desc,
        getBindGroupLayout(group) {
          if (desc.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)) {
            return desc.layout.bindGroupLayouts[group];
          }
          return { kind: 'GPUBindGroupLayout', autoFor: pipe.id, group };
        },
      };
      return pipe;
    },
    createCommandEncoder() {
      return {
        copyTextureToTexture(src, dst, copySize) {
          copyTextureCalls.push({ src, dst, copySize });
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copyBufferCalls.push({ src, srcOff, dst, dstOff, size });
        },
        beginRenderPass(desc) {
          const rec = {
            id: nextId++,
            desc,
            pipelines: [],
            bindGroups: [],
            vertexBuffers: [],
            indexBuffers: [],
            viewports: [],
            scissors: [],
            draws: [],
            ended: false,
            setPipeline(p) {
              rec.pipelines.push(p);
            },
            setBindGroup(slot, bg, dyn) {
              rec.bindGroups.push({
                slot,
                bg,
                dyn: dyn ? Array.from(dyn) : null,
              });
            },
            setVertexBuffer(slot, buf, off, size) {
              rec.vertexBuffers.push({ slot, buf, off, size });
            },
            setIndexBuffer(buf, fmt, off, size) {
              rec.indexBuffers.push({ buf, fmt, off, size });
            },
            setViewport(x, y, w, h, minD, maxD) {
              rec.viewports.push({ x, y, w, h, minD, maxD });
            },
            setScissorRect(x, y, w, h) {
              rec.scissors.push({ x, y, w, h });
            },
            setBlendConstant() {},
            setStencilReference() {},
            draw(vc, ic, fv, fi) {
              rec.draws.push({ kind: 'draw', vc, ic, fv, fi, pipeline: rec.pipelines.at(-1) || null });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              rec.draws.push({ kind: 'drawIndexed', ic, inst, fi, bv, finst, pipeline: rec.pipelines.at(-1) || null });
            },
            end() {
              rec.ended = true;
            },
          };
          renderPasses.push(rec);
          return rec;
        },
        beginComputePass() {
          const rec = {
            id: nextId++,
            pipelines: [],
            bindGroups: [],
            dispatches: [],
            ended: false,
            setPipeline(p) {
              rec.pipelines.push(p);
            },
            setBindGroup(slot, bg, dyn) {
              rec.bindGroups.push({
                slot,
                bg,
                dyn: dyn ? Array.from(dyn) : null,
              });
            },
            dispatchWorkgroups(x, y, z) {
              rec.dispatches.push({ x, y, z });
            },
            end() {
              rec.ended = true;
            },
          };
          computePasses.push(rec);
          return rec;
        },
        finish() {
          return { kind: 'GPUCommandBuffer', id: nextId++ };
        },
      };
    },
  };

  const ctx = {
    canvas: { width: swapchainWidth, height: swapchainHeight },
    configure() {},
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  return {
    device,
    ctx,
    swapchainTexture,
    renderPasses,
    computePasses,
    copyTextureCalls,
    copyBufferCalls,
    createdRenderPipelines,
    createdBindGroups,
    validationErrors,
  };
}

// ============================================================================
// Hook 1: Render-pass attachment vs bind-group texture aliasing (#2914 wiring)
// ============================================================================

test('Hook 1a: color render-attachment vs sampled TextureBinding triggers alias split, scratch copy, and cleans up attachments', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  proc._passAliasResolver = new PassAliasResolver(gpu.device);

  const vsWgsl = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = `
    @group(0) @binding(0) var t0: texture_2d<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return textureLoad(t0, vec2<i32>(0, 0), 0); }
  `;

  const stream = concat(
    createTexture2Packet({ id: 10, width: 128, height: 128, format: 'rgba8unorm' }),
    createShaderPacket(20, 0, vsWgsl),
    createShaderPacket(21, 1, fsWgsl),
    createBindGroupLayoutPacket(30, [{ binding: 0, visibility: 2, type: 2, subtype: 0 }]),
    createPipelineLayoutPacket(31, [30]),
    createBindGroup2Packet(40, 30, [{ binding: 0, type: 1, id: 10 }]),
    createRenderPipeline2Packet({
      id: 50,
      vsId: 20,
      fsId: 21,
      layoutId: 31,
      targets: [{ format: 'rgba8unorm' }],
    }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [50]),
    setBindGroup2Packet(0, 40),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  const res = proc.executeCommandBuffer(stream);
  assert.equal(res.presents, 1);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(proc._skippedDrawCount, 0);

  // Even though detectPotentialPassAliasMask(descs) === 0 (no storage texture in bind groups),
  // hasRenderAttachmentTextureConflict MUST trigger a pass split + copyTextureToTexture to scratch!
  assert.equal(gpu.copyTextureCalls.length, 1, 'must copy aliased color attachment to scratch texture');
  assert.strictEqual(gpu.copyTextureCalls[0].src.texture, proc.textures.get(10));
  assert.notStrictEqual(gpu.copyTextureCalls[0].dst.texture, proc.textures.get(10));
  assert.equal(gpu.renderPasses.length, 2, 'must split render pass before aliased draw');
  assert.equal(gpu.renderPasses[1].draws.length, 1, 'draw must execute on reopened pass');
  const reopenedBg = gpu.renderPasses[1].bindGroups.at(-1).bg;
  assert.notStrictEqual(reopenedBg, proc.bindGroups.get(40), 'reopened pass must bind scratch-remapped bind group');
  assert.equal(proc._presentState.activeRenderPassAttachments.length, 0, 'attachments must be cleared after pass end');
  assert.ok(proc._passDispatch.getGuardStats().passAliasResolutions >= 1);

  handler.destroy();
  proc.destroy();
});

test('Hook 1b: writable depth attachment vs sampled depth-only binding triggers scratch copy, while depthReadOnly:true does NOT split', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  proc._passAliasResolver = new PassAliasResolver(gpu.device);

  const vsWgsl = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = `
    @group(0) @binding(0) var d0: texture_depth_2d;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(textureLoad(d0, vec2<i32>(0, 0), 0), 0.0, 0.0, 1.0); }
  `;

  const setup = concat(
    createTexture2Packet({ id: 100, width: 64, height: 64, format: 'rgba8unorm' }),
    createTexture2Packet({ id: 101, width: 64, height: 64, format: 'depth32float' }),
    createShaderPacket(110, 0, vsWgsl),
    createShaderPacket(111, 1, fsWgsl),
    // type=2 texture, subtype=2 depth
    createBindGroupLayoutPacket(120, [{ binding: 0, visibility: 2, type: 2, subtype: 2 }]),
    createPipelineLayoutPacket(121, [120]),
    // aspect=1 depth-only (0=all, 1=depth-only, 2=stencil-only)
    createBindGroup2Packet(130, 120, [{ binding: 0, type: 1, id: 101, view: { aspect: 1 } }]),
    createRenderPipeline2Packet({
      id: 140,
      vsId: 110,
      fsId: 111,
      layoutId: 121,
      targets: [{ format: 'rgba8unorm' }],
      depthFormat: 'depth32float',
      depthWriteEnabled: false,
    })
  );

  // Pass 1: writable depth attachment + sampled depth-only binding -> MUST copy & split
  const frameWritable = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({
      colors: [{ textureId: 100, loadOp: 2, storeOp: 1 }],
      depthStencil: { textureId: 101, depthReadOnly: false, depthLoadOp: 2, depthStoreOp: 1 },
    }),
    u32Packet(OPCODES.SET_PIPELINE, [140]),
    setBindGroup2Packet(0, 130),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(concat(setup, frameWritable));
  assert.equal(gpu.copyTextureCalls.length, 1, 'writable depth attachment must trigger scratch depth copy');
  assert.strictEqual(gpu.copyTextureCalls[0].src.texture, proc.textures.get(101));
  assert.equal(gpu.renderPasses.length, 2, 'writable depth conflict must split render pass');

  // Pass 2: depthReadOnly: true + sampled depth-only binding -> MUST NOT copy or split!
  const copiesBefore = gpu.copyTextureCalls.length;
  const passesBefore = gpu.renderPasses.length;
  const frameReadOnly = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({
      colors: [{ textureId: 100, loadOp: 2, storeOp: 1 }],
      depthStencil: { textureId: 101, depthReadOnly: true, depthLoadOp: 0, depthStoreOp: 0 },
    }),
    u32Packet(OPCODES.SET_PIPELINE, [140]),
    setBindGroup2Packet(0, 130),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(frameReadOnly);
  assert.equal(gpu.copyTextureCalls.length, copiesBefore, 'depthReadOnly:true must NOT trigger scratch copy');
  assert.equal(gpu.renderPasses.length, passesBefore + 1, 'depthReadOnly:true must NOT split render pass');

  handler.destroy();
  proc.destroy();
});

test('Hook 1c: ensurePresentRenderPass tracks swapchain attachment, resets cleanly, and canResolverHandleAliasOnEncoder honors hasRenderAttachmentConflict', () => {
  const gpu = createMockGpu({ swapchainWidth: 640, swapchainHeight: 360 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const resolver = new PassAliasResolver(gpu.device);

  assert.equal(
    canResolverHandleAliasOnEncoder(resolver, { copyTextureToTexture() {} }, 0, true),
    true,
    'hasRenderAttachmentConflict=true must allow texture alias resolution when copyTextureToTexture exists'
  );
  assert.equal(
    canResolverHandleAliasOnEncoder(resolver, { copyBufferToBuffer() {} }, 0, true),
    false,
    'hasRenderAttachmentConflict=true must reject encoders lacking copyTextureToTexture'
  );

  const ps = proc._presentState;
  ps.encoder = gpu.device.createCommandEncoder();
  ps.swapchainTexture = gpu.swapchainTexture;
  ps.swapchainView = gpu.swapchainTexture.createView();

  const pass = proc._ensurePresentRenderPass();
  assert.ok(pass);
  assert.equal(ps.activeRenderPassAttachments.length, 1);
  assert.strictEqual(ps.activeRenderPassAttachments[0].texture, gpu.swapchainTexture);
  assert.equal(ps.activeRenderPassAttachments[0].textureId, SWAPCHAIN_TEXTURE_ID);
  assert.equal(ps.activeRenderPassAttachments[0].isColor, true);
  assert.equal(ps.activeRenderPassAttachments[0].writableDepth, false);
  assert.equal(ps.activeRenderPassAttachments[0].writableStencil, false);
  assert.equal(ps.activePassFormats.depthReadOnly, false);
  assert.equal(ps.activePassFormats.stencilReadOnly, false);

  // Verify pool reuse (zero-alloc across passes)
  const slot0Ref = ps.activeRenderPassAttachments[0];
  proc._endPresentActivePass();
  assert.equal(ps.activeRenderPassAttachments.length, 0);
  assert.equal(slot0Ref.texture, null, 'cleared slot must drop GPU texture reference');

  proc._ensurePresentRenderPass();
  assert.strictEqual(ps.activeRenderPassAttachments[0], slot0Ref, 'must reuse pre-allocated attachment slot');
  proc._passDispatch.reset(proc);
  assert.equal(ps.activeRenderPassAttachments.length, 0);

  proc.destroy();
});

// ============================================================================
// Hook 2: depthReadOnly / stencilReadOnly pass-compatible pipeline forwarding
// ============================================================================

test('Hook 2: passFormatsEqual & _resolvePassCompatibleRenderPipeline forward depthReadOnly/stencilReadOnly and swap to read-only variant', () => {
  // Unit checks on passFormatsEqual
  const pipeWritesBoth = {
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    sampleCount: 1,
    depthWriteEnabled: true,
    writesStencil: true,
  };
  const pipeReadOnly = {
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    sampleCount: 1,
    depthWriteEnabled: false,
    writesStencil: false,
  };
  assert.equal(
    passFormatsEqual(pipeWritesBoth, {
      colorFormats: ['rgba8unorm'],
      depthFormat: 'depth24plus-stencil8',
      sampleCount: 1,
      depthReadOnly: false,
      stencilReadOnly: false,
    }),
    true
  );
  assert.equal(
    passFormatsEqual(pipeWritesBoth, {
      colorFormats: ['rgba8unorm'],
      depthFormat: 'depth24plus-stencil8',
      sampleCount: 1,
      depthReadOnly: true,
      stencilReadOnly: false,
    }),
    false,
    'depthReadOnly pass must reject depthWriteEnabled=true pipeline'
  );
  assert.equal(
    passFormatsEqual(pipeWritesBoth, {
      colorFormats: ['rgba8unorm'],
      depthFormat: 'depth24plus-stencil8',
      sampleCount: 1,
      depthReadOnly: false,
      stencilReadOnly: true,
    }),
    false,
    'stencilReadOnly pass must reject writesStencil=true pipeline'
  );
  assert.equal(
    passFormatsEqual(pipeReadOnly, {
      colorFormats: ['rgba8unorm'],
      depthFormat: 'depth24plus-stencil8',
      sampleCount: 1,
      depthReadOnly: true,
      stencilReadOnly: true,
    }),
    true
  );

  // End-to-end render pipeline with depthWriteEnabled=true + stencilFront.passOp='replace'
  // drawn inside a depthReadOnly + stencilReadOnly render pass.
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsWgsl = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }';

  const stream = concat(
    createTexture2Packet({ id: 200, width: 64, height: 64, format: 'rgba8unorm' }),
    createTexture2Packet({ id: 201, width: 64, height: 64, format: 'depth24plus-stencil8' }),
    createShaderPacket(210, 0, vsWgsl),
    createShaderPacket(211, 1, fsWgsl),
    createRenderPipeline2Packet({
      id: 220,
      vsId: 210,
      fsId: 211,
      targets: [{ format: 'rgba8unorm' }],
      depthFormat: 'depth24plus-stencil8',
      depthWriteEnabled: true,
      stencilFrontPassOp: 2, // replace
      stencilWriteMask: 0xff,
    }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({
      colors: [{ textureId: 200, loadOp: 2, storeOp: 1 }],
      depthStencil: {
        textureId: 201,
        depthReadOnly: true,
        stencilReadOnly: true,
        depthLoadOp: 0,
        depthStoreOp: 0,
        stencilLoadOp: 0,
        stencilStoreOp: 0,
      },
    }),
    u32Packet(OPCODES.SET_PIPELINE, [220]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  const res = proc.executeCommandBuffer(stream);
  assert.equal(res.presents, 1);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(proc._skippedDrawCount, 0);

  // Non-enumerable depthWriteEnabled / writesStencil survived CREATE_RENDER_PIPELINE2 dispatch
  const meta220 = proc._pipelineMeta.get(220);
  assert.equal(meta220.depthWriteEnabled, true);
  assert.equal(meta220.writesStencil, true);

  // Base pipeline + read-only variant created; draw bound the patched read-only variant!
  assert.equal(gpu.createdRenderPipelines.length, 2, 'must compile pass-compatible read-only variant');
  const basePipe = gpu.createdRenderPipelines[0];
  const roPipe = gpu.createdRenderPipelines[1];
  assert.equal(basePipe.desc.depthStencil.depthWriteEnabled, true);
  assert.equal(roPipe.desc.depthStencil.depthWriteEnabled, false);
  assert.equal(roPipe.desc.depthStencil.stencilFront.passOp, 'keep');
  assert.equal(roPipe.desc.depthStencil.stencilWriteMask, 0);
  assert.strictEqual(gpu.renderPasses[0].draws[0].pipeline, roPipe);
  assert.ok(proc._passDispatch.getGuardStats().passCompatPipelineSwaps >= 1);

  handler.destroy();
  proc.destroy();
});

// ============================================================================
// Hook 3: Sanitize dynamic offsets before storing/rebinding on alias splits
// ============================================================================

test('Hook 3: dynamic offsets are sanitized on record, v1 setBindGroup, render alias split, compute alias split, and pending remap apply', () => {
  const gpu = createMockGpu({
    minUniformBufferOffsetAlignment: 256,
    minStorageBufferOffsetAlignment: 256,
  });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  proc._passAliasResolver = new PassAliasResolver(gpu.device);

  const buf = gpu.device.createBuffer({
    size: 512,
    usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST,
  });
  const layout = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 7, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 256 } },
      { binding: 1, visibility: 7, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 256 } },
    ],
  });
  const bg = gpu.device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: buf, offset: 0, size: 256 } },
      { binding: 1, resource: { buffer: buf, offset: 0, size: 512 } },
    ],
  });
  const bgDesc = {
    layout,
    layoutId: 500,
    hasWritableBuffer: true,
    dynamicSlotMeta: [
      { type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 512, isDummy: false },
    ],
    entries: [
      {
        binding: 0,
        type: 'uniform',
        buffer: buf,
        bufferId: 1,
        bufferSize: 512,
        bufferUsage: buf.usage,
        hasDynamicOffset: true,
        dynamicOffsetIndex: 0,
        boundResource: { buffer: buf, offset: 0, size: 256 },
      },
      {
        binding: 1,
        type: 'storage',
        buffer: buf,
        bufferId: 1,
        bufferSize: 512,
        bufferUsage: buf.usage,
        boundResource: { buffer: buf, offset: 0, size: 512 },
      },
    ],
  };

  // 3a. _recordActiveGroupSlot sanitizes unaligned (300 -> 256) and OOB (1024 -> 256) offsets
  const ps = proc._presentState;
  const dispatch = proc._passDispatch;
  const recordedAligned = dispatch._recordActiveGroupSlot(proc, 0, 501, bg, bgDesc, [300]);
  assert.deepEqual(Array.from(recordedAligned), [256]);
  assert.deepEqual(Array.from(ps.activeGroupDynamicOffsets[0]), [256]);

  const recordedClamped = dispatch._recordActiveGroupSlot(proc, 0, 501, bg, bgDesc, [1024]);
  assert.deepEqual(Array.from(recordedClamped), [256]);
  assert.deepEqual(Array.from(ps.activeGroupDynamicOffsets[0]), [256]);

  // 3b. Render pass reopen (_reopenActiveRenderPass) sanitizes even if raw unaligned offsets sit in ps
  ps.encoder = gpu.device.createCommandEncoder();
  ps.swapchainTexture = gpu.swapchainTexture;
  ps.swapchainView = gpu.swapchainTexture.createView();
  const rp0 = proc._ensurePresentRenderPass();
  assert.ok(rp0);
  ps.activeGroupIds[0] = 501;
  ps.activeGroupBindGroups[0] = bg;
  ps.activeGroupDescs[0] = bgDesc;
  ps.activeGroupDynamicOffsets[0] = [333]; // raw unaligned
  const reopen = dispatch._reopenActiveRenderPass(proc, false, null);
  assert.ok(reopen.pass);
  const rebindCall = gpu.renderPasses.at(-1).bindGroups.find((b) => b.slot === 0);
  assert.ok(rebindCall);
  assert.deepEqual(rebindCall.dyn, [256], 'reopened render pass must never bind raw unaligned offset');
  proc._endPresentActivePass();

  // 3c. Compute pass alias split (_resolveAliasesBeforeComputeDispatch) sanitizes unaligned/OOB offsets
  const compPipe = gpu.device.createComputePipeline({
    layout: gpu.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: gpu.device.createShaderModule({ code: '@compute @workgroup_size(1) fn main() {}' }), entryPoint: 'main' },
  });
  proc.computePipelines.set(77, compPipe);
  ps.encoder = gpu.device.createCommandEncoder();
  const cp0 = proc._ensurePresentComputePass(77);
  assert.ok(cp0);
  ps.activeComputePipelineId = 77;
  ps.activeComputePipeline = compPipe;
  ps.computePassHasPipeline = true;
  dispatch._computePassHasPipeline = true;
  ps.activeGroupIds[0] = 501;
  ps.activeGroupBindGroups[0] = bg;
  ps.activeGroupDescs[0] = bgDesc;
  ps.activeGroupDynamicOffsets[0] = [999]; // raw OOB & unaligned
  ps.bindGroupStateGen += 1;
  ps.aliasResolvedGen = -1;
  const cp1 = dispatch._resolveAliasesBeforeComputeDispatch(proc);
  assert.ok(cp1);
  const compBindCall = gpu.computePasses.at(-1).bindGroups.find((b) => b.slot === 0);
  assert.ok(compBindCall);
  assert.ok(
    compBindCall.dyn === null || compBindCall.dyn.every((o) => o % 256 === 0 && o <= 256),
    `compute alias split bound unsanitized dynamic offset: ${JSON.stringify(compBindCall.dyn)}`
  );

  // 3d. _applyPendingAliasRemappedBindGroups sanitizes raw offsets before passSetBindGroup
  proc._resetActivePassState();
  const mockPass = gpu.device.createCommandEncoder().beginRenderPass({
    colorAttachments: [{ view: gpu.swapchainTexture.createView(), loadOp: 'load', storeOp: 'store' }],
  });
  ps.pendingAliasRemappedBindGroups = [bg, null, null, null];
  ps.pendingAliasRemappedDynamicOffsets = [[300], null, null, null];
  dispatch._applyPendingAliasRemappedBindGroups(proc, mockPass);
  assert.deepEqual(mockPass.bindGroups.at(-1).dyn, [256]);

  handler.destroy();
  proc.destroy();
});

// ============================================================================
// Hook 4: VB/IB spec validation (passSetVertexBuffer, passSetIndexBuffer, draw)
// ============================================================================

test('Hook 4a: passSetVertexBuffer & passSetIndexBuffer guard destroyed, usage, slot, alignment, OOB, and clamp size', () => {
  const gpu = createMockGpu({ maxVertexBuffers: 8 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const pass = gpu.device.createCommandEncoder().beginRenderPass({
    colorAttachments: [{ view: gpu.swapchainTexture.createView(), loadOp: 'clear', storeOp: 'store' }],
  });

  const vb = gpu.device.createBuffer({ size: 64, usage: BUFFER_USAGE_VERTEX });
  const nonVb = gpu.device.createBuffer({ size: 64, usage: GPU_BUFFER_USAGE.UNIFORM });
  const deadVb = gpu.device.createBuffer({ size: 64, usage: BUFFER_USAGE_VERTEX });
  deadVb.destroy();

  // Rejected VB binds
  assert.equal(proc._passSetVertexBuffer(pass, 0, deadVb, 0, 64), false, 'destroyed VB must be skipped');
  assert.equal(proc._passSetVertexBuffer(pass, 0, nonVb, 0, 64), false, 'VB without VERTEX usage must be skipped');
  assert.equal(proc._passSetVertexBuffer(pass, -1, vb, 0, 64), false, 'negative slot must be skipped');
  assert.equal(proc._passSetVertexBuffer(pass, 8, vb, 0, 64), false, 'slot >= maxVertexBuffers must be skipped');
  assert.equal(proc._passSetVertexBuffer(pass, 0, vb, 2, 32), false, 'unaligned VB offset must be skipped');
  assert.equal(proc._passSetVertexBuffer(pass, 0, vb, 68, 4), false, 'OOB VB offset must be skipped');
  assert.equal(pass.vertexBuffers.length, 0);

  // Valid VB with oversized size -> clamped to bufSize - offset (64 - 16 = 48)
  assert.equal(proc._passSetVertexBuffer(pass, 0, vb, 16, 128), true);
  assert.equal(pass.vertexBuffers.length, 1);
  assert.equal(pass.vertexBuffers[0].off, 16);
  assert.equal(pass.vertexBuffers[0].size, 48);

  // Minimal mock buffer without .usage/.size still passes
  const minimalMockVb = { id: 'bare-vb' };
  assert.equal(proc._passSetVertexBuffer(pass, 1, minimalMockVb, 0, undefined), true);

  // Index buffer validation
  const ib = gpu.device.createBuffer({ size: 32, usage: BUFFER_USAGE_INDEX });
  const nonIb = gpu.device.createBuffer({ size: 32, usage: BUFFER_USAGE_VERTEX });
  const deadIb = gpu.device.createBuffer({ size: 32, usage: BUFFER_USAGE_INDEX });
  deadIb.destroy();

  assert.equal(proc._passSetIndexBuffer(pass, deadIb, 'uint16', 0, 32), false, 'destroyed IB must be skipped');
  assert.equal(proc._passSetIndexBuffer(pass, nonIb, 'uint16', 0, 32), false, 'IB without INDEX usage must be skipped');
  assert.equal(proc._passSetIndexBuffer(pass, ib, 'uint16', 1, 16), false, 'uint16 unaligned offset must be skipped');
  assert.equal(proc._passSetIndexBuffer(pass, ib, 'uint32', 2, 16), false, 'uint32 unaligned offset must be skipped');
  assert.equal(proc._passSetIndexBuffer(pass, ib, 'uint16', 34, 4), false, 'OOB IB offset must be skipped');
  assert.equal(pass.indexBuffers.length, 0);

  // Valid IB with oversized size -> clamped to bufSize - offset (32 - 8 = 24)
  assert.equal(proc._passSetIndexBuffer(pass, ib, 'uint32', 8, 100), true);
  assert.equal(pass.indexBuffers.length, 1);
  assert.equal(pass.indexBuffers[0].off, 8);
  assert.equal(pass.indexBuffers[0].size, 24);

  const stats = proc._passDispatch.getGuardStats();
  assert.equal(stats.vertexBufferValidationSkips, 6);
  assert.equal(stats.indexBufferValidationSkips, 5);

  proc.destroy();
});

test('Hook 4b: executePresentRenderDraw guards stripIndexFormat mismatch, OOB drawIndexed range, and missing/destroyed vertexSlotMeta slots', () => {
  const gpu = createMockGpu({ strictValidation: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });

  const pipe = gpu.device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: gpu.device.createShaderModule({ code: '' }), entryPoint: 'vs' },
  });
  proc.pipelines.set(1, pipe);
  proc._pipelineMeta.set(1, {
    id: 1,
    expectsGroup0: false,
    stripIndexFormat: 'uint32',
    vertexSlotMeta: [
      { slot: 0, arrayStride: 16, stepMode: 'vertex', minVertexBytes: 16 },
      { slot: 1, arrayStride: 16, stepMode: 'vertex', minVertexBytes: 16 },
    ],
  });

  const vb0 = gpu.device.createBuffer({ size: 64, usage: BUFFER_USAGE_VERTEX });
  const vb1 = gpu.device.createBuffer({ size: 64, usage: BUFFER_USAGE_VERTEX });
  const ib = gpu.device.createBuffer({ size: 24, usage: BUFFER_USAGE_INDEX }); // 6 uint32 indices

  const ps = proc._presentState;
  ps.encoder = gpu.device.createCommandEncoder();
  ps.swapchainTexture = gpu.swapchainTexture;
  ps.swapchainView = gpu.swapchainTexture.createView();
  const pass = proc._ensurePresentRenderPass(1);
  ps.activePipelineId = 1;
  ps.activePipeline = pipe;
  ps.activePipelineMeta = proc._pipelineMeta.get(1);
  proc._passSetPipeline(pass, pipe);

  // 1. stripIndexFormat mismatch (pipeline wants uint32, IB is uint16) -> skipped!
  proc._passSetVertexBuffer(pass, 0, vb0, 0, 64);
  proc._passSetVertexBuffer(pass, 1, vb1, 0, 64);
  proc._passSetIndexBuffer(pass, ib, 'uint16', 0, 24);
  proc._executePresentRenderDraw('DrawIndexed', { indexCount: 3, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }, true);
  assert.equal(pass.draws.length, 0, 'stripIndexFormat mismatch must skip drawIndexed');

  // 2. OOB index range ((firstIndex=4 + indexCount=4) * 4 = 32B > 24B) -> skipped!
  proc._passSetIndexBuffer(pass, ib, 'uint32', 0, 24);
  proc._executePresentRenderDraw('DrawIndexed', { indexCount: 4, instanceCount: 1, firstIndex: 4, baseVertex: 0, firstInstance: 0 }, true);
  assert.equal(pass.draws.length, 0, 'OOB drawIndexed range must skip draw');

  // 3. Valid index range (6 * 4 = 24B <= 24B) and both VBs live -> succeeds!
  proc._executePresentRenderDraw('DrawIndexed', { indexCount: 6, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }, true);
  assert.equal(pass.draws.length, 1, 'valid drawIndexed must execute');

  // 4. Destroy VB slot 1 after binding -> draw skipped!
  vb1.destroy();
  proc._executePresentRenderDraw('DrawIndexed', { indexCount: 6, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }, true);
  assert.equal(pass.draws.length, 1, 'draw with destroyed vertexSlotMeta buffer must be skipped');

  // 5. Missing unbound VB slot 1 in a fresh pass -> draw skipped!
  proc._endPresentActivePass();
  const pass2 = proc._ensurePresentRenderPass(1);
  ps.activePipelineId = 1;
  ps.activePipeline = pipe;
  ps.activePipelineMeta = proc._pipelineMeta.get(1);
  proc._passSetPipeline(pass2, pipe);
  proc._passSetVertexBuffer(pass2, 0, vb0, 0, 64);
  proc._passSetIndexBuffer(pass2, ib, 'uint32', 0, 24);
  proc._executePresentRenderDraw('DrawIndexed', { indexCount: 6, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }, true);
  assert.equal(pass2.draws.length, 0, 'draw with unbound required vertexSlotMeta slot must be skipped');

  const stats = proc._passDispatch.getGuardStats();
  assert.equal(stats.indexBufferValidationSkips, 2);
  assert.equal(stats.vertexBufferValidationSkips, 2);

  proc.destroy();
});

// ============================================================================
// Hook 5: Viewport & scissor target-size sync after _reopenActiveRenderPass
// ============================================================================

test('Hook 5: post-split SetViewportCommand & SetScissorRectCommand clamp to offscreen RT size rather than swapchain', () => {
  const gpu = createMockGpu({ swapchainWidth: 1920, swapchainHeight: 1080 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  proc._passAliasResolver = new PassAliasResolver(gpu.device);

  const vsWgsl = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = `
    @group(0) @binding(0) var t0: texture_2d<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return textureLoad(t0, vec2<i32>(0, 0), 0); }
  `;

  const stream = concat(
    // Offscreen 512x512 render target (much smaller than 1920x1080 swapchain!)
    createTexture2Packet({ id: 300, width: 512, height: 512, format: 'rgba8unorm' }),
    createShaderPacket(310, 0, vsWgsl),
    createShaderPacket(311, 1, fsWgsl),
    createBindGroupLayoutPacket(320, [{ binding: 0, visibility: 2, type: 2, subtype: 0 }]),
    createPipelineLayoutPacket(321, [320]),
    createBindGroup2Packet(330, 320, [{ binding: 0, type: 1, id: 300 }]),
    createRenderPipeline2Packet({
      id: 340,
      vsId: 310,
      fsId: 311,
      layoutId: 321,
      targets: [{ format: 'rgba8unorm' }],
    }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 300, loadOp: 2, storeOp: 1 }] }),
    setViewportPacket(0, 0, 1920, 1080, 0, 1),
    setScissorRectPacket(0, 0, 1920, 1080),
    u32Packet(OPCODES.SET_PIPELINE, [340]),
    setBindGroup2Packet(0, 330),
    // Draw 1 triggers alias pass split (300 is color attachment & sampled texture!)
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    // Post-split v2 SetViewport & SetScissorRect MUST clamp to 512x512 (NOT 1920x1080 swapchain!)
    setViewportPacket(0, 0, 1920, 1080, 0, 1),
    setScissorRectPacket(0, 0, 1920, 1080),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  const res = proc.executeCommandBuffer(stream);
  assert.equal(res.presents, 1);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.renderPasses.length, 2, 'alias conflict must split offscreen render pass');

  // Pre-split pass clamped to 512x512
  assert.deepEqual(gpu.renderPasses[0].viewports[0], { x: 0, y: 0, w: 512, h: 512, minD: 0, maxD: 1 });
  assert.deepEqual(gpu.renderPasses[0].scissors[0], { x: 0, y: 0, w: 512, h: 512 });

  // Post-split pass: BOTH restored state AND subsequent v2 SetViewportCommand / SetScissorRectCommand
  // must be clamped to 512x512 (never 1920x1080)!
  const reopenedPass = gpu.renderPasses[1];
  assert.ok(reopenedPass.viewports.length >= 2, 'post-split SetViewportCommand must emit (not stale-elided)');
  assert.ok(reopenedPass.scissors.length >= 2, 'post-split SetScissorRectCommand must emit (not stale-elided)');
  for (const vp of reopenedPass.viewports) {
    assert.deepEqual(vp, { x: 0, y: 0, w: 512, h: 512, minD: 0, maxD: 1 });
  }
  for (const sc of reopenedPass.scissors) {
    assert.deepEqual(sc, { x: 0, y: 0, w: 512, h: 512 });
  }

  handler.destroy();
  proc.destroy();
});

// ============================================================================
// Classic Web Worker VM compatibility check
// ============================================================================

test('Classic Web Worker VM loads wgpu_pass_alias_resolver.js + wgpu_pass_dispatch.js with zero lexical collisions', () => {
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
    Float64Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    Promise,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);

  const resolverSrc = readFileSync(path.join(WORKERS_DIR, 'wgpu_pass_alias_resolver.js'), 'utf8');
  const dispatchSrc = readFileSync(path.join(WORKERS_DIR, 'wgpu_pass_dispatch.js'), 'utf8');

  vm.runInContext(resolverSrc, ctx, { filename: 'wgpu_pass_alias_resolver.js' });
  vm.runInContext(dispatchSrc, ctx, { filename: 'wgpu_pass_dispatch.js' });
  // Second load (idempotent double-import check)
  vm.runInContext(resolverSrc, ctx, { filename: 'wgpu_pass_alias_resolver.js' });
  vm.runInContext(dispatchSrc, ctx, { filename: 'wgpu_pass_dispatch.js' });

  assert.equal(typeof sandbox.PlayGta6WgpuPassAliasResolver.hasRenderAttachmentTextureConflict, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.passFormatsEqual, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.canResolverHandleAliasOnEncoder, 'function');
  assert.equal(sandbox.PlayGta6WgpuPassDispatch.BUFFER_USAGE_VERTEX, 0x20);
  assert.equal(sandbox.PlayGta6WgpuPassDispatch.BUFFER_USAGE_INDEX, 0x10);
});
