import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

const enumTables = require('../web/workers/wgpu_enum_tables.js');
const twinsMod = require('../web/workers/wgpu_texture_twins.js');
const { WgpuCommandProcessor, OPCODES, OPCODE_COPY_TEXTURE, OPCODE_CLEAR_TEXTURE } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');

const {
  TextureTwinManager,
  isNorm16Format,
  norm16Components,
  isDepthFormat,
  getNorm16TwinFormat,
  getDepthTwinFormat,
  MAX_TWIN_VIEWS_PER_TEXTURE,
} = twinsMod;

// ---- Minimal strict WebGPU device mock (validates sampleType & norm16/depth rules like Dawn) ----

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
  const submittedEncoders = [];

  const fail = (msg) => {
    validationErrors.push(msg);
  };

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
          if (tex.destroyed) {
            fail(`createView on destroyed texture ${tex.handle}`);
          }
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
    createComputePipeline(desc) {
      const bgl0 =
        desc?.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)
          ? desc.layout.bindGroupLayouts[0]
          : device.createBindGroupLayout({ entries: [] });
      const pipe = {
        kind: 'GPUComputePipeline',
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
      const encCopies = [];
      const enc = {
        kind: 'GPUCommandEncoder',
        passes: encPasses,
        copies: encCopies,
        beginRenderPass(desc) {
          const rec = {
            kind: 'render',
            colorAttachments: (desc?.colorAttachments || []).map((a) => (a ? { ...a } : null)),
            depthStencilAttachment: desc?.depthStencilAttachment ? { ...desc.depthStencilAttachment } : null,
            ops: [],
            ended: false,
          };
          encPasses.push(rec);
          recordedPasses.push(rec);
          return {
            setPipeline(p) { rec.ops.push({ op: 'setPipeline', pipeline: p }); },
            setBindGroup(idx, bg, offsets) { rec.ops.push({ op: 'setBindGroup', idx, bg, offsets }); },
            setVertexBuffer(slot, buf, off) { rec.ops.push({ op: 'setVertexBuffer', slot, buf, off }); },
            setIndexBuffer(buf, fmt, off) { rec.ops.push({ op: 'setIndexBuffer', buf, fmt, off }); },
            setViewport(...args) { rec.ops.push({ op: 'setViewport', args }); },
            setScissorRect(...args) { rec.ops.push({ op: 'setScissorRect', args }); },
            draw(v, i, fv, fi) { rec.ops.push({ op: 'draw', v, i, fv, fi }); },
            drawIndexed(...args) { rec.ops.push({ op: 'drawIndexed', args }); },
            end() { rec.ended = true; },
          };
        },
        beginComputePass(desc) {
          const rec = { kind: 'compute', desc, ops: [], ended: false };
          encPasses.push(rec);
          recordedPasses.push(rec);
          return {
            setPipeline(p) { rec.ops.push({ op: 'setPipeline', pipeline: p }); },
            setBindGroup(idx, bg, offsets) { rec.ops.push({ op: 'setBindGroup', idx, bg, offsets }); },
            dispatchWorkgroups(x, y, z) { rec.ops.push({ op: 'dispatch', x, y, z }); },
            end() { rec.ended = true; },
          };
        },
        copyBufferToTexture(src, dst, size) {
          encCopies.push({ op: 'copyBufferToTexture', src, dst, size });
        },
        copyTextureToTexture(src, dst, size) {
          encCopies.push({ op: 'copyTextureToTexture', src, dst, size });
        },
        copyBufferToBuffer(src, sOff, dst, dOff, size) {
          encCopies.push({ op: 'copyBufferToBuffer', src, sOff, dst, dOff, size });
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encoder: enc };
        },
      };
      return enc;
    },
    queue: {
      writes: [],
      writeBuffer(buf, offset, data) {
        this.writes.push({ op: 'writeBuffer', buf, offset, byteLength: data?.byteLength ?? 0 });
      },
      writeTexture(dst, data, layout, size) {
        this.writes.push({ op: 'writeTexture', dst: { ...dst }, byteLength: data?.byteLength ?? 0, layout, size });
      },
      submit(cbs) {
        for (const cb of cbs || []) {
          if (cb && cb.encoder) submittedEncoders.push(cb.encoder);
        }
      },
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
    swapchainTex,
    validationErrors,
    createdTextures,
    createdBindGroups,
    createdPipelines,
    recordedPasses,
    submittedEncoders,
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
    dv.setUint8(o + 30, 0); // viewFormatCount
    dv.setUint8(o + 31, 0);
  });
}

function writeTexturePacket({ id, width = 16, height = 16, bpp = 4, mipLevel = 0 }) {
  const bytesPerRow = Math.ceil((width * bpp) / 256) * 256;
  const dataLen = bytesPerRow * height;
  return makePacket(OPCODES.WRITE_TEXTURE, 48 + dataLen, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, mipLevel, true);
    dv.setUint32(o + 8, 0, true);
    dv.setUint32(o + 12, 0, true);
    dv.setUint32(o + 16, 0, true);
    dv.setUint32(o + 20, width, true);
    dv.setUint32(o + 24, height, true);
    dv.setUint32(o + 28, 1, true);
    dv.setUint32(o + 32, bytesPerRow, true);
    dv.setUint32(o + 36, height, true);
    dv.setUint32(o + 40, dataLen, true);
    dv.setUint32(o + 44, 0, true);
    new Uint8Array(dv.buffer, o + 48, dataLen).fill(0x7f);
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
      dv.setUint32(eo + 4, e.type, true); // 0=buffer, 1=textureView, 2=sampler
      dv.setUint32(eo + 8, e.id, true);
      dv.setUint32(eo + 12, 0, true);
      dv.setBigUint64(eo + 16, BigInt(e.offset ?? 0), true);
      dv.setBigUint64(eo + 24, BigInt(e.size ?? 0), true);
      // TextureViewDesc (16 bytes at eo+32): format, dimension, aspect, pad, baseMip, mipCount, baseLayer, layerCount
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
    // 8 color slots * 40 bytes starting at o + 8 (total 320 bytes -> depth at o + 328)
    for (let i = 0; i < colors.length; i += 1) {
      const c = colors[i];
      const co = o + 8 + i * 40;
      dv.setUint32(co + 0, c.textureId, true);
      dv.setUint8(co + 4, c.loadOp ?? 2); // 1=load, 2=clear
      dv.setUint8(co + 5, c.storeOp ?? 1); // 1=store, 2=discard
      // TextureViewDesc at co + 8 (16 bytes)
      dv.setUint8(co + 8, c.viewFormat ?? 0);
      dv.setUint8(co + 9, c.viewDimension ?? 0);
      dv.setUint8(co + 10, c.aspect ?? 0);
      dv.setUint16(co + 12, c.baseMip ?? 0, true);
      dv.setUint16(co + 14, c.mipCount ?? 0, true);
      dv.setUint16(co + 16, c.baseLayer ?? 0, true);
      dv.setUint16(co + 18, c.layerCount ?? 0, true);
      // clearValue at co + 24 (16 bytes)
      dv.setFloat32(co + 24, c.r ?? 0, true);
      dv.setFloat32(co + 28, c.g ?? 0, true);
      dv.setFloat32(co + 32, c.b ?? 0, true);
      dv.setFloat32(co + 36, c.a ?? 1, true);
    }
    if (depthStencil) {
      const d = depthStencil;
      const dsO = o + 328;
      dv.setUint32(dsO + 0, d.textureId, true);
      dv.setUint8(dsO + 4, d.depthLoadOp ?? 2); // 0=none, 1=load, 2=clear
      dv.setUint8(dsO + 5, d.depthStoreOp ?? 1); // 1=store
      dv.setUint8(dsO + 6, d.stencilLoadOp ?? 0);
      dv.setUint8(dsO + 7, d.stencilStoreOp ?? 0);
      // TextureViewDesc at dsO + 8 (16 bytes)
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

function pipelineLayoutPacket(id, groupLayoutIds) {
  return makePacket(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + groupLayoutIds.length * 4, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, groupLayoutIds.length, true);
    dv.setUint32(o + 8, 0, true);
    dv.setBigUint64(o + 16, 0n, true);
    for (let i = 0; i < groupLayoutIds.length; i += 1) {
      dv.setUint32(o + 24 + i * 4, groupLayoutIds[i], true);
    }
  });
}

function endRenderPassPacket() {
  return makePacket(V2_OPCODES.END_RENDER_PASS, 0, () => {});
}

function presentPacket() {
  return makePacket(OPCODES.PRESENT, 0, () => {});
}

function destroyResourcePacket(id) {
  return makePacket(OPCODES.DESTROY_RESOURCE, 4, (dv, o) => {
    dv.setUint32(o, id, true);
  });
}

function copyTexturePacket({ srcId, dstId, width = 16, height = 16, depth = 1 }) {
  return makePacket(OPCODE_COPY_TEXTURE, 56, (dv, o) => {
    dv.setUint32(o + 0, dstId, true);
    dv.setUint32(o + 4, srcId, true);
    dv.setUint32(o + 8, 0, true); // dstMip
    dv.setUint32(o + 12, 0, true); // srcMip
    dv.setUint32(o + 16, 0, true); // dstX
    dv.setUint32(o + 20, 0, true); // dstY
    dv.setUint32(o + 24, 0, true); // dstZ
    dv.setUint32(o + 28, 0, true); // srcX
    dv.setUint32(o + 32, 0, true); // srcY
    dv.setUint32(o + 36, 0, true); // srcZ
    dv.setUint32(o + 40, width, true);
    dv.setUint32(o + 44, height, true);
    dv.setUint32(o + 48, depth, true);
    dv.setUint32(o + 52, 0, true); // reserved
  });
}

function clearTexturePacket(id) {
  return makePacket(OPCODE_CLEAR_TEXTURE, 8, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, 0, true);
  });
}

function createShaderModulePacket(id, code, stage = 2) {
  const bytes = new TextEncoder().encode(code);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, 16 + bytes.byteLength, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, stage, true);
    dv.setUint32(o + 8, bytes.byteLength, true);
    dv.setUint32(o + 12, 0, true);
    new Uint8Array(dv.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  return makePacket(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, 32, (dv, o) => {
    dv.setUint32(o + 0, id, true);
    dv.setUint32(o + 4, csId, true);
    dv.setUint32(o + 8, layoutId, true);
  });
}

function setComputePipelinePacket(id) {
  return makePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (dv, o) => {
    dv.setUint32(o + 0, id, true);
  });
}

function dispatchComputePacket(x = 1, y = 1, z = 1) {
  return makePacket(OPCODES.DISPATCH_COMPUTE, 12, (dv, o) => {
    dv.setUint32(o + 0, x, true);
    dv.setUint32(o + 4, y, true);
    dv.setUint32(o + 8, z, true);
  });
}

function createRenderPipeline2Packet(id, vsId, fsId, targetFormatCode = formatCodeOf('rgba8unorm'), depthFormatCode = 0) {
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
    dv.setUint8(k + 120, depthFormatCode);
    dv.setUint8(k + 122, 2);
    dv.setUint8(k + 152, 3);
    dv.setUint32(k + 160, 1, true);
    dv.setUint32(k + 164, 0xffffffff, true);
  });
}

function setPipelinePacket(id) {
  return makePacket(OPCODES.SET_PIPELINE, 4, (dv, o) => {
    dv.setUint32(o + 0, id, true);
  });
}

function drawPacket(vertexCount = 3) {
  return makePacket(OPCODES.DRAW, 16, (dv, o) => {
    dv.setUint32(o + 0, vertexCount, true);
    dv.setUint32(o + 4, 1, true);
    dv.setUint32(o + 8, 0, true);
    dv.setUint32(o + 12, 0, true);
  });
}

const SIMPLE_DRAW_VS = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const SIMPLE_DRAW_FS = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';

// ============================================================================
// Tests
// ============================================================================

test('Bug A fix: wgpu_enum_tables maps all 6 norm16 formats to unfilterable-float', () => {
  const norm16Formats = ['r16unorm', 'rg16unorm', 'rgba16unorm', 'r16snorm', 'rg16snorm', 'rgba16snorm'];
  const bareDevice = { features: new Set() };
  const richDevice = { features: new Set(['texture-formats-tier1', 'float32-filterable']) };

  for (const fmt of norm16Formats) {
    assert.equal(enumTables.resolveTextureSampleType(fmt, bareDevice), 'unfilterable-float', `${fmt} bare`);
    assert.equal(enumTables.resolveTextureSampleType(fmt, richDevice), 'unfilterable-float', `${fmt} rich`);
    assert.equal(
      enumTables.resolveTextureSampleType(`  ${fmt.toUpperCase()}  `, richDevice),
      'unfilterable-float',
      `${fmt} normalized`
    );
    assert.equal(enumTables.isTextureSampleTypeCompatible(fmt, 'float', richDevice), false, `${fmt} != float`);
    assert.equal(
      enumTables.isTextureSampleTypeCompatible(fmt, 'unfilterable-float', richDevice),
      true,
      `${fmt} == unfilterable-float`
    );
    assert.equal(enumTables.isTextureSampleTypeCompatible(fmt, 'depth', richDevice), false, `${fmt} != depth`);
    assert.equal(enumTables.isTextureSampleTypeCompatible(fmt, 'uint', richDevice), false, `${fmt} != uint`);
    assert.equal(enumTables.isTextureSampleTypeCompatible(fmt, 'sint', richDevice), false, `${fmt} != sint`);
  }

  // Regular float formats remain 'float'.
  assert.equal(enumTables.resolveTextureSampleType('rgba8unorm', bareDevice), 'float');
  assert.equal(enumTables.resolveTextureSampleType('rg16float', bareDevice), 'float');
  assert.equal(enumTables.resolveTextureSampleType('rgba16float', bareDevice), 'float');
});

test('TextureTwinManager: norm16 helpers, 2D/2D-array/mips/3D volume twins, float32-filterable vs r16float fallback', () => {
  assert.equal(isNorm16Format('r16unorm'), true);
  assert.equal(isNorm16Format('rg16unorm'), true);
  assert.equal(isNorm16Format('rgba16unorm'), true);
  assert.equal(isNorm16Format('r16snorm'), true);
  assert.equal(isNorm16Format('rg16snorm'), true);
  assert.equal(isNorm16Format('rgba16snorm'), true);
  assert.equal(isNorm16Format('rg16float'), false);
  assert.equal(isNorm16Format('depth16unorm'), false);
  assert.equal(norm16Components('r16unorm'), 1);
  assert.equal(norm16Components('r16snorm'), 1);
  assert.equal(norm16Components('rg16unorm'), 2);
  assert.equal(norm16Components('rg16snorm'), 2);
  assert.equal(norm16Components('rgba16unorm'), 4);
  assert.equal(norm16Components('rgba16snorm'), 4);
  assert.equal(norm16Components('rgba8unorm'), 0);

  const gpuF32 = createStrictTwinMockGpu({ features: ['texture-formats-tier1', 'float32-filterable'] });
  const gpuNoF32 = createStrictTwinMockGpu({ features: ['texture-formats-tier1'] });

  assert.equal(getNorm16TwinFormat(gpuF32.device, 1), 'r32float');
  assert.equal(getNorm16TwinFormat(gpuF32.device, 2), 'rg32float');
  assert.equal(getNorm16TwinFormat(gpuF32.device, 4), 'rgba32float');
  assert.equal(getNorm16TwinFormat(gpuNoF32.device, 1), 'r16float');
  assert.equal(getNorm16TwinFormat(gpuNoF32.device, 2), 'rg16float');
  assert.equal(getNorm16TwinFormat(gpuNoF32.device, 4), 'rgba16float');

  const mgr = new TextureTwinManager(gpuF32.device);

  // 2D-array + mip-chain RG16Unorm texture
  const tex2dArr = gpuF32.device.createTexture({
    format: 'rg16unorm',
    dimension: '2d',
    size: { width: 32, height: 32, depthOrArrayLayers: 3 },
    mipLevelCount: 2,
    usage: 0x04 | 0x02,
  });
  const meta2dArr = {
    format: 'rg16unorm',
    dimension: '2d',
    width: 32,
    height: 32,
    depthOrArrayLayers: 3,
    mipLevelCount: 2,
    sampleCount: 1,
    usage: 0x04 | 0x02,
  };

  // Non-float sampleType does not allocate a twin.
  assert.equal(mgr.getOrCreateTwinView(10, tex2dArr, meta2dArr, {}, 'unfilterable-float'), null);
  assert.equal(mgr.getStats().norm16TwinsCreated, 0);

  // Float sampleType creates rg32float twin & caches views.
  const v1 = mgr.getOrCreateTwinView(10, tex2dArr, meta2dArr, { dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 99, baseArrayLayer: 1, arrayLayerCount: 99 }, 'float');
  assert.ok(v1);
  assert.equal(v1.format, 'rg32float');
  assert.equal(v1.aspect, 'all');
  assert.equal(v1.dimension, '2d-array');
  assert.equal(v1.baseMipLevel, 0);
  assert.equal(v1.mipLevelCount, 2); // clamped!
  assert.equal(v1.baseArrayLayer, 1);
  assert.equal(v1.arrayLayerCount, 2); // clamped from 99 to 3-1=2!
  assert.equal(mgr.dirtyCount, 1);

  // Repeat call returns exact cached view (hit).
  const v1Again = mgr.getOrCreateTwinView(10, tex2dArr, meta2dArr, { dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 2, baseArrayLayer: 1, arrayLayerCount: 2 }, 'float');
  assert.equal(v1Again, v1);
  assert.equal(mgr.getStats().twinViewHits, 1);
  assert.equal(mgr.getStats().norm16TwinsCreated, 1);

  // 3D RGBA16Snorm volume (4x4x4, 2 mips -> mip 0 has 4 slices, mip 1 has 2 slices = 6 passes)
  const tex3d = gpuF32.device.createTexture({
    format: 'rgba16snorm',
    dimension: '3d',
    size: { width: 4, height: 4, depthOrArrayLayers: 4 },
    mipLevelCount: 2,
    usage: 0x04 | 0x02,
  });
  const v3d = mgr.getOrCreateTwinView(11, tex3d, null, { dimension: '3d' }, 'float');
  assert.ok(v3d);
  assert.equal(v3d.format, 'rgba32float');
  assert.equal(v3d.dimension, '3d');
  assert.equal(mgr.dirtyCount, 2);

  // Unsupported cases return null: 1D and multisampled.
  const tex1d = gpuF32.device.createTexture({ format: 'r16unorm', dimension: '1d', size: { width: 16, height: 1, depthOrArrayLayers: 1 }, usage: 0x04 });
  assert.equal(mgr.getOrCreateTwinView(12, tex1d, null, {}, 'float'), null);
  const texMs = gpuF32.device.createTexture({ format: 'r16unorm', dimension: '2d', size: { width: 16, height: 16, depthOrArrayLayers: 1 }, sampleCount: 4, usage: 0x04 });
  assert.equal(mgr.getOrCreateTwinView(13, texMs, null, {}, 'float'), null);

  // Refresh pending twins: 2D-array (2 mips * 3 layers = 6 passes) + 3D volume (4 + 2 = 6 slice passes) = 12 passes.
  const enc1 = gpuF32.device.createCommandEncoder();
  const refreshed1 = mgr.refreshPendingTwins(enc1);
  assert.equal(refreshed1, 2);
  assert.equal(mgr.dirtyCount, 0);
  assert.equal(enc1.passes.length, 12);
  assert.equal(gpuF32.validationErrors.length, 0, gpuF32.validationErrors.join('; '));

  // Verify 3D volume copy passes set depthSlice and firstInstance = slice index!
  const volPasses = enc1.passes.slice(6);
  assert.equal(volPasses.length, 6);
  assert.deepEqual(
    volPasses.map((p) => p.colorAttachments[0].depthSlice),
    [0, 1, 2, 3, 0, 1]
  );
  assert.deepEqual(
    volPasses.map((p) => p.ops.find((o) => o.op === 'draw').fi),
    [0, 1, 2, 3, 0, 1]
  );

  // Steady-state fast path: zero-op when clean.
  const enc2 = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc2), 0);
  assert.equal(enc2.passes.length, 0);

  // Multiple writes coalesce into 1 refresh; markTextureObjectWritten also works.
  mgr.markTextureWritten(10);
  mgr.markTextureWritten(10);
  mgr.markTextureObjectWritten(tex2dArr);
  assert.equal(mgr.dirtyCount, 1);
  const enc3 = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc3), 1);
  assert.equal(enc3.passes.length, 6);
  assert.equal(mgr.getStats().norm16TwinCopies, 3);

  // View cache bounded to <= 64 entries per texture.
  const texManyLayers = gpuF32.device.createTexture({
    format: 'r16unorm',
    dimension: '2d',
    size: { width: 8, height: 8, depthOrArrayLayers: 80 },
    usage: 0x04,
  });
  for (let l = 0; l < 75; l += 1) {
    mgr.getOrCreateTwinView(14, texManyLayers, null, { dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }, 'float');
  }
  const entry14 = mgr._normTwinSources.get(14);
  assert.equal(entry14.views.length, MAX_TWIN_VIEWS_PER_TEXTURE);

  // Fallback without float32-filterable creates rg16float twin.
  const mgrNoF32 = new TextureTwinManager(gpuNoF32.device);
  const texNoF32 = gpuNoF32.device.createTexture({ format: 'rg16unorm', size: { width: 8, height: 8, depthOrArrayLayers: 1 }, usage: 0x04 });
  const vNoF32 = mgrNoF32.getOrCreateTwinView(20, texNoF32, null, {}, 'float');
  assert.equal(vNoF32.format, 'rg16float');
  const encNoF32 = gpuNoF32.device.createCommandEncoder();
  assert.equal(mgrNoF32.refreshPendingTwins(encNoF32), 1);
  assert.equal(gpuNoF32.validationErrors.length, 0);

  // destroyTexture destroys twin texture cleanly and is idempotent.
  const twinTex10 = mgr._normTwinSources.get(10).twinTexture;
  assert.equal(mgr.destroyTexture(10), true);
  assert.equal(twinTex10.destroyed, true);
  assert.equal(twinTex10.destroyCalls, 1);
  assert.equal(mgr.destroyTexture(10), false);
  assert.equal(twinTex10.destroyCalls, 1);

  // onDeviceLost & destroy are idempotent and clean everything up.
  const twinTex11 = mgr._normTwinSources.get(11).twinTexture;
  mgr.onDeviceLost();
  assert.equal(twinTex11.destroyed, true);
  assert.equal(twinTex11.destroyCalls, 1);
  assert.equal(mgr.hasAnyTwins(), false);
  assert.equal(mgr.dirtyCount, 0);
  mgr.destroy();
  mgr.destroy();
  assert.equal(twinTex11.destroyCalls, 1);
});

test('TextureTwinManager: depth16unorm/depth32float/depth32float-stencil8 twins use depth-only source aspect and r32float/r16float targets', () => {
  for (const fmt of ['depth16unorm', 'depth24plus', 'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8']) {
    assert.equal(isDepthFormat(fmt), true, fmt);
  }
  assert.equal(isDepthFormat('r32float'), false);

  const gpuF32 = createStrictTwinMockGpu({ features: ['float32-filterable', 'depth32float-stencil8'] });
  const gpuNoF32 = createStrictTwinMockGpu({ features: ['depth32float-stencil8'] });
  assert.equal(getDepthTwinFormat(gpuF32.device), 'r32float');
  assert.equal(getDepthTwinFormat(gpuNoF32.device), 'r16float');

  const mgr = new TextureTwinManager(gpuF32.device);
  const d16 = gpuF32.device.createTexture({
    format: 'depth16unorm',
    dimension: '2d',
    size: { width: 64, height: 64, depthOrArrayLayers: 2 },
    mipLevelCount: 1,
    usage: 0x04 | 0x10,
  });
  const d32s8 = gpuF32.device.createTexture({
    format: 'depth32float-stencil8',
    dimension: '2d',
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    usage: 0x04 | 0x10,
  });

  const vD16 = mgr.getOrCreateTwinView(101, d16, null, { dimension: '2d-array', aspect: 'depth-only' }, 'float');
  const vD32S8 = mgr.getOrCreateTwinView(102, d32s8, null, { dimension: '2d', aspect: 'depth-only' }, 'float');
  assert.equal(vD16.format, 'r32float');
  assert.equal(vD16.aspect, 'all');
  assert.equal(vD32S8.format, 'r32float');
  assert.equal(vD32S8.aspect, 'all');
  assert.equal(mgr.getStats().depthTwinsCreated, 2);

  const enc = gpuF32.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc), 2);
  // d16 (2 layers) + d32s8 (1 layer) = 3 depth copy passes
  assert.equal(enc.passes.length, 3);
  assert.equal(gpuF32.validationErrors.length, 0, gpuF32.validationErrors.join('; '));

  // Verify every depth copy pass bound a depth-only source view!
  for (const p of enc.passes) {
    const sbg = p.ops.find((o) => o.op === 'setBindGroup');
    const srcView = sbg.bg.desc.entries[0].resource;
    assert.equal(srcView.aspect, 'depth-only');
    assert.equal(p.colorAttachments[0].view.format, 'r32float');
    assert.equal(p.colorAttachments[0].view.aspect, 'all');
  }

  // Fallback without float32-filterable -> r16float
  const mgr16 = new TextureTwinManager(gpuNoF32.device);
  const d32 = gpuNoF32.device.createTexture({ format: 'depth32float', size: { width: 16, height: 16, depthOrArrayLayers: 1 }, usage: 0x04 | 0x10 });
  const v16 = mgr16.getOrCreateTwinView(103, d32, null, { dimension: '2d' }, 'float');
  assert.equal(v16.format, 'r16float');
  const enc16 = gpuNoF32.device.createCommandEncoder();
  assert.equal(mgr16.refreshPendingTwins(enc16), 1);
  assert.equal(gpuNoF32.validationErrors.length, 0);
});

test('TextureTwinManager: refreshes reuse cached copy views and bind groups until the source texture is destroyed (#2419)', () => {
  const gpu = createStrictTwinMockGpu({ features: ['float32-filterable', 'depth32float-stencil8'] });
  const mgr = new TextureTwinManager(gpu.device);
  const makeDepth = () =>
    gpu.device.createTexture({
      format: 'depth16unorm',
      dimension: '2d',
      size: { width: 64, height: 64, depthOrArrayLayers: 2 },
      mipLevelCount: 1,
      usage: 0x04 | 0x10,
    });
  const d16 = makeDepth();
  mgr.getOrCreateTwinView(201, d16, null, { dimension: '2d-array', aspect: 'depth-only' }, 'float');

  const enc1 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc1), 1);
  const bgsAfterFirst = gpu.createdBindGroups.length;
  const srcViewsAfterFirst = d16.viewsCreated.length;
  assert.equal(enc1.passes.length, 2);

  mgr.markTextureWritten(201);
  const enc2 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc2), 1);
  assert.equal(enc2.passes.length, 2);
  assert.equal(gpu.createdBindGroups.length, bgsAfterFirst);
  assert.equal(d16.viewsCreated.length, srcViewsAfterFirst);
  assert.equal(mgr.getStats().copySlotHits, 2);
  for (let i = 0; i < 2; i += 1) {
    const bg1 = enc1.passes[i].ops.find((o) => o.op === 'setBindGroup').bg;
    const bg2 = enc2.passes[i].ops.find((o) => o.op === 'setBindGroup').bg;
    assert.equal(bg2, bg1);
    assert.equal(enc2.passes[i].colorAttachments[0].view, enc1.passes[i].colorAttachments[0].view);
  }

  // A destroyed source drops the entry and its cached groups; a new texture under the same id
  // gets fresh views and groups that reference only the new texture.
  mgr.destroyTexture(201);
  d16.destroy();
  const d16b = makeDepth();
  mgr.getOrCreateTwinView(201, d16b, null, { dimension: '2d-array', aspect: 'depth-only' }, 'float');
  const enc3 = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc3), 1);
  assert.equal(gpu.createdBindGroups.length, bgsAfterFirst + 2);
  for (const p of enc3.passes) {
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.texture, d16b);
  }
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
});

test('End-to-end worker pipeline: RG16Unorm & depth16unorm bind real twin views (0 dummy, 0 validation errors) and refresh on writes/passes/copies/rebuilds', () => {
  const gpu = createStrictTwinMockGpu({ features: ['texture-formats-tier1', 'float32-filterable', 'depth32float-stencil8'] });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  installTexturePackets(processor);

  // 1. Create RG16Unorm BRDF LUT (100), depth16unorm shadow map (101), color RT (102), RG16Unorm copy src (103)
  const stream1 = concat(
    createShaderModulePacket(901, SIMPLE_DRAW_VS, 0),
    createShaderModulePacket(902, SIMPLE_DRAW_FS, 1),
    createRenderPipeline2Packet(903, 901, 902, formatCodeOf('rgba8unorm'), 0),
    createRenderPipeline2Packet(904, 901, 902, formatCodeOf('rgba8unorm'), formatCodeOf('depth16unorm')),
    createTexture2Packet({ id: 100, width: 16, height: 16, format: formatCodeOf('rg16unorm'), usage: 0x04 | 0x02 | 0x10 }),
    createTexture2Packet({ id: 101, width: 16, height: 16, format: formatCodeOf('depth16unorm'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 102, width: 16, height: 16, format: formatCodeOf('rgba8unorm'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 103, width: 16, height: 16, format: formatCodeOf('rg16unorm'), usage: 0x01 | 0x04 | 0x02 }),
    writeTexturePacket({ id: 100, width: 16, height: 16, bpp: 4 }),
    // Layout 200: binding 0 = float 2d (receives rg16unorm -> rg32float twin), binding 1 = float 2d (receives depth16unorm -> r32float twin)
    bindGroupLayoutPacket(200, [
      { binding: 0, visibility: 6, type: 2, subtype: 0, dimension: 2 },
      { binding: 1, visibility: 6, type: 2, subtype: 0, dimension: 2 },
    ]),
    bindGroup2Packet(300, 200, [
      { binding: 0, type: 1, id: 100 },
      { binding: 1, type: 1, id: 101 },
    ]),
    // Pass 1: write to depth16unorm (101) with clear+store (writable attachment excluded from pre-pass refresh!)
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 2, storeOp: 1 }],
      depthStencil: { textureId: 101, depthLoadOp: 2, depthStoreOp: 1, depthReadOnly: false },
    }),
    endRenderPassPacket(),
    // Pass 2: sample both twins (100 & 101) with a real draw -> materializes and refreshes both once
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }],
    }),
    setPipelinePacket(903),
    setBindGroup2Packet(0, 300),
    drawPacket(),
    endRenderPassPacket(),
    // Pass 3: write to depth16unorm (101) again, then Pass 4 draws -> refreshes depth twin a second time
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }],
      depthStencil: { textureId: 101, depthLoadOp: 2, depthStoreOp: 1, depthReadOnly: false },
    }),
    endRenderPassPacket(),
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }],
    }),
    setPipelinePacket(903),
    setBindGroup2Packet(0, 300),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream1);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors on RG16Unorm + depth16unorm twins');
  assert.equal(handler.telemetry.bindGroupValidationFallbacks, 0, 'zero dummy fallbacks');

  // Verify bind group 300 bound REAL rg32float & r32float twin views (NOT dummies, NOT raw rg16unorm/depth16unorm).
  const bg300 = processor.bindGroups.get(300);
  const bgDesc300 = handler.bindGroupDescriptors.get(300);
  assert.ok(bg300 && bgDesc300);
  assert.equal(bgDesc300.resources[0].isDummy, false);
  assert.equal(bgDesc300.resources[0].isTwinView, true);
  assert.equal(bgDesc300.resources[1].isDummy, false);
  assert.equal(bgDesc300.resources[1].isTwinView, true);
  assert.equal(bg300.desc.entries[0].resource.format, 'rg32float');
  assert.equal(bg300.desc.entries[1].resource.format, 'r32float');

  // Verify twin stats: 1 norm16 twin created & copied, 1 depth twin created & copied TWICE (after Pass 1 and Pass 3 writable depth!).
  const stats1 = processor.getTextureTwinStats();
  assert.equal(stats1.norm16TwinsCreated, 1);
  assert.equal(stats1.norm16TwinCopies, 1);
  assert.equal(stats1.depthTwinsCreated, 1);
  assert.equal(stats1.depthTwinCopies, 2);
  assert.equal(stats1.dirtyCount, 0);

  // 2. Read-only depth pass must NOT dirty the depth twin!
  const streamReadOnly = concat(
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }],
      depthStencil: { textureId: 101, depthLoadOp: 0, depthStoreOp: 0, depthReadOnly: true },
    }),
    setPipelinePacket(904),
    drawPacket(),
    endRenderPassPacket(),
    beginRenderPassPacket({
      colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }],
    }),
    setPipelinePacket(903),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(streamReadOnly);
  assert.equal(processor.getTextureTwinStats().depthTwinCopies, 2, 'depthReadOnly pass must not dirty depth twin');

  // 3. CopyTexture to norm16 texture 100 and ClearTexture on 100 must dirty & re-refresh the norm16 twin!
  const streamCopy = concat(
    copyTexturePacket({ srcId: 103, dstId: 100, width: 16, height: 16, depth: 1 }),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(streamCopy);
  assert.equal(processor.getTextureTwinStats().norm16TwinCopies, 2, 'CopyTexture destination must refresh norm16 twin');

  const streamClear = concat(
    clearTexturePacket(100),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(streamClear);
  assert.equal(processor.getTextureTwinStats().norm16TwinCopies, 3, 'ClearTexture must refresh norm16 twin');

  // 4. Destroy & recreate texture 100 at same ID -> rebuildStaleBindGroupForSetBindGroup must bind fresh twin view!
  const oldTwinTex = processor._textureTwins._normTwinSources.get(100).twinTexture;
  const streamRebuild = concat(
    destroyResourcePacket(100),
    createTexture2Packet({ id: 100, width: 16, height: 16, format: formatCodeOf('rg16unorm'), usage: 0x04 | 0x02 }),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    setBindGroup2Packet(0, 300),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(streamRebuild);
  assert.equal(oldTwinTex.destroyed, true, 'old twin texture must be destroyed on DestroyResource');
  assert.deepEqual(gpu.validationErrors, [], 'zero validation errors after stale bind group rebuild');
  const rebuiltBg300 = processor.bindGroups.get(300);
  assert.equal(rebuiltBg300.desc.entries[0].resource.format, 'rg32float');
  assert.notEqual(rebuiltBg300.desc.entries[0].resource.textureHandle, oldTwinTex.handle);

  // 5. Writable storageTexture binding marks norm16 twin dirty on create AND on subsequent SetBindGroup2!
  const streamStorageInit = concat(
    createTexture2Packet({ id: 104, width: 16, height: 16, format: formatCodeOf('rg16unorm'), usage: 0x04 | 0x08 }),
    bindGroupLayoutPacket(201, [{ binding: 0, visibility: 4, type: 2, subtype: 0, dimension: 2 }]),
    bindGroup2Packet(301, 201, [{ binding: 0, type: 1, id: 104 }]),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  const copiesBeforeStorage = processor.getTextureTwinStats().norm16TwinCopies;
  processor.executeCommandBuffer(streamStorageInit);
  assert.equal(
    processor.getTextureTwinStats().norm16TwinCopies,
    copiesBeforeStorage + 1,
    'initial norm16 twin copy for texture 104'
  );

  const streamStorageBind = concat(
    bindGroupLayoutPacket(202, [
      { binding: 0, visibility: 4, type: 3, subtype: 0, dimension: 2, storageFormat: formatCodeOf('rg16unorm') },
    ]),
    bindGroup2Packet(302, 202, [{ binding: 0, type: 1, id: 104 }]),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    setBindGroup2Packet(0, 302),
    drawPacket(),
    endRenderPassPacket(),
    beginRenderPassPacket({ colors: [{ textureId: 102, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(903),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(streamStorageBind);
  assert.equal(
    processor.getTextureTwinStats().norm16TwinCopies,
    copiesBeforeStorage + 3, // +1 from CreateBindGroup2(302) before pass 1, +1 from SetBindGroup2(302) before pass 2
    'writable storageTexture binding must mark twin dirty on create and on SetBindGroup2'
  );
  assert.deepEqual(gpu.validationErrors, []);

  // 6. Device-lost recovery via rebindDevice cleanly resets twins and supports new device.
  const gpu2 = createStrictTwinMockGpu({ features: ['texture-formats-tier1'] }); // no float32-filterable -> r16float
  processor.rebindDevice(gpu2.device, gpu2.ctx, { format: 'rgba8unorm' });
  assert.equal(processor.getTextureTwinStats().activeNorm16Twins, 0);
  assert.equal(processor.getTextureTwinStats().activeDepthTwins, 0);
  const newTex = gpu2.device.createTexture({ format: 'rg16unorm', size: { width: 8, height: 8, depthOrArrayLayers: 1 }, usage: 0x04 });
  const newView = processor._textureTwins.getOrCreateTwinView(999, newTex, null, {}, 'float');
  assert.equal(newView.format, 'rg16float');

  processor.destroy();
  assert.equal(processor.getTextureTwinStats().activeNorm16Twins, 0);
});

test('TextureTwinManager: r32float bound to a sampleType depth slot gets a depth32float twin written via frag_depth', () => {
  const gpu = createStrictTwinMockGpu();
  const mgr = new TextureTwinManager(gpu.device);
  assert.equal(mgr.canCreateTwinForFormat('r32float', 'r32float', 'depth'), true);
  assert.equal(mgr.canCreateTwinForFormat('r32uint', 'r32uint', 'depth'), false);
  assert.equal(mgr.canCreateTwinForFormat('rgba8unorm', 'rgba8unorm', 'depth'), false);

  const r32 = gpu.device.createTexture({
    format: 'r32float',
    size: { width: 32, height: 32, depthOrArrayLayers: 2 },
    mipLevelCount: 2,
    usage: 0x04 | 0x10,
  });
  assert.equal(mgr.getOrCreateTwinView(110, r32, null, { dimension: '2d' }, 'float'), null);
  const v = mgr.getOrCreateTwinView(110, r32, null, { dimension: '2d-array' }, 'depth');
  assert.equal(v.format, 'depth32float');
  assert.equal(v.dimension, '2d-array');
  assert.equal(mgr.getStats().floatDepthTwinsCreated, 1);

  const enc = gpu.device.createCommandEncoder();
  assert.equal(mgr.refreshPendingTwins(enc), 1);
  // 2 mips x 2 layers, each a depth-only pass with no colour targets.
  assert.equal(enc.passes.length, 4);
  for (const p of enc.passes) {
    assert.equal(p.colorAttachments.length, 0);
    assert.equal(p.depthStencilAttachment.view.format, 'depth32float');
    assert.equal(p.depthStencilAttachment.depthStoreOp, 'store');
    const srcView = p.ops.find((o) => o.op === 'setBindGroup').bg.desc.entries[0].resource;
    assert.equal(srcView.format, 'r32float');
    const pipe = p.ops.find((o) => o.op === 'setPipeline').pipeline;
    assert.equal(pipe.desc.depthStencil.format, 'depth32float');
    assert.equal(pipe.desc.depthStencil.depthCompare, 'always');
    assert.match(pipe.desc.fragment.module.code, /@builtin\(frag_depth\)/);
  }
  assert.deepEqual(gpu.validationErrors, []);

  // Clean twin is not recopied; a write to the source dirties it again.
  assert.equal(mgr.refreshPendingTwins(gpu.device.createCommandEncoder()), 0);
  mgr.markTextureWritten(110);
  assert.equal(mgr.refreshPendingTwins(gpu.device.createCommandEncoder()), 1);
  assert.equal(mgr.getStats().floatDepthTwinCopies, 2);

  assert.equal(mgr.destroyTexture(110), true);
  assert.equal(mgr.getStats().activeDepthTwins, 0);
});

test('End-to-end worker pipeline: r32float colour target bound to a depth-sample slot binds a depth32float twin, not a dummy', () => {
  const gpu = createStrictTwinMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  installTexturePackets(processor);

  const stream = concat(
    createShaderModulePacket(911, SIMPLE_DRAW_VS, 0),
    createShaderModulePacket(912, SIMPLE_DRAW_FS, 1),
    createRenderPipeline2Packet(913, 911, 912, formatCodeOf('rgba8unorm'), 0),
    createTexture2Packet({ id: 120, width: 16, height: 16, format: formatCodeOf('r32float'), usage: 0x04 | 0x10 }),
    createTexture2Packet({ id: 121, width: 16, height: 16, format: formatCodeOf('rgba8unorm'), usage: 0x04 | 0x10 }),
    // binding 0 = sampleType depth (subtype 2), 2d
    bindGroupLayoutPacket(220, [{ binding: 0, visibility: 6, type: 2, subtype: 2, dimension: 2 }]),
    bindGroup2Packet(320, 220, [{ binding: 0, type: 1, id: 120 }]),
    // Pass 1 writes the r32float texture as a colour target (0-draw clear: skips wasted pre-clear twin copy).
    beginRenderPassPacket({ colors: [{ textureId: 120, loadOp: 2, storeOp: 1 }] }),
    endRenderPassPacket(),
    // Pass 2 samples it through the depth slot with a draw -> refreshes twin.
    beginRenderPassPacket({ colors: [{ textureId: 121, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(913),
    setBindGroup2Packet(0, 320),
    drawPacket(),
    endRenderPassPacket(),
    // Pass 3 writes r32float again -> Pass 4 samples it -> second refresh.
    beginRenderPassPacket({ colors: [{ textureId: 120, loadOp: 2, storeOp: 1 }] }),
    endRenderPassPacket(),
    beginRenderPassPacket({ colors: [{ textureId: 121, loadOp: 1, storeOp: 1 }] }),
    setPipelinePacket(913),
    setBindGroup2Packet(0, 320),
    drawPacket(),
    endRenderPassPacket(),
    presentPacket()
  );
  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(handler.telemetry.bindGroupValidationFallbacks, 0, 'zero dummy fallbacks');

  const bg = processor.bindGroups.get(320);
  const desc = handler.bindGroupDescriptors.get(320);
  assert.equal(desc.resources[0].isDummy, false);
  assert.equal(desc.resources[0].isTwinView, true);
  assert.equal(bg.desc.entries[0].resource.format, 'depth32float');

  const stats = processor.getTextureTwinStats();
  assert.equal(stats.floatDepthTwinsCreated, 1);
  // Initial copy at create + recopy after the colour-target write in pass 1.
  assert.equal(stats.floatDepthTwinCopies, 2);
  assert.equal(stats.dirtyCount, 0);
  processor.destroy();
});

test('Auto-layout remap: binds real norm16 & depth twin views when WGSL expects sampleType float', () => {
  const gpu = createStrictTwinMockGpu({ features: ['texture-formats-tier1', 'float32-filterable'] });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  // WGSL compute shader with texture_2d<f32> sampled with filtering sampler (auto-layout sampleType: 'float')
  const wgsl = `
@group(0) @binding(0) var t_norm: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_2d<f32>;
@group(0) @binding(2) var s_lin: sampler;
@compute @workgroup_size(1)
fn cs_main() {
  let a = textureSampleLevel(t_norm, s_lin, vec2f(0.5), 0.0);
  let b = textureSampleLevel(t_depth, s_lin, vec2f(0.5), 0.0);
  _ = a + b;
}
`;
  // Create bind group using an unfilterable-float BGL so the original BG holds raw rg16unorm & depth16unorm views;
  // then auto-layout remap for the compute pipeline (which expects sampleType: 'float') must upgrade BOTH to twins!
  const stream = concat(
    createTexture2Packet({ id: 500, width: 8, height: 8, format: formatCodeOf('rg16unorm'), usage: 0x04 }),
    createTexture2Packet({ id: 501, width: 8, height: 8, format: formatCodeOf('depth16unorm'), usage: 0x04 | 0x10 }),
    makePacket(OPCODES.CREATE_SAMPLER, 20, (dv, o) => {
      dv.setUint32(o + 0, 502, true);
      dv.setUint32(o + 4, 0, true);
      dv.setUint32(o + 8, 0, true);
      dv.setUint32(o + 12, 1, true); // linear
      dv.setUint32(o + 16, 1, true); // linear
    }),
    bindGroupLayoutPacket(510, [
      { binding: 0, visibility: 4, type: 2, subtype: 1, dimension: 2 }, // unfilterable-float
      { binding: 1, visibility: 4, type: 2, subtype: 1, dimension: 2 }, // unfilterable-float
      { binding: 2, visibility: 4, type: 1, subtype: 0 }, // filtering sampler
    ]),
    // Explicit pipeline layout with a mismatched BGL (only binding 0 sampler) forces layout:'auto' remap!
    bindGroupLayoutPacket(511, [
      { binding: 0, visibility: 4, type: 1, subtype: 0 },
    ]),
    pipelineLayoutPacket(515, [511]),
    bindGroup2Packet(520, 510, [
      { binding: 0, type: 1, id: 500 },
      { binding: 1, type: 1, id: 501 },
      { binding: 2, type: 2, id: 502 },
    ]),
    createShaderModulePacket(530, wgsl),
    createComputePipeline2Packet(540, 530, 515),
    setComputePipelinePacket(540),
    setBindGroup2Packet(0, 520),
    dispatchComputePacket(1, 1, 1),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.computePipelineMeta.get(540)?.autoLayoutRemap, true);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors on autoLayoutRemap twins');

  // Verify the remapped compute bind group received REAL rg32float & r32float twin views (0 dummies)!
  const stats = processor.getTextureTwinStats();
  assert.equal(stats.norm16TwinsCreated, 1, 'autoLayoutRemap must create norm16 twin');
  assert.equal(stats.depthTwinsCreated, 1, 'autoLayoutRemap must create depth twin');
  assert.equal(stats.norm16TwinCopies, 1, 'norm16 twin must be refreshed before compute pass');
  assert.equal(stats.depthTwinCopies, 1, 'depth twin must be refreshed before compute pass');

  // Check the bind group actually bound in the compute pass!
  const computePass = gpu.recordedPasses.find((p) => p.kind === 'compute');
  assert.ok(computePass, 'compute pass must have been encoded');
  const setBgOp = computePass.ops.find((o) => o.op === 'setBindGroup');
  assert.ok(setBgOp && setBgOp.bg);
  assert.equal(setBgOp.bg.desc.entries[0].resource.format, 'rg32float');
  assert.equal(setBgOp.bg.desc.entries[1].resource.format, 'r32float');

  processor.destroy();
});

test('Classic Web Worker VM (importScripts) double-load idempotency & Node CommonJS dual compatibility', () => {
  const src = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/wgpu_texture_twins.js'), 'utf8');
  assert.equal(/\bexport\s+(default|const|function|class)\b/.test(src), false, 'must contain zero ES module syntax');

  const sandbox = {
    Map,
    Set,
    Math,
    Number,
    Array,
    Object,
    console,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (rel) => {
    const filePath = path.join(REPO_ROOT, 'web/workers', rel);
    vm.runInContext(fs.readFileSync(filePath, 'utf8'), ctx, { filename: filePath });
  };
  const ctx = vm.createContext(sandbox);

  // Load twice via importScripts — must be idempotent with zero SyntaxError/redeclaration errors.
  sandbox.importScripts('./wgpu_texture_twins.js');
  const firstExport = sandbox.PlayGta6WgpuTextureTwins;
  assert.ok(firstExport && typeof firstExport.TextureTwinManager === 'function');

  sandbox.importScripts('./wgpu_texture_twins.js');
  assert.equal(sandbox.PlayGta6WgpuTextureTwins, firstExport, 'double-load must return identical frozen export');
  assert.equal(firstExport.isNorm16Format('rg16unorm'), true);
  assert.equal(firstExport.isDepthFormat('depth16unorm'), true);
  assert.equal(firstExport.norm16Components('rgba16snorm'), 4);
});
