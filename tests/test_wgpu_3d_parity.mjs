import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const wgpuMod = require('../web/workers/wgpu_worker.js');
const rsMod = require('../web/workers/render_state_packets.js');
const tpMod = require('../web/workers/texture_packets.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');

const {
  WgpuCommandProcessor,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_DIMENSION,
  SHADER_STAGE,
  PRIMITIVE_TOPOLOGY,
  BIND_RESOURCE_TYPE,
} = wgpuMod;

const {
  installRenderStatePackets,
  V2_OPCODES,
  TEXTURE_FORMAT_NAMES: V2_TEXTURE_FORMAT_NAMES,
} = rsMod;

const { installTexturePackets } = tpMod;

const {
  normalizeTextureDescriptorStandalone,
  validateCopyTextureRegion,
} = resourceOpsMod;

const {
  BUFFER_USAGE_INDIRECT,
  INDIRECT_DRAW_BYTES,
  INDIRECT_DRAW_INDEXED_BYTES,
  INDIRECT_DISPATCH_BYTES,
  validateIndirectBufferCommand,
  validateBindGroupSlotAndOffsets,
} = passDispatchMod;

function v2FormatCode(name) {
  const idx = V2_TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown v2 format ${name}`);
  return idx;
}

class PacketBuilder {
  constructor() {
    this.chunks = [];
  }

  packet(opcode, payload = new Uint8Array(0)) {
    const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
    const out = new Uint8Array(8 + bytes.byteLength);
    const view = new DataView(out.buffer);
    view.setUint16(0, opcode, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, bytes.byteLength, true);
    out.set(bytes, 8);
    this.chunks.push(out);
    return this;
  }

  beginFrame() {
    return this.packet(OPCODES.BEGIN_FRAME);
  }

  present() {
    return this.packet(OPCODES.PRESENT);
  }

  destroyResource(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id >>> 0, true);
    return this.packet(OPCODES.DESTROY_RESOURCE, new Uint8Array(buf));
  }

  createBuffer(id, usage, size) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, usage >>> 0, true);
    v.setBigUint64(8, BigInt(size), true);
    return this.packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
  }

  createTexture2({
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    sampleCount = 1,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension = TEXTURE_DIMENSION.DIM_2D,
    format = 'rgba8unorm',
    viewFormats = [],
  }) {
    const buf = new ArrayBuffer(40);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, width >>> 0, true);
    v.setUint32(8, height >>> 0, true);
    v.setUint32(12, depthOrLayers >>> 0, true);
    v.setUint32(16, mipLevels >>> 0, true);
    v.setUint32(20, sampleCount >>> 0, true);
    v.setUint32(24, usage >>> 0, true);
    v.setUint8(28, dimension & 0xff);
    v.setUint8(29, typeof format === 'number' ? format : v2FormatCode(format));
    v.setUint8(30, viewFormats.length);
    v.setUint8(31, 0);
    for (let i = 0; i < Math.min(8, viewFormats.length); i += 1) {
      v.setUint8(
        32 + i,
        typeof viewFormats[i] === 'number' ? viewFormats[i] : v2FormatCode(viewFormats[i])
      );
    }
    return this.packet(OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
  }

  writeTexture({
    textureId,
    mipLevel = 0,
    originX = 0,
    originY = 0,
    originZ = 0,
    width,
    height,
    depthOrLayers = 1,
    bytesPerRow = 0,
    rowsPerImage = 0,
    bytes,
  }) {
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const buf = new ArrayBuffer(48 + data.byteLength);
    const v = new DataView(buf);
    v.setUint32(0, textureId >>> 0, true);
    v.setUint32(4, mipLevel >>> 0, true);
    v.setUint32(8, originX >>> 0, true);
    v.setUint32(12, originY >>> 0, true);
    v.setUint32(16, originZ >>> 0, true);
    v.setUint32(20, width >>> 0, true);
    v.setUint32(24, height >>> 0, true);
    v.setUint32(28, depthOrLayers >>> 0, true);
    v.setUint32(32, bytesPerRow >>> 0, true);
    v.setUint32(36, rowsPerImage >>> 0, true);
    v.setUint32(40, data.byteLength >>> 0, true);
    v.setUint32(44, 0, true);
    new Uint8Array(buf, 48).set(data);
    return this.packet(OPCODES.WRITE_TEXTURE, new Uint8Array(buf));
  }

  copyTexture({
    dstId,
    srcId,
    dstMip = 0,
    srcMip = 0,
    dstX = 0,
    dstY = 0,
    dstZ = 0,
    srcX = 0,
    srcY = 0,
    srcZ = 0,
    width,
    height,
    depthOrLayers = 1,
    reserved = 0,
  }) {
    const buf = new ArrayBuffer(56);
    const v = new DataView(buf);
    v.setUint32(0, dstId >>> 0, true);
    v.setUint32(4, srcId >>> 0, true);
    v.setUint32(8, dstMip >>> 0, true);
    v.setUint32(12, srcMip >>> 0, true);
    v.setUint32(16, dstX >>> 0, true);
    v.setUint32(20, dstY >>> 0, true);
    v.setUint32(24, dstZ >>> 0, true);
    v.setUint32(28, srcX >>> 0, true);
    v.setUint32(32, srcY >>> 0, true);
    v.setUint32(36, srcZ >>> 0, true);
    v.setUint32(40, width >>> 0, true);
    v.setUint32(44, height >>> 0, true);
    v.setUint32(48, depthOrLayers >>> 0, true);
    v.setUint32(52, reserved >>> 0, true);
    return this.packet(OPCODE_COPY_TEXTURE, new Uint8Array(buf));
  }

  createShaderModule(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const buf = new ArrayBuffer(16 + enc.byteLength);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, stage >>> 0, true);
    v.setUint32(8, enc.byteLength >>> 0, true);
    v.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(enc);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
  }

  createRenderPipeline(id, vsId, fsId = 0, vertexStride = 0, topology = PRIMITIVE_TOPOLOGY.TRIANGLE_LIST) {
    const buf = new ArrayBuffer(24);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, vsId >>> 0, true);
    v.setUint32(8, fsId >>> 0, true);
    v.setUint32(12, vertexStride >>> 0, true);
    v.setUint32(16, topology >>> 0, true);
    v.setUint32(20, 0, true);
    return this.packet(OPCODES.CREATE_RENDER_PIPELINE, new Uint8Array(buf));
  }

  createComputePipeline(id, csId) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, csId >>> 0, true);
    return this.packet(OPCODES.CREATE_COMPUTE_PIPELINE, new Uint8Array(buf));
  }

  createBindGroupLayout(id, entries) {
    // Header: 24B { id, count, flags, reserved, content_id(u64) } + count * 24B entry
    const buf = new ArrayBuffer(24 + entries.length * 24);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, entries.length >>> 0, true);
    v.setUint32(8, 0, true);
    v.setUint32(12, 0, true);
    v.setBigUint64(16, 0n, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const o = 24 + i * 24;
      v.setUint32(o + 0, e.binding >>> 0, true);
      v.setUint32(o + 4, (e.visibility ?? 0x7) >>> 0, true);
      v.setUint8(o + 8, e.kind & 0xff); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
      v.setUint8(o + 9, (e.subtype ?? 0) & 0xff); // buffer: 0=uniform,1=storage,2=read-only-storage
      v.setUint8(o + 10, (e.dimension ?? 0) & 0xff);
      v.setUint8(o + 11, (e.flags ?? 0) & 0xff); // bit 0: hasDynamicOffset
      v.setUint8(o + 12, (e.format ?? 0) & 0xff);
      v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
    }
    return this.packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
  }

  createPipelineLayout(id, bglIds) {
    const buf = new ArrayBuffer(24 + bglIds.length * 4);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, bglIds.length >>> 0, true);
    v.setUint32(8, 0, true);
    v.setUint32(12, 0, true);
    v.setBigUint64(16, 0n, true);
    for (let i = 0; i < bglIds.length; i += 1) {
      v.setUint32(24 + i * 4, bglIds[i] >>> 0, true);
    }
    return this.packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
  }

  createComputePipeline2(id, csId, layoutId) {
    const buf = new ArrayBuffer(32);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, csId >>> 0, true);
    v.setUint32(8, layoutId >>> 0, true);
    return this.packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
  }

  createBindGroup(id, pipelineOrBglId, groupIndex, entries) {
    const buf = new ArrayBuffer(16 + entries.length * 32);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, pipelineOrBglId >>> 0, true);
    v.setUint32(8, groupIndex >>> 0, true);
    v.setUint32(12, entries.length >>> 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const o = 16 + i * 32;
      v.setUint32(o + 0, e.binding >>> 0, true);
      v.setUint32(o + 4, e.resourceType >>> 0, true);
      v.setUint32(o + 8, e.resourceId >>> 0, true);
      v.setUint32(o + 12, 0, true);
      v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
      v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
    }
    return this.packet(OPCODES.CREATE_BIND_GROUP, new Uint8Array(buf));
  }

  createBindGroup2(id, layoutId, entries) {
    const buf = new ArrayBuffer(16 + entries.length * 48);
    const v = new DataView(buf);
    v.setUint32(0, id >>> 0, true);
    v.setUint32(4, layoutId >>> 0, true);
    v.setUint32(8, entries.length >>> 0, true);
    v.setUint32(12, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const o = 16 + i * 48;
      v.setUint32(o + 0, e.binding >>> 0, true);
      v.setUint32(o + 4, e.resourceType >>> 0, true);
      v.setUint32(o + 8, e.resourceId >>> 0, true);
      v.setUint32(o + 12, 0, true);
      v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
      v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
    }
    return this.packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
  }

  setBindGroup(groupIndex, bindGroupId) {
    const buf = new ArrayBuffer(8);
    const v = new DataView(buf);
    v.setUint32(0, groupIndex >>> 0, true);
    v.setUint32(4, bindGroupId >>> 0, true);
    return this.packet(OPCODES.SET_BIND_GROUP, new Uint8Array(buf));
  }

  setBindGroup2(groupIndex, bindGroupId, dynamicOffsets = []) {
    const buf = new ArrayBuffer(16 + dynamicOffsets.length * 4);
    const v = new DataView(buf);
    v.setUint32(0, groupIndex >>> 0, true);
    v.setUint32(4, bindGroupId >>> 0, true);
    v.setUint32(8, dynamicOffsets.length >>> 0, true);
    v.setUint32(12, 0, true);
    for (let i = 0; i < dynamicOffsets.length; i += 1) {
      v.setUint32(16 + i * 4, dynamicOffsets[i] >>> 0, true);
    }
    return this.packet(V2_OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
  }

  setPipeline(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id >>> 0, true);
    return this.packet(OPCODES.SET_PIPELINE, new Uint8Array(buf));
  }

  setComputePipeline(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id >>> 0, true);
    return this.packet(OPCODES.SET_COMPUTE_PIPELINE, new Uint8Array(buf));
  }

  draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, vertexCount >>> 0, true);
    v.setUint32(4, instanceCount >>> 0, true);
    v.setUint32(8, firstVertex >>> 0, true);
    v.setUint32(12, firstInstance >>> 0, true);
    return this.packet(OPCODES.DRAW, new Uint8Array(buf));
  }

  drawIndirect(bufferId, offset) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, bufferId >>> 0, true);
    v.setUint32(4, 0, true);
    v.setBigUint64(8, BigInt(offset), true);
    return this.packet(OPCODES.DRAW_INDIRECT, new Uint8Array(buf));
  }

  drawIndexedIndirect(bufferId, offset) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, bufferId >>> 0, true);
    v.setUint32(4, 0, true);
    v.setBigUint64(8, BigInt(offset), true);
    return this.packet(OPCODES.DRAW_INDEXED_INDIRECT, new Uint8Array(buf));
  }

  dispatchCompute(x, y = 1, z = 1) {
    const buf = new ArrayBuffer(12);
    const v = new DataView(buf);
    v.setUint32(0, x >>> 0, true);
    v.setUint32(4, y >>> 0, true);
    v.setUint32(8, z >>> 0, true);
    return this.packet(OPCODES.DISPATCH_COMPUTE, new Uint8Array(buf));
  }

  dispatchIndirect(bufferId, offset) {
    const buf = new ArrayBuffer(16);
    const v = new DataView(buf);
    v.setUint32(0, bufferId >>> 0, true);
    v.setUint32(4, 0, true);
    v.setBigUint64(8, BigInt(offset), true);
    return this.packet(OPCODES.DISPATCH_INDIRECT, new Uint8Array(buf));
  }

  finish() {
    const total = this.chunks.reduce((sum, c) => sum + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }
}

function createStrictMockGpu({ maxBindGroups = 4, features = [] } = {}) {
  let nextHandle = 1;
  const calls = {
    createBuffer: [],
    createTexture: [],
    createView: [],
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createBindGroup: [],
    copyTextureToTexture: [],
    copyBufferToTexture: [],
    writeTexture: [],
    passOps: [],
    submits: 0,
  };

  const makePass = (kind) => ({
    kind,
    setPipeline(p) {
      calls.passOps.push({ op: 'setPipeline', kind, p });
    },
    setBindGroup(slot, bg, dyn) {
      calls.passOps.push({ op: 'setBindGroup', kind, slot, bg, dyn: dyn ? Array.from(dyn) : undefined });
    },
    setVertexBuffer(slot, buf, off, size) {
      calls.passOps.push({ op: 'setVertexBuffer', kind, slot, buf, off, size });
    },
    setIndexBuffer(buf, fmt, off, size) {
      calls.passOps.push({ op: 'setIndexBuffer', kind, buf, fmt, off, size });
    },
    setViewport() {},
    setScissorRect() {},
    setStencilReference() {},
    setBlendConstant() {},
    draw(vc, ic, fv, fi) {
      calls.passOps.push({ op: 'draw', kind, vc, ic, fv, fi });
    },
    drawIndexed(ic, inst, fi, bv, finst) {
      calls.passOps.push({ op: 'drawIndexed', kind, ic, inst, fi, bv, finst });
    },
    drawIndirect(buf, off) {
      calls.passOps.push({ op: 'drawIndirect', kind, buf, off });
    },
    drawIndexedIndirect(buf, off) {
      calls.passOps.push({ op: 'drawIndexedIndirect', kind, buf, off });
    },
    dispatchWorkgroups(x, y, z) {
      calls.passOps.push({ op: 'dispatchWorkgroups', kind, x, y, z });
    },
    dispatchWorkgroupsIndirect(buf, off) {
      calls.passOps.push({ op: 'dispatchWorkgroupsIndirect', kind, buf, off });
    },
    end() {
      calls.passOps.push({ op: 'end', kind });
    },
  });

  const device = {
    features: new Set(features),
    limits: {
      maxBindGroups,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 16,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 8,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxBufferSize: 256 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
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
          buf.destroyed = true;
        },
      };
      calls.createBuffer.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: desc.size?.width || 1,
        height: desc.size?.height || 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format || 'rgba8unorm',
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        viewFormats: desc.viewFormats,
        destroyed: false,
        createView(viewDesc) {
          // Enforce WebGPU 3D view & combined depth-stencil rules so bugs fail loudly!
          if (tex.dimension === '3d' && viewDesc) {
            if (viewDesc.dimension && viewDesc.dimension !== '3d') {
              throw new Error(`invalid 3d view dimension ${viewDesc.dimension}`);
            }
            if (viewDesc.baseArrayLayer !== undefined && viewDesc.baseArrayLayer !== 0) {
              throw new Error(`3d view cannot have baseArrayLayer=${viewDesc.baseArrayLayer}`);
            }
            if (viewDesc.arrayLayerCount !== undefined && viewDesc.arrayLayerCount !== 1) {
              throw new Error(`3d view cannot have arrayLayerCount=${viewDesc.arrayLayerCount}`);
            }
          }
          const view = {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            textureHandle: tex.handle,
            texture: tex,
            viewDesc: viewDesc ? { ...viewDesc } : undefined,
            destroyed: false,
          };
          calls.createView.push({ tex, viewDesc: view.viewDesc, view });
          return view;
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      calls.createTexture.push(tex);
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, entries: desc.entries };
      calls.createBindGroupLayout.push(bgl);
      return bgl;
    },
    createPipelineLayout(desc) {
      const pl = { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
      calls.createPipelineLayout.push(pl);
      return pl;
    },
    createRenderPipeline(desc) {
      const bgls = new Map();
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(idx) {
          if (!bgls.has(idx)) {
            bgls.set(idx, { kind: 'GPUBindGroupLayout', handle: nextHandle++, autoGroup: idx });
          }
          return bgls.get(idx);
        },
      };
    },
    createComputePipeline(desc) {
      const bgls = new Map();
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(idx) {
          if (!bgls.has(idx)) {
            bgls.set(idx, { kind: 'GPUBindGroupLayout', handle: nextHandle++, autoGroup: idx });
          }
          return bgls.get(idx);
        },
      };
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc };
      calls.createBindGroup.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return makePass('render');
        },
        beginComputePass() {
          return makePass('compute');
        },
        copyTextureToTexture(src, dst, size) {
          calls.copyTextureToTexture.push({ src, dst, size });
        },
        copyBufferToTexture(src, dst, size) {
          calls.copyBufferToTexture.push({ src, dst, size });
        },
        copyBufferToBuffer() {},
        finish() {
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        calls.writeTexture.push({ dst, dataLen: data.byteLength, layout, size });
      },
      submit() {
        calls.submits += 1;
      },
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
  };

  const swapTex = device.createTexture({
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    format: 'bgra8unorm',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.COPY_SRC,
    dimension: '2d',
  });
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return swapTex;
    },
  };
  return { device, ctx, calls };
}

// ============================================================================
// 1. Placed-texture LRU eviction + same-ID re-materialization (#2764 / #2767)
// ============================================================================

test('3D parity #1: DestroyResource(id) -> CreateTexture2(id) invalidates EVERY cache across processor, subresource views, bind groups, clear tracker, twins, and extensions', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
    enableAsyncPipelines: false,
    captureValidationErrors: true,
  });
  const rs = installRenderStatePackets(proc);
  installTexturePackets(proc);

  const csCode = '@compute @workgroup_size(1) fn cs_main() {}';

  // Step 1: Create texture id=77 via CreateTexture2 (handled by TexturePackets -> RenderStatePackets),
  // write texels to dirty TextureClearTracker, cache a subresource view, create a bind group referencing id=77,
  // and attach optional depth/norm16 twin entries.
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createShaderModule(1, SHADER_STAGE.COMPUTE, csCode)
      .createComputePipeline(10, 1)
      .createTexture2({
        id: 77,
        width: 64,
        height: 64,
        depthOrLayers: 4,
        mipLevels: 2,
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
      })
      .writeTexture({
        textureId: 77,
        width: 64,
        height: 64,
        depthOrLayers: 1,
        bytesPerRow: 256,
        rowsPerImage: 64,
        bytes: new Uint8Array(64 * 256),
      })
      .createBindGroup(200, 10, 0, [
        { binding: 0, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 77 },
      ])
      .finish()
  );

  const tex1 = proc.textures.get(77);
  const defaultView1 = proc.textureViews.get(77);
  const bg1 = proc.bindGroups.get(200);
  assert.ok(tex1 && defaultView1 && bg1);

  // Cache an additional subresource view in both processor._textureViewCache AND RenderStatePackets._textureViewWeakCache
  const subView1 = proc._createSafeTextureView(
    tex1,
    { dimension: '2d', baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 2, arrayLayerCount: 1 },
    77
  );
  assert.ok(subView1);
  assert.equal(proc._textureViewCache.has(tex1), true);
  // Seed RenderStatePackets._textureViewWeakCache directly as happens during v2 binding
  const rsView1 = rs.getOrCreateTextureView(tex1, null, null, 77);
  assert.ok(rsView1);
  assert.equal(rs._textureViewWeakCache.has(tex1), true);
  const genBefore = rs._textureGenerations.get(77) || 0;

  // Also cache a bind group entry in _bindGroupReuseCache keyed on the subresource view object
  const subLayout = proc.getBindGroupLayout(10, 0);
  const subEntries = [{ binding: 0, resource: subView1 }];
  const subSig = proc._buildBindGroupReuseSignature(subLayout, subEntries);
  assert.ok(subSig);
  proc._storeBindGroupReuseEntry(
    subSig.sigKey,
    { kind: 'GPUBindGroup', fakeSub: true },
    subLayout,
    subSig.entriesSnapshot,
    ['bg:201', ...subSig.objIds.map((o) => `obj:${o}`)]
  );
  assert.ok(proc._bindGroupReuseCache.size >= 2);

  // Attach optional depth/norm16 twin textures to verify cleanup
  const depthTwinTex = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'r32float',
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension: '2d',
  });
  const norm16TwinTex = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba16float',
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension: '2d',
  });
  proc._depthTwins = new Map([[77, depthTwinTex]]);
  proc._norm16Twins = new Map([[77, norm16TwinTex]]);

  // Verify clear tracker saw the texture as dirty before eviction
  assert.notEqual(proc._textureClearTracker.getDirtyMask(77), 0);

  // Step 2: Placed-texture LRU eviction -> DestroyResource(77)
  proc.executeCommandBuffer(new PacketBuilder().destroyResource(77).finish());

  // EVERY cache referencing id=77 must be cleanly invalidated!
  assert.equal(proc.textures.has(77), false, 'textures map must remove evicted id');
  assert.equal(proc.textureViews.has(77), false, 'textureViews map must remove evicted id');
  assert.equal(proc._textureMeta.has(77), false, '_textureMeta must remove evicted id');
  assert.equal(proc._textureObjMeta.has(tex1), false, '_textureObjMeta must remove old GPUTexture');
  assert.equal(proc._textureViewCache.has(tex1), false, '_textureViewCache must evict old GPUTexture');
  assert.equal(proc._bindGroupReuseCache.size, 0, 'ALL bind group reuse cache entries (default + subresource view) must be evicted');
  assert.equal(proc._bindGroupMeta.get(200).entries.length, 0, '_bindGroupMeta must prune destroyed texture view reference');
  assert.equal(proc._textureClearTracker.getDirtyMask(77), 0, 'TextureClearTracker must forget evicted id');
  assert.equal(proc._depthTwins.has(77), false, '_depthTwins must remove evicted id');
  assert.equal(proc._norm16Twins.has(77), false, '_norm16Twins must remove evicted id');
  assert.equal(depthTwinTex.destroyed, true, 'evicted depth twin must be destroyed');
  assert.equal(norm16TwinTex.destroyed, true, 'evicted norm16 twin must be destroyed');
  assert.equal(rs._textureViewWeakCache.has(tex1), false, 'RenderStatePackets._textureViewWeakCache must delete old liveTex');
  assert.ok((rs._textureGenerations.get(77) || 0) > genBefore, 'RenderStatePackets._textureGenerations must strictly bump on DestroyResource');
  assert.equal(proc.getGpuMemoryStats().liveTextureBytes, 0, 'liveTextureBytes must return to 0');

  // Step 3: Re-materialize id=77 with CreateTexture2(77) (different dimensions & format!)
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createTexture2({
        id: 77,
        width: 128,
        height: 128,
        depthOrLayers: 1,
        mipLevels: 1,
        format: 'rgba16float',
        usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
      })
      .createBindGroup(202, 10, 0, [
        { binding: 0, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 77 },
      ])
      .finish()
  );

  const tex2 = proc.textures.get(77);
  const defaultView2 = proc.textureViews.get(77);
  const bg2 = proc.bindGroups.get(202);
  assert.ok(tex2 && defaultView2 && bg2);
  assert.notEqual(tex2, tex1, 're-materialized texture must be a fresh GPUTexture');
  assert.notEqual(defaultView2, defaultView1, 're-materialized view must not reuse destroyed GPUTextureView');
  assert.notEqual(bg2, bg1, 'bind group on re-materialized id must not reuse stale GPUBindGroup');
  assert.equal(proc._textureMeta.get(77).width, 128);
  assert.equal(proc._textureMeta.get(77).format, 'rgba16float');
  assert.equal(proc.getGpuMemoryStats().liveTextureBytes, 128 * 128 * 8);
  assert.equal(proc._textureClearTracker.isClean(77), true, 'freshly re-materialized texture starts clean');
  assert.equal(proc._validationErrorCount, 0);

  proc.destroy();
});

// ============================================================================
// 2. Group-3 bind groups: all 7 non-empty subsets of {rt_arena, ro_pack, st_spill}
//    + maxBindGroups >= 4 + dynamic offsets + overLimits across groups 0..3
// ============================================================================

test('3D parity #2: group-3 bind groups support all 7 non-empty subsets of {rt_arena(16..21), ro_pack(5), st_spill(6)} and enforce maxBindGroups & dynamic offsets', () => {
  // Pure validator tests
  const scratch = { valid: true, reason: null, maxBindGroups: null, badOffsetIndex: -1 };
  assert.equal(validateBindGroupSlotAndOffsets(3, [0, 256], { limits: { maxBindGroups: 4 } }, scratch).valid, true);
  assert.equal(validateBindGroupSlotAndOffsets(4, null, { limits: { maxBindGroups: 4 } }, scratch).valid, false);
  assert.equal(scratch.reason, 'group-index-exceeds-limit');
  assert.equal(validateBindGroupSlotAndOffsets(-1, null, { limits: { maxBindGroups: 4 } }, scratch).valid, false);
  assert.equal(scratch.reason, 'invalid-group-index');
  assert.equal(validateBindGroupSlotAndOffsets(3, [256, -4], { limits: { maxBindGroups: 4 } }, scratch).valid, false);
  assert.equal(scratch.reason, 'invalid-dynamic-offset');
  assert.equal(scratch.badOffsetIndex, 1);

  const gpu = createStrictMockGpu({ maxBindGroups: 4 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
    enableAsyncPipelines: false,
    captureValidationErrors: true,
  });
  installRenderStatePackets(proc);

  const csCode = '@compute @workgroup_size(1) fn cs_main() {}';
  const setup = new PacketBuilder()
    .createShaderModule(1, SHADER_STAGE.COMPUTE, csCode)
    // Buffers for ro_pack (@binding 5), st_spill (@binding 6), rt_arena (@binding 16..21), and group 0 uniform
    .createBuffer(100, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(105, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 4096) // ro_pack
    .createBuffer(106, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 4096) // st_spill
    .createBuffer(116, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 4096) // rt_arena b16
    .createBuffer(117, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 4096) // rt_arena b17
    .createBindGroupLayout(20, [{ binding: 0, visibility: 0x4, kind: 0, subtype: 0, flags: 1 }]) // group 0 dynamic UBO
    .createBindGroup2(30, 20, [{ binding: 0, resourceType: BIND_RESOURCE_TYPE.BUFFER, resourceId: 100, offset: 0, size: 256 }]);
  proc.executeCommandBuffer(setup.finish());

  // Enumerate all 7 non-empty subsets of { rt_arena (bit 0), ro_pack (bit 1), st_spill (bit 2) }
  for (let mask = 1; mask <= 7; mask += 1) {
    const hasRtArena = (mask & 1) !== 0;
    const hasRoPack = (mask & 2) !== 0;
    const hasStSpill = (mask & 4) !== 0;

    const layoutEntries = [];
    const bgEntries = [];
    if (hasRoPack) {
      layoutEntries.push({ binding: 5, visibility: 0x7, kind: 0, subtype: 2 }); // read-only-storage
      bgEntries.push({ binding: 5, resourceType: BIND_RESOURCE_TYPE.BUFFER, resourceId: 105, offset: 0, size: 4096 });
    }
    if (hasStSpill) {
      layoutEntries.push({ binding: 6, visibility: 0x7, kind: 0, subtype: 1 }); // storage
      bgEntries.push({ binding: 6, resourceType: BIND_RESOURCE_TYPE.BUFFER, resourceId: 106, offset: 0, size: 4096 });
    }
    if (hasRtArena) {
      layoutEntries.push({ binding: 16, visibility: 0x7, kind: 0, subtype: 2 });
      layoutEntries.push({ binding: 17, visibility: 0x7, kind: 0, subtype: 2 });
      bgEntries.push({ binding: 16, resourceType: BIND_RESOURCE_TYPE.BUFFER, resourceId: 116, offset: 0, size: 4096 });
      bgEntries.push({ binding: 17, resourceType: BIND_RESOURCE_TYPE.BUFFER, resourceId: 117, offset: 0, size: 4096 });
    }

    const bgl3Id = 300 + mask;
    const plId = 400 + mask;
    const cpId = 500 + mask;
    const bg3Id = 600 + mask;

    const stream = new PacketBuilder()
      .createBindGroupLayout(bgl3Id, layoutEntries)
      .createPipelineLayout(plId, [20, 0, 0, bgl3Id])
      .createComputePipeline2(cpId, 1, plId)
      .createBindGroup2(bg3Id, bgl3Id, bgEntries)
      .beginFrame()
      .setComputePipeline(cpId)
      .setBindGroup2(0, 30, [0])
      .setBindGroup2(3, bg3Id)
      .dispatchCompute(1, 1, 1)
      .present()
      .finish();

    const prevDispatches = proc._computeDispatchCount;
    proc.executeCommandBuffer(stream);
    assert.equal(proc._computeDispatchCount, prevDispatches + 1, `subset mask=${mask} must dispatch cleanly`);
    assert.ok(proc.getBindGroupLayout(cpId, 3), `compute pipeline2 ${cpId} must expose reflected group-3 BGL`);
  }
  assert.equal(proc._validationErrorCount, 0, 'all 7 non-empty group-3 subsets must have zero validation errors');

  // Group index 4 on maxBindGroups=4 device must be rejected without calling pass.setBindGroup(4, ...)
  const beforeOps = gpu.calls.passOps.length;
  proc.executeCommandBuffer(
    new PacketBuilder()
      .beginFrame()
      .setComputePipeline(501)
      .setBindGroup(4, 601)
      .present()
      .finish()
  );
  const invalidSlotCalls = gpu.calls.passOps.slice(beforeOps).filter((op) => op.op === 'setBindGroup' && op.slot === 4);
  assert.equal(invalidSlotCalls.length, 0, 'slot >= maxBindGroups must never reach pass.setBindGroup');
  assert.ok(proc._passDispatch.getGuardStats().bindGroupValidationSkips >= 1);

  // Over-limit bind group at group 3 must skip compute dispatch cleanly (not just group 0!)
  const dispatchesBeforeOverLimit = proc._computeDispatchCount;
  proc._bindGroupMeta.set(999, { id: 999, isV2: true, overLimits: true });
  proc.executeCommandBuffer(
    new PacketBuilder()
      .beginFrame()
      .setComputePipeline(501)
      .setBindGroup(0, 30)
      .setBindGroup(3, 999)
      .dispatchCompute(2, 1, 1)
      .present()
      .finish()
  );
  assert.equal(proc._computeDispatchCount, dispatchesBeforeOverLimit, 'over-limit @group(3) must skip dispatch');
  assert.ok(proc._passDispatch.getGuardStats().overLimitDispatchSkips >= 1);

  proc.destroy();
});

// ============================================================================
// 3. 3D / 2D-array / Cube views, 2D/3D storage_texture, depth/stencil aspect
//    views, WriteTexture, and CopyTextureRegion parity
// ============================================================================

test('3D parity #3: 3D/2D-array/cube views, 2D/3D storage_texture bindings, depth/stencil sampling, and CopyTexture self-copy/3D parity', () => {
  // 3A. Descriptor normalization preserves 3D depth & storage usage while sanitizing invalid combos
  const norm3dStorage = normalizeTextureDescriptorStandalone({
    size: { width: 32, height: 32, depthOrArrayLayers: 16 },
    mipLevelCount: 3,
    sampleCount: 4, // invalid for 3D -> clamped to 1
    format: 'rgba16float',
    usage: TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.TEXTURE_BINDING,
    dimension: '3d',
  });
  assert.equal(norm3dStorage.descriptor.dimension, '3d');
  assert.equal(norm3dStorage.descriptor.size.depthOrArrayLayers, 16);
  assert.equal(norm3dStorage.descriptor.sampleCount, 1);
  assert.notEqual(norm3dStorage.descriptor.usage & TEXTURE_USAGE.STORAGE_BINDING, 0);
  assert.notEqual(norm3dStorage.descriptor.usage & TEXTURE_USAGE.COPY_SRC, 0);

  const normDepthStorage = normalizeTextureDescriptorStandalone({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'depth32float-stencil8',
    usage: TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.RENDER_ATTACHMENT,
    dimension: '2d',
  });
  assert.equal(normDepthStorage.descriptor.usage & TEXTURE_USAGE.STORAGE_BINDING, 0, 'depth/stencil must strip STORAGE_BINDING');

  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
    enableAsyncPipelines: false,
    captureValidationErrors: true,
  });

  // 3B. Create 3D storage texture, 2D cube/array texture, and combined depth24plus-stencil8 texture
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createTexture2({
        id: 1,
        width: 16,
        height: 16,
        depthOrLayers: 8,
        mipLevels: 3,
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
        dimension: TEXTURE_DIMENSION.DIM_3D,
      })
      .createTexture2({
        id: 2,
        width: 32,
        height: 32,
        depthOrLayers: 12,
        mipLevels: 2,
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
        dimension: TEXTURE_DIMENSION.DIM_2D,
      })
      .createTexture2({
        id: 3,
        width: 64,
        height: 64,
        depthOrLayers: 1,
        mipLevels: 1,
        format: 'depth24plus-stencil8',
        usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.RENDER_ATTACHMENT,
        dimension: TEXTURE_DIMENSION.DIM_2D,
      })
      .finish()
  );

  const tex3d = proc.textures.get(1);
  const texArr = proc.textures.get(2);
  const texDS = proc.textures.get(3);
  assert.equal(tex3d.dimension, '3d');
  assert.equal(tex3d.depthOrArrayLayers, 8);

  // 3C. createSafeTextureView on 3D texture must NEVER pass arrayLayerCount > 1 or non-3d dimension
  const v3d = proc._createSafeTextureView(
    tex3d,
    { dimension: '2d-array', baseArrayLayer: 2, arrayLayerCount: 8, usage: TEXTURE_USAGE.STORAGE_BINDING },
    1
  );
  assert.equal(v3d.viewDesc.dimension, '3d');
  assert.equal(v3d.viewDesc.baseArrayLayer, 0);
  assert.equal(v3d.viewDesc.arrayLayerCount, undefined);
  assert.equal(v3d.viewDesc.mipLevelCount, 1, 'storage_texture 3D view must target single mip');

  // 3D. createSafeTextureView on 2D-array/cube textures
  const vCube = proc._createSafeTextureView(texArr, { dimension: 'cube', baseArrayLayer: 0 }, 2);
  assert.equal(vCube.viewDesc.dimension, 'cube');
  assert.equal(vCube.viewDesc.arrayLayerCount, 6);

  const vCubeStorage = proc._createSafeTextureView(
    texArr,
    { dimension: 'cube', usage: TEXTURE_USAGE.STORAGE_BINDING },
    2
  );
  assert.equal(vCubeStorage.viewDesc.dimension, '2d-array', 'cube storage view coerces to 2d-array');
  assert.equal(vCubeStorage.viewDesc.mipLevelCount, 1);

  const v2dSlice = proc._createSafeTextureView(texArr, { dimension: '2d', baseArrayLayer: 3 }, 2);
  assert.equal(v2dSlice.viewDesc.arrayLayerCount, 1, '2d view of multi-layer texture enforces arrayLayerCount=1');

  // 3E. Combined depth-stencil aspect views: depth-only / stencil-only format & aspect parity
  const vDepth = proc._createSafeTextureView(
    texDS,
    { aspect: 'depth-only', format: 'depth24plus-stencil8' },
    3
  );
  assert.equal(vDepth.viewDesc.aspect, 'depth-only');
  assert.equal(vDepth.viewDesc.format, 'depth24plus');

  const vStencil = proc._createSafeTextureView(
    texDS,
    { aspect: 'stencil-only', format: 'depth24plus-stencil8' },
    3
  );
  assert.equal(vStencil.viewDesc.aspect, 'stencil-only');
  assert.equal(vStencil.viewDesc.format, 'stencil8');

  const vInferredStencil = proc._createSafeTextureView(texDS, { format: 'stencil8' }, 3);
  assert.equal(vInferredStencil.viewDesc.aspect, 'stencil-only');

  // 3F. v1 CreateBindGroup with combined depth-stencil & 3D storage_texture selects valid aspect/mip views
  const csCode = '@compute @workgroup_size(1) fn cs_main() {}';
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createShaderModule(50, SHADER_STAGE.COMPUTE, csCode)
      .createComputePipeline(51, 50)
      .finish()
  );
  proc._computePipelineReflectionGroups.set(51, [
    {
      entries: [
        { binding: 0, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 1, texture: { sampleType: 'uint', viewDimension: '2d' } },
        { binding: 2, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' } },
        { binding: 3, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
      ],
    },
  ]);
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createBindGroup(52, 51, 0, [
        { binding: 0, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 3 },
        { binding: 1, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 3 },
        { binding: 2, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 1 },
        { binding: 3, resourceType: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 2 },
      ])
      .finish()
  );
  const bg52 = proc.bindGroups.get(52);
  assert.ok(bg52);
  assert.equal(bg52.desc.entries[0].resource.viewDesc.aspect, 'depth-only');
  assert.equal(bg52.desc.entries[1].resource.viewDesc.aspect, 'stencil-only');
  assert.equal(bg52.desc.entries[2].resource.viewDesc.dimension, '3d');
  assert.equal(bg52.desc.entries[2].resource.viewDesc.mipLevelCount, 1);
  assert.equal(bg52.desc.entries[2].resource.viewDesc.arrayLayerCount, undefined);
  assert.equal(bg52.desc.entries[3].resource.viewDesc.dimension, '2d');
  assert.equal(bg52.desc.entries[3].resource.viewDesc.mipLevelCount, 1);
  assert.equal(bg52.desc.entries[3].resource.viewDesc.arrayLayerCount, 1);

  // 3G. CopyTextureRegion parity: overlapping self-copy rejected, disjoint 2D-array self-copy allowed,
  //     3D depth-slice cross-texture copy allowed, destroyed texture rejected
  const overlap3d = validateCopyTextureRegion(
    { dimension: '3d', format: 'rgba8unorm', width: 16, height: 16, depthOrArrayLayers: 8, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { dimension: '3d', format: 'rgba8unorm', width: 16, height: 16, depthOrArrayLayers: 8, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { srcId: 1, dstId: 1, srcMip: 0, dstMip: 0, srcX: 0, srcY: 0, srcZ: 0, dstX: 0, dstY: 0, dstZ: 4, width: 8, height: 8, depthOrArrayLayers: 2 }
  );
  assert.equal(overlap3d.status, 'invalid');

  const disjoint2dArray = validateCopyTextureRegion(
    { dimension: '2d', format: 'rgba8unorm', width: 32, height: 32, depthOrArrayLayers: 12, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { dimension: '2d', format: 'rgba8unorm', width: 32, height: 32, depthOrArrayLayers: 12, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { srcId: 2, dstId: 2, srcMip: 0, dstMip: 0, srcX: 0, srcY: 0, srcZ: 0, dstX: 0, dstY: 0, dstZ: 4, width: 32, height: 32, depthOrArrayLayers: 2 }
  );
  assert.equal(disjoint2dArray.status, 'valid');

  const overlap2dArray = validateCopyTextureRegion(
    { dimension: '2d', format: 'rgba8unorm', width: 32, height: 32, depthOrArrayLayers: 12, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { dimension: '2d', format: 'rgba8unorm', width: 32, height: 32, depthOrArrayLayers: 12, mipLevelCount: 2, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST },
    { srcId: 2, dstId: 2, srcMip: 0, dstMip: 0, srcX: 0, srcY: 0, srcZ: 1, dstX: 0, dstY: 0, dstZ: 2, width: 32, height: 32, depthOrArrayLayers: 3 }
  );
  assert.equal(overlap2dArray.status, 'invalid');

  // Destroyed texture copy rejected cleanly
  const destroyedCopy = validateCopyTextureRegion(
    { texture: { destroyed: true }, dimension: '2d', format: 'rgba8unorm', width: 8, height: 8, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, usage: TEXTURE_USAGE.COPY_DST },
    { texture: { destroyed: false }, dimension: '2d', format: 'rgba8unorm', width: 8, height: 8, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, usage: TEXTURE_USAGE.COPY_SRC },
    { srcId: 10, dstId: 11, srcMip: 0, dstMip: 0, srcX: 0, srcY: 0, srcZ: 0, dstX: 0, dstY: 0, dstZ: 0, width: 8, height: 8, depthOrArrayLayers: 1 }
  );
  assert.equal(destroyedCopy.status, 'missing');

  proc.destroy();
});

// ============================================================================
// 4. Indirect draw / dispatch validation (alignment, bounds, INDIRECT usage,
//    liveness) across flushPresent and coalesceIntermediatePresent
// ============================================================================

test('3D parity #4: DrawIndirect, DrawIndexedIndirect, and DispatchIndirect validate INDIRECT usage, 4-byte alignment, 16/20/12B bounds, and liveness', () => {
  assert.equal(BUFFER_USAGE_INDIRECT, 0x0100);
  assert.equal(INDIRECT_DRAW_BYTES, 16);
  assert.equal(INDIRECT_DRAW_INDEXED_BYTES, 20);
  assert.equal(INDIRECT_DISPATCH_BYTES, 12);

  // Pure validator checks (with zero-alloc out scratch)
  const out = { valid: true, reason: null, requiredBytes: 0, usage: null, bufferSize: null };
  const validBuf = { size: 32, usage: BUFFER_USAGE.INDIRECT | BUFFER_USAGE.STORAGE, destroyed: false };
  const noIndirectBuf = { size: 64, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, destroyed: false };
  const deadBuf = { size: 64, usage: BUFFER_USAGE.INDIRECT, destroyed: true };

  assert.equal(validateIndirectBufferCommand('drawIndirect', validBuf, 16, null, out).valid, true); // 16 + 16 = 32 exact fit
  assert.equal(validateIndirectBufferCommand('drawIndirect', validBuf, 20, null, out).valid, false); // 20 + 16 = 36 > 32
  assert.equal(out.reason, 'offset-out-of-bounds');
  assert.equal(validateIndirectBufferCommand('drawIndexedIndirect', validBuf, 12, null, out).valid, true); // 12 + 20 = 32 exact fit
  assert.equal(validateIndirectBufferCommand('drawIndexedIndirect', validBuf, 16, null, out).valid, false); // 16 + 20 = 36 > 32
  assert.equal(out.reason, 'offset-out-of-bounds');
  assert.equal(validateIndirectBufferCommand('dispatchIndirect', validBuf, 20, null, out).valid, true); // 20 + 12 = 32 exact fit
  assert.equal(validateIndirectBufferCommand('dispatchIndirect', validBuf, 24, null, out).valid, false); // 24 + 12 = 36 > 32
  assert.equal(out.reason, 'offset-out-of-bounds');
  assert.equal(validateIndirectBufferCommand('drawIndirect', validBuf, 2, null, out).valid, false);
  assert.equal(out.reason, 'unaligned-or-invalid-offset');
  assert.equal(validateIndirectBufferCommand('drawIndirect', noIndirectBuf, 0, null, out).valid, false);
  assert.equal(out.reason, 'missing-indirect-usage');
  assert.equal(validateIndirectBufferCommand('dispatchIndirect', deadBuf, 0, null, out).valid, false);
  assert.equal(out.reason, 'missing-or-destroyed');

  // End-to-end processor test across BOTH flushPresent and coalesceIntermediatePresent
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
    enableAsyncPipelines: false,
    captureValidationErrors: true,
  });

  const vsCode = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const csCode = '@compute @workgroup_size(1) fn cs_main() {}';

  const setup = new PacketBuilder()
    .createShaderModule(1, SHADER_STAGE.VERTEX, vsCode)
    .createShaderModule(2, SHADER_STAGE.COMPUTE, csCode)
    .createRenderPipeline(10, 1, 0, 0)
    .createComputePipeline(20, 2)
    .createBuffer(100, BUFFER_USAGE.INDIRECT | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 32) // valid 32B indirect buffer
    .createBuffer(101, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 64); // MISSING INDIRECT usage
  proc.executeCommandBuffer(setup.finish());

  // Execute 2 frames in one batch with coalescePresents=true:
  // Frame 1 (coalesced): 1 valid dispatchIndirect + 2 invalid dispatchIndirect (unaligned + missing usage)
  // Frame 2 (presented): 1 valid drawIndirect + 1 valid drawIndexedIndirect + 3 invalid draws (unaligned, OOB, missing usage)
  const batch = new PacketBuilder()
    .beginFrame()
    .setComputePipeline(20)
    .dispatchIndirect(100, 20) // valid: 20 + 12 = 32
    .dispatchIndirect(100, 2)  // invalid: unaligned
    .dispatchIndirect(101, 0)  // invalid: missing INDIRECT usage
    .present()
    .beginFrame()
    .setPipeline(10)
    .drawIndirect(100, 16)        // valid: 16 + 16 = 32
    .drawIndexedIndirect(100, 12) // valid: 12 + 20 = 32
    .drawIndirect(100, 2)         // invalid: unaligned
    .drawIndexedIndirect(100, 16) // invalid: 16 + 20 = 36 > 32 (OOB)
    .drawIndirect(101, 0)         // invalid: missing INDIRECT usage
    .present()
    .finish();

  proc.executeCommandBuffer(batch, { coalescePresents: true });

  const indirectDispatches = gpu.calls.passOps.filter((op) => op.op === 'dispatchWorkgroupsIndirect');
  const indirectDraws = gpu.calls.passOps.filter((op) => op.op === 'drawIndirect');
  const indirectIndexedDraws = gpu.calls.passOps.filter((op) => op.op === 'drawIndexedIndirect');

  assert.equal(indirectDispatches.length, 1, 'only the single valid dispatchIndirect should reach WebGPU');
  assert.equal(indirectDispatches[0].off, 20);
  assert.equal(indirectDraws.length, 1, 'only the single valid drawIndirect should reach WebGPU');
  assert.equal(indirectDraws[0].off, 16);
  assert.equal(indirectIndexedDraws.length, 1, 'only the single valid drawIndexedIndirect should reach WebGPU');
  assert.equal(indirectIndexedDraws[0].off, 12);

  const guardStats = proc._passDispatch.getGuardStats();
  assert.equal(guardStats.indirectValidationSkips, 5, 'all 5 invalid indirect calls must be caught and skipped');
  assert.equal(proc._skippedDrawCount, 3, 'all 3 invalid indirect draws must increment skippedDrawCount');
  assert.equal(proc._validationErrorCount, 5, 'all 5 invalid indirect calls must record sanitized validation errors');

  proc.destroy();
});

// ============================================================================
// 5. Classic Web Worker importScripts dual compatibility
// ============================================================================

test('3D parity #5: wgpu_resource_ops.js and wgpu_pass_dispatch.js load cleanly via classic Web Worker importScripts with new exports', () => {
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
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const full = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(full, 'utf8'), ctx, { filename: full });
    }
  };

  ctx.importScripts('./wgpu_resource_ops.js', './wgpu_pass_dispatch.js');
  // Double-load idempotency (classic worker importScripts rule)
  ctx.importScripts('./wgpu_resource_ops.js', './wgpu_pass_dispatch.js');

  assert.equal(typeof ctx.PlayGta6WgpuResourceOps.validateCopyTextureRegion, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch.validateIndirectBufferCommand, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch.validateBindGroupSlotAndOffsets, 'function');
  assert.equal(ctx.PlayGta6WgpuPassDispatch.INDIRECT_DRAW_BYTES, 16);
  assert.equal(ctx.PlayGta6WgpuPassDispatch.INDIRECT_DRAW_INDEXED_BYTES, 20);
  assert.equal(ctx.PlayGta6WgpuPassDispatch.INDIRECT_DISPATCH_BYTES, 12);
});
