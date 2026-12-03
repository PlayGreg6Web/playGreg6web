import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  V2_OPCODES,
} = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');

const SWAPCHAIN_TEXTURE_ID = 0xffffffff;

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

function packet(opcode, payloadBytes = 0, writePayload = null) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writePayload) writePayload(view, 8);
  return new Uint8Array(buf);
}

function createBufferPacket(id, usage, size) {
  return packet(OPCODES.CREATE_BUFFER, 16, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, usage, true);
    v.setBigUint64(o + 8, BigInt(size), true);
  });
}

function writeBufferPacket(id, dstOffset, data) {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  return packet(OPCODES.WRITE_BUFFER, 16 + bytes.byteLength, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, dstOffset, true);
    v.setUint32(o + 8, bytes.byteLength, true);
    new Uint8Array(v.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function destroyResourcePacket(id) {
  return packet(OPCODES.DESTROY_RESOURCE, 4, (v, o) => {
    v.setUint32(o, id, true);
  });
}

function createTexture2Packet(id, { width = 16, height = 16, formatCode = 1, usage = 0x10 | 0x04 | 0x08 | 0x01, sampleCount = 1 } = {}) {
  return packet(V2_OPCODES.CREATE_TEXTURE2, 40, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, width, true);
    v.setUint32(o + 8, height, true);
    v.setUint32(o + 12, 1, true); // depthOrArrayLayers
    v.setUint32(o + 16, 1, true); // mipLevelCount
    v.setUint32(o + 20, sampleCount, true);
    v.setUint32(o + 24, usage, true);
    v.setUint8(o + 28, 1); // dimension 2d
    v.setUint8(o + 29, formatCode); // 1 = rgba8unorm
  });
}

function createShaderPacket(id, stage, code) {
  const encoded = new TextEncoder().encode(code);
  return packet(OPCODES.CREATE_SHADER_MODULE, 16 + encoded.byteLength, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, stage, true);
    v.setUint32(o + 8, encoded.byteLength, true);
    new Uint8Array(v.buffer, o + 16, encoded.byteLength).set(encoded);
  });
}

function createBindGroupLayoutPacket(id, entries) {
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, entries.length, true);
    v.setUint32(o + 8, 0, true);
    v.setBigUint64(o + 16, 0n, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 24 + i * 24;
      v.setUint32(eo, e.binding, true);
      v.setUint32(eo + 4, e.visibility ?? 4, true);
      v.setUint8(eo + 8, e.type ?? 0);
      v.setUint8(eo + 9, e.subtype ?? 0);
      v.setUint8(eo + 10, e.dimension ?? 0);
      v.setUint8(eo + 11, e.hasDynamicOffset ? 1 : 0);
      v.setUint8(eo + 12, e.storageFormat ?? 0);
      v.setUint16(eo + 14, e.bindingArraySize ?? 0, true);
      v.setBigUint64(eo + 16, BigInt(e.minBindingSize ?? 0), true);
    }
  });
}

function createPipelineLayoutPacket(id, groupLayoutIds) {
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + groupLayoutIds.length * 4, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, groupLayoutIds.length, true);
    v.setUint32(o + 8, 0, true);
    v.setBigUint64(o + 16, 0n, true);
    for (let i = 0; i < groupLayoutIds.length; i += 1) {
      v.setUint32(o + 24 + i * 4, groupLayoutIds[i], true);
    }
  });
}

function createBindGroup2Packet(id, layoutId, entries) {
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, layoutId, true);
    v.setUint32(o + 8, entries.length, true);
    v.setUint32(o + 12, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 16 + i * 48;
      v.setUint32(eo, e.binding, true);
      v.setUint32(eo + 4, e.type ?? 0, true);
      v.setUint32(eo + 8, e.id ?? 0, true);
      v.setBigUint64(eo + 16, BigInt(e.offset ?? 0), true);
      v.setBigUint64(eo + 24, BigInt(e.size ?? 0), true);
      if (e.viewFormatCode) v.setUint8(eo + 32, e.viewFormatCode);
      if (e.viewDimCode) v.setUint8(eo + 33, e.viewDimCode);
      if (e.viewAspectCode) v.setUint8(eo + 34, e.viewAspectCode);
    }
  });
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynamicOffsets = []) {
  return packet(V2_OPCODES.SET_BIND_GROUP2, 16 + dynamicOffsets.length * 4, (v, o) => {
    v.setUint32(o, groupIndex, true);
    v.setUint32(o + 4, bindGroupId, true);
    v.setUint32(o + 8, dynamicOffsets.length, true);
    v.setUint32(o + 12, 0, true);
    for (let i = 0; i < dynamicOffsets.length; i += 1) {
      v.setUint32(o + 16 + i * 4, dynamicOffsets[i] >>> 0, true);
    }
  });
}

function createComputePipeline2Packet(id, csId, layoutId) {
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, 32, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, csId, true);
    v.setUint32(o + 8, layoutId, true);
    v.setUint32(o + 12, 0, true);
    v.setBigUint64(o + 16, BigInt(id), true);
  });
}

function buildRenderPipelineKey({ colorFormats = [2], depthFormat = 0, sampleCount = 1 } = {}) {
  const key = new Uint8Array(376);
  const v = new DataView(key.buffer);
  v.setUint32(20, colorFormats.length, true);
  for (let i = 0; i < colorFormats.length; i += 1) {
    key[24 + i * 12] = colorFormats[i];
    key[24 + i * 12 + 1] = 0;
    key[24 + i * 12 + 2] = 0x0f;
  }
  if (depthFormat !== 0) {
    key[120] = depthFormat;
    key[121] = 1;
    key[122] = 2;
  }
  v.setUint32(160, sampleCount, true);
  v.setUint32(164, 0xffffffff, true);
  return key;
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId, keyBytes) {
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, 24 + keyBytes.byteLength, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, vsId, true);
    v.setUint32(o + 8, fsId, true);
    v.setUint32(o + 12, layoutId, true);
    v.setUint32(o + 16, 0, true);
    v.setUint32(o + 20, keyBytes.byteLength, true);
    new Uint8Array(v.buffer, o + 24, keyBytes.byteLength).set(keyBytes);
  });
}

function beginRenderPassPacket({ colors = [], depthStencil = null } = {}) {
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, 368, (v, o) => {
    v.setUint32(o, colors.length, true);
    for (let i = 0; i < colors.length; i += 1) {
      const c = colors[i];
      if (!c) continue;
      const co = o + 8 + 40 * i;
      v.setUint32(co, c.textureId, true);
      v.setUint8(co + 4, c.loadOp ?? 2);
      v.setUint8(co + 5, c.storeOp ?? 1);
      const cv = c.clearValue || [0, 0, 0, 1];
      v.setFloat32(co + 24, cv[0], true);
      v.setFloat32(co + 28, cv[1], true);
      v.setFloat32(co + 32, cv[2], true);
      v.setFloat32(co + 36, cv[3], true);
    }
    if (depthStencil) {
      const d = depthStencil;
      const dOff = o + 328;
      v.setUint32(dOff, d.textureId, true);
      v.setUint8(dOff + 4, d.depthLoadOp ?? 2);
      v.setUint8(dOff + 5, d.depthStoreOp ?? 1);
      v.setFloat32(dOff + 8, d.depthClearValue ?? 1.0, true);
    }
  });
}

function setPipelinePacket(id) {
  return packet(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, id, true));
}

function setComputePipelinePacket(id) {
  return packet(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, id, true));
}

function dispatchComputePacket(x, y, z) {
  return packet(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
    v.setUint32(o, x, true);
    v.setUint32(o + 4, y, true);
    v.setUint32(o + 8, z, true);
  });
}

function dispatchIndirectPacket(bufferId, offset) {
  return packet(V2_OPCODES.DISPATCH_INDIRECT, 12, (v, o) => {
    v.setUint32(o, bufferId, true);
    v.setBigUint64(o + 4, BigInt(offset), true);
  });
}

function drawPacket(vertexCount = 3, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  return packet(OPCODES.DRAW, 16, (v, o) => {
    v.setUint32(o, vertexCount, true);
    v.setUint32(o + 4, instanceCount, true);
    v.setUint32(o + 8, firstVertex, true);
    v.setUint32(o + 12, firstInstance, true);
  });
}

function createStrictMockWebGpu(opts = {}) {
  const events = [];
  const createdBindGroups = [];
  const bufferCopies = [];
  const bufferWrites = [];
  const validationErrors = [];
  let nextObjId = 1;

  const swapchainTex = {
    kind: 'GPUTexture',
    format: opts.swapchainFormat || 'bgra8unorm',
    width: 1280,
    height: 720,
    sampleCount: 1,
    createView() {
      return { kind: 'GPUTextureView', texture: swapchainTex, format: swapchainTex.format };
    },
  };

  function makeAutoBgl(pipeline, groupIndex) {
    return {
      kind: 'GPUBindGroupLayout',
      isAuto: true,
      ownerPipeline: pipeline,
      groupIndex,
      id: nextObjId++,
    };
  }

  const device = {
    limits: {
      maxBindGroups: 4,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    features: new Set(Array.isArray(opts.features) ? opts.features : []),
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        id: nextObjId++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      events.push({ op: 'createBuffer', buffer: buf, size: desc.size, usage: desc.usage });
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        id: nextObjId++,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        sampleCount: desc.sampleCount || 1,
        width: desc.size?.width || 1,
        height: desc.size?.height || 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || 1,
        desc,
        destroyed: false,
        createView(vd = {}) {
          return {
            kind: 'GPUTextureView',
            id: nextObjId++,
            texture: tex,
            format: vd.format || tex.format,
            viewDesc: vd,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', id: nextObjId++, desc };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', id: nextObjId++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        id: nextObjId++,
        isAuto: false,
        entries: desc.entries || [],
        desc,
      };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', id: nextObjId++, bindGroupLayouts: desc.bindGroupLayouts || [], desc };
    },
    createBindGroup(desc) {
      // Strictly validate minBindingSize when layout.entries declares one
      const layout = desc.layout;
      if (layout && Array.isArray(layout.entries)) {
        for (const entry of desc.entries || []) {
          const le = layout.entries.find((x) => x.binding === entry.binding);
          if (le && le.buffer && le.buffer.minBindingSize > 0 && entry.resource && entry.resource.buffer) {
            const off = entry.resource.offset || 0;
            const boundSize =
              typeof entry.resource.size === 'number'
                ? entry.resource.size
                : entry.resource.buffer.size - off;
            if (boundSize < le.buffer.minBindingSize) {
              const msg = `Binding size (${boundSize}) of [Buffer] is smaller than the minimum binding size (${le.buffer.minBindingSize})`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
          }
          if (le && le.texture && entry.resource && entry.resource.kind === 'GPUTextureView') {
            const expectedSampleType = le.texture.sampleType || 'float';
            const texFmt = (entry.resource.texture && entry.resource.texture.format) || entry.resource.format || '';
            const aspect = (entry.resource.viewDesc && entry.resource.viewDesc.aspect) || 'all';
            const isStencil = texFmt === 'stencil8' || (texFmt.endsWith('-stencil8') && aspect === 'stencil-only');
            const isDepth =
              !isStencil &&
              (texFmt === 'depth16unorm' ||
                texFmt === 'depth24plus' ||
                texFmt === 'depth24plus-stencil8' ||
                texFmt === 'depth32float' ||
                texFmt === 'depth32float-stencil8');
            if (expectedSampleType === 'float' && isStencil) {
              const msg = `None of the supported sample types (Uint) of [Texture (${texFmt})] match the expected sample types (Float) while validating ${desc.label || 'BindGroup'} entries[${entry.binding}]`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
            if (expectedSampleType === 'float' && isDepth) {
              const msg = `None of the supported sample types (Depth) of [Texture (${texFmt})] match the expected sample types (Float) while validating ${desc.label || 'BindGroup'} entries[${entry.binding}]`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
          }
        }
      }
      const bg = { kind: 'GPUBindGroup', id: nextObjId++, desc, layout: desc.layout };
      createdBindGroups.push(bg);
      return bg;
    },
    createComputePipeline(desc) {
      const pipe = {
        kind: 'GPUComputePipeline',
        id: nextObjId++,
        layout: desc.layout,
        desc,
        _autoBgls: new Map(),
        getBindGroupLayout(groupIndex) {
          if (opts.throwAutoBglGroups && opts.throwAutoBglGroups.has(groupIndex)) {
            throw new Error(`OperationError: bind group layout index ${groupIndex} out of range`);
          }
          if (!this._autoBgls.has(groupIndex)) {
            this._autoBgls.set(groupIndex, makeAutoBgl(this, groupIndex));
          }
          return this._autoBgls.get(groupIndex);
        },
      };
      return pipe;
    },
    createRenderPipeline(desc) {
      const pipe = {
        kind: 'GPURenderPipeline',
        id: nextObjId++,
        layout: desc.layout,
        desc,
        _autoBgls: new Map(),
        getBindGroupLayout(groupIndex) {
          if (opts.throwAutoBglGroups && opts.throwAutoBglGroups.has(groupIndex)) {
            throw new Error(`OperationError: bind group layout index ${groupIndex} out of range`);
          }
          if (!this._autoBgls.has(groupIndex)) {
            this._autoBgls.set(groupIndex, makeAutoBgl(this, groupIndex));
          }
          return this._autoBgls.get(groupIndex);
        },
      };
      return pipe;
    },
    createCommandEncoder() {
      const encoder = {
        kind: 'GPUCommandEncoder',
        id: nextObjId++,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          if (typeof src.usage === 'number' && (src.usage & 0x04) === 0) {
            const msg = 'Source buffer lacks COPY_SRC usage';
            validationErrors.push(msg);
            throw new Error(msg);
          }
          bufferCopies.push({ src, srcOff, dst, dstOff, size });
          events.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
        },
        beginComputePass() {
          events.push({ op: 'beginComputePass' });
          let boundPipe = null;
          const boundGroups = new Map();
          return {
            setPipeline(p) {
              boundPipe = p;
              events.push({ op: 'compute.setPipeline', pipeline: p });
            },
            setBindGroup(slot, bg, offsets) {
              boundGroups.set(slot, bg);
              events.push({ op: 'compute.setBindGroup', slot, bg, offsets });
            },
            dispatchWorkgroups(x, y, z) {
              if (!boundPipe) {
                const msg = `No pipeline set. - While encoding [ComputePassEncoder].DispatchWorkgroups(${x}, ${y}, ${z}).`;
                validationErrors.push(msg);
                throw new Error(msg);
              }
              if (boundPipe.layout === 'auto') {
                for (const [slot, bg] of boundGroups.entries()) {
                  if (bg && bg.layout && (!bg.layout.isAuto || bg.layout.ownerPipeline !== boundPipe || bg.layout.groupIndex !== slot)) {
                    const msg = `The current pipeline ([ComputePipeline]) was created with a default layout, and is not compatible with the [BindGroup] set at group index ${slot}`;
                    validationErrors.push(msg);
                    throw new Error(msg);
                  }
                }
              }
              events.push({ op: 'dispatchWorkgroups', x, y, z, pipeline: boundPipe, boundGroups: new Map(boundGroups) });
            },
            dispatchWorkgroupsIndirect(buf, off) {
              if (!boundPipe) {
                const msg = 'No pipeline set. - While encoding [ComputePassEncoder].DispatchWorkgroupsIndirect.';
                validationErrors.push(msg);
                throw new Error(msg);
              }
              events.push({ op: 'dispatchWorkgroupsIndirect', buf, off, pipeline: boundPipe });
            },
            end() {
              events.push({ op: 'endComputePass' });
            },
          };
        },
        beginRenderPass(desc) {
          events.push({ op: 'beginRenderPass', desc });
          let boundPipe = null;
          const boundGroups = new Map();
          return {
            setPipeline(p) {
              boundPipe = p;
              events.push({ op: 'render.setPipeline', pipeline: p });
            },
            setBindGroup(slot, bg, offsets) {
              boundGroups.set(slot, bg);
              events.push({ op: 'render.setBindGroup', slot, bg, offsets });
            },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant() {},
            draw(vc, ic, fv, fi) {
              if (boundPipe && boundPipe.layout === 'auto') {
                for (const [slot, bg] of boundGroups.entries()) {
                  if (bg && bg.layout && (!bg.layout.isAuto || bg.layout.ownerPipeline !== boundPipe || bg.layout.groupIndex !== slot)) {
                    const msg = `Render pipeline default layout incompatible with BindGroup at group index ${slot}`;
                    validationErrors.push(msg);
                    throw new Error(msg);
                  }
                }
              }
              events.push({ op: 'draw', vc, ic, fv, fi, pipeline: boundPipe, boundGroups: new Map(boundGroups) });
            },
            drawIndexed() {
              events.push({ op: 'drawIndexed', pipeline: boundPipe });
            },
            end() {
              events.push({ op: 'endRenderPass' });
            },
          };
        },
        finish() {
          events.push({ op: 'encoder.finish' });
          return { kind: 'GPUCommandBuffer', id: nextObjId++ };
        },
      };
      return encoder;
    },
    queue: {
      writeBuffer(buf, dstOffset, data) {
        const bytes = data instanceof Uint8Array ? data : new Uint8Array(data.buffer || data);
        bufferWrites.push({ buffer: buf, dstOffset, byteLength: bytes.byteLength, bytes: Array.from(bytes) });
      },
      submit() {
        events.push({ op: 'queue.submit' });
      },
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return swapchainTex;
    },
  };

  return { device, ctx, events, createdBindGroups, bufferCopies, bufferWrites, validationErrors };
}

test('1. Undersized uniform (16B < 1328B, no COPY_SRC) & storage (112B < 704B) zero-pad across createBindGroup, auto-layout remap, and rebuildStaleBindGroup', () => {
  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
    enableShadowBufferReplay: true,
  });
  const handler = installRenderStatePackets(proc);

  // Buffer 10: 16B UNIFORM|COPY_DST (0x48, NO COPY_SRC!) — mirrors Chrome Iter 10 seq 15 (16 < 1328)
  // Buffer 11: 112B STORAGE|COPY_DST (0x88 -> promoted with COPY_SRC) — mirrors seq 20 (112 < 704)
  // Buffer 12: 2048B UNIFORM|COPY_DST bound with slice 16B -> must widen in-place to 1328B without zero-pad
  const seed16 = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
  const stream = concat(
    createBufferPacket(10, 0x40 | 0x08, 16),
    writeBufferPacket(10, 0, seed16),
    createBufferPacket(11, 0x80 | 0x08, 112),
    createBufferPacket(12, 0x40 | 0x08, 2048),
    createBindGroupLayoutPacket(20, [
      { binding: 0, visibility: 4, type: 0, subtype: 0, minBindingSize: 1328 }, // uniform min 1328
      { binding: 1, visibility: 4, type: 0, subtype: 1, minBindingSize: 704 },  // storage min 704
      { binding: 2, visibility: 4, type: 0, subtype: 0, minBindingSize: 1328 }, // widen in-place
    ]),
    createBindGroup2Packet(30, 20, [
      { binding: 0, type: 0, id: 10, offset: 0, size: 16 },
      { binding: 1, type: 0, id: 11, offset: 0, size: 112 },
      { binding: 2, type: 0, id: 12, offset: 0, size: 16 },
    ])
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.telemetry.undersizedBufferZeroPads, 2, 'both 16B uniform and 112B storage must zero-pad');

  const bg30 = proc.bindGroups.get(30);
  assert.ok(bg30, 'bind group 30 must succeed');
  const e0 = bg30.desc.entries.find((e) => e.binding === 0).resource;
  const e1 = bg30.desc.entries.find((e) => e.binding === 1).resource;
  const e2 = bg30.desc.entries.find((e) => e.binding === 2).resource;
  assert.notEqual(e0.buffer, proc.buffers.get(10), '16B uniform must use zero-padded buffer');
  assert.equal(e0.buffer.size, 1328, 'padded uniform buffer size aligned up to 16B');
  assert.equal(e0.size, 1328);
  assert.notEqual(e1.buffer, proc.buffers.get(11), '112B storage must use zero-padded buffer');
  assert.equal(e1.buffer.size, 704);
  assert.equal(e1.size, 704);
  // 112B storage had COPY_SRC -> copyBufferToBuffer preserved real 112 bytes
  assert.ok(
    gpu.bufferCopies.some((c) => c.src === proc.buffers.get(11) && c.dst === e1.buffer && c.size === 112),
    '112B storage buffer must copy real bytes into 704B padded buffer'
  );
  // 16B uniform lacked COPY_SRC -> seeded from replayShadows via writeBuffer & live-synced
  assert.ok(
    gpu.bufferWrites.some((w) => w.buffer === e0.buffer && w.dstOffset === 0 && w.byteLength === 16),
    '16B non-COPY_SRC uniform buffer must seed bytes from replayShadows into padded twin'
  );
  // 2048B buffer widened in-place to 1328B without zero-pad copy
  assert.equal(e2.buffer, proc.buffers.get(12), '2048B buffer must widen in-place without copy');
  assert.equal(e2.size, 1328);

  // Subsequent WriteBuffer to buffer 10 mirrors live into the zero-padded twin
  const updateBytes = new Uint8Array([42, 43, 44, 45]);
  proc.executeCommandBuffer(writeBufferPacket(10, 4, updateBytes));
  assert.ok(
    gpu.bufferWrites.some((w) => w.buffer === e0.buffer && w.dstOffset === 4 && w.bytes[0] === 42),
    'WriteBuffer to non-COPY_SRC uniform buffer must mirror into padded twin'
  );

  // Path 3: rebuildStaleBindGroupForSetBindGroup when buffer 10 is recreated at 16B (< 1328B)
  const padsBeforeRebuild = handler.telemetry.undersizedBufferZeroPads;
  const oldBuf10 = proc.buffers.get(10);
  oldBuf10.destroy();
  const recreatedBuf10 = gpu.device.createBuffer({ size: 16, usage: 0x40 | 0x08 });
  proc.buffers.set(10, recreatedBuf10);
  // Force direct descriptor-backed rebuild (bypass replay log) to verify rebuildStaleBindGroupForSetBindGroup
  const prevRecovery = proc._deviceRecovery;
  proc._deviceRecovery = null;
  try {
    const desc30 = handler.bindGroupDescriptors.get(30);
    assert.ok(desc30, 'bindGroupDescriptor 30 must exist for stale rebuild');
    const rebuilt = bindGroupCodec.rebuildStaleBindGroupForSetBindGroup(handler, 30, desc30);
    assert.ok(rebuilt && rebuilt.bindGroup, 'stale bind group rebuild must succeed');
    const rebuiltE0 = rebuilt.bindGroup.desc.entries.find((e) => e.binding === 0).resource;
    assert.ok(rebuiltE0.size >= 1328 && rebuiltE0.buffer.size >= 1328, 'rebuilt entry must satisfy minBindingSize 1328');
    assert.equal(handler.telemetry.undersizedBufferZeroPads, padsBeforeRebuild + 1);
  } finally {
    proc._deviceRecovery = prevRecovery;
  }

  // Path 2: Auto-layout compute remap with 16B uniform (minBindingSize 1328) & 112B storage (minBindingSize 704)
  const csWgsl = `
    struct BigCb { data: array<vec4<f32>, 83>, };
    struct BigSt { vals: array<vec4<u32>, 44>, };
    @group(0) @binding(0) var<uniform> cb0: BigCb;
    @group(0) @binding(1) var<storage, read_write> st0: BigSt;
    @compute @workgroup_size(1) fn cs_main() { st0.vals[0] = bitcast<vec4<u32>>(cb0.data[0]); }
  `;
  const padsBeforeRemap = handler.telemetry.undersizedBufferZeroPads;
  proc.executeCommandBuffer(
    concat(
      createShaderPacket(40, 2, csWgsl),
      createBindGroupLayoutPacket(41, [
        { binding: 7, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 },
        { binding: 8, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
      ]),
      createPipelineLayoutPacket(42, [41]),
      createBindGroup2Packet(43, 41, [
        { binding: 7, type: 0, id: 10, offset: 0, size: 16 },
        { binding: 8, type: 0, id: 11, offset: 0, size: 112 },
      ]),
      createComputePipeline2Packet(44, 40, 42),
      packet(OPCODES.BEGIN_FRAME),
      setComputePipelinePacket(44),
      setBindGroup2Packet(0, 43),
      dispatchComputePacket(1, 1, 1),
      packet(OPCODES.PRESENT)
    )
  );
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.ok(
    handler.telemetry.undersizedBufferZeroPads >= padsBeforeRemap + 2,
    `auto-layout compute remap must zero-pad both 16B (<1328) and 112B (<704) buffers; got ${handler.telemetry.undersizedBufferZeroPads}`
  );
  const autoBg = gpu.createdBindGroups.find((bg) => bg.layout && bg.layout.isAuto && bg.layout.groupIndex === 0);
  assert.ok(autoBg, 'auto-layout group 0 bind group must be created');
  const autoE0 = autoBg.desc.entries.find((e) => e.binding === 0).resource;
  const autoE1 = autoBg.desc.entries.find((e) => e.binding === 1).resource;
  assert.equal(autoE0.size, 1328);
  assert.equal(autoE1.size, 704);

  handler.destroy();
  proc.destroy();
});

test('2. layout:auto compute & render pipelines remap group 0..3 (including group 3 ro_pack/st_spill) and safely skip unused groups', () => {
  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Compute shader declaring @group(0) AND @group(3) (ro_pack @5 + st_spill @6) — triggers layout:'auto'
  // because explicit layout 200 has mismatched binding 9 in group 0!
  const csGroup3Wgsl = `
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @group(3) @binding(5) var<storage, read> ro_pack: array<vec4<u32>, 4>;
    @group(3) @binding(6) var<storage, read_write> st_spill: array<vec4<u32>, 8>;
    @compute @workgroup_size(1) fn cs_main() { st_spill[0] = ro_pack[0] + bitcast<vec4<u32>>(cb0); }
  `;
  // Second compute shader declaring ONLY @group(0) (no @group(3)) — explicit group 3 bind MUST be skipped!
  const csGroup0OnlyWgsl = `
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @compute @workgroup_size(1) fn cs_main() { let _x = cb0; }
  `;

  const stream = concat(
    createBufferPacket(100, 0x40 | 0x08 | 0x04, 256), // cb0
    createBufferPacket(101, 0x80 | 0x08 | 0x04, 256), // ro_pack
    createBufferPacket(102, 0x80 | 0x08 | 0x04, 256), // st_spill
    createShaderPacket(110, 2, csGroup3Wgsl),
    createShaderPacket(111, 2, csGroup0OnlyWgsl),
    // Group 0 layout intentionally mismatches WGSL (binding 9 vs 0) -> forces layout:'auto'
    createBindGroupLayoutPacket(200, [{ binding: 9, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 }]),
    createBindGroupLayoutPacket(201, []),
    createBindGroupLayoutPacket(202, []),
    createBindGroupLayoutPacket(203, [
      { binding: 5, visibility: 4, type: 0, subtype: 2, minBindingSize: 16 },
      { binding: 6, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(210, [200, 201, 202, 203]),
    createBindGroup2Packet(300, 200, [{ binding: 9, type: 0, id: 100, offset: 0, size: 64 }]),
    createBindGroup2Packet(303, 203, [
      { binding: 5, type: 0, id: 101, offset: 0, size: 64 },
      { binding: 6, type: 0, id: 102, offset: 0, size: 128 },
    ]),
    createComputePipeline2Packet(400, 110, 210),
    createComputePipeline2Packet(401, 111, 210),
    packet(OPCODES.BEGIN_FRAME),
    // Dispatch 1: auto-layout compute WITH @group(3) -> group 3 MUST be remapped against getBindGroupLayout(3)
    setComputePipelinePacket(400),
    setBindGroup2Packet(0, 300),
    setBindGroup2Packet(3, 303),
    dispatchComputePacket(4, 1, 1),
    // Dispatch 2: auto-layout compute WITHOUT @group(3) -> group 3 MUST be skipped cleanly (0 errors!)
    setComputePipelinePacket(401),
    setBindGroup2Packet(0, 300),
    setBindGroup2Packet(3, 303),
    dispatchComputePacket(2, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));

  const dispatches = gpu.events.filter((e) => e.op === 'dispatchWorkgroups');
  assert.equal(dispatches.length, 2, 'both compute dispatches must succeed cleanly');

  // Verify dispatch 1 bound a pipeline-owned auto group 3 with exact bindings 5 -> buf101 and 6 -> buf102
  const d1 = dispatches[0];
  const d1g3 = d1.boundGroups.get(3);
  assert.ok(d1g3, 'group 3 must be bound on auto-layout pipeline declaring @group(3)');
  assert.equal(d1g3.layout.isAuto, true);
  assert.equal(d1g3.layout.ownerPipeline, d1.pipeline);
  assert.equal(d1g3.layout.groupIndex, 3);
  assert.equal(d1g3.desc.entries.find((e) => e.binding === 5).resource.buffer, proc.buffers.get(101));
  assert.equal(d1g3.desc.entries.find((e) => e.binding === 6).resource.buffer, proc.buffers.get(102));

  // Verify dispatch 2 did NOT bind an incompatible explicit group 3
  const d2 = dispatches[1];
  const d2g3SetEvents = gpu.events.filter(
    (e) => e.op === 'compute.setBindGroup' && e.slot === 3 && e.bg && !e.bg.layout.isAuto
  );
  assert.equal(d2g3SetEvents.length, 0, 'explicit-layout group 3 must NEVER be bound on layout:auto compute pipeline');
  assert.ok(d2.boundGroups.get(0).layout.ownerPipeline === d2.pipeline);

  // Verify try/catch when pipeline.getBindGroupLayout(3) throws on an unused/out-of-range group
  const throwingPipe = gpu.device.createComputePipeline({ layout: 'auto', compute: {} });
  throwingPipe.getBindGroupLayout = (g) => {
    if (g === 3) throw new Error('OperationError: group 3 invalid');
    return { isAuto: true, ownerPipeline: throwingPipe, groupIndex: g };
  };
  const throwRes = bindGroupCodec.remapComputeBindGroupForAutoLayout(
    handler,
    999,
    throwingPipe,
    3,
    null,
    303,
    handler.bindGroupDescriptors.get(303),
    null
  );
  assert.equal(throwRes.status, 'empty');
  assert.equal(throwRes.bindGroup, null);

  handler.destroy();
  proc.destroy();
});

test('3. No-pipeline-set guard strictly skips DispatchWorkgroups & DispatchWorkgroupsIndirect when no valid compute pipeline is set', () => {
  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const csWgsl = `@compute @workgroup_size(1) fn cs_main() {}`;
  const indirectBufBytes = new Uint8Array(16);
  new DataView(indirectBufBytes.buffer).setUint32(0, 1, true);
  new DataView(indirectBufBytes.buffer).setUint32(4, 1, true);
  new DataView(indirectBufBytes.buffer).setUint32(8, 1, true);

  const stream = concat(
    createShaderPacket(10, 2, csWgsl),
    createBufferPacket(11, 0x0100 | 0x0008, 16), // INDIRECT | COPY_DST
    writeBufferPacket(11, 0, indirectBufBytes),
    createComputePipeline2Packet(20, 10, 0),
    packet(OPCODES.BEGIN_FRAME),
    // (a) Dispatch with NO preceding SetComputePipeline (mirrors Chrome Iter 10 seq 18, 19)
    dispatchComputePacket(16, 16, 1),
    dispatchIndirectPacket(11, 0),
    // (b) Valid SetComputePipeline -> Dispatch succeeds
    setComputePipelinePacket(20),
    dispatchComputePacket(4, 4, 1),
    // (c) Switch to missing compute pipeline -> _computePassHasPipeline resets to false -> Dispatch skipped!
    setComputePipelinePacket(9999),
    dispatchComputePacket(8, 8, 1),
    dispatchIndirectPacket(11, 0),
    // (d) Valid SetComputePipeline -> Render pass ends compute pass -> Dispatch without re-setting pipeline skipped!
    setComputePipelinePacket(20),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    packet(V2_OPCODES.END_RENDER_PASS),
    dispatchComputePacket(2, 2, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  const dispatches = gpu.events.filter((e) => e.op === 'dispatchWorkgroups');
  const indDispatches = gpu.events.filter((e) => e.op === 'dispatchWorkgroupsIndirect');
  assert.equal(dispatches.length, 1, 'only the single dispatch with a valid active compute pipeline may execute');
  assert.equal(dispatches[0].x, 4);
  assert.equal(indDispatches.length, 0, 'indirect dispatches without an active compute pipeline must be skipped');
  assert.ok(proc._passDispatch.getGuardStats().noPipelineDispatchSkips >= 2);

  handler.destroy();
  proc.destroy();
});

test('4. Normalized bindGroupDescriptors metadata + PassAliasResolver lifecycle & compute/render alias resolution hooks', () => {
  const lifecycle = [];
  const aliasCalls = [];
  const postMergeCalls = [];
  const mockRemappedBg = { kind: 'GPUBindGroup', isAliasRemapped: true };
  const mockMerges = [{ kind: 'buffer-copy-back', bytes: 256 }];

  class MockPassAliasResolver {
    constructor(device) {
      lifecycle.push({ op: 'construct', device });
    }
    setDevice(dev) {
      lifecycle.push({ op: 'setDevice', device: dev });
    }
    endFrame() {
      lifecycle.push({ op: 'endFrame' });
    }
    onDeviceLost() {
      lifecycle.push({ op: 'onDeviceLost' });
    }
    destroy() {
      lifecycle.push({ op: 'destroy' });
    }
    resolvePassAliases(encoder, activeGroupDescs, dynamicOffsetsByGroup) {
      aliasCalls.push({
        encoder,
        groupCount: activeGroupDescs.filter(Boolean).length,
        activeGroupDescs: activeGroupDescs.slice(),
        dynamicOffsetsByGroup: dynamicOffsetsByGroup ? dynamicOffsetsByGroup.slice() : null,
      });
      return {
        remappedBindGroups: new Map([[0, mockRemappedBg]]),
        postPassMerges: mockMerges,
      };
    }
    runPostPassMerges(encoder, merges) {
      postMergeCalls.push({ encoder, merges });
    }
  }

  const prevGlobal = globalThis.PlayGta6WgpuPassAliasResolver;
  globalThis.PlayGta6WgpuPassAliasResolver = { PassAliasResolver: MockPassAliasResolver };
  try {
    const gpu = createStrictMockWebGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);
    assert.ok(proc._passAliasResolver instanceof MockPassAliasResolver);
    assert.equal(lifecycle[0].op, 'construct');

    const csWgsl = `
      @group(0) @binding(0) var<uniform> ro_buf: vec4<f32>;
      @group(0) @binding(1) var<storage, read_write> rw_buf: array<vec4<f32>, 4>;
      @compute @workgroup_size(1) fn cs_main() { rw_buf[0] = ro_buf; }
    `;

    // Bind SAME buffer 500 as both uniform (read-only) and storage (writable) in group 0!
    // Also create a texture 501 (rgba8unorm = code 22) bound as sampled + storage to verify normalized texture metadata.
    const stream = concat(
      createBufferPacket(500, 0x80 | 0x40 | 0x08 | 0x04, 256),
      createTexture2Packet(501, { width: 8, height: 8, formatCode: 22, usage: 0x04 | 0x08 | 0x01 }),
      createShaderPacket(510, 2, csWgsl),
      createBindGroupLayoutPacket(520, [
        { binding: 0, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 }, // uniform
        { binding: 1, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }, // storage (writable)
      ]),
      createPipelineLayoutPacket(521, [520]),
      createBindGroup2Packet(530, 520, [
        { binding: 0, type: 0, id: 500, offset: 0, size: 64 },
        { binding: 1, type: 0, id: 500, offset: 0, size: 64 },
      ]),
      createBindGroupLayoutPacket(522, [
        { binding: 0, visibility: 4, type: 2, subtype: 0 }, // sampled texture
        { binding: 1, visibility: 4, type: 3, subtype: 0, storageFormat: 22 }, // storage texture (rgba8unorm)
      ]),
      createBindGroup2Packet(531, 522, [
        { binding: 0, type: 1, id: 501 },
        { binding: 1, type: 1, id: 501 },
      ]),
      createComputePipeline2Packet(540, 510, 521),
      packet(OPCODES.BEGIN_FRAME),
      setComputePipelinePacket(540),
      setBindGroup2Packet(0, 530),
      dispatchComputePacket(1, 1, 1),
      packet(OPCODES.PRESENT)
    );

    proc.executeCommandBuffer(stream);

    // Check normalized buffer metadata on bindGroupDescriptors
    const desc530 = handler.bindGroupDescriptors.get(530);
    assert.ok(desc530);
    assert.equal(desc530.hasWritableBuffer, true);
    assert.equal(desc530.hasReadOnlyBuffer, true);
    assert.ok(desc530.layout);
    const b0 = desc530.resources.find((r) => r.binding === 0);
    const b1 = desc530.resources.find((r) => r.binding === 1);
    assert.equal(b0.buffer, proc.buffers.get(500));
    assert.equal(b0.offset, 0);
    assert.equal(b0.size, 64);
    assert.equal(b0.isReadOnlyBuffer, true);
    assert.equal(b0.isWritableBuffer, false);
    assert.equal(b0.layout, desc530.layout);
    assert.equal(b1.buffer, proc.buffers.get(500));
    assert.equal(b1.isWritableBuffer, true);
    assert.equal(b1.isReadOnlyBuffer, false);

    // Check normalized texture metadata on bindGroupDescriptors
    const desc531 = handler.bindGroupDescriptors.get(531);
    assert.ok(desc531);
    assert.equal(desc531.hasSampledTexture, true);
    assert.equal(desc531.hasWritableTexture, true);
    const t0 = desc531.resources.find((r) => r.binding === 0);
    const t1 = desc531.resources.find((r) => r.binding === 1);
    assert.equal(t0.texture, proc.textures.get(501));
    assert.equal(t0.textureId, 501);
    assert.ok(t0.viewDesc);
    assert.ok(t0.textureMeta);
    assert.equal(t0.isSampledTexture, true);
    assert.equal(t0.isWritableTexture, false);
    assert.equal(t1.texture, proc.textures.get(501));
    assert.equal(t1.textureId, 501);
    assert.equal(t1.isWritableTexture, true);
    assert.equal(t1.isSampledTexture, false);

    // Verify PassAliasResolver hooks fired around the compute pass & endFrame
    assert.equal(aliasCalls.length, 1, 'resolvePassAliases must be called for aliased compute pass');
    assert.equal(postMergeCalls.length, 1, 'runPostPassMerges must be called right after pass.end()');
    assert.equal(postMergeCalls[0].merges, mockMerges);
    const dispatchEv = gpu.events.find((e) => e.op === 'dispatchWorkgroups');
    assert.equal(dispatchEv.boundGroups.get(0), mockRemappedBg, 'remapped bind group from PassAliasResolver must be bound before dispatch');
    assert.ok(lifecycle.some((l) => l.op === 'endFrame'), 'endFrame must be called on PassAliasResolver');

    // Verify setDevice, onDeviceLost, destroy lifecycle hooks
    const gpu2 = createStrictMockWebGpu();
    proc._resetDeviceResources();
    assert.ok(lifecycle.some((l) => l.op === 'onDeviceLost'));
    proc.rebindDevice(gpu2.device, gpu2.ctx);
    assert.ok(lifecycle.some((l) => l.op === 'setDevice' && l.device === gpu2.device));
    handler.destroy();
    proc.destroy();
    assert.ok(lifecycle.some((l) => l.op === 'destroy'));
  } finally {
    if (prevGlobal === undefined) delete globalThis.PlayGta6WgpuPassAliasResolver;
    else globalThis.PlayGta6WgpuPassAliasResolver = prevGlobal;
  }
});

test('5. Pass-compatible render pipeline hook swaps mismatched pipeline formats and skips draw while pending', () => {
  const gpu = createStrictMockWebGpu({ swapchainFormat: 'bgra8unorm' });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsCode = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  // Create pipeline 600 with rgba8unorm color format (code 1), then render into a bgra8unorm swapchain pass!
  const setup = concat(
    createShaderPacket(601, 0, vsCode),
    createShaderPacket(602, 1, fsCode),
    createRenderPipeline2Packet(600, 601, 602, 0, buildRenderPipelineKey({ colorFormats: [1], depthFormat: 0, sampleCount: 1 }))
  );
  proc.executeCommandBuffer(setup);

  const basePipe = proc.pipelines.get(600);
  const compatPipe = { kind: 'GPURenderPipeline', id: 99999, isPassCompatVariant: true };
  // Annotate pipeline metadata with its original formats
  const meta600 = proc._pipelineMeta.get(600);
  meta600.colorFormats = ['rgba8unorm'];
  meta600.depthFormat = null;
  meta600.sampleCount = 1;

  const compatCalls = [];
  let mode = 'pending';
  const prevCodecGlobal = globalThis.PlayGta6PipelinePacketCodec;
  globalThis.PlayGta6PipelinePacketCodec = {
    ...pipelineCodec,
    getOrCreatePassCompatibleRenderPipeline(
      rsExt,
      pipelineId,
      passColorFormats,
      passDepthFormat = null,
      passSampleCount = 1
    ) {
      compatCalls.push({
        pipelineId,
        colorFormats: Array.isArray(passColorFormats) ? passColorFormats.slice() : [],
        depthFormat: passDepthFormat,
        sampleCount: passSampleCount,
        mode,
      });
      if (mode === 'pending') return { status: 'pending', pipeline: null };
      return { status: 'ok', pipeline: compatPipe };
    },
  };
  try {
    // Frame 1: variant still compiling async -> NEVER bind incompatible basePipe, skip draw!
    proc.executeCommandBuffer(
      concat(
        packet(OPCODES.BEGIN_FRAME),
        beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
        setPipelinePacket(600),
        drawPacket(3, 1, 0, 0),
        packet(V2_OPCODES.END_RENDER_PASS),
        packet(OPCODES.PRESENT)
      )
    );
    assert.ok(compatCalls.length >= 1);
    assert.deepEqual(compatCalls[0].colorFormats, ['bgra8unorm']);
    assert.equal(gpu.events.filter((e) => e.op === 'render.setPipeline' && e.pipeline === basePipe).length, 0, 'must never bind incompatible base pipeline');
    assert.equal(gpu.events.filter((e) => e.op === 'draw').length, 0, 'draw must be skipped while pass-compatible variant is pending');

    // Frame 2: variant ready -> swaps to compatPipe and executes draw!
    mode = 'ready';
    proc.executeCommandBuffer(
      concat(
        packet(OPCODES.BEGIN_FRAME),
        beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
        setPipelinePacket(600),
        drawPacket(3, 1, 0, 0),
        packet(V2_OPCODES.END_RENDER_PASS),
        packet(OPCODES.PRESENT)
      )
    );
    const draws = gpu.events.filter((e) => e.op === 'draw');
    assert.equal(draws.length, 1, 'draw must execute once pass-compatible variant is ready');
    assert.equal(draws[0].pipeline, compatPipe, 'draw must use pass-compatible pipeline variant');
    assert.ok(proc._passDispatch.getGuardStats().passCompatPipelineSwaps >= 1);
  } finally {
    if (prevCodecGlobal === undefined) delete globalThis.PlayGta6PipelinePacketCodec;
    else globalThis.PlayGta6PipelinePacketCodec = prevCodecGlobal;
  }

  handler.destroy();
  proc.destroy();
});

test('6. wgpu_worker.js stays strictly under 10,000 lines and classic Web Worker importScripts loads cleanly without PassAliasResolver', () => {
  const workerPath = path.resolve(process.cwd(), 'web/workers/wgpu_worker.js');
  const lineCount = fs.readFileSync(workerPath, 'utf8').split(/\r?\n/).length;
  assert.ok(lineCount < 10000, `wgpu_worker.js must stay strictly under 10,000 lines (got ${lineCount})`);

  const workerDir = path.resolve(process.cwd(), 'web/workers');
  const loadedScripts = new Set();
  const sandbox = {
    console,
    Math,
    Date,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    DataView,
    ArrayBuffer,
    BigInt,
    Error,
    TypeError,
    RangeError,
    Promise,
    TextEncoder,
    TextDecoder,
    setTimeout,
    clearTimeout,
    performance: { now: () => 0 },
    importScripts(...paths) {
      for (const p of paths) {
        const clean = p.replace(/^\.\//, '');
        const full = path.join(workerDir, clean);
        if (!fs.existsSync(full)) {
          throw new Error(`missing optional script ${clean}`);
        }
        if (loadedScripts.has(full)) continue;
        loadedScripts.add(full);
        vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
      }
    },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts('./wgpu_enum_tables.js', './render_pass_packet_codec.js', './bind_group_packet_codec.js', './wgpu_pass_dispatch.js');
  assert.equal(typeof sandbox.PlayGta6BindGroupPacketCodec.remapBindGroupForAutoLayout, 'function');
  assert.equal(typeof sandbox.PlayGta6BindGroupPacketCodec.remapComputeBindGroupForAutoLayout, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch, 'function');
});

test('7. layout:auto render pipeline remaps group 0 + group 3 and pre-bound group 3 before setComputePipeline is remapped on dispatch', () => {
  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsWgsl = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsGroup3Wgsl = `
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @group(3) @binding(5) var<storage, read> ro_pack: array<vec4<f32>, 4>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return cb0 + ro_pack[0]; }
  `;
  const csGroup3Wgsl = `
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @group(3) @binding(6) var<storage, read_write> st_spill: array<vec4<u32>, 4>;
    @compute @workgroup_size(1) fn cs_main() { st_spill[0] = bitcast<vec4<u32>>(cb0); }
  `;

  const stream = concat(
    createBufferPacket(700, 0x40 | 0x08 | 0x04, 256),
    createBufferPacket(701, 0x80 | 0x08 | 0x04, 256),
    createShaderPacket(710, 0, vsWgsl),
    createShaderPacket(711, 1, fsGroup3Wgsl),
    createShaderPacket(712, 2, csGroup3Wgsl),
    createBindGroupLayoutPacket(720, [{ binding: 9, visibility: 7, type: 0, subtype: 0, minBindingSize: 16 }]),
    createBindGroupLayoutPacket(721, []),
    createBindGroupLayoutPacket(722, []),
    createBindGroupLayoutPacket(723, [
      { binding: 5, visibility: 7, type: 0, subtype: 2, minBindingSize: 16 },
      { binding: 6, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(724, [720, 721, 722, 723]),
    createBindGroup2Packet(730, 720, [{ binding: 9, type: 0, id: 700, offset: 0, size: 64 }]),
    createBindGroup2Packet(733, 723, [
      { binding: 5, type: 0, id: 701, offset: 0, size: 64 },
      { binding: 6, type: 0, id: 701, offset: 0, size: 64 },
    ]),
    createRenderPipeline2Packet(740, 710, 711, 724, buildRenderPipelineKey({ colorFormats: [27] })),
    createComputePipeline2Packet(741, 712, 724),
    packet(OPCODES.BEGIN_FRAME),
    // Render pass with layout:auto pipeline declaring @group(0) + @group(3)
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(740),
    setBindGroup2Packet(0, 730),
    setBindGroup2Packet(3, 733),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // Compute pass with group 3 bound BEFORE setComputePipeline (remapped before dispatch)
    setBindGroup2Packet(3, 733),
    setComputePipelinePacket(741),
    setBindGroup2Packet(0, 730),
    dispatchComputePacket(1, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  const draws = gpu.events.filter((e) => e.op === 'draw');
  assert.equal(draws.length, 1);
  assert.equal(draws[0].boundGroups.get(3).layout.isAuto, true);
  assert.equal(draws[0].boundGroups.get(3).layout.groupIndex, 3);
  assert.equal(draws[0].boundGroups.get(3).layout.ownerPipeline, draws[0].pipeline);

  const dispatches = gpu.events.filter((e) => e.op === 'dispatchWorkgroups');
  assert.equal(dispatches.length, 1);
  assert.equal(dispatches[0].boundGroups.get(3).layout.isAuto, true);
  assert.equal(dispatches[0].boundGroups.get(3).layout.groupIndex, 3);
  assert.equal(dispatches[0].boundGroups.get(3).layout.ownerPipeline, dispatches[0].pipeline);

  handler.destroy();
  proc.destroy();
});

test('8. PassAliasResolver resolves aliased texture before render draw and runs post-pass merges after pass.end()', () => {
  const aliasCalls = [];
  const postMergeCalls = [];
  const remappedRenderBg = { kind: 'GPUBindGroup', isRenderAliasRemapped: true };
  const renderMerges = [{ kind: 'texture-copy-back', textureId: 801 }];

  const mockResolver = {
    resolvePassAliases(encoder, activeGroupDescs) {
      aliasCalls.push({ encoder, activeGroupDescs: activeGroupDescs.slice() });
      return {
        remappedBindGroups: [remappedRenderBg],
        postPassMerges: renderMerges,
      };
    },
    runPostPassMerges(encoder, merges) {
      postMergeCalls.push({ encoder, merges });
    },
    endFrame() {},
    destroy() {},
  };

  const gpu = createStrictMockWebGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
    passAliasResolver: mockResolver,
  });
  const handler = installRenderStatePackets(proc);

  const vsWgsl = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsWgsl = `
    @group(0) @binding(0) var t_in: texture_2d<f32>;
    @group(0) @binding(1) var t_out: texture_storage_2d<rgba8unorm, write>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      let c = textureLoad(t_in, vec2<i32>(0, 0), 0);
      textureStore(t_out, vec2<i32>(0, 0), c);
      return c;
    }
  `;

  const stream = concat(
    createTexture2Packet(801, { width: 8, height: 8, formatCode: 22, usage: 0x04 | 0x08 | 0x01 }),
    createShaderPacket(810, 0, vsWgsl),
    createShaderPacket(811, 1, fsWgsl),
    createBindGroupLayoutPacket(820, [
      { binding: 0, visibility: 2, type: 2, subtype: 0 }, // sampled texture
      { binding: 1, visibility: 2, type: 3, subtype: 0, storageFormat: 22 }, // writable storage texture
    ]),
    createPipelineLayoutPacket(821, [820]),
    createBindGroup2Packet(830, 820, [
      { binding: 0, type: 1, id: 801 },
      { binding: 1, type: 1, id: 801 },
    ]),
    createRenderPipeline2Packet(840, 810, 811, 821, buildRenderPipelineKey({ colorFormats: [27] })),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(840),
    setBindGroup2Packet(0, 830),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(aliasCalls.length, 1, 'resolvePassAliases must fire for aliased render draw');
  assert.equal(postMergeCalls.length, 1, 'runPostPassMerges must fire after render pass.end()');
  assert.equal(postMergeCalls[0].merges, renderMerges);
  const draws = gpu.events.filter((e) => e.op === 'draw');
  assert.equal(draws.length, 1);
  assert.equal(draws[0].boundGroups.get(0), remappedRenderBg);

  handler.destroy();
  proc.destroy();
});

test('9. Real end-to-end integration with PassAliasResolver (buffer RO+RW & RW+RW diff-merge + dynamic offset zeroing) and real getOrCreatePassCompatibleRenderPipeline', () => {
  const { PassAliasResolver } = require('../web/workers/wgpu_pass_alias_resolver.js');
  const gpu = createStrictMockWebGpu({ swapchainFormat: 'bgra8unorm' });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  assert.ok(proc._passAliasResolver instanceof PassAliasResolver, 'real PassAliasResolver must auto-attach');

  // (a) Real PassAliasResolver: same buffer 900 bound as uniform (dynamic offset 256) + writable storage (0..512)
  //     AND a second overlapping writable storage (0..256) -> triggers RO scratch copy + RW twin + post-pass diff-merge!
  const csWgsl = `
    @group(0) @binding(0) var<uniform> ro_cb: vec4<f32>;
    @group(0) @binding(1) var<storage, read_write> rw_a: array<vec4<u32>, 16>;
    @group(0) @binding(2) var<storage, read_write> rw_b: array<vec4<u32>, 16>;
    @compute @workgroup_size(1) fn cs_main() {
      rw_a[0] = bitcast<vec4<u32>>(ro_cb);
      rw_b[1] = rw_a[0];
    }
  `;
  // (b) Real getOrCreatePassCompatibleRenderPipeline: render pipeline 950 created for rgba8unorm (code 1),
  //     then drawn into a bgra8unorm swapchain pass -> compiles a compatible bgra8unorm variant and swaps it in!
  const vsWgsl = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsWgsl = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  const stream = concat(
    createBufferPacket(900, 0x80 | 0x40 | 0x08 | 0x04, 1024),
    createShaderPacket(910, 2, csWgsl),
    createShaderPacket(911, 0, vsWgsl),
    createShaderPacket(912, 1, fsWgsl),
    createBindGroupLayoutPacket(920, [
      { binding: 0, visibility: 4, type: 0, subtype: 0, hasDynamicOffset: true, minBindingSize: 16 },
      { binding: 1, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
      { binding: 2, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(921, [920]),
    createBindGroup2Packet(930, 920, [
      { binding: 0, type: 0, id: 900, offset: 0, size: 64 },
      { binding: 1, type: 0, id: 900, offset: 0, size: 512 },
      { binding: 2, type: 0, id: 900, offset: 0, size: 256 },
    ]),
    createComputePipeline2Packet(940, 910, 921),
    createRenderPipeline2Packet(
      950,
      911,
      912,
      0,
      buildRenderPipelineKey({ colorFormats: [1], depthFormat: 0, sampleCount: 1 })
    ),
    packet(OPCODES.BEGIN_FRAME),
    // Compute pass with real RO+RW and RW+RW aliasing
    setComputePipelinePacket(940),
    setBindGroup2Packet(0, 930, [256]),
    dispatchComputePacket(1, 1, 1),
    // Render pass with format mismatch (pipeline rgba8unorm vs swapchain bgra8unorm)
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(950),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));

  // Verify real PassAliasResolver copied scratch ranges, remapped bind group, zeroed dynamic offset, and ran post-pass merge!
  assert.ok(gpu.bufferCopies.length >= 2, `expected pre-pass scratch buffer copies, got ${gpu.bufferCopies.length}`);
  const computeSetBgEvents = gpu.events.filter((e) => e.op === 'compute.setBindGroup' && e.slot === 0);
  const remappedSetBg = computeSetBgEvents.find((e) => e.bg && e.bg !== proc.bindGroups.get(930));
  assert.ok(remappedSetBg, 'real PassAliasResolver must bind a remapped bind group for aliased buffer 900');
  assert.deepEqual(
    Array.from(remappedSetBg.offsets || []),
    [0],
    'remapped dynamic offset for scratch-swapped binding must be zeroed to [0]'
  );
  const aliasStats = proc._passAliasResolver.getStats();
  assert.ok(aliasStats.roBufferAliases >= 1, 'real PassAliasResolver must record RO buffer alias');
  assert.ok(aliasStats.rwBufferAliases >= 1, 'real PassAliasResolver must record RW overlapping buffer alias');
  assert.ok(aliasStats.postPassMergeDispatches >= 1, 'real PassAliasResolver must dispatch post-pass diff-merge compute kernel');

  // Verify real getOrCreatePassCompatibleRenderPipeline swapped rgba8unorm base pipeline -> bgra8unorm variant!
  const basePipe950 = proc.pipelines.get(950);
  const draws = gpu.events.filter((e) => e.op === 'draw');
  assert.equal(draws.length, 1, 'render draw must execute using the pass-compatible variant');
  assert.notEqual(draws[0].pipeline, basePipe950, 'render draw must use bgra8unorm variant, not rgba8unorm base');
  assert.equal(
    draws[0].pipeline.desc.fragment.targets[0].format,
    'bgra8unorm',
    'swapped variant target format must match swapchain bgra8unorm'
  );
  assert.ok(proc._passDispatch.getGuardStats().passCompatPipelineSwaps >= 1);

  handler.destroy();
  proc.destroy();
});

test('10. Chrome Iter 11 end-to-end: uint dummy fallback, stencil-only r32float twin & r32float depth twin in Float compute slot survive playgta6-pass-alias-bg-g0 rebuild', () => {
  const { PassAliasResolver } = require('../web/workers/wgpu_pass_alias_resolver.js');
  const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');
  const gpu = createStrictMockWebGpu({
    swapchainFormat: 'bgra8unorm',
    features: ['float32-filterable'],
  });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  assert.ok(proc._passAliasResolver instanceof PassAliasResolver);
  if (!proc._textureTwins) {
    proc._textureTwins = new TextureTwinManager(gpu.device);
  }
  handler._textureTwins = proc._textureTwins;

  const csWgsl = `
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @group(0) @binding(1) var t_in: texture_2d<f32>;
    @group(0) @binding(2) var<storage, read_write> rw_out: array<vec4<f32>, 16>;
    @compute @workgroup_size(1) fn cs_main() {
      rw_out[0] = cb0 + textureLoad(t_in, vec2<i32>(0, 0), 0);
    }
  `;

  // Format code 41 = rgba32uint (no float twin -> dummy rgba8unorm);
  // Format code 49 = depth32float-stencil8; viewAspectCode 2 = stencil-only (-> r32float stencil twin), 0 = all (depth-only -> r32float depth twin)
  const stream = concat(
    createBufferPacket(960, 0x80 | 0x40 | 0x08 | 0x04, 1024),
    createTexture2Packet(959, {
      width: 128,
      height: 128,
      formatCode: 41, // rgba32uint
      usage: 0x04 | 0x10 | 0x01,
    }),
    createTexture2Packet(961, {
      width: 128,
      height: 128,
      formatCode: 49, // depth32float-stencil8
      usage: 0x04 | 0x10 | 0x01, // TEXTURE_BINDING | RENDER_ATTACHMENT | COPY_SRC
    }),
    createShaderPacket(962, 2, csWgsl),
    createBindGroupLayoutPacket(963, [
      { binding: 0, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 }, // uniform
      { binding: 1, visibility: 4, type: 2, subtype: 0 }, // texture sampleType: float, 2d
      { binding: 2, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }, // storage (writable)
    ]),
    createPipelineLayoutPacket(964, [963]),
    // Bind group 965: rgba32uint (Uint, no float twin) in Float slot -> dummy rgba8unorm
    createBindGroup2Packet(965, 963, [
      { binding: 0, type: 0, id: 960, offset: 0, size: 64 },
      { binding: 1, type: 1, id: 959 },
      { binding: 2, type: 0, id: 960, offset: 256, size: 512 },
    ]),
    // Bind group 966: Depth32FloatStencil8 with default aspect in Float slot -> r32float depth twin
    createBindGroup2Packet(966, 963, [
      { binding: 0, type: 0, id: 960, offset: 0, size: 64 },
      { binding: 1, type: 1, id: 961 },
      { binding: 2, type: 0, id: 960, offset: 256, size: 512 },
    ]),
    // Bind group 968: Depth32FloatStencil8 with stencil-only aspect in Float slot -> r32float stencil twin
    createBindGroup2Packet(968, 963, [
      { binding: 0, type: 0, id: 960, offset: 0, size: 64 },
      { binding: 1, type: 1, id: 961, viewAspectCode: 2 },
      { binding: 2, type: 0, id: 960, offset: 256, size: 512 },
    ]),
    createComputePipeline2Packet(967, 962, 964),
    packet(OPCODES.BEGIN_FRAME),
    setComputePipelinePacket(967),
    // Dispatch 1: triggers PassAliasResolver rebuild on bind group 965 (dummy fallback at binding 1)
    setBindGroup2Packet(0, 965),
    dispatchComputePacket(1, 1, 1),
    // Dispatch 2: triggers PassAliasResolver rebuild on bind group 966 (r32float depth twin at binding 1)
    setBindGroup2Packet(0, 966),
    dispatchComputePacket(1, 1, 1),
    // Dispatch 3: triggers PassAliasResolver rebuild on bind group 968 (r32float stencil twin at binding 1)
    setBindGroup2Packet(0, 968),
    dispatchComputePacket(1, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));

  // Verify descriptor alias-tracking fields for dummy fallback entry (965)
  const desc965 = handler.bindGroupDescriptors.get(965);
  assert.ok(desc965);
  const dummySlot = desc965.resources.find((r) => r.binding === 1);
  assert.equal(dummySlot.entryUsedDummy, true);
  assert.equal(dummySlot.isSampledTexture, false);
  assert.equal(dummySlot.isWritableTexture, false);
  assert.equal(dummySlot.texture, null);
  assert.equal(dummySlot.textureId, 0);
  assert.equal(dummySlot.planeTextureId, 959, 'planeTextureId must stay intact for auto-layout remapping');
  assert.equal(dummySlot.textureObj, proc.textures.get(959), 'textureObj must stay intact for auto-layout remapping');
  assert.equal(dummySlot.boundResource.format, 'rgba8unorm');

  // Verify descriptor alias-tracking fields for depth twin entry (966)
  const desc966 = handler.bindGroupDescriptors.get(966);
  assert.ok(desc966);
  const twinSlot = desc966.resources.find((r) => r.binding === 1);
  assert.equal(twinSlot.isTwinView, true);
  assert.equal(twinSlot.isSampledTexture, false);
  assert.equal(twinSlot.isWritableTexture, false);
  assert.equal(twinSlot.texture, null);
  assert.equal(twinSlot.textureId, 0);
  assert.equal(twinSlot.planeTextureId, 961);
  assert.equal(twinSlot.textureObj, proc.textures.get(961));
  assert.equal(twinSlot.boundResource.format, 'r32float');

  // Verify descriptor alias-tracking fields for stencil-only twin entry (968)
  const desc968 = handler.bindGroupDescriptors.get(968);
  assert.ok(desc968);
  const stencilTwinSlot = desc968.resources.find((r) => r.binding === 1);
  assert.equal(stencilTwinSlot.isTwinView, true);
  assert.equal(stencilTwinSlot.entryUsedDummy, false);
  assert.equal(stencilTwinSlot.boundResource.format, 'r32float');
  assert.notEqual(stencilTwinSlot.boundResource.texture, twinSlot.boundResource.texture);

  // Verify ALL THREE rebuilt playgta6-pass-alias-bg-g0 bind groups preserved valid Float views!
  const aliasBgs = gpu.createdBindGroups.filter(
    (bg) => bg.desc && bg.desc.label === 'playgta6-pass-alias-bg-g0'
  );
  assert.equal(aliasBgs.length, 3, 'PassAliasResolver must rebuild group 0 for all three aliased dispatches');
  const bg1Slot1 = aliasBgs[0].desc.entries.find((e) => e.binding === 1).resource;
  const bg2Slot1 = aliasBgs[1].desc.entries.find((e) => e.binding === 1).resource;
  const bg3Slot1 = aliasBgs[2].desc.entries.find((e) => e.binding === 1).resource;
  assert.equal(bg1Slot1, dummySlot.boundResource, 'rebuilt BG 1 must bind dummy rgba8unorm view, never raw rgba32uint view');
  assert.equal(bg1Slot1.format, 'rgba8unorm');
  assert.equal(bg2Slot1, twinSlot.boundResource, 'rebuilt BG 2 must preserve r32float depth twin view verbatim');
  assert.equal(bg2Slot1.format, 'r32float');
  assert.equal(bg3Slot1, stencilTwinSlot.boundResource, 'rebuilt BG 3 must preserve r32float stencil twin view verbatim');
  assert.equal(bg3Slot1.format, 'r32float');

  handler.destroy();
  proc.destroy();
});
