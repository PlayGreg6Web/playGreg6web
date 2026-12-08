import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { KEY_OFFSET, KEY_SIZE } = require('../web/workers/pipeline_packet_codec.js');

const SWAPCHAIN_TEXTURE_ID = 0xffffffff;

function fmtCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx <= 0) throw new Error(`Unknown texture format: ${name}`);
  return idx;
}

const FMT = {
  RGBA8_UNORM: fmtCode('rgba8unorm'),
  RGBA8_UNORM_SRGB: fmtCode('rgba8unorm-srgb'),
  BGRA8_UNORM: fmtCode('bgra8unorm'),
  RGBA16_FLOAT: fmtCode('rgba16float'),
  DEPTH24_PLUS_STENCIL8: fmtCode('depth24plus-stencil8'),
};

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
  const p = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(8 + p.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, p.byteLength, true);
  buf.set(p, 8);
  return buf;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const v = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) {
    v.setUint32(i * 4, words[i], true);
  }
  return packet(opcode, new Uint8Array(buf));
}

function createBufferPacket(id, usage, size) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function createTexture2Packet(id, {
  width = 1280,
  height = 720,
  depthOrArrayLayers = 1,
  mipLevelCount = 1,
  sampleCount = 1,
  dimension = 1, // 2d
  formatCode = FMT.RGBA8_UNORM,
  usage = 0x10 | 0x04 | 0x08 | 0x01 | 0x02,
} = {}) {
  const buf = new ArrayBuffer(40);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, width, true);
  v.setUint32(8, height, true);
  v.setUint32(12, depthOrArrayLayers, true);
  v.setUint32(16, mipLevelCount, true);
  v.setUint32(20, sampleCount, true);
  v.setUint32(24, usage, true);
  v.setUint8(28, dimension);
  v.setUint8(29, formatCode);
  return packet(V2_OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
}

function createShaderPacket(id, stage, code) {
  const enc = new TextEncoder().encode(code);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  v.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, 0, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 24 + i * 24;
    v.setUint32(b, e.binding, true);
    v.setUint32(b + 4, e.visibility, true);
    v.setUint8(b + 8, e.type);
    v.setUint8(b + 9, e.subtype || 0);
    v.setUint8(b + 10, e.dimension || 0);
    v.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
    v.setUint32(b + 12, e.storageFormat || 0, true);
    v.setBigUint64(b + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, 0, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 16 + i * 48;
    v.setUint32(b, e.binding, true);
    v.setUint32(b + 4, e.type, true);
    v.setUint32(b + 8, e.id, true);
    v.setUint32(b + 12, 0, true);
    v.setBigUint64(b + 16, BigInt(e.offset || 0), true);
    v.setBigUint64(b + 24, BigInt(e.size || 0), true);
    v.setUint8(b + 32, e.viewFormat || 0);
    v.setUint8(b + 33, e.viewDimension || 0);
    v.setUint8(b + 34, e.viewAspect || 0);
    v.setUint16(b + 36, e.baseMip || 0, true);
    v.setUint16(b + 38, e.mipCount || 0, true);
    v.setUint16(b + 40, e.baseLayer || 0, true);
    v.setUint16(b + 42, e.layerCount || 0, true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function createRenderPipeline2Packet({
  id,
  vsId,
  fsId = 0,
  layoutId = 0,
  targets = [{ format: FMT.RGBA8_UNORM, writeMask: 0xf }],
  depthFormat = 0,
  sampleCount = 1,
}) {
  const payload = new Uint8Array(KEY_OFFSET + KEY_SIZE);
  const v = new DataView(payload.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  const k = KEY_OFFSET;
  v.setUint32(k + 20, targets.length, true);
  for (let i = 0; i < targets.length && i < 8; i += 1) {
    const t = targets[i];
    if (!t) continue;
    const tb = k + 24 + i * 12;
    v.setUint8(tb + 0, t.format);
    v.setUint8(tb + 1, t.blendEnable ? 1 : 0);
    v.setUint8(tb + 2, t.writeMask !== undefined ? t.writeMask : 0xf);
  }
  v.setUint8(k + 120, depthFormat);
  v.setUint8(k + 121, 0);
  v.setUint8(k + 122, 2); // less
  v.setUint8(k + 152, 3); // triangle-list
  v.setUint32(k + 160, sampleCount, true);
  v.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function beginRenderPassPacket({ colors = [], depthStencil = null } = {}) {
  const buf = new ArrayBuffer(368);
  const v = new DataView(buf);
  v.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i];
    if (!c) continue;
    const o = 8 + 40 * i;
    v.setUint32(o, c.textureId, true);
    v.setUint8(o + 4, c.loadOp !== undefined ? c.loadOp : 2); // 1=load, 2=clear
    v.setUint8(o + 5, c.storeOp !== undefined ? c.storeOp : 1); // 1=store, 2=discard
    v.setFloat32(o + 24, c.r || 0, true);
    v.setFloat32(o + 28, c.g || 0, true);
    v.setFloat32(o + 32, c.b || 0, true);
    v.setFloat32(o + 36, c.a !== undefined ? c.a : 1, true);
  }
  if (depthStencil) {
    const d = 328;
    v.setUint32(d, depthStencil.textureId, true);
    v.setUint8(d + 4, depthStencil.depthLoadOp !== undefined ? depthStencil.depthLoadOp : 2);
    v.setUint8(d + 5, depthStencil.depthStoreOp !== undefined ? depthStencil.depthStoreOp : 1);
    v.setUint8(d + 6, depthStencil.stencilLoadOp !== undefined ? depthStencil.stencilLoadOp : 0);
    v.setUint8(d + 7, depthStencil.stencilStoreOp !== undefined ? depthStencil.stencilStoreOp : 0);
    v.setFloat32(d + 24, depthStencil.depthClearValue !== undefined ? depthStencil.depthClearValue : 1.0, true);
    v.setUint32(d + 28, depthStencil.stencilClearValue || 0, true);
    v.setUint8(d + 32, depthStencil.depthReadOnly ? 1 : 0);
    v.setUint8(d + 33, depthStencil.stencilReadOnly ? 1 : 0);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, new Uint8Array(buf));
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynamicOffsets = []) {
  const buf = new ArrayBuffer(16 + dynamicOffsets.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, groupIndex, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynamicOffsets.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < dynamicOffsets.length; i += 1) {
    v.setUint32(16 + i * 4, dynamicOffsets[i], true);
  }
  return packet(V2_OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
}

function setVertexBufferPacket(slot, bufferId, offset = 0) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, slot, true);
  v.setUint32(4, bufferId, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.SET_VERTEX_BUFFER, new Uint8Array(buf));
}

function setIndexBufferPacket(bufferId, indexFormat = 0, offset = 0) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, indexFormat, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.SET_INDEX_BUFFER, new Uint8Array(buf));
}

function setViewportPacket(x, y, w, h, minD = 0, maxD = 1) {
  const buf = new ArrayBuffer(24);
  const v = new DataView(buf);
  v.setFloat32(0, x, true);
  v.setFloat32(4, y, true);
  v.setFloat32(8, w, true);
  v.setFloat32(12, h, true);
  v.setFloat32(16, minD, true);
  v.setFloat32(20, maxD, true);
  return packet(V2_OPCODES.SET_VIEWPORT, new Uint8Array(buf));
}

function setScissorPacket(x, y, w, h) {
  return u32Packet(V2_OPCODES.SET_SCISSOR_RECT, [x, y, w, h]);
}

function setBlendConstantPacket(r, g, b, a) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setFloat32(0, r, true);
  v.setFloat32(4, g, true);
  v.setFloat32(8, b, true);
  v.setFloat32(12, a, true);
  return packet(V2_OPCODES.SET_BLEND_CONSTANT, new Uint8Array(buf));
}

function setStencilRefPacket(ref) {
  return u32Packet(V2_OPCODES.SET_STENCIL_REFERENCE, [ref]);
}

function dispatchIndirectPacket(bufferId, offset = 0) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, 0, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.DISPATCH_INDIRECT, new Uint8Array(buf));
}

/**
 * Strict WebGPU mock validating:
 * 1. Whole-render-pass texture usage scope (TextureBinding vs Storage(write-only) across ALL draws)
 * 2. Whole-render-pass buffer usage scope (Uniform/ReadOnlyStorage vs WritableStorage across ALL draws)
 * 3. Attachment format compatibility (RenderPipeline vs RenderPassEncoder)
 * 4. Bind group layout compatibility at group 0..3 on compute dispatches and render draws
 * 5. Scratch descriptor reuse simulation (`_noRetainPassDescriptor = true`, mirroring real Chrome)
 */
function createStrictIter13MockGpu({
  swapchainFormat = 'bgra8unorm',
  asyncOnlyRender = false,
  simulateScratchDescriptor = false,
  freshAutoBglWrapperPerCall = false,
} = {}) {
  let nextHandle = 1;
  const validationErrors = [];
  const renderPasses = [];
  const computePasses = [];
  const textureCopies = [];
  const bufferCopies = [];
  const pendingRenderAsync = [];

  function cloneCapturedRenderPassDesc(desc) {
    return {
      colorAttachments: Array.isArray(desc.colorAttachments)
        ? desc.colorAttachments.map((a) =>
            a && a.view
              ? {
                  view: a.view,
                  loadOp: a.loadOp,
                  storeOp: a.storeOp,
                  clearValue: a.clearValue ? { ...a.clearValue } : undefined,
                  depthSlice: a.depthSlice,
                }
              : null
          )
        : [],
      depthStencilAttachment:
        desc.depthStencilAttachment && desc.depthStencilAttachment.view
          ? {
              view: desc.depthStencilAttachment.view,
              depthReadOnly: desc.depthStencilAttachment.depthReadOnly,
              depthLoadOp: desc.depthStencilAttachment.depthLoadOp,
              depthStoreOp: desc.depthStencilAttachment.depthStoreOp,
              depthClearValue: desc.depthStencilAttachment.depthClearValue,
              stencilReadOnly: desc.depthStencilAttachment.stencilReadOnly,
              stencilLoadOp: desc.depthStencilAttachment.stencilLoadOp,
              stencilStoreOp: desc.depthStencilAttachment.stencilStoreOp,
              stencilClearValue: desc.depthStencilAttachment.stencilClearValue,
            }
          : null,
    };
  }

  function validatePassBindingsScope(passRec, boundGroups) {
    for (const [, bg] of boundGroups.entries()) {
      if (!bg || !bg.desc || !Array.isArray(bg.desc.entries)) continue;
      const layoutEntries = bg.desc.layout && bg.desc.layout.desc && Array.isArray(bg.desc.layout.desc.entries)
        ? bg.desc.layout.desc.entries
        : null;
      for (const e of bg.desc.entries) {
        const le = layoutEntries ? layoutEntries.find((x) => x.binding === e.binding) : null;
        const res = e.resource;
        if (!res) continue;
        if (res.kind === 'GPUTextureView' && res.texture) {
          const isWriteTex = Boolean(le && le.storageTexture && le.storageTexture.access !== 'read-only');
          const tex = res.texture;
          if (isWriteTex) {
            if (passRec.readTextures.has(tex)) {
              validationErrors.push(
                `[Texture (${tex.width}x${tex.height} ${tex.format})] usage (TextureBinding|Storage(write-only)) includes writable usage and another usage in the same synchronization scope.`
              );
            }
            passRec.writeTextures.add(tex);
          } else {
            if (passRec.writeTextures.has(tex)) {
              validationErrors.push(
                `[Texture (${tex.width}x${tex.height} ${tex.format})] usage (TextureBinding|Storage(write-only)) includes writable usage and another usage in the same synchronization scope.`
              );
            }
            passRec.readTextures.add(tex);
          }
        } else if (res.buffer && res.buffer.kind === 'GPUBuffer') {
          const isWriteBuf = Boolean(le && le.buffer && le.buffer.type === 'storage');
          const buf = res.buffer;
          if (isWriteBuf) {
            if (passRec.readBuffers.has(buf)) {
              validationErrors.push(
                `[Buffer ${buf.handle}] usage (Uniform/ReadOnly|Storage) includes writable usage and another usage in the same synchronization scope.`
              );
            }
            passRec.writeBuffers.add(buf);
          } else {
            if (passRec.writeBuffers.has(buf)) {
              validationErrors.push(
                `[Buffer ${buf.handle}] usage (Uniform/ReadOnly|Storage) includes writable usage and another usage in the same synchronization scope.`
              );
            }
            passRec.readBuffers.add(buf);
          }
        }
      }
    }
  }

  function validatePipelineBindGroupLayouts(opLabel, pipeline, boundGroups) {
    if (!pipeline) {
      validationErrors.push(`${opLabel}: No pipeline set`);
      return;
    }
    if (pipeline.desc && pipeline.desc.layout === 'auto') {
      const bg0 = boundGroups.get(0);
      if (bg0 && bg0.desc && bg0.desc.layout) {
        const expectedBglKey = pipeline._autoBglKey;
        const actualBglKey = bg0.desc.layout._autoBglKey || bg0.desc.layout.handle;
        if (actualBglKey !== expectedBglKey) {
          validationErrors.push(
            `Bind group layout [${actualBglKey}] does not match auto layout [${expectedBglKey}] set at group index 0 (${opLabel})`
          );
        }
      }
      return;
    }
    const bgls =
      pipeline.desc && pipeline.desc.layout && pipeline.desc.layout.desc
        ? pipeline.desc.layout.desc.bindGroupLayouts
        : null;
    if (!Array.isArray(bgls)) return;
    for (let g = 0; g < bgls.length; g += 1) {
      const expected = bgls[g];
      const bg = boundGroups.get(g);
      if (!bg) continue;
      const actual = bg.desc && bg.desc.layout;
      if (expected && actual && actual !== expected) {
        validationErrors.push(
          `Bind group layout [${actual.handle || actual._autoBglKey}] does not match layout [${expected.handle}] set at group index ${g} (${opLabel})`
        );
      }
    }
  }

  function validateRenderPipelineAttachments(passRec, pipeline) {
    if (!pipeline || !pipeline.desc) return;
    const pipeTargets =
      pipeline.desc.fragment && Array.isArray(pipeline.desc.fragment.targets)
        ? pipeline.desc.fragment.targets
        : [];
    const passColors = passRec.descriptor.colorAttachments || [];
    if (pipeTargets.length !== passColors.length) {
      validationErrors.push(
        `Attachment state of [RenderPipeline] target count ${pipeTargets.length} is not compatible with [RenderPassEncoder] color count ${passColors.length}`
      );
      return;
    }
    for (let i = 0; i < passColors.length; i += 1) {
      const pa = passColors[i];
      const pt = pipeTargets[i];
      if (!pa && !pt) continue;
      if (!pa || !pt) {
        validationErrors.push(`Attachment state slot ${i} null mismatch`);
        continue;
      }
      const passFmt = pa.view && pa.view.format;
      if (passFmt && pt.format && passFmt !== pt.format) {
        validationErrors.push(
          `Attachment state of [RenderPipeline] (${pt.format}) is not compatible with [RenderPassEncoder] (${passFmt})`
        );
      }
    }
    const passDsFmt =
      passRec.descriptor.depthStencilAttachment &&
      passRec.descriptor.depthStencilAttachment.view &&
      passRec.descriptor.depthStencilAttachment.view.format;
    const pipeDsFmt = pipeline.desc.depthStencil ? pipeline.desc.depthStencil.format : null;
    if ((passDsFmt || null) !== (pipeDsFmt || null)) {
      validationErrors.push(
        `Depth attachment state of [RenderPipeline] (${pipeDsFmt}) is not compatible with [RenderPassEncoder] (${passDsFmt})`
      );
    }
  }

  function makePipelineObj(kind, desc) {
    const handle = nextHandle++;
    const autoBglKey = `auto-bgl-${handle}`;
    const stableAutoBgls = new Map();
    const pipe = {
      kind,
      handle,
      desc,
      layout: desc.layout,
      _autoBglKey: autoBglKey,
      getBindGroupLayout(index) {
        if (desc.layout === 'auto') {
          if (freshAutoBglWrapperPerCall) {
            return {
              kind: 'GPUBindGroupLayout',
              handle: nextHandle++,
              _autoBglKey: autoBglKey,
              index,
              desc: { entries: [] },
            };
          }
          let bgl = stableAutoBgls.get(index);
          if (!bgl) {
            bgl = {
              kind: 'GPUBindGroupLayout',
              handle: nextHandle++,
              _autoBglKey: autoBglKey,
              index,
              desc: { entries: [] },
            };
            stableAutoBgls.set(index, bgl);
          }
          return bgl;
        }
        return desc.layout && desc.layout.desc && desc.layout.desc.bindGroupLayouts
          ? desc.layout.desc.bindGroupLayouts[index] || null
          : null;
      },
    };
    return pipe;
  }

  const swapchainTexture = {
    kind: 'GPUTexture',
    handle: nextHandle++,
    width: 1280,
    height: 720,
    format: swapchainFormat,
    usage: 0x10,
    createView(vd) {
      return {
        kind: 'GPUTextureView',
        handle: nextHandle++,
        texture: swapchainTexture,
        format: (vd && vd.format) || swapchainFormat,
        isSwapchainView: true,
      };
    },
  };

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxSamplersPerShaderStage: 16,
      maxColorAttachments: 8,
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createShaderModule(desc) {
      return {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        code: desc.code,
        getCompilationInfo: async () => ({ messages: [] }),
      };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc };
    },
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const sz = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] || 1, depthOrArrayLayers: desc.size[2] || 1 }
        : desc.size;
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        width: sz.width,
        height: sz.height || 1,
        depthOrArrayLayers: sz.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        desc,
        createView(vd) {
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            format: (vd && vd.format) || tex.format,
            viewDesc: vd || {},
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createComputePipeline(desc) {
      return makePipelineObj('GPUComputePipeline', desc);
    },
    createCommandEncoder() {
      const enc = {
        _noRetainPassDescriptor: simulateScratchDescriptor,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          bufferCopies.push({ src, srcOff, dst, dstOff, size });
        },
        copyTextureToTexture(src, dst, extent) {
          textureCopies.push({ src, dst, extent });
        },
        beginRenderPass(desc) {
          const rec = {
            descriptor: cloneCapturedRenderPassDesc(desc),
            pipeline: null,
            boundGroups: new Map(),
            vbs: new Map(),
            ib: null,
            viewport: null,
            scissor: null,
            blendConstant: null,
            stencilRef: null,
            draws: [],
            readTextures: new Set(),
            writeTextures: new Set(),
            readBuffers: new Set(),
            writeBuffers: new Set(),
            ended: false,
          };
          renderPasses.push(rec);
          return {
            setPipeline(p) {
              rec.pipeline = p;
            },
            setBindGroup(slot, bg, dyn) {
              if (bg === null) rec.boundGroups.delete(slot);
              else rec.boundGroups.set(slot, bg);
              rec.lastDyn = dyn;
            },
            setVertexBuffer(slot, buf, off, sz) {
              rec.vbs.set(slot, { buf, off, sz });
            },
            setIndexBuffer(buf, fmt, off, sz) {
              rec.ib = { buf, fmt, off, sz };
            },
            setViewport(x, y, w, h, minD, maxD) {
              rec.viewport = { x, y, w, h, minD, maxD };
            },
            setScissorRect(x, y, w, h) {
              rec.scissor = { x, y, w, h };
            },
            setBlendConstant(bc) {
              rec.blendConstant = { ...bc };
            },
            setStencilReference(ref) {
              rec.stencilRef = ref;
            },
            draw(vc, ic, fv, fi) {
              validateRenderPipelineAttachments(rec, rec.pipeline);
              validatePipelineBindGroupLayouts('Draw', rec.pipeline, rec.boundGroups);
              validatePassBindingsScope(rec, rec.boundGroups);
              rec.draws.push({ op: 'draw', vc, ic, fv, fi, pipeline: rec.pipeline, boundGroups: new Map(rec.boundGroups) });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              validateRenderPipelineAttachments(rec, rec.pipeline);
              validatePipelineBindGroupLayouts('DrawIndexed', rec.pipeline, rec.boundGroups);
              validatePassBindingsScope(rec, rec.boundGroups);
              rec.draws.push({ op: 'drawIndexed', ic, inst, fi, bv, finst, pipeline: rec.pipeline, boundGroups: new Map(rec.boundGroups) });
            },
            end() {
              rec.ended = true;
            },
          };
        },
        beginComputePass() {
          const rec = {
            pipeline: null,
            boundGroups: new Map(),
            dispatches: [],
            ended: false,
          };
          computePasses.push(rec);
          return {
            setPipeline(p) {
              rec.pipeline = p;
            },
            setBindGroup(slot, bg) {
              if (bg === null) rec.boundGroups.delete(slot);
              else rec.boundGroups.set(slot, bg);
            },
            dispatchWorkgroups(x, y, z) {
              validatePipelineBindGroupLayouts(`DispatchWorkgroups(${x},${y},${z})`, rec.pipeline, rec.boundGroups);
              rec.dispatches.push({ op: 'dispatch', x, y, z, pipeline: rec.pipeline, boundGroups: new Map(rec.boundGroups) });
            },
            dispatchWorkgroupsIndirect(buf, off) {
              validatePipelineBindGroupLayouts('DispatchWorkgroupsIndirect', rec.pipeline, rec.boundGroups);
              rec.dispatches.push({ op: 'dispatchIndirect', buf, off, pipeline: rec.pipeline, boundGroups: new Map(rec.boundGroups) });
            },
            end() {
              rec.ended = true;
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
      return enc;
    },
  };
  if (!asyncOnlyRender) {
    device.createRenderPipeline = (desc) => makePipelineObj('GPURenderPipeline', desc);
  } else {
    device.createRenderPipelineAsync = (desc) => {
      const pipe = makePipelineObj('GPURenderPipeline', desc);
      return new Promise((resolve) => {
        pendingRenderAsync.push({ desc, pipe, resolve: () => resolve(pipe) });
      });
    };
  }
  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture: () => swapchainTexture,
  };
  return {
    device,
    ctx,
    swapchainTexture,
    validationErrors,
    renderPasses,
    computePasses,
    textureCopies,
    bufferCopies,
    pendingRenderAsync,
  };
}

const SIMPLE_VS = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;

test('1. Fix 1 + Fix 2A: _isScratchPassDescriptor 6-MRT GBuffer offscreen pass splits cleanly on cross-draw Storage(write-only) -> TextureBinding without touching swapchain (normal & coalesced Present)', () => {
  for (const useCoalescedPresent of [false, true]) {
    const gpu = createStrictIter13MockGpu({ simulateScratchDescriptor: true });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);
    handler._reuseRenderPassDescScratch = true;

    const fsWrite = `
      @group(0) @binding(0) var t_rw: texture_storage_2d<rgba8unorm, write>;
      @fragment fn fs_main() -> @location(0) vec4<f32> {
        textureStore(t_rw, vec2<i32>(0, 0), vec4<f32>(1.0));
        return vec4<f32>(1.0);
      }
    `;
    const fsRead = `
      @group(0) @binding(0) var t_ro: texture_2d<f32>;
      @fragment fn fs_main() -> @location(0) vec4<f32> {
        return textureLoad(t_ro, vec2<i32>(0, 0), 0);
      }
    `;

    // 6 MRT color textures (101..106) + depthStencil (107) + shared Storage/Sampled texture (120)
    const setup = concat(
      createTexture2Packet(101, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 | 0x04 }),
      createTexture2Packet(102, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 | 0x04 }),
      createTexture2Packet(103, { formatCode: FMT.RGBA16_FLOAT, usage: 0x10 | 0x04 }),
      createTexture2Packet(104, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 | 0x04 }),
      createTexture2Packet(105, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 | 0x04 }),
      createTexture2Packet(106, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 | 0x04 }),
      createTexture2Packet(107, { formatCode: FMT.DEPTH24_PLUS_STENCIL8, usage: 0x10 }),
      createTexture2Packet(120, { width: 1280, height: 720, formatCode: FMT.RGBA8_UNORM, usage: 0x04 | 0x08 | 0x01 | 0x02 }),
      createBufferPacket(130, 0x0020 | 0x0008, 256), // VB
      createBufferPacket(131, 0x0010 | 0x0008, 256), // IB
      createShaderPacket(200, 0, SIMPLE_VS),
      createShaderPacket(201, 1, fsWrite),
      createShaderPacket(202, 1, fsRead),
      createBindGroupLayoutPacket(300, [
        { binding: 0, visibility: 2, type: 3, subtype: 0, storageFormat: FMT.RGBA8_UNORM },
      ]),
      createBindGroupLayoutPacket(301, [
        { binding: 0, visibility: 2, type: 2, subtype: 0 },
      ]),
      createPipelineLayoutPacket(310, [300]),
      createPipelineLayoutPacket(311, [301]),
      createBindGroup2Packet(320, 300, [{ binding: 0, type: 1, id: 120 }]),
      createBindGroup2Packet(321, 301, [{ binding: 0, type: 1, id: 120 }]),
      createRenderPipeline2Packet({
        id: 400,
        vsId: 200,
        fsId: 201,
        layoutId: 310,
        targets: [
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA16_FLOAT },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
        ],
        depthFormat: FMT.DEPTH24_PLUS_STENCIL8,
      }),
      createRenderPipeline2Packet({
        id: 401,
        vsId: 200,
        fsId: 202,
        layoutId: 311,
        targets: [
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA16_FLOAT },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
          { format: FMT.RGBA8_UNORM },
        ],
        depthFormat: FMT.DEPTH24_PLUS_STENCIL8,
      })
    );

    const frame = concat(
      packet(OPCODES.BEGIN_FRAME),
      beginRenderPassPacket({
        colors: [
          { textureId: 101, loadOp: 2, storeOp: 1 },
          { textureId: 102, loadOp: 2, storeOp: 1 },
          { textureId: 103, loadOp: 2, storeOp: 1 },
          { textureId: 104, loadOp: 2, storeOp: 1 },
          { textureId: 105, loadOp: 2, storeOp: 1 },
          { textureId: 106, loadOp: 2, storeOp: 1 },
        ],
        depthStencil: {
          textureId: 107,
          depthLoadOp: 2,
          depthStoreOp: 1,
          stencilLoadOp: 2,
          stencilStoreOp: 1,
          depthClearValue: 1.0,
          stencilClearValue: 5,
        },
      }),
      setVertexBufferPacket(0, 130, 16),
      setIndexBufferPacket(131, 0, 8),
      setViewportPacket(10, 20, 640, 360, 0, 1),
      setScissorPacket(10, 20, 640, 360),
      setBlendConstantPacket(0.25, 0.5, 0.75, 1.0),
      setStencilRefPacket(42),
      // Draw 1: writes texture 120 via Storage(write-only)
      u32Packet(OPCODES.SET_PIPELINE, [400]),
      setBindGroup2Packet(0, 320),
      u32Packet(OPCODES.DRAW_INDEXED, [3, 1, 0, 0, 0]),
      // Draw 2 in SAME render pass: reads texture 120 via TextureBinding -> MUST split pass!
      u32Packet(OPCODES.SET_PIPELINE, [401]),
      setBindGroup2Packet(0, 321),
      u32Packet(OPCODES.DRAW_INDEXED, [3, 1, 0, 0, 0]),
      // Draw 3 in SAME split pass: also reads texture 120 -> read+read MUST NOT split again!
      u32Packet(OPCODES.DRAW_INDEXED, [3, 1, 0, 0, 0]),
      // Draw 4: writes texture 120 again -> read->write MUST split pass!
      u32Packet(OPCODES.SET_PIPELINE, [400]),
      setBindGroup2Packet(0, 320),
      u32Packet(OPCODES.DRAW_INDEXED, [3, 1, 0, 0, 0]),
      packet(V2_OPCODES.END_RENDER_PASS),
      packet(OPCODES.PRESENT)
    );

    if (useCoalescedPresent) {
      proc.executeCommandBuffer(setup);
      // Coalesce frame 1 (swapchainView === null!) followed by empty frame 2
      proc.executeCommandBuffer(
        concat(frame, packet(OPCODES.BEGIN_FRAME), packet(OPCODES.PRESENT)),
        { coalescePresents: true }
      );
    } else {
      proc.executeCommandBuffer(concat(setup, frame));
    }

    assert.equal(
      gpu.validationErrors.length,
      0,
      `coalesced=${useCoalescedPresent}: ${gpu.validationErrors.join('; ')}`
    );
    // Zero texture copies needed for cross-draw pass splitting!
    assert.equal(gpu.textureCopies.length, 0);
    // Filter to 6-MRT GBuffer passes (coalesced present also opens 1 final swapchain pass on frame 2)
    const mrtPasses = gpu.renderPasses.filter((p) => p.descriptor.colorAttachments.length === 6);
    assert.equal(mrtPasses.length, 3, `coalesced=${useCoalescedPresent}: expected 3 split 6-MRT passes (Draw1 | Draw2+3 | Draw4)`);
    assert.equal(mrtPasses[0].draws.length, 1);
    assert.equal(mrtPasses[1].draws.length, 2);
    assert.equal(mrtPasses[2].draws.length, 1);

    // Verify reopened passes kept all 6 offscreen MRT views + depthStencil with loadOp:'load' (NO swapchain fallback!)
    for (const reopened of [mrtPasses[1], mrtPasses[2]]) {
      for (let i = 0; i < 6; i += 1) {
        const att = reopened.descriptor.colorAttachments[i];
        assert.ok(att && att.view && !att.view.isSwapchainView, `slot ${i} must stay offscreen`);
        assert.equal(att.loadOp, 'load');
        assert.equal(att.clearValue, undefined);
      }
      const ds = reopened.descriptor.depthStencilAttachment;
      assert.ok(ds && ds.view);
      assert.equal(ds.depthLoadOp, 'load');
      assert.equal(ds.stencilLoadOp, 'load');
      assert.equal(ds.depthClearValue, undefined);
      assert.equal(ds.stencilClearValue, undefined);
      // Verify all dynamic & IA render state survived reopen
      assert.equal(reopened.vbs.get(0).off, 16);
      assert.equal(reopened.ib.off, 8);
      assert.deepEqual(reopened.viewport, { x: 10, y: 20, w: 640, h: 360, minD: 0, maxD: 1 });
      assert.deepEqual(reopened.scissor, { x: 10, y: 20, w: 640, h: 360 });
      assert.deepEqual(reopened.blendConstant, { r: 0.25, g: 0.5, b: 0.75, a: 1.0 });
      assert.equal(reopened.stencilRef, 42);
    }

    assert.equal(proc._passDispatch.getGuardStats().crossDrawPassSplits, 2);
    // Verify reload scratch released view refs after pass end (no GPU view leaks!)
    const reloadScratch = proc._presentState.activeRenderPassReloadScratch;
    assert.equal(reloadScratch.colorAttachments.length, 0);
    assert.equal(reloadScratch.depthSlot.view, null);
    for (const slot of reloadScratch.colorSlots) {
      assert.equal(slot.view, null);
    }

    handler.destroy();
    proc.destroy();
  }
});

test('2. Fix 2B: cross-draw buffer Storage(read-write) <-> Uniform conflict in same render pass splits cleanly with 0 copies', () => {
  const gpu = createStrictIter13MockGpu({ simulateScratchDescriptor: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  handler._reuseRenderPassDescScratch = true;

  const fsWriteBuf = `
    @group(0) @binding(0) var<storage, read_write> rw: array<vec4<f32>, 4>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { rw[0] = vec4<f32>(1.0); return vec4<f32>(1.0); }
  `;
  const fsReadBuf = `
    @group(0) @binding(0) var<uniform> cb: vec4<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return cb; }
  `;

  const stream = concat(
    createTexture2Packet(501, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 }),
    createBufferPacket(510, 0x80 | 0x40 | 0x08 | 0x04, 256),
    createShaderPacket(520, 0, SIMPLE_VS),
    createShaderPacket(521, 1, fsWriteBuf),
    createShaderPacket(522, 1, fsReadBuf),
    createBindGroupLayoutPacket(530, [{ binding: 0, visibility: 2, type: 0, subtype: 1, minBindingSize: 16 }]),
    createBindGroupLayoutPacket(531, [{ binding: 0, visibility: 2, type: 0, subtype: 0, minBindingSize: 16 }]),
    createPipelineLayoutPacket(540, [530]),
    createPipelineLayoutPacket(541, [531]),
    createBindGroup2Packet(550, 530, [{ binding: 0, type: 0, id: 510, offset: 0, size: 256 }]),
    createBindGroup2Packet(551, 531, [{ binding: 0, type: 0, id: 510, offset: 0, size: 256 }]),
    createRenderPipeline2Packet({ id: 560, vsId: 520, fsId: 521, layoutId: 540, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createRenderPipeline2Packet({ id: 561, vsId: 520, fsId: 522, layoutId: 541, targets: [{ format: FMT.RGBA8_UNORM }] }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 501, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [560]),
    setBindGroup2Packet(0, 550),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    u32Packet(OPCODES.SET_PIPELINE, [561]),
    setBindGroup2Packet(0, 551),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(gpu.bufferCopies.length, 0);
  assert.equal(gpu.renderPasses.length, 2);
  assert.equal(gpu.renderPasses[0].draws.length, 1);
  assert.equal(gpu.renderPasses[1].draws.length, 1);
  assert.equal(gpu.renderPasses[1].descriptor.colorAttachments[0].loadOp, 'load');
  assert.equal(proc._passDispatch.getGuardStats().crossDrawPassSplits, 1);

  handler.destroy();
  proc.destroy();
});

test('3. Fix 2C + Fix 1: within-draw TextureBinding|Storage(write-only) alias on _isScratchPassDescriptor offscreen pass resolves via PassAliasResolver and reopens offscreen pass', () => {
  const gpu = createStrictIter13MockGpu({ simulateScratchDescriptor: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  handler._reuseRenderPassDescScratch = true;

  const fsAlias = `
    @group(0) @binding(0) var t_in: texture_2d<f32>;
    @group(0) @binding(1) var t_out: texture_storage_2d<rgba8unorm, write>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      let c = textureLoad(t_in, vec2<i32>(0, 0), 0);
      textureStore(t_out, vec2<i32>(0, 0), c);
      return c;
    }
  `;

  const stream = concat(
    createTexture2Packet(601, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 }),
    createTexture2Packet(602, { width: 64, height: 64, formatCode: FMT.RGBA8_UNORM, usage: 0x04 | 0x08 | 0x01 | 0x02 }),
    createShaderPacket(610, 0, SIMPLE_VS),
    createShaderPacket(611, 1, fsAlias),
    createBindGroupLayoutPacket(620, [
      { binding: 0, visibility: 2, type: 2, subtype: 0 },
      { binding: 1, visibility: 2, type: 3, subtype: 0, storageFormat: FMT.RGBA8_UNORM },
    ]),
    createPipelineLayoutPacket(621, [620]),
    createBindGroup2Packet(630, 620, [
      { binding: 0, type: 1, id: 602 },
      { binding: 1, type: 1, id: 602 },
    ]),
    createRenderPipeline2Packet({ id: 640, vsId: 610, fsId: 611, layoutId: 621, targets: [{ format: FMT.RGBA8_UNORM }] }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 601, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [640]),
    setBindGroup2Packet(0, 630),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.ok(gpu.textureCopies.length >= 1, 'PassAliasResolver must copy sampled texture to scratch');
  // O4 lazy render pass resolves the non-cleared tex 602 alias BEFORE beginRenderPass -> 1 pass (or 2 on eager path).
  assert.ok(gpu.renderPasses.length >= 1 && gpu.renderPasses.length <= 2, 'offscreen scratch pass must resolve alias cleanly');
  const drawPass = gpu.renderPasses[gpu.renderPasses.length - 1];
  assert.equal(drawPass.descriptor.colorAttachments[0].view.texture, proc.textures.get(601));
  assert.equal(drawPass.descriptor.colorAttachments[0].loadOp, gpu.renderPasses.length === 1 ? 'clear' : 'load');
  assert.equal(drawPass.draws.length, 1);

  handler.destroy();
  proc.destroy();
});

test('4. Fix 3: _resolvePassCompatibleRenderPipeline NEVER falls back to incompatible RGBA8UnormSrgb basePipeline when _pipelineMeta lacks colorFormats and sidecar returns null (pending async variant)', async () => {
  const gpu = createStrictIter13MockGpu({ asyncOnlyRender: true, simulateScratchDescriptor: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  proc.executeCommandBuffer(
    concat(
      createTexture2Packet(701, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 }),
      createShaderPacket(710, 0, SIMPLE_VS),
      createShaderPacket(711, 1, fsSimple),
      createRenderPipeline2Packet({
        id: 720,
        vsId: 710,
        fsId: 711,
        layoutId: 0,
        targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
      })
    )
  );

  // Resolve initial async compile of pipeline 720 (rgba8unorm-srgb)
  assert.equal(gpu.pendingRenderAsync.length, 1);
  gpu.pendingRenderAsync.shift().resolve();
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(proc.pipelines.get(720), 'base sRGB pipeline 720 must exist');

  // Simulate Chrome Iter 13 scenario: _pipelineMeta lacks colorFormats (so hasKnownPipeFormats === false),
  // while pipeline_packet_codec's internal sidecar still knows 720 is rgba8unorm-srgb and returns null
  // while the rgba8unorm variant compiles asynchronously.
  const meta720 = proc._pipelineMeta.get(720);
  if (meta720) {
    delete meta720.colorFormats;
    delete meta720.depthFormat;
    delete meta720.sampleCount;
  }

  const drawFrame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 701, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [720]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  // Frame 1: variant starts async compile -> MUST skip draw as pending (NEVER bind rgba8unorm-srgb!)
  proc.executeCommandBuffer(drawFrame);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(gpu.renderPasses[0].draws.length, 0, 'incompatible basePipeline must NOT be drawn');
  assert.ok(proc._passDispatch.getGuardStats().passCompatPendingSkips >= 1);
  assert.equal(gpu.pendingRenderAsync.length, 1, 'compatible rgba8unorm variant must be compiling');

  // Resolve compatible rgba8unorm variant compile
  gpu.pendingRenderAsync.shift().resolve();
  await new Promise((r) => setTimeout(r, 0));

  // Frame 2: compatible rgba8unorm variant is ready -> swaps in and draws cleanly!
  proc.executeCommandBuffer(drawFrame);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(gpu.renderPasses[1].draws.length, 1, 'compatible rgba8unorm variant must draw');
  assert.equal(gpu.renderPasses[1].draws[0].pipeline.desc.fragment.targets[0].format, 'rgba8unorm');
  assert.ok(proc._passDispatch.getGuardStats().passCompatPipelineSwaps >= 1);

  handler.destroy();
  proc.destroy();
});

test('5. Fix 4: ComputePassEncoder auto->explicit rebinds matching explicit group 0, skips mismatched explicit group 0, and never accepts stale auto-remapped group 0 from another auto pipeline (normal & coalesced Present)', () => {
  for (const useCoalescedPresent of [false, true]) {
    const gpu = createStrictIter13MockGpu({
      simulateScratchDescriptor: true,
      freshAutoBglWrapperPerCall: true, // mirrors real Chrome where getBindGroupLayout() returns fresh wrappers
    });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    // CS_AUTO_1: uses storage@0 + storage@1 (triggers auto-layout fallback against 1-entry BGL 820)
    const csAuto1 = `
      @group(0) @binding(0) var<storage, read_write> out0: array<u32>;
      @group(0) @binding(1) var<uniform> u1: vec4<f32>;
      @compute @workgroup_size(1) fn cs_main() { out0[0] = u32(u1.x); }
    `;
    // CS_EXPLICIT_X: explicit layout 830 -> BGL 820 (storage@0)
    const csExplicitX = `
      @group(0) @binding(0) var<storage, read_write> out0: array<u32>;
      @compute @workgroup_size(1) fn cs_main() { out0[0] = 1u; }
    `;
    // CS_EXPLICIT_Y: explicit layout 831 -> BGL 821 (uniform@0, DIFFERENT BGL than 820!)
    const csExplicitY = `
      @group(0) @binding(0) var<uniform> u0: vec4<f32>;
      @compute @workgroup_size(1) fn cs_main() { _ = u0; }
    `;

    const setup = concat(
      createBufferPacket(800, 0x80 | 0x40 | 0x08 | 0x04, 256),
      createBufferPacket(801, 0x0100 | 0x0008, 64), // indirect dispatch buffer
      createShaderPacket(810, 2, csAuto1),
      createShaderPacket(811, 2, csExplicitX),
      createShaderPacket(812, 2, csExplicitY),
      createBindGroupLayoutPacket(820, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }]),
      createBindGroupLayoutPacket(821, [{ binding: 0, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 }]),
      createPipelineLayoutPacket(830, [820]),
      createPipelineLayoutPacket(831, [821]),
      createBindGroup2Packet(840, 820, [{ binding: 0, type: 0, id: 800, offset: 0, size: 256 }]),
      // Pipeline 850: layout:'auto' (layoutId 0)
      createComputePipeline2Packet(850, 810, 0),
      // Pipeline 851: explicit layout 830 (BGL 820)
      createComputePipeline2Packet(851, 811, 830),
      // Pipeline 852: explicit layout 831 (BGL 821)
      createComputePipeline2Packet(852, 812, 831)
    );

    const frame = concat(
      packet(OPCODES.BEGIN_FRAME),
      // 1. Auto-layout compute pipeline 850 binds bg 840 (BGL 820 -> remapped for auto pipeline 850!)
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [850]),
      setBindGroup2Packet(0, 840),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      // 2. Switch to explicit pipeline 851 (expects BGL 820) WITHOUT rebinding group 0 ->
      //    slot 0 still holds 850's auto-remapped BG! Guard MUST recover raw explicit bg 840!
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [851]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [16, 16, 16]),
      // 3. Switch to explicit pipeline 852 (expects BGL 821) and bind mismatched bg 840 (BGL 820) ->
      //    Guard MUST skip dispatch cleanly instead of emitting a BGL mismatch error!
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [852]),
      setBindGroup2Packet(0, 840),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [16, 16, 16]),
      dispatchIndirectPacket(801, 0),
      packet(OPCODES.PRESENT)
    );

    if (useCoalescedPresent) {
      proc.executeCommandBuffer(setup);
      proc.executeCommandBuffer(
        concat(frame, packet(OPCODES.BEGIN_FRAME), packet(OPCODES.PRESENT)),
        { coalescePresents: true }
      );
    } else {
      proc.executeCommandBuffer(concat(setup, frame));
    }

    assert.equal(
      gpu.validationErrors.length,
      0,
      `coalesced=${useCoalescedPresent}: ${gpu.validationErrors.join('; ')}`
    );
    const allDispatches = gpu.computePasses.flatMap((p) => p.dispatches);
    // Dispatch 1 (auto 850) + Dispatch 2 (explicit 851 recovered raw bg 840) succeed;
    // Dispatches 3 & 4 (explicit 852 with mismatched bg 840) are cleanly skipped!
    assert.equal(allDispatches.length, 2, `coalesced=${useCoalescedPresent}: expected 2 valid dispatches`);
    assert.equal(allDispatches[0].pipeline, proc.computePipelines.get(850));
    assert.equal(allDispatches[1].pipeline, proc.computePipelines.get(851));
    assert.equal(allDispatches[1].x, 16);
    assert.equal(allDispatches[1].boundGroups.get(0), proc.bindGroups.get(840));
    const stats = proc._passDispatch.getGuardStats();
    assert.ok(stats.explicitBgRebinds >= 1, 'must recover raw explicit BG on auto->explicit transition');
    assert.equal(
      stats.bglMismatchDispatchSkips + (handler.telemetry?.skippedComputeDispatchCount || 0),
      2,
      'must skip both mismatched direct & indirect dispatches (via render_state_packets early-skip or wgpu_pass_dispatch late-skip)'
    );

    // Direct unit check on wgpu_pass_dispatch late-guard for mismatched explicit compute BGL
    const directEnc = gpu.device.createCommandEncoder();
    const directCompPass = directEnc.beginComputePass();
    const dps = proc._presentState;
    dps.activeComputePipelineId = 852;
    dps.activeComputePipeline = proc.computePipelines.get(852);
    dps.activeGroupIds[0] = 840;
    dps.activeGroupBindGroups[0] = proc.bindGroups.get(840);
    dps.activeGroupDescs[0] = handler.bindGroupDescriptors.get(840);
    assert.equal(
      proc._passDispatch._ensureExplicitLayoutGroupsCompatible(proc, directCompPass, true, handler),
      false,
      'wgpu_pass_dispatch late-guard must reject mismatched explicit compute BGL'
    );
    directCompPass.end();

    handler.destroy();
    proc.destroy();
  }
});

test('6. Fix 4A: _applyBindGroupWithAutoLayoutGuard rejects isAlreadyRemapped BG built for a different auto pipeline and remaps for activePipe', () => {
  const gpu = createStrictIter13MockGpu({ freshAutoBglWrapperPerCall: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const cs1 = `
    @group(0) @binding(0) var<storage, read_write> out0: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { out0[0] = 1u; }
  `;
  const cs2 = `
    @group(0) @binding(0) var<storage, read_write> out0: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { out0[0] = 2u; }
  `;

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(900, 0x80 | 0x08, 256),
      createShaderPacket(910, 2, cs1),
      createShaderPacket(911, 2, cs2),
      createBindGroupLayoutPacket(920, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }]),
      createBindGroup2Packet(930, 920, [{ binding: 0, type: 0, id: 900, offset: 0, size: 256 }]),
      createComputePipeline2Packet(940, 910, 0),
      createComputePipeline2Packet(941, 911, 0)
    )
  );

  const pipe1 = proc.computePipelines.get(940);
  const pipe2 = proc.computePipelines.get(941);
  const enc = gpu.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  const ps = proc._presentState;
  ps.encoder = enc;
  ps.activePass = pass;
  ps.activePassKind = 'compute';

  // First remap bg 930 for pipe1
  ps.activeComputePipelineId = 940;
  ps.activeComputePipeline = pipe1;
  pass.setPipeline(pipe1);
  const res1 = proc._passDispatch._applyBindGroupWithAutoLayoutGuard(
    proc,
    pass,
    true,
    0,
    930,
    proc.bindGroups.get(930),
    handler.bindGroupDescriptors.get(930),
    null,
    false,
    handler,
    null,
    proc._passControl
  );
  assert.ok(res1.remappedBg);
  assert.equal(res1.remappedBg._remappedForPipeline, pipe1);

  // Now switch active pipeline to pipe2, and pass pipe1's remapped BG with isAlreadyRemapped=true!
  ps.activeComputePipelineId = 941;
  ps.activeComputePipeline = pipe2;
  ps.autoLayoutBoundGroupsMask = 0;
  pass.setPipeline(pipe2);
  const res2 = proc._passDispatch._applyBindGroupWithAutoLayoutGuard(
    proc,
    pass,
    true,
    0,
    930,
    res1.remappedBg,
    handler.bindGroupDescriptors.get(930),
    null,
    true, // isAlreadyRemapped=true, but for pipe1 NOT pipe2!
    handler,
    null,
    proc._passControl
  );
  assert.ok(res2.remappedBg);
  assert.notEqual(res2.remappedBg, res1.remappedBg, 'must NOT reuse pipe1 remapped BG on pipe2');
  assert.equal(res2.remappedBg._remappedForPipeline, pipe2);

  pass.dispatchWorkgroups(16, 16, 16);
  pass.end();
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));

  handler.destroy();
  proc.destroy();
});

test('7. Fix 2 + Fix 4: cross-draw Storage(write-only)->Storage(write-only) splits pass, boundResource.texture alias detection triggers resolver, and mismatched explicit render BGL skips cleanly', () => {
  const gpu = createStrictIter13MockGpu({ simulateScratchDescriptor: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);
  handler._reuseRenderPassDescScratch = true;

  const fsWrite = `
    @group(0) @binding(0) var t_rw: texture_storage_2d<rgba8unorm, write>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      textureStore(t_rw, vec2<i32>(0, 0), vec4<f32>(1.0));
      return vec4<f32>(1.0);
    }
  `;
  const fsUniform = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return u0; }
  `;

  const stream = concat(
    createTexture2Packet(950, { formatCode: FMT.RGBA8_UNORM, usage: 0x10 }),
    createTexture2Packet(951, { width: 64, height: 64, formatCode: FMT.RGBA8_UNORM, usage: 0x04 | 0x08 | 0x01 | 0x02 }),
    createShaderPacket(960, 0, SIMPLE_VS),
    createShaderPacket(961, 1, fsWrite),
    createShaderPacket(962, 1, fsUniform),
    createBindGroupLayoutPacket(970, [
      { binding: 0, visibility: 2, type: 3, subtype: 0, storageFormat: FMT.RGBA8_UNORM },
    ]),
    createBindGroupLayoutPacket(971, [
      { binding: 0, visibility: 2, type: 0, subtype: 0, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(975, [970]),
    createPipelineLayoutPacket(976, [971]),
    createBindGroup2Packet(980, 970, [{ binding: 0, type: 1, id: 951 }]),
    createRenderPipeline2Packet({ id: 990, vsId: 960, fsId: 961, layoutId: 975, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createRenderPipeline2Packet({ id: 991, vsId: 960, fsId: 962, layoutId: 976, targets: [{ format: FMT.RGBA8_UNORM }] }),
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 950, loadOp: 2, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [990]),
    setBindGroup2Packet(0, 980),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    // Second draw writing same storage texture 951 -> splits pass cleanly
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    // Switch to explicit render pipeline 991 (expects BGL 971) while group 0 still has bg 980 (BGL 970) -> skips draw cleanly!
    u32Packet(OPCODES.SET_PIPELINE, [991]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.equal(gpu.validationErrors.length, 0, gpu.validationErrors.join('; '));
  assert.equal(gpu.renderPasses.length, 2, 'write->write storage texture draws must split render pass');
  assert.equal(gpu.renderPasses[0].draws.length, 1);
  assert.equal(gpu.renderPasses[1].draws.length, 1, 'mismatched explicit render BGL draw must be skipped');
  const stats = proc._passDispatch.getGuardStats();
  assert.equal(stats.crossDrawPassSplits, 1);
  assert.equal(
    stats.bglMismatchDrawSkips + (handler.telemetry?.skippedUnboundPassOps || 0),
    1,
    'mismatched explicit render BGL draw must be skipped (via render_state_packets early-skip or wgpu_pass_dispatch late-skip)'
  );

  // Direct unit check on wgpu_pass_dispatch late-guard for mismatched explicit render BGL
  {
    const directEnc = gpu.device.createCommandEncoder();
    const directRp = directEnc.beginRenderPass({
      colorAttachments: [{ view: proc.textures.get(950).createView(), loadOp: 'load', storeOp: 'store' }],
    });
    const dps = proc._presentState;
    dps.activePipelineId = 991;
    dps.activePipeline = proc.pipelines.get(991);
    dps.activePipelineMeta = proc._pipelineMeta.get(991);
    dps.activeGroupIds[0] = 980;
    dps.activeGroupBindGroups[0] = proc.bindGroups.get(980);
    dps.activeGroupDescs[0] = handler.bindGroupDescriptors.get(980);
    assert.equal(
      proc._passDispatch._ensureExplicitLayoutGroupsCompatible(proc, directRp, false, handler),
      false,
      'wgpu_pass_dispatch late-guard must reject mismatched explicit render BGL'
    );
    directRp.end();
  }

  // Also verify within-draw alias detection matches texture via boundResource.texture vs textureId
  const texObj = proc.textures.get(951);
  const aliasCalls = [];
  const origResolve = proc._passAliasResolver.resolvePassAliases.bind(proc._passAliasResolver);
  proc._passAliasResolver.resolvePassAliases = (enc, descs, dyn) => {
    aliasCalls.push(descs);
    return origResolve(enc, descs, dyn);
  };
  const enc = gpu.device.createCommandEncoder();
  const ps = proc._presentState;
  ps.encoder = enc;
  ps.activePassKind = 'render';
  ps.activeRenderPassDesc = {
    colorAttachments: [{ view: proc.textures.get(950).createView(), loadOp: 'load', storeOp: 'store' }],
  };
  ps.activePass = enc.beginRenderPass(ps.activeRenderPassDesc);
  ps.activeGroupDescs[0] = {
    entries: [
      { binding: 0, isWritableTexture: true, textureId: 951, texture: texObj },
      { binding: 1, isSampledTexture: true, boundResource: { texture: texObj } },
    ],
  };
  ps.activeGroupBindGroups[0] = proc.bindGroups.get(980);
  ps.bindGroupStateGen += 1;
  ps.aliasResolvedGen = -1;
  proc._passDispatch._resolveAliasesBeforeRenderDraw(proc);
  assert.equal(aliasCalls.length, 1, 'within-draw alias detection must match boundResource.texture against writable texture');
  if (ps.activePass) ps.activePass.end();

  handler.destroy();
  proc.destroy();
});

test('8. Classic Web Worker importScripts compatibility for wgpu_pass_dispatch.js', async () => {
  const fs = await import('node:fs');
  const vm = await import('node:vm');
  const code = fs.readFileSync(new URL('../web/workers/wgpu_pass_dispatch.js', import.meta.url), 'utf8');
  const sandbox = {
    globalThis: null,
    self: null,
    Uint8Array,
    Uint32Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    Object,
    Array,
    Number,
    Math,
    Boolean,
    String,
    Error,
    TypeError,
    Promise,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(code, sandbox);
  assert.ok(sandbox.PlayGta6WgpuPassDispatch);
  const ps = sandbox.PlayGta6WgpuPassDispatch.createInitialPresentState();
  assert.equal(ps.activeRenderPassIsSwapchain, false);
  assert.ok(ps.activeRenderPassReloadScratch);
  assert.ok(ps.renderPassReadTex instanceof Set);
  assert.ok(ps.renderPassWriteTex instanceof Set);
  assert.ok(ps.renderPassReadBuf instanceof Set);
  assert.ok(ps.renderPassWriteBuf instanceof Set);
});

