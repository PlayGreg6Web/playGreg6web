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
const rs = require('../web/workers/render_state_packets.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');

const {
  installRenderStatePackets,
  V2_OPCODES,
  SWAPCHAIN_TEXTURE_ID,
  TEXTURE_FORMAT_NAMES,
  VERTEX_FORMAT_NAMES,
} = rs;

const {
  KEY_SIZE,
  getOrCreatePassCompatibleRenderPipeline,
  hasNonKeepStencilOps,
  doesDepthStencilWriteStencil,
  buildVertexSlotMeta,
} = pipelineCodec;

const encoder = new TextEncoder();

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx < 0) throw new Error(`Unknown texture format: ${name}`);
  return idx;
}

function vertexFormatCodeOf(name) {
  const idx = VERTEX_FORMAT_NAMES.indexOf(name);
  if (idx < 0) throw new Error(`Unknown vertex format: ${name}`);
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

function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const v = new DataView(out.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function u32Packet(opcode, values) {
  const p = new Uint8Array(values.length * 4);
  const v = new DataView(p.buffer);
  for (let i = 0; i < values.length; i += 1) {
    v.setUint32(i * 4, values[i] >>> 0, true);
  }
  return packet(opcode, p);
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
  format = formatCodeOf('rgba8unorm'),
  usage = 0x10 | 0x04 | 0x02 | 0x01,
  sampleCount = 1,
} = {}) {
  const p = new Uint8Array(40);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, width, true);
  v.setUint32(8, height, true);
  v.setUint32(12, 1, true);
  v.setUint32(16, 1, true);
  v.setUint32(20, sampleCount, true);
  v.setUint32(24, usage, true);
  v.setUint8(28, 1); // 2d
  v.setUint8(29, format);
  return packet(V2_OPCODES.CREATE_TEXTURE2, p);
}

function bindGroupLayoutPacket(id, entries) {
  const p = new Uint8Array(24 + entries.length * 24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 24 + i * 24;
    v.setUint32(base + 0, e.binding, true);
    v.setUint32(base + 4, e.visibility ?? 7, true);
    v.setUint8(base + 8, e.type ?? 0);
    v.setUint8(base + 9, e.subtype ?? 0);
    v.setUint8(base + 10, e.dimension ?? 0);
    v.setUint8(base + 11, e.flags ?? 0);
    v.setUint8(base + 12, e.format ?? 0);
    v.setUint16(base + 14, e.bindingArraySize ?? 0, true);
    v.setBigUint64(base + 16, BigInt(e.minBindingSize ?? 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function pipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(24 + bglIds.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}

function bindGroup2Packet(id, layoutId, entries) {
  const p = new Uint8Array(16 + entries.length * 48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 16 + i * 48;
    v.setUint32(base + 0, e.binding, true);
    v.setUint32(base + 4, e.type ?? 0, true);
    v.setUint32(base + 8, e.id ?? 0, true);
    v.setBigUint64(base + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(base + 24, BigInt(e.size ?? 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, p);
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynOffsets = []) {
  const p = new Uint8Array(16 + dynOffsets.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, groupIndex, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynOffsets.length, true);
  for (let i = 0; i < dynOffsets.length; i += 1) {
    v.setUint32(16 + i * 4, dynOffsets[i] >>> 0, true);
  }
  return packet(V2_OPCODES.SET_BIND_GROUP2, p);
}

function buildRenderKey({
  colorFormats = ['rgba8unorm'],
  depthFormat = null,
  depthWriteEnabled = false,
  depthCompare = 0, // 0=undefined, 2=less, 4=less-equal, 8=always
  stencilFront = null,
  stencilBack = null,
  stencilReadMask = 0xff,
  stencilWriteMask = 0xff,
  topology = 0, // 0=triangle-list, 1=triangle-strip, 3=line-strip
  stripIndexFormat = 0, // 0=undefined, 1=uint16, 2=uint32
  sampleCount = 1,
  vertexBuffers = [],
  vertexAttributes = [],
} = {}) {
  const key = new Uint8Array(KEY_SIZE);
  const v = new DataView(key.buffer);
  // [20] color_target_count
  v.setUint32(20, colorFormats.length, true);
  // [24..119] 8 x 12-byte color targets
  for (let i = 0; i < colorFormats.length; i += 1) {
    const base = 24 + i * 12;
    const fmt = colorFormats[i];
    v.setUint8(base + 0, fmt ? formatCodeOf(fmt) : 0);
    v.setUint8(base + 1, 0); // blendEnable
    v.setUint8(base + 2, 0x0f); // writeMask ALL
  }
  // [120..151] depth-stencil (32B)
  if (depthFormat) {
    v.setUint8(120, formatCodeOf(depthFormat));
    v.setUint8(121, depthWriteEnabled ? 1 : 0);
    v.setUint8(122, depthCompare);
    const sf = stencilFront || {};
    const sb = stencilBack || {};
    v.setUint8(124, sf.compare ?? 8); // always
    v.setUint8(125, sf.failOp ?? 0); // keep
    v.setUint8(126, sf.depthFailOp ?? 0);
    v.setUint8(127, sf.passOp ?? 0);
    v.setUint8(128, sb.compare ?? 8);
    v.setUint8(129, sb.failOp ?? 0);
    v.setUint8(130, sb.depthFailOp ?? 0);
    v.setUint8(131, sb.passOp ?? 0);
    v.setUint32(132, stencilReadMask >>> 0, true);
    v.setUint32(136, stencilWriteMask >>> 0, true);
  }
  // [152..156] primitive (5B)
  v.setUint8(152, topology);
  v.setUint8(153, stripIndexFormat);
  // [160..168] multisample
  v.setUint32(160, sampleCount, true);
  v.setUint32(164, 0xffffffff, true);
  // [172] vertex_buffer_count, [176] vertex_attribute_count
  v.setUint32(172, vertexBuffers.length, true);
  v.setUint32(176, vertexAttributes.length, true);
  // [180..243] 8 x 8-byte vertex buffer layouts: u32 arrayStride, u8 stepMode
  for (let i = 0; i < vertexBuffers.length; i += 1) {
    const vb = vertexBuffers[i];
    if (!vb) continue;
    const base = 180 + i * 8;
    v.setUint32(base + 0, vb.arrayStride >>> 0, true);
    v.setUint8(base + 4, vb.stepMode === 'instance' ? 2 : 1);
  }
  // [244..371] 16 x 8-byte vertex attributes: u32 offset, u8 format, u8 shaderLocation, u8 bufferSlot
  for (let i = 0; i < vertexAttributes.length; i += 1) {
    const a = vertexAttributes[i];
    const base = 244 + i * 8;
    v.setUint32(base + 0, a.offset >>> 0, true);
    v.setUint8(base + 4, vertexFormatCodeOf(a.format));
    v.setUint8(base + 5, a.shaderLocation & 0xff);
    v.setUint8(base + 6, a.bufferSlot & 0xff);
  }
  return key;
}

function renderPipeline2Packet(id, vsId, fsId, layoutId, key) {
  const p = new Uint8Array(16 + KEY_SIZE);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  p.set(key, 16);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}

function computePipeline2Packet(id, csId, layoutId) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function beginRenderPassPacket({ colors = [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] } = {}) {
  const p = new Uint8Array(368);
  const v = new DataView(p.buffer);
  v.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i];
    const base = 8 + i * 40;
    v.setUint32(base + 0, c.textureId >>> 0, true);
    v.setUint8(base + 4, c.loadOp ?? 2);
    v.setUint8(base + 5, c.storeOp ?? 1);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, p);
}

function setIndexBufferPacket(bufferId, format = INDEX_FORMAT.UINT16, offset = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, bufferId, true);
  v.setUint32(4, format, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.SET_INDEX_BUFFER, p);
}

function drawPacket(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  return u32Packet(OPCODES.DRAW, [vertexCount, instanceCount, firstVertex, firstInstance]);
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

function createStrictDawnMock({ withPushErrorScope = true } = {}) {
  let nextHandle = 1;
  const validationErrors = [];
  const passCalls = [];
  const createdRenderPipelines = [];

  const swapchainTexture = {
    kind: 'GPUTexture',
    handle: nextHandle++,
    width: 256,
    height: 256,
    format: 'rgba8unorm',
    usage: 0x10 | 0x04 | 0x02 | 0x01,
    sampleCount: 1,
    mipLevelCount: 1,
    depthOrArrayLayers: 1,
    dimension: '2d',
    createView() {
      return { kind: 'GPUTextureView', handle: nextHandle++, texture: swapchainTexture };
    },
  };

  function validatePassBindings(kind, opName, pipeline, boundGroups) {
    if (!pipeline) {
      validationErrors.push(`${kind}.${opName}: No pipeline set`);
      return;
    }
    const layout = pipeline.desc && pipeline.desc.layout;
    if (layout && typeof layout === 'object' && Array.isArray(layout.bindGroupLayouts)) {
      for (let g = 0; g < layout.bindGroupLayouts.length; g += 1) {
        const expectedBgl = layout.bindGroupLayouts[g];
        if (!expectedBgl || (Array.isArray(expectedBgl.desc && expectedBgl.desc.entries) && expectedBgl.desc.entries.length === 0)) {
          continue;
        }
        const boundBg = boundGroups[g];
        if (!boundBg) {
          validationErrors.push(`${kind}.${opName}: required @group(${g}) is unbound`);
        } else if (boundBg.desc && boundBg.desc.layout !== expectedBgl) {
          validationErrors.push(
            `${kind}.${opName}: @group(${g}) BGL mismatch (bound=${boundBg.desc.layout && boundBg.desc.layout.handle}, expected=${expectedBgl.handle})`
          );
        }
      }
    }
  }

  const device = {
    limits: {
      maxBindGroups: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 8,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 4,
      maxComputeWorkgroupsPerDimension: 65535,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxVertexBuffers: 8,
      maxVertexBufferArrayStride: 2048,
      maxVertexAttributes: 16,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 32,
    },
    features: new Set(),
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
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        desc,
        destroyed: false,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', handle: nextHandle++, texture: tex, viewDesc };
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, bindGroupLayouts: desc.bindGroupLayouts, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc };
    },
    createRenderPipeline(desc) {
      const autoBgls = new Map();
      const pipe = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(idx) {
          if (!autoBgls.has(idx)) {
            autoBgls.set(idx, { kind: 'GPUBindGroupLayout', handle: nextHandle++, autoIndex: idx });
          }
          return autoBgls.get(idx);
        },
      };
      createdRenderPipelines.push(pipe);
      return pipe;
    },
    createComputePipeline(desc) {
      const autoBgls = new Map();
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(idx) {
          if (!autoBgls.has(idx)) {
            autoBgls.set(idx, { kind: 'GPUBindGroupLayout', handle: nextHandle++, autoIndex: idx });
          }
          return autoBgls.get(idx);
        },
      };
    },
    createCommandEncoder() {
      return {
        beginRenderPass(desc) {
          let activePipeline = null;
          let boundIb = null;
          const boundGroups = [null, null, null, null];
          return {
            setPipeline(p) {
              activePipeline = p;
              passCalls.push({ pass: 'render', op: 'setPipeline', pipeline: p });
            },
            setBindGroup(idx, bg, offsets) {
              boundGroups[idx] = bg;
              passCalls.push({ pass: 'render', op: 'setBindGroup', idx, bg, offsets });
            },
            setVertexBuffer() {},
            setIndexBuffer(buf, fmt, off) {
              boundIb = { buf, fmt, off };
              passCalls.push({ pass: 'render', op: 'setIndexBuffer', buf, fmt, off });
            },
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw(vc, ic, fv, fi) {
              validatePassBindings('render', 'draw', activePipeline, boundGroups);
              passCalls.push({ pass: 'render', op: 'draw', args: [vc, ic, fv, fi], pipeline: activePipeline });
            },
            drawIndexed(ic, inst, fi, bv, finst) {
              if (!boundIb || !boundIb.buf || boundIb.buf.destroyed) {
                validationErrors.push('render.drawIndexed: no valid index buffer set');
              }
              validatePassBindings('render', 'drawIndexed', activePipeline, boundGroups);
              passCalls.push({
                pass: 'render',
                op: 'drawIndexed',
                args: [ic, inst, fi, bv, finst],
                pipeline: activePipeline,
              });
            },
            drawIndirect() {},
            drawIndexedIndirect() {},
            end() {
              passCalls.push({ pass: 'render', op: 'end' });
            },
          };
        },
        beginComputePass() {
          let activePipeline = null;
          const boundGroups = [null, null, null, null];
          return {
            setPipeline(p) {
              activePipeline = p;
              passCalls.push({ pass: 'compute', op: 'setPipeline', pipeline: p });
            },
            setBindGroup(idx, bg, offsets) {
              boundGroups[idx] = bg;
              passCalls.push({ pass: 'compute', op: 'setBindGroup', idx, bg, offsets });
            },
            dispatchWorkgroups(x, y, z) {
              validatePassBindings('compute', 'dispatchWorkgroups', activePipeline, boundGroups);
              passCalls.push({ pass: 'compute', op: 'dispatchWorkgroups', args: [x, y, z], pipeline: activePipeline });
            },
            dispatchWorkgroupsIndirect() {},
            end() {
              passCalls.push({ pass: 'compute', op: 'end' });
            },
          };
        },
        copyBufferToBuffer() {},
        copyTextureToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer', handle: nextHandle++ }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };
  if (withPushErrorScope) {
    device.pushErrorScope = () => {};
    device.popErrorScope = async () => null;
  }

  const ctx = {
    canvas: { width: 256, height: 256 },
    getCurrentTexture: () => swapchainTexture,
  };

  return { device, ctx, validationErrors, passCalls, createdRenderPipelines };
}

// ---------------------------------------------------------------------------
// 1. Explicit-layout render pipeline unbound @group(1..3) & BGL-mismatch checks
// ---------------------------------------------------------------------------

test('Fix 1a: explicit-layout render pipeline skips draws with unbound @group(1..3) and executes once all required groups are bound', () => {
  const gpu = createStrictDawnMock();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsMulti = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @group(1) @binding(0) var<uniform> u1: vec4<f32>;
    @group(3) @binding(0) var<storage, read> s3: array<u32>;
    @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u0 + u1 + vec4<f32>(f32(s3[0])); }
  `;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  const setup = concat(
    createShaderPacket(1, 0, vsMulti),
    createShaderPacket(2, 1, fsSimple),
    createBufferPacket(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256),
    createBufferPacket(11, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 256),
    bindGroupLayoutPacket(20, [{ binding: 0, visibility: 1, type: 0, subtype: 0, minBindingSize: 16 }]), // group 0
    bindGroupLayoutPacket(21, [{ binding: 0, visibility: 1, type: 0, subtype: 0, minBindingSize: 16 }]), // group 1
    bindGroupLayoutPacket(23, [{ binding: 0, visibility: 1, type: 0, subtype: 2, minBindingSize: 16 }]), // group 3 (ro-storage)
    pipelineLayoutPacket(30, [20, 21, 0, 23]), // groups 0, 1, 3 required; group 2 empty
    renderPipeline2Packet(40, 1, 2, 30, buildRenderKey({ colorFormats: ['rgba8unorm'] })),
    bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]),
    bindGroup2Packet(51, 21, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]),
    bindGroup2Packet(53, 23, [{ binding: 0, type: 0, id: 11, offset: 0, size: 64 }])
  );
  proc.executeCommandBuffer(setup);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const frame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket(),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    // Bind ONLY @group(0) -> @group(1) and @group(3) missing -> MUST skip!
    setBindGroup2Packet(0, 50),
    drawPacket(3, 1, 0, 0),
    // Bind @group(1) too -> @group(3) still missing -> MUST skip!
    setBindGroup2Packet(1, 51),
    drawPacket(3, 1, 0, 0),
    // Bind @group(3) -> all required groups (0, 1, 3) bound -> MUST execute!
    setBindGroup2Packet(3, 53),
    drawPacket(6, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // Second pass: bind groups reset -> drawing with only group 0 again MUST skip!
    beginRenderPassPacket(),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(frame);

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn validation errors on unbound @group(1..3)');
  const draws = gpu.passCalls.filter((c) => c.op === 'draw');
  assert.equal(draws.length, 1, 'only the fully bound draw must execute');
  assert.deepEqual(draws[0].args, [6, 1, 0, 0]);
  assert.equal(handler.getTelemetry().skippedUnboundPassOps, 3);

  handler.destroy();
  proc.destroy();
});

test('Fix 1b: setPipeline invalidates stale BGL-mismatched groups 0..3 and post-setPipeline wrong-BGL setBindGroup2 is blocked for both render and compute', () => {
  const gpu = createStrictDawnMock();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsUniformG0UniformG1 = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @group(1) @binding(0) var<uniform> u1: vec4<f32>;
    @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u0 + u1; }
  `;
  const vsUniformG0StorageG1 = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @group(1) @binding(0) var<storage, read> s1: array<vec4<f32>>;
    @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u0 + s1[0]; }
  `;
  const vsStorageG0 = `
    @group(0) @binding(0) var<storage, read> s0: array<vec4<f32>>;
    @vertex fn vs_main() -> @builtin(position) vec4<f32> { return s0[0]; }
  `;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  const csUniformG0StorageG1 = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @group(1) @binding(0) var<storage, read_write> s1: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { s1[0] = u32(u0.x); }
  `;

  const setup = concat(
    createShaderPacket(1, 0, vsUniformG0UniformG1),
    createShaderPacket(2, 0, vsUniformG0StorageG1),
    createShaderPacket(3, 0, vsStorageG0),
    createShaderPacket(4, 1, fsSimple),
    createShaderPacket(5, 2, csUniformG0StorageG1),
    createBufferPacket(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 512),
    // Distinct BGLs
    bindGroupLayoutPacket(20, [{ binding: 0, visibility: 7, type: 0, subtype: 0, minBindingSize: 16 }]), // BGL 20: uniform
    bindGroupLayoutPacket(21, [{ binding: 0, visibility: 7, type: 0, subtype: 0, minBindingSize: 16 }]), // BGL 21: uniform (distinct ID!)
    bindGroupLayoutPacket(22, [{ binding: 0, visibility: 7, type: 0, subtype: 2, minBindingSize: 16 }]), // BGL 22: read-only storage
    bindGroupLayoutPacket(23, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }]), // BGL 23: rw storage (compute)
    // Pipeline layouts
    pipelineLayoutPacket(30, [20, 21]), // Render P40: [BGL 20, BGL 21]
    pipelineLayoutPacket(31, [20, 22]), // Render P41: [BGL 20, BGL 22]
    pipelineLayoutPacket(32, [22]),     // Render P42: [BGL 22] (group 0 differs from BGL 20!)
    pipelineLayoutPacket(33, [20, 23]), // Compute C43: [BGL 20, BGL 23]
    // Pipelines
    renderPipeline2Packet(40, 1, 4, 30, buildRenderKey()),
    renderPipeline2Packet(41, 2, 4, 31, buildRenderKey()),
    renderPipeline2Packet(42, 3, 4, 32, buildRenderKey()),
    computePipeline2Packet(43, 5, 33),
    // Bind groups
    bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]), // BG 50 (BGL 20)
    bindGroup2Packet(51, 21, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]), // BG 51 (BGL 21)
    bindGroup2Packet(52, 22, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]), // BG 52 (BGL 22)
    bindGroup2Packet(53, 23, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }])  // BG 53 (BGL 23)
  );
  proc.executeCommandBuffer(setup);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const frame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket(),
    // (1) P40 with valid [50 (BGL20), 51 (BGL21)] -> executes!
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    setBindGroup2Packet(1, 51),
    drawPacket(3, 1, 0, 0),
    // (2) Switch to P41 ([BGL20, BGL22]): group 1 has stale BGL21 -> MUST skip!
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    drawPacket(4, 1, 0, 0),
    // (3) Bind WRONG BGL (51 -> BGL21) to group 1 AFTER setPipeline(41) -> MUST still skip!
    setBindGroup2Packet(1, 51),
    drawPacket(5, 1, 0, 0),
    // (4) Bind right BGL (52 -> BGL22) to group 1 -> executes!
    setBindGroup2Packet(1, 52),
    drawPacket(6, 1, 0, 0),
    // (5) Switch to P42 ([BGL22]): group 0 has stale BGL20 -> MUST skip even though live group 0 exists!
    u32Packet(OPCODES.SET_PIPELINE, [42]),
    drawPacket(7, 1, 0, 0),
    // (6) Bind WRONG BGL (50 -> BGL20) to group 0 AFTER setPipeline(42) -> MUST skip!
    setBindGroup2Packet(0, 50),
    drawPacket(8, 1, 0, 0),
    // (7) Pre-bind BG 52 (BGL22) at group 0 (still on P42 -> executes!)
    setBindGroup2Packet(0, 52),
    drawPacket(9, 1, 0, 0),
    // (8) D3D12 order: bind BG 50 (BGL20, mismatches P42) then switch to P41 ([BGL20, BGL22] where group 1 is still BG 52!) -> executes!
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    drawPacket(12, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // (9) Compute pass: C43 expects [BGL20, BGL23]
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [43]),
    setBindGroup2Packet(0, 50),
    // Bind WRONG BGL (52 -> BGL22) at group 1 AFTER setComputePipeline(43) -> MUST skip!
    setBindGroup2Packet(1, 52),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    // Bind right BGL (53 -> BGL23) at group 1 -> executes!
    setBindGroup2Packet(1, 53),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
    // Bind WRONG BGL (52 -> BGL22) at group 0 AFTER setComputePipeline(43) -> MUST skip!
    setBindGroup2Packet(0, 52),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [3, 1, 1]),
    packet(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(frame);

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn validation errors across render & compute BGL mismatches');
  const draws = gpu.passCalls.filter((c) => c.op === 'draw');
  assert.deepEqual(
    draws.map((d) => d.args[0]),
    [3, 6, 9, 12],
    'only compatible render draws (3, 6, 9, 12) must execute'
  );
  const dispatches = gpu.passCalls.filter((c) => c.op === 'dispatchWorkgroups');
  assert.deepEqual(
    dispatches.map((d) => d.args),
    [[2, 1, 1]],
    'only compatible compute dispatch ([2, 1, 1]) must execute'
  );
  assert.equal(handler.getTelemetry().skippedUnboundPassOps, 6, '4 render skips + 2 compute skips');

  handler.destroy();
  proc.destroy();
});

test('Fix 1c: layout:auto render pipeline still remaps bind groups dynamically without false BGL-mismatch rejection', () => {
  const gpu = createStrictDawnMock();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsUniform = `
    @group(0) @binding(0) var<uniform> u0: vec4<f32>;
    @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u0; }
  `;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  const setup = concat(
    createShaderPacket(1, 0, vsUniform),
    createShaderPacket(2, 1, fsSimple),
    createBufferPacket(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256),
    // Deliberately incompatible BGL (storage vs WGSL uniform) -> triggers layout:'auto' remap!
    bindGroupLayoutPacket(20, [{ binding: 0, visibility: 1, type: 0, subtype: 1, minBindingSize: 16 }]),
    pipelineLayoutPacket(30, [20]),
    renderPipeline2Packet(40, 1, 2, 30, buildRenderKey()),
    bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }])
  );
  proc.executeCommandBuffer(setup);
  assert.equal(handler.renderPipelineAutoLayoutMeta.get(40)?.autoLayoutRemap, true);

  const frame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket(),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 50),
    drawPacket(3, 1, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(frame);

  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.passCalls.filter((c) => c.op === 'draw').length, 1);

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 2. Direct drawIndexed guarded on hasIndexBufferInPass
// ---------------------------------------------------------------------------

test('Fix 2: direct drawIndexed is skipped when no valid index buffer is bound in pass and executes once a valid INDEX buffer is bound', () => {
  const gpu = createStrictDawnMock({ withPushErrorScope: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsSimple = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  const setup = concat(
    createShaderPacket(1, 0, vsSimple),
    createShaderPacket(2, 1, fsSimple),
    createBufferPacket(10, BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST, 64), // valid INDEX buffer
    createBufferPacket(11, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64), // missing INDEX usage!
    createBufferPacket(12, BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST, 64), // will be destroyed
    createTexture2Packet({ id: 20, width: 64, height: 64 }),
    renderPipeline2Packet(40, 1, 2, 0, buildRenderKey())
  );
  proc.executeCommandBuffer(setup);
  proc.buffers.get(12).destroy();

  const frame = concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket(),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    // (1) No setIndexBuffer yet -> MUST skip!
    drawIndexedPacket(3, 1, 0, 0, 0),
    // (2) Non-INDEX buffer -> MUST skip!
    setIndexBufferPacket(11, INDEX_FORMAT.UINT16, 0),
    drawIndexedPacket(3, 1, 0, 0, 0),
    // (3) Destroyed INDEX buffer -> MUST skip!
    setIndexBufferPacket(12, INDEX_FORMAT.UINT16, 0),
    drawIndexedPacket(3, 1, 0, 0, 0),
    // (4) Valid INDEX buffer -> MUST execute!
    setIndexBufferPacket(10, INDEX_FORMAT.UINT16, 0),
    drawIndexedPacket(6, 1, 0, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    // (5) Fresh render pass without setIndexBuffer -> MUST skip!
    beginRenderPassPacket(),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    drawIndexedPacket(9, 1, 0, 0, 0),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  );
  proc.executeCommandBuffer(frame);

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn validation errors on unindexed drawIndexed');
  const indexedDraws = gpu.passCalls.filter((c) => c.op === 'drawIndexed');
  assert.equal(indexedDraws.length, 1, 'only drawIndexed after valid setIndexBuffer must execute');
  assert.deepEqual(indexedDraws[0].args, [6, 1, 0, 0, 0]);
  assert.equal(handler.getTelemetry().skippedUnboundPassOps, 4);

  handler.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 3. depthReadOnly / stencilReadOnly pass-compatible render pipeline variants + VB/strip metadata
// ---------------------------------------------------------------------------

test('Fix 3a: installRenderPipeline records non-enumerable depthWriteEnabled, writesStencil, vertexSlotMeta, and stripIndexFormat on _pipelineMeta & sidecar', async () => {
  const gpu = createStrictDawnMock();
  // Enable async pipeline compilation so installRenderPipeline populates _pipelineMeta directly
  // after CreateRenderPipeline2 returns (matching real browser async PSO path).
  gpu.device.createRenderPipelineAsync = async (desc) => gpu.device.createRenderPipeline(desc);
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsSimple = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  // Pipeline 100: depth24plus-stencil8, depthWrite=true, stencil writeMask=0xff, front passOp=replace (2),
  // triangle-strip + uint16 stripIndexFormat, sparse VBs [null, slot1(stride=24, vertex), slot2(stride=16, instance)]
  const key100 = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    depthWriteEnabled: true,
    depthCompare: 4, // less-equal
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 2 }, // equal, replace
    stencilBack: { compare: 8, failOp: 0, depthFailOp: 0, passOp: 0 },
    stencilReadMask: 0xff,
    stencilWriteMask: 0xff,
    topology: 1, // triangle-strip
    stripIndexFormat: 1, // uint16
    vertexBuffers: [
      null,
      { arrayStride: 24, stepMode: 'vertex' },
      { arrayStride: 16, stepMode: 'instance' },
    ],
    vertexAttributes: [
      { offset: 0, format: 'float32x3', shaderLocation: 0, bufferSlot: 1 }, // 0 + 12 = 12
      { offset: 12, format: 'float32x2', shaderLocation: 1, bufferSlot: 1 }, // 12 + 8 = 20
      { offset: 0, format: 'float32x4', shaderLocation: 2, bufferSlot: 2 }, // 0 + 16 = 16
    ],
  });

  // Pipeline 101: depth24plus-stencil8, depthWrite=false, stencilWriteMask=0, front passOp=replace -> writesStencil MUST be false!
  const key101 = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    depthWriteEnabled: false,
    depthCompare: 4,
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 2 },
    stencilWriteMask: 0,
  });

  // Pipeline 102: depth32float (NO stencil aspect!), depthWrite=true, front passOp=replace -> writesStencil MUST be false!
  const key102 = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth32float',
    depthWriteEnabled: true,
    depthCompare: 2,
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 2 },
    stencilWriteMask: 0xff,
  });

  // Pipeline 103: depth24plus-stencil8, depthWrite=false, stencilWriteMask=0xff, ALL ops keep -> writesStencil MUST be false!
  const key103 = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    depthWriteEnabled: false,
    depthCompare: 4,
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 0 },
    stencilBack: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 0 },
    stencilWriteMask: 0xff,
  });

  const setup = concat(
    createShaderPacket(1, 0, vsSimple),
    createShaderPacket(2, 1, fsSimple),
    renderPipeline2Packet(100, 1, 2, 0, key100),
    renderPipeline2Packet(101, 1, 2, 0, key101),
    renderPipeline2Packet(102, 1, 2, 0, key102),
    renderPipeline2Packet(103, 1, 2, 0, key103)
  );
  proc.executeCommandBuffer(setup);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  if (typeof proc.flushAsyncPipelines === 'function') {
    await proc.flushAsyncPipelines();
  } else {
    await new Promise((r) => setTimeout(r, 20));
  }

  const meta100 = proc._pipelineMeta.get(100);
  assert.ok(meta100);
  // Non-enumerable check: must NOT pollute Object.keys(meta)
  const ownKeys = Object.keys(meta100);
  assert.equal(ownKeys.includes('depthWriteEnabled'), false);
  assert.equal(ownKeys.includes('writesStencil'), false);
  assert.equal(ownKeys.includes('vertexSlotMeta'), false);
  assert.equal(ownKeys.includes('stripIndexFormat'), false);

  assert.equal(meta100.depthWriteEnabled, true);
  assert.equal(meta100.writesStencil, true);
  assert.equal(meta100.stripIndexFormat, 'uint16');
  assert.deepEqual(meta100.vertexSlotMeta, [
    { slot: 1, arrayStride: 24, stepMode: 'vertex', minVertexBytes: 20 },
    { slot: 2, arrayStride: 16, stepMode: 'instance', minVertexBytes: 16 },
  ]);

  const meta101 = proc._pipelineMeta.get(101);
  assert.equal(meta101.depthWriteEnabled, false);
  assert.equal(meta101.writesStencil, false, 'stencilWriteMask=0 must report writesStencil=false');
  assert.equal(meta101.stripIndexFormat, null);
  assert.deepEqual(meta101.vertexSlotMeta, []);

  const meta102 = proc._pipelineMeta.get(102);
  assert.equal(meta102.depthWriteEnabled, true);
  assert.equal(meta102.writesStencil, false, 'depth32float has no stencil aspect -> writesStencil=false');

  const meta103 = proc._pipelineMeta.get(103);
  assert.equal(meta103.depthWriteEnabled, false);
  assert.equal(meta103.writesStencil, false, 'all keep ops -> writesStencil=false');

  // Pure helper edge cases
  assert.equal(hasNonKeepStencilOps({ stencilFront: { failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' } }), false);
  assert.equal(hasNonKeepStencilOps({ stencilBack: { depthFailOp: 'invert' } }), true);
  assert.equal(
    doesDepthStencilWriteStencil({ format: 'depth24plus-stencil8', stencilFront: { passOp: 'replace' } }),
    true,
    'omitted stencilWriteMask defaults to 0xffffffff (non-zero)'
  );
  assert.equal(
    doesDepthStencilWriteStencil({ format: 'depth32float', stencilFront: { passOp: 'replace' } }),
    false
  );
  assert.deepEqual(
    buildVertexSlotMeta([
      null,
      { arrayStride: 0, stepMode: 'vertex', attributes: [{ offset: 4, format: 'unorm10-10-10-2' }] },
    ]),
    [{ slot: 1, arrayStride: 0, stepMode: 'vertex', minVertexBytes: 8 }]
  );

  handler.destroy();
  proc.destroy();
});

test('Fix 3b: getOrCreatePassCompatibleRenderPipeline creates & caches depthReadOnly / stencilReadOnly variants, preserves fast-path, and survives sidecar-only lookup', () => {
  const gpu = createStrictDawnMock();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const vsSimple = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsSimple = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;

  // Pipeline 200: writes BOTH depth and stencil (depth24plus-stencil8)
  const keyWriteBoth = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    depthWriteEnabled: true,
    depthCompare: 4, // less-equal
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 1, passOp: 2 }, // equal, keep, zero, replace
    stencilBack: { compare: 5, failOp: 2, depthFailOp: 0, passOp: 0 }, // greater, replace, keep, keep
    stencilReadMask: 0x0f,
    stencilWriteMask: 0xff,
  });

  // Pipeline 201: writes NEITHER depth nor stencil (already read-only compatible)
  const keyReadOnly = buildRenderKey({
    colorFormats: ['rgba8unorm'],
    depthFormat: 'depth24plus-stencil8',
    depthWriteEnabled: false,
    depthCompare: 4,
    stencilFront: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 0 },
    stencilBack: { compare: 3, failOp: 0, depthFailOp: 0, passOp: 0 },
    stencilWriteMask: 0xff,
  });

  const setup = concat(
    createShaderPacket(1, 0, vsSimple),
    createShaderPacket(2, 1, fsSimple),
    renderPipeline2Packet(200, 1, 2, 0, keyWriteBoth),
    renderPipeline2Packet(201, 1, 2, 0, keyReadOnly)
  );
  proc.executeCommandBuffer(setup);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const base200 = proc.pipelines.get(200);
  const base201 = proc.pipelines.get(201);
  const countBefore = gpu.createdRenderPipelines.length;

  // 1) Backward-compatible 5-arg call -> O(1) fast-path returns basePipeline directly
  assert.equal(
    getOrCreatePassCompatibleRenderPipeline(handler, 200, ['rgba8unorm'], 'depth24plus-stencil8', 1),
    base200
  );
  assert.equal(
    getOrCreatePassCompatibleRenderPipeline(handler, 200, ['rgba8unorm'], 'depth24plus-stencil8', 1, false, false),
    base200
  );
  // 2) Already read-only pipeline 201 with depthReadOnly=true, stencilReadOnly=true -> O(1) fast-path!
  assert.equal(
    getOrCreatePassCompatibleRenderPipeline(handler, 201, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, true),
    base201
  );
  assert.equal(gpu.createdRenderPipelines.length, countBefore, 'fast-paths must allocate 0 variants');

  // 3) depthReadOnly=true, stencilReadOnly=false on pipeline 200 -> variant disables depthWrite, keeps stencil writes & depthCompare
  const droOnly = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['rgba8unorm'],
    'depth24plus-stencil8',
    1,
    true,
    false
  );
  assert.ok(droOnly && droOnly !== base200);
  assert.equal(droOnly.desc.depthStencil.depthWriteEnabled, false);
  assert.equal(droOnly.desc.depthStencil.depthCompare, 'less-equal');
  assert.equal(droOnly.desc.depthStencil.stencilWriteMask, 0xff);
  assert.equal(droOnly.desc.depthStencil.stencilFront.passOp, 'replace');
  // Cache hit on repeat call
  assert.equal(
    getOrCreatePassCompatibleRenderPipeline(handler, 200, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, false),
    droOnly
  );
  assert.equal(gpu.createdRenderPipelines.length, countBefore + 1);

  // 4) depthReadOnly=false, stencilReadOnly=true on pipeline 200 -> variant keeps depthWrite=true, disables stencil writes while preserving compare!
  const sroOnly = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['rgba8unorm'],
    'depth24plus-stencil8',
    1,
    false,
    true
  );
  assert.ok(sroOnly && sroOnly !== base200 && sroOnly !== droOnly);
  assert.equal(sroOnly.desc.depthStencil.depthWriteEnabled, true);
  assert.equal(sroOnly.desc.depthStencil.stencilWriteMask, 0);
  assert.deepEqual(sroOnly.desc.depthStencil.stencilFront, {
    compare: 'equal',
    failOp: 'keep',
    depthFailOp: 'keep',
    passOp: 'keep',
  });
  assert.deepEqual(sroOnly.desc.depthStencil.stencilBack, {
    compare: 'greater',
    failOp: 'keep',
    depthFailOp: 'keep',
    passOp: 'keep',
  });

  // 5) BOTH depthReadOnly=true AND stencilReadOnly=true -> disables both while preserving compare ops!
  const bothRo = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['rgba8unorm'],
    'depth24plus-stencil8',
    1,
    true,
    true
  );
  assert.ok(bothRo && bothRo !== base200 && bothRo !== droOnly && bothRo !== sroOnly);
  assert.equal(bothRo.desc.depthStencil.depthWriteEnabled, false);
  assert.equal(bothRo.desc.depthStencil.depthCompare, 'less-equal');
  assert.equal(bothRo.desc.depthStencil.stencilWriteMask, 0);
  assert.equal(bothRo.desc.depthStencil.stencilFront.compare, 'equal');
  assert.equal(bothRo.desc.depthStencil.stencilFront.passOp, 'keep');
  assert.equal(bothRo.desc.depthStencil.stencilBack.compare, 'greater');
  assert.equal(bothRo.desc.depthStencil.stencilBack.failOp, 'keep');

  // Verify original template was NEVER mutated (subsequent normal bgra8unorm variant still writes depth & stencil)!
  const rwBgra = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['bgra8unorm'],
    'depth24plus-stencil8',
    1,
    false,
    false
  );
  assert.ok(rwBgra && rwBgra !== base200);
  assert.equal(rwBgra.desc.depthStencil.depthWriteEnabled, true);
  assert.equal(rwBgra.desc.depthStencil.stencilWriteMask, 0xff);
  assert.equal(rwBgra.desc.depthStencil.stencilFront.passOp, 'replace');

  // Verify cache keys contain |dro:...|sro:... (structural base pipeline key, not guest pipelineId)
  const cacheKeys = Array.from(proc._passCompatibleRenderPipelines.entries.keys());
  assert.ok(cacheKeys.some((k) => k.endsWith('|rgba8unorm|d:depth24plus-stencil8|s:1|dro:1|sro:0')));
  assert.ok(cacheKeys.some((k) => k.endsWith('|rgba8unorm|d:depth24plus-stencil8|s:1|dro:0|sro:1')));
  assert.ok(cacheKeys.some((k) => k.endsWith('|rgba8unorm|d:depth24plus-stencil8|s:1|dro:1|sro:1')));

  // 6) Overwrite _pipelineMeta with minimal object (simulating downstream overwrite) -> sidecar WeakMap still enforces depthReadOnly/stencilReadOnly!
  proc._pipelineMeta.set(200, { id: 200 });
  const sidecarBoth = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['bgra8unorm'],
    'depth24plus-stencil8',
    1,
    true,
    true
  );
  assert.ok(sidecarBoth && sidecarBoth !== base200);
  assert.equal(sidecarBoth.desc.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(sidecarBoth.desc.depthStencil.depthWriteEnabled, false);
  assert.equal(sidecarBoth.desc.depthStencil.stencilWriteMask, 0);

  handler.destroy();
  proc.destroy();
});

test('Fix 3c: classic Web Worker VM loads updated pipeline_packet_codec.js and render_state_packets.js cleanly twice', () => {
  const ctx = vm.createContext({
    console,
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    RangeError,
  });
  ctx.globalThis = ctx;
  ctx.self = ctx;
  ctx.importScripts = (...files) => {
    for (const f of files) {
      const fullPath = path.join(WORKERS_DIR, f.replace(/^\.\//, ''));
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: path.basename(fullPath) });
    }
  };
  ctx.importScripts('./pipeline_packet_codec.js', './render_state_packets.js');
  ctx.importScripts('./pipeline_packet_codec.js', './render_state_packets.js');

  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.getOrCreatePassCompatibleRenderPipeline, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.hasNonKeepStencilOps, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.buildVertexSlotMeta, 'function');
  assert.equal(typeof ctx.PlayGta6RenderState.installRenderStatePackets, 'function');
});
