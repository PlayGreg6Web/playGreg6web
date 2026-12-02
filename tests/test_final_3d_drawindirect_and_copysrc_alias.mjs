import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  V2_OPCODES,
} = require('../web/workers/render_state_packets.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { KEY_OFFSET, KEY_SIZE } = require('../web/workers/pipeline_packet_codec.js');
const { SENTINEL_BOUND_BIND_GROUP } = require('../web/workers/wgpu_pass_dispatch.js');

const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
const TEX_USAGE = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};
const BUF_USAGE = {
  COPY_SRC: 0x04,
  COPY_DST: 0x08,
  UNIFORM: 0x40,
  STORAGE: 0x80,
  INDIRECT: 0x100,
};

function fmtCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx <= 0) throw new Error(`Unknown texture format: ${name}`);
  return idx;
}

const FMT = {
  RGBA8_UNORM: fmtCode('rgba8unorm'),
  BGRA8_UNORM: fmtCode('bgra8unorm'),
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

function createTexture2Packet(
  id,
  {
    width = 1280,
    height = 720,
    depthOrArrayLayers = 1,
    mipLevelCount = 1,
    sampleCount = 1,
    dimension = 1,
    formatCode = FMT.RGBA8_UNORM,
    usage = TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
  } = {}
) {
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

function createTextureV1Packet(id, width, height, formatEnum, usage) {
  return u32Packet(OPCODES.CREATE_TEXTURE, [id, width, height, 1, 1, formatEnum, usage, 1]);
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
  v.setUint8(k + 122, 2);
  v.setUint8(k + 152, 3);
  v.setUint32(k + 160, sampleCount, true);
  v.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function beginRenderPassPacket({ colors = [] } = {}) {
  const buf = new ArrayBuffer(368);
  const v = new DataView(buf);
  v.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i];
    if (!c) continue;
    const o = 8 + 40 * i;
    v.setUint32(o, c.textureId, true);
    v.setUint8(o + 4, c.loadOp !== undefined ? c.loadOp : 2);
    v.setUint8(o + 5, c.storeOp !== undefined ? c.storeOp : 1);
    v.setFloat32(o + 36, 1, true);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, new Uint8Array(buf));
}

function endRenderPassPacket() {
  return packet(V2_OPCODES.END_RENDER_PASS);
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynOffsets = []) {
  return u32Packet(V2_OPCODES.SET_BIND_GROUP2, [groupIndex, bindGroupId, dynOffsets.length, 0, ...dynOffsets]);
}

function setPipelinePacket(id) {
  return u32Packet(OPCODES.SET_PIPELINE, [id]);
}

function drawPacket(vertexCount = 3, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  return u32Packet(OPCODES.DRAW, [vertexCount, instanceCount, firstVertex, firstInstance]);
}

function drawIndirectPacket(bufferId, offset = 0) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, bufferId, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.DRAW_INDIRECT, new Uint8Array(buf));
}

function beginFramePacket() {
  return packet(OPCODES.BEGIN_FRAME);
}

function presentPacket() {
  return packet(OPCODES.PRESENT);
}

/**
 * Strict Dawn-spec mock GPU validating:
 *  - No bind group set at group index 0 on Draw / DrawIndexed / DrawIndirect / DrawIndexedIndirect
 *  - TextureBinding | Storage(write-only) synchronization scope conflict within a single render pass
 *  - COPY_SRC requirement on copyTextureToTexture source textures
 *  - Optional `chromeNativeViews`: returns bare views WITHOUT `.texture` (matching real Chrome)
 */
function createDawnValidatorGpu({ chromeNativeViews = false } = {}) {
  const validationErrors = [];
  const renderPasses = [];
  const createdTextures = [];
  const copyTextureCalls = [];
  let nextHandle = 1;
  const viewToTexture = new WeakMap();

  function parseWgslAutoEntries(code, groupIndex) {
    if (typeof code !== 'string') return [];
    const entries = [];
    const re = /@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+\w+\s*:\s*([^;]+);/g;
    let m;
    while ((m = re.exec(code)) !== null) {
      if (Number(m[1]) !== groupIndex) continue;
      const binding = Number(m[2]);
      const addr = (m[3] || '').trim();
      const ty = (m[4] || '').trim();
      if (ty.startsWith('texture_storage_')) {
        const isReadOnly = ty.includes('read') && !ty.includes('write');
        entries.push({
          binding,
          storageTexture: { access: isReadOnly ? 'read-only' : 'write-only', format: 'rgba8unorm' },
        });
      } else if (ty.startsWith('texture_')) {
        entries.push({ binding, texture: { sampleType: 'float', viewDimension: '2d' } });
      } else if (ty.startsWith('sampler')) {
        entries.push({ binding, sampler: { type: 'filtering' } });
      } else if (addr.includes('storage')) {
        entries.push({
          binding,
          buffer: { type: addr.includes('read_write') ? 'storage' : 'read-only-storage' },
        });
      } else {
        entries.push({ binding, buffer: { type: 'uniform' } });
      }
    }
    return entries;
  }

  function makeTexture(desc) {
    const tex = {
      kind: 'GPUTexture',
      handle: nextHandle++,
      width: desc.size ? (Array.isArray(desc.size) ? desc.size[0] : desc.size.width) : 1280,
      height: desc.size ? (Array.isArray(desc.size) ? desc.size[1] : desc.size.height) : 720,
      depthOrArrayLayers: desc.size
        ? Array.isArray(desc.size)
          ? desc.size[2] || 1
          : desc.size.depthOrArrayLayers || 1
        : 1,
      mipLevelCount: desc.mipLevelCount || 1,
      sampleCount: desc.sampleCount || 1,
      dimension: desc.dimension || '2d',
      format: desc.format || 'rgba8unorm',
      usage: desc.usage || 0,
      desc: { ...desc },
      destroyed: false,
      createView(viewDesc) {
        const view = chromeNativeViews
          ? { kind: 'GPUTextureView', handle: nextHandle++ }
          : {
              kind: 'GPUTextureView',
              handle: nextHandle++,
              texture: tex,
              format: (viewDesc && viewDesc.format) || tex.format,
              desc: viewDesc ? { ...viewDesc } : undefined,
            };
        viewToTexture.set(view, tex);
        return view;
      },
      destroy() {
        tex.destroyed = true;
      },
    };
    createdTextures.push({ desc: { ...desc }, texture: tex });
    return tex;
  }

  const swapchainTexture = makeTexture({
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.COPY_SRC,
  });

  const device = {
    features: new Set(),
    limits: {
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 64,
      maxBindGroups: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxTextureDimension2D: 8192,
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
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
      return makeTexture(desc);
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc: { ...desc } };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        desc: { ...desc },
      };
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        handle: nextHandle++,
        bindGroupLayouts: Array.isArray(desc.bindGroupLayouts) ? desc.bindGroupLayouts.slice() : [],
      };
    },
    createBindGroup(desc) {
      return {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        desc: { ...desc },
      };
    },
    createRenderPipeline(desc) {
      const autoBgls = new Map();
      const vsCode = desc.vertex && desc.vertex.module ? desc.vertex.module.code : '';
      const fsCode = desc.fragment && desc.fragment.module ? desc.fragment.module.code : '';
      const isAuto = desc.layout === 'auto' || !desc.layout;
      const g0AutoEntries = isAuto
        ? [...parseWgslAutoEntries(vsCode, 0), ...parseWgslAutoEntries(fsCode, 0)]
        : [];
      const expectsGroup0 = isAuto
        ? g0AutoEntries.length > 0
        : Boolean(
            desc.layout &&
              Array.isArray(desc.layout.bindGroupLayouts) &&
              desc.layout.bindGroupLayouts[0] &&
              Array.isArray(desc.layout.bindGroupLayouts[0].entries) &&
              desc.layout.bindGroupLayouts[0].entries.length > 0
          );
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        expectsGroup0,
        getBindGroupLayout(g) {
          if (!isAuto && desc.layout && Array.isArray(desc.layout.bindGroupLayouts) && desc.layout.bindGroupLayouts[g]) {
            return desc.layout.bindGroupLayouts[g];
          }
          if (!autoBgls.has(g)) {
            const entries = [...parseWgslAutoEntries(vsCode, g), ...parseWgslAutoEntries(fsCode, g)];
            if (entries.length === 0) {
              throw new Error(`No bindings at group ${g}`);
            }
            autoBgls.set(g, { kind: 'GPUBindGroupLayout', handle: nextHandle++, entries, auto: true });
          }
          return autoBgls.get(g);
        },
      };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc };
    },
    createCommandEncoder() {
      return {
        copyTextureToTexture(src, dst, extent) {
          if (src && src.texture && (src.texture.usage & TEX_USAGE.COPY_SRC) === 0) {
            validationErrors.push(
              `CopyTextureToTexture: source texture ${src.texture.handle} missing COPY_SRC`
            );
          }
          copyTextureCalls.push({ src, dst, extent });
        },
        copyBufferToBuffer() {},
        beginRenderPass(desc) {
          const texUsage = new Map();
          const boundGroups = [null, null, null, null];
          let activePipe = null;
          const ops = [];
          const passRecord = { desc, ops, texUsage };
          renderPasses.push(passRecord);

          function addTexUsage(tex, flag) {
            if (!tex) return;
            const prev = texUsage.get(tex) || 0;
            const next = prev | flag;
            texUsage.set(tex, next);
            const hasWrite = (next & (TEX_USAGE.STORAGE_BINDING | TEX_USAGE.RENDER_ATTACHMENT)) !== 0;
            const hasOther = (next & (next - 1)) !== 0;
            if (hasWrite && hasOther) {
              validationErrors.push(
                `[Texture (${tex.width}x${tex.height} ${tex.format})] usage (0x${next.toString(16)}) includes writable usage and another usage in the same synchronization scope.`
              );
            }
          }

          for (const att of desc.colorAttachments || []) {
            if (att && att.view) {
              const t = viewToTexture.get(att.view) || att.view.texture;
              addTexUsage(t, TEX_USAGE.RENDER_ATTACHMENT);
            }
          }

          function validateDraw(drawOp) {
            if (activePipe && activePipe.expectsGroup0 && !boundGroups[0]) {
              validationErrors.push(
                `No bind group set at group index 0. - While encoding [RenderPassEncoder].${drawOp}(...)`
              );
            }
          }

          return {
            setPipeline(pipe) {
              activePipe = pipe;
              ops.push({ op: 'setPipeline', pipe });
            },
            setBindGroup(slot, bg, dynOffsets) {
              boundGroups[slot] = bg || null;
              ops.push({ op: 'setBindGroup', slot, bg, dynOffsets });
              if (!bg || !Array.isArray(bg.entries)) return;
              const layoutEntries = (bg.layout && bg.layout.entries) || [];
              const byBinding = new Map(layoutEntries.map((le) => [le.binding, le]));
              for (const entry of bg.entries) {
                const res = entry.resource;
                if (!res || typeof res !== 'object') continue;
                const tex = viewToTexture.get(res) || res.texture || null;
                if (!tex) continue;
                const le = byBinding.get(entry.binding);
                if (le && le.storageTexture && le.storageTexture.access !== 'read-only') {
                  addTexUsage(tex, TEX_USAGE.STORAGE_BINDING);
                } else {
                  addTexUsage(tex, TEX_USAGE.TEXTURE_BINDING);
                }
              }
            },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant() {},
            draw(...args) {
              validateDraw('Draw');
              ops.push({ op: 'draw', args });
            },
            drawIndexed(...args) {
              validateDraw('DrawIndexed');
              ops.push({ op: 'drawIndexed', args });
            },
            drawIndirect(...args) {
              validateDraw('DrawIndirect');
              ops.push({ op: 'drawIndirect', args });
            },
            drawIndexedIndirect(...args) {
              validateDraw('DrawIndexedIndirect');
              ops.push({ op: 'drawIndexedIndirect', args });
            },
            end() {
              ops.push({ op: 'end' });
            },
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            dispatchWorkgroupsIndirect() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  return { device, ctx, validationErrors, renderPasses, createdTextures, copyTextureCalls, swapchainTexture };
}

test('Fix 1(a): NoopRenderGroup0Command never poisons ps.group0Entry with SENTINEL and DrawIndirect with missing @group(0) is skipped cleanly', () => {
  const gpu = createDawnValidatorGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsNoGroup0 = `
    @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
  `;
  const fsNoGroup0 = `
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
  `;
  const fsNeedsGroup0 = `
    @group(0) @binding(0) var<uniform> u_cb: vec4<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      return u_cb;
    }
  `;

  // BGL 10 has 1 uniform buffer at binding 0 (used by explicit pipeline 202, AND mismatched by auto pipeline 201).
  const stream = concat(
    createBufferPacket(50, BUF_USAGE.INDIRECT | BUF_USAGE.COPY_DST, 64),
    createShaderPacket(1, 0, vsNoGroup0),
    createShaderPacket(2, 1, fsNoGroup0),
    createShaderPacket(3, 1, fsNeedsGroup0),
    createBindGroupLayoutPacket(10, [{ binding: 0, visibility: 3, type: 0, subtype: 0 }]),
    createPipelineLayoutPacket(20, [10]),
    // Pipeline 201: layoutId 0 -> auto-layout with wgslBindings: [] -> emits NoopRenderGroup0Command!
    createRenderPipeline2Packet({ id: 201, vsId: 1, fsId: 2, layoutId: 0 }),
    // Pipeline 202: explicit layout 20 matches fsNeedsGroup0 (@group(0) @binding(0) uniform) -> expectsGroup0 = true!
    createRenderPipeline2Packet({ id: 202, vsId: 1, fsId: 3, layoutId: 20 }),
    beginFramePacket(),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    // Draw 1: pipeline 201 triggers NoopRenderGroup0Command in _preparePassCommandsForFlush
    setPipelinePacket(201),
    drawPacket(3, 1, 0, 0),
    // Draw 2: switch to pipeline 202 (expects @group(0)) and issue DrawIndirect WITHOUT binding any @group(0)!
    setPipelinePacket(202),
    drawIndirectPacket(50, 0),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  // Draw 1 (no group 0 needed) executed; Draw 2 (expects group 0, none bound) was cleanly skipped.
  const drawOps = gpu.renderPasses.flatMap((p) => p.ops.filter((o) => o.op === 'draw' || o.op === 'drawIndirect'));
  assert.equal(drawOps.length, 1);
  assert.equal(drawOps[0].op, 'draw');
  assert.ok(processor._unboundBindGroupCount >= 1, 'missing @group(0) on DrawIndirect must be counted as unbound skip');
  assert.ok(processor._skippedDrawCount >= 1);
});

test('Fix 1(a2): Hard pre-draw @group(0) verification binds live compatible ps.activeGroupBindGroups[0] when _activePassState.bindGroups[0] is null', () => {
  const gpu = createDawnValidatorGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsCode = `
    @group(0) @binding(0) var<uniform> u_cb: vec4<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> { return u_cb; }
  `;

  processor.executeCommandBuffer(
    concat(
      createBufferPacket(50, BUF_USAGE.INDIRECT | BUF_USAGE.COPY_DST, 64),
      createBufferPacket(51, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 256),
      createShaderPacket(1, 0, vsCode),
      createShaderPacket(2, 1, fsCode),
      createBindGroupLayoutPacket(10, [{ binding: 0, visibility: 3, type: 0, subtype: 0 }]),
      createPipelineLayoutPacket(20, [10]),
      createRenderPipeline2Packet({ id: 202, vsId: 1, fsId: 2, layoutId: 20 }),
      createBindGroup2Packet(30, 10, [{ binding: 0, type: 0, id: 51, offset: 0, size: 256 }])
    )
  );

  // Manually open a render pass where ps.activeGroupBindGroups[0] has the live compatible bind group,
  // but _activePassState.bindGroups[0] is null (e.g., cleared/unbound), and invoke executePresentRenderDraw.
  const ps = processor._presentState;
  const encoder = gpu.device.createCommandEncoder();
  ps.encoder = encoder;
  ps.swapchainTexture = gpu.swapchainTexture;
  ps.swapchainView = gpu.swapchainTexture.createView();
  const pass = processor._passDispatch.ensurePresentRenderPass(processor, 202);
  const pipe = processor.pipelines.get(202);
  const bg = processor.bindGroups.get(30);
  processor._passSetPipeline(pass, pipe);
  ps.activePipelineId = 202;
  ps.activePipeline = pipe;
  ps.activePipelineMeta = processor._pipelineMeta.get(202);
  ps.activeGroupIds[0] = 30;
  ps.activeGroupBindGroups[0] = bg;
  ps.activeGroupDescs[0] = handler.bindGroupDescriptors.get(30);
  ps.group0Entry = { bindGroupId: 30, bindGroup: bg, meta: null };
  // Slot 0 is physically unbound on pass!
  assert.equal(processor._activePassState.bindGroups[0], null);

  processor._passDispatch.executePresentRenderDraw(
    processor,
    'DrawIndirect',
    { offset: 0 },
    false,
    processor.buffers.get(50)
  );

  assert.equal(processor._activePassState.bindGroups[0], bg, 'pre-draw check must bind live compatible group 0');
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
  const lastPass = gpu.renderPasses[gpu.renderPasses.length - 1];
  const setBgIdx = lastPass.ops.findIndex((o) => o.op === 'setBindGroup' && o.slot === 0 && o.bg === bg);
  const drawIndIdx = lastPass.ops.findIndex((o) => o.op === 'drawIndirect');
  assert.ok(setBgIdx >= 0 && drawIndIdx > setBgIdx, 'setBindGroup(0) must precede drawIndirect');
});

test('Fix 1(b) & 1(d): _flushDeferredRenderBindGroups never elides when _activePassState.bindGroups[0] !== bg, and immediate emit clears stale deferred mask', () => {
  const gpu = createDawnValidatorGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  const dispatch = processor._passDispatch;

  const bg0 = gpu.device.createBindGroup({ layout: { entries: [] }, entries: [] });
  const pass = gpu.device.createCommandEncoder().beginRenderPass({
    colorAttachments: [{ view: gpu.swapchainTexture.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  const ps = processor._presentState;
  ps.activePass = pass;
  ps.activePassKind = 'render';
  processor._resetActivePassState();

  // Simulate rsExt._passState believing bg0 is bound on `pass`, while _activePassState.bindGroups[0] is NULL.
  handler._recordPassBindGroup(pass, 0, bg0, null, 'render');
  assert.equal(handler._isPassBindGroupRedundant(pass, 0, bg0, null, 'render'), true);
  assert.equal(processor._activePassState.bindGroups[0], null);

  ps.activeGroupIds[0] = 1;
  ps.activeGroupBindGroups[0] = bg0;
  ps.activeGroupDescs[0] = null;
  ps.activeGroupDynamicOffsets[0] = null;
  ps.deferredRenderBindGroupsMask = 1;
  ps.deferredRenderBindGroupFromV2Mask = 1;
  ps.deferredRenderBindGroupIsRemappedMask = 0;

  dispatch._flushDeferredRenderBindGroups(processor, pass, handler);
  assert.equal(
    processor._activePassState.bindGroups[0],
    bg0,
    '_flushDeferredRenderBindGroups must NOT elide when _activePassState.bindGroups[0] is null'
  );
  assert.equal(handler.getTelemetry().elidedBindGroupSets, 0);
  const lastPass = gpu.renderPasses[gpu.renderPasses.length - 1];
  assert.equal(lastPass.ops.filter((o) => o.op === 'setBindGroup' && o.slot === 0).length, 1);

  // Now that BOTH rsExt._passState AND _activePassState have bg0 bound, a second deferred flush DOES elide.
  ps.deferredRenderBindGroupsMask = 1;
  ps.deferredRenderBindGroupFromV2Mask = 1;
  dispatch._flushDeferredRenderBindGroups(processor, pass, handler);
  assert.equal(handler.getTelemetry().elidedBindGroupSets, 1);
  assert.equal(lastPass.ops.filter((o) => o.op === 'setBindGroup' && o.slot === 0).length, 1);

  // Verify Fix 1.1: _applyBindGroupWithAutoLayoutGuard returns isNoop: true for NoopRenderGroup0Command.
  const noopRes = dispatch._applyBindGroupWithAutoLayoutGuard(
    processor,
    pass,
    false,
    0,
    0,
    null,
    null,
    null,
    false,
    handler,
    null,
    null,
    { _isNoopBindGroup: true }
  );
  assert.equal(noopRes.isNoop, true);
  assert.equal(noopRes.remappedBg, null);

  // Verify Fix 1.4: immediate emit clears deferred masks on the slot.
  const readOnlyDesc = { hasWritableTexture: false, hasWritableBuffer: false, entries: [] };
  ps.deferredRenderBindGroupsMask = 0;
  ps.deferredRenderBindGroupFromV2Mask = 1; // stale bit
  ps.deferredRenderBindGroupIsRemappedMask = 1; // stale bit
  const immRes = dispatch._applyBindGroupWithAutoLayoutGuard(
    processor,
    pass,
    false,
    0,
    1,
    bg0,
    readOnlyDesc,
    null,
    false,
    handler,
    null,
    null,
    null
  );
  assert.notEqual(immRes.deferred, true);
  assert.equal(ps.deferredRenderBindGroupsMask & 1, 0);
  assert.equal(ps.deferredRenderBindGroupFromV2Mask & 1, 0);
  assert.equal(ps.deferredRenderBindGroupIsRemappedMask & 1, 0);
});

test('Fix 2(c): STORAGE_BINDING / RENDER_ATTACHMENT 1280x720 RGBA8Unorm textures without COPY_SRC auto-get COPY_SRC across all 3 texture creation paths and pass PassAliasResolver with unfixableTexCopySrc === 0', () => {
  // 1) render_state_packets._createTexture2 + PassAliasResolver (with Chrome-native views lacking .texture)
  const gpu = createDawnValidatorGpu({ chromeNativeViews: true });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsAliasCode = `
    @group(0) @binding(0) var t_read: texture_2d<f32>;
    @group(0) @binding(1) var t_write: texture_storage_2d<rgba8unorm, write>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      let c = textureLoad(t_read, vec2<i32>(0, 0), 0);
      textureStore(t_write, vec2<i32>(0, 0), c);
      return c;
    }
  `;

  // Create 1280x720 RGBA8Unorm texture with TEXTURE_BINDING | STORAGE_BINDING (0x04 | 0x08) — NO COPY_SRC!
  const stream = concat(
    createTexture2Packet(100, {
      width: 1280,
      height: 720,
      formatCode: FMT.RGBA8_UNORM,
      usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
    }),
    // Also test RENDER_ATTACHMENT-only texture without COPY_SRC
    createTexture2Packet(101, {
      width: 1280,
      height: 720,
      formatCode: FMT.RGBA8_UNORM,
      usage: TEX_USAGE.RENDER_ATTACHMENT,
    }),
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsAliasCode),
    createBindGroupLayoutPacket(10, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }, // sampled 2d
      { binding: 1, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM }, // write-only storage 2d
    ]),
    createPipelineLayoutPacket(20, [10]),
    createRenderPipeline2Packet({ id: 200, vsId: 1, fsId: 2, layoutId: 20 }),
    createBindGroup2Packet(30, 10, [
      { binding: 0, type: 1, id: 100 },
      { binding: 1, type: 1, id: 100 },
    ]),
    beginFramePacket(),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(200),
    setBindGroup2Packet(0, 30),
    drawPacket(3, 1, 0, 0),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const tex100 = processor.textures.get(100);
  const tex101 = processor.textures.get(101);
  assert.ok((tex100.usage & TEX_USAGE.COPY_SRC) !== 0, '_createTexture2 must add COPY_SRC to STORAGE_BINDING texture');
  assert.ok((tex101.usage & TEX_USAGE.COPY_SRC) !== 0, '_createTexture2 must add COPY_SRC to RENDER_ATTACHMENT texture');
  assert.ok((handler.textureMeta.get(100).usage & TEX_USAGE.COPY_SRC) !== 0);

  // Verify real Chrome-native view got non-enumerable .texture attached
  const view100 = processor.textureViews.get(100);
  assert.equal(view100.texture, tex100, 'native GPUTextureView must get non-enumerable .texture owner');
  assert.equal(Object.keys(view100).includes('texture'), false, '.texture must remain non-enumerable');

  // Verify PassAliasResolver resolved the alias cleanly with 0 unfixableTexCopySrc and 0 Dawn errors!
  const stats = processor._passAliasResolver.getStats();
  assert.equal(stats.unfixableTexCopySrc, 0, 'unfixableTexCopySrc must be 0');
  assert.ok(stats.texCopies >= 1, `expected scratch texture copy, got stats=${JSON.stringify(stats)}`);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  // 2) Verify texture_packets path adds COPY_SRC to STORAGE_BINDING and RENDER_ATTACHMENT textures
  const gpu2 = createDawnValidatorGpu({ chromeNativeViews: true });
  const proc2 = new WgpuCommandProcessor(gpu2.device, gpu2.ctx, { format: 'rgba8unorm' });
  const texExt = installTexturePackets(proc2);
  proc2.executeCommandBuffer(
    concat(
      createTextureV1Packet(200, 1280, 720, 0, TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING),
      createTextureV1Packet(201, 1280, 720, 0, TEX_USAGE.RENDER_ATTACHMENT)
    )
  );
  assert.equal(texExt.stats.errors, 0, texExt.lastError);
  assert.ok((proc2.textures.get(200).usage & TEX_USAGE.COPY_SRC) !== 0, 'texture_packets must add COPY_SRC for STORAGE_BINDING');
  assert.ok((proc2.textures.get(201).usage & TEX_USAGE.COPY_SRC) !== 0, 'texture_packets must add COPY_SRC for RENDER_ATTACHMENT');
  assert.equal(proc2.textureViews.get(200).texture, proc2.textures.get(200));

  // 3) Verify wgpu_resource_ops.createTrackedTexture enforces COPY_SRC even if _normalizeTextureDescriptor omits it
  const gpu3 = createDawnValidatorGpu({ chromeNativeViews: true });
  const proc3 = new WgpuCommandProcessor(gpu3.device, gpu3.ctx, { format: 'rgba8unorm' });
  proc3._normalizeTextureDescriptor = (d) => d; // simulate passthrough normalizer
  proc3._createTrackedTexture(300, {
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    format: 'rgba8unorm',
    usage: TEX_USAGE.STORAGE_BINDING,
    dimension: '2d',
  });
  assert.ok(
    (proc3.textures.get(300).usage & TEX_USAGE.COPY_SRC) !== 0,
    'createTrackedTexture must enforce COPY_SRC for STORAGE_BINDING'
  );
});

test('Fix 2(d): Draw 1 with within-draw texture alias (aliasApplied === true) records T in renderPassWriteTex so Draw 2 reading T cleanly splits the render pass', () => {
  const gpu = createDawnValidatorGpu({ chromeNativeViews: true });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsCode = `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsDraw1Alias = `
    @group(0) @binding(0) var t_read: texture_2d<f32>;
    @group(0) @binding(1) var t_write: texture_storage_2d<rgba8unorm, write>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      let c = textureLoad(t_read, vec2<i32>(0, 0), 0);
      textureStore(t_write, vec2<i32>(0, 0), c);
      return c;
    }
  `;
  const fsDraw2Read = `
    @group(0) @binding(0) var t_read: texture_2d<f32>;
    @fragment fn fs_main() -> @location(0) vec4<f32> {
      return textureLoad(t_read, vec2<i32>(0, 0), 0);
    }
  `;

  const stream = concat(
    // 1280x720 RGBA8Unorm texture with TEXTURE_BINDING | STORAGE_BINDING (no COPY_SRC requested!)
    createTexture2Packet(100, {
      width: 1280,
      height: 720,
      formatCode: FMT.RGBA8_UNORM,
      usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
    }),
    createShaderPacket(1, 0, vsCode),
    createShaderPacket(2, 1, fsDraw1Alias),
    createShaderPacket(3, 1, fsDraw2Read),
    // Layout 10: binding 0 sampled, binding 1 storage write-only
    createBindGroupLayoutPacket(10, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
      { binding: 1, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
    ]),
    // Layout 11: binding 0 sampled only
    createBindGroupLayoutPacket(11, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
    ]),
    createPipelineLayoutPacket(20, [10]),
    createPipelineLayoutPacket(21, [11]),
    createRenderPipeline2Packet({ id: 201, vsId: 1, fsId: 2, layoutId: 20 }),
    createRenderPipeline2Packet({ id: 202, vsId: 1, fsId: 3, layoutId: 21 }),
    createBindGroup2Packet(30, 10, [
      { binding: 0, type: 1, id: 100 },
      { binding: 1, type: 1, id: 100 },
    ]),
    createBindGroup2Packet(31, 11, [{ binding: 0, type: 1, id: 100 }]),
    beginFramePacket(),
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    // Draw 1: within-draw alias on texture 100 (TextureBinding + Storage(write-only))
    setPipelinePacket(201),
    setBindGroup2Packet(0, 30),
    drawPacket(3, 1, 0, 0),
    // Draw 2: reads texture 100 as TextureBinding in the same logical render pass -> MUST split pass!
    setPipelinePacket(202),
    setBindGroup2Packet(0, 31),
    drawPacket(3, 1, 0, 0),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
  assert.ok(
    processor._passDispatch._crossDrawPassSplits >= 1,
    `Expected Draw 2 reading T after Draw 1 aliasApplied to split render pass, got splits=${processor._passDispatch._crossDrawPassSplits}`
  );
  const drawPasses = gpu.renderPasses.filter((p) => p.ops.some((o) => o.op === 'draw'));
  assert.equal(drawPasses.length, 2, 'Draw 1 (Storage write) and Draw 2 (TextureBinding read) must execute in separate render passes');
});

test('Fix 2(e): unfixable texture alias logs a one-time diagnostic warning with PassAliasResolver stats', () => {
  const gpu = createDawnValidatorGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const diagWarnings = [];
  processor._logDiagnostic = (level, msg) => {
    if (level === 'warn') diagWarnings.push(msg);
  };
  const dispatch = processor._passDispatch;
  const fakeResolver = {
    _stats: {
      unfixableTexWriters: 0,
      unfixableTexCopySrc: 0,
      unfixableTexMs: 0,
      unfixableTexDepth: 0,
      unfixableTexCompressed: 0,
      texCopies: 0,
      remappedBindGroups: 0,
    },
    getStats() {
      return { ...this._stats };
    },
  };

  const hadBefore = dispatch._captureUnfixableTexCounts(fakeResolver);
  fakeResolver._stats.unfixableTexCopySrc += 1;
  dispatch._warnUnfixableTexAliases(processor, fakeResolver, true, null, hadBefore);
  assert.equal(diagWarnings.length, 1);
  assert.match(diagWarnings[0], /unfixableTexCopySrc/);
  assert.match(diagWarnings[0], /copySrc:1/);

  // Same reason a second time must be deduplicated (one-time warning per reason).
  const hadBefore2 = dispatch._captureUnfixableTexCounts(fakeResolver);
  fakeResolver._stats.unfixableTexCopySrc += 1;
  dispatch._warnUnfixableTexAliases(processor, fakeResolver, true, null, hadBefore2);
  assert.equal(diagWarnings.length, 1);

  // Different reason (unfixableTexMs) emits its own one-time warning.
  const hadBefore3 = dispatch._captureUnfixableTexCounts(fakeResolver);
  fakeResolver._stats.unfixableTexMs += 1;
  dispatch._warnUnfixableTexAliases(processor, fakeResolver, true, null, hadBefore3);
  assert.equal(diagWarnings.length, 2);
  assert.match(diagWarnings[1], /unfixableTexMs/);
});

test('Fix 1(a3): autoLayoutRemap render pipeline with remapped @group(0) in activeGroupBindGroups executes DrawIndirect when ps.group0Entry is null', () => {
  const gpu = createDawnValidatorGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl =
    '@group(0) @binding(0) var<uniform> u0: vec4<f32>;\n' +
    '@fragment fn fs_main() -> @location(0) vec4<f32> { return u0; }';

  const stream = concat(
    createShaderPacket(1, 0, vsWgsl),
    createShaderPacket(2, 1, fsWgsl),
    // Explicit layout 10 expects a texture at binding 0 (incompatible with WGSL uniform u0 -> forces layout:'auto' remap!)
    createBindGroupLayoutPacket(10, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]),
    createPipelineLayoutPacket(11, [10]),
    createRenderPipeline2Packet({ id: 200, vsId: 1, fsId: 2, layoutId: 11 }),
    createBufferPacket(30, 0x48, 64), // UNIFORM | COPY_DST
    createBindGroup2Packet(40, 10, [{ binding: 0, type: 0, id: 30, offset: 0, size: 64 }]),
    createBufferPacket(50, 0x108, 64), // INDIRECT | COPY_DST
    beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
    setPipelinePacket(200),
    setBindGroup2Packet(0, 40),
    drawIndirectPacket(50, 0),
    endRenderPassPacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
  const drawIndirectOps = gpu.renderPasses.flatMap((p) => p.ops.filter((o) => o.op === 'drawIndirect'));
  assert.equal(drawIndirectOps.length, 1, 'Expected autoLayoutRemap DrawIndirect to execute with remapped @group(0)');
  assert.equal(processor._unboundBindGroupCount, 0, 'Must not falsely skip autoLayoutRemap DrawIndirect as unbound @group(0)');
});
