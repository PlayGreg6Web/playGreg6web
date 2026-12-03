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
const {
  PassAliasResolver,
  SCRATCH_STORAGE_TEXTURE_USAGE,
  texRangesOverlap,
} = require('../web/workers/wgpu_pass_alias_resolver.js');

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
const STAGE = {
  VERTEX: 0x1,
  FRAGMENT: 0x2,
  COMPUTE: 0x4,
};
const SHADER_STAGE = {
  VERTEX: 0,
  FRAGMENT: 1,
  COMPUTE: 2,
};

function fmtCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx <= 0) throw new Error(`Unknown texture format: ${name}`);
  return idx;
}

const FMT = {
  RGBA8_UNORM: fmtCode('rgba8unorm'),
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
    width = 480,
    height = 270,
    depthOrArrayLayers = 1,
    mipLevelCount = 3,
    sampleCount = 1,
    dimension = 1, // 2d
    formatCode = FMT.RGBA8_UNORM,
    usage = TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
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
    v.setUint32(b + 40, e.baseLayer || 0, true);
    v.setUint32(b + 44, e.layerCount || 0, true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function createComputePipeline2Packet({ id, csId, layoutId = 0 }) {
  const buf = new ArrayBuffer(32);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
}

function createRenderPipeline2Packet({
  id,
  vsId,
  fsId = 0,
  layoutId = 0,
  targets = [{ format: FMT.RGBA8_UNORM, writeMask: 0xf }],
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
    v.setUint8(tb + 1, 0);
    v.setUint8(tb + 2, t.writeMask !== undefined ? t.writeMask : 0xf);
  }
  v.setUint8(k + 122, 2);
  v.setUint8(k + 152, 3);
  v.setUint32(k + 160, 1, true);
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

function setComputePipelinePacket(id) {
  return u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [id]);
}

function setPipelinePacket(id) {
  return u32Packet(OPCODES.SET_PIPELINE, [id]);
}

function dispatchComputePacket(x = 1, y = 1, z = 1) {
  return u32Packet(OPCODES.DISPATCH_COMPUTE, [x, y, z]);
}

function dispatchIndirectPacket(bufferId, offset = 0) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, bufferId, true);
  v.setBigUint64(8, BigInt(offset), true);
  return packet(OPCODES.DISPATCH_INDIRECT, new Uint8Array(buf));
}

function beginFramePacket() {
  return packet(OPCODES.BEGIN_FRAME);
}

function presentPacket() {
  return packet(OPCODES.PRESENT);
}

/**
 * Strict Dawn-spec compute + render validator mock.
 * Mirrors Chrome Iter 23 Dawn checks:
 *  - No bind group set at group index 0..3 on DispatchWorkgroups / DispatchWorkgroupsIndirect
 *  - Writable storage texture binding aliasing (same texture + overlapping mip & array layers)
 *    across all bound groups AND within a single bind group
 *  - TextureBinding | Storage(write-only) aliasing within a compute dispatch
 *  - COPY_SRC validation on copyTextureToTexture
 *  - Optional `chromeNativeViews`: returns bare views WITHOUT `.texture` or `.viewDesc`
 *    (matching real Chrome where views only carry runtime-attached `_wgpuOwnerTexture`)
 */
function createDawnComputeValidatorGpu({ chromeNativeViews = false, failAutoGroup3Bgl = false } = {}) {
  const validationErrors = [];
  const computePasses = [];
  const createdTextures = [];
  const copyTextureCalls = [];
  const copyBufferCalls = [];
  let nextHandle = 1;
  const viewToMeta = new WeakMap();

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
          storageTexture: {
            access: isReadOnly ? 'read-only' : 'write-only',
            format: 'rgba8unorm',
            viewDimension: ty.includes('2d_array') ? '2d-array' : '2d',
          },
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
      label: desc.label || '',
      width: desc.size ? (Array.isArray(desc.size) ? desc.size[0] : desc.size.width) : 480,
      height: desc.size ? (Array.isArray(desc.size) ? desc.size[1] : desc.size.height) : 270,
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
        const vd = viewDesc || {};
        const baseMip = vd.baseMipLevel ?? 0;
        const mipCount = vd.mipLevelCount ?? Math.max(1, tex.mipLevelCount - baseMip);
        const baseLayer = vd.baseArrayLayer ?? 0;
        const layerCount = vd.arrayLayerCount ?? Math.max(1, tex.depthOrArrayLayers - baseLayer);
        const view = chromeNativeViews
          ? { kind: 'GPUTextureView', handle: nextHandle++ }
          : {
              kind: 'GPUTextureView',
              handle: nextHandle++,
              texture: tex,
              format: vd.format || tex.format,
              baseMipLevel: baseMip,
              mipLevelCount: mipCount,
              baseArrayLayer: baseLayer,
              arrayLayerCount: layerCount,
              desc: viewDesc ? { ...viewDesc } : undefined,
            };
        viewToMeta.set(view, {
          texture: tex,
          baseMip,
          mipCount,
          baseLayer,
          layerCount,
          format: vd.format || tex.format,
        });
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
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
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
        label: desc.label || '',
        layout: desc.layout,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        desc: { ...desc },
      };
    },
    createRenderPipeline(desc) {
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(g) {
          if (desc.layout && Array.isArray(desc.layout.bindGroupLayouts) && desc.layout.bindGroupLayouts[g]) {
            return desc.layout.bindGroupLayouts[g];
          }
          throw new Error(`No render BGL at group ${g}`);
        },
      };
    },
    createComputePipeline(desc) {
      const csCode = desc.compute && desc.compute.module ? desc.compute.module.code : '';
      const isAuto = desc.layout === 'auto' || !desc.layout;
      const autoBgls = new Map();
      const requiredGroups = [];
      for (let g = 0; g < 4; g += 1) {
        if (isAuto) {
          const entries = parseWgslAutoEntries(csCode, g);
          if (entries.length > 0) requiredGroups.push(g);
        } else if (
          desc.layout &&
          Array.isArray(desc.layout.bindGroupLayouts) &&
          desc.layout.bindGroupLayouts[g] &&
          Array.isArray(desc.layout.bindGroupLayouts[g].entries) &&
          desc.layout.bindGroupLayouts[g].entries.length > 0
        ) {
          requiredGroups.push(g);
        }
      }
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        isAuto,
        requiredGroups,
        getBindGroupLayout(g) {
          if (!isAuto && desc.layout && Array.isArray(desc.layout.bindGroupLayouts) && desc.layout.bindGroupLayouts[g]) {
            return desc.layout.bindGroupLayouts[g];
          }
          if (failAutoGroup3Bgl && g === 3) {
            throw new Error('Simulated getBindGroupLayout(3) failure');
          }
          if (!autoBgls.has(g)) {
            const entries = parseWgslAutoEntries(csCode, g);
            if (entries.length === 0) {
              throw new Error(`No compute bindings at group ${g}`);
            }
            autoBgls.set(g, { kind: 'GPUBindGroupLayout', handle: nextHandle++, entries, auto: true });
          }
          return autoBgls.get(g);
        },
      };
    },
    createCommandEncoder() {
      return {
        copyTextureToTexture(src, dst, extent) {
          if (src && src.texture && (src.texture.usage & TEX_USAGE.COPY_SRC) === 0) {
            validationErrors.push(
              `CopyTextureToTexture: source texture ${src.texture.handle} missing COPY_SRC`
            );
          }
          if (dst && dst.texture && (dst.texture.usage & TEX_USAGE.COPY_DST) === 0) {
            validationErrors.push(
              `CopyTextureToTexture: dest texture ${dst.texture.handle} missing COPY_DST`
            );
          }
          copyTextureCalls.push({ src, dst, extent });
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copyBufferCalls.push({ src, srcOff, dst, dstOff, size });
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            draw() {},
            drawIndexed() {},
            drawIndirect() {},
            drawIndexedIndirect() {},
            end() {},
          };
        },
        beginComputePass() {
          const boundGroups = [null, null, null, null];
          let activePipe = null;
          const ops = [];
          const passRecord = { ops };
          computePasses.push(passRecord);

          function validateDispatch(opName, indirectBuf = null) {
            if (!activePipe) {
              validationErrors.push(`No compute pipeline set. - While encoding [ComputePassEncoder].${opName}(...)`);
              return;
            }
            for (const g of activePipe.requiredGroups) {
              if (!boundGroups[g]) {
                validationErrors.push(
                  `No bind group set at group index ${g}. - While encoding [ComputePassEncoder].${opName}(...)`
                );
              }
            }
            if (indirectBuf) {
              for (let g = 0; g < 4; g += 1) {
                const bg = boundGroups[g];
                if (!bg || !Array.isArray(bg.entries)) continue;
                const layoutEntries = bg.layout && Array.isArray(bg.layout.entries) ? bg.layout.entries : [];
                for (const ent of bg.entries) {
                  if (!ent || !ent.resource || ent.resource.buffer !== indirectBuf) continue;
                  const le = layoutEntries.find((l) => l.binding === ent.binding) || null;
                  if (le && le.buffer && le.buffer.type === 'storage') {
                    validationErrors.push(
                      `[Buffer] usage (Indirect|Storage(read-write)) includes writable usage and another usage in the same synchronization scope. - While validating compute pass usage.`
                    );
                  }
                }
              }
            }
            // Validate texture usage scopes (writable-vs-writable & read-vs-write) across bound groups.
            const texUses = [];
            for (let g = 0; g < 4; g += 1) {
              const bg = boundGroups[g];
              if (!bg || !Array.isArray(bg.entries)) continue;
              const layoutEntries = bg.layout && Array.isArray(bg.layout.entries) ? bg.layout.entries : [];
              for (const ent of bg.entries) {
                if (!ent || !ent.resource) continue;
                const meta = viewToMeta.get(ent.resource);
                if (!meta) continue;
                const le = layoutEntries.find((l) => l.binding === ent.binding) || null;
                const isStorageTex = Boolean(le && le.storageTexture);
                const isWritable = Boolean(
                  isStorageTex && (le.storageTexture.access || 'write-only') !== 'read-only'
                );
                if (isWritable && (meta.texture.usage & TEX_USAGE.STORAGE_BINDING) === 0) {
                  validationErrors.push(
                    `Storage texture ${meta.texture.handle} missing STORAGE_BINDING at group ${g} binding ${ent.binding}`
                  );
                }
                texUses.push({
                  group: g,
                  binding: ent.binding,
                  texture: meta.texture,
                  baseMip: meta.baseMip,
                  mipCount: meta.mipCount,
                  baseLayer: meta.baseLayer,
                  layerCount: meta.layerCount,
                  writable: isWritable,
                });
              }
            }
            for (let i = 0; i < texUses.length; i += 1) {
              for (let j = i + 1; j < texUses.length; j += 1) {
                const a = texUses[i];
                const b = texUses[j];
                if (a.texture !== b.texture) continue;
                if (!a.writable && !b.writable) continue;
                if (!texRangesOverlap(a, b)) continue;
                if (a.writable && b.writable) {
                  validationErrors.push(
                    `Writable storage texture binding aliasing found between [BindGroup] set at bind group index ${a.group}, binding index ${a.binding}, and [BindGroup] set at bind group index ${b.group}, binding index ${b.binding}, with subresources (base mipmap level: ${a.baseMip}, mip level count: ${a.mipCount}, base array layer: ${a.baseLayer}, array layer count: ${a.layerCount}) in [Texture (${a.texture.width}x${a.texture.height} ${a.texture.format})]`
                  );
                } else {
                  validationErrors.push(
                    `Texture read+write aliasing between group ${a.group} binding ${a.binding} and group ${b.group} binding ${b.binding} on Texture ${a.texture.handle}`
                  );
                }
              }
            }
          }

          return {
            setPipeline(p) {
              activePipe = p;
              ops.push({ op: 'setPipeline', pipeline: p });
            },
            setBindGroup(slot, bg, dyn) {
              boundGroups[slot] = bg || null;
              ops.push({ op: 'setBindGroup', slot, bg: bg || null, dyn: dyn || null });
            },
            dispatchWorkgroups(x, y, z) {
              validateDispatch('DispatchWorkgroups');
              ops.push({ op: 'dispatchWorkgroups', x, y, z, boundGroups: boundGroups.slice() });
            },
            dispatchWorkgroupsIndirect(buf, off) {
              validateDispatch('DispatchWorkgroupsIndirect', buf);
              ops.push({ op: 'dispatchWorkgroupsIndirect', buf, off, boundGroups: boundGroups.slice() });
            },
            end() {
              ops.push({ op: 'end' });
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
    },
  };

  const ctx = {
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  return {
    device,
    ctx,
    validationErrors,
    computePasses,
    createdTextures,
    copyTextureCalls,
    copyBufferCalls,
    viewToMeta,
  };
}

function setupProcessor(gpu) {
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  installTexturePackets(processor);
  return { processor, handler };
}

const CS_G0_AND_G3 = `
@group(0) @binding(0) var<storage, read_write> buf0: array<u32>;
@group(3) @binding(16) var<storage, read> rt_arena: array<u32>;
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
  buf0[id.x] = rt_arena[id.x];
}
`;

const CS_G0_ONLY_MISMATCH = `
@group(0) @binding(0) var<uniform> u0: vec4<f32>;
@compute @workgroup_size(64)
fn cs_main() {
  let _v = u0.x;
}
`;

const CS_DUAL_WRITABLE_TEX_G0_AND_G3 = `
@group(0) @binding(2) var out_a: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var out_b: texture_storage_2d<rgba8unorm, write>;
@group(3) @binding(16) var<storage, read> rt_arena: array<u32>;
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let v = f32(rt_arena[0]);
  textureStore(out_a, vec2<i32>(id.xy), vec4<f32>(v, 0.0, 0.0, 1.0));
  textureStore(out_b, vec2<i32>(id.xy), vec4<f32>(0.0, v, 0.0, 1.0));
}
`;

const VS_MINIMAL = `
@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
`;

const FS_MINIMAL = `
@fragment fn fs_main() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
`;

// ============================================================================
// 1. Compute @group(3) Persistence, Pass Reopen, Explicit & Auto Guards
// ============================================================================

function copyTexturePacket(srcTexId, dstTexId, width = 64, height = 64) {
  const buf = new ArrayBuffer(56);
  const v = new DataView(buf);
  v.setUint32(0, dstTexId, true);
  v.setUint32(4, srcTexId, true);
  v.setUint32(40, width, true);
  v.setUint32(44, height, true);
  v.setUint32(48, 1, true); // depthOrArrayLayers
  v.setUint32(52, 0, true); // reserved
  return packet(62, new Uint8Array(buf));
}

test('Fix 1(a): Compute pass break (copyTexture) + alias split re-binds @group(0..3) including @group(3) RT arena on DispatchWorkgroupsIndirect', () => {
  const gpu = createDawnComputeValidatorGpu();
  const { processor, handler } = setupProcessor(gpu);

  const stream = concat(
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 1024),
    createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 1024), // RT arena
    createBufferPacket(3, BUF_USAGE.INDIRECT | BUF_USAGE.COPY_DST, 64),
    createTexture2Packet(10, {
      width: 64,
      height: 64,
      mipLevelCount: 1,
      usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
    }),
    createTexture2Packet(11, {
      width: 64,
      height: 64,
      mipLevelCount: 1,
      usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
    }),
    createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
    // BGL 1: group 0 (rw storage buffer at binding 0 + ro storage buffer at binding 1 on SAME buffer -> triggers compute alias split!)
    createBindGroupLayoutPacket(1, [
      { binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }, // storage (rw)
      { binding: 1, visibility: STAGE.COMPUTE, type: 0, subtype: 2 }, // read-only-storage
    ]),
    // BGL 2: group 3 RT arena (binding 16 read-only storage)
    createBindGroupLayoutPacket(2, [
      { binding: 16, visibility: STAGE.COMPUTE | STAGE.FRAGMENT, type: 0, subtype: 2 },
    ]),
    // Explicit PipelineLayout 10: [BGL 1, empty, empty, BGL 2]
    createPipelineLayoutPacket(10, [1, 0, 0, 2]),
    createComputePipeline2Packet({ id: 60, csId: 102, layoutId: 10 }),
    createBindGroup2Packet(20, 1, [
      { binding: 0, type: 0, id: 1, offset: 0, size: 512 },
      { binding: 1, type: 0, id: 1, offset: 512, size: 512 },
    ]),
    createBindGroup2Packet(23, 2, [
      { binding: 16, type: 0, id: 2, offset: 0, size: 1024 },
    ]),
    beginFramePacket(),
    // Bind @group(3) in Compute Pass 1, then CopyTexture closes Compute Pass 1 (calling _endPresentActivePass),
    // then Compute Pass 2 sets pipeline 60 + @group(0) WITHOUT re-issuing SetBindGroup2(3),
    // AND triggers a compute alias split on @group(0) right before DispatchIndirect!
    setComputePipelinePacket(60),
    setBindGroup2Packet(3, 23),
    copyTexturePacket(10, 11, 64, 64),
    setComputePipelinePacket(60),
    setBindGroup2Packet(0, 20),
    dispatchIndirectPacket(3, 0),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  const indDispatches = gpu.computePasses.flatMap((p) =>
    p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
  );
  assert.equal(indDispatches.length, 1, 'DispatchWorkgroupsIndirect must execute cleanly');
  assert.ok(indDispatches[0].boundGroups[0], 'group 0 must be bound on reopened compute pass');
  assert.ok(indDispatches[0].boundGroups[3], 'group 3 RT arena must be re-bound on reopened compute pass');
  assert.ok(gpu.copyBufferCalls.length >= 1, 'alias split must have copied aliased read-only range before reopening compute pass');
});

test('Fix 1(b): Intermediate layout:auto pipeline clearing @group(3) recovers live @group(3) for subsequent explicit compute DispatchIndirect (and skips cleanly if never received)', () => {
  // Subcase A: @group(3) bound on explicit pipeline 62, then layout:'auto' pipeline 61 runs and
  // clears slot 3, then explicit pipeline 62 resumes without re-issuing SetBindGroup2(3).
  {
    const gpu = createDawnComputeValidatorGpu();
    const { processor, handler } = setupProcessor(gpu);

    const stream = concat(
      createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
      createShaderPacket(101, SHADER_STAGE.COMPUTE, CS_G0_ONLY_MISMATCH),
      createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
      createBindGroupLayoutPacket(1, [
        { binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 },
      ]),
      createBindGroupLayoutPacket(2, [
        { binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 },
      ]),
      createPipelineLayoutPacket(10, [1, 0, 0, 2]),
      createComputePipeline2Packet({ id: 61, csId: 101, layoutId: 10 }), // layout:'auto' (group 0 only)
      createComputePipeline2Packet({ id: 62, csId: 102, layoutId: 10 }), // explicit (group 0 + group 3)
      createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
      createBindGroup2Packet(23, 2, [{ binding: 16, type: 0, id: 2, offset: 0, size: 1024 }]),
      beginFramePacket(),
      // Bind group 3 on explicit pipeline 62 so activeGroupIds[3] = 23
      setComputePipelinePacket(62),
      setBindGroup2Packet(0, 20),
      setBindGroup2Packet(3, 23),
      dispatchComputePacket(1, 1, 1),
      // Switch to auto-layout pipeline 61 (does not use group 3)
      setComputePipelinePacket(61),
      setBindGroup2Packet(0, 20),
      dispatchComputePacket(1, 1, 1),
      // Switch back to explicit pipeline 62 without re-sending SetBindGroup2(3)
      setComputePipelinePacket(62),
      setBindGroup2Packet(0, 20),
      dispatchIndirectPacket(3, 0),
      presentPacket()
    );

    processor.executeCommandBuffer(stream);
    assert.equal(handler.stats.errors, 0, handler.lastError);
    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

    const indDispatches = gpu.computePasses.flatMap((p) =>
      p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
    );
    assert.equal(indDispatches.length, 1, 'explicit pipeline 62 DispatchWorkgroupsIndirect must recover @group(3) and execute');
    assert.ok(indDispatches[0].boundGroups[3], 'group 3 must be physically bound on compute pass');
  }

  // Subcase B (Exact Chrome Iter 23 root cause): SetBindGroup2(3) sent while auto-layout pipeline 61
  // is active -> render_state_packets drops the RT arena bind on auto pipeline 61 yet marks
  // boundComputeGroupsMask |= 8 -> subsequent explicit pipeline 62 DispatchIndirect reaches
  // wgpu_pass_dispatch with NO group 3 -> MUST be skipped cleanly with 0 Dawn errors!
  {
    const gpu = createDawnComputeValidatorGpu();
    const { processor, handler } = setupProcessor(gpu);

    const stream = concat(
      createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
      createShaderPacket(101, SHADER_STAGE.COMPUTE, CS_G0_ONLY_MISMATCH),
      createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
      createBindGroupLayoutPacket(1, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
      createBindGroupLayoutPacket(2, [{ binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 }]),
      createPipelineLayoutPacket(10, [1, 0, 0, 2]),
      createComputePipeline2Packet({ id: 61, csId: 101, layoutId: 10 }),
      createComputePipeline2Packet({ id: 62, csId: 102, layoutId: 10 }),
      createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
      createBindGroup2Packet(23, 2, [{ binding: 16, type: 0, id: 2, offset: 0, size: 1024 }]),
      beginFramePacket(),
      setComputePipelinePacket(61),
      setBindGroup2Packet(0, 20),
      setBindGroup2Packet(3, 23),
      dispatchComputePacket(1, 1, 1),
      setComputePipelinePacket(62),
      setBindGroup2Packet(0, 20),
      dispatchIndirectPacket(3, 0),
      presentPacket()
    );

    processor.executeCommandBuffer(stream);
    assert.equal(handler.stats.errors, 0, handler.lastError);
    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

    const indDispatches = gpu.computePasses.flatMap((p) =>
      p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
    );
    assert.equal(indDispatches.length, 0, 'unbound @group(3) DispatchIndirect must be skipped cleanly instead of failing Dawn');
    assert.ok(processor._passDispatch.getGuardStats().bglMismatchDispatchSkips >= 1);
    assert.ok(processor._unboundBindGroupCount >= 1);
  }
});

test('Fix 1(b)+1(d): Explicit compute pipeline requiring @group(3) cleanly skips DispatchCompute & DispatchIndirect when @group(3) was never bound or destroyed (both flushPresent and coalesceIntermediatePresent)', () => {
  const gpu = createDawnComputeValidatorGpu();
  const { processor, handler } = setupProcessor(gpu);

  const stream = concat(
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC, 1024),
    createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
    createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
    createShaderPacket(101, SHADER_STAGE.COMPUTE, CS_G0_ONLY_MISMATCH),
    createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
    createBindGroupLayoutPacket(1, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
    createBindGroupLayoutPacket(2, [{ binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 }]),
    createPipelineLayoutPacket(10, [1, 0, 0, 2]),
    createComputePipeline2Packet({ id: 61, csId: 101, layoutId: 10 }),
    createComputePipeline2Packet({ id: 62, csId: 102, layoutId: 10 }),
    createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
    createBindGroup2Packet(23, 2, [{ binding: 16, type: 0, id: 2, offset: 0, size: 1024 }]),
    // Frame 1 (coalesced intermediate present): trigger dropped group 3 so dispatch reaches wgpu_pass_dispatch!
    beginFramePacket(),
    setComputePipelinePacket(61),
    setBindGroup2Packet(0, 20),
    setBindGroup2Packet(3, 23),
    setComputePipelinePacket(62),
    setBindGroup2Packet(0, 20),
    dispatchComputePacket(1, 1, 1),
    dispatchIndirectPacket(3, 0),
    presentPacket(),
    // Frame 2 (final present): same missing group 3 in flushPresent!
    beginFramePacket(),
    setComputePipelinePacket(61),
    setBindGroup2Packet(0, 20),
    setBindGroup2Packet(3, 23),
    setComputePipelinePacket(62),
    setBindGroup2Packet(0, 20),
    dispatchComputePacket(1, 1, 1),
    dispatchIndirectPacket(3, 0),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  const allDispatches = gpu.computePasses.flatMap((p) =>
    p.ops.filter((o) => o.op === 'dispatchWorkgroups' || o.op === 'dispatchWorkgroupsIndirect')
  );
  assert.equal(allDispatches.length, 0, 'all dispatches missing required @group(3) must be skipped cleanly');
  assert.ok(processor._unboundBindGroupCount >= 4, `expected >= 4 unbound skips in wgpu_pass_dispatch, got ${processor._unboundBindGroupCount}`);
});

test('Fix 1(c): layout:auto compute pipeline requiring @group(0) + @group(3) remaps & binds @group(3), and skips cleanly if @group(3) cannot be bound', () => {
  // Subcase A: layout:'auto' pipeline with @group(0) + @group(3) succeeds when group 3 is available.
  {
    const gpu = createDawnComputeValidatorGpu();
    const { processor, handler } = setupProcessor(gpu);

    const stream = concat(
      createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
      createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
      // Create layout:'auto' compute pipeline (layoutId = 0)
      createComputePipeline2Packet({ id: 70, csId: 102, layoutId: 0 }),
      createBindGroupLayoutPacket(1, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
      createBindGroupLayoutPacket(2, [{ binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 }]),
      createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
      createBindGroup2Packet(23, 2, [{ binding: 16, type: 0, id: 2, offset: 0, size: 1024 }]),
      beginFramePacket(),
      setBindGroup2Packet(3, 23), // bound before setComputePipeline
      setComputePipelinePacket(70),
      setBindGroup2Packet(0, 20),
      dispatchIndirectPacket(3, 0),
      presentPacket()
    );

    processor.executeCommandBuffer(stream);
    assert.equal(handler.stats.errors, 0, handler.lastError);
    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
    const indDispatches = gpu.computePasses.flatMap((p) =>
      p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
    );
    assert.equal(indDispatches.length, 1);
    assert.ok(indDispatches[0].boundGroups[0], 'auto-layout group 0 must be bound');
    assert.ok(indDispatches[0].boundGroups[3], 'auto-layout group 3 must be remapped and bound');
  }

  // Subcase B: layout:'auto' pipeline whose @group(3) cannot be bound (getBindGroupLayout(3) throws)
  // must cleanly skip dispatch instead of encoding DispatchWorkgroupsIndirect with unbound @group(3)!
  {
    const gpu = createDawnComputeValidatorGpu({ failAutoGroup3Bgl: true });
    const { processor, handler } = setupProcessor(gpu);

    const stream = concat(
      createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
      createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
      createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
      createComputePipeline2Packet({ id: 71, csId: 102, layoutId: 0 }),
      createBindGroupLayoutPacket(1, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
      createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
      beginFramePacket(),
      setComputePipelinePacket(71),
      setBindGroup2Packet(0, 20),
      dispatchIndirectPacket(3, 0),
      presentPacket()
    );

    processor.executeCommandBuffer(stream);
    assert.equal(handler.stats.errors, 0, handler.lastError);
    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
    const indDispatches = gpu.computePasses.flatMap((p) =>
      p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
    );
    assert.equal(indDispatches.length, 0, 'dispatch must be skipped when required auto-layout @group(3) cannot bind');
    assert.ok(processor._unboundBindGroupCount >= 1);
  }
});

test('Fix 1(a)+1(b): coalesceIntermediatePresent re-binds @group(3) across pass transition and pre-pass v1 setBindGroup before SetComputePipeline on DispatchIndirect', () => {
  const gpu = createDawnComputeValidatorGpu();
  const { processor, handler } = setupProcessor(gpu);

  const setBindGroupV1Packet = (groupIndex, bindGroupId) =>
    u32Packet(OPCODES.SET_BIND_GROUP, [groupIndex, bindGroupId]);

  const stream = concat(
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
    createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024),
    createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
    createShaderPacket(102, SHADER_STAGE.COMPUTE, CS_G0_AND_G3),
    createBindGroupLayoutPacket(1, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
    createBindGroupLayoutPacket(2, [{ binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 }]),
    createPipelineLayoutPacket(10, [1, 0, 0, 2]),
    createComputePipeline2Packet({ id: 62, csId: 102, layoutId: 10 }),
    createBindGroup2Packet(20, 1, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
    createBindGroup2Packet(23, 2, [{ binding: 16, type: 0, id: 2, offset: 0, size: 1024 }]),
    // Frame 1 (coalesced intermediate present): pre-pass SetBindGroup(3, 23) BEFORE SetComputePipeline!
    beginFramePacket(),
    setBindGroupV1Packet(3, 23),
    setComputePipelinePacket(62),
    setBindGroup2Packet(0, 20),
    dispatchIndirectPacket(3, 0),
    presentPacket(),
    // Frame 2 (final present)
    beginFramePacket(),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  const indDispatches = gpu.computePasses.flatMap((p) =>
    p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
  );
  assert.equal(indDispatches.length, 1);
  assert.ok(indDispatches[0].boundGroups[0]);
  assert.ok(indDispatches[0].boundGroups[3], 'pre-pass SetBindGroup(3) in coalesceIntermediatePresent must bind on compute pass');
});

// ============================================================================
// 2. Chrome Iter 23 Writable-vs-Writable Storage Texture Subresource Aliasing
// ============================================================================

for (const chromeNativeViews of [false, true]) {
  test(`Fix 2 (chromeNativeViews=${chromeNativeViews}): 480x270 rgba8unorm mip 1 bound writable at group 0 binding 2 & 3 + group 3 RT arena resolves with 0 Dawn errors`, () => {
    const gpu = createDawnComputeValidatorGpu({ chromeNativeViews });
    const { processor, handler } = setupProcessor(gpu);

    const stream = concat(
      createTexture2Packet(50, {
        width: 480,
        height: 270,
        mipLevelCount: 3,
        formatCode: FMT.RGBA8_UNORM,
        usage: TEX_USAGE.STORAGE_BINDING | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
      }),
      createBufferPacket(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, 1024), // RT arena
      createBufferPacket(3, BUF_USAGE.INDIRECT, 64),
      createShaderPacket(103, SHADER_STAGE.COMPUTE, CS_DUAL_WRITABLE_TEX_G0_AND_G3),
      // BGL 1: group 0 binding 2 & binding 3 both write-only storageTexture rgba8unorm (viewDimension 2 = '2d')
      createBindGroupLayoutPacket(1, [
        { binding: 2, visibility: STAGE.COMPUTE, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
        { binding: 3, visibility: STAGE.COMPUTE, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
      ]),
      // BGL 2: group 3 RT arena
      createBindGroupLayoutPacket(2, [
        { binding: 16, visibility: STAGE.COMPUTE, type: 0, subtype: 2 },
      ]),
      createPipelineLayoutPacket(10, [1, 0, 0, 2]),
      createComputePipeline2Packet({ id: 80, csId: 103, layoutId: 10 }),
      // Bind group 0: binding 2 AND binding 3 both reference texture 50 mip 1 (baseMip=1, mipCount=1, baseLayer=0, layerCount=1)
      createBindGroup2Packet(20, 1, [
        {
          binding: 2,
          type: 1,
          id: 50,
          viewFormat: FMT.RGBA8_UNORM,
          viewDimension: 2,
          baseMip: 1,
          mipCount: 1,
          baseLayer: 0,
          layerCount: 1,
        },
        {
          binding: 3,
          type: 1,
          id: 50,
          viewFormat: FMT.RGBA8_UNORM,
          viewDimension: 2,
          baseMip: 1,
          mipCount: 1,
          baseLayer: 0,
          layerCount: 1,
        },
      ]),
      createBindGroup2Packet(23, 2, [
        { binding: 16, type: 0, id: 2, offset: 0, size: 1024 },
      ]),
      beginFramePacket(),
      setComputePipelinePacket(80),
      setBindGroup2Packet(0, 20),
      setBindGroup2Packet(3, 23),
      dispatchIndirectPacket(3, 0),
      presentPacket()
    );

    processor.executeCommandBuffer(stream);
    assert.equal(handler.stats.errors, 0, handler.lastError);
    assert.deepEqual(
      gpu.validationErrors,
      [],
      `Expected 0 Dawn validation errors (chromeNativeViews=${chromeNativeViews}), got: ${gpu.validationErrors.join('; ')}`
    );

    // Verify dispatch executed with both group 0 (remapped) and group 3 (re-bound)
    const indDispatches = gpu.computePasses.flatMap((p) =>
      p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
    );
    assert.equal(indDispatches.length, 1, 'DispatchWorkgroupsIndirect must execute cleanly');
    const bg0 = indDispatches[0].boundGroups[0];
    const bg3 = indDispatches[0].boundGroups[3];
    assert.ok(bg0, 'remapped group 0 must be bound');
    assert.ok(bg3, 'group 3 RT arena must remain bound after alias pass split');

    // Verify binding 2 and binding 3 point to DISTINCT underlying GPUTextures
    const view2Meta = gpu.viewToMeta.get(bg0.entries[0].resource);
    const view3Meta = gpu.viewToMeta.get(bg0.entries[1].resource);
    assert.ok(view2Meta && view3Meta);
    assert.notEqual(
      view2Meta.texture,
      view3Meta.texture,
      'duplicate writable binding 3 must be remapped to a distinct scratch GPUTexture'
    );

    // Verify scratch texture exact mip-1 dimensions (480>>>1 = 240, 270>>>1 = 135) & usages
    const scratchTex = view3Meta.texture;
    assert.equal(scratchTex.width, 240);
    assert.equal(scratchTex.height, 135);
    assert.equal(scratchTex.mipLevelCount, 1);
    assert.equal(scratchTex.format, 'rgba8unorm');
    assert.equal(scratchTex.usage, SCRATCH_STORAGE_TEXTURE_USAGE);
    assert.equal(view3Meta.baseMip, 0);
    assert.equal(view3Meta.mipCount, 1);

    // Verify pre-pass copyTextureToTexture copied mip 1 (240x135x1) -> scratch mip 0
    assert.equal(gpu.copyTextureCalls.length, 1);
    const copy = gpu.copyTextureCalls[0];
    assert.equal(copy.src.texture, view2Meta.texture);
    assert.equal(copy.src.mipLevel, 1);
    assert.equal(copy.dst.texture, scratchTex);
    assert.equal(copy.dst.mipLevel, 0);
    assert.deepEqual(copy.extent, { width: 240, height: 135, depthOrArrayLayers: 1 });
  });
}

test('Fix 2 unit: PassAliasResolver handles 3x writable bindings, disjoint mips/layers (zero-alloc), missing COPY_SRC, chromeNativeViews _wgpuOwnerTexture, cross-group aliasing, and bounded pool reuse/eviction', () => {
  const gpu = createDawnComputeValidatorGpu({ chromeNativeViews: true });
  const resolver = new PassAliasResolver(gpu.device, {
    idleFrames: 2,
    textureSoftBudgetBytes: 240 * 135 * 4 * 2,
  });

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 2, visibility: STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
      { binding: 3, visibility: STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
      { binding: 4, visibility: STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    ],
  });

  const tex = gpu.device.createTexture({
    size: { width: 480, height: 270, depthOrArrayLayers: 2 },
    mipLevelCount: 3,
    format: 'rgba8unorm',
    usage: TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
  });

  function makeChromeView(t, viewDesc) {
    const v = t.createView(viewDesc);
    v._wgpuOwnerTexture = t;
    return v;
  }

  // 1) Disjoint mips (mip 0 vs mip 1) -> zero false positives, 0 scratch textures created
  const baseTexCount = gpu.createdTextures.length;
  const encDisjoint = gpu.device.createCommandEncoder();
  const disjointRes = resolver.resolvePassAliases(encDisjoint, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 2,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
        {
          binding: 3,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.equal(disjointRes, null);
  assert.equal(gpu.createdTextures.length, baseTexCount, 'disjoint mips must create 0 scratch textures');

  // 2) Disjoint array layers (layer 0 vs layer 1 at same mip 1) -> zero false positives
  const disjointLayerRes = resolver.resolvePassAliases(encDisjoint, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 2,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
        {
          binding: 3,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 1, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 1, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.equal(disjointLayerRes, null);
  assert.equal(gpu.createdTextures.length, baseTexCount, 'disjoint layers must create 0 scratch textures');

  // 3) 3x overlapping writable storage bindings on mip 1 layer 0 via _wgpuOwnerTexture -> 2 DISTINCT scratch textures!
  const encTriple = gpu.device.createCommandEncoder();
  const tripleGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 2,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
        {
          binding: 3,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
        {
          binding: 4,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
  ];
  const tripleRes = resolver.resolvePassAliases(encTriple, tripleGroups);
  assert.ok(tripleRes && tripleRes.remappedBindGroups[0]);
  const t0 = gpu.viewToMeta.get(tripleRes.remappedBindGroups[0].entries[0].resource).texture;
  const t1 = gpu.viewToMeta.get(tripleRes.remappedBindGroups[0].entries[1].resource).texture;
  const t2 = gpu.viewToMeta.get(tripleRes.remappedBindGroups[0].entries[2].resource).texture;
  assert.equal(t0, tex, 'first writable binding stays direct on source texture');
  assert.notEqual(t1, tex);
  assert.notEqual(t2, tex);
  assert.notEqual(t1, t2, 'second and third writable bindings must get distinct scratch textures');
  assert.equal(resolver.getStats().rwTexAliases, 2);

  // 4) Pool reuse on next frame (0 new textures created!)
  resolver.endFrame();
  const afterFrame1TexCount = gpu.createdTextures.length;
  const encReuse = gpu.device.createCommandEncoder();
  const reuseRes = resolver.resolvePassAliases(encReuse, tripleGroups);
  assert.ok(reuseRes && reuseRes.remappedBindGroups[0]);
  assert.equal(gpu.createdTextures.length, afterFrame1TexCount, 'second frame must reuse pooled storage scratch textures');
  assert.ok(resolver.getStats().texturePool.hits >= 2);

  // 5) Idle eviction cleans up and destroys pooled storage scratch textures
  resolver.endFrame();
  resolver.endFrame();
  resolver.endFrame();
  assert.equal(resolver.getStats().texturePool.liveCount, 0, 'idle scratch textures must be evicted');
  assert.equal(t1.destroyed, true, 'evicted scratch texture 1 must be destroyed');
  assert.equal(t2.destroyed, true, 'evicted scratch texture 2 must be destroyed');

  // 6) Source texture missing COPY_SRC still resolves writable-vs-writable alias without calling copyTextureToTexture
  const texNoCopySrc = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    format: 'rgba8unorm',
    usage: TEX_USAGE.STORAGE_BINDING, // no COPY_SRC!
  });
  const copiesBefore = gpu.copyTextureCalls.length;
  const encNoCopy = gpu.device.createCommandEncoder();
  const noCopyRes = resolver.resolvePassAliases(encNoCopy, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 2,
          type: 'storage-texture',
          resource: makeChromeView(texNoCopySrc, { baseMipLevel: 0, mipLevelCount: 1 }),
          viewDesc: { baseMipLevel: 0, mipLevelCount: 1 },
          isWritableTexture: true,
        },
        {
          binding: 3,
          type: 'storage-texture',
          resource: makeChromeView(texNoCopySrc, { baseMipLevel: 0, mipLevelCount: 1 }),
          viewDesc: { baseMipLevel: 0, mipLevelCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.ok(noCopyRes && noCopyRes.remappedBindGroups[0], 'missing COPY_SRC must still remap duplicate writable binding');
  assert.equal(gpu.copyTextureCalls.length, copiesBefore, 'missing COPY_SRC must skip copyTextureToTexture cleanly');
  assert.deepEqual(gpu.validationErrors, []);

  // 7) Cross-group writable-vs-writable (group 0 vs group 3) rebuilds ONLY group 3
  const bgl3 = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 18, visibility: STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    ],
  });
  const encCross = gpu.device.createCommandEncoder();
  const crossRes = resolver.resolvePassAliases(encCross, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 2,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
    null,
    null,
    {
      groupIndex: 3,
      layout: bgl3,
      entries: [
        {
          binding: 18,
          type: 'storage-texture',
          resource: makeChromeView(tex, { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.ok(crossRes);
  assert.equal(crossRes.remappedBindGroups[0], null, 'group 0 stays untouched');
  assert.ok(crossRes.remappedBindGroups[3], 'only group 3 is rebuilt for cross-group writable texture alias');
  assert.deepEqual(gpu.validationErrors, []);

  resolver.destroy();
  assert.equal(resolver.getStats().texturePool.liveCount, 0);
});

test('Chrome Iter 33: DispatchWorkgroupsIndirect aliasing writable Storage(read-write) buffer copies 12B indirect args to scratch buffer with 0 Dawn errors', () => {
  const gpu = createDawnComputeValidatorGpu();
  const { processor, handler } = setupProcessor(gpu);

  const CS_RW_BUF = `
    @group(0) @binding(0) var<storage, read_write> rw_buf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() {
      rw_buf[0] = rw_buf[0] + 1u;
    }
  `;

  // Buffer 7 is BOTH Indirect AND writable Storage (exact Iter 33 Dawn error: usage (Indirect|Storage(read-write))).
  const stream = concat(
    createBufferPacket(7, BUF_USAGE.STORAGE | BUF_USAGE.INDIRECT | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(107, SHADER_STAGE.COMPUTE, CS_RW_BUF),
    createBindGroupLayoutPacket(70, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
    createPipelineLayoutPacket(71, [70]),
    createComputePipeline2Packet({ id: 72, csId: 107, layoutId: 71 }),
    createBindGroup2Packet(73, 70, [{ binding: 0, type: 0, id: 7, offset: 0, size: 256 }]),
    beginFramePacket(),
    setComputePipelinePacket(72),
    setBindGroup2Packet(0, 73),
    dispatchIndirectPacket(7, 16),
    presentPacket()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);

  const guestBuf = processor.buffers.get(7);
  const indDispatches = gpu.computePasses.flatMap((p) =>
    p.ops.filter((o) => o.op === 'dispatchWorkgroupsIndirect')
  );
  assert.equal(indDispatches.length, 1, 'DispatchWorkgroupsIndirect must execute via scratch indirect buffer');
  assert.notEqual(
    indDispatches[0].buf,
    guestBuf,
    'DispatchWorkgroupsIndirect must NOT read from the same buffer bound as writable storage in the pass'
  );
  assert.equal(indDispatches[0].off, 0, 'scratch indirect dispatch reads at offset 0');
  assert.equal(gpu.copyBufferCalls.length, 1, '12-byte indirect args copy must run before compute pass');
  assert.equal(gpu.copyBufferCalls[0].src, guestBuf);
  assert.equal(gpu.copyBufferCalls[0].srcOff, 16);
  assert.equal(gpu.copyBufferCalls[0].dst, indDispatches[0].buf);
  assert.equal(gpu.copyBufferCalls[0].dstOff, 0);
  assert.equal(gpu.copyBufferCalls[0].size, 12);

  // Verify onDeviceLost cleanly destroys and clears the cached indirect scratch buffer.
  const scratchBuf = processor._passDispatch._indirectArgsScratchBuffer;
  assert.ok(scratchBuf, 'scratch indirect buffer must be cached');
  processor._passDispatch.onDeviceLost(processor);
  assert.equal(scratchBuf.destroyed, true, 'scratch indirect buffer must be destroyed on device loss');
  assert.equal(processor._passDispatch._indirectArgsScratchBuffer, null);
});
