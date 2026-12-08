import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  getEffectiveViewFormat,
  V2_OPCODES,
} = require('../web/workers/render_state_packets.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { KEY_OFFSET, KEY_SIZE } = require('../web/workers/pipeline_packet_codec.js');

const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
const TEX_USAGE = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};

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

function createTexture2Packet(
  id,
  {
    width = 1280,
    height = 720,
    depthOrArrayLayers = 1,
    mipLevelCount = 1,
    sampleCount = 1,
    dimension = 1, // 2d
    formatCode = FMT.RGBA8_UNORM,
    usage = TEX_USAGE.RENDER_ATTACHMENT |
      TEX_USAGE.TEXTURE_BINDING |
      TEX_USAGE.STORAGE_BINDING |
      TEX_USAGE.COPY_SRC |
      TEX_USAGE.COPY_DST,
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
    if (c.viewFormat) v.setUint8(o + 8, c.viewFormat);
    if (c.viewDimension) v.setUint8(o + 9, c.viewDimension);
    if (c.viewAspect) v.setUint8(o + 10, c.viewAspect);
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
    if (depthStencil.viewFormat) v.setUint8(d + 8, depthStencil.viewFormat);
    v.setFloat32(
      d + 24,
      depthStencil.depthClearValue !== undefined ? depthStencil.depthClearValue : 1.0,
      true
    );
    v.setUint32(d + 28, depthStencil.stencilClearValue || 0, true);
    v.setUint8(d + 32, depthStencil.depthReadOnly ? 1 : 0);
    v.setUint8(d + 33, depthStencil.stencilReadOnly ? 1 : 0);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, new Uint8Array(buf));
}

function endRenderPassPacket() {
  return packet(V2_OPCODES.END_RENDER_PASS);
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynOffsets = []) {
  const words = [groupIndex, bindGroupId, dynOffsets.length, 0, ...dynOffsets];
  return u32Packet(V2_OPCODES.SET_BIND_GROUP2, words);
}

function setPipelinePacket(id) {
  return u32Packet(OPCODES.SET_PIPELINE, [id]);
}

function drawPacket(vertexCount = 3, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  return u32Packet(OPCODES.DRAW, [vertexCount, instanceCount, firstVertex, firstInstance]);
}

function beginFramePacket() {
  return packet(OPCODES.BEGIN_FRAME);
}

function presentPacket() {
  return packet(OPCODES.PRESENT);
}

/**
 * Strict Dawn-spec mock GPUDevice enforcing:
 *  1) IMMEDIATE render-pass resource usage tracking on `pass.setBindGroup(...)` (even with 0 draws!)
 *     — catching `Texture usage (TextureBinding|Storage(write-only))` or `RenderAttachment` conflicts
 *     the moment `setBindGroup` touches an open `GPURenderPassEncoder`.
 *  2) Strict `-srgb` texture view format validation (forbids `-srgb` view on `STORAGE_BINDING`
 *     textures or linear textures whose `viewFormats` omit the `-srgb` format).
 *  3) Strict render-pipeline `Attachment state` format validation on `pass.setPipeline` AND `pass.draw`.
 *  4) Auto-layout `getBindGroupLayout(g)` parsing of WGSL `@group(g) @binding(b)` declarations so
 *     storage vs sampled texture bindings are validated accurately.
 */
function createStrictDawnValidatorGpu({ asyncRenderCompile = false } = {}) {
  const validationErrors = [];
  const renderPasses = [];
  const copyTextureCalls = [];
  const createdPipelines = [];
  const pendingAsyncRenderCompiles = [];
  let nextHandle = 1;

  function parseWgslAutoEntries(code, groupIndex) {
    if (typeof code !== 'string') return [];
    const entries = [];
    const re = /@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+\w+\s*:\s*([^;]+);/g;
    let m;
    while ((m = re.exec(code)) !== null) {
      const g = Number(m[1]);
      if (g !== groupIndex) continue;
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
      depthOrArrayLayers: desc.size ? (Array.isArray(desc.size) ? desc.size[2] || 1 : desc.size.depthOrArrayLayers || 1) : 1,
      mipLevelCount: desc.mipLevelCount || 1,
      sampleCount: desc.sampleCount || 1,
      dimension: desc.dimension || '2d',
      format: desc.format || 'rgba8unorm',
      usage: desc.usage || 0,
      viewFormats: Array.isArray(desc.viewFormats) ? desc.viewFormats.slice() : [],
      desc: { ...desc },
      destroyed: false,
      createView(vDesc) {
        const reqFmt = vDesc && vDesc.format ? vDesc.format : tex.format;
        // Strict Dawn rule: -srgb view forbidden on STORAGE_BINDING texture or without matching viewFormats.
        if (reqFmt.endsWith('-srgb') && reqFmt !== tex.format) {
          if ((tex.usage & TEX_USAGE.STORAGE_BINDING) !== 0) {
            validationErrors.push(
              `createView: cannot create sRGB view (${reqFmt}) on STORAGE_BINDING texture (${tex.format})`
            );
          } else if (!tex.viewFormats.includes(reqFmt)) {
            validationErrors.push(
              `createView: viewFormat ${reqFmt} not in texture viewFormats [${tex.viewFormats.join(',')}]`
            );
          }
        }
        return {
          kind: 'GPUTextureView',
          handle: nextHandle++,
          texture: tex,
          // Intentionally omit `.format` on the view object (just like real WebGPU GPUTextureView!)
          // and keep the real format in `_dawnActualFormat` for strict validation!
          _dawnActualFormat: reqFmt,
          desc: vDesc ? { ...vDesc } : undefined,
          destroyed: false,
        };
      },
      destroy() {
        tex.destroyed = true;
      },
    };
    return tex;
  }

  const swapchainTexture = makeTexture({
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    format: 'bgra8unorm',
    usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.COPY_SRC,
  });
  const swapchainView = swapchainTexture.createView();

  function buildRenderPipelineObj(desc) {
    const autoBgls = new Map();
    const vsCode = desc && desc.vertex && desc.vertex.module ? desc.vertex.module.code || '' : '';
    const fsCode = desc && desc.fragment && desc.fragment.module ? desc.fragment.module.code || '' : '';
    const pipe = {
      kind: 'GPURenderPipeline',
      handle: nextHandle++,
      desc: {
        ...desc,
        fragment: desc && desc.fragment ? {
          ...desc.fragment,
          targets: Array.isArray(desc.fragment.targets)
            ? desc.fragment.targets.map((t) => (t ? { ...t } : t))
            : [],
        } : undefined,
      },
      destroyed: false,
      getBindGroupLayout(g) {
        if (desc && desc.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bgls)) {
          return desc.layout.bgls[g] || null;
        }
        if (!autoBgls.has(g)) {
          const entries = [
            ...parseWgslAutoEntries(vsCode, g),
            ...parseWgslAutoEntries(fsCode, g),
          ];
          autoBgls.set(g, {
            kind: 'GPUBindGroupLayout',
            handle: nextHandle++,
            autoPipeline: pipe,
            groupIndex: g,
            entries,
          });
        }
        return autoBgls.get(g);
      },
    };
    createdPipelines.push(pipe);
    return pipe;
  }

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 64,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxTextureDimension2D: 8192,
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createTexture(desc) {
      return makeTexture(desc);
    },
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size || 0,
        usage: desc.usage || 0,
        desc: { ...desc },
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc: desc ? { ...desc } : {} };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code || '' };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
      };
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        handle: nextHandle++,
        bgls: Array.isArray(desc.bindGroupLayouts) ? desc.bindGroupLayouts.slice() : [],
      };
    },
    createBindGroup(desc) {
      return {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        desc: {
          layout: desc.layout,
          entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        },
        destroyed: false,
      };
    },
    ...(asyncRenderCompile
      ? {
          createRenderPipelineAsync(desc) {
            return new Promise((resolve) => {
              pendingAsyncRenderCompiles.push({ desc, resolve: () => resolve(buildRenderPipelineObj(desc)) });
            });
          },
        }
      : {
          createRenderPipeline(desc) {
            return buildRenderPipelineObj(desc);
          },
        }),
    createComputePipeline(desc) {
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        destroyed: false,
        getBindGroupLayout() {
          return { kind: 'GPUBindGroupLayout', handle: nextHandle++, entries: [] };
        },
      };
    },
    createCommandEncoder() {
      const encoder = {
        _noRetainPassDescriptor: true,
        copyTextureToTexture(src, dst, size) {
          copyTextureCalls.push({ srcTex: src.texture, dstTex: dst.texture, size });
        },
        copyBufferToBuffer() {},
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        beginRenderPass(desc) {
          const colorFormats = Array.isArray(desc.colorAttachments)
            ? desc.colorAttachments.map((a) => (a && a.view ? a.view._dawnActualFormat || null : null))
            : [];
          const passIndex = renderPasses.length;
          // Dawn render-pass-wide texture usage tracker: Map<GPUTexture, Set<string>>
          const texUsages = new Map();
          const addTexUsage = (tex, usageName) => {
            if (!tex) return;
            let set = texUsages.get(tex);
            if (!set) {
              set = new Set();
              texUsages.set(tex, set);
            }
            set.add(usageName);
          };
          if (Array.isArray(desc.colorAttachments)) {
            for (const att of desc.colorAttachments) {
              if (att && att.view && att.view.texture) {
                addTexUsage(att.view.texture, 'RenderAttachment');
              }
            }
          }
          const passRec = {
            index: passIndex,
            colorFormats,
            setBindGroupCalls: [],
            setPipelineCalls: [],
            drawCalls: 0,
            texUsages,
            ended: false,
          };
          renderPasses.push(passRec);

          let boundPipeline = null;
          const checkPipelineAttachmentCompat = (pipe, where) => {
            if (!pipe || !pipe.desc || !pipe.desc.fragment) return;
            const targets = pipe.desc.fragment.targets || [];
            for (let i = 0; i < Math.max(targets.length, colorFormats.length); i += 1) {
              const pFmt = targets[i] ? targets[i].format : null;
              const aFmt = colorFormats[i] || null;
              if (pFmt && aFmt && pFmt !== aFmt) {
                validationErrors.push(
                  `Attachment state (${where}): Color attachment [${i}] format (${aFmt}) does not match pipeline target format (${pFmt})`
                );
              }
            }
          };

          return {
            setPipeline(pipe) {
              boundPipeline = pipe;
              passRec.setPipelineCalls.push(pipe);
              checkPipelineAttachmentCompat(pipe, `pass#${passIndex}.setPipeline`);
            },
            setBindGroup(groupIndex, bg, dynOffsets) {
              passRec.setBindGroupCalls.push({
                groupIndex,
                bg,
                dynOffsets: dynOffsets ? Array.from(dynOffsets) : null,
              });
              if (!bg || !Array.isArray(bg.entries)) return;
              const layoutEntries = bg.layout && Array.isArray(bg.layout.entries) ? bg.layout.entries : [];
              const byBinding = new Map(layoutEntries.map((e) => [e.binding, e]));
              // STRICT DAWN RULE: Calling setBindGroup IMMEDIATELY records resource usages into
              // the render pass usage scope, even if draw() is never called!
              for (const entry of bg.entries) {
                if (!entry || !entry.resource || entry.resource.kind !== 'GPUTextureView') continue;
                const tex = entry.resource.texture;
                const le = byBinding.get(entry.binding);
                if (le && le.storageTexture && le.storageTexture.access !== 'read-only') {
                  addTexUsage(tex, 'Storage(write-only)');
                } else {
                  addTexUsage(tex, 'TextureBinding');
                }
              }
            },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw() {
              passRec.drawCalls += 1;
              checkPipelineAttachmentCompat(boundPipeline, `pass#${passIndex}.draw`);
            },
            drawIndexed() {
              passRec.drawCalls += 1;
              checkPipelineAttachmentCompat(boundPipeline, `pass#${passIndex}.drawIndexed`);
            },
            end() {
              passRec.ended = true;
              // Validate Dawn render pass usage scope!
              for (const [tex, usages] of texUsages.entries()) {
                const hasWritable = usages.has('Storage(write-only)') || usages.has('RenderAttachment');
                if (hasWritable && usages.size > 1) {
                  validationErrors.push(
                    `Texture (${tex.width}x${tex.height} ${tex.format}) usage (${Array.from(usages).sort().join('|')}) includes writable usage and another usage in the same synchronization scope. - While validating render pass #${passIndex} usage.`
                  );
                }
              }
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
      return encoder;
    },
  };

  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  return {
    device,
    ctx,
    validationErrors,
    renderPasses,
    copyTextureCalls,
    createdPipelines,
    pendingAsyncRenderCompiles,
    swapchainTexture,
    swapchainView,
  };
}

const VS_CODE = `
  @vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
`;

const FS_STORAGE_WRITE = `
  @group(0) @binding(0) var outTex: texture_storage_2d<rgba8unorm, write>;
  @fragment fn fs_main() -> @location(0) vec4<f32> {
    textureStore(outTex, vec2<i32>(0, 0), vec4<f32>(1.0));
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
  }
`;

const FS_TEXTURE_READ = `
  @group(0) @binding(0) var inTex: texture_2d<f32>;
  @fragment fn fs_main() -> @location(0) vec4<f32> {
    return textureLoad(inTex, vec2<i32>(0, 0), 0);
  }
`;

const FS_BOTH_READ_WRITE_SINGLE_GROUP = `
  @group(0) @binding(0) var inTex: texture_2d<f32>;
  @group(0) @binding(1) var outTex: texture_storage_2d<rgba8unorm, write>;
  @fragment fn fs_main() -> @location(0) vec4<f32> {
    let c = textureLoad(inTex, vec2<i32>(0, 0), 0);
    textureStore(outTex, vec2<i32>(0, 0), c);
    return c;
  }
`;

const FS_TWO_GROUP_READ_WRITE = `
  @group(0) @binding(0) var inTex: texture_2d<f32>;
  @group(1) @binding(0) var outTex: texture_storage_2d<rgba8unorm, write>;
  @fragment fn fs_main() -> @location(0) vec4<f32> {
    let c = textureLoad(inTex, vec2<i32>(0, 0), 0);
    textureStore(outTex, vec2<i32>(0, 0), c);
    return c;
  }
`;

const FS_SIMPLE = `
  @fragment fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.25, 0.5, 0.75, 1.0);
  }
`;

// ============================================================================
// Test (a): Cross-draw Storage(write-only) -> TextureBinding NEVER poisons pass_1
// ============================================================================

test('(a) Cross-draw Storage(write-only) -> TextureBinding on 1280x720 RGBA8Unorm NEVER calls pass_1.setBindGroup with readBg (normal & coalesced Present)', () => {
  for (const useCoalesced of [false, true]) {
    const gpu = createStrictDawnValidatorGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    const setup = concat(
      // Color RT 10 (offscreen) + 1280x720 RGBA8Unorm storage/sampled texture T = 11
      createTexture2Packet(10, {
        width: 1280,
        height: 720,
        formatCode: FMT.RGBA8_UNORM,
        usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
      }),
      createTexture2Packet(11, {
        width: 1280,
        height: 720,
        formatCode: FMT.RGBA8_UNORM,
        usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
      }),
      createShaderPacket(1, 0, VS_CODE),
      createShaderPacket(2, 1, FS_STORAGE_WRITE),
      createShaderPacket(3, 1, FS_TEXTURE_READ),
      // BGL 20: storage write-only; BGL 21: sampled texture
      createBindGroupLayoutPacket(20, [
        { binding: 0, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
      ]),
      createBindGroupLayoutPacket(21, [
        { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
      ]),
      createPipelineLayoutPacket(30, [20]),
      createPipelineLayoutPacket(31, [21]),
      createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
      createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 3, layoutId: 31, targets: [{ format: FMT.RGBA8_UNORM }] }),
      // writeBg = 50 (T as Storage write-only), readBg = 51 (T as TextureBinding)
      createBindGroup2Packet(50, 20, [{ binding: 0, type: 1, id: 11 }]),
      createBindGroup2Packet(51, 21, [{ binding: 0, type: 1, id: 11 }])
    );
    proc.executeCommandBuffer(setup);
    assert.equal(handler.stats.errors, 0, handler.lastError);

    const writeBg = proc.bindGroups.get(50);
    const readBg = proc.bindGroups.get(51);
    assert.ok(writeBg && readBg);

    const frame = concat(
      beginFramePacket(),
      beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
      setPipelinePacket(40),
      setBindGroup2Packet(0, 50), // Draw 1 binds T as Storage(write-only)
      drawPacket(3, 1),
      setPipelinePacket(41),
      setBindGroup2Packet(0, 51), // Draw 2 binds T as TextureBinding -> MUST NOT touch pass_1!
      drawPacket(3, 1),
      // Also test a dangling SetBindGroup2(writeBg) right before EndRenderPass with NO Draw 3!
      setBindGroup2Packet(0, 50),
      endRenderPassPacket()
    );
    if (useCoalesced) {
      // Queue frame commands without Present, then invoke coalesceIntermediatePresent directly.
      proc.executeCommandBuffer(frame);
      proc._passDispatch.coalesceIntermediatePresent(proc);
    } else {
      proc.executeCommandBuffer(concat(frame, presentPacket()));
    }

    assert.deepEqual(
      gpu.validationErrors,
      [],
      `coalesced=${useCoalesced}: expected 0 strict Dawn validation errors, got: ${gpu.validationErrors.join('; ')}`
    );
    assert.equal(gpu.renderPasses.length, 2, `coalesced=${useCoalesced}: expected clean 2-pass split`);

    // Verify pass_1 NEVER saw readBg and ONLY saw writeBg!
    const pass1Bgs = gpu.renderPasses[0].setBindGroupCalls.map((c) => c.bg);
    assert.equal(pass1Bgs.includes(readBg), false, 'pass_1 MUST NEVER call setBindGroup with readBg');
    assert.equal(pass1Bgs.includes(writeBg), true, 'pass_1 must bind writeBg for Draw 1');
    assert.equal(gpu.renderPasses[0].drawCalls, 1);

    // Verify pass_2 saw readBg and NEVER saw the dangling unused writeBg before EndRenderPass!
    const pass2Bgs = gpu.renderPasses[1].setBindGroupCalls.map((c) => c.bg);
    assert.equal(pass2Bgs.includes(readBg), true, 'pass_2 must bind readBg for Draw 2');
    assert.equal(pass2Bgs.includes(writeBg), false, 'dangling writeBg before EndRenderPass MUST NOT touch pass_2');
    assert.equal(gpu.renderPasses[1].drawCalls, 1);

    handler.destroy();
    proc.destroy();
  }
});

// ============================================================================
// Test (b): Within-draw TextureBinding|Storage(write-only) NEVER poisons pass_1
// ============================================================================

test('(b) Within-draw TextureBinding|Storage(write-only) (single-BG and 2-BG) NEVER calls pass_1.setBindGroup with aliased BG before PassAliasResolver runs', () => {
  // Subcase 1: Single bind group containing BOTH TextureBinding and Storage(write-only) on T.
  {
    const gpu = createStrictDawnValidatorGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(10, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createTexture2Packet(11, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_BOTH_READ_WRITE_SINGLE_GROUP),
        createBindGroupLayoutPacket(20, [
          { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
          { binding: 1, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
        ]),
        createPipelineLayoutPacket(30, [20]),
        createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
        createBindGroup2Packet(50, 20, [
          { binding: 0, type: 1, id: 11 },
          { binding: 1, type: 1, id: 11 },
        ])
      )
    );
    const aliasedBg = proc.bindGroups.get(50);

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
        setPipelinePacket(40),
        setBindGroup2Packet(0, 50),
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );

    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors: ${gpu.validationErrors.join('; ')}`);
    // O4 lazy render pass resolves non-cleared tex 11 alias BEFORE beginRenderPass (1 pass, 0 reopens)
    // and NEVER binds the raw aliased BG on any pass.
    assert.ok(gpu.renderPasses.length >= 1, 'PassAliasResolver must execute render pass cleanly');
    assert.equal(
      gpu.renderPasses.some((rp) => rp.setBindGroupCalls.some((c) => c.bg === aliasedBg)),
      false,
      'MUST NEVER call setBindGroup with the raw aliased BG before PassAliasResolver runs'
    );
    assert.ok(gpu.copyTextureCalls.length >= 1, 'PassAliasResolver must snapshot T before pass draw');
    assert.equal(gpu.renderPasses[gpu.renderPasses.length - 1].drawCalls, 1);

    handler.destroy();
    proc.destroy();
  }

  // Subcase 2: 2 bind groups (group 0 = readBg on T, group 1 = writeBg on T) — even when readBg arrives FIRST!
  {
    const gpu = createStrictDawnValidatorGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(10, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createTexture2Packet(11, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_TWO_GROUP_READ_WRITE),
        createBindGroupLayoutPacket(20, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]),
        createBindGroupLayoutPacket(21, [
          { binding: 0, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
        ]),
        createPipelineLayoutPacket(30, [20, 21]),
        createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
        createBindGroup2Packet(50, 20, [{ binding: 0, type: 1, id: 11 }]),
        createBindGroup2Packet(51, 21, [{ binding: 0, type: 1, id: 11 }])
      )
    );

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
        setPipelinePacket(40),
        setBindGroup2Packet(0, 50), // readBg on STORAGE_BINDING texture T -> deferred!
        setBindGroup2Packet(1, 51), // writeBg on T -> deferred!
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );

    assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors: ${gpu.validationErrors.join('; ')}`);
    if (gpu.renderPasses.length >= 2) {
      assert.equal(
        gpu.renderPasses[0].setBindGroupCalls.length,
        0,
        'pass_1 MUST NEVER receive readBg or writeBg before PassAliasResolver resolves 2-group alias'
      );
    }
    assert.ok(gpu.copyTextureCalls.length >= 1);
    assert.equal(gpu.renderPasses[gpu.renderPasses.length - 1].drawCalls, 1);

    handler.destroy();
    proc.destroy();
  }
});

// ============================================================================
// Test (c): Auto-layout render pipeline with aliased texture NEVER poisons pass_1
// ============================================================================

test('(c) Auto-layout render pipeline with aliased texture NEVER poisons pass_1 before pass split (SetBindGroup2 before & after SetPipeline)', () => {
  for (const bindBeforePipeline of [false, true]) {
    const gpu = createStrictDawnValidatorGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    // layoutId: 0 forces layout:'auto' on the render pipeline!
    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(10, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createTexture2Packet(11, {
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_BOTH_READ_WRITE_SINGLE_GROUP),
        createBindGroupLayoutPacket(20, [
          { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
          { binding: 1, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
        ]),
        createRenderPipeline2Packet({
          id: 40,
          vsId: 1,
          fsId: 2,
          layoutId: 0, // layout:'auto'
          targets: [{ format: FMT.RGBA8_UNORM }],
        }),
        createBindGroup2Packet(50, 20, [
          { binding: 0, type: 1, id: 11 },
          { binding: 1, type: 1, id: 11 },
        ])
      )
    );

    const passBody = bindBeforePipeline
      ? concat(setBindGroup2Packet(0, 50), setPipelinePacket(40), drawPacket(3, 1))
      : concat(setPipelinePacket(40), setBindGroup2Packet(0, 50), drawPacket(3, 1));

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1 }] }),
        passBody,
        endRenderPassPacket(),
        presentPacket()
      )
    );

    assert.deepEqual(
      gpu.validationErrors,
      [],
      `bindBeforePipeline=${bindBeforePipeline}: expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`
    );
    assert.ok(gpu.renderPasses.length >= 1, 'auto-layout alias must resolve cleanly');
    if (gpu.renderPasses.length >= 2) {
      assert.equal(
        gpu.renderPasses[0].setBindGroupCalls.length,
        0,
        `bindBeforePipeline=${bindBeforePipeline}: pass_1 MUST NEVER have aliased auto-layout BG bound before pass split`
      );
    }
    assert.ok(gpu.copyTextureCalls.length >= 1, 'PassAliasResolver must snapshot aliased texture for auto-layout render pipeline');
    assert.equal(gpu.renderPasses[gpu.renderPasses.length - 1].drawCalls, 1);

    handler.destroy();
    proc.destroy();
  }
});

// ============================================================================
// Test (d): STORAGE_BINDING -srgb RTV rewrite propagates 'rgba8unorm' to activePassFormats
// ============================================================================

test('(d) BeginRenderPass on STORAGE_BINDING texture whose -srgb view is rewritten to rgba8unorm propagates rgba8unorm to activePassFormats & compiles compatible variant with 0 Attachment state errors', async () => {
  // Part 1: Sync compile path — immediate pass-compatible 'rgba8unorm' variant bound with 0 errors!
  {
    const gpu = createStrictDawnValidatorGpu({ asyncRenderCompile: false });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    // Texture 100: linear rgba8unorm WITH STORAGE_BINDING -> WebGPU forbids rgba8unorm-srgb view,
    // so _textureView rewrites the RTV view format from 'rgba8unorm-srgb' to 'rgba8unorm'!
    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(100, {
          width: 1280,
          height: 720,
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_SIMPLE),
        // Base pipeline 200 targets 'rgba8unorm-srgb' (matching the guest's pre-rewrite RTV request!)
        createRenderPipeline2Packet({
          id: 200,
          vsId: 1,
          fsId: 2,
          layoutId: 0,
          targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
        })
      )
    );
    assert.equal(handler.stats.errors, 0, handler.lastError);
    const srgbBasePipeline = proc.pipelines.get(200);
    assert.equal(srgbBasePipeline.desc.fragment.targets[0].format, 'rgba8unorm-srgb');

    // BeginRenderPass requests viewFormat = RGBA8_UNORM_SRGB on STORAGE_BINDING texture 100!
    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({
          colors: [{ textureId: 100, loadOp: 2, storeOp: 1, viewFormat: FMT.RGBA8_UNORM_SRGB }],
        }),
        setPipelinePacket(200),
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );

    assert.deepEqual(
      gpu.validationErrors,
      [],
      `Expected 0 Attachment state / createView errors, got: ${gpu.validationErrors.join('; ')}`
    );
    assert.equal(gpu.renderPasses.length, 1);
    assert.deepEqual(gpu.renderPasses[0].colorFormats, ['rgba8unorm']);
    assert.equal(gpu.renderPasses[0].drawCalls, 1);
    assert.equal(
      gpu.renderPasses[0].setPipelineCalls.includes(srgbBasePipeline),
      false,
      'MUST NEVER bind incompatible rgba8unorm-srgb base pipeline onto rewritten rgba8unorm pass'
    );
    const boundPipe = gpu.renderPasses[0].setPipelineCalls[0];
    assert.ok(boundPipe, 'compatible rgba8unorm variant must be bound');
    assert.equal(boundPipe.desc.fragment.targets[0].format, 'rgba8unorm');
    assert.equal(proc._passDispatch._passCompatPipelineSwaps >= 1, true);

    // Also verify getEffectiveViewFormat tracks the rewritten view directly.
    const tex100 = proc.textures.get(100);
    const view100 = handler.getOrCreateTextureView(tex100, { format: 'rgba8unorm-srgb' }, handler.textureMeta.get(100), 100);
    assert.equal(getEffectiveViewFormat(view100), 'rgba8unorm');

    handler.destroy();
    proc.destroy();
  }

  // Part 2: Async compile path — while the 'rgba8unorm' variant is pending, draw is skipped and
  // the incompatible 'rgba8unorm-srgb' basePipeline is NEVER bound onto the linear pass!
  {
    const gpu = createStrictDawnValidatorGpu({ asyncRenderCompile: true });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(100, {
          width: 1280,
          height: 720,
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_SIMPLE),
        createRenderPipeline2Packet({
          id: 200,
          vsId: 1,
          fsId: 2,
          layoutId: 0,
          targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
        })
      )
    );
    // Finish compiling the base 'rgba8unorm-srgb' pipeline first.
    while (gpu.pendingAsyncRenderCompiles.length > 0) {
      gpu.pendingAsyncRenderCompiles.shift().resolve();
    }
    await new Promise((r) => setTimeout(r, 10));
    const srgbBasePipeline = proc.pipelines.get(200);
    assert.ok(srgbBasePipeline);

    // Frame 1: variant for 'rgba8unorm' is kicked off async and still pending -> draw skips, 0 errors!
    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({
          colors: [{ textureId: 100, loadOp: 2, storeOp: 1, viewFormat: FMT.RGBA8_UNORM_SRGB }],
        }),
        setPipelinePacket(200),
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );
    assert.deepEqual(gpu.validationErrors, [], `Pending frame errors: ${gpu.validationErrors.join('; ')}`);
    assert.equal(gpu.renderPasses[0].setPipelineCalls.length, 0, 'MUST NOT bind sRGB base pipeline while linear variant compiles');
    assert.equal(gpu.renderPasses[0].drawCalls, 0);

    // Resolve the async 'rgba8unorm' variant compile, then run Frame 2 -> draws cleanly with 0 errors!
    assert.ok(gpu.pendingAsyncRenderCompiles.length >= 1, 'must have queued async rgba8unorm variant compile');
    while (gpu.pendingAsyncRenderCompiles.length > 0) {
      gpu.pendingAsyncRenderCompiles.shift().resolve();
    }
    await new Promise((r) => setTimeout(r, 10));

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({
          colors: [{ textureId: 100, loadOp: 2, storeOp: 1, viewFormat: FMT.RGBA8_UNORM_SRGB }],
        }),
        setPipelinePacket(200),
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );
    assert.deepEqual(gpu.validationErrors, [], `Ready frame errors: ${gpu.validationErrors.join('; ')}`);
    assert.equal(gpu.renderPasses[1].drawCalls, 1);
    assert.equal(gpu.renderPasses[1].setPipelineCalls[0].desc.fragment.targets[0].format, 'rgba8unorm');

    handler.destroy();
    proc.destroy();
  }

  // Part 3: Non-STORAGE_BINDING texture WITH viewFormats=['rgba8unorm-srgb'] keeps 'rgba8unorm-srgb'
  // (0 unnecessary pipeline swaps!).
  {
    const gpu = createStrictDawnValidatorGpu({ asyncRenderCompile: false });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(101, {
          width: 1280,
          height: 720,
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING, // NO STORAGE_BINDING!
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_SIMPLE),
        createRenderPipeline2Packet({
          id: 201,
          vsId: 1,
          fsId: 2,
          layoutId: 0,
          targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
        })
      )
    );
    const srgbBase = proc.pipelines.get(201);

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        beginRenderPassPacket({
          colors: [{ textureId: 101, loadOp: 2, storeOp: 1, viewFormat: FMT.RGBA8_UNORM_SRGB }],
        }),
        setPipelinePacket(201),
        drawPacket(3, 1),
        endRenderPassPacket(),
        presentPacket()
      )
    );

    assert.deepEqual(gpu.validationErrors, []);
    assert.deepEqual(gpu.renderPasses[0].colorFormats, ['rgba8unorm-srgb']);
    assert.equal(gpu.renderPasses[0].setPipelineCalls[0], srgbBase);
    assert.equal(proc._passDispatch._passCompatPipelineSwaps, 0);

    handler.destroy();
    proc.destroy();
  }

  // Part 4: coalesceIntermediatePresent offscreen pass with pre-pass SetPipeline + STORAGE_BINDING -srgb rewrite.
  {
    const gpu = createStrictDawnValidatorGpu({ asyncRenderCompile: false });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      requireNonBlackFrame: false,
    });
    const handler = installRenderStatePackets(proc);

    proc.executeCommandBuffer(
      concat(
        createTexture2Packet(102, {
          width: 1280,
          height: 720,
          formatCode: FMT.RGBA8_UNORM,
          usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING,
        }),
        createShaderPacket(1, 0, VS_CODE),
        createShaderPacket(2, 1, FS_SIMPLE),
        createRenderPipeline2Packet({
          id: 202,
          vsId: 1,
          fsId: 2,
          layoutId: 0,
          targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
        })
      )
    );
    const srgbBase = proc.pipelines.get(202);

    proc.executeCommandBuffer(
      concat(
        beginFramePacket(),
        setPipelinePacket(202), // SetPipeline BEFORE BeginRenderPass in coalesced offscreen pass!
        beginRenderPassPacket({
          colors: [{ textureId: 102, loadOp: 2, storeOp: 1, viewFormat: FMT.RGBA8_UNORM_SRGB }],
        }),
        drawPacket(3, 1),
        endRenderPassPacket()
      )
    );
    proc._passDispatch.coalesceIntermediatePresent(proc);

    assert.deepEqual(
      gpu.validationErrors,
      [],
      `Coalesced sRGB rewrite errors: ${gpu.validationErrors.join('; ')}`
    );
    assert.equal(gpu.renderPasses.length, 1);
    assert.deepEqual(gpu.renderPasses[0].colorFormats, ['rgba8unorm']);
    assert.equal(gpu.renderPasses[0].drawCalls, 1);
    assert.notEqual(gpu.renderPasses[0].setPipelineCalls[0], srgbBase);
    assert.equal(gpu.renderPasses[0].setPipelineCalls[0].desc.fragment.targets[0].format, 'rgba8unorm');

    handler.destroy();
    proc.destroy();
  }
});

// ============================================================================
// Test (e): Classic Web Worker importScripts dual compatibility
// ============================================================================

test('(e) Classic Web Worker importScripts dual compatibility for render_state_packets.js & wgpu_pass_dispatch.js (double-load safe)', () => {
  const workersDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../web/workers');
  const scriptOrder = [
    'wgpu_enum_tables.js',
    'render_pass_packet_codec.js',
    'pipeline_packet_codec.js',
    'bind_group_v2_fastpath.js',
    'bind_group_layout_guards.js',
    'bind_group_packet_codec.js',
    'attachment_proxy_planner.js',
    'wgpu_pass_alias_resolver.js',
    'render_state_packets.js',
    'wgpu_pass_dispatch.js',
  ];

  const sandbox = {
    console,
    Math,
    Date,
    Set,
    Map,
    WeakMap,
    WeakSet,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    TextDecoder,
    TextEncoder,
    performance: { now: () => 0 },
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(rel);
      const full = path.join(workersDir, base);
      if (fs.existsSync(full)) {
        vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
      }
    }
  };
  const ctx = vm.createContext(sandbox);

  // Load twice to verify zero top-level const/let lexical redeclaration collisions!
  for (let pass = 0; pass < 2; pass += 1) {
    for (const name of scriptOrder) {
      const full = path.join(workersDir, name);
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
    }
  }

  assert.equal(typeof sandbox.PlayGta6RenderState, 'object');
  assert.equal(typeof sandbox.PlayGta6RenderState.getEffectiveViewFormat, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch, 'object');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.createInitialPresentState, 'function');

  const ps = sandbox.PlayGta6WgpuPassDispatch.createInitialPresentState();
  assert.equal(ps.deferredRenderBindGroupsMask, 0);
  assert.equal(ps.deferredRenderBindGroupFromV2Mask, 0);
  assert.equal(ps.deferredRenderBindGroupIsRemappedMask, 0);
});
