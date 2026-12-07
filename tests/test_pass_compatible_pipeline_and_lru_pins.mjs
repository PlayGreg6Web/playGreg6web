import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  SHADER_STAGE,
  formatHashHex,
  buildWgslPackBuffer,
  WgslPackCache,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const shaderModuleLruMod = require('../web/workers/shader_module_lru.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

const {
  KEY_OFFSET,
  KEY_SIZE,
  MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS,
  getOrCreatePassCompatibleRenderPipeline,
  invalidatePassCompatibleRenderPipelines,
  clearPassCompatibleRenderPipelines,
} = pipelineCodec;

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
  RGBA32_FLOAT: fmtCode('rgba32float'),
  R32_FLOAT: fmtCode('r32float'),
  RG16_FLOAT: fmtCode('rg16float'),
  RGBA16_UINT: fmtCode('rgba16uint'),
  RG11B10_UFLOAT: fmtCode('rg11b10ufloat'),
  DEPTH32_FLOAT: fmtCode('depth32float'),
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

function packet(opcode, payload) {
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

function createShaderPacket(id, stage, text) {
  const enc = new TextEncoder().encode(text);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  v.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function bindGroupLayoutPacket(id, entries, flags = 0, contentId = 0n) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, flags, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, contentId, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 24 + i * 24;
    v.setUint32(base, e.binding, true);
    v.setUint32(base + 4, e.visibility, true);
    v.setUint8(base + 8, e.type);
    v.setUint8(base + 9, e.subtype || 0);
    v.setUint8(base + 10, e.dimension || 0);
    v.setUint8(base + 11, e.flags || 0);
    v.setUint32(base + 12, e.storageFormat || 0, true);
    v.setBigUint64(base + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function pipelineLayoutPacket(id, bglIds, flags = 0, contentId = 0n) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, flags, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, contentId, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

/**
 * Encode a CreateRenderPipeline2 binary packet matching render_pass_packet_codec.js layout.
 */
function createRenderPipeline2Packet({
  id,
  vsId,
  fsId = 0,
  layoutId = 0,
  targets = [{ format: FMT.RGBA8_UNORM, writeMask: 0xf, blendEnable: false }],
  depthFormat = 0,
  depthWrite = false,
  depthCompare = 2, // 'less'
  stencilFront = null,
  sampleCount = 1,
  alphaToCoverage = false,
  topology = 3, // 'triangle-list'
} = {}) {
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
    const tb = k + 24 + i * 12;
    v.setUint8(tb + 0, t.format);
    v.setUint8(tb + 1, t.blendEnable ? 1 : 0);
    v.setUint8(tb + 2, t.writeMask !== undefined ? t.writeMask : 0xf);
    v.setUint8(tb + 4, t.colorOp !== undefined ? t.colorOp : 0);
    v.setUint8(tb + 5, t.colorSrc !== undefined ? t.colorSrc : 4); // src-alpha
    v.setUint8(tb + 6, t.colorDst !== undefined ? t.colorDst : 5); // one-minus-src-alpha
    v.setUint8(tb + 8, t.alphaOp !== undefined ? t.alphaOp : 0);
    v.setUint8(tb + 9, t.alphaSrc !== undefined ? t.alphaSrc : 1); // one
    v.setUint8(tb + 10, t.alphaDst !== undefined ? t.alphaDst : 0); // zero
  }

  v.setUint8(k + 120, depthFormat);
  v.setUint8(k + 121, depthWrite ? 1 : 0);
  v.setUint8(k + 122, depthCompare);
  if (stencilFront) {
    v.setUint8(k + 124, stencilFront.compare || 8);
    v.setUint8(k + 125, stencilFront.failOp || 0);
    v.setUint8(k + 126, stencilFront.depthFailOp || 0);
    v.setUint8(k + 127, stencilFront.passOp || 0);
  }
  v.setUint8(k + 152, topology);
  v.setUint32(k + 160, sampleCount, true);
  v.setUint32(k + 164, 0xffffffff, true);
  v.setUint8(k + 168, alphaToCoverage ? 1 : 0);
  v.setUint32(k + 172, 0, true); // vbCount
  v.setUint32(k + 176, 0, true); // attrCount
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function createMockWebGpu({
  asyncControlled = false,
  asyncOnlyRender = false,
  rejectRenderAsync = false,
  rejectComputeAsync = false,
  throwRenderSync = false,
  features = [],
} = {}) {
  const calls = {
    createShaderModule: [],
    createRenderPipeline: [],
    createRenderPipelineAsync: [],
    createComputePipeline: [],
    createComputePipelineAsync: [],
  };
  const pendingAsync = [];
  let nextHandle = 1;

  const device = {
    features: new Set(features),
    limits: {
      maxBindGroups: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxSamplersPerShaderStage: 16,
    },
    createShaderModule(desc) {
      const m = {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        label: desc.label || `mod-${nextHandle}`,
        code: desc.code,
        getCompilationInfo: async () => ({ messages: [] }),
      };
      calls.createShaderModule.push({ desc, result: m });
      return m;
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
      return { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      const t = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        format: desc.format,
        createView: (vd) => ({ kind: 'GPUTextureView', textureHandle: t.handle, viewDesc: vd }),
        destroy() {},
      };
      return t;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createComputePipeline(desc) {
      const cp = { kind: 'GPUComputePipeline', handle: nextHandle++, desc, getBindGroupLayout: (i) => ({ index: i }) };
      calls.createComputePipeline.push({ desc, result: cp });
      return cp;
    },
    createComputePipelineAsync(desc) {
      const cp = { kind: 'GPUComputePipeline', handle: nextHandle++, desc, getBindGroupLayout: (i) => ({ index: i }) };
      calls.createComputePipelineAsync.push({ desc, result: cp });
      if (rejectComputeAsync) {
        return Promise.reject(new Error('mock compute pipeline compile failure'));
      }
      if (!asyncControlled) {
        return Promise.resolve(cp);
      }
      return new Promise((resolve, reject) => {
        pendingAsync.push({ kind: 'compute', desc, pipeline: cp, resolve, reject });
      });
    },
    createRenderPipelineAsync(desc) {
      const rp = { kind: 'GPURenderPipeline', handle: nextHandle++, desc, getBindGroupLayout: (i) => ({ index: i }) };
      calls.createRenderPipelineAsync.push({ desc, result: rp });
      if (rejectRenderAsync) {
        return Promise.reject(new Error('mock render pipeline compile failure'));
      }
      if (!asyncControlled) {
        return Promise.resolve(rp);
      }
      return new Promise((resolve, reject) => {
        pendingAsync.push({ kind: 'render', desc, pipeline: rp, resolve, reject });
      });
    },
    createCommandEncoder() {
      return {
        beginRenderPass: () => ({
          setPipeline() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          setBindGroup() {},
          draw() {},
          end() {},
        }),
        beginComputePass: () => ({
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups() {},
          end() {},
        }),
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  if (!asyncOnlyRender) {
    device.createRenderPipeline = function createRenderPipeline(desc) {
      calls.createRenderPipeline.push({ desc });
      if (throwRenderSync) {
        throw new Error('mock sync createRenderPipeline validation error');
      }
      const rp = { kind: 'GPURenderPipeline', handle: nextHandle++, desc, getBindGroupLayout: (i) => ({ index: i }) };
      calls.createRenderPipeline[calls.createRenderPipeline.length - 1].result = rp;
      return rp;
    };
  }

  const ctx = {
    configure() {},
    getCurrentTexture: () => ({
      createView: () => ({ kind: 'SwapchainView' }),
    }),
  };

  return { device, ctx, calls, pendingAsync };
}

const SIMPLE_VS = `@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}\n`;

const MRT6_FS = `struct FsOut {
  @location(0) c0: vec4<f32>,
  @location(1) c1: vec4<f32>,
  @location(2) c2: vec4<f32>,
  @location(3) c3: vec4<f32>,
  @location(4) c4: vec4<f32>,
  @location(5) c5: vec4<f32>,
};
@fragment fn fs_main() -> FsOut {
  return FsOut(vec4<f32>(1.0), vec4<f32>(0.5), vec4<f32>(0.25), vec4<f32>(0.1), vec4<f32>(0.0), vec4<f32>(1.0));
}\n`;

// =============================================================================
// 1. Bug #1: 6-MRT GBuffer rgba8unorm-srgb vs rgba8unorm + O(1) fast path + cache
// =============================================================================

test('#2419/#663 getOrCreatePassCompatibleRenderPipeline: fast-path O(1) match and 6-MRT GBuffer srgb->unorm variant compilation & caching', async () => {
  const gpu = createMockWebGpu();
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 4 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    asyncPipelineCache: asyncCache,
  });
  const handler = installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createShaderPacket(10, 0, SIMPLE_VS),
      createShaderPacket(11, 1, MRT6_FS),
      createRenderPipeline2Packet({
        id: 100,
        vsId: 10,
        fsId: 11,
        layoutId: 0,
        targets: [
          { format: FMT.RGBA8_UNORM_SRGB, writeMask: 0xf, blendEnable: true },
          { format: FMT.RGBA16_FLOAT, writeMask: 0xf, blendEnable: false },
          { format: FMT.RGBA8_UNORM, writeMask: 0x7, blendEnable: false },
          { format: FMT.RG16_FLOAT, writeMask: 0xf, blendEnable: false },
          { format: FMT.RG11B10_UFLOAT, writeMask: 0xf, blendEnable: false },
          { format: FMT.RGBA8_UNORM, writeMask: 0xf, blendEnable: false },
        ],
        depthFormat: FMT.DEPTH32_FLOAT,
        depthWrite: true,
        sampleCount: 1,
      })
    )
  );
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(handler.stats.errors, 0, handler.lastError);
  const basePipeline = processor.pipelines.get(100);
  assert.ok(basePipeline);
  assert.equal(gpu.calls.createRenderPipelineAsync.length, 1);
  assert.equal(gpu.calls.createRenderPipeline.length, 0);

  // Verify lightweight descriptorTemplate on _pipelineMeta retains NO WGSL strings!
  const meta = processor._pipelineMeta.get(100);
  assert.ok(meta);
  assert.deepEqual(meta.colorFormats, [
    'rgba8unorm-srgb',
    'rgba16float',
    'rgba8unorm',
    'rg16float',
    'rg11b10ufloat',
    'rgba8unorm',
  ]);
  assert.equal(meta.depthFormat, 'depth32float');
  assert.equal(meta.sampleCount, 1);
  assert.ok(meta.descriptorTemplate);
  assert.equal('code' in meta.descriptorTemplate, false);
  assert.equal('wgsl' in meta.descriptorTemplate, false);

  // Zero-alloc O(1) fast path when pass formats already match exactly.
  const exactPassFormats = [
    'rgba8unorm-srgb',
    'rgba16float',
    'rgba8unorm',
    'rg16float',
    'rg11b10ufloat',
    'rgba8unorm',
  ];
  const fastHit = getOrCreatePassCompatibleRenderPipeline(handler, 100, exactPassFormats, 'depth32float', 1);
  assert.equal(fastHit, basePipeline);
  assert.equal(gpu.calls.createRenderPipeline.length, 0, 'exact match must compile zero variants');

  // Chrome Iter 10 exact failure: 6-MRT GBuffer RenderPass attaches rgba8unorm on target 0
  // while the compiled RenderPipeline had rgba8unorm-srgb on target 0.
  const gbufferPassFormats = [
    'rgba8unorm',
    'rgba16float',
    'rgba8unorm',
    'rg16float',
    'rg11b10ufloat',
    'rgba8unorm',
  ];
  const variant = getOrCreatePassCompatibleRenderPipeline(handler, 100, gbufferPassFormats, 'depth32float', 1, false, false, { preferSync: true });
  assert.ok(variant, 'mismatch must compile a compatible variant');
  assert.notEqual(variant, basePipeline, 'must never return incompatible base pipeline');
  assert.equal(gpu.calls.createRenderPipeline.length, 1);

  // Verify patched descriptor preserved target 0 blend & target 2 writeMask while patching target 0 format.
  const patchedDesc = gpu.calls.createRenderPipeline[0].desc;
  assert.equal(patchedDesc.fragment.targets.length, 6);
  assert.equal(patchedDesc.fragment.targets[0].format, 'rgba8unorm');
  assert.equal(patchedDesc.fragment.targets[0].writeMask, 0xf);
  assert.ok(patchedDesc.fragment.targets[0].blend, 'target 0 blend state must be preserved');
  assert.equal(patchedDesc.fragment.targets[2].writeMask, 0x7, 'target 2 writeMask must be preserved');
  assert.equal(patchedDesc.depthStencil.format, 'depth32float');
  assert.equal(patchedDesc.depthStencil.depthWriteEnabled, true);
  assert.equal(patchedDesc.multisample.count, 1);

  // Repeat call hits bounded LRU cache with zero recompiles.
  const variantHit = getOrCreatePassCompatibleRenderPipeline(handler, 100, gbufferPassFormats, 'depth32float', 1, false, false, { preferSync: true });
  assert.equal(variantHit, variant);
  assert.equal(gpu.calls.createRenderPipeline.length, 1);

  processor.destroy();
});

// =============================================================================
// 2. Bug #1: Target trim/pad, depth remove/patch/synthesize, MSAA & blend sanitize
// =============================================================================

test('#2419/#663 getOrCreatePassCompatibleRenderPipeline: patches target count, sparse nulls, depth, stencil, blendability, and sampleCount', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableAsyncPipelines: false,
  });
  const handler = installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createShaderPacket(20, 0, SIMPLE_VS),
      createShaderPacket(21, 1, MRT6_FS),
      // Pipeline 200: 2 color targets (blend on target 0), depth24plus-stencil8 with stencil ops, MSAA 4x + alphaToCoverage
      createRenderPipeline2Packet({
        id: 200,
        vsId: 20,
        fsId: 21,
        targets: [
          { format: FMT.RGBA8_UNORM, writeMask: 0xf, blendEnable: true },
          { format: FMT.RGBA16_FLOAT, writeMask: 0xf, blendEnable: false },
        ],
        depthFormat: FMT.DEPTH24_PLUS_STENCIL8,
        depthWrite: true,
        stencilFront: { compare: 3, failOp: 2, depthFailOp: 2, passOp: 2 },
        sampleCount: 4,
        alphaToCoverage: true,
      }),
      // Pipeline 201: 1 color target, NO depthStencil
      createRenderPipeline2Packet({
        id: 201,
        vsId: 20,
        fsId: 21,
        targets: [{ format: FMT.BGRA8_UNORM, writeMask: 0xf, blendEnable: false }],
        depthFormat: 0,
        sampleCount: 1,
      })
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Case A: Pass has MORE targets (4) with sparse null, NO depth, sampleCount=1, non-blendable target 0 (rgba32float)
  const vA = getOrCreatePassCompatibleRenderPipeline(
    handler,
    200,
    ['rgba32float', null, 'rgba8unorm', 'rgba16float'],
    null,
    1
  );
  assert.ok(vA);
  const descA = vA.desc;
  assert.equal(descA.fragment.targets.length, 4);
  assert.equal(descA.fragment.targets[0].format, 'rgba32float');
  assert.equal(descA.fragment.targets[0].blend, undefined, 'non-blendable rgba32float must strip blend');
  assert.equal(descA.fragment.targets[1], null, 'sparse null attachment must remain null');
  assert.deepEqual(descA.fragment.targets[2], { format: 'rgba8unorm', writeMask: 0 });
  assert.deepEqual(descA.fragment.targets[3], { format: 'rgba16float', writeMask: 0 });
  assert.equal(descA.depthStencil, undefined, 'pass without depth must remove depthStencil');
  assert.equal(descA.multisample.count, 1);
  assert.equal(descA.multisample.alphaToCoverageEnabled, false, 'sampleCount=1 must disable alphaToCoverage');

  // Case B: Pass trims targets (2 -> 1) and changes depth24plus-stencil8 -> depth32float (depth-only -> stencil reset)
  const vB = getOrCreatePassCompatibleRenderPipeline(handler, 200, ['rgba8unorm'], 'depth32float', 1);
  assert.ok(vB);
  const descB = vB.desc;
  assert.equal(descB.fragment.targets.length, 1);
  assert.equal(descB.depthStencil.format, 'depth32float');
  assert.equal(descB.depthStencil.stencilFront.compare, 'always');
  assert.equal(descB.depthStencil.stencilFront.passOp, 'keep');

  // Case C: Pipeline 201 had NO depthStencil, bound in pass WITH depth32float -> synthesizes pass-through depthStencil
  const vC = getOrCreatePassCompatibleRenderPipeline(handler, 201, ['bgra8unorm'], 'depth32float', 1);
  assert.ok(vC);
  assert.equal(vC.desc.depthStencil.format, 'depth32float');
  assert.equal(vC.desc.depthStencil.depthWriteEnabled, false);
  assert.equal(vC.desc.depthStencil.depthCompare, 'always');

  // Case D: Depth-only render pass (0 color targets, depth32float) -> tries targets:[] then drops fragment if Dawn rejects color outputs
  const origCreate = gpu.device.createRenderPipeline;
  gpu.device.createRenderPipeline = (desc) => {
    if (desc.fragment && Array.isArray(desc.fragment.targets) && desc.fragment.targets.length === 0) {
      throw new Error('fragment outputs written with 0 color targets');
    }
    return origCreate(desc);
  };
  const vD = getOrCreatePassCompatibleRenderPipeline(handler, 201, [], 'depth32float', 1);
  gpu.device.createRenderPipeline = origCreate;
  assert.ok(vD, 'depth-only pass must succeed via vertex-only fallback when fragment has color outputs');
  assert.equal(vD.desc.fragment, undefined);
  assert.equal(vD.desc.depthStencil.format, 'depth32float');

  processor.destroy();
});

// =============================================================================
// 3. Bug #1: Never returns incompatible pipeline on error / missing template / async-only
// =============================================================================

test('#2419/#663 getOrCreatePassCompatibleRenderPipeline: never returns incompatible basePipeline on compile throw, missing template, or async-only device', async () => {
  // 3a. Sync compile throws -> returns null and caches failure (no per-draw compile storm).
  const gpuThrow = createMockWebGpu();
  const procThrow = new WgpuCommandProcessor(gpuThrow.device, gpuThrow.ctx, {
    format: 'rgba8unorm',
    enableAsyncPipelines: false,
  });
  const handlerThrow = installRenderStatePackets(procThrow);
  procThrow.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, SIMPLE_VS),
      createShaderPacket(2, 1, MRT6_FS),
      createRenderPipeline2Packet({
        id: 10,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
      })
    )
  );
  let variantAttempts = 0;
  gpuThrow.device.createRenderPipeline = () => {
    variantAttempts += 1;
    throw new Error('simulated Dawn format rejection');
  };
  const r1 = getOrCreatePassCompatibleRenderPipeline(handlerThrow, 10, ['rgba8unorm'], null, 1);
  const r2 = getOrCreatePassCompatibleRenderPipeline(handlerThrow, 10, ['rgba8unorm'], null, 1);
  assert.equal(r1, null, 'must never return incompatible pipeline on compile throw');
  assert.equal(r2, null, 'cached failure must still return null');
  assert.equal(variantAttempts, 1, 'failed variant must not compile-storm on repeated draws');

  // 3b. Missing descriptorTemplate -> returns null on mismatch (never incompatible base).
  procThrow._pipelineMeta.get(10).descriptorTemplate = null;
  const r3 = getOrCreatePassCompatibleRenderPipeline(handlerThrow, 10, ['bgra8unorm'], null, 1);
  assert.equal(r3, null);
  procThrow.destroy();

  // 3c. Async-only device -> returns null while pending, then returns compatible variant once resolved.
  const gpuAsyncOnly = createMockWebGpu({ asyncOnlyRender: true, asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpuAsyncOnly.device, maxConcurrentCompiles: 4 });
  const procAsync = new WgpuCommandProcessor(gpuAsyncOnly.device, gpuAsyncOnly.ctx, {
    format: 'rgba8unorm',
    asyncPipelineCache: asyncCache,
  });
  const handlerAsync = installRenderStatePackets(procAsync);
  procAsync.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, SIMPLE_VS),
      createShaderPacket(2, 1, MRT6_FS),
      createRenderPipeline2Packet({
        id: 50,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
      })
    )
  );
  assert.equal(gpuAsyncOnly.pendingAsync.length, 1);
  gpuAsyncOnly.pendingAsync[0].resolve(gpuAsyncOnly.pendingAsync[0].pipeline);
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  const pendingResult = getOrCreatePassCompatibleRenderPipeline(handlerAsync, 50, ['rgba8unorm'], null, 1);
  assert.equal(pendingResult, null, 'async-only variant must return null while compiling');
  assert.equal(gpuAsyncOnly.pendingAsync.length, 2);
  gpuAsyncOnly.pendingAsync[1].resolve(gpuAsyncOnly.pendingAsync[1].pipeline);
  await new Promise((r) => setTimeout(r, 0));

  const readyResult = getOrCreatePassCompatibleRenderPipeline(handlerAsync, 50, ['rgba8unorm'], null, 1);
  assert.equal(readyResult, gpuAsyncOnly.pendingAsync[1].pipeline);
  procAsync.destroy();
});

// =============================================================================
// 4. Bug #1: Bounded 256-entry LRU, destroy/reinstall invalidation, device loss & pack shader non-pinning
// =============================================================================

test('#2419/#663 getOrCreatePassCompatibleRenderPipeline: enforces 256-entry LRU cap, invalidates on destroy/reinstall & device swap, and does not pin pack GPUShaderModules', async () => {
  const packEntries = [
    { hash: 0x0001000000000001n, stage: SHADER_STAGE.VERTEX, wgsl: SIMPLE_VS },
    { hash: 0x0001000000000002n, stage: SHADER_STAGE.FRAGMENT, wgsl: MRT6_FS },
  ];
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'compat-lru.wgsl.pack');

  const gpu = createMockWebGpu();
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 4 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, formatHashHex(packEntries[0].hash)),
      createShaderPacket(2, 1, formatHashHex(packEntries[1].hash)),
      createRenderPipeline2Packet({
        id: 77,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA8_UNORM_SRGB }],
      })
    )
  );
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Pack shaders managed by ShaderModuleLru must NOT be strongly retained on descriptorTemplate!
  const tpl = processor._pipelineMeta.get(77).descriptorTemplate;
  assert.equal(tpl.vertex.module, null, 'LRU-managed pack VS must not be strongly pinned on descriptorTemplate');
  assert.equal(tpl.fragment.module, null, 'LRU-managed pack FS must not be strongly pinned on descriptorTemplate');

  // Evict both pack shaders completely, then trigger a pass-compatible variant compile ->
  // transparently re-materializes from pack and re-evicts cold modules cleanly!
  processor._evictColdShaderModules(0);
  assert.equal(processor.getShaderModuleLruStats().liveCount, 0);
  const rematVariant = getOrCreatePassCompatibleRenderPipeline(handler, 77, ['rgba8unorm'], null, 1, false, false, { preferSync: true });
  assert.ok(rematVariant, 'variant must re-materialize evicted pack shaders transparently');
  assert.ok(processor.getShaderModuleLruStats().liveCount <= 2);

  // Fill > 256 distinct variants -> verify LRU size never exceeds MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS (256).
  assert.equal(MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS, 256);
  const formatsPool = [
    'rgba8unorm',
    'bgra8unorm',
    'rgba16float',
    'rgba32float',
    'r32float',
    'rg16float',
    'rg11b10ufloat',
    'rgba16uint',
  ];
  let created = 0;
  for (let a = 0; a < formatsPool.length && created < 276; a += 1) {
    for (let b = 0; b < formatsPool.length && created < 276; b += 1) {
      for (let d = 0; d < 5 && created < 276; d += 1) {
        const depthFmt = d === 0 ? null : d === 1 ? 'depth32float' : d === 2 ? 'depth24plus' : d === 3 ? 'depth24plus-stencil8' : 'depth16unorm';
        const v = getOrCreatePassCompatibleRenderPipeline(
          handler,
          77,
          [formatsPool[a], formatsPool[b]],
          depthFmt,
          1,
          false,
          false,
          { preferSync: true }
        );
        assert.ok(v);
        created += 1;
      }
    }
  }
  assert.equal(created, 276);
  assert.equal(
    processor._passCompatibleRenderPipelines.entries.size,
    MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS,
    'variant cache must be strictly bounded to 256 entries'
  );

  // Invalidate pipeline 77 clears all its variants cleanly.
  const removed = invalidatePassCompatibleRenderPipelines(handler, 77);
  assert.equal(removed, MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS);
  assert.equal(processor._passCompatibleRenderPipelines.entries.size, 0);

  // Re-populate one variant, then simulate device replacement (onDeviceLost) -> auto-clears stale variants!
  const vBeforeLoss = getOrCreatePassCompatibleRenderPipeline(handler, 77, ['rgba8unorm'], null, 1, false, false, { preferSync: true });
  assert.ok(vBeforeLoss);
  assert.equal(processor._passCompatibleRenderPipelines.entries.size, 1);

  const gpu2 = createMockWebGpu();
  handler.device = gpu2.device;
  processor.device = gpu2.device;
  const vAfterLoss = getOrCreatePassCompatibleRenderPipeline(handler, 77, ['rgba8unorm'], null, 1, false, false, { preferSync: true });
  assert.ok(vAfterLoss);
  assert.notEqual(vAfterLoss, vBeforeLoss, 'device swap must clear stale variants and recompile on new device');

  clearPassCompatibleRenderPipelines(handler);
  assert.equal(processor._passCompatibleRenderPipelines.entries.size, 0);

  processor.destroy();
});

// =============================================================================
// 5. Bug #2: 356-pipeline burst NEVER pins queued shaders — live <= 32, wgsl <= 8 MB, pinned <= 2*maxConcurrent
// =============================================================================

test('#2419/#663 ShaderModuleLru + AsyncPipelineCache: 120-pipeline lazy-pack burst pins ONLY actively compiling shaders (<= 8), keeps live <= 32 and wgsl <= 8 MB', async () => {
  const PIPELINE_COUNT = 120;
  const MAX_CONCURRENT = 4;
  const MAX_LIVE = 32;
  const MAX_WGSL_BYTES = 8 * 1024 * 1024;

  // Build 120 realistic ~100 KiB pack compute shaders (12 MiB total > 8 MiB cap).
  const packEntries = [];
  const pad = `// ${'X'.repeat(100 * 1024)}\n`;
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    packEntries.push({
      hash: 0x00aa000000000000n + BigInt(i + 1),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `${pad}@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { b[0] = ${i}u; }\n`,
    });
  }
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'burst-lazy.wgsl.pack');

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: MAX_CONCURRENT });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    lazyShaderCompile: 'pack',
    maxLivePackShaderModules: MAX_LIVE,
    maxResidentWgslBytes: MAX_WGSL_BYTES,
  });
  const handler = installRenderStatePackets(processor);

  const pkts = [
    bindGroupLayoutPacket(1, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
    pipelineLayoutPacket(2, [1]),
  ];
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    pkts.push(createShaderPacket(1000 + i, 2, formatHashHex(packEntries[i].hash)));
    pkts.push(createComputePipeline2Packet(2000 + i, 1000 + i, 2));
  }
  processor.executeCommandBuffer(concat(...pkts));
  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Immediately after submitting 120 pipelines in one burst:
  // ONLY the 4 actively compiling pipelines are pinned (NOT 120!!), and liveCount is 4 (NOT 120!!).
  const burstStats = processor.getShaderModuleLruStats();
  assert.equal(burstStats.pinnedCount, MAX_CONCURRENT, 'only actively compiling pipelines may pin shaders');
  assert.equal(burstStats.liveCount, MAX_CONCURRENT, 'queued lazy pack shaders must not be compiled up front');
  assert.equal(gpu.calls.createShaderModule.length, MAX_CONCURRENT);
  assert.equal(gpu.pendingAsync.length, MAX_CONCURRENT);

  // Drain all 120 pipelines step by step, verifying invariants at EVERY SINGLE step!
  let resolvedIdx = 0;
  let peakObservedPins = burstStats.pinnedCount;
  let peakObservedLive = burstStats.liveCount;
  let peakObservedBytes = burstStats.residentWgslBytes;
  while (resolvedIdx < gpu.pendingAsync.length) {
    const batchEnd = gpu.pendingAsync.length;
    for (let i = resolvedIdx; i < batchEnd; i += 1) {
      gpu.pendingAsync[i].resolve(gpu.pendingAsync[i].pipeline);
    }
    resolvedIdx = batchEnd;
    await new Promise((r) => setTimeout(r, 0));
    const st = processor.getShaderModuleLruStats();
    if (st.pinnedCount > peakObservedPins) peakObservedPins = st.pinnedCount;
    if (st.liveCount > peakObservedLive) peakObservedLive = st.liveCount;
    if (st.residentWgslBytes > peakObservedBytes) peakObservedBytes = st.residentWgslBytes;
    assert.ok(st.pinnedCount <= MAX_CONCURRENT, `pinnedCount ${st.pinnedCount} exceeded ${MAX_CONCURRENT}`);
    assert.ok(st.liveCount <= MAX_LIVE, `liveCount ${st.liveCount} exceeded ${MAX_LIVE}`);
    assert.ok(st.residentWgslBytes <= MAX_WGSL_BYTES, `wgslBytes ${st.residentWgslBytes} exceeded 8 MB`);
  }

  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  const finalStats = processor.getShaderModuleLruStats();
  assert.equal(finalStats.pinnedCount, 0, 'zero pins may remain once all pipelines settle');
  assert.ok(finalStats.liveCount <= MAX_LIVE);
  assert.ok(finalStats.residentWgslBytes <= MAX_WGSL_BYTES);
  assert.equal(processor.computePipelines.size, PIPELINE_COUNT);
  assert.equal(gpu.calls.createShaderModule.length, PIPELINE_COUNT, 'each shader compiled exactly once');
  assert.ok(peakObservedPins <= MAX_CONCURRENT);
  assert.ok(peakObservedLive <= MAX_LIVE);
  assert.ok(peakObservedBytes <= MAX_WGSL_BYTES);

  processor.destroy();
});

test('#2419/#663 ShaderModuleLru + AsyncPipelineCache: eagerly-compiled 60-shader burst detaches queued descriptors & stays <= 32 live / <= 4 MB WGSL / <= 4 pinned', async () => {
  const PIPELINE_COUNT = 60;
  const MAX_CONCURRENT = 4;
  const MAX_LIVE = 16;
  const MAX_WGSL_BYTES = 2 * 1024 * 1024; // 2 MiB cap vs ~9 MiB total WGSL

  const packEntries = [];
  const pad = `// ${'Y'.repeat(160 * 1024)}\n`;
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    packEntries.push({
      hash: 0x00bb000000000000n + BigInt(i + 1),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `${pad}@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { b[0] = ${i}u; }\n`,
    });
  }
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'burst-eager.wgsl.pack');

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: MAX_CONCURRENT });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    lazyShaderCompile: false,
    maxLivePackShaderModules: MAX_LIVE,
    maxResidentWgslBytes: MAX_WGSL_BYTES,
  });
  const handler = installRenderStatePackets(processor);

  const pkts = [
    bindGroupLayoutPacket(1, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
    pipelineLayoutPacket(2, [1]),
  ];
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    pkts.push(createShaderPacket(3000 + i, 2, formatHashHex(packEntries[i].hash)));
    pkts.push(createComputePipeline2Packet(4000 + i, 3000 + i, 2));
  }
  processor.executeCommandBuffer(concat(...pkts));
  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Even when shaders were compiled eagerly BEFORE queueing 60 pipelines:
  // queued descriptors detached pack GPUShaderModule refs, did NOT pin queued shaders,
  // and immediately evicted cold modules down to <= MAX_LIVE and <= MAX_WGSL_BYTES!
  const midStats = processor.getShaderModuleLruStats();
  assert.equal(midStats.pinnedCount, MAX_CONCURRENT, 'only the 4 active in-flight compiles are pinned');
  assert.ok(midStats.liveCount <= MAX_LIVE, `liveCount ${midStats.liveCount} must be <= ${MAX_LIVE}`);
  assert.ok(
    midStats.residentWgslBytes <= MAX_WGSL_BYTES,
    `residentWgslBytes ${midStats.residentWgslBytes} must be <= ${MAX_WGSL_BYTES}`
  );
  // Queued jobs in asyncCache._queue must NOT retain strong pack GPUShaderModule references!
  for (const qJob of asyncCache._queue) {
    assert.equal(qJob.descriptor.compute.module, null, 'queued job must not pin GPUShaderModule in V8 heap');
  }

  // Drain all 60 pipelines -> evicted shaders transparently re-materialize on start, compile, and unpin!
  let resolvedIdx = 0;
  while (resolvedIdx < gpu.pendingAsync.length) {
    const batchEnd = gpu.pendingAsync.length;
    for (let i = resolvedIdx; i < batchEnd; i += 1) {
      gpu.pendingAsync[i].resolve(gpu.pendingAsync[i].pipeline);
    }
    resolvedIdx = batchEnd;
    await new Promise((r) => setTimeout(r, 0));
    const st = processor.getShaderModuleLruStats();
    assert.ok(st.pinnedCount <= MAX_CONCURRENT);
    assert.ok(st.liveCount <= MAX_LIVE);
    assert.ok(st.residentWgslBytes <= MAX_WGSL_BYTES);
  }
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  const finalStats = processor.getShaderModuleLruStats();
  assert.equal(finalStats.pinnedCount, 0);
  assert.ok(finalStats.liveCount <= MAX_LIVE);
  assert.ok(finalStats.residentWgslBytes <= MAX_WGSL_BYTES);
  assert.ok(finalStats.rematerializations > 0, 'evicted queued shaders must transparently re-materialize');
  assert.equal(processor.computePipelines.size, PIPELINE_COUNT);

  processor.destroy();
});

test('#2419/#663 ShaderModuleLru + AsyncPipelineCache: 60-render-pipeline VS+FS lazy-pack burst pins <= 2*maxConcurrent (8), keeps live <= 32 and wgsl <= 8 MB', async () => {
  const PIPELINE_COUNT = 60;
  const MAX_CONCURRENT = 4;
  const MAX_LIVE = 32;
  const MAX_WGSL_BYTES = 8 * 1024 * 1024;

  const packEntries = [];
  const pad = `// ${'V'.repeat(40 * 1024)}\n`;
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    packEntries.push({
      hash: 0x00dd000000000000n + BigInt(i * 2 + 1),
      stage: SHADER_STAGE.VERTEX,
      wgsl: `${pad}@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(idx + ${i}u), 0.0, 0.0, 1.0); }\n`,
    });
    packEntries.push({
      hash: 0x00dd000000000000n + BigInt(i * 2 + 2),
      stage: SHADER_STAGE.FRAGMENT,
      wgsl: `${pad}@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(${(i % 10) / 10}, 0.0, 0.0, 1.0); }\n`,
    });
  }
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'burst-render.wgsl.pack');

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: MAX_CONCURRENT });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    lazyShaderCompile: 'pack',
    maxLivePackShaderModules: MAX_LIVE,
    maxResidentWgslBytes: MAX_WGSL_BYTES,
  });
  const handler = installRenderStatePackets(processor);

  const pkts = [];
  for (let i = 0; i < PIPELINE_COUNT; i += 1) {
    const vsId = 5000 + i * 2;
    const fsId = 5001 + i * 2;
    pkts.push(createShaderPacket(vsId, 0, formatHashHex(packEntries[i * 2].hash)));
    pkts.push(createShaderPacket(fsId, 1, formatHashHex(packEntries[i * 2 + 1].hash)));
    pkts.push(
      createRenderPipeline2Packet({
        id: 6000 + i,
        vsId,
        fsId,
        targets: [{ format: FMT.RGBA8_UNORM }],
      })
    );
  }
  processor.executeCommandBuffer(concat(...pkts));
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const burstStats = processor.getShaderModuleLruStats();
  assert.equal(burstStats.pinnedCount, MAX_CONCURRENT * 2, '4 active VS+FS render compiles pin exactly 8 shaders');
  assert.equal(burstStats.liveCount, MAX_CONCURRENT * 2, 'queued render pipelines do not eagerly materialize shaders');

  let resolvedIdx = 0;
  while (resolvedIdx < gpu.pendingAsync.length) {
    const batchEnd = gpu.pendingAsync.length;
    for (let i = resolvedIdx; i < batchEnd; i += 1) {
      gpu.pendingAsync[i].resolve(gpu.pendingAsync[i].pipeline);
    }
    resolvedIdx = batchEnd;
    await new Promise((r) => setTimeout(r, 0));
    const st = processor.getShaderModuleLruStats();
    assert.ok(st.pinnedCount <= MAX_CONCURRENT * 2);
    assert.ok(st.liveCount <= MAX_LIVE);
    assert.ok(st.residentWgslBytes <= MAX_WGSL_BYTES);
  }
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  const finalStats = processor.getShaderModuleLruStats();
  assert.equal(finalStats.pinnedCount, 0);
  assert.ok(finalStats.liveCount <= MAX_LIVE);
  assert.ok(finalStats.residentWgslBytes <= MAX_WGSL_BYTES);
  assert.equal(processor.pipelines.size, PIPELINE_COUNT);
  assert.equal(gpu.calls.createShaderModule.length, PIPELINE_COUNT * 2);

  processor.destroy();
});

// =============================================================================
// 6. Bug #2: Unpin in finally across reject, destroy (queued & in-flight), onDeviceLost & inline non-pinning
// =============================================================================

test('#2419/#663 ShaderModuleLru pin lifecycle: guaranteed unpin on reject, destroy (queued/in-flight), onDeviceLost, and never phantom-pins inline shaders', async () => {
  const packEntries = [];
  for (let i = 0; i < 6; i += 1) {
    packEntries.push({
      hash: 0x00cc000000000000n + BigInt(i + 1),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { b[0] = ${i}u; }\n`,
    });
  }
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'pin-edge.wgsl.pack');

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 2 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Inline shader (id 900) must NEVER add a phantom pin (pinnedCount <= liveCount always!).
  const inlineCs = `@compute @workgroup_size(1) fn cs_main() {}\n`;
  processor.executeCommandBuffer(
    concat(
      bindGroupLayoutPacket(1, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
      pipelineLayoutPacket(2, [1]),
      createShaderPacket(900, 2, inlineCs),
      createComputePipeline2Packet(901, 900, 0)
    )
  );
  assert.equal(processor.getShaderModuleLruStats().liveCount, 0);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0, 'inline shader must never phantom-pin LRU');
  gpu.pendingAsync[0].resolve(gpu.pendingAsync[0].pipeline);
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  // Submit 4 pack pipelines with maxConcurrent=2:
  // - 500 & 501 start in-flight (pinned = 2)
  // - 502 & 503 sit queued (NOT pinned!)
  processor.executeCommandBuffer(
    concat(
      createShaderPacket(10, 2, formatHashHex(packEntries[0].hash)),
      createComputePipeline2Packet(500, 10, 2),
      createShaderPacket(11, 2, formatHashHex(packEntries[1].hash)),
      createComputePipeline2Packet(501, 11, 2),
      createShaderPacket(12, 2, formatHashHex(packEntries[2].hash)),
      createComputePipeline2Packet(502, 12, 2),
      createShaderPacket(13, 2, formatHashHex(packEntries[3].hash)),
      createComputePipeline2Packet(503, 13, 2)
    )
  );
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 2);

  // Destroy queued pipeline 502 before it starts -> must NOT underflow pins of 500/501!
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [502]));
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 2);

  // Reject in-flight pipeline 500 (both primary AND fallback layout:'auto') -> must unpin shader 10 in finally!
  gpu.pendingAsync[1].reject(new Error('primary reject'));
  await new Promise((r) => setTimeout(r, 0));
  // Fallback retry kicked off inside slot -> reject fallback too!
  gpu.pendingAsync[gpu.pendingAsync.length - 1].reject(new Error('fallback reject'));
  await new Promise((r) => setTimeout(r, 0));

  // Pipeline 500 failed & unpinned shader 10; queued pipeline 503 started & pinned shader 13!
  assert.equal(processor._shaderModuleLru.isPinned(10), false, 'rejected pipeline must unpin shader 10');
  assert.equal(processor._shaderModuleLru.isPinned(11), true, 'still-active 501 keeps shader 11 pinned');
  assert.equal(processor._shaderModuleLru.isPinned(13), true, 'newly-started 503 pins shader 13');
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 2);

  // Destroy in-flight pipeline 501 -> immediately unpins shader 11; settling old promise must NOT underflow!
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [501]));
  assert.equal(processor._shaderModuleLru.isPinned(11), false);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 1);
  gpu.pendingAsync[2].resolve(gpu.pendingAsync[2].pipeline);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(processor._shaderModuleLru.isPinned(13), true);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 1);

  // Simulate device loss while pipeline 503 is still in-flight -> clears all pins & drops job descriptors cleanly!
  handler.onDeviceLost(null);
  asyncCache.onDeviceLost(null);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  processor.destroy();
});

// =============================================================================
// 7. Classic Web Worker VM (importScripts) + Node CJS dual compatibility
// =============================================================================

test('#2419/#663 Dual compatibility: classic Web Worker VM exposes new pass-compatible pipeline & lifecycle APIs cleanly', () => {
  const ctx = vm.createContext({
    globalThis: null,
    self: null,
    console,
    Map,
    Set,
    WeakMap,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    Float64Array,
    DataView,
    ArrayBuffer,
    TextDecoder,
    TextEncoder,
    BigInt,
    Promise,
    performance: { now: () => 0 },
  });
  ctx.globalThis = ctx;
  ctx.self = ctx;

  const files = [
    'wgpu_enum_tables.js',
    'render_pass_packet_codec.js',
    'pipeline_wgsl_compat.js',
    'shader_module_lru.js',
    'async_pipeline_cache.js',
    'pipeline_packet_codec.js',
  ];
  for (const f of files) {
    vm.runInContext(readFileSync(path.join(WORKERS_DIR, f), 'utf8'), ctx, { filename: f });
  }

  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.getOrCreatePassCompatibleRenderPipeline, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.invalidatePassCompatibleRenderPipelines, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.clearPassCompatibleRenderPipelines, 'function');
  assert.equal(ctx.PlayGta6PipelinePacketCodec.MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS, 256);
  assert.equal(ctx.PlayGta6AsyncPipelineCache.AsyncPipelineCache.prototype._supportsCompileLifecycleHooks, true);
  assert.equal(typeof ctx.PlayGta6ShaderModuleLru.pinProcessorShaderIds, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.buildRenderPipelineDedupeKey, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.buildDeferredRenderPipelineDedupeKey, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.buildComputePipelineDedupeKey, 'function');
});

// =============================================================================
// 8. Chrome Iter 18 (#2419/#663): Structural dedupeKey eliminates 58x duplicate depth-only compiles
//    across eager + deferred + post-completion phases, propagates fallback retried flag, and is zero-alloc
// =============================================================================

test('#2419/#663 Chrome Iter 18 dedupe: 58 duplicate depth-only pack render pipelines (32x + 18x + 8x) compile ONLY 3 times and install every guest ID', async () => {
  const HASH_A = 0xaa24f48bea396751n;
  const HASH_B = 0x9e9ed8a186a9c572n;
  const HASH_C = 0xdfa62d57cf177929n;
  const makeDepthVs = (tag) =>
    `@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i + ${tag}u), 0.0, 0.0, 1.0); }\n`;

  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(
    buildWgslPackBuffer([
      { hash: HASH_A, stage: SHADER_STAGE.VERTEX, wgsl: makeDepthVs(1) },
      { hash: HASH_B, stage: SHADER_STAGE.VERTEX, wgsl: makeDepthVs(2) },
      { hash: HASH_C, stage: SHADER_STAGE.VERTEX, wgsl: makeDepthVs(3) },
    ]),
    'iter18-depth-only.wgsl.pack'
  );

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 2 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    lazyShaderCompile: 'pack',
    maxLivePackShaderModules: 32,
  });
  const handler = installRenderStatePackets(processor);

  // Register shader IDs (including TWO distinct guest shader IDs pointing to HASH_A to verify hash-level dedupe!).
  const pkts = [
    createShaderPacket(101, 0, formatHashHex(HASH_A)),
    createShaderPacket(102, 0, formatHashHex(HASH_A)),
    createShaderPacket(103, 0, formatHashHex(HASH_B)),
    createShaderPacket(104, 0, formatHashHex(HASH_C)),
  ];

  // Submit 32x HASH_A (alternating shader IDs 101 and 102), 18x HASH_B, 8x HASH_C = 58 depth-only pipelines.
  const idsA = [];
  const idsB = [];
  const idsC = [];
  let nextPipeId = 1000;
  for (let i = 0; i < 32; i += 1) {
    const pid = nextPipeId++;
    idsA.push(pid);
    pkts.push(
      createRenderPipeline2Packet({
        id: pid,
        vsId: i % 2 === 0 ? 101 : 102,
        fsId: 0,
        layoutId: 0,
        targets: [],
        depthFormat: FMT.DEPTH32_FLOAT,
        depthWrite: true,
        depthCompare: 2, // less
      })
    );
  }
  for (let i = 0; i < 18; i += 1) {
    const pid = nextPipeId++;
    idsB.push(pid);
    pkts.push(
      createRenderPipeline2Packet({
        id: pid,
        vsId: 103,
        fsId: 0,
        layoutId: 0,
        targets: [],
        depthFormat: FMT.DEPTH32_FLOAT,
        depthWrite: true,
        depthCompare: 2,
      })
    );
  }
  for (let i = 0; i < 8; i += 1) {
    const pid = nextPipeId++;
    idsC.push(pid);
    pkts.push(
      createRenderPipeline2Packet({
        id: pid,
        vsId: 104,
        fsId: 0,
        layoutId: 0,
        targets: [],
        depthFormat: FMT.DEPTH32_FLOAT,
        depthWrite: true,
        depthCompare: 2,
      })
    );
  }
  // Plus 1 structurally DIFFERENT depth-only pipeline (different depthCompare = 6 'greater-equal') -> must NOT collide!
  const distinctId = nextPipeId++;
  pkts.push(
    createRenderPipeline2Packet({
      id: distinctId,
      vsId: 101,
      fsId: 0,
      layoutId: 0,
      targets: [],
      depthFormat: FMT.DEPTH32_FLOAT,
      depthWrite: true,
      depthCompare: 6,
    })
  );

  // Spy on JSON.stringify and Object.keys during packet execution to enforce zero-alloc structural dedupeKey!
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  let stringifyCalls = 0;
  let keysCalls = 0;
  JSON.stringify = (...args) => {
    stringifyCalls += 1;
    return origStringify(...args);
  };
  Object.keys = (...args) => {
    keysCalls += 1;
    return origKeys(...args);
  };
  try {
    processor.executeCommandBuffer(concat(...pkts));
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
  }
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(stringifyCalls, 0, 'structural dedupeKey construction must not call JSON.stringify');
  assert.equal(keysCalls, 0, 'structural dedupeKey construction must not call Object.keys');

  // Drain all async compiles cleanly (cap=2: 2 in flight + 2 queued = 4 total compiles instead of 59!).
  let idx = 0;
  while (idx < gpu.pendingAsync.length) {
    const end = gpu.pendingAsync.length;
    for (let i = idx; i < end; i += 1) {
      gpu.pendingAsync[i].resolve(gpu.pendingAsync[i].pipeline);
    }
    idx = end;
    await new Promise((r) => setTimeout(r, 0));
  }
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(
    gpu.calls.createRenderPipelineAsync.length,
    4,
    '58 duplicate depth-only pipelines + 1 distinct variant must compile ONLY 4 times total'
  );
  assert.equal(processor.pipelines.size, 59, 'every single guest pipelineId must be installed');

  // Verify shared GPURenderPipeline object identity per group and distinctness across groups.
  const pipeA = processor.pipelines.get(idsA[0]);
  const pipeB = processor.pipelines.get(idsB[0]);
  const pipeC = processor.pipelines.get(idsC[0]);
  const pipeDistinct = processor.pipelines.get(distinctId);
  assert.ok(pipeA && pipeB && pipeC && pipeDistinct);
  assert.notStrictEqual(pipeA, pipeB);
  assert.notStrictEqual(pipeB, pipeC);
  assert.notStrictEqual(pipeA, pipeDistinct, 'different depthCompare must never collide');

  for (const pid of idsA) {
    assert.strictEqual(processor.pipelines.get(pid), pipeA);
    assert.ok(processor._pipelineMeta.has(pid));
  }
  for (const pid of idsB) {
    assert.strictEqual(processor.pipelines.get(pid), pipeB);
    assert.ok(processor._pipelineMeta.has(pid));
  }
  for (const pid of idsC) {
    assert.strictEqual(processor.pipelines.get(pid), pipeC);
    assert.ok(processor._pipelineMeta.has(pid));
  }

  // Post-completion duplicate arrives later -> reuses pipeA synchronously with ZERO extra compiles!
  const lateId = nextPipeId++;
  processor.executeCommandBuffer(
    createRenderPipeline2Packet({
      id: lateId,
      vsId: 102,
      fsId: 0,
      layoutId: 0,
      targets: [],
      depthFormat: FMT.DEPTH32_FLOAT,
      depthWrite: true,
      depthCompare: 2,
    })
  );
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(gpu.calls.createRenderPipelineAsync.length, 4, 'post-completion duplicate must not recompile');
  assert.strictEqual(processor.pipelines.get(lateId), pipeA);
  assert.ok(processor._pipelineMeta.has(lateId));
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  processor.destroy();
});

test('#2419/#663 Coalesced pack compute pipelines: deferred waiters + post-completion hits share 1 compile and propagate layout:auto retry', async () => {
  const HASH_CS = 0x2a1ffadf3d3ca3a7n;
  const CS_WGSL = `@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { b[0] = 7u; }\n`;

  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(
    buildWgslPackBuffer([{ hash: HASH_CS, stage: SHADER_STAGE.COMPUTE, wgsl: CS_WGSL }]),
    'iter18-compute-dedupe.wgsl.pack'
  );

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    lazyShaderCompile: 'pack',
  });
  const handler = installRenderStatePackets(processor);

  // Submit 4 identical pack compute pipelines with explicit layoutId=2 (1 in-flight + 3 coalesced).
  processor.executeCommandBuffer(
    concat(
      bindGroupLayoutPacket(1, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
      pipelineLayoutPacket(2, [1]),
      createShaderPacket(50, 2, formatHashHex(HASH_CS)),
      createComputePipeline2Packet(500, 50, 2),
      createComputePipeline2Packet(501, 50, 2),
      createComputePipeline2Packet(502, 50, 2),
      createComputePipeline2Packet(503, 50, 2)
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.calls.createComputePipelineAsync.length, 1, '4 identical compute pipelines must launch 1 compile');

  // Reject explicit layout -> AsyncPipelineCache retries ONCE with layout:'auto'!
  gpu.pendingAsync[0].reject(new Error('GPUValidationError: explicit layout mismatch'));
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(gpu.calls.createComputePipelineAsync.length, 2);
  assert.equal(gpu.calls.createComputePipelineAsync[1].desc.layout, 'auto');

  gpu.pendingAsync[1].resolve(gpu.pendingAsync[1].pipeline);
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  // Late 5th identical compute pipeline arrives AFTER completion -> must reuse & propagate autoLayoutRemap!
  processor.executeCommandBuffer(createComputePipeline2Packet(504, 50, 2));
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(gpu.calls.createComputePipelineAsync.length, 2, 'zero extra compiles for all 5 identical compute pipelines');
  const sharedPipe = gpu.pendingAsync[1].pipeline;
  for (const pid of [500, 501, 502, 503, 504]) {
    assert.strictEqual(processor.computePipelines.get(pid), sharedPipe);
    const meta = handler.computePipelineMeta.get(pid);
    assert.ok(meta, `computePipelineMeta must be recorded for ${pid}`);
    assert.equal(meta.autoLayoutRemap, true, `retried layout:auto flag must propagate to coalesced waiter ${pid}`);
  }
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  processor.destroy();
});
