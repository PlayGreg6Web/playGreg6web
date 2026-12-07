import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const passCompatAsync = require('../web/workers/pipeline_pass_compat_async.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const fallbackShadersMod = require('../web/workers/wgpu_fallback_shaders.js');
const routerMod = require('../web/workers/shader_fallback_router.js');

const {
  KEY_OFFSET,
  KEY_SIZE,
  MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS,
  getOrCreatePassCompatibleRenderPipeline,
  invalidatePassCompatibleRenderPipelines,
  clearPassCompatibleRenderPipelines,
  buildRenderPipelineDedupeKey,
  resolveInterstageCompatModules,
  resetParsedWgslCaches,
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
  RG16_FLOAT: fmtCode('rg16float'),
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

function createRenderPipeline2Packet({
  id,
  vsId,
  fsId = 0,
  layoutId = 0,
  targets = [{ format: FMT.RGBA8_UNORM, writeMask: 0xf, blendEnable: false }],
  depthFormat = 0,
  depthWrite = false,
  depthCompare = 2,
  stencilFront = null,
  stencilBack = null,
  stencilReadMask = 0xff,
  stencilWriteMask = 0xff,
  sampleCount = 1,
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
    v.setUint8(tb + 5, t.colorSrc !== undefined ? t.colorSrc : 4);
    v.setUint8(tb + 6, t.colorDst !== undefined ? t.colorDst : 5);
    v.setUint8(tb + 8, t.alphaOp !== undefined ? t.alphaOp : 0);
    v.setUint8(tb + 9, t.alphaSrc !== undefined ? t.alphaSrc : 1);
    v.setUint8(tb + 10, t.alphaDst !== undefined ? t.alphaDst : 0);
  }
  v.setUint8(k + 120, depthFormat);
  v.setUint8(k + 121, depthWrite ? 1 : 0);
  v.setUint8(k + 122, depthCompare);
  if (stencilFront) {
    v.setUint8(k + 124, stencilFront.compare ?? 8);
    v.setUint8(k + 125, stencilFront.failOp ?? 0);
    v.setUint8(k + 126, stencilFront.depthFailOp ?? 0);
    v.setUint8(k + 127, stencilFront.passOp ?? 0);
  }
  if (stencilBack) {
    v.setUint8(k + 128, stencilBack.compare ?? 8);
    v.setUint8(k + 129, stencilBack.failOp ?? 0);
    v.setUint8(k + 130, stencilBack.depthFailOp ?? 0);
    v.setUint8(k + 131, stencilBack.passOp ?? 0);
  }
  v.setUint32(k + 132, stencilReadMask >>> 0, true);
  v.setUint32(k + 136, stencilWriteMask >>> 0, true);
  v.setUint8(k + 152, 3);
  v.setUint32(k + 160, sampleCount, true);
  v.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function createMockWebGpu({
  asyncControlled = false,
  syncOnly = false,
  rejectRenderAsync = false,
  rejectZeroTargetFragmentAsync = false,
} = {}) {
  const calls = {
    createShaderModule: [],
    createRenderPipeline: [],
    createRenderPipelineAsync: [],
  };
  const pendingAsync = [];
  let nextHandle = 1;

  const device = {
    features: new Set(),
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
      return {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        format: desc.format,
        createView: (vd) => ({ kind: 'GPUTextureView', viewDesc: vd }),
        destroy() {},
      };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createRenderPipeline(desc) {
      const rp = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ index: i }),
      };
      calls.createRenderPipeline.push({ desc, result: rp });
      return rp;
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc, getBindGroupLayout: (i) => ({ index: i }) };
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
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };

  if (!syncOnly) {
    device.createRenderPipelineAsync = function createRenderPipelineAsync(desc) {
      const rp = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ index: i }),
      };
      calls.createRenderPipelineAsync.push({ desc, result: rp });
      if (
        rejectZeroTargetFragmentAsync &&
        desc.fragment &&
        Array.isArray(desc.fragment.targets) &&
        desc.fragment.targets.length === 0
      ) {
        return Promise.reject(new Error('fragment outputs written with 0 color targets'));
      }
      if (rejectRenderAsync) {
        return Promise.reject(new Error('mock async render pipeline compile failure'));
      }
      if (!asyncControlled) {
        return Promise.resolve(rp);
      }
      return new Promise((resolve, reject) => {
        pendingAsync.push({ desc, pipeline: rp, resolve, reject });
      });
    };
  }

  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({ kind: 'SwapchainView' }) }),
  };

  return { device, ctx, calls, pendingAsync };
}

const SIMPLE_VS = `@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}\n`;

const SIMPLE_FS = `@fragment fn fs_main() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0, 0.5, 0.25, 1.0);
}\n`;

// =============================================================================
// 1. Async-first pass-compatible pipeline compilation (never freezes on sync)
// =============================================================================

test('W3 Req 1: prefers createRenderPipelineAsync / AsyncPipelineCache over sync createRenderPipeline and deduplicates in-flight promises', async () => {
  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 4 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    asyncPipelineCache: asyncCache,
  });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, SIMPLE_VS),
      createShaderPacket(2, 1, SIMPLE_FS),
      createRenderPipeline2Packet({
        id: 100,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA8_UNORM }],
      })
    )
  );
  assert.equal(gpu.pendingAsync.length, 1);
  gpu.pendingAsync[0].resolve(gpu.pendingAsync[0].pipeline);
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  const basePipe = proc.pipelines.get(100);
  assert.ok(basePipe);
  assert.equal(gpu.calls.createRenderPipeline.length, 0);

  // Draw mismatch (rgba8unorm base -> bgra8unorm swapchain): must NOT call sync createRenderPipeline!
  for (let i = 0; i < 10; i += 1) {
    const res = getOrCreatePassCompatibleRenderPipeline(handler, 100, ['bgra8unorm'], null, 1);
    assert.equal(res, null, 'pending async variant must return null to skip draw cleanly');
  }
  assert.equal(gpu.calls.createRenderPipeline.length, 0, 'sync createRenderPipeline must never be called');
  assert.equal(gpu.calls.createRenderPipelineAsync.length, 2, '10 draws must deduplicate to 1 async variant compile');
  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 1);

  // Resolve the async variant -> next call hits LRU immediately!
  gpu.pendingAsync[1].resolve(gpu.pendingAsync[1].pipeline);
  await asyncCache.whenIdle();
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 0);
  const ready = getOrCreatePassCompatibleRenderPipeline(handler, 100, ['bgra8unorm'], null, 1);
  assert.equal(ready, gpu.pendingAsync[1].pipeline);
  assert.equal(ready.desc.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(gpu.calls.createRenderPipelineAsync.length, 2, 'cached hit must not recompile');

  proc.destroy();
});

test('W3 Req 1: routes through asyncPipelineCache.getOrCreateRenderPipelineAsync with swapchainTarget/priority hints, and supports async depth-only fallback + preferSync/asyncOnly', async () => {
  const gpu = createMockWebGpu({ rejectZeroTargetFragmentAsync: true });
  const customCalls = [];
  const customAsyncCache = {
    getOrCreateRenderPipelineAsync(key, desc, opts) {
      customCalls.push({ key, desc, opts });
      return gpu.device.createRenderPipelineAsync(desc);
    },
  };
  const basePipe = { kind: 'GPURenderPipeline', id: 'base-1' };
  const vsMod = gpu.device.createShaderModule({ code: SIMPLE_VS });
  const fsMod = gpu.device.createShaderModule({ code: SIMPLE_FS });
  const proc = {
    device: gpu.device,
    format: 'bgra8unorm',
    asyncPipelineCache: customAsyncCache,
    pipelines: new Map([[10, basePipe]]),
    _pipelineMeta: new Map([
      [
        10,
        {
          id: 10,
          vsShaderId: 1,
          fsShaderId: 2,
          colorFormats: ['rgba16float'],
          depthFormat: null,
          sampleCount: 1,
          depthWriteEnabled: false,
          writesStencil: false,
          descriptorTemplate: {
            layout: 'auto',
            vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
            fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float', writeMask: 0xf }] },
            primitive: { topology: 'triangle-list' },
            multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
            depthStencil: null,
          },
        },
      ],
    ]),
  };
  const handler = { processor: proc, device: gpu.device };

  // 1) Swapchain single target (no depth) -> swapchainTarget: true, priority: 'critical'
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 10, ['bgra8unorm'], null, 1), null);
  assert.equal(customCalls.length, 1);
  assert.equal(customCalls[0].opts.swapchainTarget, true);
  assert.equal(customCalls[0].opts.priority, 'critical');
  assert.equal(customCalls[0].opts.tier, 0);

  // 2) Offscreen MRT / depth pass -> swapchainTarget: false, priority: 'high'
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 10, ['bgra8unorm'], 'depth32float', 1), null);
  assert.equal(customCalls.length, 2);
  assert.equal(customCalls[1].opts.swapchainTarget, false);
  assert.equal(customCalls[1].opts.priority, 'high');
  assert.equal(customCalls[1].opts.tier, 1);

  await new Promise((r) => setTimeout(r, 0));
  assert.ok(getOrCreatePassCompatibleRenderPipeline(handler, 10, ['bgra8unorm'], null, 1));

  // 3) Direct device.createRenderPipelineAsync (no asyncPipelineCache) retries depth-only asynchronously
  delete proc.asyncPipelineCache;
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 10, [], 'depth32float', 1), null);
  await new Promise((r) => setTimeout(r, 0));
  const depthOnly = getOrCreatePassCompatibleRenderPipeline(handler, 10, [], 'depth32float', 1);
  assert.ok(depthOnly, 'async depth-only fallback must resolve without fragment stage');
  assert.equal(depthOnly.desc.fragment, undefined);
  assert.equal(gpu.calls.createRenderPipeline.length, 0);

  // 4) Explicit preferSync: true uses sync createRenderPipeline
  const syncVar = getOrCreatePassCompatibleRenderPipeline(
    handler,
    10,
    ['rg16float'],
    null,
    1,
    false,
    false,
    { preferSync: true }
  );
  assert.ok(syncVar);
  assert.equal(gpu.calls.createRenderPipeline.length, 1);

  // 5) asyncOnly: true on sync-only device never calls sync createRenderPipeline
  const syncGpu = createMockWebGpu({ syncOnly: true });
  handler.device = syncGpu.device;
  proc.device = syncGpu.device;
  const blocked = getOrCreatePassCompatibleRenderPipeline(
    handler,
    10,
    ['rgba8unorm'],
    null,
    1,
    false,
    false,
    { asyncOnly: true }
  );
  assert.equal(blocked, null);
  assert.equal(syncGpu.calls.createRenderPipeline.length, 0);
});

test('W3 Req 1: pendingPassCompatiblePipelines invalidates cleanly on reset(), destroy(), and device swap without stale cache pollution', async () => {
  const gpu1 = createMockWebGpu({ asyncControlled: true });
  const gpu2 = createMockWebGpu({ asyncControlled: true });
  const basePipe = { kind: 'GPURenderPipeline', id: 'base-reset' };
  const vsMod = gpu1.device.createShaderModule({ code: SIMPLE_VS });
  const fsMod = gpu1.device.createShaderModule({ code: SIMPLE_FS });
  const proc = {
    device: gpu1.device,
    pipelines: new Map([[42, basePipe]]),
    _pipelineMeta: new Map([
      [
        42,
        {
          id: 42,
          colorFormats: ['rgba8unorm-srgb'],
          depthFormat: null,
          sampleCount: 1,
          descriptorTemplate: {
            layout: 'auto',
            vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
            fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm-srgb', writeMask: 0xf }] },
            primitive: { topology: 'triangle-list' },
            multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
            depthStencil: null,
          },
        },
      ],
    ]),
  };
  const handler = { processor: proc, device: gpu1.device };

  // Start async compile on device 1
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 42, ['rgba8unorm'], null, 1), null);
  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 1);

  // Clear / reset while in-flight -> pending map cleared & stale resolution ignored
  passCompatAsync.reset(handler);
  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 0);
  gpu1.pendingAsync[0].resolve(gpu1.pendingAsync[0].pipeline);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(proc._passCompatibleRenderPipelines.entries.size, 0, 'stale promise must not populate cache after reset');

  // Start another compile on device 1, then swap to device 2 before resolve
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 42, ['rgba8unorm'], null, 1), null);
  assert.equal(gpu1.pendingAsync.length, 2);
  handler.device = gpu2.device;
  proc.device = gpu2.device;
  assert.equal(getOrCreatePassCompatibleRenderPipeline(handler, 42, ['rgba8unorm'], null, 1), null);
  assert.equal(gpu2.pendingAsync.length, 1);

  // Old device 1 promise resolves late -> must NOT overwrite device 2 pending/cache
  gpu1.pendingAsync[1].resolve(gpu1.pendingAsync[1].pipeline);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(proc._passCompatibleRenderPipelines.entries.size, 0);
  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 1);

  // Device 2 promise resolves -> populates cache cleanly
  gpu2.pendingAsync[0].resolve(gpu2.pendingAsync[0].pipeline);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(
    getOrCreatePassCompatibleRenderPipeline(handler, 42, ['rgba8unorm'], null, 1),
    gpu2.pendingAsync[0].pipeline
  );

  // destroy() clears everything
  passCompatAsync.destroy(handler);
  assert.equal(proc._passCompatibleRenderPipelines.entries.size, 0);
  assert.equal(proc._passCompatibleRenderPipelines.pendingPassCompatiblePipelines.size, 0);
});

// =============================================================================
// 2. Pass-compatible variant fan-out fix (Req 2)
// =============================================================================

test('W3 Req 2: deduplicated guest pipelines share 1 pass-compatible variant & effective read-only patch bits prevent 2x identical variants', () => {
  const gpu = createMockWebGpu({ syncOnly: true });
  const sharedBasePipe = { kind: 'GPURenderPipeline', id: 'shared-base' };
  const vsMod = gpu.device.createShaderModule({ code: SIMPLE_VS });
  const fsMod = gpu.device.createShaderModule({ code: SIMPLE_FS });
  const makeMeta = (id, depthWriteEnabled, writesStencil, dedupeKey = undefined) => ({
    id,
    dedupeKey,
    colorFormats: ['rgba8unorm-srgb'],
    depthFormat: 'depth24plus-stencil8',
    sampleCount: 1,
    depthWriteEnabled,
    writesStencil,
    descriptorTemplate: {
      layout: 'auto',
      vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
      fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm-srgb', writeMask: 0xf }] },
      primitive: { topology: 'triangle-list' },
      multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled,
        depthCompare: 'less-equal',
        stencilWriteMask: writesStencil ? 0xff : 0,
        stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: writesStencil ? 'replace' : 'keep' },
        stencilBack: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
      },
    },
  });

  // Guest pipeline 100 and 101 share the SAME deduplicated basePipeline object (writes depth, NOT stencil)
  const proc = {
    device: gpu.device,
    pipelines: new Map([
      [100, sharedBasePipe],
      [101, sharedBasePipe],
      [200, { kind: 'GPURenderPipeline', id: 'distinct-a' }],
      [201, { kind: 'GPURenderPipeline', id: 'distinct-b' }],
    ]),
    _pipelineMeta: new Map([
      [100, makeMeta(100, true, false)],
      [101, makeMeta(101, true, false)],
      [200, makeMeta(200, false, false, 'struct-key-xyz')],
      [201, makeMeta(201, false, false, 'struct-key-xyz')],
    ]),
  };
  const handler = { processor: proc, device: gpu.device };

  // 1) Guest 100 and Guest 101 share 1 variant (1 compile, NOT 2!)
  const v100 = getOrCreatePassCompatibleRenderPipeline(handler, 100, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, false);
  const v101 = getOrCreatePassCompatibleRenderPipeline(handler, 101, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, false);
  assert.ok(v100);
  assert.equal(v101, v100, 'deduplicated guest pipelines must share 1 pass-compatible variant');
  assert.equal(gpu.calls.createRenderPipeline.length, 1);

  // 2) Effective patch bits: pipeline writes depth ONLY (writesStencil=false), so (dro=true, sro=true)
  //    has identical effective bits (dro:1, sro:0) and MUST hit the SAME variant without compiling a 2nd time!
  const v100BothRo = getOrCreatePassCompatibleRenderPipeline(handler, 100, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, true);
  assert.equal(v100BothRo, v100, 'non-stencil-writing pipeline must share variant across sro=false and sro=true');
  assert.equal(gpu.calls.createRenderPipeline.length, 1);

  // 3) Invalidating guest 100 preserves shared variant for guest 101; invalidating 101 removes it!
  assert.equal(invalidatePassCompatibleRenderPipelines(handler, 100), 0);
  assert.equal(proc._passCompatibleRenderPipelines.entries.size, 1);
  assert.equal(invalidatePassCompatibleRenderPipelines(handler, 101), 1);
  assert.equal(proc._passCompatibleRenderPipelines.entries.size, 0);

  // 4) Distinct base objects sharing baseMeta.dedupeKey + non-writing depth/stencil share 1 variant across all RO combos!
  const v200 = getOrCreatePassCompatibleRenderPipeline(handler, 200, ['rgba8unorm'], 'depth24plus-stencil8', 1, false, false);
  const v201 = getOrCreatePassCompatibleRenderPipeline(handler, 201, ['rgba8unorm'], 'depth24plus-stencil8', 1, true, true);
  assert.ok(v200);
  assert.equal(v201, v200, 'shared dedupeKey + non-writing D/S must share 1 variant across RO flags');
  assert.equal(gpu.calls.createRenderPipeline.length, 2);
});

// =============================================================================
// 3. WGSL re-parse & premature pack fetch fix (Req 3)
// =============================================================================

test('W3 Req 3: _interstageCompatCache {patched:false} hit skips resolveFullWgslForInterstage(), >32KiB shaders memoize {byGroup, minSizes}, and vs._parsedWgslBindings is reused', () => {
  resetParsedWgslCaches();
  const gpu = createMockWebGpu({ syncOnly: true });

  // Build > 32 KiB (48 KiB) VS and FS with @group(0) uniform buffer
  const bigPad = `// ${'A'.repeat(40000)}\n`;
  const bigVsWgsl = `${bigPad}struct VsParams { m: mat4x4<f32>, v: vec4<f32> };
@group(0) @binding(0) var<uniform> u_vs: VsParams;
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return u_vs.v + vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}\n`;
  const bigFsWgsl = `${bigPad}@group(0) @binding(1) var<uniform> u_fs: vec4<f32>;
@fragment fn fs_main() -> @location(0) vec4<f32> {
  return u_fs;
}\n`;
  assert.ok(bigVsWgsl.length > 32768);
  assert.ok(bigFsWgsl.length > 32768);

  let packGetWgslCalls = 0;
  const packCache = {
    getWgsl(hash, stage) {
      packGetWgslCalls += 1;
      if (hash === '00000000000000aa' || stage === 'vertex') return bigVsWgsl;
      if (hash === '00000000000000bb' || stage === 'fragment') return bigFsWgsl;
      return null;
    },
  };

  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    enableAsyncPipelines: false,
    wgslPackCache: packCache,
  });
  const handler = installRenderStatePackets(proc);

  // Real browser GPUShaderModule objects do not expose a `.code` string property, so
  // compacted pack entries must fetch from `wgslPackCache.getWgsl()` on cache miss.
  const vsMod = { kind: 'GPUShaderModule', handle: 1001 };
  const fsMod = { kind: 'GPUShaderModule', handle: 1002 };
  // Compacted pack shader entries (no .code retained) with packHashHex!
  proc.shaderModules.set(1, {
    module: vsMod,
    stage: 0,
    source: 'pack',
    packHashHex: '00000000000000aa',
    resolvedHash: '00000000000000aa',
    entryPoint: 'vs_main',
    _wasCompacted: true,
    code: null,
  });
  proc.shaderModules.set(2, {
    module: fsMod,
    stage: 1,
    source: 'pack',
    packHashHex: '00000000000000bb',
    resolvedHash: '00000000000000bb',
    entryPoint: 'fs_main',
    _wasCompacted: true,
    code: null,
  });

  // PSO #1: populates _interstageCompatCache ({ patched: false }), _fragmentTargetCompatCache,
  // fs._fragmentOutputLocations, and _parsedShaderEntryCache ({ byGroup, minSizes })!
  const p1 = createRenderPipeline2Packet({
    id: 300,
    vsId: 1,
    fsId: 2,
    targets: [{ format: FMT.RGBA8_UNORM }],
  });
  proc.executeCommandBuffer(p1);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  const callsAfterFirst = packGetWgslCalls;
  assert.ok(callsAfterFirst >= 2, 'first PSO must fetch WGSL from pack to inspect');

  // Verify >32KiB minBindingSizes were parsed and populated (VsParams = 80B, vec4 = 16B)
  const meta300 = handler.renderPipelineAutoLayoutMeta.get(300) || handler._lastBuiltRenderPipelineAutoLayout;
  // Direct build check for auto-layout bindings:
  const p2 = createRenderPipeline2Packet({
    id: 301,
    vsId: 1,
    fsId: 2,
    targets: [{ format: FMT.RGBA8_UNORM }],
  });
  const p3 = createRenderPipeline2Packet({
    id: 302,
    vsId: 1,
    fsId: 2,
    targets: [{ format: FMT.RGBA8_UNORM }],
  });
  proc.executeCommandBuffer(concat(p2, p3));
  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Subsequent PSOs with same (VS, FS) pair MUST NOT call wgslPackCache.getWgsl() at all!
  assert.equal(
    packGetWgslCalls,
    callsAfterFirst,
    'cached {patched:false} interstage + memoized {byGroup,minSizes} must skip wgslPackCache.getWgsl() completely'
  );

  // Also verify direct resolveInterstageCompatModules skips lazy getter on cached {patched:false} hit
  let getterCalled = 0;
  const vsEntry = proc.shaderModules.get(1);
  const fsEntry = proc.shaderModules.get(2);
  const compatHit = resolveInterstageCompatModules(
    handler,
    1,
    vsEntry,
    'vs_main',
    2,
    fsEntry,
    'fs_main',
    null,
    null,
    () => {
      getterCalled += 1;
      return bigVsWgsl;
    },
    () => {
      getterCalled += 1;
      return bigFsWgsl;
    }
  );
  assert.equal(compatHit.patched, false);
  assert.equal(getterCalled, 0, 'lazy WGSL getter must not be invoked on {patched:false} cache hit');

  // Verify vs._parsedWgslBindings is reused even when vs.code is present (fixing !vsFullCode bug)
  const preParsedSentinel = new Map([[0, [{ binding: 7, kind: 'uniform', minBindingSize: 64 }]]]);
  proc.shaderModules.set(3, {
    module: vsMod,
    stage: 0,
    source: 'inline',
    codeKey: 'inline-vs-sentinel',
    code: SIMPLE_VS,
    entryPoint: 'vs_main',
    _parsedWgslBindings: { byGroup: preParsedSentinel, minSizes: null },
  });
  const p4 = createRenderPipeline2Packet({
    id: 303,
    vsId: 3,
    fsId: 0,
    targets: [{ format: FMT.RGBA8_UNORM }],
  });
  const p4View = new DataView(p4.buffer, p4.byteOffset + 8, p4.byteLength - 8);
  const built4 = handler.buildRenderPipelineDescriptor(p4View, 0);
  assert.ok(built4);
  assert.equal(handler._lastBuiltRenderPipelineAutoLayout.wgslBindings.length, 1);
  assert.equal(handler._lastBuiltRenderPipelineAutoLayout.wgslBindings[0].binding, 7);

  proc.destroy();
});

// =============================================================================
// 4. Canonicalized render-state dedupe keys & swapchainTarget hint (Req 4)
// =============================================================================

test('W3 Req 4: canonicalizes render-state dedupe keys (writeMask=0 omits blend; depth-only & no-op stencil omit stencil masks/ops)', () => {
  const vsMod = { kind: 'GPUShaderModule', id: 'vs' };
  const fsMod = { kind: 'GPUShaderModule', id: 'fs' };
  const handler = { processor: { shaderModules: new Map() } };
  const makeDesc = (overrides = {}) => ({
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
    fragment: {
      module: fsMod,
      entryPoint: 'fs_main',
      targets: [
        {
          format: 'rgba8unorm',
          writeMask: 0,
          blend: {
            color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
            alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
          },
        },
      ],
    },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
    ...overrides,
  });

  // 1) writeMask === 0 omits blend
  const kWm0BlendA = buildRenderPipelineDedupeKey(handler, makeDesc());
  const kWm0NoBlend = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm', writeMask: 0 }] },
    })
  );
  assert.equal(kWm0BlendA, kWm0NoBlend, 'writeMask=0 must omit blend state from dedupe key');

  // Non-zero writeMask still distinguishes blend states
  const kWmFBlend = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      fragment: {
        module: fsMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba8unorm',
            writeMask: 0xf,
            blend: {
              color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
              alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
            },
          },
        ],
      },
    })
  );
  const kWmFNoBlend = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm', writeMask: 0xf }] },
    })
  );
  assert.notEqual(kWmFBlend, kWmFNoBlend, 'writeMask!=0 must preserve blend difference');

  // 2) Depth formats without stencil aspect omit stencil masks/ops
  for (const depthFmt of ['depth16unorm', 'depth24plus', 'depth32float']) {
    const kDsA = buildRenderPipelineDedupeKey(
      handler,
      makeDesc({
        depthStencil: {
          format: depthFmt,
          depthWriteEnabled: true,
          depthCompare: 'less',
          stencilReadMask: 0xff,
          stencilWriteMask: 0xff,
          stencilFront: { compare: 'equal', failOp: 'replace', depthFailOp: 'zero', passOp: 'increment-clamp' },
          stencilBack: { compare: 'not-equal', failOp: 'invert', depthFailOp: 'keep', passOp: 'keep' },
        },
      })
    );
    const kDsB = buildRenderPipelineDedupeKey(
      handler,
      makeDesc({
        depthStencil: {
          format: depthFmt,
          depthWriteEnabled: true,
          depthCompare: 'less',
          stencilReadMask: 0x0f,
          stencilWriteMask: 0,
        },
      })
    );
    assert.equal(kDsA, kDsB, `${depthFmt} has no stencil aspect and must omit stencil masks/ops`);
  }

  // 3) depth24plus-stencil8 with no-op stencil (compare='always', all ops 'keep', stencilWriteMask=0) omits readMask
  const kNoOpA = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: true,
        depthCompare: 'less',
        stencilReadMask: 0xff,
        stencilWriteMask: 0,
        stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
        stencilBack: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
      },
    })
  );
  const kNoOpB = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: true,
        depthCompare: 'less',
        stencilReadMask: 0x01,
        stencilWriteMask: 0,
      },
    })
  );
  assert.equal(kNoOpA, kNoOpB, 'no-op stencil must omit stencilReadMask');

  // Active stencil compare/writeMask remains distinct
  const kActiveStencil = buildRenderPipelineDedupeKey(
    handler,
    makeDesc({
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: true,
        depthCompare: 'less',
        stencilReadMask: 0xff,
        stencilWriteMask: 0,
        stencilFront: { compare: 'equal', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
      },
    })
  );
  assert.notEqual(kNoOpA, kActiveStencil, 'active stencil compare must stay distinct');
});

test('W3 Req 4: compilePipelineAsync passes swapchainTarget boolean in compileOpts (eager & deferred + PlayGta6SwapchainCompilePriority integration)', async () => {
  const gpu = createMockWebGpu();
  const capturedOpts = [];
  const spyAsyncCache = {
    compileRenderPipeline(id, descriptor, opts) {
      capturedOpts.push({ id, opts });
      return Promise.resolve({ id, status: 'ready', pipeline: { kind: 'GPURenderPipeline', id } });
    },
    compileComputePipeline(id) {
      return Promise.resolve({ id, status: 'ready', pipeline: { kind: 'GPUComputePipeline', id } });
    },
    delete() {},
  };
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    asyncPipelineCache: spyAsyncCache,
  });
  const handler = installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, SIMPLE_VS),
      createShaderPacket(2, 1, SIMPLE_FS),
      // 1) Swapchain single target, no depth -> swapchainTarget: true
      createRenderPipeline2Packet({
        id: 10,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.BGRA8_UNORM }],
        depthFormat: 0,
      }),
      // 2) Single swapchain target WITH depth -> NOT swapchainTarget
      createRenderPipeline2Packet({
        id: 11,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.BGRA8_UNORM }],
        depthFormat: FMT.DEPTH32_FLOAT,
      }),
      // 3) MRT 2 targets -> NOT swapchainTarget
      createRenderPipeline2Packet({
        id: 12,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.BGRA8_UNORM }, { format: FMT.RGBA8_UNORM }],
        depthFormat: 0,
      }),
      // 4) Non-swapchain HDR format -> NOT swapchainTarget
      createRenderPipeline2Packet({
        id: 13,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA16_FLOAT }],
        depthFormat: 0,
      })
    )
  );
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(capturedOpts.length, 4);
  assert.equal(capturedOpts[0].opts.swapchainTarget, true);
  assert.equal(capturedOpts[1].opts.swapchainTarget, undefined);
  assert.equal(capturedOpts[2].opts.swapchainTarget, undefined);
  assert.equal(capturedOpts[3].opts.swapchainTarget, undefined);

  // Verify PlayGta6SwapchainCompilePriority.isSwapchainTargetRenderMeta integration (Track W2)
  const prevHelper = globalThis.PlayGta6SwapchainCompilePriority;
  let helperCalls = 0;
  globalThis.PlayGta6SwapchainCompilePriority = {
    isSwapchainTargetRenderMeta(colorFormats, hasDepth) {
      helperCalls += 1;
      return !hasDepth && Array.isArray(colorFormats) && colorFormats.length === 1 && colorFormats[0] === 'rgba16float';
    },
  };
  try {
    proc.executeCommandBuffer(
      createRenderPipeline2Packet({
        id: 14,
        vsId: 1,
        fsId: 2,
        targets: [{ format: FMT.RGBA16_FLOAT }],
        depthFormat: 0,
      })
    );
    await new Promise((r) => setTimeout(r, 0));
    assert.ok(helperCalls >= 1);
    assert.equal(capturedOpts[4].opts.swapchainTarget, true);
  } finally {
    if (prevHelper === undefined) delete globalThis.PlayGta6SwapchainCompilePriority;
    else globalThis.PlayGta6SwapchainCompilePriority = prevHelper;
  }

  proc.destroy();
});

// =============================================================================
// 5. wgpu_fallback_shaders.js: specialized pipeline dedupe by specFastKey (Req 5)
// =============================================================================

test('W3 Req 5: _specializedFallbackPipelines keys builtin pipelines by specFastKey to eliminate duplicate compiles & LRU churn', () => {
  const { WgpuFallbackShaders, FALLBACK_PROFILE } = fallbackShadersMod;
  const { ShaderFallbackRouter } = routerMod;
  const createdPipelines = [];
  const device = {
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', code: desc.code };
    },
    createRenderPipeline(desc) {
      const p = { kind: 'GPURenderPipeline', id: createdPipelines.length + 1, desc };
      createdPipelines.push(p);
      return p;
    },
  };

  const router = new ShaderFallbackRouter();
  const vsBuiltinA = { module: { id: 'vsA' }, code: 'orig-vs', source: 'builtin', entryPoint: 'vs_main' };
  const fsBuiltinA = { module: { id: 'fsA' }, code: 'orig-fs', source: 'builtin', entryPoint: 'fs_main' };
  const vsBuiltinB = { module: { id: 'vsB' }, code: 'orig-vs', source: 'builtin', entryPoint: 'vs_main' };
  const fsBuiltinB = { module: { id: 'fsB' }, code: 'orig-fs', source: 'builtin', entryPoint: 'fs_main' };
  const vsPack = { module: { id: 'vsP' }, code: SIMPLE_VS, source: 'pack', entryPoint: 'vs_main' };

  const processor = {
    device,
    shaderFallbackRouter: router,
    pipelines: new Map(),
    _specializedFallbackPipelines: new Map(),
    _specializedFallbackBindGroups: new Map(),
    _specializedFallbackShaderModules: new Map(),
    _defaultFallbackSamplers: new Map(),
    _fallbackProfileCounts: {},
    _lastFallbackProfile: null,
    _presentState: { specializedActiveKey: null },
    _activeRenderPassInfo: { colorFormats: ['bgra8unorm'], depthFormat: null, sampleCount: 1 },
    _gpuStallWarnMs: 0,
    _getRenderTargetFormat: () => 'bgra8unorm',
    _recordFallbackProfileUsage(p) {
      this._lastFallbackProfile = p;
    },
    ensureShaderModule(id) {
      if (id === 1) return vsBuiltinA;
      if (id === 2) return fsBuiltinA;
      if (id === 3) return vsBuiltinB;
      if (id === 4) return fsBuiltinB;
      if (id === 5) return vsPack;
      return null;
    },
  };

  const coord = new WgpuFallbackShaders();
  const pipeMeta10 = { id: 10, vsShaderId: 1, fsShaderId: 2, topology: 'triangle-list', fallbackProfile: FALLBACK_PROFILE.DEFAULT };
  const pipeMeta20 = { id: 20, vsShaderId: 3, fsShaderId: 4, topology: 'triangle-list', fallbackProfile: FALLBACK_PROFILE.DEFAULT };
  const pipeMetaMixed1 = { id: 30, vsShaderId: 5, fsShaderId: 2, topology: 'triangle-list', fallbackProfile: FALLBACK_PROFILE.DEFAULT };
  const pipeMetaMixed2 = { id: 31, vsShaderId: 5, fsShaderId: 4, topology: 'triangle-list', fallbackProfile: FALLBACK_PROFILE.DEFAULT };

  // Two distinct builtin pipeline IDs share 1 specialized fallback pipeline & 1 cache entry!
  const spec10 = coord.getOrCreateSpecializedFallbackPipeline(processor, pipeMeta10, FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  const spec20 = coord.getOrCreateSpecializedFallbackPipeline(processor, pipeMeta20, FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  assert.ok(spec10 && spec10.changed && spec10.pipeline);
  assert.equal(spec20.pipeline, spec10.pipeline, 'distinct builtin pipeline IDs must share 1 specialized fallback pipeline');
  assert.equal(spec20.cacheKey, spec10.cacheKey);
  assert.equal(createdPipelines.length, 1, 'must compile only once for identical builtin fallback specs');
  assert.equal(processor._specializedFallbackPipelines.size, 1, 'must store only 1 LRU entry');

  // Non-builtin (mixed pack + builtin) pipelines stay isolated by pipeMeta.id
  const specMixed1 = coord.getOrCreateSpecializedFallbackPipeline(processor, pipeMetaMixed1, FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  const specMixed2 = coord.getOrCreateSpecializedFallbackPipeline(processor, pipeMetaMixed2, FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  assert.ok(specMixed1 && specMixed2);
  assert.notEqual(specMixed1.cacheKey, specMixed2.cacheKey);
  assert.equal(createdPipelines.length, 3);
});

// =============================================================================
// 6. Dual compatibility: classic Web Worker VM importScripts reload twice
// =============================================================================

test('W3 Dual compatibility: pipeline_pass_compat_async.js loads & reloads cleanly in classic Web Worker VM alongside pipeline_packet_codec.js', () => {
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

  ctx.importScripts('./pipeline_pass_compat_async.js', './pipeline_packet_codec.js');
  ctx.importScripts('./pipeline_pass_compat_async.js', './pipeline_packet_codec.js');

  assert.equal(typeof ctx.PlayGta6PipelinePassCompatAsync.getOrCreatePassCompatibleRenderPipeline, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePassCompatAsync.buildPassCompatibleVariantKey, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePassCompatAsync.isSwapchainRenderDescriptor, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePassCompatAsync.reset, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePassCompatAsync.destroy, 'function');
  assert.equal(typeof ctx.PlayGta6PipelinePacketCodec.getOrCreatePassCompatibleRenderPipeline, 'function');
});
