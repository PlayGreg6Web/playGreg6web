// #2419: unit & integration tests for runtime_internal_pipeline_policy.js (sync compile for
// bridge-internal inline compute pipelines: indirect_clamp, indirect_constants, ro_pack_copy,
// uav_clear, copy_compute, st_spill).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { SHADER_STAGE, WgslPackCache, buildWgslPackBuffer, formatHashHex } from '../web/workers/wgsl_pack_loader.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const require = createRequire(import.meta.url);

const POLICY_PATH = path.resolve(__dirname, '../web/workers/runtime_internal_pipeline_policy.js');
const policyMod = require('../web/workers/runtime_internal_pipeline_policy.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');

const BRIDGE_INDIRECT_CLAMP_WGSL = `
struct Params { src_word: u32, stride_words: u32, count: u32, count_word: u32, has_count: u32, kind: u32, index_limit: u32, group_limit: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> cnt: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.count) { dst[id.x] = src[id.x]; }
}
// ${'c'.repeat(3000)}
`;

const BRIDGE_UAV_CLEAR_WGSL = `
struct ClearParams { dst_word_offset: u32, word_count: u32, stride_words: u32, _pad: u32, v0: u32, v1: u32, v2: u32, v3: u32 };
@group(0) @binding(0) var<uniform> p: ClearParams;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < p.word_count) { dst[p.dst_word_offset + gid.x] = p.v0; }
}
`;

const LARGE_INLINE_WGSL = `${BRIDGE_UAV_CLEAR_WGSL}\n// ${'x'.repeat(20000)}\n`;

const GUEST_PACK_CS_WGSL = `
@group(0) @binding(0) var<uniform> u_cb: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  out_buf[gid.x] = u_cb.x;
}
`;

function createMockGpu({ failExplicitSyncCompute = false } = {}) {
  const syncComputeCalls = [];
  const asyncCompiles = [];
  const passCalls = [];
  let nextHandle = 1;
  const obj = (kind, extra = {}) => ({ kind, handle: nextHandle++, ...extra });
  const swapchainView = obj('GPUTextureView');
  const ctx = { getCurrentTexture: () => ({ createView: () => swapchainView }) };
  const makePass = (kind) => ({
    setPipeline: (p) => passCalls.push({ pass: kind, op: 'setPipeline', args: [p] }),
    setBindGroup: (...a) => passCalls.push({ pass: kind, op: 'setBindGroup', args: a }),
    dispatchWorkgroups: (...a) => passCalls.push({ pass: kind, op: 'dispatchWorkgroups', args: a }),
    draw: (...a) => passCalls.push({ pass: kind, op: 'draw', args: a }),
    end: () => passCalls.push({ pass: kind, op: 'end', args: [] }),
  });
  const pipelineFor = (kind, desc) =>
    obj(kind, { desc, getBindGroupLayout: (i) => obj('GPUBindGroupLayout', { autoFor: i }) });

  const device = {
    createBuffer: (desc) => obj('GPUBuffer', { size: desc.size, usage: desc.usage, destroy() {} }),
    createShaderModule: (desc) => obj('GPUShaderModule', { code: desc.code }),
    createTexture: (desc) => obj('GPUTexture', { desc, createView: () => obj('GPUTextureView'), destroy() {} }),
    createSampler: (desc) => obj('GPUSampler', { desc }),
    createBindGroupLayout: (desc) => obj('GPUBindGroupLayout', { desc }),
    createPipelineLayout: (desc) => obj('GPUPipelineLayout', { desc }),
    createBindGroup: (desc) => obj('GPUBindGroup', { desc }),
    createRenderPipeline: (desc) => pipelineFor('GPURenderPipeline', desc),
    createComputePipeline(desc) {
      syncComputeCalls.push({ desc });
      if (failExplicitSyncCompute && desc.layout !== 'auto') {
        throw new Error('GPUValidationError: explicit layout rejected');
      }
      return pipelineFor('GPUComputePipeline', desc);
    },
    createRenderPipelineAsync(desc) {
      return new Promise((resolve, reject) => {
        asyncCompiles.push({
          kind: 'render',
          desc,
          resolve: () => resolve(pipelineFor('GPURenderPipeline', desc)),
          reject,
        });
      });
    },
    createComputePipelineAsync(desc) {
      return new Promise((resolve, reject) => {
        asyncCompiles.push({
          kind: 'compute',
          desc,
          resolve: () => resolve(pipelineFor('GPUComputePipeline', desc)),
          reject,
        });
      });
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => makePass('render'),
      beginComputePass: () => makePass('compute'),
      finish: () => obj('GPUCommandBuffer'),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  return { device, ctx, syncComputeCalls, asyncCompiles, passCalls };
}

class Stream {
  constructor() {
    this.parts = [];
  }
  packet(opcode, payload = new Uint8Array(0)) {
    const out = new Uint8Array(8 + payload.byteLength);
    const view = new DataView(out.buffer);
    view.setUint16(0, opcode, true);
    view.setUint32(4, payload.byteLength, true);
    out.set(payload, 8);
    this.parts.push(out);
    return this;
  }
  u32s(opcode, values) {
    const payload = new Uint8Array(values.length * 4);
    const view = new DataView(payload.buffer);
    values.forEach((v, i) => view.setUint32(i * 4, v, true));
    return this.packet(opcode, payload);
  }
  shader(id, stage, code) {
    const text = new TextEncoder().encode(code);
    const payload = new Uint8Array(16 + text.byteLength);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, stage, true);
    view.setUint32(8, text.byteLength, true);
    payload.set(text, 16);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, payload);
  }
  bindGroupLayout(id, entries) {
    const payload = new Uint8Array(24 + entries.length * 24);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, entries.length, true);
    entries.forEach((e, i) => {
      const o = 24 + i * 24;
      view.setUint32(o, e.binding, true);
      view.setUint32(o + 4, e.visibility, true);
      view.setUint8(o + 8, e.type);
      view.setUint8(o + 9, e.subtype || 0);
    });
    return this.packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, payload);
  }
  pipelineLayout(id, groupIds) {
    const payload = new Uint8Array(24 + groupIds.length * 4);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, groupIds.length, true);
    groupIds.forEach((g, i) => view.setUint32(24 + i * 4, g, true));
    return this.packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, payload);
  }
  computePipeline2(id, cs, layoutId) {
    const payload = new Uint8Array(32);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, cs, true);
    view.setUint32(8, layoutId, true);
    return this.packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, payload);
  }
  bytes() {
    const total = this.parts.reduce((n, p) => n + p.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const p of this.parts) {
      out.set(p, off);
      off += p.byteLength;
    }
    return out;
  }
}

test('UMD classic Web Worker load and idempotent double-load', () => {
  const src = readFileSync(POLICY_PATH, 'utf8');
  const sandbox = { Map, Array, Math, Number, Object, String };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(src, ctx, { filename: 'runtime_internal_pipeline_policy.js' });
  const first = ctx.PlayGta6RuntimeInternalPipelinePolicy;
  assert.ok(first && typeof first.shouldCompileComputePipelineSync === 'function');
  assert.equal(first.MAX_SYNC_INLINE_COMPUTE_WGSL_BYTES, 16384);
  vm.runInContext(src, ctx, { filename: 'runtime_internal_pipeline_policy.js' });
  assert.equal(ctx.PlayGta6RuntimeInternalPipelinePolicy, first, 'double-load must be idempotent');
});

test('shouldCompileComputePipelineSync matches small inline compute shaders and rejects pack/ranged/large shaders', () => {
  const { shouldCompileComputePipelineSync } = policyMod;
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslBytes: 1024 }, 1, 10), true);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslLength: 16384 }, 1, 10), true);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', codeLen: 5500, _wasCompacted: true, code: '@group(0) // compacted' }, 1, 10), true);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', module: { __pg6Shader: { bytes: 4096 } } }, 1, 10), true);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslBytes: 16385 }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'pack', wgslBytes: 512 }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'builtin', wgslBytes: 512 }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'fallback', wgslBytes: 512 }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslBytes: 512, pendingRanged: true }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslBytes: 512, lazyRanged: {} }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, { source: 'inline', wgslBytes: 512, oversizedFallback: true }, 1, 10), false);
  assert.equal(shouldCompileComputePipelineSync(null, null, 1, 10), false);
});

test('bridge inline compute shaders (<= 16 KiB) compile synchronously even when AsyncPipelineCache is full, while pack and >16 KiB shaders stay async', () => {
  const packHash = 0x1122334455667788n;
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(
    buildWgslPackBuffer([{ hash: packHash, stage: SHADER_STAGE.COMPUTE, wgsl: GUEST_PACK_CS_WGSL }]),
    'policy-test.wgsl.pack'
  );

  const gpu = createMockGpu();
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    logger: null,
  });
  const handler = installRenderStatePackets(processor);

  const bgl2Entries = [
    { binding: 0, visibility: 4, type: 0, subtype: 0 }, // uniform
    { binding: 1, visibility: 4, type: 0, subtype: 1 }, // storage
  ];
  const bgl5Entries = [
    { binding: 0, visibility: 4, type: 0, subtype: 0 },
    { binding: 1, visibility: 4, type: 0, subtype: 2 },
    { binding: 2, visibility: 4, type: 0, subtype: 2 },
    { binding: 3, visibility: 4, type: 0, subtype: 1 },
    { binding: 4, visibility: 4, type: 0, subtype: 1 },
  ];

  // 1) Saturate AsyncPipelineCache (maxConcurrent=1) with a guest pack compute pipeline (id=100).
  processor.executeCommandBuffer(
    new Stream()
      .bindGroupLayout(10, bgl2Entries)
      .pipelineLayout(11, [10])
      .bindGroupLayout(12, bgl5Entries)
      .pipelineLayout(13, [12])
      .shader(1, SHADER_STAGE.COMPUTE, formatHashHex(packHash))
      .computePipeline2(100, 1, 11)
      .bytes()
  );
  assert.equal(gpu.syncComputeCalls.length, 0, 'pack shader must not compile synchronously');
  assert.equal(gpu.asyncCompiles.length, 1, 'pack shader must occupy AsyncPipelineCache slot');
  assert.equal(processor.computePipelines.has(100), false);
  assert.equal(asyncCache.isPending(100), true);

  // 2) Create bridge inline compute pipelines (indirect_clamp >2 KiB compacted + uav_clear) while cache is FULL.
  processor.executeCommandBuffer(
    new Stream()
      .shader(2, SHADER_STAGE.COMPUTE, BRIDGE_INDIRECT_CLAMP_WGSL)
      .computePipeline2(200, 2, 13)
      .shader(3, SHADER_STAGE.COMPUTE, BRIDGE_UAV_CLEAR_WGSL)
      .computePipeline2(201, 3, 11)
      .bytes()
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(processor.shaderModules.get(2)._wasCompacted, true, 'verify >2 KiB inline shader is compacted yet still recognized');
  assert.equal(gpu.syncComputeCalls.length, 2, 'both inline bridge compute pipelines must compile synchronously');
  assert.equal(gpu.asyncCompiles.length, 1, 'bridge pipelines must bypass AsyncPipelineCache');
  assert.ok(processor.computePipelines.has(200), 'indirect_clamp pipeline ready immediately');
  assert.ok(processor.computePipelines.has(201), 'uav_clear pipeline ready immediately');
  assert.equal(asyncCache.isPending(200), false);
  assert.equal(asyncCache.isPending(201), false);

  // 3) Large inline compute shader (>16 KiB) must STILL go through AsyncPipelineCache (never stalls sync).
  processor.executeCommandBuffer(
    new Stream()
      .shader(4, SHADER_STAGE.COMPUTE, LARGE_INLINE_WGSL)
      .computePipeline2(202, 4, 11)
      .bytes()
  );
  assert.equal(gpu.syncComputeCalls.length, 2, '>16 KiB inline shader must not compile synchronously');
  assert.equal(processor.computePipelines.has(202), false);
  assert.equal(asyncCache.isPending(202), true);

  // 4) Dispatching the bridge pipeline in the very same frame executes immediately (zero skips).
  processor.executeCommandBuffer(
    new Stream()
      .packet(OPCODES.BEGIN_FRAME)
      .u32s(OPCODES.SET_COMPUTE_PIPELINE, [201])
      .u32s(OPCODES.DISPATCH_COMPUTE, [4, 1, 1])
      .packet(OPCODES.PRESENT)
      .bytes()
  );
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  processor.destroy();
});

test('bridge inline compute sync compile falls back cleanly to layout:auto when explicit layout throws', () => {
  const gpu = createMockGpu({ failExplicitSyncCompute: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    asyncPipelineCache: asyncCache,
    logger: null,
  });
  const handler = installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    new Stream()
      .bindGroupLayout(10, [
        { binding: 0, visibility: 4, type: 0, subtype: 0 },
        { binding: 1, visibility: 4, type: 0, subtype: 1 },
      ])
      .pipelineLayout(11, [10])
      .shader(3, SHADER_STAGE.COMPUTE, BRIDGE_UAV_CLEAR_WGSL)
      .computePipeline2(210, 3, 11)
      .bytes()
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.syncComputeCalls.length, 2, 'explicit layout tried once, then layout:auto fallback');
  assert.equal(gpu.syncComputeCalls[1].desc.layout, 'auto');
  assert.ok(processor.computePipelines.has(210), 'pipeline ready immediately after auto-layout fallback');
  assert.equal(handler.computePipelineMeta.get(210).autoLayoutRemap, true);
  assert.equal(gpu.asyncCompiles.length, 0);
  processor.destroy();
});
