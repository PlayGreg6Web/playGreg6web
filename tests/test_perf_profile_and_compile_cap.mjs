// Focused regression tests for:
//   1. web/workers/perf_profile.js (Chromium navigator.deviceMemory===8 privacy-cap handling)
//   2. web/workers/compile_concurrency_gate.js (deviceMemory===8 + hardwareConcurrency cap scaling)
//   3. web/workers/pipeline_packet_codec.js (emulated mesh-draw VS isRealPack + isMeshDraw telemetry)
// Refs: #2419, #663

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const perfProfileMod = require('../web/workers/perf_profile.js');
const compileGateMod = require('../web/workers/compile_concurrency_gate.js');
const pipelineCodecMod = require('../web/workers/pipeline_packet_codec.js');
const rs = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const { MiB, GiB, AUTO_THRESHOLDS, resolvePerfProfile } = perfProfileMod;
const {
  CompileConcurrencyGate,
  resolveDefaultCompileCap,
  resolveCompileCapPolicy,
  resolveWorkerCompileCap,
  buildPipelineCacheInitOptions,
} = compileGateMod;
const { isSynthesizedMeshDrawVertexShader } = pipelineCodecMod;

function makeRenderKeyBytes({ formatCode = 27, depthFormatCode = 0 } = {}) {
  const key = new Uint8Array(376);
  const v = new DataView(key.buffer);
  if (formatCode !== 0) {
    v.setUint32(20, 1, true); // colorTargetCount = 1
    key.set([formatCode, 0, 0x0f, 0], 24);
  }
  if (depthFormatCode !== 0) {
    key[120] = depthFormatCode;
    key[121] = 1; // depthWriteEnabled
    key[122] = 2; // depthCompare = less
  }
  v.setUint32(160, 1, true); // sampleCount = 1
  return key;
}

function makeRenderPipeline2Packet(id, vsId, fsId, layoutId, keyBytes) {
  const payloadBytes = 16 + keyBytes.byteLength;
  const buf = new Uint8Array(8 + payloadBytes);
  const v = new DataView(buf.buffer);
  v.setUint16(0, rs.V2_OPCODES.CREATE_RENDER_PIPELINE2, true);
  v.setUint32(4, payloadBytes, true);
  v.setUint32(8, id, true);
  v.setUint32(12, vsId, true);
  v.setUint32(16, fsId, true);
  v.setUint32(20, layoutId, true);
  buf.set(keyBytes, 24);
  return buf;
}

function createMockGpu() {
  let nextHandle = 1;
  const device = {
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createRenderPipeline(desc) {
      return { kind: 'GPURenderPipeline', handle: nextHandle++, desc };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc };
    },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, destroy() {} };
    },
    createTexture(desc) {
      return {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        createView: () => ({ kind: 'GPUTextureView', handle: nextHandle++ }),
        destroy() {},
      };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({
      width: 1280,
      height: 720,
      createView: () => ({ kind: 'GPUTextureView' }),
    }),
  };
  return { device, ctx };
}

// ============================================================================
// 1. perf_profile.js: Chromium navigator.deviceMemory === 8 privacy cap
// ============================================================================

test('perf_profile: AUTO_THRESHOLDS sets lowMaxDeviceMemoryGb=4 and deviceMemoryPrivacyCapGb=8', () => {
  assert.equal(AUTO_THRESHOLDS.lowMaxDeviceMemoryGb, 4);
  assert.equal(AUTO_THRESHOLDS.deviceMemoryPrivacyCapGb, 8);
});

test('perf_profile: Chromium desktop reporting deviceMemory=8 resolves high/balanced instead of low', () => {
  // High-end Chrome desktop (32/64/128 GB RAM privacy-capped to 8 GiB, 16-32 threads, discrete GPU, >=2 GiB buffer limit)
  const chromeHighEnd = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 24,
    adapterLimits: {
      maxBufferSize: 2 * GiB,
      maxStorageBufferBindingSize: 1 * GiB,
      maxTextureDimension2D: 16384,
    },
    adapterInfo: { description: 'Desktop Discrete GPU', architecture: 'desktop-discrete' },
  });
  assert.equal(chromeHighEnd.name, 'high');
  assert.equal(chromeHighEnd.shaderCompileConcurrency, 4);
  assert.equal(chromeHighEnd.prewarmMaxInFlight, 4);
  assert.equal(chromeHighEnd.vramBudgetBytes, 6144 * MiB);
  assert.ok(chromeHighEnd.reasons.includes('highSpecHardware'));

  // 16-thread discrete Chrome desktop -> high
  const chrome16Core = resolvePerfProfile({
    preset: 'auto',
    navigator: { deviceMemory: 8, hardwareConcurrency: 16 },
    adapterLimits: { maxBufferSize: 4 * GiB, maxTextureDimension2D: 16384 },
  });
  assert.equal(chrome16Core.name, 'high');
  assert.equal(chrome16Core.shaderCompileConcurrency, 4);

  // Mid-range 8-thread Chrome desktop -> balanced (NOT low!)
  const chromeMidRange = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 8,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 16384 },
    adapterInfo: { description: 'Desktop Discrete GPU' },
  });
  assert.equal(chromeMidRange.name, 'balanced');
  assert.equal(chromeMidRange.shaderCompileConcurrency, 2);
  assert.equal(chromeMidRange.prewarmMaxInFlight, 2);
  assert.equal(chromeMidRange.vramBudgetBytes, 3072 * MiB);
  assert.ok(chromeMidRange.reasons.includes('hardwareConcurrency<=12'));

  // High-core Chrome laptop with integrated GPU -> balanced (not high, not low)
  const chromeIntegrated = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 16,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 16384 },
    adapterInfo: { type: 'integrated', description: 'Integrated GPU' },
  });
  assert.equal(chromeIntegrated.name, 'balanced');
  assert.ok(chromeIntegrated.reasons.includes('lowPowerAdapter'));

  // Chrome desktop with 1 GiB maxBufferSize -> balanced
  const chrome1GiBBuffer = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 16,
    adapterLimits: { maxBufferSize: 1 * GiB, maxTextureDimension2D: 16384 },
  });
  assert.equal(chrome1GiBBuffer.name, 'balanced');
  assert.ok(chrome1GiBBuffer.reasons.includes('maxBufferSize<=1GiB'));

  // Privacy-capped deviceMemory=8 with NO other hardware signals -> balanced safe fallback (not low, not high)
  const chromeMemOnly = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
  });
  assert.equal(chromeMemOnly.name, 'balanced');
  assert.ok(chromeMemOnly.reasons.includes('deviceMemoryGb==8:privacyCapFallback'));
});

test('perf_profile: truly low-RAM (<=4 GB), low-core (<=4), software/WARP, and low WebGPU limits stay low', () => {
  const ram4 = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 4,
    hardwareConcurrency: 16,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 16384 },
  });
  assert.equal(ram4.name, 'low');
  assert.ok(ram4.reasons.includes('deviceMemoryGb<=4'));

  const ram2 = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 2,
    hardwareConcurrency: 8,
  });
  assert.equal(ram2.name, 'low');
  assert.ok(ram2.reasons.includes('deviceMemoryGb<=4'));

  const warp = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 24,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 16384 },
    adapterInfo: { description: 'Microsoft Basic Render Driver (WARP)' },
  });
  assert.equal(warp.name, 'low');
  assert.ok(warp.reasons.includes('softwareAdapter'));

  const lowCores = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 4,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 16384 },
  });
  assert.equal(lowCores.name, 'low');
  assert.ok(lowCores.reasons.includes('hardwareConcurrency<=4'));

  const lowTexLimit = resolvePerfProfile({
    preset: 'auto',
    deviceMemoryGb: 8,
    hardwareConcurrency: 24,
    adapterLimits: { maxBufferSize: 2 * GiB, maxTextureDimension2D: 4096 },
  });
  assert.equal(lowTexLimit.name, 'low');
  assert.ok(lowTexLimit.reasons.includes('maxTextureDimension2D<=4096'));
});

// ============================================================================
// 2. compile_concurrency_gate.js: Chromium deviceMemory===8 compile cap
// ============================================================================

test('compile_concurrency_gate: deviceMemory=8 scales with hardwareConcurrency and keeps 2 strictly for low-RAM/low-core', () => {
  // Truly low-RAM hosts (<= 4 GiB) always clamp to 2
  assert.equal(resolveDefaultCompileCap(2), 2);
  assert.equal(resolveDefaultCompileCap(4), 2);
  assert.equal(resolveDefaultCompileCap(4, 16), 2);
  assert.equal(resolveDefaultCompileCap(4, 32), 2);

  // Chromium privacy-capped deviceMemory === 8
  assert.equal(resolveDefaultCompileCap(8), 4);
  assert.equal(resolveDefaultCompileCap(8, 2), 2);
  assert.equal(resolveDefaultCompileCap(8, 4), 2);
  assert.equal(resolveDefaultCompileCap(8, 6), 4);
  assert.equal(resolveDefaultCompileCap(8, 8), 4);
  assert.equal(resolveDefaultCompileCap(8, 12), 4);
  assert.equal(resolveDefaultCompileCap(8, 16), 4);
  assert.equal(resolveDefaultCompileCap(8, 20), 5);
  assert.equal(resolveDefaultCompileCap(8, 24), 6);
  assert.equal(resolveDefaultCompileCap(8, 32), 6);

  // Unknown RAM respects low-core <= 4 clamp, else defaults to 4
  assert.equal(resolveDefaultCompileCap(null), 4);
  assert.equal(resolveDefaultCompileCap(undefined), 4);
  assert.equal(resolveDefaultCompileCap(null, 4), 2);
  assert.equal(resolveDefaultCompileCap(null, 8), 4);

  // Explicit non-capped RAM tiers
  assert.equal(resolveDefaultCompileCap(16), 2);
  assert.equal(resolveDefaultCompileCap(32), 4);
  assert.equal(resolveDefaultCompileCap(64), 6);

  // resolveCompileCapPolicy + resolveWorkerCompileCap + explicit override precedence
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 16 }),
    { cap: 4, source: 'ram', deviceMemoryGiB: 8 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 24 }),
    { cap: 6, source: 'ram', deviceMemoryGiB: 8 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 4 }),
    { cap: 2, source: 'ram', deviceMemoryGiB: 8 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ navigator: { deviceMemory: 8, hardwareConcurrency: 24 } }),
    { cap: 6, source: 'ram', deviceMemoryGiB: 8 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 24, maxConcurrentCompiles: 2 }),
    { cap: 2, source: 'explicit', deviceMemoryGiB: 8 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 4, hardwareConcurrency: 2, maxConcurrentCompiles: 7 }),
    { cap: 7, source: 'explicit', deviceMemoryGiB: 4 }
  );
  assert.deepEqual(
    resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 16, maxConcurrentCompiles: 0 }),
    { cap: 0, source: 'explicit', deviceMemoryGiB: 8 }
  );

  assert.equal(resolveWorkerCompileCap({ deviceMemory: 8, hardwareConcurrency: 16 }), 4);
  assert.equal(resolveWorkerCompileCap({ deviceMemory: 8, hardwareConcurrency: 24 }), 6);
  assert.equal(resolveWorkerCompileCap({ deviceMemory: 8, hardwareConcurrency: 4 }), 2);
  assert.equal(resolveWorkerCompileCap({ deviceMemory: 4, hardwareConcurrency: 16 }), 2);
  assert.equal(resolveWorkerCompileCap({ deviceMemory: 8, hardwareConcurrency: 24, maxConcurrentCompiles: 3 }), 3);
  assert.equal(resolveWorkerCompileCap({ deviceMemory: null, hardwareConcurrency: 4 }, 4), 2);
  assert.equal(resolveWorkerCompileCap({}, 5), 5);

  const callerOpts = { deviceMemory: 8, hardwareConcurrency: 24, maxConcurrentCompiles: 5 };
  const built = buildPipelineCacheInitOptions(callerOpts, { mockDevice: true });
  assert.equal(built.deviceMemory, 8);
  assert.equal(built.hardwareConcurrency, 24);
  assert.equal(built.maxConcurrentCompiles, 5);
  assert.equal(callerOpts.device, undefined);
});

test('classic Web Worker VM reads Chromium navigator.deviceMemory=8 + hardwareConcurrency cleanly', () => {
  const runInWorkerVm = (navObj) => {
    const sandbox = {
      console,
      Promise,
      Map,
      Set,
      WeakMap,
      WeakSet,
      Float64Array,
      BigInt,
      Math,
      Number,
      Object,
      Array,
      String,
      Boolean,
      Error,
      TypeError,
      RangeError,
      RegExp,
      URLSearchParams,
      navigator: navObj,
    };
    const ctx = vm.createContext(sandbox);
    ctx.globalThis = ctx;
    ctx.self = ctx;
    ctx.importScripts = (...relPaths) => {
      for (const rel of relPaths) {
        const full = path.join(WORKERS_DIR, path.basename(rel));
        vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: path.basename(rel) });
      }
    };
    ctx.importScripts('./perf_profile.js', './compile_concurrency_gate.js');
    return vm.runInContext(
      `(() => {
        const prof = PlayGta6PerfProfile.resolvePerfProfile({ preset: 'auto' });
        const gate = new PlayGta6CompileConcurrencyGate.CompileConcurrencyGate();
        const workerCap = PlayGta6CompileConcurrencyGate.resolveWorkerCompileCap({});
        return {
          profile: prof.name,
          shaderCompileConcurrency: prof.shaderCompileConcurrency,
          prewarmMaxInFlight: prof.prewarmMaxInFlight,
          gateCap: gate.cap,
          gateCapSource: gate.capSource,
          workerCap,
        };
      })()`,
      ctx
    );
  };

  // High-end Chrome desktop (64 GB reported as 8, 24 threads)
  assert.deepEqual({ ...runInWorkerVm({ deviceMemory: 8, hardwareConcurrency: 24 }) }, {
    profile: 'high',
    shaderCompileConcurrency: 4,
    prewarmMaxInFlight: 4,
    gateCap: 6,
    gateCapSource: 'ram',
    workerCap: 6,
  });

  // 8-core Chrome desktop (16/32 GB reported as 8, 8 threads)
  assert.deepEqual({ ...runInWorkerVm({ deviceMemory: 8, hardwareConcurrency: 8 }) }, {
    profile: 'balanced',
    shaderCompileConcurrency: 2,
    prewarmMaxInFlight: 2,
    gateCap: 4,
    gateCapSource: 'ram',
    workerCap: 4,
  });

  // Low-core laptop (8 GB, 4 threads)
  assert.deepEqual({ ...runInWorkerVm({ deviceMemory: 8, hardwareConcurrency: 4 }) }, {
    profile: 'low',
    shaderCompileConcurrency: 1,
    prewarmMaxInFlight: 1,
    gateCap: 2,
    gateCapSource: 'ram',
    workerCap: 2,
  });

  // Low-RAM laptop (4 GB, 8 threads)
  assert.deepEqual({ ...runInWorkerVm({ deviceMemory: 4, hardwareConcurrency: 8 }) }, {
    profile: 'low',
    shaderCompileConcurrency: 1,
    prewarmMaxInFlight: 1,
    gateCap: 2,
    gateCapSource: 'ram',
    workerCap: 2,
  });
});

// ============================================================================
// 3. pipeline_packet_codec.js: Emulated mesh-draw VS isRealPack & isMeshDraw
// ============================================================================

const SYNTHESIZED_MESH_DRAW_VS_WGSL = `struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) a0: vec4<f32>,
}
@group(3) @binding(0) var<storage, read> ms_out: array<u32>;
const RECORD_WORDS: u32 = 1284u;
const MAX_VERTICES: u32 = 64u;
const MAX_PRIMITIVES: u32 = 126u;
const VERTEX_WORDS: u32 = 8u;
const INDEX_BASE: u32 = 516u;
fn load4(w: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(ms_out[w], ms_out[w + 1u], ms_out[w + 2u], ms_out[w + 3u]));
}
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var o: VsOut;
    o.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    o.a0 = load4(0u);
    return o;
}`;

const RUNTIME_BLIT_VS_WGSL = `struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> BlitOut {
    var o: BlitOut;
    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.uv = vec2<f32>(0.0, 0.0);
    return o;
}`;

const RUNTIME_BLIT_FS_WGSL = `@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv, 0.0, 1.0);
}`;

const PACK_VS_WGSL = `@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}`;

const PACK_FS_WGSL = `@fragment
fn fs_main(@location(0) a0: vec4<f32>) -> @location(0) vec4<f32> {
    return a0;
}`;

const FALLBACK_FS_WGSL = `@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}`;

test('pipeline_packet_codec: isSynthesizedMeshDrawVertexShader distinguishes mesh-draw VS from blit/fallback/pack VS', () => {
  assert.equal(
    isSynthesizedMeshDrawVertexShader({ source: 'inline', code: SYNTHESIZED_MESH_DRAW_VS_WGSL }),
    true
  );
  assert.equal(
    isSynthesizedMeshDrawVertexShader({
      source: 'inline',
      code: '// compacted stub',
      _interstageCode: SYNTHESIZED_MESH_DRAW_VS_WGSL,
    }),
    true
  );
  assert.equal(
    isSynthesizedMeshDrawVertexShader({ source: 'inline', code: RUNTIME_BLIT_VS_WGSL, isMeshDraw: true }),
    true
  );
  assert.equal(
    isSynthesizedMeshDrawVertexShader({ source: 'inline', code: RUNTIME_BLIT_VS_WGSL }),
    false
  );
  assert.equal(
    isSynthesizedMeshDrawVertexShader({ source: 'builtin', code: SYNTHESIZED_MESH_DRAW_VS_WGSL }),
    false
  );
  assert.equal(
    isSynthesizedMeshDrawVertexShader({ source: 'pack', code: PACK_VS_WGSL }),
    false
  );
  assert.equal(isSynthesizedMeshDrawVertexShader(null), false);
});

test('pipeline_packet_codec: CreateRenderPipeline2 marks real mesh-draw pipelines isRealPack+isMeshDraw while keeping blit/fallback false', () => {
  const gpu = createMockGpu();
  const diagPipelines = new Map();
  const standaloneProcessor = {
    device: gpu.device,
    ctx: gpu.ctx,
    shaderModules: new Map([
      [1, { module: gpu.device.createShaderModule({ code: SYNTHESIZED_MESH_DRAW_VS_WGSL }), code: SYNTHESIZED_MESH_DRAW_VS_WGSL, source: 'inline' }],
      [2, { module: gpu.device.createShaderModule({ code: PACK_FS_WGSL }), code: PACK_FS_WGSL, source: 'pack', hashHex: '0x1111222233334444' }],
      [3, { module: gpu.device.createShaderModule({ code: RUNTIME_BLIT_VS_WGSL }), code: RUNTIME_BLIT_VS_WGSL, source: 'inline' }],
      [4, { module: gpu.device.createShaderModule({ code: RUNTIME_BLIT_FS_WGSL }), code: RUNTIME_BLIT_FS_WGSL, source: 'inline' }],
      [5, { module: gpu.device.createShaderModule({ code: FALLBACK_FS_WGSL }), code: FALLBACK_FS_WGSL, source: 'fallback' }],
      [6, { module: gpu.device.createShaderModule({ code: FALLBACK_FS_WGSL }), code: FALLBACK_FS_WGSL, source: 'builtin' }],
      [7, { module: gpu.device.createShaderModule({ code: PACK_VS_WGSL }), code: PACK_VS_WGSL, source: 'pack', hashHex: '0x5555666677778888' }],
    ]),
    pipelines: new Map(),
    computePipelines: new Map(),
    buffers: new Map(),
    textures: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    _pipelineMeta: new Map(),
    _passCommands: [],
    _diagnosticsTracker: {
      recordRenderPipeline(id, info) {
        diagPipelines.set(id, info);
      },
    },
  };

  const handler = new rs.RenderStatePackets(standaloneProcessor);
  const dispatchRaw = (pkt) => {
    const view = new DataView(pkt.buffer, pkt.byteOffset, pkt.byteLength);
    return handler.handlePacket(view.getUint16(0, true), view, 8, view.getUint32(4, true));
  };

  const colorKey = makeRenderKeyBytes({ formatCode: 27 });
  const depthOnlyKey = makeRenderKeyBytes({ formatCode: 0, depthFormatCode: 32 });

  // 100: Mesh-draw VS (inline) + real pack FS -> isRealPack: true, isMeshDraw: true
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(100, 1, 2, 0, colorKey)), true);
  // 101: Depth-only mesh-draw VS (inline, fsId === 0) -> isRealPack: true, isMeshDraw: true
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(101, 1, 0, 0, depthOnlyKey)), true);
  // 102: Mesh-draw VS + fallback FS -> isRealPack: false, isMeshDraw: true
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(102, 1, 5, 0, colorKey)), true);
  // 103: Mesh-draw VS + builtin FS -> isRealPack: false, isMeshDraw: true, isFallback: true
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(103, 1, 6, 0, colorKey)), true);
  // 104: Runtime blit/present inline VS + inline FS -> isRealPack: false, isMeshDraw: false
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(104, 3, 4, 0, colorKey)), true);
  // 105: Runtime inline VS (non-mesh) + depth-only -> isRealPack: false, isMeshDraw: false
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(105, 3, 0, 0, depthOnlyKey)), true);
  // 106: Regular pack VS + pack FS -> isRealPack: true, isMeshDraw omitted on meta / false on diag
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(106, 7, 2, 0, colorKey)), true);

  assert.equal(handler.stats.errors, 0, handler.lastError);

  // Verify _pipelineMeta
  assert.equal(standaloneProcessor._pipelineMeta.get(100).isRealPack, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(100).isMeshDraw, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(100).isFallback, false);

  assert.equal(standaloneProcessor._pipelineMeta.get(101).isRealPack, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(101).isMeshDraw, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(101).isFallback, false);

  assert.equal(standaloneProcessor._pipelineMeta.get(102).isRealPack, false);
  assert.equal(standaloneProcessor._pipelineMeta.get(102).isMeshDraw, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(102).usesFallbackShader, true);

  assert.equal(standaloneProcessor._pipelineMeta.get(103).isRealPack, false);
  assert.equal(standaloneProcessor._pipelineMeta.get(103).isMeshDraw, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(103).isFallback, true);

  assert.equal(standaloneProcessor._pipelineMeta.get(104).isRealPack, false);
  assert.equal(standaloneProcessor._pipelineMeta.get(104).isMeshDraw, undefined);

  assert.equal(standaloneProcessor._pipelineMeta.get(105).isRealPack, false);
  assert.equal(standaloneProcessor._pipelineMeta.get(105).isMeshDraw, undefined);

  assert.equal(standaloneProcessor._pipelineMeta.get(106).isRealPack, true);
  assert.equal(standaloneProcessor._pipelineMeta.get(106).isMeshDraw, undefined);

  // Verify diagnostics tracker receives isRealPack + isMeshDraw
  assert.equal(diagPipelines.get(100).isRealPack, true);
  assert.equal(diagPipelines.get(100).isMeshDraw, true);
  assert.equal(diagPipelines.get(101).isRealPack, true);
  assert.equal(diagPipelines.get(101).isMeshDraw, true);
  assert.equal(diagPipelines.get(102).isRealPack, false);
  assert.equal(diagPipelines.get(102).isMeshDraw, true);
  assert.equal(diagPipelines.get(104).isRealPack, false);
  assert.equal(diagPipelines.get(104).isMeshDraw, false);
  assert.equal(diagPipelines.get(106).isRealPack, true);
  assert.equal(diagPipelines.get(106).isMeshDraw, false);
});

test('WgpuCommandProcessor counts emulated mesh-draw pipeline draws in realPackDrawCount and excludes runtime blit draws', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = rs.installRenderStatePackets(proc);

  proc.shaderModules.set(1, {
    module: gpu.device.createShaderModule({ code: SYNTHESIZED_MESH_DRAW_VS_WGSL }),
    code: SYNTHESIZED_MESH_DRAW_VS_WGSL,
    source: 'inline',
  });
  proc.shaderModules.set(2, {
    module: gpu.device.createShaderModule({ code: PACK_FS_WGSL }),
    code: PACK_FS_WGSL,
    source: 'pack',
  });
  proc.shaderModules.set(3, {
    module: gpu.device.createShaderModule({ code: RUNTIME_BLIT_VS_WGSL }),
    code: RUNTIME_BLIT_VS_WGSL,
    source: 'inline',
  });
  proc.shaderModules.set(4, {
    module: gpu.device.createShaderModule({ code: RUNTIME_BLIT_FS_WGSL }),
    code: RUNTIME_BLIT_FS_WGSL,
    source: 'inline',
  });

  const colorKey = makeRenderKeyBytes({ formatCode: 27 });
  const dispatchRaw = (pkt) => {
    const view = new DataView(pkt.buffer, pkt.byteOffset, pkt.byteLength);
    return handler.handlePacket(view.getUint16(0, true), view, 8, view.getUint32(4, true));
  };

  assert.equal(dispatchRaw(makeRenderPipeline2Packet(200, 1, 2, 0, colorKey)), true);
  assert.equal(dispatchRaw(makeRenderPipeline2Packet(201, 3, 4, 0, colorKey)), true);

  // Emit a frame with 2 draws on mesh-draw PSO 200 and 1 draw on runtime blit PSO 201
  const packets = [];
  const pushPkt = (opcode, payload = new Uint8Array(0)) => {
    const buf = new Uint8Array(8 + payload.byteLength);
    const v = new DataView(buf.buffer);
    v.setUint16(0, opcode, true);
    v.setUint32(4, payload.byteLength, true);
    buf.set(payload, 8);
    packets.push(buf);
  };
  const u32Payload = (...nums) => {
    const buf = new Uint8Array(nums.length * 4);
    const v = new DataView(buf.buffer);
    nums.forEach((n, i) => v.setUint32(i * 4, n, true));
    return buf;
  };

  pushPkt(OPCODES.BEGIN_FRAME);
  pushPkt(OPCODES.SET_PIPELINE, u32Payload(200));
  pushPkt(OPCODES.DRAW, u32Payload(3, 1, 0, 0));
  pushPkt(OPCODES.DRAW, u32Payload(6, 1, 0, 0));
  pushPkt(OPCODES.SET_PIPELINE, u32Payload(201));
  pushPkt(OPCODES.DRAW, u32Payload(3, 1, 0, 0));
  pushPkt(OPCODES.PRESENT);

  const totalLen = packets.reduce((s, p) => s + p.byteLength, 0);
  const stream = new Uint8Array(totalLen);
  let off = 0;
  for (const p of packets) {
    stream.set(p, off);
    off += p.byteLength;
  }

  proc.executeCommandBuffer(stream);
  const stats = proc.getStats();
  assert.equal(stats.realPackDrawCount, 2, 'only the 2 mesh-draw real-pack draws should count in realPackDrawCount');
  assert.equal(stats.fallbackDrawCount, 0);
  assert.equal(stats.validationErrorCount, 0);
  proc.destroy();
});
