import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const perfHelpers = require('../web/workers/wgpu_pass_perf_helpers.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, SWAPCHAIN_TEXTURE_ID } = require('../web/workers/render_state_packets.js');

function makePacket(opcode, payloadBytes, writeFn) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writeFn) writeFn(view, 8);
  return new Uint8Array(buf);
}

function u32Packet(opcode, words) {
  return makePacket(opcode, words.length * 4, (v, o) => {
    for (let i = 0; i < words.length; i += 1) v.setUint32(o + i * 4, words[i] >>> 0, true);
  });
}

function concat(...chunks) {
  const total = chunks.reduce((s, c) => s + c.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out;
}

function createMockGpu() {
  let nextHandle = 1;
  const submits = [];
  const dispatches = [];
  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxVertexBuffers: 8,
    },
    createBuffer(desc) { return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroy() {} }; },
    createTexture(desc) { return { handle: nextHandle++, width: desc.size?.width ?? 64, height: desc.size?.height ?? 64, format: desc.format, usage: desc.usage, createView() { return { handle: nextHandle++ }; }, destroy() {} }; },
    createSampler() { return { handle: nextHandle++ }; },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { handle: nextHandle++, desc }; },
    createRenderPipeline(desc) { return { handle: nextHandle++, desc }; },
    createComputePipeline(desc) { return { handle: nextHandle++, desc }; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { dispatches.push([x, y, z]); },
            end() {},
          };
        },
        finish() { return { handle: nextHandle++ }; },
      };
    },
    queue: {
      _noRetainSubmitList: true,
      submit(cbs) { submits.push(cbs.slice()); },
      writeBuffer() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() { return { width: 1280, height: 720, format: 'bgra8unorm', createView() { return { handle: nextHandle++ }; } }; },
  };
  return { device, ctx, submits, dispatches };
}

test('isProcessorColdCompileActive ignores stale/parked _pendingRangedPipelines and activates only on active compiles', () => {
  // Stale parked entries in _pendingRangedPipelines (and idle asyncPipelineCache) MUST NOT pin to COLD.
  const warmWithParked = {
    _activeRangedShaderCompiles: 0,
    _rangedShaderCompilesInFlight: 0,
    _rangedShaderCompileQueue: [],
    _pendingRangedPipelines: new Map([[101, { id: 101, shaderIds: [5] }], [102, { id: 102, shaderIds: [6] }]]),
    _inFlightRangedShaders: new Map([[5, { id: 5 }]]),
    asyncPipelineCache: { _inFlight: 0, _queue: [], getPendingCount: () => 0 },
  };
  assert.equal(perfHelpers.isProcessorColdCompileActive(warmWithParked), false);
  const warmLimits = perfHelpers.resolveAdaptiveSubmitChunkLimits(warmWithParked);
  assert.equal(warmLimits.isCold, false);
  assert.equal(warmLimits.maxPasses, perfHelpers.WARM_SUBMIT_CHUNK_MAX_PASSES);
  assert.equal(warmLimits.maxDispatches, perfHelpers.WARM_SUBMIT_CHUNK_MAX_DISPATCHES);
  assert.equal(warmLimits.maxDraws, perfHelpers.WARM_SUBMIT_CHUNK_MAX_DRAWS);
  assert.equal(warmLimits.maxDispatchesPerComputePass, perfHelpers.WARM_MAX_DISPATCHES_PER_COMPUTE_PASS);

  // Active compilation sources MUST return COLD.
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _activeRangedShaderCompiles: 1 }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _rangedShaderCompilesInFlight: 1 }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _rangedShaderCompileQueue: [{}] }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ asyncPipelineCache: { _inFlight: 1, _queue: [] } }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ asyncPipelineCache: { _inFlight: 0, _queue: [{}] } }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ asyncPipelineCache: { _inFlight: 0, _queue: [], getPendingCount: () => 2 } }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _forceColdSubmitChunks: true }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _deviceRecovering: true }), true);
  assert.equal(perfHelpers.isProcessorColdCompileActive({ _gpuBreadcrumbs: {} }), true);

  const coldLimits = perfHelpers.resolveAdaptiveSubmitChunkLimits({ _rangedShaderCompilesInFlight: 1 });
  assert.equal(coldLimits.isCold, true);
  assert.equal(coldLimits.maxPasses, perfHelpers.COLD_SUBMIT_CHUNK_MAX_PASSES);
  assert.equal(coldLimits.maxDispatches, perfHelpers.COLD_SUBMIT_CHUNK_MAX_DISPATCHES);
  assert.equal(coldLimits.maxDraws, perfHelpers.COLD_SUBMIT_CHUNK_MAX_DRAWS);
});

test('End-to-end warm frame with parked _pendingRangedPipelines batches 200 dispatches into 1 submit (not stuck COLD)', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);
  // Simulate a parked/unused ranged pipeline left in the Map while no compile is running.
  proc._pendingRangedPipelines.set(9999, { id: 9999, kind: 'render2', shaderIds: [8888] });

  const cs = '@group(0) @binding(0) var<storage, read_write> b: array<u32>; @compute @workgroup_size(1) fn cs_main() { b[0] = b[0] + 1u; }';
  const csBytes = new TextEncoder().encode(cs);
  const csPad = (csBytes.byteLength + 3) & ~3;
  const parts = [
    makePacket(OPCODES.CREATE_BUFFER, 16, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 0x80 | 0x0c, true); v.setBigUint64(o + 8, 256n, true); }),
    makePacket(OPCODES.CREATE_SHADER_MODULE, 16 + csPad, (v, o) => {
      v.setUint32(o, 10, true); v.setUint32(o + 4, 2, true); v.setUint32(o + 8, csBytes.byteLength, true);
      new Uint8Array(v.buffer, o + 16, csBytes.byteLength).set(csBytes);
    }),
    makePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + 24, (v, o) => {
      v.setUint32(o, 20, true); v.setUint32(o + 4, 1, true);
      v.setUint32(o + 24, 0, true); v.setUint32(o + 28, 4, true);
      v.setUint8(o + 32, 0); v.setUint8(o + 33, 1);
    }),
    makePacket(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + 4, (v, o) => {
      v.setUint32(o, 21, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 24, 20, true);
    }),
    u32Packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, [22, 10, 21, 0, 0, 0, 0, 0]),
    makePacket(V2_OPCODES.CREATE_BIND_GROUP2, 16 + 48, (v, o) => {
      v.setUint32(o, 23, true); v.setUint32(o + 4, 20, true); v.setUint32(o + 8, 1, true);
      v.setUint32(o + 16, 0, true); v.setUint32(o + 20, 0, true); v.setUint32(o + 24, 1, true);
      v.setBigUint64(o + 32, 0n, true); v.setBigUint64(o + 40, 256n, true);
    }),
    makePacket(OPCODES.BEGIN_FRAME, 0),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(V2_OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
  ];
  for (let i = 1; i <= 200; i += 1) parts.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]));
  parts.push(makePacket(OPCODES.PRESENT, 0));

  proc.executeCommandBuffer(concat(...parts));
  assert.equal(gpu.dispatches.length, 200);
  assert.equal(gpu.submits.length, 1, 'parked _pendingRangedPipelines must NOT force COLD 64-dispatch chunk splits');
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 0);
  proc.destroy();
});

test('shouldFlushSubmitChunkAtPassBoundary strides getNowMs() by power-of-two pass count and checks immediately for maxEncodeMs<=4, breadcrumbs, or count hits', () => {
  let nowCalls = 0;
  let fakeNow = 1000;
  const proc = {
    _getNowMs() { nowCalls += 1; return fakeNow; },
    _activeRangedShaderCompiles: 0,
    _rangedShaderCompileQueue: [],
  };
  const scratch = {};
  const ps = { chunkPassCount: 0, chunkDispatchCount: 0, chunkDrawCount: 0, chunkStartMs: 1000 };

  // Passes 1..24 with stride=8: clock only checked on passes 8, 16, 24 (3 calls total instead of 24!).
  for (let p = 1; p <= 24; p += 1) {
    ps.chunkPassCount = p;
    assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), false);
  }
  assert.equal(nowCalls, 3, 'stride=8 checks clock only on passes 8, 16, 24');

  // Elapsed >= 250 ms triggers on pass 32 (next stride boundary), not pass 25.
  fakeNow = 1300;
  ps.chunkPassCount = 25;
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), false);
  assert.equal(nowCalls, 3);
  ps.chunkPassCount = 32;
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), true);
  assert.equal(nowCalls, 4);

  // maxEncodeMs <= 4 checks immediately even on pass 1!
  proc._submitChunkMaxEncodeMs = 4;
  ps.chunkPassCount = 1;
  fakeNow = 1005;
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), true);
  assert.equal(nowCalls, 5);
  proc._submitChunkMaxEncodeMs = undefined;

  // Breadcrumb mode checks immediately even on pass 1!
  proc._gpuBreadcrumbs = { markPassSubmit() {} };
  ps.chunkPassCount = 1;
  fakeNow = 1300;
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), true);
  assert.equal(nowCalls, 6);
  proc._gpuBreadcrumbs = null;

  // Count threshold hit returns true immediately WITHOUT calling getNowMs().
  ps.chunkPassCount = perfHelpers.WARM_SUBMIT_CHUNK_MAX_PASSES;
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(proc, ps, scratch, false, 8), true);
  assert.equal(nowCalls, 6, 'count-threshold flush does not need a clock read');
});

test('End-to-end endPresentActivePass() strides _getNowMs() across 64 render passes', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
    gpuStallWarnMs: 0,
  });
  installRenderStatePackets(proc);

  let nowCalls = 0;
  let fakeNow = 500;
  proc._getNowMs = () => { nowCalls += 1; return fakeNow; };

  const beginRp = makePacket(V2_OPCODES.BEGIN_RENDER_PASS, 368, (v, o) => {
    v.setUint32(o, 1, true);
    v.setUint32(o + 8, SWAPCHAIN_TEXTURE_ID, true);
    v.setUint8(o + 12, 1);
    v.setUint8(o + 13, 0);
  });
  const endRp = makePacket(V2_OPCODES.END_RENDER_PASS, 0);
  const parts = [makePacket(OPCODES.BEGIN_FRAME, 0)];
  for (let i = 0; i < 64; i += 1) {
    parts.push(beginRp, endRp);
  }
  parts.push(makePacket(OPCODES.PRESENT, 0));

  proc.executeCommandBuffer(concat(...parts));
  // 1 initial chunkStartMs at flushPresent start + 64 / 8 = 8 strided checks (+ a couple lifecycle timestamps),
  // far fewer than 64 per-pass calls!
  assert.ok(nowCalls <= 16, `expected strided _getNowMs() calls <= 16 across 64 passes, got ${nowCalls}`);
  assert.equal(gpu.submits.length, 1);
  proc.destroy();
});

test('wgpu_pass_perf_helpers.js & wgpu_pass_alias_reopen_ops.js support classic Web Worker double importScripts', () => {
  const sandbox = {
    console,
    ArrayBuffer, SharedArrayBuffer, DataView,
    Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, Float64Array, BigUint64Array, BigInt,
    Map, Set, WeakMap, WeakSet, Symbol, TextEncoder, TextDecoder, URL, performance, setTimeout, clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };
  ctx.importScripts('./wgpu_pass_perf_helpers.js', './wgpu_pass_alias_reopen_ops.js');
  ctx.importScripts('./wgpu_pass_perf_helpers.js', './wgpu_pass_alias_reopen_ops.js');
  assert.equal(ctx.PlayGta6WgpuPassPerfHelpers.DEFAULT_SUBMIT_CHUNK_CLOCK_STRIDE, 8);
  assert.equal(typeof ctx.PlayGta6WgpuPassAliasReopenOps.installWgpuPassAliasReopenOps, 'function');
});
