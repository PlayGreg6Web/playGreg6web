// Tests for PR Z2:
// 1. Dead-code fix for present_pipeline_wait.js on ABI v2 via wgpu_pass_flush_preflight.js
//    (render swapchain/offscreen + compute + peek-ahead + auto-layout refresh).
// 2. Triple-bounded TDR-safe default sync-resolve (<= 48 KiB/pipeline, <= 4/frame [2 during
//    blocking readbacks, 0 after device recovery], <= 128 KiB/frame, <= 12 ms), ?pipelineWaitMs=0
//    opt-out, and explicit ?pipelineWaitMs=X overrides via wgpu_worker_init + app_bootstrap.
// 3. Pass-compat variant DEMAND promotion in wgpu_pass_draw_ops.js (promoting "pass-compat:<variantKey>"
//    rather than the already-ready numeric base pipelineId).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
  OPCODES,
} = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const {
  PresentPipelineWait,
  installForWorker,
  DEFAULT_MAX_WGSL_BYTES,
  DEFAULT_SAFE_WAIT_MS,
  DEFAULT_SAFE_MAX_WGSL_BYTES,
  DEFAULT_MAX_SYNC_COMPILES_PER_FRAME,
  DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES,
  DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME,
} = require('../web/workers/present_pipeline_wait.js');

function createMockGpu({ async = true } = {}) {
  const calls = [];
  const passCalls = [];
  const asyncCompiles = [];
  let nextHandle = 1;
  const obj = (kind, extra = {}) => ({ kind, handle: nextHandle++, ...extra });
  const swapchainView = obj('GPUTextureView');
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => swapchainView }),
  };
  const makePass = (kind) => {
    const record = (op, args) => passCalls.push({ pass: kind, op, args });
    return {
      setPipeline: (p) => record('setPipeline', [p]),
      setBindGroup: (...a) => record('setBindGroup', a),
      setVertexBuffer: (...a) => record('setVertexBuffer', a),
      setIndexBuffer: (...a) => record('setIndexBuffer', a),
      setViewport: (...a) => record('setViewport', a),
      setScissorRect: (...a) => record('setScissorRect', a),
      draw: (...a) => record('draw', a),
      drawIndexed: (...a) => record('drawIndexed', a),
      dispatchWorkgroups: (...a) => record('dispatchWorkgroups', a),
      end: () => record('end', []),
    };
  };
  const pipelineFor = (kind, desc) =>
    obj(kind, { desc, getBindGroupLayout: (i) => obj('GPUBindGroupLayout', { autoFor: i }) });
  const device = {
    features: new Set(),
    limits: {},
    lost: new Promise(() => {}),
    addEventListener() {},
    removeEventListener() {},
    createBuffer: (desc) => obj('GPUBuffer', { size: desc.size, usage: desc.usage, destroy() {} }),
    createShaderModule: (desc) => obj('GPUShaderModule', { code: desc.code }),
    createTexture: (desc) => obj('GPUTexture', { desc, format: desc.format, createView: () => obj('GPUTextureView'), destroy() {} }),
    createSampler: (desc) => obj('GPUSampler', { desc }),
    createBindGroupLayout: (desc) => obj('GPUBindGroupLayout', { desc }),
    createPipelineLayout: (desc) => obj('GPUPipelineLayout', { desc }),
    createBindGroup: (desc) => obj('GPUBindGroup', { desc }),
    createRenderPipeline(desc) {
      calls.push({ op: 'createRenderPipeline', desc });
      return pipelineFor('GPURenderPipeline', desc);
    },
    createComputePipeline(desc) {
      calls.push({ op: 'createComputePipeline', desc });
      return pipelineFor('GPUComputePipeline', desc);
    },
    createCommandEncoder: () => ({
      beginRenderPass(desc) {
        passCalls.push({ pass: 'render', op: 'beginRenderPass', args: [desc] });
        return makePass('render');
      },
      beginComputePass() {
        passCalls.push({ pass: 'compute', op: 'beginComputePass', args: [] });
        return makePass('compute');
      },
      finish: () => obj('GPUCommandBuffer'),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  if (async) {
    const makeAsync = (kind, gpuKind) => (desc) =>
      new Promise((resolve, reject) => {
        const entry = {
          kind,
          desc,
          pipeline: null,
          resolve() {
            entry.pipeline = pipelineFor(gpuKind, desc);
            resolve(entry.pipeline);
          },
          reject(message = 'GPUValidationError: pipeline layout mismatch') {
            reject(new Error(message));
          },
        };
        asyncCompiles.push(entry);
      });
    device.createRenderPipelineAsync = makeAsync('render', 'GPURenderPipeline');
    device.createComputePipelineAsync = makeAsync('compute', 'GPUComputePipeline');
  }
  return { device, ctx, calls, passCalls, asyncCompiles, swapchainView };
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
  renderPipeline2(id, vs, fs, layoutId = 0, formatCode = 27 /* bgra8unorm */) {
    const payload = new Uint8Array(392);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, vs, true);
    view.setUint32(8, fs, true);
    view.setUint32(12, layoutId, true);
    view.setUint32(16 + 20, 1, true);
    payload.set([formatCode, 0, 0xf, 0], 16 + 24);
    view.setUint32(16 + 160, 1, true);
    return this.packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
  }
  computePipeline2(id, cs, layoutId = 0) {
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
    let offset = 0;
    for (const p of this.parts) {
      out.set(p, offset);
      offset += p.byteLength;
    }
    return out;
  }
}

const VS_WGSL = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
const FS_WGSL = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const CS_WGSL = '@compute @workgroup_size(1) fn cs_main() {}';

const drawFrame = (pipelineId) =>
  new Stream()
    .packet(OPCODES.BEGIN_FRAME)
    .u32s(OPCODES.SET_PIPELINE, [pipelineId])
    .u32s(OPCODES.DRAW, [3, 1, 0, 0])
    .packet(OPCODES.PRESENT)
    .bytes();

const dispatchFrame = (pipelineId) =>
  new Stream()
    .packet(OPCODES.BEGIN_FRAME)
    .u32s(OPCODES.SET_COMPUTE_PIPELINE, [pipelineId])
    .u32s(OPCODES.DISPATCH_COMPUTE, [2, 1, 1])
    .packet(OPCODES.PRESENT)
    .bytes();

function makeProcessor(gpu, options = {}) {
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    logger: null,
    ...options,
  });
  const handler = installRenderStatePackets(processor);
  return { processor, handler };
}

const opsOf = (gpu, op) => gpu.passCalls.filter((c) => c.op === op);

test('ABI v2 preflight: pending swapchain render pipeline resolves before strip -> 0 skips & draws frame 1', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  installForWorker(processor, undefined, undefined);

  processor.executeCommandBuffer(
    new Stream().shader(1, 0, VS_WGSL).shader(2, 1, FS_WGSL).renderPipeline2(10, 1, 2, 0).bytes()
  );
  assert.equal(handler.isAsyncPipelinePending(10, false), true);
  assert.equal(gpu.calls.filter((c) => c.op === 'createRenderPipeline').length, 0);

  processor.executeCommandBuffer(drawFrame(10));

  assert.equal(gpu.calls.filter((c) => c.op === 'createRenderPipeline').length, 1, 'resolved synchronously in preflight');
  assert.equal(opsOf(gpu, 'draw').length, 1, 'draw executes on same frame with 0 skips');
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  assert.equal(processor._presentPipelineWait.stats.preflightReady, 1);
  assert.equal(processor._presentPipelineWait.stats.ready, 1);
  assert.equal(processor.validationErrorCount, 0);
});

test('ABI v2 preflight: explicit ?pipelineWaitMs=X (swapchain-only) skips offscreen render pass, resolves swapchain pass', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  installForWorker(processor, 50, false);
  assert.equal(processor._presentPipelineWait.allPasses, false);

  processor.executeCommandBuffer(
    new Stream()
      .shader(1, 0, VS_WGSL)
      .shader(2, 1, FS_WGSL)
      .renderPipeline2(10, 1, 2, 0)
      .renderPipeline2(11, 1, 2, 0)
      .bytes()
  );

  // Build an explicit offscreen beginRenderPass + setPipeline(10) + draw + endRenderPass, then swapchain setPipeline(11) + draw.
  const offTex = gpu.device.createTexture({ format: 'bgra8unorm' });
  const offView = offTex.createView();
  processor.executeCommandBuffer(new Stream().packet(OPCODES.BEGIN_FRAME).bytes());
  processor._passCommands.push({
    type: 'renderState',
    _rsPassOp: 'beginRenderPass',
    _targetIsSwapchain: false,
    run(ctl) {
      ctl.beginRenderPass({ colorAttachments: [{ view: offView, loadOp: 'clear', storeOp: 'store' }] });
    },
  });
  processor.executeCommandBuffer(
    new Stream().u32s(OPCODES.SET_PIPELINE, [10]).u32s(OPCODES.DRAW, [3, 1, 0, 0]).bytes()
  );
  processor._passCommands.push({
    type: 'renderState',
    _rsPassOp: 'endRenderPass',
    run(ctl) {
      ctl.endPass();
    },
  });
  processor.executeCommandBuffer(
    new Stream()
      .u32s(OPCODES.SET_PIPELINE, [11])
      .u32s(OPCODES.DRAW, [3, 1, 0, 0])
      .packet(OPCODES.PRESENT)
      .bytes()
  );

  assert.equal(handler.isAsyncPipelinePending(10, false), true, 'offscreen pipeline stays pending in swapchain-only mode');
  assert.equal(handler.isAsyncPipelinePending(11, false), false, 'swapchain pipeline resolved in preflight');
  assert.equal(opsOf(gpu, 'draw').length, 1);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 1);
  assert.equal(processor._presentPipelineWait.stats.preflightReady, 1);
});

test('ABI v2 preflight: pending compute pipeline resolves in default-safe mode -> 0 skips & dispatches frame 1', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  installForWorker(processor, undefined, undefined);

  processor.executeCommandBuffer(
    new Stream().shader(3, 2, CS_WGSL).computePipeline2(30, 3, 0).bytes()
  );
  assert.equal(handler.isAsyncPipelinePending(30, true), true);

  processor.executeCommandBuffer(dispatchFrame(30));

  assert.equal(gpu.calls.filter((c) => c.op === 'createComputePipeline').length, 1);
  assert.deepEqual(opsOf(gpu, 'dispatchWorkgroups').map((c) => c.args), [[2, 1, 1]]);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  assert.equal(processor._presentPipelineWait.stats.computeReady, 1);
  assert.equal(processor._presentPipelineWait.stats.preflightReady, 1);
});

test('ABI v2 preflight peek-ahead: unused setPipeline / setComputePipeline without draw/dispatch does not sync-compile', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  installForWorker(processor, undefined, undefined);

  processor.executeCommandBuffer(
    new Stream()
      .shader(1, 0, VS_WGSL)
      .shader(2, 1, FS_WGSL)
      .shader(3, 2, CS_WGSL)
      .renderPipeline2(10, 1, 2, 0)
      .renderPipeline2(11, 1, 2, 0)
      .computePipeline2(30, 3, 0)
      .bytes()
  );

  // Set 10, immediately override with 11 (no draw for 10), draw 11, then set compute 30 with no dispatch.
  processor.executeCommandBuffer(
    new Stream()
      .packet(OPCODES.BEGIN_FRAME)
      .u32s(OPCODES.SET_PIPELINE, [10])
      .u32s(OPCODES.SET_PIPELINE, [11])
      .u32s(OPCODES.DRAW, [3, 1, 0, 0])
      .u32s(OPCODES.SET_COMPUTE_PIPELINE, [30])
      .packet(OPCODES.PRESENT)
      .bytes()
  );

  assert.equal(handler.isAsyncPipelinePending(10, false), true, 'unused render pipeline 10 was not sync-compiled');
  assert.equal(handler.isAsyncPipelinePending(11, false), false, 'drawn render pipeline 11 was sync-compiled');
  assert.equal(handler.isAsyncPipelinePending(30, true), true, 'unused compute pipeline 30 was not sync-compiled');
  assert.equal(gpu.calls.filter((c) => c.op === 'createRenderPipeline').length, 1);
  assert.equal(gpu.calls.filter((c) => c.op === 'createComputePipeline').length, 0);
});

test('triple-bounded TDR-safe caps: compile count (4 normal, 2 during blocking readback), WGSL per-pipeline (48 KiB) & per-frame (128 KiB), mega, recovery', () => {
  const clock = { t: 0 };
  const resolved = [];
  const entries = new Map();
  const proc = {
    frameCount: 1,
    _deviceGeneration: 0,
    _inFlightReadbackMaps: 0,
    _inFlightBlockingReadbackMaps: 0,
    pipelines: new Map(),
    computePipelines: new Map(),
    _pendingRangedPipelines: new Map(),
    asyncPipelineCache: { _entries: entries },
    _getRenderStateExtension: () => ({
      resolveAsyncPipelineNow(kind, id) {
        resolved.push([kind, id]);
        clock.t += 1;
        if (kind === 'compute') proc.computePipelines.set(id, { id });
        else proc.pipelines.set(id, { id });
        return 'ready';
      },
    }),
  };

  const wait = installForWorker(proc, undefined, undefined);
  assert.equal(wait.budgetMs, DEFAULT_SAFE_WAIT_MS);
  assert.equal(wait.maxWgslBytes, DEFAULT_SAFE_MAX_WGSL_BYTES);
  assert.equal(wait.maxSyncCompilesPerFrame, DEFAULT_MAX_SYNC_COMPILES_PER_FRAME);
  assert.equal(wait.blockingReadbackMaxSyncCompiles, DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES);
  assert.equal(wait.maxSyncWgslBytesPerFrame, DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME);
  wait._now = () => clock.t;

  // 1. Mega shader & >48 KiB shader are skipped without consuming compile budget.
  entries.set(100, { job: { wgslBytes: 4096, isMegaShader: true } });
  entries.set(101, { job: { wgslBytes: DEFAULT_SAFE_MAX_WGSL_BYTES + 1, isMegaShader: false } });
  assert.equal(wait.tryResolveInPreflight('render', 100, { isSwapchain: true }), false);
  assert.equal(wait.stats.megaSkips, 1);
  assert.equal(wait.tryResolveInPreflight('render', 101, { isSwapchain: true }), false);
  assert.equal(wait.stats.tooLarge, 1);
  assert.equal(resolved.length, 0);

  // 2. Per-frame WGSL total cap (128 KiB): two 48 KiB (96 KiB) pass, 3rd 48 KiB (144 KiB) skipped, 20 KiB (116 KiB) passes.
  entries.set(1, { job: { wgslBytes: 49152 } });
  entries.set(2, { job: { wgslBytes: 49152 } });
  entries.set(3, { job: { wgslBytes: 49152 } });
  entries.set(4, { job: { wgslBytes: 20480 } });
  entries.set(5, { job: { wgslBytes: 4096 } });
  entries.set(6, { job: { wgslBytes: 4096 } });
  assert.equal(wait.tryResolveInPreflight('render', 1, { isSwapchain: false }), true);
  assert.equal(wait.tryResolveInPreflight('compute', 2, { isSwapchain: false }), true);
  assert.equal(wait.tryResolveInPreflight('render', 3, { isSwapchain: false }), false);
  assert.equal(wait.stats.wgslBudgetSkips, 1);
  assert.equal(wait.tryResolveInPreflight('render', 4, { isSwapchain: false }), true);
  assert.equal(wait.tryResolveInPreflight('render', 5, { isSwapchain: false }), true);
  // 5th compile in the same frame hits maxSyncCompilesPerFrame (4).
  assert.equal(wait.tryResolveInPreflight('render', 6, { isSwapchain: false }), false);
  assert.equal(wait.stats.compileCapSkips, 1);

  // 3. Non-blocking readbacks do NOT halve the cap; blocking readbacks DO halve cap from 4 -> 2.
  proc.frameCount = 2;
  proc._inFlightReadbackMaps = 8;
  proc._inFlightBlockingReadbackMaps = 1;
  entries.set(10, { job: { wgslBytes: 1024 } });
  entries.set(11, { job: { wgslBytes: 1024 } });
  entries.set(12, { job: { wgslBytes: 1024 } });
  assert.equal(wait.tryResolveInPreflight('render', 10, { isSwapchain: true }), true);
  assert.equal(wait.tryResolveInPreflight('render', 11, { isSwapchain: true }), true);
  assert.equal(wait.tryResolveInPreflight('render', 12, { isSwapchain: true }), false);
  assert.equal(wait.stats.compileCapSkips, 2);

  // 4. After device recovery (_deviceGeneration > 0), default mode drops cap to 0.
  proc.frameCount = 3;
  proc._inFlightBlockingReadbackMaps = 0;
  proc._deviceGeneration = 1;
  assert.equal(wait.tryResolveInPreflight('render', 12, { isSwapchain: true }), false);
  assert.equal(wait.stats.recoverySkips, 1);

  // 5. Explicit ?pipelineWaitMs=0 opt-out and ?pipelineWaitMs=50 override.
  const optOutProc = {};
  assert.equal(installForWorker(optOutProc, 0), null);
  assert.equal(installForWorker(optOutProc, '0'), null);
  assert.equal(installForWorker(optOutProc, false), null);
  assert.equal(optOutProc._presentPipelineWait, undefined);

  const explicitProc = {};
  const explicitWait = installForWorker(explicitProc, 50, false);
  assert.equal(explicitWait.budgetMs, 50);
  assert.equal(explicitWait.maxWgslBytes, DEFAULT_MAX_WGSL_BYTES);
  assert.equal(explicitWait.maxSyncCompilesPerFrame, Infinity);
  assert.equal(explicitWait.maxSyncWgslBytesPerFrame, Infinity);
  assert.equal(explicitWait.disableAfterDeviceRecovery, false);
});

test('wgpu_worker_init installs triple-bounded default when pipelineWaitMs omitted and respects pipelineWaitMs=0 opt-out', async () => {
  const origNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const makeMockNav = () => {
    const gpu = createMockGpu();
    return {
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({
          features: new Set(),
          limits: {},
          info: { vendor: 'mock', architecture: 'test', description: 'Mock' },
          requestDevice: async () => gpu.device,
        }),
      },
      _gpu: gpu,
    };
  };
  const makeCanvas = (ctx) => ({ width: 0, height: 0, getContext: () => ctx });

  try {
    const nav1 = makeMockNav();
    Object.defineProperty(globalThis, 'navigator', { value: nav1, configurable: true, writable: true });
    const hDefault = createWgpuWorkerHandler({ postMessage() {}, enableSwapchain: false, enablePrewarmBridge: false, requireNonBlackFrame: false, logger: null });
    await hDefault.handleMessage({ init: true, canvas: makeCanvas(nav1._gpu.ctx), width: 16, height: 16 });
    assert.ok(hDefault.processor._presentPipelineWait instanceof PresentPipelineWait);
    assert.equal(hDefault.processor._presentPipelineWait.defaultMode, true);
    assert.equal(hDefault.processor._presentPipelineWait.maxSyncCompilesPerFrame, 4);

    const nav2 = makeMockNav();
    Object.defineProperty(globalThis, 'navigator', { value: nav2, configurable: true, writable: true });
    const hOptOut = createWgpuWorkerHandler({ postMessage() {}, enableSwapchain: false, enablePrewarmBridge: false, requireNonBlackFrame: false, logger: null });
    await hOptOut.handleMessage({ init: true, canvas: makeCanvas(nav2._gpu.ctx), width: 16, height: 16, pipelineWaitMs: 0 });
    assert.equal(hOptOut.processor._presentPipelineWait, undefined, 'pipelineWaitMs=0 opts out cleanly');
  } finally {
    if (origNav) Object.defineProperty(globalThis, 'navigator', origNav);
    else delete globalThis.navigator;
  }
});

test('pass-compat variant DEMAND promotion: wgpu_pass_draw_ops promotes "pass-compat:<variantKey>" instead of already-ready base pipelineId', async () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu, { maxConcurrentPipelineCompiles: 1 });

  // Create base pipeline 10 targeting rgba8unorm (format code 22), resolve it so base pipeline 10 is READY.
  processor.executeCommandBuffer(
    new Stream().shader(1, 0, VS_WGSL).shader(2, 1, FS_WGSL).renderPipeline2(10, 1, 2, 0, 22).bytes()
  );
  assert.equal(gpu.asyncCompiles.length, 1);
  gpu.asyncCompiles[0].resolve();
  await processor.asyncPipelineCache.whenIdle();
  await new Promise((r) => setImmediate(r));
  assert.ok(processor.pipelines.has(10), 'base pipeline 10 is ready');

  // Occupy the single compile slot with an unrelated pipeline 99 so the pass-compat variant queues in AsyncPipelineCache.
  processor.executeCommandBuffer(new Stream().renderPipeline2(99, 1, 2, 0, 27).bytes());
  assert.equal(gpu.asyncCompiles.length, 2, 'pipeline 99 holds the single compile slot');

  const promotedKeys = [];
  const origPromote = processor.asyncPipelineCache.promoteOnDraw.bind(processor.asyncPipelineCache);
  processor.asyncPipelineCache.promoteOnDraw = (idOrKey, kind, opts) => {
    promotedKeys.push([idOrKey, kind]);
    return origPromote(idOrKey, kind, opts);
  };

  // Draw base pipeline 10 in the bgra8unorm swapchain pass -> triggers pass-compat variant compile + pending skip.
  processor.executeCommandBuffer(drawFrame(10));

  const pcc = processor._passCompatibleRenderPipelines;
  assert.ok(pcc && pcc.pendingPassCompatiblePipelines.size === 1, 'one pass-compat variant is pending');
  const [variantKey] = pcc.pendingPassCompatiblePipelines.keys();
  const expectedCacheKey = `pass-compat:${variantKey}`;

  assert.ok(
    promotedKeys.some(([k, kind]) => k === expectedCacheKey && kind === 'render'),
    `expected promoteOnDraw("${expectedCacheKey}", "render"), got ${JSON.stringify(promotedKeys)}`
  );
  assert.equal(
    promotedKeys.some(([k]) => k === 10),
    false,
    'must NOT pass already-ready numeric base pipelineId 10 to promoteOnDraw'
  );
  const entry = processor.asyncPipelineCache._entries.get(expectedCacheKey);
  assert.ok(entry && entry.job && entry.job.drawn === true, 'variant job in AsyncPipelineCache was promoted as drawn/DEMAND');
});

test('ABI v2 preflight refreshes hasRenderAutoLayouts when a layout:auto render pipeline resolves mid-preflight', () => {
  const gpu = createMockGpu();
  const origCreate = gpu.device.createRenderPipeline.bind(gpu.device);
  gpu.device.createRenderPipeline = (desc) => {
    if (desc.layout !== 'auto') throw new Error('explicit layout mismatch');
    return origCreate(desc);
  };
  const { processor, handler } = makeProcessor(gpu, { maxConcurrentPipelineCompiles: 1 });
  installForWorker(processor, undefined, undefined);

  const vsGroup0 =
    '@group(0) @binding(0) var<uniform> u_frame: vec4<f32>;\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return u_frame; }';
  const bglPayload = new Uint8Array(24 + 24);
  const bglView = new DataView(bglPayload.buffer);
  bglView.setUint32(0, 5, true);
  bglView.setUint32(4, 1, true);
  bglView.setUint32(24, 0, true);
  bglView.setUint32(28, 3, true);
  const plPayload = new Uint8Array(24 + 4);
  const plView = new DataView(plPayload.buffer);
  plView.setUint32(0, 6, true);
  plView.setUint32(4, 1, true);
  plView.setUint32(24, 5, true);

  processor.executeCommandBuffer(
    new Stream()
      .shader(1, 0, vsGroup0)
      .shader(2, 1, FS_WGSL)
      .packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, bglPayload)
      .packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, plPayload)
      .renderPipeline2(14, 1, 2, 0, 27)
      .renderPipeline2(15, 1, 2, 6, 27)
      .bytes()
  );
  assert.equal(handler.renderPipelineAutoLayoutMeta.size, 0, 'empty before preflight');
  assert.equal(handler.isAsyncPipelinePending(15, false), true);

  processor.executeCommandBuffer(drawFrame(15));
  assert.equal(handler.isAsyncPipelinePending(15, false), false);
  assert.equal(handler.renderPipelineAutoLayoutMeta.get(15)?.autoLayoutRemap, true);
  assert.equal(opsOf(gpu, 'draw').length, 1);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
});

test('classic Web Worker VM loads present_pipeline_wait, wgpu_pass_flush_preflight, and readback_stall_trace idempotently', () => {
  const workersDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../web/workers');
  const sandbox = {};
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  for (const file of ['present_pipeline_wait.js', 'wgpu_pass_flush_preflight.js', 'readback_stall_trace.js']) {
    const src = fs.readFileSync(path.join(workersDir, file), 'utf8');
    vm.runInContext(src, ctx, { filename: file });
    vm.runInContext(src, ctx, { filename: file }); // idempotent double-load
  }
  assert.equal(typeof sandbox.PlayGta6PresentPipelineWait.installForWorker, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassFlushPreflight.preparePassCommandsForFlush, 'function');
  assert.equal(typeof sandbox.PlayGta6ReadbackStallTrace.installIfEnabled, 'function');
});
