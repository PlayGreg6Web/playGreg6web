// #2419 computeNoSkip: a compute pipeline still compiling is built synchronously at
// SetComputePipeline (AsyncPipelineCache.compileNowSync) instead of its dispatches being skipped.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { SHADER_STAGE, formatHashHex } from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES, buildGpuTelemetrySnapshot } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

// Mock device, packet builders and processor factory: same as tests/test_wgpu_async_pipeline_wiring.mjs.
function createMockGpu({ async = true } = {}) {
  const calls = [];
  const passCalls = [];
  const asyncCompiles = [];
  let nextHandle = 1;
  const obj = (kind, extra = {}) => ({ kind, handle: nextHandle++, ...extra });
  const swapchainView = obj('GPUTextureView');
  const ctx = { getCurrentTexture: () => ({ createView: () => swapchainView }) };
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
    createBuffer: (desc) => obj('GPUBuffer', { size: desc.size, usage: desc.usage, destroy() {} }),
    createShaderModule: (desc) => obj('GPUShaderModule', { code: desc.code }),
    createTexture: (desc) => obj('GPUTexture', { desc, createView: () => obj('GPUTextureView'), destroy() {} }),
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

// Let settled compile promises run their continuations (cache -> render_state_packets install).
const settle = () => new Promise((resolve) => setImmediate(resolve));

// ---------------------------------------------------------------------------------------------
// Packet builders (same wire format as tests/test_render_state_packets.mjs)
// ---------------------------------------------------------------------------------------------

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
  renderPipeline2(id, vs, fs, layoutId) {
    const payload = new Uint8Array(392);
    const view = new DataView(payload.buffer);
    view.setUint32(0, id, true);
    view.setUint32(4, vs, true);
    view.setUint32(8, fs, true);
    view.setUint32(12, layoutId, true);
    // Pipeline key at +16: one rgba8unorm color target, sampleCount 1, no vertex buffers.
    view.setUint32(16 + 20, 1, true);
    payload.set([27, 0, 0xf, 0], 16 + 24);
    view.setUint32(16 + 160, 1, true);
    return this.packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, payload);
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
const VS_GROUP0_WGSL =
  '@group(0) @binding(0) var<uniform> u_frame: vec4<f32>;\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return u_frame; }';
const CS_GROUP0_WGSL =
  '@group(0) @binding(0) var<storage, read_write> data: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { data[0] = 1u; }';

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
const syncComputeCreates = (gpu) => gpu.calls.filter((c) => c.op === 'createComputePipeline');

// layoutId 0 = layout:'auto' (the dispatch needs no bound groups); 8 = explicit root-signature layout.
const computeSetup = (ids, layoutId = 0) => {
  const s = new Stream()
    .shader(3, 2, CS_GROUP0_WGSL)
    .bindGroupLayout(7, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]) // storage @0
    .pipelineLayout(8, [7]);
  for (const id of ids) s.computePipeline2(id, 3, layoutId);
  return s.bytes();
};

test('default: a dispatch whose compute pipeline is still compiling is skipped', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  processor.executeCommandBuffer(computeSetup([30]));
  processor.executeCommandBuffer(dispatchFrame(30));
  assert.equal(opsOf(gpu, 'dispatchWorkgroups').length, 0);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 1);
  assert.equal(syncComputeCreates(gpu).length, 0);
  assert.equal(processor._computeNoSkipStats, undefined);
});

test('computeNoSkip: an in-flight compile is duplicated synchronously and the dispatch runs this frame', async () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  processor._computeNoSkip = true;
  processor.executeCommandBuffer(computeSetup([30]));
  assert.equal(gpu.asyncCompiles.length, 1, 'compile already in flight');

  processor.executeCommandBuffer(dispatchFrame(30));
  const created = syncComputeCreates(gpu);
  assert.equal(created.length, 1);
  assert.equal(created[0].desc, gpu.asyncCompiles[0].desc, 'same descriptor as the async compile');
  assert.deepEqual(opsOf(gpu, 'dispatchWorkgroups').map((c) => c.args), [[2, 1, 1]]);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  assert.equal(handler.computePipelineMeta.get(30).wgslBindings.length, 1);
  assert.equal(processor._computeNoSkipStats.ready, 1);
  assert.equal(processor.asyncPipelineCache.getNowCompileStats().inFlightDuplicates, 1);
  assert.equal(processor.validationErrorCount, 0);

  // The late async result must not replace the pipeline already in use.
  const installed = processor.computePipelines.get(30);
  gpu.asyncCompiles[0].resolve();
  await processor.asyncPipelineCache.whenIdle();
  await settle();
  assert.equal(processor.computePipelines.get(30), installed);
  assert.equal(handler.telemetry.asyncPipelineFailures, 0);
});

test('computeNoSkip: a queued compile leaves the queue and compiles synchronously', async () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu, { maxConcurrentPipelineCompiles: 1 });
  processor._computeNoSkip = true;
  processor.executeCommandBuffer(computeSetup([30, 31]));
  const cache = processor.asyncPipelineCache;
  assert.equal(gpu.asyncCompiles.length, 1, '31 waits in the queue');
  assert.equal(cache.getStats().queued, 1);

  processor.executeCommandBuffer(dispatchFrame(31));
  assert.equal(syncComputeCreates(gpu).length, 1);
  assert.equal(cache.getStats().queued, 0);
  assert.equal(cache.isPending(31), false);
  assert.equal(cache.getNowCompileStats().syncCompiles, 1);
  assert.equal(processor.computePipelines.get(31), cache.get(31));
  assert.deepEqual(opsOf(gpu, 'dispatchWorkgroups').map((c) => c.args), [[2, 1, 1]]);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  assert.equal(handler.telemetry.computePipelineCount, 1, 'installed once (the cache promise is ignored)');
  await settle();
  assert.equal(handler.telemetry.computePipelineCount, 1);
  assert.equal(gpu.asyncCompiles.length, 1, 'never compiled asynchronously as well');

  const snap = buildGpuTelemetrySnapshot(processor);
  assert.equal(snap.computeNoSkip.ready, 1);
});

test('computeNoSkip: a sync compile failing validation is replaced by the layout:auto fallback', async () => {
  const gpu = createMockGpu();
  let scopes = 0;
  gpu.device.pushErrorScope = () => {};
  gpu.device.popErrorScope = () =>
    Promise.resolve(scopes++ === 0 ? { message: 'GPUValidationError: pipeline layout mismatch' } : null);
  const { processor, handler } = makeProcessor(gpu);
  processor._computeNoSkip = true;
  processor.executeCommandBuffer(computeSetup([30], 8));
  processor.executeCommandBuffer(dispatchFrame(30));
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 0);
  assert.equal(processor._computeNoSkipStats.ready, 1);
  await settle();
  const created = syncComputeCreates(gpu);
  assert.equal(created.length, 2);
  assert.equal(created[1].desc.layout, 'auto');
  assert.equal(processor.computePipelines.get(30).desc.layout, 'auto');
  assert.equal(handler.computePipelineMeta.get(30).autoLayoutRemap, true);
  assert.ok(handler.telemetry.warnings.some((w) => /synchronous compile failed validation/.test(String(w.message ?? w))));
});

// Controlled ranged WGSL pack double (as in tests/test_deferred_build_lru_eviction.mjs): every
// getWgslAsync(hash) returns a promise the test settles.
function rangedPackCache(entriesByHex) {
  const deferreds = new Map();
  const fetchCounts = new Map();
  return {
    fetchCounts,
    resolve(hex) {
      deferreds.get(hex).resolve(entriesByHex[hex].wgsl);
    },
    has: (key) => Object.prototype.hasOwnProperty.call(entriesByHex, key),
    getShaderMetadata(key) {
      const rec = entriesByHex[key];
      return rec ? { length: rec.wgsl.length, stage: rec.stage } : null;
    },
    getWgslAsync(key) {
      fetchCounts.set(key, (fetchCounts.get(key) || 0) + 1);
      return new Promise((resolve, reject) => deferreds.set(key, { resolve, reject }));
    },
  };
}

test('computeNoSkip: a sync compute build never loses a queued render pipeline whose ranged stages were LRU-evicted', async () => {
  // #2419 bglB: with computeNoSkip, render pipelines queued behind the compute builds ended up neither
  // installed nor pending ("render pipeline N not found"): their deferred build found its LRU-evicted
  // ranged stages missing at start and cancelled as DELETED.
  const VS_HEX = formatHashHex(0x3333000000000001n);
  const FS_HEX = formatHashHex(0x3333000000000002n);
  const pack = rangedPackCache({
    [VS_HEX]: { stage: SHADER_STAGE.VERTEX, wgsl: VS_WGSL },
    [FS_HEX]: { stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
  });
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu, {
    maxConcurrentPipelineCompiles: 1,
    wgslPackCache: pack,
    lazyShaderCompile: 'pack',
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  processor._computeNoSkip = true;
  const cache = processor.asyncPipelineCache;
  processor.executeCommandBuffer(computeSetup([30, 31]));
  assert.equal(gpu.asyncCompiles.length, 1, '30 holds the only compile slot, 31 is queued');

  // Lazy pack VS=10 / FS=11: render pipeline 500 queues behind 31 with a deferred build.
  for (const [sid, stage, hex, code, entryPoint] of [
    [10, SHADER_STAGE.VERTEX, VS_HEX, VS_WGSL, 'vs_main'],
    [11, SHADER_STAGE.FRAGMENT, FS_HEX, FS_WGSL, 'fs_main'],
  ]) {
    processor.shaderModules.set(sid, {
      module: null, stage, code, codeLen: code.length, source: 'pack',
      hashHex: hex, requestedHash: hex, resolvedHash: hex, entryPoint,
    });
    processor._shaderModuleGenerations.set(sid, sid);
  }
  processor.executeCommandBuffer(new Stream().renderPipeline2(500, 10, 11, 0).bytes());
  assert.equal(handler.pendingAsyncRenderPipelines.has(500), true);
  assert.equal(cache.isPending(500), true);

  // The shader-module LRU evicts both stages (back to lazy ranged) while 500 waits in the queue.
  for (const [sid, stage, hex] of [[10, SHADER_STAGE.VERTEX, VS_HEX], [11, SHADER_STAGE.FRAGMENT, FS_HEX]]) {
    Object.assign(processor.shaderModules.get(sid), {
      module: null, code: null, _evictedByLru: true, pendingRanged: true,
      lazyRanged: { stage, lookupHashHex: hex, shaderGen: sid, packCache: pack, lookupKey: hex },
    });
  }

  // computeNoSkip builds 31 synchronously; 500 keeps its queue entry.
  processor.executeCommandBuffer(dispatchFrame(31));
  assert.equal(cache.getNowCompileStats().syncCompiles, 1);
  assert.equal(cache.isPending(500), true, 'the sync build must not take 500 out of the queue');

  // 30 settles -> 500 starts and must wait for its evicted stages instead of cancelling.
  gpu.asyncCompiles[0].resolve();
  await settle();
  await settle();
  assert.equal(handler.pendingAsyncRenderPipelines.has(500), true, '500 must stay pending while its stages re-fetch');
  assert.equal(pack.fetchCounts.get(VS_HEX), 1);
  assert.equal(pack.fetchCounts.get(FS_HEX), 1);
  pack.resolve(VS_HEX);
  pack.resolve(FS_HEX);
  await settle();
  await settle();
  const renderCompile = gpu.asyncCompiles.find((c) => c.kind === 'render');
  assert.ok(renderCompile, '500 reaches createRenderPipelineAsync');
  renderCompile.resolve();
  await cache.whenIdle();
  await settle();
  assert.ok(processor.pipelines.has(500), 'render pipeline 500 is installed');

  processor.executeCommandBuffer(drawFrame(500));
  assert.equal(processor.validationErrorCount, 0, processor.lastValidationError);
  assert.equal(handler.telemetry.asyncPipelineFailures, 0);
});

test('computeNoSkip: caps synchronous compile at _computeNoSkipMaxWgslBytes (default 32 KiB) to avoid GPU stalls', () => {
  const gpu = createMockGpu();
  const { processor, handler } = makeProcessor(gpu);
  processor._computeNoSkip = true;
  const bigWgsl = `${CS_GROUP0_WGSL}\n// ${'x'.repeat(40000)}`;
  const setup = new Stream()
    .shader(3, 2, CS_GROUP0_WGSL)
    .shader(4, 2, bigWgsl)
    .computePipeline2(30, 3, 0)
    .computePipeline2(31, 4, 0)
    .bytes();
  processor.executeCommandBuffer(setup);

  // Oversized (> 32 KiB) compute pipeline stays async and skips instead of stalling Dawn synchronously.
  processor.executeCommandBuffer(dispatchFrame(31));
  assert.equal(syncComputeCreates(gpu).length, 0, 'oversized shader must not compile synchronously');
  assert.equal(opsOf(gpu, 'dispatchWorkgroups').length, 0);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 1);

  // Small (<= 32 KiB) compute pipeline compiles synchronously and dispatches on the same frame.
  processor.executeCommandBuffer(dispatchFrame(30));
  assert.equal(syncComputeCreates(gpu).length, 1, 'small shader compiles synchronously');
  assert.equal(opsOf(gpu, 'dispatchWorkgroups').length, 1);
  assert.equal(handler.telemetry.pendingAsyncPipelineSkips, 1);
});
