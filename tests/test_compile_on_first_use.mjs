'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache, PIPELINE_STATUS } = require('../web/workers/async_pipeline_cache.js');
const gateMod = require('../web/workers/compile_concurrency_gate.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

function tick() {
  return new Promise((resolve) => setImmediate(resolve));
}

function createManualDevice(tag = 'dev') {
  const calls = [];
  let seq = 0;
  function makeCall(kind, descriptor) {
    let resolveFn;
    let rejectFn;
    const promise = new Promise((resolve, reject) => {
      resolveFn = resolve;
      rejectFn = reject;
    });
    const rec = {
      kind,
      descriptor,
      pipeline: { __tag: `${tag}:${kind}:${++seq}`, label: descriptor && descriptor.label },
      resolve() {
        resolveFn(rec.pipeline);
      },
      reject(err) {
        rejectFn(err || new Error(`${kind} compile failed`));
      },
    };
    calls.push(rec);
    return promise;
  }
  return {
    calls,
    createRenderPipelineAsync(descriptor) {
      return makeCall('render', descriptor);
    },
    createComputePipelineAsync(descriptor) {
      return makeCall('compute', descriptor);
    },
  };
}

function createProcessorMockDevice() {
  const asyncCalls = [];
  const shaderModules = [];
  let nextPipe = 1;
  return {
    asyncCalls,
    shaderModules,
    features: new Set(),
    limits: {},
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createShaderModule(desc) {
      const mod = { __shader: true, code: desc && desc.code };
      shaderModules.push(mod);
      return mod;
    },
    createBindGroupLayout(desc) {
      return { __bgl: true, desc };
    },
    createPipelineLayout(desc) {
      return { __pl: true, desc };
    },
    createRenderPipeline(desc) {
      return { __rp: nextPipe++, desc };
    },
    createComputePipeline(desc) {
      return { __cp: nextPipe++, desc };
    },
    createRenderPipelineAsync(desc) {
      const pipe = { __rpAsync: nextPipe++, desc };
      asyncCalls.push({ kind: 'render', desc, pipe });
      return Promise.resolve(pipe);
    },
    createComputePipelineAsync(desc) {
      const pipe = { __cpAsync: nextPipe++, desc };
      asyncCalls.push({ kind: 'compute', desc, pipe });
      return Promise.resolve(pipe);
    },
    createBuffer(desc) {
      return { __buf: true, size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        __tex: true,
        width: desc.size.width || 1,
        height: desc.size.height || 1,
        format: desc.format,
        createView() {
          return { __view: true };
        },
        destroy() {},
      };
    },
    createSampler() {
      return { __sampler: true };
    },
    createBindGroup() {
      return { __bg: true };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
  };
}

function createMockCtx() {
  return {
    configure() {},
    getCurrentTexture() {
      return {
        width: 64,
        height: 64,
        createView() {
          return { __swapView: true };
        },
      };
    },
  };
}

function buildCreateShaderPacket(id, stage, codeStr) {
  const enc = new TextEncoder().encode(codeStr);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, stage, true);
  view.setUint32(8, enc.byteLength, true);
  view.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return { view, byteLength: buf.byteLength };
}

function buildCreateComputePipeline2Packet(id, csShaderId, layoutId = 0) {
  const buf = new ArrayBuffer(32);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, csShaderId, true);
  view.setUint32(8, layoutId, true);
  view.setUint32(12, 0, true);
  return { view, byteLength: buf.byteLength };
}

test('AsyncPipelineCache compileOnFirstUse parks speculative PSOs, compiles only promoted DEMAND PSOs in parallel, and whenIdle never hangs', async () => {
  const dev = createManualDevice('cofu');
  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 2,
    compileOnFirstUse: true,
    megaShaderWgslBytes: 192 * 1024,
  });

  assert.equal(cache.isAtCapacity(), true);
  assert.equal(cache.getTelemetry().compileOnFirstUse, true);
  assert.equal(cache.getStats().compileOnFirstUse, true);

  // Speculative world-load burst: 2 render + 2 compute (including a mega compute).
  const pSpecR1 = cache.compileRenderPipeline('r_used', { label: 'r_used' });
  const pSpecR2 = cache.compileRenderPipeline('r_unused', { label: 'r_unused' });
  const pSpecC1 = cache.compileComputePipeline('c_used', { label: 'c_used' });
  const pSpecMega = cache.compileComputePipeline('c_unused_mega', { label: 'c_unused_mega' }, {
    wgslBytes: 348 * 1024,
  });

  // ZERO compiles started speculatively, and whenIdle() resolves cleanly!
  assert.equal(dev.calls.length, 0);
  assert.equal(cache.isPending('r_used'), true);
  assert.equal(cache.isPending('r_unused'), true);
  assert.equal(cache.isPending('c_used'), true);
  assert.equal(cache.isPending('c_unused_mega'), true);
  await cache.whenIdle();

  // First draw + first dispatch promote r_used and c_used -> both compile concurrently (cap = 2)!
  assert.equal(cache.promoteOnDraw('r_used', 'render'), true);
  assert.equal(cache.promoteOnDraw('c_used', 'compute'), true);
  assert.equal(dev.calls.length, 2);
  assert.equal(dev.calls[0].descriptor.label, 'r_used');
  assert.equal(dev.calls[1].descriptor.label, 'c_used');
  assert.equal(cache.getTelemetry().inFlightCount, 2);
  assert.equal(cache.getTelemetry().speculativeInFlight, 0);

  // Settle both DEMAND compiles; unused speculative PSOs (including 348 KiB mega) MUST NOT start.
  dev.calls[0].resolve();
  dev.calls[1].resolve();
  const [resR1, resC1] = await Promise.all([pSpecR1, pSpecC1]);
  assert.equal(resR1.status, PIPELINE_STATUS.READY);
  assert.equal(resC1.status, PIPELINE_STATUS.READY);
  await tick();

  assert.equal(dev.calls.length, 2, 'unused speculative pipelines must never compile');
  assert.equal(cache.isPending('r_unused'), true);
  assert.equal(cache.isPending('c_unused_mega'), true);
  await cache.whenIdle();

  // Clean up parked entries via reset so no unresolved promises linger.
  cache.reset(null);
  assert.equal((await pSpecR2).status, PIPELINE_STATUS.STALE);
  assert.equal((await pSpecMega).status, PIPELINE_STATUS.STALE);
});

test('compile_concurrency_gate.resolveBrowserDemandCompileCap scales 2 on desktop and 1 on low-RAM / low-core hosts', () => {
  assert.equal(gateMod.resolveBrowserDemandCompileCap({ deviceMemory: 8, hardwareConcurrency: 12 }), 2);
  assert.equal(gateMod.resolveBrowserDemandCompileCap({ deviceMemory: 8, hardwareConcurrency: 8 }), 2);
  assert.equal(gateMod.resolveBrowserDemandCompileCap({ deviceMemory: 4, hardwareConcurrency: 12 }), 1);
  assert.equal(gateMod.resolveBrowserDemandCompileCap({ deviceMemory: 8, hardwareConcurrency: 4 }), 1);
  assert.equal(gateMod.resolveBrowserDemandCompileCap({ deviceMemory: null, hardwareConcurrency: null }), 2);

  // Node keeps compileOnFirstUse undefined unless explicitly provided.
  const nodeDefault = gateMod.applyWorkerAsyncCachePacing({}, {});
  assert.equal(nodeDefault.compileOnFirstUse, undefined);

  const nodeExplicitOn = gateMod.applyWorkerAsyncCachePacing({}, { compileOnFirstUse: true });
  assert.equal(nodeExplicitOn.compileOnFirstUse, true);

  const nodeExplicitOff = gateMod.applyWorkerAsyncCachePacing({}, { compileOnFirstUse: false });
  assert.equal(nodeExplicitOff.compileOnFirstUse, false);
});

test('WgpuCommandProcessor compileOnFirstUse defers ranged shader fetches until first bind/dispatch and materializes shared-shader pipelines on late first use', async () => {
  const device = createProcessorMockDevice();
  const fetchedHashes = [];
  const wgslByHash = new Map([
    ['aaaaaaaaaaaaaaaa', '@compute @workgroup_size(1) fn cs_main() {}'],
    ['bbbbbbbbbbbbbbbb', '@compute @workgroup_size(1) fn cs_main() {}'],
  ]);
  const normalizeHash = (h) => String(h).toLowerCase().replace(/^0x/, '');
  const rangedPack = {
    has(hash) {
      return wgslByHash.has(normalizeHash(hash));
    },
    getWgsl() {
      return null;
    },
    async getWgslAsync(hash) {
      const key = normalizeHash(hash);
      fetchedHashes.push(key);
      return wgslByHash.get(key) || null;
    },
  };

  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: true,
    compileOnFirstUse: true,
    maxConcurrentCompiles: 2,
    wgslPackCache: rangedPack,
  });
  installRenderStatePackets(proc);

  // Create two ranged compute shaders (A and B).
  const sA = buildCreateShaderPacket(101, 2, '0xaaaaaaaaaaaaaaaa');
  const sB = buildCreateShaderPacket(102, 2, '0xbbbbbbbbbbbbbbbb');
  proc._handleCreateShaderModule(sA.view, 0, sA.byteLength);
  proc._handleCreateShaderModule(sB.view, 0, sB.byteLength);

  // Create 3 compute2 pipelines:
  // - 201 (uses shader A) -> will be bound immediately
  // - 202 (shares shader A) -> bound later AFTER shader A already settled!
  // - 203 (uses shader B) -> NEVER used
  for (const [pid, sid] of [
    [201, 101],
    [202, 101],
    [203, 102],
  ]) {
    const pkt = buildCreateComputePipeline2Packet(pid, sid);
    proc._dispatchExtensionPacket(OPCODES.CREATE_COMPUTE_PIPELINE2, pkt.view, 0, pkt.byteLength);
  }

  // At creation time: ZERO ranged fetches, ZERO shader modules, ZERO pipeline compiles!
  assert.deepEqual(fetchedHashes, []);
  assert.equal(device.shaderModules.length, 0);
  assert.equal(device.asyncCalls.length, 0);
  assert.equal(proc.isAsyncPipelinePending(201), true);
  assert.equal(proc.isAsyncPipelinePending(202), true);
  assert.equal(proc.isAsyncPipelinePending(203), true);

  // First use of pipeline 201: triggers ONLY shader A, builds ONLY pipeline 201!
  proc._passDispatch._promotePendingAsyncPipeline(proc, 201, 'compute');
  await proc.flushPendingRangedShaders();
  await proc.asyncPipelineCache.whenIdle();
  await tick();

  assert.deepEqual(fetchedHashes, ['aaaaaaaaaaaaaaaa']);
  assert.equal(proc.computePipelines.has(201), true, 'used pipeline 201 must compile on first use');
  assert.equal(proc.computePipelines.has(202), false, 'unused shared-shader pipeline 202 must stay parked');
  assert.equal(proc.computePipelines.has(203), false, 'unused pipeline 203 must stay parked');
  assert.equal(device.asyncCalls.length, 1);

  // Late first use of pipeline 202 (whose shader A already settled earlier): must materialize immediately!
  assert.equal(proc.isAsyncPipelinePending(202), true);
  proc._passDispatch._promotePendingAsyncPipeline(proc, 202, 'compute');
  await proc.asyncPipelineCache.whenIdle();
  await tick();

  assert.equal(proc.computePipelines.has(202), true, 'late-used shared-shader pipeline 202 must materialize immediately');
  assert.equal(proc.computePipelines.has(203), false, 'never-used pipeline 203 must still never compile');
  assert.deepEqual(fetchedHashes, ['aaaaaaaaaaaaaaaa'], 'shader B for unused pipeline 203 must never be fetched');
  proc.destroy();
});
