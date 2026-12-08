// #2419: a started AsyncPipelineCache compile whose detached pack module was LRU-evicted waits in
// onStart for the ranged re-fetch while holding its compile slot. That shader must not queue behind
// every other ranged shader with the pump yielding to the "pipeline capacity" that slot fills.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');
const { reattachDetachedStageModule } = require('../web/workers/pipeline_packet_codec.js');

function createMockDevice() {
  let nextId = 1;
  const pipe = (kind, desc) => ({ kind, id: nextId++, desc, getBindGroupLayout: (index) => ({ index }) });
  const device = {
    features: new Set(),
    createShaderModule: (desc) => ({ kind: 'GPUShaderModule', id: nextId++, code: desc.code }),
    createRenderPipeline: (desc) => pipe('GPURenderPipeline', desc),
    createComputePipeline: (desc) => pipe('GPUComputePipeline', desc),
    // Every async compile stays in flight: the cache is at capacity for the whole test.
    createRenderPipelineAsync: () => new Promise(() => {}),
    createComputePipelineAsync: () => new Promise(() => {}),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  return { device, ctx };
}

function saturatedProcessor() {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
  });
  const cache = proc.asyncPipelineCache;
  for (let i = 0; i < cache.maxConcurrentCompiles; i += 1) {
    cache.compileRenderPipeline(900 + i, { label: `slot-holder-${i}`, layout: 'auto' });
  }
  assert.equal(proc._isAsyncPipelineCacheAtCapacity(), true);
  return proc;
}

// Queue `fillers` small DEMAND vertex shaders, then the slot-awaited shader: a larger, non-demand
// fragment shader, so every ordering rule (non-mega, demand, graphics, bytes, seq) puts it last.
// (A compute shader would be picked early by the graphics/compute alternation quota.)
function enqueueBacklog(proc, fillers, awaitedId) {
  const order = [];
  const job = (id) => () => {
    order.push(id);
    return { finalize: () => id };
  };
  for (let i = 0; i < fillers; i += 1) {
    proc._enqueueRangedShaderCompile(job(1000 + i), {
      shaderId: 1000 + i,
      stage: 'vertex',
      byteLength: 512,
      demandPromoted: true,
    });
  }
  const awaited = proc._enqueueRangedShaderCompile(job(awaitedId), {
    shaderId: awaitedId,
    stage: 'fragment',
    byteLength: 96 * 1024,
  });
  return { order, awaited };
}

test('baseline: an unmarked shader behind a backlog waits for the whole backlog at pipeline capacity', async () => {
  const proc = saturatedProcessor();
  const { order, awaited } = enqueueBacklog(proc, 3, 77);
  assert.equal(await awaited, 77);
  assert.deepEqual(order.slice(-1), [77], 'without the mark the shader compiles last');
  assert.ok(proc._rangedPumpStats.capacityYields >= 1, 'unmarked shader yielded to pipeline capacity');
  assert.ok(proc._rangedShaderCompileYields >= 2, 'pump yielded across slice and pipeline capacity');
  proc.destroy();
});

test('a shader awaited by a slot-holding compile jumps the backlog and skips the capacity yield', async () => {
  const proc = saturatedProcessor();
  const { order, awaited } = enqueueBacklog(proc, 200, 77);
  // What onStart does for a detached module whose ranged re-fetch is in flight.
  proc._inFlightRangedShaders.set(77, { promise: awaited });
  const t0 = performance.now();
  const reattached = reattachDetachedStageModule({ processor: proc }, proc, 77, () => {});
  assert.ok(reattached && typeof reattached.then === 'function');
  assert.equal(await awaited, 77);
  const waitedMs = performance.now() - t0;
  assert.equal(order[0], 77, 'the slot-awaited shader compiles before the backlog');
  // Before the fix the pump drained ~1 shader per ~46 ms at capacity: 200 x 46 ms = ~9 s here,
  // ~1,300 x 46 ms = the ~60 s world-load window in the #2419 A/B runs.
  assert.ok(waitedMs < 500, `slot-awaited shader waited ${waitedMs.toFixed(0)} ms`);
  assert.equal(proc._slotAwaitedRangedShaders.size, 0, 'mark is dropped once the job is taken');
  assert.equal(proc._slotAwaitedRangedShaderBoosts, 1);
  proc.destroy();
});

test('a shader marked while still fetching is tagged when it reaches the queue', async () => {
  const proc = saturatedProcessor();
  proc._resourceOps.markRangedShaderAwaitedBySlot(proc, 77);
  const { order, awaited } = enqueueBacklog(proc, 50, 77);
  assert.equal(await awaited, 77);
  assert.equal(order.indexOf(77), 0);
  proc.destroy();
});
