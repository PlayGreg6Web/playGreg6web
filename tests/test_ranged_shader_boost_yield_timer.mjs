// #2419: the slot-awaited boost (markRangedShaderAwaitedBySlot) cleared the pending pump timer. When
// that timer was the post-compile macrotask yield, nothing reset `_rangedShaderCompileYielding`
// and the ranged shader pump returned early forever: every later streamed shader stayed queued.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

function createProcessor() {
  let nextId = 1;
  const device = {
    features: new Set(),
    createShaderModule: (desc) => ({ id: nextId++, code: desc.code }),
    createRenderPipeline: () => ({ id: nextId++, getBindGroupLayout: () => ({}) }),
    createComputePipeline: () => ({ id: nextId++, getBindGroupLayout: () => ({}) }),
    createRenderPipelineAsync: () => new Promise(() => {}),
    createComputePipelineAsync: () => new Promise(() => {}),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  return new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
  });
}

test('boosting a queued shader during the post-compile yield does not stall the ranged pump', async () => {
  const proc = createProcessor();
  // Another shader is still fetching, so the heavy compile below yields a macrotask afterwards.
  proc._inFlightRangedShaders.set(5, { promise: new Promise(() => {}) });
  const heavy = proc._enqueueRangedShaderCompile(() => ({ finalize: () => 1 }), {
    shaderId: 1,
    stage: 'fragment',
    byteLength: 96 * 1024,
  });
  assert.equal(await heavy, 1);
  assert.equal(proc._rangedShaderCompileYielding, true, 'the heavy compile yields a macrotask');
  const awaited = proc._enqueueRangedShaderCompile(() => ({ finalize: () => 2 }), {
    shaderId: 2,
    stage: 'vertex',
    byteLength: 512,
  });
  proc._resourceOps.markRangedShaderAwaitedBySlot(proc, 2);
  const result = await Promise.race([
    awaited,
    new Promise((resolve) => setTimeout(() => resolve('stalled'), 1000)),
  ]);
  assert.equal(result, 2, 'the boosted shader compiles once the yield ends');
  proc.destroy();
});
