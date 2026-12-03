// #2419: a mega (>= 256 KiB) ranged shader defers to busy pipeline compiles for at most 2 s.
// That bound used the pump's shared yield clock, which restarts whenever a smaller shader
// bypasses pipeline capacity. With a steady trickle of small shaders and a pipeline cache that is
// never idle (world load), the bound was never reached: ~180 mega shaders and the pipelines
// waiting on them stayed pending to the end of every run.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

const MEGA_BYTES = 300 * 1024;
const tick = (ms) => new Promise((r) => setTimeout(r, ms));

function saturatedProcessor() {
  let nextId = 1;
  const pipe = (kind, desc) => ({ kind, id: nextId++, desc, getBindGroupLayout: (index) => ({ index }) });
  const device = {
    features: new Set(),
    createShaderModule: (desc) => ({ kind: 'GPUShaderModule', id: nextId++, code: desc.code }),
    createRenderPipeline: (desc) => pipe('GPURenderPipeline', desc),
    createComputePipeline: (desc) => pipe('GPUComputePipeline', desc),
    // Every async compile stays in flight: the pipeline cache is busy for the whole test.
    createRenderPipelineAsync: () => new Promise(() => {}),
    createComputePipelineAsync: () => new Promise(() => {}),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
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
  proc._megaShaderCooldownMs = 0;
  // Simulated clock: each step below is 100 ms of worker time.
  let nowMs = 1000;
  proc._getNowMs = () => nowMs;
  return { proc, advance: (ms) => (nowMs += ms) };
}

test('a mega compute shader compiles within its defer bound while small shaders keep arriving at pipeline capacity', async () => {
  const { proc, advance } = saturatedProcessor();
  let megaCompiledAtStep = -1;
  let step = 0;
  const mega = proc._enqueueRangedShaderCompile(
    () => {
      megaCompiledAtStep = step;
      return { finalize: () => 'mega' };
    },
    { shaderId: 7, stage: 'compute', byteLength: MEGA_BYTES }
  );
  let smallCompiled = 0;
  try {
    // 6 s of simulated time: one small graphics shader every 100 ms (the refetch trickle seen in
    // the runs), each compiled after a short pipeline-capacity yield.
    for (step = 0; step < 60; step += 1) {
      advance(100);
      proc._enqueueRangedShaderCompile(
        () => ({ finalize: () => (smallCompiled += 1) }),
        { shaderId: 1000 + step, stage: 'vertex', byteLength: 4096 }
      );
      await tick(6);
    }
    assert.ok(smallCompiled >= 50, `small shaders keep compiling (${smallCompiled})`);
    assert.notEqual(megaCompiledAtStep, -1, 'the mega shader must not stay queued while small shaders trickle in');
    assert.ok(
      megaCompiledAtStep <= 25,
      `the mega shader compiles soon after its 2 s defer bound (step ${megaCompiledAtStep}, 100 ms/step)`
    );
    assert.equal(await mega, 'mega');
  } finally {
    proc.destroy();
  }
});

test('a fresh mega shader still defers to busy pipeline compiles', async () => {
  const { proc, advance } = saturatedProcessor();
  let ran = false;
  const mega = proc._enqueueRangedShaderCompile(
    () => {
      ran = true;
      return { finalize: () => 'mega' };
    },
    { shaderId: 8, stage: 'compute', byteLength: MEGA_BYTES }
  );
  try {
    advance(500);
    await tick(80);
    assert.equal(ran, false, 'under 2 s in the queue: still yielding to pipeline capacity');
    advance(2000);
    await tick(80);
    assert.equal(ran, true, 'past 2 s in the queue: compiles although pipelines stay busy');
    assert.equal(await mega, 'mega');
  } finally {
    proc.destroy();
  }
});
