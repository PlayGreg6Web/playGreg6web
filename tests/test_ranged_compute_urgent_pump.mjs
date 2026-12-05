import test from 'node:test';
import assert from 'node:assert/strict';
import wgpuWorkerMod from '../web/workers/wgpu_worker.js';

const { WgpuCommandProcessor } = wgpuWorkerMod;

const STAGE_FRAGMENT = 1;
const STAGE_COMPUTE = 2;

function createProcessor(nowRef) {
  const device = {
    createShaderModule() { return { getCompilationInfo: () => Promise.resolve({ messages: [] }) }; },
    queue: { submit() {}, writeBuffer() {} },
    createCommandEncoder() { return { finish() { return {}; } }; },
  };
  const ctx = { configure() {}, getCurrentTexture() { return { createView() { return {}; } }; } };
  const proc = new WgpuCommandProcessor(device, ctx, { format: 'bgra8unorm', enableShaderFallback: false });
  proc._getNowMs = () => nowRef.now;
  // A saturated pipeline cache and a pending readback: the in-game steady state.
  proc.asyncPipelineCache = { _inFlight: 3, maxConcurrentCompiles: 3, _queue: new Array(300), whenIdle: () => new Promise(() => {}) };
  proc._inFlightReadbackMaps = 1;
  return proc;
}

function enqueue(proc, stage, byteLength, ran, tag) {
  return proc._enqueueRangedShaderCompile(
    () => {
      ran.push(tag);
      return { compilationPromise: null, finalize: () => tag };
    },
    { stage, byteLength, shaderId: tag }
  );
}

test('aged demanded non-mega compute shaders bypass the readback and pipeline-capacity defers', async () => {
  const clock = { now: 100000 };
  const proc = createProcessor(clock);
  const ran = [];
  // Queue without pumping, then age the jobs.
  proc._rangedShaderCompileYielding = true;
  const jobs = [];
  for (let i = 0; i < 6; i += 1) jobs.push(enqueue(proc, STAGE_COMPUTE, 8192, ran, `cs${i}`));
  for (const job of proc._rangedShaderCompileQueue) job.demandPromoted = true;
  clock.now += 2500;
  proc._rangedShaderCompileYielding = false;
  proc._pumpRangedShaderCompileQueue();

  assert.equal(ran.length, 4, 'one pump turn compiles up to 4 urgent compute shaders despite readbacks + full APC');
  assert.equal(proc._rangedShaderWaitingForReadbacks, false);
  const stats = proc._rangedPumpStats;
  assert.equal(stats.urgentCompiles, 4);
  assert.equal(stats.readbackYields, 0);
  assert.equal(stats.capacityYields, 0);
  proc._inFlightReadbackMaps = 0;
  proc.asyncPipelineCache._inFlight = 0;
  proc.asyncPipelineCache._queue = [];
  assert.deepEqual(await Promise.all(jobs), ['cs0', 'cs1', 'cs2', 'cs3', 'cs4', 'cs5']);
  proc.destroy();
});

test('fresh compute and graphics shaders still defer to readbacks', () => {
  const clock = { now: 100000 };
  const proc = createProcessor(clock);
  const ran = [];
  enqueue(proc, STAGE_COMPUTE, 8192, ran, 'fresh');
  enqueue(proc, STAGE_FRAGMENT, 8192, ran, 'gfx');
  assert.equal(ran.length, 0);
  assert.equal(proc._rangedShaderWaitingForReadbacks, true);
  assert.ok(proc._rangedPumpStats.readbackYields >= 1);
  proc.destroy();
});

test('mega compute shaders never take the urgent path', () => {
  const clock = { now: 100000 };
  const proc = createProcessor(clock);
  const ran = [];
  proc._rangedShaderCompileYielding = true;
  enqueue(proc, STAGE_COMPUTE, 300 * 1024, ran, 'mega');
  proc._rangedShaderCompileQueue[0].demandPromoted = true;
  clock.now += 20000;
  proc._rangedShaderCompileYielding = false;
  proc._pumpRangedShaderCompileQueue();
  assert.equal(ran.length, 0);
  assert.equal(proc._rangedPumpStats.urgentBypasses, 0);
  proc.destroy();
});
