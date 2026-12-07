import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const stageStats = require('../web/workers/async_pipeline_stage_stats.js');

function createClock() {
  let now = 1000;
  return { now: () => now, advance(ms) { now += ms; } };
}

function createManualDevice() {
  const pending = [];
  const make = (kind) => (desc) => new Promise((resolve, reject) => pending.push({ kind, desc, resolve, reject }));
  return { pending, createComputePipelineAsync: make('compute'), createRenderPipelineAsync: make('render') };
}

const mod = { __pg6Shader: { hash: '0x1', bytes: 4096 } };
const computeDesc = () => ({ layout: 'auto', compute: { module: mod, entryPoint: 'cs_main' } });

test('stage stats split queue / shader wait / device time per kind and keep the watchdog working', async () => {
  const clock = createClock();
  const device = createManualDevice();
  const cache = new AsyncPipelineCache({ device, maxConcurrentCompiles: 1, nowFn: clock.now });
  const baseWatchdog = cache._watchdog;
  const stats = stageStats.attach(cache, { now: clock.now });
  assert.equal(stageStats.attach(cache), stats, 'attach is idempotent');
  assert.equal(cache._watchdog.megaHoldTimeoutMs, baseWatchdog ? baseWatchdog.megaHoldTimeoutMs : 0);

  let releaseShader;
  const shaderReady = new Promise((r) => { releaseShader = r; });
  const p1 = cache.compileComputePipeline(1, null, {
    drawn: true,
    onStart: () => shaderReady.then(() => ({ descriptor: computeDesc() })),
  });
  const p2 = cache.compileComputePipeline(2, computeDesc(), { drawn: true });

  clock.advance(70000);
  let snap = stats.snapshot(null);
  assert.equal(snap.slots.compute.shader, 1, 'job 1 holds its slot while its shader is not ready');
  assert.equal(snap.slots.compute.stuck, 1);
  assert.equal(snap.queued.compute.n, 1);
  assert.equal(snap.queued.compute.demand, 1);
  assert.equal(snap.queued.compute.stuck, 1);
  assert.equal(snap.blockers.inFlight, 1);

  releaseShader();
  await shaderReady;
  await Promise.resolve();
  assert.equal(device.pending.length, 1);
  clock.advance(500);
  device.pending[0].resolve({ tag: 'p1' });
  assert.equal((await p1).status, 'ready');

  assert.equal(device.pending.length, 2, 'job 2 starts after job 1 settles');
  clock.advance(200);
  device.pending[1].resolve({ tag: 'p2' });
  assert.equal((await p2).status, 'ready');

  snap = stats.snapshot(null);
  const st = snap.stages.compute;
  assert.equal(snap.ended.compute.done, 2);
  assert.equal(st.shader.max, 70000);
  assert.equal(st.device.max, 500);
  assert.equal(st.queue.max, 70500, 'job 2 waited for the held slot');
  assert.equal(st.total.max, 70700);
  assert.equal(snap.stages.render.total.n, 0);
  assert.equal(snap.slots.compute.shader + snap.slots.compute.device, 0);

  const line = stageStats.formatLine(snap);
  assert.match(line, /^\[pso_stage\] compute\{done=2 aborted=0 queue=\d+\/70500\/70500 shader=\d+\/70000\/70000/);
  assert.doesNotMatch(line, /0x1/, 'no shader hashes in the line');
});

test('ranged snapshot classifies stuck pipelines by their slowest shader stage', () => {
  const t = 200000;
  const processor = {
    _rangedShaderCompileQueue: [
      { shaderId: 'a', byteLength: 300 * 1024, isGraphics: false, enqueuedMs: t - 90000 },
      { shaderId: 'b', byteLength: 4096, isGraphics: false, enqueuedMs: t - 1000 },
      { shaderId: 'g', byteLength: 4096, isGraphics: true, enqueuedMs: t - 500 },
    ],
    _inFlightRangedShaders: new Map([
      ['a', { fetchedAtMs: 5 }],
      ['b', { fetchedAtMs: 5 }],
      ['f', { fetchedAtMs: 0 }],
      ['c', { fetchedAtMs: 5 }],
    ]),
    _pendingRangedPipelines: new Map([
      [1, { kind: 'compute2', shaderIds: ['a'], pendingSinceMs: t - 70000 }],
      [2, { kind: 'compute', shaderIds: ['b'], pendingSinceMs: t - 61000 }],
      [3, { kind: 'compute2', shaderIds: ['f'], pendingSinceMs: t - 65000 }],
      [4, { kind: 'compute2', shaderIds: ['c'], pendingSinceMs: t - 65000 }],
      [5, { kind: 'compute2', shaderIds: ['b'], pendingSinceMs: t - 1000 }],
      [6, { kind: 'render2', shaderIds: ['g', 'f'], pendingSinceMs: t - 80000 }],
    ]),
  };
  const r = stageStats.snapshotRanged(processor, t);
  assert.deepEqual(r.compute, { n: 5, stuck: 4, fetching: 1, queued: 1, queuedMega: 1, compiling: 1, other: 0 });
  assert.equal(r.render.stuck, 1);
  assert.equal(r.render.fetching, 1);
  assert.deepEqual(r.compileQueue, { compute: 1, computeMega: 1, gfx: 1, gfxMega: 0, maxAgeMs: 90000 });
});
