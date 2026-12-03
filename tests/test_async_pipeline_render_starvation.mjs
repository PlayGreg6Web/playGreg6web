// #2419: at world load the 1-slot browser AsyncPipelineCache holds ~1,000 DEMAND jobs while compute
// pipelines keep arriving. Every queued job is older than computeStarvationMs, so the compute age
// boost replaced every render pick, and drawn mega-shader renders (>= 192 KiB VS+FS) were passed
// over for as long as any non-mega DEMAND job was queued: live render pipelines stayed at ~31 for
// 100+ s, compute grew 103 -> 539, and the G-buffer passes got zero draws.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');

const MEGA_BYTES = 192 * 1024;

function browserLikeCache(clock) {
  const device = {
    createRenderPipelineAsync: () => Promise.resolve({ kind: 'render' }),
    createComputePipelineAsync: () => Promise.resolve({ kind: 'compute' }),
    createRenderPipeline: () => ({ kind: 'render' }),
    createComputePipeline: () => ({ kind: 'compute' }),
  };
  return new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 1,
    maxSpeculativeConcurrent: 1,
    interCompileYieldMs: 0,
    slowCompileYieldMs: 0,
    megaShaderWgslBytes: MEGA_BYTES,
    maxConsecutiveRendersBeforeCompute: 2,
    computeStarvationMs: 500,
    nowFn: () => clock.now,
  });
}

// A started compile holds the only slot until released, so the backlog builds up (and ages) first.
function holdSlot(cache) {
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  cache.compileComputePipeline(1, { label: 'slot-holder', layout: 'auto' }, {
    onStart: () => gate.then(() => undefined),
  });
  return () => release();
}

async function drain(cache, order) {
  for (let i = 0; i < 10000 && (cache._queue.length > 0 || cache._inFlight > 0); i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
  return order;
}

function enqueue(cache, order, kind, id, wgslBytes) {
  const compile = kind === 'render' ? cache.compileRenderPipeline : cache.compileComputePipeline;
  compile.call(cache, id, { label: `${kind}-${id}`, layout: 'auto' }, { wgslBytes }).then((res) => {
    if (res.status === 'ready') order.push(`${kind}:${id}`);
  });
  cache.promoteOnDraw(id, kind);
}

test('aged DEMAND computes no longer replace every render pick', async () => {
  const clock = { now: 0 };
  const cache = browserLikeCache(clock);
  const release = holdSlot(cache);
  const order = [];
  // Renders were created first (oldest seq), then a long tail of dispatched compute pipelines.
  for (let i = 0; i < 20; i += 1) enqueue(cache, order, 'render', 100 + i, 60 * 1024);
  for (let i = 0; i < 200; i += 1) enqueue(cache, order, 'compute', 1000 + i, 30 * 1024);
  clock.now = 5000; // everything queued is older than computeStarvationMs
  release();
  await drain(cache, order);
  assert.equal(order.length, 220);
  const firstRender = order.findIndex((s) => s.startsWith('render:'));
  // Before the fix all 200 computes compiled first (index 200).
  assert.ok(firstRender >= 0 && firstRender <= 3, `first render compiled at ${firstRender}`);
  const rendersInFirst30 = order.slice(0, 30).filter((s) => s.startsWith('render:')).length;
  assert.ok(rendersInFirst30 >= 9, `renders in the first 30 compiles: ${rendersInFirst30}`);
});

test('a drawn mega-shader render is not passed over for the whole non-mega DEMAND backlog', async () => {
  const clock = { now: 0 };
  const cache = browserLikeCache(clock);
  const release = holdSlot(cache);
  const order = [];
  enqueue(cache, order, 'render', 100, 300 * 1024); // G-buffer ubershader-sized VS+FS
  for (let i = 0; i < 100; i += 1) enqueue(cache, order, 'compute', 1000 + i, 30 * 1024);
  clock.now = 5000;
  release();
  await drain(cache, order);
  assert.equal(order.length, 101);
  const megaAt = order.indexOf('render:100');
  // Before the fix it compiled last (index 100).
  assert.ok(megaAt >= 0 && megaAt <= cache._maxCriticalMegaBypasses, `mega render compiled at ${megaAt}`);
  assert.equal(cache._criticalMegaBypasses, 0, 'bypass count resets once the mega-shader starts');
});
