import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { createFailRetryController, DEFAULT_FAIL_RETRY_DELAY_MS } = require('../web/workers/async_pipeline_oom_retry.js');

const flush = () => new Promise((resolve) => setImmediate(resolve));

// Manual timers: fire() runs every due callback.
function manualTimers() {
  let nextId = 1;
  const timers = new Map();
  return {
    timers,
    setTimeoutFn: (fn, ms) => { const id = nextId++; timers.set(id, { fn, ms }); return id; },
    clearTimeoutFn: (id) => { timers.delete(id); },
    fireAll() {
      const due = Array.from(timers.entries());
      timers.clear();
      for (const [, t] of due) t.fn();
      return due.length;
    },
  };
}

function manualDevice() {
  const calls = [];
  const mk = (kind) => (descriptor) => new Promise((resolve, reject) => calls.push({ kind, descriptor, resolve, reject }));
  return { calls, createRenderPipelineAsync: mk('render'), createComputePipelineAsync: mk('compute') };
}

function makeCache(opts = {}) {
  const t = manualTimers();
  const device = manualDevice();
  const logs = [];
  const errors = [];
  const cache = new AsyncPipelineCache({
    device,
    maxConcurrent: 1,
    failRetry: true,
    setTimeoutFn: t.setTimeoutFn,
    clearTimeoutFn: t.clearTimeoutFn,
    logger: { warn: (msg) => logs.push(msg), info() {}, debug() {}, error() {} },
    onError: (id, err, meta) => errors.push({ id, meta }),
    ...opts,
  });
  return { cache, device, t, logs, errors };
}

test('controller defaults: off unless asked, 250 ms backoff', () => {
  assert.equal(DEFAULT_FAIL_RETRY_DELAY_MS, 250);
  const off = createFailRetryController({}, () => 1, () => {});
  assert.equal(off.tryScheduleRetry({}, { descriptor: {}, ids: new Set([1]) }, 'validation'), false);
});

test('a failed compile is retried once and then resolves ready', async () => {
  const { cache, device, t, logs, errors } = makeCache();
  const p = cache.compileRenderPipeline(7, { label: 'synthetic' });
  device.calls[0].reject(new Error('GPUValidationError: synthetic WGSL line fn main() { bad }'));
  await flush();
  assert.equal(cache.isPending(7), true, 'stays pending during the backoff');
  assert.equal(errors.length, 0);
  assert.equal(device.calls.length, 1);
  assert.equal(cache.getStats().failRetriesScheduled, 1);
  const line = logs.find((l) => String(l).includes('retrying once'));
  assert.ok(line, 'retry logged');
  assert.match(String(line), /reason=\w+ kind=render id=7/);
  assert.ok(!String(line).includes('fn main'), 'no error text / shader source in the log');
  t.fireAll();
  await flush();
  assert.equal(device.calls.length, 2, 'retried');
  device.calls[1].resolve({ label: 'ok' });
  const res = await p;
  assert.equal(res.status, 'ready');
  await cache.whenIdle();
});

test('a second failure is final: reported once, no further retry', async () => {
  const { cache, device, t, errors } = makeCache();
  const p = cache.compileRenderPipeline(8, { label: 'synthetic' });
  device.calls[0].reject(new Error('GPUValidationError: x'));
  await flush();
  t.fireAll();
  await flush();
  device.calls[1].reject(new Error('GPUValidationError: x'));
  const res = await p;
  assert.equal(res.status, 'failed');
  assert.equal(errors.length, 1);
  assert.equal(t.fireAll(), 0, 'nothing left scheduled');
  assert.equal(device.calls.length, 2);
  assert.equal(cache.hasFailed(8), true);
});

test('the retry waits for the compile queue to go idle', async () => {
  const { cache, device, t } = makeCache();
  cache.compileRenderPipeline(1, { label: 'a' });
  cache.compileRenderPipeline(2, { label: 'b' });
  device.calls[0].reject(new Error('GPUValidationError: a'));
  await flush();
  assert.equal(device.calls.length, 2, 'queued compile b starts while a backs off');
  t.fireAll(); // b still in flight: re-armed, not enqueued
  await flush();
  assert.equal(device.calls.length, 2);
  assert.equal(t.timers.size, 1);
  device.calls[1].resolve({});
  await flush();
  t.fireAll();
  await flush();
  assert.equal(device.calls.length, 3);
  assert.equal(device.calls[2].descriptor.label, 'a');
});

test('device-lost and OOM failures take their own paths, not the one-shot retry', async () => {
  const { cache, device } = makeCache({ maxOomRetries: 0 });
  const lost = cache.compileRenderPipeline(3, { label: 'l' });
  device.calls[0].reject(new Error('GPU device lost'));
  assert.equal((await lost).status, 'failed');
  const oom = cache.compileRenderPipeline(4, { label: 'o' });
  device.calls[1].reject(new Error('E_OUTOFMEMORY'));
  assert.equal((await oom).status, 'failed');
  assert.equal(cache.getStats().failRetriesScheduled, 0);
});

test('without failRetry the cache fails immediately (previous behaviour)', async () => {
  const { cache, device } = makeCache({ failRetry: undefined });
  const p = cache.compileRenderPipeline(5, { label: 'x' });
  device.calls[0].reject(new Error('GPUValidationError: x'));
  assert.equal((await p).status, 'failed');
});

test('reset() cancels a pending retry', async () => {
  const { cache, device, t } = makeCache();
  cache.compileRenderPipeline(6, { label: 'x' });
  device.calls[0].reject(new Error('GPUValidationError: x'));
  await flush();
  assert.equal(t.timers.size, 1);
  cache.reset(manualDevice());
  assert.equal(t.timers.size, 0);
});

test('per-compile failRetry: false skips retrying temporary fallback PSOs', async () => {
  const { cache, device, t } = makeCache();
  const p = cache.compileRenderPipeline(9, { label: 'temp-fallback' }, { failRetry: false });
  device.calls[0].reject(new Error('GPUValidationError: fallback incompatible'));
  const res = await p;
  assert.equal(res.status, 'failed');
  assert.equal(t.timers.size, 0);
  assert.equal(cache.getStats().failRetriesScheduled, 0);
  await cache.whenIdle();
});

test('compileNowSync leaves a job held by the fail retry to the async retry', async () => {
  const { cache, device, t } = makeCache();
  let syncCreates = 0;
  device.createRenderPipeline = () => { syncCreates += 1; return { label: 'invalid' }; };
  const p = cache.compileRenderPipeline(5, { label: 'unsupported' });
  device.calls[0].reject(new Error('GPUValidationError: exceeds the maximum limit'));
  await flush();
  assert.equal(cache.isPending(5), true);
  assert.equal(cache.compileNowSync(5, 'render').status, 'unavailable');
  assert.equal(syncCreates, 0, 'no synchronous create of a descriptor that already failed');
  assert.equal(cache.getNowCompileStats().unavailable, 1);
  t.fireAll();
  await flush();
  assert.equal(device.calls.length, 2, 'the async retry still runs');
  device.calls[1].resolve({ label: 'ok' });
  assert.equal((await p).status, 'ready');
});
