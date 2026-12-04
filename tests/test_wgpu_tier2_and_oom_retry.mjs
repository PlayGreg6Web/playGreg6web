import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(import.meta.dirname, '..');

const recovery = require(path.join(REPO_ROOT, 'web/workers/wgpu_device_recovery.js'));
const enumTables = require(path.join(REPO_ROOT, 'web/workers/wgpu_enum_tables.js'));
const oomRetry = require(path.join(REPO_ROOT, 'web/workers/async_pipeline_oom_retry.js'));
const asyncCacheMod = require(path.join(REPO_ROOT, 'web/workers/async_pipeline_cache.js'));
const demandCoalescer = require(path.join(REPO_ROOT, 'web/workers/wgpk_demand_coalescer.js'));
const { installWgpuResourceShaderQueueOps } = require(
  path.join(REPO_ROOT, 'web/workers/wgpu_resource_shader_queue_ops.js')
);

const {
  AsyncPipelineCache,
  PIPELINE_FAILURE_REASON,
  PIPELINE_PRIORITY_LANE,
  classifyCompileFailureReason,
  isOutOfMemoryError,
} = asyncCacheMod;

test('texture-formats-tier2 is requested when adapter supports it and gated when absent', async () => {
  assert.ok(
    recovery.OPTIONAL_ADAPTER_FEATURES.includes('texture-formats-tier2'),
    'OPTIONAL_ADAPTER_FEATURES must include texture-formats-tier2'
  );

  // Adapter supporting tier2
  const adapterWithTier2 = {
    features: new Set(['texture-formats-tier1', 'texture-formats-tier2']),
    limits: {},
    async requestDevice(desc) {
      return { features: new Set(desc.requiredFeatures || []), limits: {} };
    },
  };
  const resWith = await recovery.requestNegotiatedDevice(adapterWithTier2);
  assert.ok(resWith.enabledFeatures.includes('texture-formats-tier2'));
  assert.equal(enumTables.isStorageAccessCompatible('rgba16float', 'read-write', resWith.device), true);
  assert.equal(enumTables.isStorageAccessCompatible('rgba8unorm', 'read-write', resWith.device), true);

  // Adapter without tier2
  const adapterWithoutTier2 = {
    features: new Set(['texture-formats-tier1']),
    limits: {},
    async requestDevice(desc) {
      return { features: new Set(desc.requiredFeatures || []), limits: {} };
    },
  };
  const resWithout = await recovery.requestNegotiatedDevice(adapterWithoutTier2);
  assert.ok(!resWithout.enabledFeatures.includes('texture-formats-tier2'));
  assert.equal(enumTables.isStorageAccessCompatible('rgba16float', 'read-write', resWithout.device), false);
});

test('isOutOfMemoryError and classifyCompileFailureReason detect D3D12/WebGPU OOM variants', () => {
  const samples = [
    Object.assign(new Error('device allocation failed'), { name: 'GPUOutOfMemoryError' }),
    new Error('CreateComputePipeline failed: E_OUTOFMEMORY'),
    new Error('D3D12 shader pipeline failed with HRESULT 0x8007000E'),
    new Error('Backend out of video memory while compiling shader'),
    new Error('wrapper', { cause: new Error('HRESULT 0x8007000e') }),
  ];
  for (const err of samples) {
    assert.equal(oomRetry.isOutOfMemoryError(err), true);
    assert.equal(isOutOfMemoryError(err), true);
    assert.equal(classifyCompileFailureReason(err), PIPELINE_FAILURE_REASON.OUT_OF_MEMORY);
  }
  assert.equal(isOutOfMemoryError(new Error('WGSL parse syntax error')), false);
  assert.equal(
    classifyCompileFailureReason(new Error('WGSL parse syntax error')),
    PIPELINE_FAILURE_REASON.WGSL_COMPILE
  );
});

test('AsyncPipelineCache retries transient OOM without quarantining or falling back to fallbackDescriptor', async () => {
  let calls = 0;
  let sawFallback = false;
  const scheduled = [];
  const fakeDevice = {
    createComputePipelineAsync(desc) {
      calls += 1;
      if (desc && desc._isFallback) sawFallback = true;
      if (calls <= 2) {
        return Promise.reject(new Error('CreateComputePipeline failed with E_OUTOFMEMORY (0x8007000E)'));
      }
      return Promise.resolve({ tag: 'ok-compute-pso', calls });
    },
  };
  const cache = new AsyncPipelineCache({
    device: fakeDevice,
    maxConcurrent: 2,
    maxOomRetries: 4,
    oomRetryDelayMs: 10,
    maxOomRetryDelayMs: 50,
    setTimeoutFn(fn, delay) {
      const id = scheduled.length + 1;
      scheduled.push({ id, fn, delay, cancelled: false });
      return id;
    },
    clearTimeoutFn(id) {
      const item = scheduled.find((x) => x.id === id);
      if (item) item.cancelled = true;
    },
  });

  const p = cache.compileComputePipeline(101, { compute: { module: {} } }, {
    dedupeKey: 'cull-shader-oom',
    fallbackDescriptor: { _isFallback: true },
  });

  // Drain microtasks for attempt 1 -> schedules retry 1
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(calls, 1);
  assert.equal(scheduled.length, 1);
  assert.equal(cache.isQuarantined(101), false);
  assert.equal(cache.isQuarantined('cull-shader-oom', 'compute'), false);

  // Fire retry 1 -> fails with OOM -> schedules retry 2
  scheduled[0].fn();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(calls, 2);
  assert.equal(scheduled.length, 2);
  assert.ok(scheduled[1].delay >= scheduled[0].delay);
  assert.equal(cache.isQuarantined(101), false);

  // Fire retry 2 -> succeeds!
  scheduled[1].fn();
  const res = await p;
  assert.equal(res.status, 'ready');
  assert.equal(res.pipeline.tag, 'ok-compute-pso');
  assert.equal(sawFallback, false);
  assert.equal(cache.isQuarantined(101), false);
});

test('AsyncPipelineCache bounds OOM retries and cleans up timers on reset/delete', async () => {
  const scheduled = [];
  const fakeDevice = {
    createComputePipelineAsync() {
      return Promise.reject(new Error('0x8007000E out of memory'));
    },
  };
  const cache = new AsyncPipelineCache({
    device: fakeDevice,
    maxConcurrent: 1,
    maxOomRetries: 2,
    oomRetryDelayMs: 5,
    setTimeoutFn(fn, delay) {
      const id = scheduled.length + 1;
      scheduled.push({ id, fn, delay, cancelled: false });
      return id;
    },
    clearTimeoutFn(id) {
      const item = scheduled.find((x) => x.id === id);
      if (item) item.cancelled = true;
    },
  });

  const p = cache.compileComputePipeline(202, { compute: { module: {} } }, { dedupeKey: 'perm-oom' });
  await Promise.resolve();
  await Promise.resolve();
  scheduled[0].fn();
  await Promise.resolve();
  await Promise.resolve();
  scheduled[1].fn();
  const res = await p;
  assert.equal(res.status, 'failed');
  assert.equal(res.reason, PIPELINE_FAILURE_REASON.OUT_OF_MEMORY);
  assert.equal(cache.isQuarantined(202), true);

  // Reset cancels pending retry timer cleanly
  cache.reset(fakeDevice);
  const p2 = cache.compileComputePipeline(203, { compute: { module: {} } }, { dedupeKey: 'cancel-oom' });
  await Promise.resolve();
  await Promise.resolve();
  const pendingTimer = scheduled[scheduled.length - 1];
  cache.reset(null);
  assert.equal(pendingTimer.cancelled, true);
  const r2 = await p2;
  assert.equal(r2.status, 'stale');
});

test('pickNextRangeFetchWaiter gives bounded fairness to compute waiters and promotes on demand', () => {
  const makeWaiter = (key, ahead = false, priority = false) => ({
    priority,
    ahead,
    settled: false,
    demand: { key },
  });
  const pack = {
    _consecutiveAheadFetches: 0,
    _maxConsecutiveAheadFetches: 4,
    _rangeFetchWaiters: [
      makeWaiter('g1', true),
      makeWaiter('g2', true),
      makeWaiter('g3', true),
      makeWaiter('g4', true),
      makeWaiter('g5', true),
      makeWaiter('c1', false),
      makeWaiter('c2', false),
    ],
  };

  const order = [];
  while (pack._rangeFetchWaiters.length > 0) {
    order.push(demandCoalescer.pickNextRangeFetchWaiter(pack).demand.key);
  }
  assert.deepEqual(order, ['g1', 'g2', 'g3', 'g4', 'c1', 'g5', 'c2']);

  // Promote c2 into ahead lane behind existing ahead waiters
  const pack2 = {
    _rangeFetchWaiters: [
      makeWaiter('g1', true),
      makeWaiter('c1', false),
      makeWaiter('c2', false),
    ],
  };
  assert.equal(demandCoalescer.promoteRangeFetchWaiter(pack2, 'c2'), true);
  assert.deepEqual(
    pack2._rangeFetchWaiters.map((w) => [w.demand.key, w.ahead]),
    [['g1', true], ['c2', true], ['c1', false]]
  );
});

test('demanded qMega shader is not permanently blocked by non-mega graphics queue', () => {
  const Proto = {};
  installWgpuResourceShaderQueueOps(Proto, {
    DEFAULT_MEGA_SHADER_COMPILE_BYTES: 256 * 1024,
    DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS: 4,
    DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS: 4,
    DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS: 0,
    SHADER_STAGE: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 3 },
    isNodeNonBrowserRuntimeLocal: () => false,
  });
  Proto._hasAsyncPipelineWork = () => false;

  const nowMs = 20_000;
  const processor = {
    _rangedShaderMegaInFlight: false,
    _activeRangedShaderCompiles: 0,
    _nonMegaCompilesSinceLastMega: 12,
    _lastMegaRangedDequeueMs: 0,
    _rangedShaderCompileQueue: [
      { isGraphics: true, byteLength: 8192, enqueuedMs: 19_900, demandPromoted: false, seq: 1 },
      { isGraphics: false, byteLength: 400 * 1024, enqueuedMs: 10_000, demandPromoted: true, seq: 2 },
    ],
  };
  const idx = Proto._selectNextRangedShaderIndex(processor, nowMs);
  assert.equal(idx, 1, 'demand-promoted qMega compute shader should win anti-starvation pick');
});

test('AsyncPipelineCache schedules DEMAND/CRITICAL mega compute even while hasPendingGraphicsWork is true', async () => {
  const started = [];
  const fakeDevice = {
    createComputePipelineAsync(desc) {
      started.push(desc.label);
      return Promise.resolve({ label: desc.label });
    },
  };
  const cache = new AsyncPipelineCache({
    device: fakeDevice,
    maxConcurrent: 2,
    megaComputeWgslBytes: 256 * 1024,
    hasPendingGraphicsWork: () => true,
  });

  // Speculative mega compute stays deferred while graphics work is pending
  const specPromise = cache.compileComputePipeline(301, { label: 'spec-mega' }, {
    priority: PIPELINE_PRIORITY_LANE.COMPUTE,
    wgslBytes: 400 * 1024,
  });
  await Promise.resolve();
  assert.deepEqual(started, []);

  // Promoting to drawn/CRITICAL allows mega compute to run instead of starving forever
  cache.promoteOnDraw(301, 'compute');
  const res = await specPromise;
  assert.equal(res.status, 'ready');
  assert.deepEqual(started, ['spec-mega']);
});

test('async_pipeline_oom_retry.js and async_pipeline_cache.js work in bare classic Web Worker vm sandbox', () => {
  const retrySrc = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/async_pipeline_oom_retry.js'), 'utf8');
  const cacheSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/async_pipeline_cache.js'), 'utf8');
  const sandbox = { console, setTimeout, clearTimeout };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(retrySrc, sandbox);
  vm.runInNewContext(cacheSrc, sandbox);
  assert.ok(sandbox.PlayGta6AsyncPipelineOomRetry);
  assert.ok(sandbox.PlayGta6AsyncPipelineCache);
  assert.equal(
    sandbox.PlayGta6AsyncPipelineCache.isOutOfMemoryError(new Error('E_OUTOFMEMORY')),
    true
  );
});
