// R6 #3 (Wave 2, #2419): MAP_READ readback staging buffer pool and
// readback <-> compile starvation deadlock prevention unit & integration tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const readbackPoolMod = require('../web/workers/readback_staging_pool.js');
const {
  ReadbackStagingPool,
  createReadbackStagingPool,
  computeReadbackBucketSize,
  MIN_BUCKET_BYTES,
  MAX_POOLED_BUFFER_BYTES,
  DEFAULT_MAX_TOTAL_BYTES,
  DEFAULT_MAX_BUFFERS_PER_BUCKET,
} = readbackPoolMod;

const gateMod = require('../web/workers/compile_concurrency_gate.js');
const { AsyncPipelineCache, PIPELINE_STATUS, PIPELINE_PRIORITY_LANE } = require('../web/workers/async_pipeline_cache.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const USAGE_MAP_READ = 0x0001;
const USAGE_COPY_DST = 0x0008;

function createMockStagingDevice(tag = 'dev') {
  const created = [];
  let nextId = 1;
  const device = {
    tag,
    created,
    createBuffer(desc) {
      const buf = {
        id: `${tag}#${nextId++}`,
        size: desc.size,
        usage: desc.usage,
        contents: new Uint8Array(desc.size),
        mapState: 'unmapped',
        destroyed: false,
        destroyCalls: 0,
        mapAsync() {
          buf.mapState = 'pending';
          return Promise.resolve().then(() => {
            buf.mapState = 'mapped';
          });
        },
        getMappedRange() {
          return buf.contents.slice().buffer;
        },
        unmap() {
          buf.mapState = 'unmapped';
        },
        destroy() {
          buf.destroyed = true;
          buf.destroyCalls += 1;
        },
      };
      created.push(buf);
      return buf;
    },
    queue: { submit() {}, writeBuffer() {} },
  };
  return device;
}

function makeBufferReadbackPayload({ seq, bufferId, srcOffset, size, dstAddr, doneAddr }) {
  const view = new DataView(new ArrayBuffer(40));
  view.setUint32(0, seq, true);
  view.setUint32(4, bufferId, true);
  view.setBigUint64(8, BigInt(srcOffset), true);
  view.setBigUint64(16, BigInt(size), true);
  view.setBigUint64(24, BigInt(dstAddr), true);
  view.setBigUint64(32, BigInt(doneAddr), true);
  return view;
}

function createManualPipelineDevice(tag = 'pipe') {
  const calls = [];
  let id = 1;
  return {
    calls,
    createRenderPipelineAsync(descriptor) {
      let resolveFn;
      let rejectFn;
      const promise = new Promise((resolve, reject) => {
        resolveFn = resolve;
        rejectFn = reject;
      });
      const rec = {
        kind: 'render',
        descriptor,
        resolve: () => resolveFn({ id: `${tag}_r${id++}`, label: descriptor.label }),
        reject: (err) => rejectFn(err),
      };
      calls.push(rec);
      return promise;
    },
    createComputePipelineAsync(descriptor) {
      let resolveFn;
      let rejectFn;
      const promise = new Promise((resolve, reject) => {
        resolveFn = resolve;
        rejectFn = reject;
      });
      const rec = {
        kind: 'compute',
        descriptor,
        resolve: () => resolveFn({ id: `${tag}_c${id++}`, label: descriptor.label }),
        reject: (err) => rejectFn(err),
      };
      calls.push(rec);
      return promise;
    },
  };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

// ---------------------------------------------------------------------------
// 1. ReadbackStagingPool unit tests
// ---------------------------------------------------------------------------

test('ReadbackStagingPool: power-of-two bucket sizing and max-size bypass', () => {
  assert.equal(MIN_BUCKET_BYTES, 256);
  assert.equal(MAX_POOLED_BUFFER_BYTES, 4 * 1024 * 1024);
  assert.equal(DEFAULT_MAX_TOTAL_BYTES, 16 * 1024 * 1024);
  assert.equal(DEFAULT_MAX_BUFFERS_PER_BUCKET, 8);

  assert.equal(computeReadbackBucketSize(0), 0);
  assert.equal(computeReadbackBucketSize(-16), 0);
  assert.equal(computeReadbackBucketSize(1), 256);
  assert.equal(computeReadbackBucketSize(256), 256);
  assert.equal(computeReadbackBucketSize(257), 512);
  assert.equal(computeReadbackBucketSize(1024), 1024);
  assert.equal(computeReadbackBucketSize(1025), 2048);
  assert.equal(computeReadbackBucketSize(4 * 1024 * 1024), 4 * 1024 * 1024);
  assert.equal(computeReadbackBucketSize(4 * 1024 * 1024 + 1), 0);

  const dev = createMockStagingDevice('oversize');
  const pool = createReadbackStagingPool();

  const huge = pool.acquire(dev, 4 * 1024 * 1024 + 5);
  assert.ok(huge);
  assert.equal(huge.size, 4 * 1024 * 1024 + 8, 'oversize allocation aligns up to 4 bytes without rounding to 8 MiB');
  assert.equal(huge.usage, USAGE_MAP_READ | USAGE_COPY_DST);
  assert.equal(pool.release(huge, huge.size), false, 'oversize buffer bypasses pool on release');
  assert.equal(huge.destroyed, true, 'oversize buffer is destroyed on release');
  assert.deepEqual(
    {
      hits: pool.getStats().hits,
      misses: pool.getStats().misses,
      pooledCount: pool.getStats().pooledCount,
      pooledBytes: pool.getStats().pooledBytes,
    },
    { hits: 0, misses: 1, pooledCount: 0, pooledBytes: 0 }
  );
});

test('ReadbackStagingPool: acquire/release reuse hits and misses across buckets', () => {
  const dev = createMockStagingDevice('reuse');
  const pool = new ReadbackStagingPool();

  const b1 = pool.acquire(dev, 12);
  assert.equal(b1.size, 256);
  assert.equal(b1.usage, USAGE_MAP_READ | USAGE_COPY_DST);
  assert.equal(pool.getStats().misses, 1);
  assert.equal(pool.getStats().hits, 0);

  assert.equal(pool.release(b1, 256), true);
  assert.equal(pool.getStats().pooledCount, 1);
  assert.equal(pool.getStats().pooledBytes, 256);
  // Duplicate release of an already-pooled buffer must be a safe no-op.
  assert.equal(pool.release(b1, 256), false);
  assert.equal(b1.destroyed, false);
  assert.equal(pool.getStats().pooledCount, 1);

  const b2 = pool.acquire(dev, 200);
  assert.strictEqual(b2, b1, 'same 256 B bucket reuses released buffer');
  assert.equal(dev.created.length, 1);
  assert.equal(pool.getStats().hits, 1);
  assert.equal(pool.getStats().misses, 1);
  assert.equal(pool.getStats().pooledCount, 0);
  assert.equal(pool.getStats().pooledBytes, 0);

  // Different bucket (1024 B) allocates cleanly without disturbing 256 B bucket.
  const b1k = pool.acquire(dev, 700);
  assert.equal(b1k.size, 1024);
  assert.equal(pool.release(b2, 256), true);
  assert.equal(pool.release(b1k, 1024), true);
  assert.equal(pool.getStats().pooledCount, 2);
  assert.equal(pool.getStats().pooledBytes, 1280);

  const b1kAgain = pool.acquire(dev, 1024);
  assert.strictEqual(b1kAgain, b1k);
  assert.equal(pool.getStats().hits, 2);
  assert.equal(pool.getStats().pooledCount, 1);
  assert.equal(pool.getStats().pooledBytes, 256);
});

test('ReadbackStagingPool: enforces per-bucket cap and total byte-budget LRU eviction', () => {
  const dev = createMockStagingDevice('lru');
  // Small budget for deterministic LRU testing: max 2 per bucket, max 2048 B total.
  const pool = new ReadbackStagingPool({
    minBucketBytes: 256,
    maxBufferBytes: 1024,
    maxBuffersPerBucket: 2,
    maxTotalBytes: 2048,
  });

  // Acquire 3 buffers of 256 B and release all 3 -> per-bucket cap (2) evicts oldest (a0).
  const a0 = pool.acquire(dev, 100);
  const a1 = pool.acquire(dev, 100);
  const a2 = pool.acquire(dev, 100);
  assert.equal(pool.release(a0, 256), true);
  assert.equal(pool.release(a1, 256), true);
  assert.equal(pool.release(a2, 256), true);

  assert.equal(a0.destroyed, true, 'oldest buffer in full bucket is evicted and destroyed');
  assert.equal(a1.destroyed, false);
  assert.equal(a2.destroyed, false);
  assert.equal(pool.getStats().pooledCount, 2);
  assert.equal(pool.getStats().pooledBytes, 512);
  assert.equal(pool.getStats().evictions, 1);

  // Now release two 1024 B buffers (total would be 512 + 2048 = 2560 > 2048).
  // Global LRU must evict a1 and a2 (the oldest pooled entries) to fit both 1024 B buffers.
  const m0 = pool.acquire(dev, 1024);
  const m1 = pool.acquire(dev, 1024);
  assert.equal(pool.release(m0, 1024), true); // 512 + 1024 = 1536 <= 2048
  assert.equal(pool.getStats().pooledBytes, 1536);
  assert.equal(pool.getStats().evictions, 1);

  assert.equal(pool.release(m1, 1024), true); // needs 1024 -> evicts a1 (256) and a2 (256) -> 2048
  assert.equal(a1.destroyed, true);
  assert.equal(a2.destroyed, true);
  assert.equal(m0.destroyed, false);
  assert.equal(m1.destroyed, false);
  assert.equal(pool.getStats().pooledCount, 2);
  assert.equal(pool.getStats().pooledBytes, 2048);
  assert.equal(pool.getStats().evictions, 3);
});

test('ReadbackStagingPool: destroyAll / reset destroys all pooled buffers and rejects stale-generation releases', () => {
  const dev1 = createMockStagingDevice('dev1');
  const dev2 = createMockStagingDevice('dev2');
  const pool = new ReadbackStagingPool();

  const pooledBuf = pool.acquire(dev1, 512);
  const inFlightBuf = pool.acquire(dev1, 512);
  assert.equal(pool.release(pooledBuf, 512), true);
  assert.equal(pool.getStats().pooledCount, 1);

  // Simulate GPU device loss -> destroyAll()
  pool.destroyAll();
  assert.equal(pooledBuf.destroyed, true);
  assert.equal(pool.getStats().pooledCount, 0);
  assert.equal(pool.getStats().pooledBytes, 0);

  // Stale in-flight buffer finishes mapping after device loss -> must be destroyed, NOT pooled!
  assert.equal(pool.release(inFlightBuf, 512), false);
  assert.equal(inFlightBuf.destroyed, true);
  assert.equal(pool.getStats().pooledCount, 0);

  // Acquiring on a recovered device works cleanly; switching devices also invalidates prior pool.
  const bNew1 = pool.acquire(dev2, 256);
  assert.equal(pool.release(bNew1, 256), true);
  assert.equal(pool.getStats().pooledCount, 1);

  const dev3 = createMockStagingDevice('dev3');
  const bNew2 = pool.acquire(dev3, 256);
  assert.equal(bNew1.destroyed, true, 'switching device automatically destroys old pooled buffers');
  assert.notStrictEqual(bNew2, bNew1);

  // Releasing a mapped buffer destroys it instead of pooling it.
  bNew2.mapState = 'mapped';
  assert.equal(pool.release(bNew2, 256), false);
  assert.equal(bNew2.destroyed, true);

  // reset() alias also clears everything cleanly.
  const bNew3 = pool.acquire(dev3, 256);
  assert.equal(pool.release(bNew3, 256), true);
  pool.reset();
  assert.equal(bNew3.destroyed, true);
  assert.equal(pool.getStats().pooledCount, 0);
});

test('ReadbackStagingPool: classic Web Worker importScripts registers globalThis.PlayGta6ReadbackStagingPool', () => {
  const fullPath = path.resolve(WORKERS_DIR, 'readback_staging_pool.js');
  const source = readFileSync(fullPath, 'utf8');
  const vmCtx = vm.createContext({ console });
  vmCtx.self = vmCtx;
  vm.runInContext(source, vmCtx, { filename: fullPath });

  assert.ok(vmCtx.PlayGta6ReadbackStagingPool);
  assert.equal(typeof vmCtx.PlayGta6ReadbackStagingPool.createReadbackStagingPool, 'function');
  assert.equal(vmCtx.PlayGta6ReadbackStagingPool.MIN_BUCKET_BYTES, 256);
});

// ---------------------------------------------------------------------------
// 2. wgpu_present_surface.js readback pooling integration tests
// ---------------------------------------------------------------------------

test('wgpu_present_surface: sequential readbacks reuse pooled staging buffers and destroyAll cleans up on device loss', async () => {
  const pendingMaps = [];
  const dev = createMockStagingDevice('present');
  const origCreate = dev.createBuffer.bind(dev);
  dev.createBuffer = (desc) => {
    const b = origCreate(desc);
    b.mapAsync = () =>
      new Promise((resolve, reject) => {
        b.mapState = 'pending';
        pendingMaps.push({
          resolve: () => {
            b.mapState = 'mapped';
            resolve();
          },
          reject: (err) => {
            b.mapState = 'unmapped';
            reject(err);
          },
        });
      });
    return b;
  };
  const encoder = {
    copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
      dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
    },
  };

  const processor = new WgpuCommandProcessor(dev, null, {});
  const memory = new SharedArrayBuffer(8192);
  processor.attachGuestMemory(memory);

  const src = origCreate({ size: 64, usage: 0 });
  processor.buffers.set(5, src);
  const initialCreated = dev.created.length;

  // Run 10 sequential buffer readbacks of 8 bytes (all 256 B bucket).
  for (let seq = 1; seq <= 10; seq += 1) {
    src.contents.set([seq, seq + 1, seq + 2, seq + 3], 0);
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      makeBufferReadbackPayload({ seq, bufferId: 5, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64 }),
      0,
      40
    );
    const cmds = processor._passCommands.splice(0).filter((c) => c.type === 'readback');
    for (const c of cmds) c.run({ encoder, endPass: () => {} });
    processor._startRecordedReadbacks(true);
    pendingMaps.splice(0).forEach((m) => m.resolve());
    await tick();
    assert.deepEqual([...new Uint8Array(memory, 256, 4)], [seq, seq + 1, seq + 2, seq + 3]);
  }

  // Only ONE staging buffer should have been created across all 10 sequential readbacks!
  assert.equal(dev.created.length - initialCreated, 1, '10 sequential readbacks create only 1 staging GPUBuffer');
  const poolStats = processor._readbackStagingPool.getStats();
  assert.equal(poolStats.misses, 1);
  assert.equal(poolStats.hits, 9);
  assert.equal(poolStats.pooledCount, 1);
  assert.equal(poolStats.pooledBytes, 256);

  // Device loss via resetForDeviceLoss destroys all pooled buffers cleanly.
  const pooledStagingBuf = dev.created[dev.created.length - 1];
  assert.equal(pooledStagingBuf.destroyed, false);
  processor._presentSurface.resetForDeviceLoss(processor);
  assert.equal(pooledStagingBuf.destroyed, true);
  assert.equal(processor._readbackStagingPool.getStats().pooledCount, 0);
  processor.destroy();
});

// ---------------------------------------------------------------------------
// 3. Readback <-> compile starvation deadlock break tests
// ---------------------------------------------------------------------------

test('compile_concurrency_gate.createReadbackDeferPredicate: defers speculative compiles during readbacks while allowing 2 demand compile slots through', async () => {
  let fakeNow = 5000;
  let nextTimerId = 1;
  const scheduled = [];
  const cleared = [];
  const dev = createManualPipelineDevice('rb-demand');
  const host = {
    _inFlightReadbackMaps: 2,
    _readbackFlushWanted: false,
    _recordedReadbacks: [],
    asyncPipelineCache: null,
  };

  const cache = new AsyncPipelineCache({
    device: dev,
    maxConcurrentCompiles: 3,
    shouldDeferStart: gateMod.createReadbackDeferPredicate(host),
    deferStartRetryMs: 16,
    maxDeferStartMs: 250,
    nowFn: () => fakeNow,
    setTimeoutFn(fn, ms) {
      const id = nextTimerId++;
      scheduled.push({ id, fn, ms });
      return id;
    },
    clearTimeoutFn(id) {
      cleared.push(id);
    },
  });
  host.asyncPipelineCache = cache;

  // 1. Enqueue speculative/background pipelines while readbacks are active -> MUST defer.
  const pSpec1 = cache.compileRenderPipeline('spec_1', { label: 'spec_1' }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  const pSpec2 = cache.compileRenderPipeline('spec_2', { label: 'spec_2' }, { priority: PIPELINE_PRIORITY_LANE.NORMAL });
  assert.equal(dev.calls.length, 0, 'speculative pipelines defer while readbacks are in flight');
  assert.equal(scheduled.length, 1);

  // 2. Enqueue 3 demand-priority pipelines while readbacks remain continuously in flight.
  const pDem1 = cache.compileRenderPipeline('dem_1', { label: 'dem_1' }, { priority: PIPELINE_PRIORITY_LANE.DEMAND });
  const pDem2 = cache.compileRenderPipeline('dem_2', { label: 'dem_2' }, { priority: PIPELINE_PRIORITY_LANE.DEMAND });
  const pDem3 = cache.compileRenderPipeline('dem_3', { label: 'dem_3' }, { priority: PIPELINE_PRIORITY_LANE.DEMAND });

  // Fire the scheduled retry timer (simulating next 16 ms tick with readbacks STILL active).
  fakeNow += 16;
  scheduled.shift().fn();

  // Exactly 2 demand compile slots proceed immediately without waiting for maxDeferStartMs!
  assert.equal(dev.calls.length, 2, '2 demand compile slots launch immediately despite continuous readbacks');
  assert.equal(dev.calls[0].descriptor.label, 'dem_1');
  assert.equal(dev.calls[1].descriptor.label, 'dem_2');
  assert.equal(cache._inFlight, 2);

  // Resolve dem_1 while readbacks are STILL continuously active -> dem_3 starts immediately!
  dev.calls[0].resolve();
  assert.equal((await pDem1).status, PIPELINE_STATUS.READY);
  await tick();

  while (scheduled.length > 0 && dev.calls.length < 3) {
    fakeNow += 16;
    scheduled.shift().fn();
  }
  assert.equal(dev.calls.length, 3, '3rd demand compile proceeds as soon as a slot finishes, never starved');
  assert.equal(dev.calls[2].descriptor.label, 'dem_3');

  // Resolve dem_2 and dem_3 while readbacks are STILL active -> remaining speculative pipelines STILL defer!
  dev.calls[1].resolve();
  dev.calls[2].resolve();
  assert.equal((await pDem2).status, PIPELINE_STATUS.READY);
  assert.equal((await pDem3).status, PIPELINE_STATUS.READY);
  await tick();
  assert.equal(dev.calls.length, 3, 'speculative pipelines still defer once demand queue drains');

  // Clear readbacks and notify -> speculative pipelines immediately wake and compile!
  host._inFlightReadbackMaps = 0;
  cache.notifyExternalReady();
  assert.equal(dev.calls.length, 5);
  dev.calls[3].resolve();
  dev.calls[4].resolve();
  assert.equal((await pSpec1).status, PIPELINE_STATUS.READY);
  assert.equal((await pSpec2).status, PIPELINE_STATUS.READY);
  await cache.whenIdle();
});

test('wgpu_resource_shader_queue_ops._hasPendingReadbacksForShaderDefer: allows demand-priority non-mega and slot-awaited shaders while deferring speculative and mega shaders', async () => {
  const clock = { now: 100000 };
  const device = {
    createShaderModule() {
      return { getCompilationInfo: () => Promise.resolve({ messages: [] }) };
    },
    queue: { submit() {}, writeBuffer() {} },
    createCommandEncoder() {
      return { finish() { return {}; } };
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return { createView() { return {}; } };
    },
  };
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
  });
  try {
    proc._getNowMs = () => clock.now;
    proc._inFlightReadbackMaps = 2; // Continuous readbacks in flight.

    const ran = [];
    const enqueue = (stage, byteLength, tag, extra = {}) =>
      proc._enqueueRangedShaderCompile(
        () => {
          ran.push(tag);
          return { compilationPromise: null, finalize: () => tag };
        },
        { stage, byteLength, shaderId: tag, ...extra }
      );

    // 1. Speculative non-mega shader defers during readbacks.
    const pSpec = enqueue(1, 4096, 'spec_fs');
    assert.deepEqual(ran, []);
    assert.equal(proc._rangedShaderWaitingForReadbacks, true);

    // 2. Demand-promoted non-mega graphics shader compiles immediately despite active readbacks!
    const pDemandGfx = enqueue(1, 8192, 'demand_fs', { demandPromoted: true });
    assert.equal(await pDemandGfx, 'demand_fs');
    assert.deepEqual(ran, ['demand_fs']);

    // 3. Demand-promoted non-mega compute shader also compiles without waiting 2s for urgent age!
    const pDemandCs = enqueue(2, 8192, 'demand_cs', { demandPromoted: true });
    assert.equal(await pDemandCs, 'demand_cs');
    assert.deepEqual(ran, ['demand_fs', 'demand_cs']);

    // 4. Mega (>= 256 KiB) demand-promoted shader (not slot-awaited) still defers during readbacks.
    const pMega = enqueue(1, 300 * 1024, 'mega_fs', { demandPromoted: true });
    assert.deepEqual(ran, ['demand_fs', 'demand_cs']);

    // 5. Slot-awaited shader bypasses readback defer so a held pipeline compile slot never deadlocks.
    proc._resourceOps.markRangedShaderAwaitedBySlot(proc, 'mega_fs');
    assert.equal(await pMega, 'mega_fs');
    assert.deepEqual(ran, ['demand_fs', 'demand_cs', 'mega_fs']);

    // Clear readbacks -> speculative shader finishes cleanly.
    proc._inFlightReadbackMaps = 0;
    proc._pumpRangedShaderCompileQueue();
    assert.equal(await pSpec, 'spec_fs');
  } finally {
    proc.destroy();
  }
});
