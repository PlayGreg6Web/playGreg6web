import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const stagingPoolMod = require('../web/workers/staging_pool.js');
const wgpuStagingPoolMod = require('../web/workers/wgpu_staging_pool.js');
const uniformRingMod = require('../web/workers/uniform_ring.js');
const memoryPressureMod = require('../web/workers/memory_pressure.js');

const { GpuStagingPool, STAGING_MODE } = stagingPoolMod;
const {
  WgpuStagingPool,
  createWgpuStagingPool,
  trimIdleStagingPool,
  getTrimmableStagingBytes,
} = wgpuStagingPoolMod;
const { DynamicUniformRing } = uniformRingMod;
const {
  MemoryPressureController,
  createMemoryPressureController,
  PRESSURE_LEVEL,
  DEFAULT_HYSTERESIS_RATIO,
} = memoryPressureMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createTrackingDevice(opts = {}) {
  const createdBuffers = [];
  const queueWrites = [];
  const copyBufferCalls = [];
  const pendingFences = [];
  let nextId = 1;

  const device = {
    label: opts.label || 'mock-device',
    limits: {
      minUniformBufferOffsetAlignment: opts.minUniformBufferOffsetAlignment ?? 256,
      maxUniformBufferBindingSize: opts.maxUniformBufferBindingSize ?? 65536,
      ...(opts.maxBufferSize !== undefined ? { maxBufferSize: opts.maxBufferSize } : {}),
      ...(opts.maxStorageBufferBindingSize !== undefined
        ? { maxStorageBufferBindingSize: opts.maxStorageBufferBindingSize }
        : {}),
    },
    createBuffer(desc) {
      const id = nextId++;
      const backing =
        opts.allocateBacking !== false ? new ArrayBuffer(desc.size) : null;
      const buf = {
        id,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        unmapCount: 0,
        mapAsyncCount: 0,
        mapState: desc.mappedAtCreation ? 'mapped' : 'unmapped',
        _data: backing ? new Uint8Array(backing) : null,
        getMappedRange() {
          if (opts.throwOnGetMappedRange && buf.mapAsyncCount > 0) {
            throw new Error('getMappedRange failed: device lost');
          }
          if (buf.destroyed) {
            throw new Error('Cannot getMappedRange on destroyed buffer');
          }
          return backing || new ArrayBuffer(desc.size);
        },
        unmap() {
          buf.unmapCount += 1;
          buf.mapState = 'unmapped';
          if (opts.throwOnUnmap) {
            throw new Error('unmap failed: device lost');
          }
        },
        mapAsync(mode) {
          buf.mapAsyncCount += 1;
          if (opts.syncThrowOnMapAsync) {
            throw new Error('mapAsync synchronous failure');
          }
          if (typeof opts.onMapAsync === 'function') {
            return opts.onMapAsync(buf, mode);
          }
          buf.mapState = 'mapped';
          return Promise.resolve();
        },
        destroy() {
          buf.destroyCount += 1;
          buf.destroyed = true;
          buf.mapState = 'unmapped';
          if (opts.throwOnDestroy) {
            throw new Error('destroy failed: device lost');
          }
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copyBufferCalls.push({ src, srcOff, dst, dstOff, size });
        },
        copyBufferToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data) {
        if (
          opts.rejectSabWriteBuffer &&
          typeof SharedArrayBuffer !== 'undefined' &&
          (data instanceof SharedArrayBuffer || (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer))
        ) {
          throw new TypeError('WebGPU legacy runtime: queue.writeBuffer rejects SharedArrayBuffer');
        }
        const bytes =
          data instanceof Uint8Array
            ? data
            : ArrayBuffer.isView(data)
              ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
              : new Uint8Array(data);
        queueWrites.push({
          buffer,
          bufferOffset,
          byteLength: bytes.byteLength,
          bytes: bytes.slice(),
        });
        if (buffer._data && bufferOffset + bytes.byteLength <= buffer._data.byteLength) {
          buffer._data.set(bytes, bufferOffset);
        }
      },
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone() {
        if (opts.syncThrowOnFence) {
          throw new Error('onSubmittedWorkDone synchronous failure');
        }
        if (opts.manualFences) {
          const d = createDeferred();
          pendingFences.push(d);
          return d.promise;
        }
        return Promise.resolve();
      },
    },
  };

  return { device, createdBuffers, queueWrites, copyBufferCalls, pendingFences };
}

// ---------------------------------------------------------------------------
// 1. GpuStagingPool: peak-burst trimming with .destroy(), pressure tiers,
//    idle scratch reclamation, and maxBufferSize guard before eviction
// ---------------------------------------------------------------------------

test('GpuStagingPool: peak-burst trimming calls .destroy(), honors trimToBytes(0) past minWarmChunks, and scales under pressure', () => {
  const { device, createdBuffers, queueWrites } = createTrackingDevice({
    allocateBacking: false,
    maxBufferSize: 12 * MiB,
    rejectSabWriteBuffer: true,
  });

  const pool = new GpuStagingPool({
    device,
    chunkSize: 2 * MiB,
    maxPoolBytes: 24 * MiB,
    maxWriteChunkBytes: 4 * MiB,
    framesInFlight: 2,
    minWarmChunks: 1,
    idleShrinkFrames: 4,
    mode: STAGING_MODE.WRITE_BUFFER,
  });

  // Frame 0: burst of 1 standard chunk + 1x 8 MiB large slab + SAB upload allocating 4 MiB scratch.
  pool.beginFrame(0);
  const enc = device.createCommandEncoder();
  const dstBuf = device.createBuffer({ size: 8 * MiB, usage: 0x0008 });
  const sab = new SharedArrayBuffer(512 * KiB);
  new Uint8Array(sab).fill(0x5a);
  pool.stageBufferUpload(enc, dstBuf, 0, new Uint8Array(sab));
  const largeSlice = pool.allocate(8 * MiB, 256);
  assert.equal(largeSlice.isLargeSlab, true);
  pool.endFrame();

  // Advance past framesInFlight so both chunks move to recycled.
  pool.beginFrame(2);
  pool.endFrame();
  assert.equal(pool.getTrimmableBytes(), 2 * MiB + 8 * MiB + 512 * KiB);

  // Allocation exceeding device.limits.maxBufferSize must fail BEFORE evicting warm chunks!
  const beforeMaxBufErr = pool.getStats();
  assert.throws(
    () => pool.allocate(16 * MiB, 256),
    (err) => err instanceof RangeError && /maxBufferSize/i.test(err.message)
  );
  assert.equal(pool.getStats().recycledBytes, beforeMaxBufErr.recycledBytes);
  assert.equal(pool.getStats().evictedCount, beforeMaxBufErr.evictedCount);

  // Moderate pressure trims idle pool down to 50% (12 MiB) & caps write chunks to 2 MiB.
  const modRes = pool.onMemoryPressure('elevated');
  assert.equal(modRes.level, 'elevated');
  assert.equal(modRes.maxWriteChunkBytes, 2 * MiB);

  // Verify a 3 MiB writeBuffer upload under elevated pressure chunks into <= 2 MiB calls!
  queueWrites.length = 0;
  pool.beginFrame(3);
  pool.stageBufferUpload(enc, dstBuf, 0, new Uint8Array(3 * MiB));
  pool.endFrame();
  assert.ok(queueWrites.length >= 2);
  assert.ok(queueWrites.every((w) => w.byteLength <= 2 * MiB));

  // Advance frames so chunks become idle again, then trigger CRITICAL pressure -> trims to 0
  // (destroying even the last minWarmChunks buffer + CPU upload scratch).
  pool.beginFrame(5);
  pool.endFrame();
  const beforeCritTrimmable = pool.getTrimmableBytes();
  assert.ok(beforeCritTrimmable > 0);
  const critRes = pool.onMemoryPressure('critical');
  assert.equal(critRes.level, 'critical');
  assert.equal(critRes.maxIdleBytes, 0);
  assert.equal(critRes.maxWriteChunkBytes, 1 * MiB);
  assert.equal(pool.getTrimmableBytes(), 0);
  assert.equal(pool.getStats().recycledChunks, 0);
  assert.equal(pool.getStats().allocatedBytes, 0);
  assert.equal(pool._uploadScratch, null);

  // Every staging GPUBuffer ever allocated (excluding dstBuf) must have had .destroy() called!
  const stagingBufs = createdBuffers.filter((b) => b !== dstBuf);
  assert.ok(stagingBufs.length >= 2);
  for (const b of stagingBufs) {
    assert.equal(b.destroyed, true, `staging buffer ${b.id} must be destroyed`);
    assert.equal(b.destroyCount, 1);
  }

  // While in critical pressure, a newly retired chunk is immediately destroyed when recycled
  // so idle pool stays strictly at 0 bytes without blocking lossless active uploads.
  pool.beginFrame(6);
  const activeUnderCrit = pool.allocate(256 * KiB);
  assert.ok(activeUnderCrit.buffer);
  pool.endFrame();
  pool.beginFrame(8); // rotates frame 6 chunk to recycled -> immediately evicted & destroyed!
  pool.endFrame();
  assert.equal(pool.getStats().recycledBytes, 0);
  assert.equal(pool.getStats().allocatedBytes, 0);

  // Returning to normal restores 4 MiB chunk cap and warm idle retention.
  const normRes = pool.onMemoryPressure('normal');
  assert.equal(normRes.maxWriteChunkBytes, 4 * MiB);
  assert.equal(normRes.maxIdleBytes, 24 * MiB);

  // Verify idle upload scratch is released automatically after idleShrinkFrames elapses.
  pool.beginFrame(9);
  pool.stageBufferUpload(enc, dstBuf, 0, new Uint8Array(sab));
  assert.ok(pool._uploadScratch !== null);
  pool.endFrame();
  pool.beginFrame(14); // 14 - 9 = 5 >= idleShrinkFrames (4)
  assert.equal(pool._uploadScratch, null, 'idle CPU upload scratch must shrink after idleShrinkFrames');
  pool.endFrame();

  pool.destroy();
});

// ---------------------------------------------------------------------------
// 2. GpuStagingPool: onDeviceLost & reset(newDevice) with in-flight mapAsync,
//    rejecting/throwing mapAsync, throwing getMappedRange, and stale fences
// ---------------------------------------------------------------------------

test('GpuStagingPool: onDeviceLost and reset(newDevice) safely handle in-flight mapAsync, rejections, and stale fences without unhandled rejections', async () => {
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);

  try {
    const mapDeferreds = [];
    const first = createTrackingDevice({
      label: 'lost-dev',
      manualFences: true,
      throwOnDestroy: true,
      throwOnUnmap: true,
      onMapAsync(buf) {
        const d = createDeferred();
        mapDeferreds.push({ buf, deferred: d });
        return d.promise;
      },
    });

    const pool = new GpuStagingPool({
      device: first.device,
      chunkSize: 4096,
      maxPoolBytes: 32768,
      framesInFlight: 2,
      mode: STAGING_MODE.MAPPED,
    });

    // Frame 0: allocate in mapped mode, end frame (unmap throws on lost device -> caught!).
    pool.beginFrame(0);
    const s0 = pool.allocate(512);
    s0.view.fill(0xab);
    pool.endFrame();
    assert.equal(first.pendingFences.length, 1);

    // Resolve GPU fence -> kicks off in-flight mapAsync promise.
    first.pendingFences[0].resolve();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(mapDeferreds.length, 1);

    // Frame 1: allocate another chunk whose fence is STILL pending when device is lost.
    pool.beginFrame(1);
    pool.allocate(512);
    pool.endFrame();
    assert.equal(first.pendingFences.length, 2);

    // Trigger onDeviceLost while BOTH mapAsync and onSubmittedWorkDone are still pending!
    pool.onDeviceLost();
    assert.equal(pool.getStats().deviceLost, true);
    assert.equal(pool.getStats().allocatedBytes, 0);
    assert.equal(pool.getStats().activeChunks, 0);
    assert.equal(pool.getStats().inFlightChunks, 0);
    assert.equal(pool.getStats().recycledChunks, 0);
    assert.equal(pool.getTrimmableBytes(), 0);
    for (const buf of first.createdBuffers) {
      assert.equal(buf.destroyed, true, 'all lost-device buffers must be destroyed despite throwOnDestroy');
    }

    // Mutating operations throw cleanly while lost; release/prepareSubmit/endFrame stay safe.
    assert.throws(() => pool.allocate(64), /device lost/i);
    assert.throws(() => pool.beginFrame(2), /device lost/i);
    assert.equal(pool.release(s0), false);
    pool.prepareSubmit();
    assert.equal(pool.endFrame().chunksRetired, 0);

    // Recover onto a fresh device via reset(newDevice).
    const second = createTrackingDevice({ label: 'recovered-dev' });
    pool.reset(second.device);
    assert.equal(pool.getStats().deviceLost, false);

    // Now settle the STALE mapAsync (one resolves, plus reject another) and STALE fence from lost-dev!
    mapDeferreds[0].deferred.resolve();
    first.pendingFences[1].reject(new Error('device lost fence'));
    await new Promise((r) => setTimeout(r, 10));

    // Stale callbacks must NOT pollute the recovered pool's state!
    assert.equal(pool.getStats().recycledChunks, 0);
    assert.equal(pool.getStats().inFlightChunks, 0);
    assert.equal(pool.getStats().allocatedBytes, 0);

    // Fresh allocations on recovered device work normally.
    pool.beginFrame(0);
    const recoveredSlice = pool.allocate(1024);
    assert.equal(second.createdBuffers.includes(recoveredSlice.buffer), true);
    pool.endFrame();
    await pool.waitForPendingMaps();

    // Test mapAsync rejection & getMappedRange throw on live pool -> chunk is destroyed & reclaimed cleanly (no wedge, no unhandledRejection).
    const flaky = createTrackingDevice({
      label: 'flaky-dev',
      throwOnGetMappedRange: true,
    });
    const flakyPool = new GpuStagingPool({
      device: flaky.device,
      chunkSize: 4096,
      maxPoolBytes: 16384,
      framesInFlight: 1,
      mode: STAGING_MODE.MAPPED,
    });
    flakyPool.beginFrame(0);
    flakyPool.allocate(256);
    flakyPool.endFrame();
    await flakyPool.waitForPendingMaps();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(flakyPool.getStats().mapAsyncFailures, 1);
    assert.equal(flakyPool.getStats().allocatedBytes, 0);
    assert.equal(flaky.createdBuffers[0].destroyed, true);

    // Test synchronous throw from mapAsync() -> chunk destroyed cleanly, no escape.
    const syncThrowDev = createTrackingDevice({
      label: 'sync-throw-dev',
      syncThrowOnMapAsync: true,
    });
    const syncPool = new GpuStagingPool({
      device: syncThrowDev.device,
      chunkSize: 4096,
      maxPoolBytes: 16384,
      framesInFlight: 1,
      mode: STAGING_MODE.MAPPED,
    });
    syncPool.beginFrame(0);
    syncPool.allocate(256);
    syncPool.endFrame();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(syncPool.getStats().mapAsyncFailures, 1);
    assert.equal(syncPool.getStats().allocatedBytes, 0);
    assert.equal(syncThrowDev.createdBuffers[0].destroyed, true);

    pool.destroy();
    flakyPool.destroy();
    syncPool.destroy();

    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(unhandled, [], 'must never emit unhandledRejection across device loss or mapAsync errors');
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

// ---------------------------------------------------------------------------
// 3. WgpuStagingPool: combined backing+own budget, aux buffer critical trim,
//    maxBufferSize guard, post-destroy guards, and onDeviceLost
// ---------------------------------------------------------------------------

test('WgpuStagingPool: coordinates backing GpuStagingPool trimToBytes, reclaims _clearZeroBuffer during pending detile, guards maxBufferSize & destroy', () => {
  const { device, createdBuffers } = createTrackingDevice({
    allocateBacking: false,
    maxBufferSize: 8 * MiB,
    maxStorageBufferBindingSize: 8 * MiB,
  });

  const backing = new GpuStagingPool({
    device,
    chunkSize: 2 * MiB,
    maxPoolBytes: 16 * MiB,
    framesInFlight: 1,
    minWarmChunks: 1,
  });

  const helper = createWgpuStagingPool({
    device,
    backingPool: backing,
    maxPoolBytes: 16 * MiB,
  });

  // Populate backing with 2 MiB idle chunk and helper with 2x 2 MiB idle slabs.
  backing.beginFrame(0);
  backing.allocate(512 * KiB);
  backing.endFrame();
  backing.beginFrame(1);
  backing.endFrame();
  assert.equal(getTrimmableStagingBytes(backing, 0), 2 * MiB);

  const sA = helper.acquire(2 * MiB);
  const sB = helper.acquire(2 * MiB);
  helper.release(sA);
  helper.release(sB);
  assert.equal(helper.idleBytes, 4 * MiB);

  // Acquire > device.limits.maxBufferSize must throw BEFORE evicting sA or sB!
  assert.throws(
    () => helper.acquire(10 * MiB),
    (err) => err instanceof RangeError && /maxBufferSize/i.test(err.message)
  );
  assert.equal(helper.idleBytes, 4 * MiB);
  assert.equal(sA.buffer.destroyed, false);
  assert.equal(sB.buffer.destroyed, false);

  // Combined trim to 4 MiB keeps backing (2 MiB) + 1 own slab (2 MiB) = 4 MiB total!
  const modTrim = helper.trimIdleSlabs(4 * MiB, { level: 'moderate' });
  assert.equal(modTrim.remainingIdleBytes, 4 * MiB);
  assert.equal(helper.idleBytes, 2 * MiB);

  // Auxiliary buffers: under critical pressure WITH hasPendingGpuDetile=true,
  // _clearZeroBuffer MUST be destroyed while _gpuDetileSrcBuffer stays alive!
  const zeroBuf = helper.acquireClearZeroBuffer(device, 256 * KiB);
  const detileBuf = helper.acquireGpuDetileSrcBuffer(device, 256 * KiB);
  assert.ok(zeroBuf && detileBuf);

  const critRes = helper.onMemoryPressure('critical', { hasPendingGpuDetile: true });
  assert.equal(critRes.level, 'critical');
  assert.equal(zeroBuf.destroyed, true, '_clearZeroBuffer must be reclaimed under critical pressure even with pending detile');
  assert.equal(detileBuf.destroyed, false, '_gpuDetileSrcBuffer must remain alive while GPU detile is pending');
  assert.equal(backing.getTrimmableBytes(), 0, 'backing GpuStagingPool must be trimmed to 0 under critical pressure');
  assert.equal(helper.idleBytes, 0);

  // Standalone trimIdleStagingPool delegates to GpuStagingPool.trimToBytes cleanly.
  backing.onMemoryPressure('normal');
  backing.beginFrame(2);
  backing.allocate(1 * MiB);
  backing.endFrame();
  backing.beginFrame(3);
  backing.endFrame();
  assert.equal(trimIdleStagingPool(backing, 0, 'critical'), 2 * MiB);
  assert.equal(backing.getTrimmableBytes(), 0);

  // onDeviceLost destroys remaining detile buffer and clears device reference.
  helper.onDeviceLost();
  assert.equal(detileBuf.destroyed, true);
  assert.equal(helper.device, null);

  // Destroy guards prevent post-destroy scratch/aux buffer leaks.
  helper.destroy();
  assert.equal(helper.acquireDirectWriteScratch(1024), null);
  assert.equal(helper.acquireClearZeroBuffer(device, 1024), null);
  assert.equal(helper.acquireClearZeroScratch(1024), null);
  assert.equal(helper.acquireGpuDetileSrcBuffer(device, 1024), null);

  backing.destroy();
  assert.ok(createdBuffers.every((b) => b.destroyed));
});

// ---------------------------------------------------------------------------
// 4. DynamicUniformRing: 256B alignment, maxBufferSize/maxBindingSize,
//    zero/non-finite guards, same-frame wrap-around aliasing protection,
//    pressure trimming, and onDeviceLost + rebindDevice
// ---------------------------------------------------------------------------

test('DynamicUniformRing: enforces 256B alignment, maxBufferSize, zero/non-finite guards, and prevents same-frame wrap aliasing', () => {
  const { device } = createTrackingDevice({
    minUniformBufferOffsetAlignment: 256,
    maxUniformBufferBindingSize: 1024,
    maxBufferSize: 2048,
  });

  // Constructor rejects explicit byteSize or maxByteSize > device.limits.maxBufferSize.
  assert.throws(
    () => new DynamicUniformRing({ device, byteSize: 4096 }),
    (err) => err instanceof RangeError && /maxBufferSize/i.test(err.message)
  );
  assert.throws(
    () => new DynamicUniformRing({ device, byteSize: 1024, maxByteSize: 4096 }),
    (err) => err instanceof RangeError && /maxBufferSize/i.test(err.message)
  );

  // Default maxByteSize clamps automatically to device.limits.maxBufferSize (2048).
  const ring = new DynamicUniformRing({
    device,
    byteSize: 1024, // 4 x 256B
    framesInFlight: 2,
    allowWrap: true,
  });
  assert.equal(ring.alignment, 256);
  assert.equal(ring.maxByteSize, 2048);
  assert.equal(ring.maxBindingSize, 1024);

  // Zero-byte, negative, NaN, Infinity, and oversize (> maxBindingSize) allocations are rejected cleanly.
  assert.throws(() => ring.allocate(0), RangeError);
  assert.throws(() => ring.allocate(-16), RangeError);
  assert.throws(() => ring.allocate(NaN), RangeError);
  assert.throws(() => ring.allocate(Infinity), RangeError);
  assert.throws(() => ring.allocate(1028), RangeError);
  assert.throws(() => ring.pushConstants(new Uint8Array(0)), RangeError);
  assert.throws(() => ring.pushConstants(new Uint8Array(1028)), RangeError);

  // Same-frame aliasing test 1: 4 draws fill [0, 1024) WITHOUT flushing.
  // Draw 5 MUST NOT silently wrap to offset 0 and overwrite Draw 0's unflushed bytes!
  // Since maxByteSize is 2048, it must grow to 2048 and place Draw 5 at offset 1024!
  ring.beginFrame(0);
  const d0 = ring.pushConstants(new Uint32Array([0x1000, 1, 2, 3]));
  const d1 = ring.pushConstants(new Uint32Array([0x1001, 4, 5, 6]));
  const d2 = ring.pushConstants(new Uint32Array([0x1002, 7, 8, 9]));
  const d3 = ring.pushConstants(new Uint32Array([0x1003, 10, 11, 12]));
  assert.equal(d0.dynamicOffset, 0);
  assert.equal(d3.dynamicOffset, 768);

  const d4 = ring.pushConstants(new Uint32Array([0x1004, 13, 14, 15]));
  assert.equal(d4.wrapped, false, 'must NOT wrap onto unflushed Draw 0 data');
  assert.equal(d4.dynamicOffset, 1024);
  assert.equal(d4.dynamicOffset % 256, 0);
  assert.ok(ring.getStats().aliasingWrapsPrevented >= 1);

  // Flush and verify Draw 0..4 all survived intact with zero aliasing!
  ring.flush();
  const gpuWords = new Uint32Array(ring.currentBuffer._data.buffer);
  assert.equal(gpuWords[0], 0x1000);
  assert.equal(gpuWords[256 / 4], 0x1001);
  assert.equal(gpuWords[512 / 4], 0x1002);
  assert.equal(gpuWords[768 / 4], 0x1003);
  assert.equal(gpuWords[1024 / 4], 0x1004);

  // Same-frame aliasing test 2: wrap after flush into clean head [0, 1024),
  // then keep pushing until hitting the unflushed tail [1280, 2048) -> must NOT overwrite tail!
  // Cursor is now at 1280 after flushing [0, 1280).
  ring.beginBatch();
  const t0 = ring.pushConstants(new Uint32Array([0x2000, 0, 0, 0])); // [1280, 1536)
  const t1 = ring.pushConstants(new Uint32Array([0x2001, 0, 0, 0])); // [1536, 1792)
  const t2 = ring.pushConstants(new Uint32Array([0x2002, 0, 0, 0])); // [1792, 2048)
  const h0 = ring.pushConstants(new Uint32Array([0x2003, 0, 0, 0])); // wraps -> [0, 256)
  assert.equal(h0.wrapped, true);
  assert.equal(h0.dynamicOffset, 0);
  ring.pushConstants(new Uint32Array([0x2004, 0, 0, 0])); // [256, 512)
  ring.pushConstants(new Uint32Array([0x2005, 0, 0, 0])); // [512, 768)
  ring.pushConstants(new Uint32Array([0x2006, 0, 0, 0])); // [768, 1024)
  ring.pushConstants(new Uint32Array([0x2007, 0, 0, 0])); // [1024, 1280)
  // Next push would advance into [1280, 1536) which holds unflushed t0 -> must throw RangeError (at maxByteSize, no spill)!
  assert.throws(
    () => ring.pushConstants(new Uint32Array([0x9999, 0, 0, 0])),
    RangeError
  );
  ring.endBatch();

  // Verify t0..t2 and h0 were never corrupted!
  const gpuWords2 = new Uint32Array(ring.currentBuffer._data.buffer);
  assert.equal(gpuWords2[0], 0x2003);
  assert.equal(gpuWords2[1280 / 4], 0x2000);
  assert.equal(gpuWords2[1536 / 4], 0x2001);
  assert.equal(gpuWords2[1792 / 4], 0x2002);

  ring.destroy();
});

test('DynamicUniformRing: onMemoryPressure trims non-in-flight slots with .destroy(), and onDeviceLost + rebindDevice isolates stale fences', async () => {
  const first = createTrackingDevice({
    label: 'ring-dev-1',
    throwOnDestroy: true,
    minUniformBufferOffsetAlignment: 256,
  });

  const ring = new DynamicUniformRing({
    device: first.device,
    byteSize: 512,
    minSlotBytes: 512,
    maxByteSize: 4096,
    framesInFlight: 3,
    allowSpill: true,
    maxRingBytes: 8192,
  });

  // Burst on Frame 0 grows capacity 512 -> 4096 and creates a spill page.
  ring.beginFrame(0);
  for (let i = 0; i < 18; i += 1) {
    ring.pushConstants(new Uint32Array([i, 1, 2, 3]));
  }
  const f0Fence = createDeferred();
  ring.endFrame(0, { fence: f0Fence.promise, deferReclaim: true });

  // Frame 1 rotates to slot 1 (grows to 4096) and stays in-flight.
  ring.beginFrame(1);
  const slot1Buf = ring.currentBuffer;
  ring.pushConstants(new Uint32Array([99, 0, 0, 0]));
  const f1Fence = createDeferred();
  ring.endFrame(1, { fence: f1Fence.promise });

  // Resolve Frame 0's fence -> slot 0 is now idle (!inFlight), slot 1 is still inFlight, slot 2 was never used (!inFlight).
  f0Fence.resolve();
  await new Promise((r) => setTimeout(r, 0));

  const trimRes = ring.onMemoryPressure('critical');
  assert.equal(trimRes.level, 'critical');
  assert.equal(trimRes.capacity, 512);
  assert.ok(trimRes.reclaimedBytes > 0);
  assert.ok(trimRes.reclaimedPages >= 1, 'idle slot 0 spill pages must be destroyed immediately');
  assert.equal(slot1Buf.destroyed, false, 'in-flight slot 1 buffer must NOT be destroyed while GPU reads it');

  // Trigger onDeviceLost while f1Fence is STILL pending!
  ring.onDeviceLost();
  assert.equal(ring.getStats().deviceLost, true);
  assert.equal(ring.getStats().allocatedGpuBytes, 0);
  assert.equal(slot1Buf.destroyed, true, 'onDeviceLost must destroy all buffers even when buffer.destroy() throws');
  assert.throws(() => ring.pushConstants(new Uint32Array([1, 2, 3, 4])), /device lost/i);

  // Rebind to a new device with stricter 512B alignment!
  const second = createTrackingDevice({
    label: 'ring-dev-2',
    minUniformBufferOffsetAlignment: 512,
    maxBufferSize: 4096,
  });
  ring.rebindDevice(second.device);
  assert.equal(ring.getStats().deviceLost, false);
  assert.equal(ring.alignment, 512);

  // Resolve stale fence from first device -> must NOT mutate recovered slot!
  f1Fence.resolve();
  await new Promise((r) => setTimeout(r, 0));

  ring.beginFrame(0);
  const a0 = ring.pushConstants(new Uint32Array([0x7777, 1, 2, 3]));
  const a1 = ring.pushConstants(new Uint32Array([0x8888, 4, 5, 6]));
  assert.equal(a0.dynamicOffset, 0);
  assert.equal(a1.dynamicOffset, 512, 'rebindDevice must honor stricter 512B alignment on recovered device');
  ring.flush();
  assert.equal(second.queueWrites.length, 1);

  ring.destroy();
});

// ---------------------------------------------------------------------------
// 5. MemoryPressureController: tier transitions, hysteresis watermarks,
//    multi-sample recovery cooldown, and border-oscillation prevention
// ---------------------------------------------------------------------------

test('MemoryPressureController: hysteresis watermarks & minRecoverySamples prevent tier oscillation at soft/hard boundaries', () => {
  assert.equal(DEFAULT_HYSTERESIS_RATIO, 0.85);

  const transitions = [];
  let bytes = 0;
  let untrimmableFloor = 0;

  const mp = createMemoryPressureController({
    softLimitBytes: 10000,
    hardLimitBytes: 16000,
    hysteresisRatio: 0.8, // normalRecovery = 8000, moderateRecovery = 12800
    minRecoverySamples: 2,
    onLevelChange(next, prev, total) {
      transitions.push({ prev, next, total });
    },
  });

  assert.equal(mp.normalRecoveryBytes, 8000);
  assert.equal(mp.moderateRecoveryBytes, 12800);
  assert.equal(mp.minRecoverySamples, 2);

  mp.registerPool({
    name: 'streaming-cache',
    priority: 100,
    getBytes: () => bytes,
    trimToBytes(target) {
      const next = Math.max(untrimmableFloor, Math.min(bytes, target));
      const reclaimed = Math.max(0, bytes - next);
      bytes = next;
      return reclaimed;
    },
  });

  // 1) Spike past softLimit (10500) -> immediate NORMAL -> MODERATE; trims down to 10000 (softLimit).
  //    Because 10000 > normalRecoveryBytes (8000), controller MUST remain in MODERATE (no flapping!).
  bytes = 10500;
  assert.equal(mp.notifyAllocation(500), 500);
  assert.equal(bytes, 10000);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);

  // Staying at 9000 (between normalRecovery=8000 and softLimit=10000) does NOT flap back to NORMAL!
  bytes = 9000;
  assert.equal(mp.notifyAllocation(0), 0);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);

  // Dropping to 7500 (<= 8000) for only 1 sample holds MODERATE (minRecoverySamples=2).
  bytes = 7500;
  assert.equal(mp.notifyAllocation(0), 0);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);
  assert.equal(mp.getStats().recoveryStreak, 1);

  // Brief bounce back to 8500 resets the recovery streak!
  bytes = 8500;
  assert.equal(mp.notifyAllocation(0), 0);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);
  assert.equal(mp.getStats().recoveryStreak, 0);

  // Sustained drop below 8000 for 2 consecutive samples transitions MODERATE -> NORMAL!
  bytes = 7500;
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL);

  // 2) Spike past hardLimit (17000) with untrimmableFloor = 13500 (> moderateRecoveryBytes 12800):
  //    Immediate transition to CRITICAL, stays CRITICAL until below moderateRecoveryBytes (12800).
  bytes = 17000;
  untrimmableFloor = 13500;
  mp.notifyAllocation(9500);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL);

  // Still above moderateRecoveryBytes (12800) -> stays CRITICAL.
  bytes = 13000;
  mp.enforceBudget(14000);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL);

  // Drops to 9500 (<= 12800, > 8000) for 2 samples -> steps down CRITICAL -> MODERATE (not NORMAL!).
  untrimmableFloor = 0;
  bytes = 9500;
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL);
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);

  // 'elevated' and 'low' alias normalization works cleanly.
  const elevRes = mp.applyPressure('elevated');
  assert.equal(elevRes.requestedLevel, PRESSURE_LEVEL.MODERATE);
  const lowRes = mp.applyPressure('low');
  assert.equal(lowRes.requestedLevel, PRESSURE_LEVEL.NORMAL);
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL);

  // onDeviceLost resets level and recovery streak while preserving pools.
  mp.applyPressure('critical');
  mp.onDeviceLost();
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL);
  assert.equal(mp.poolCount, 1);
  assert.ok(transitions.length >= 4);
  assert.equal(mp.getStats().levelTransitions, transitions.length);

  mp.destroy();
});

// ---------------------------------------------------------------------------
// 6. End-to-end sustained 3D-world frame streaming: MemoryPressureController +
//    GpuStagingPool + WgpuStagingPool + DynamicUniformRing bounded RAM/VRAM
// ---------------------------------------------------------------------------

test('Sustained 3D-world frame streaming: coordinated pools stay strictly bounded and .destroy() excess buffers', () => {
  const { device, createdBuffers } = createTrackingDevice({ allocateBacking: false });
  const staging = new GpuStagingPool({
    device,
    chunkSize: 2 * MiB,
    maxPoolBytes: 16 * MiB,
    framesInFlight: 3,
    minWarmChunks: 1,
    idleShrinkFrames: 8,
  });
  const helper = createWgpuStagingPool({
    device,
    backingPool: staging,
    maxPoolBytes: 16 * MiB,
  });
  const ring = new DynamicUniformRing({
    device,
    byteSize: 256 * KiB,
    minSlotBytes: 256 * KiB,
    maxByteSize: 4 * MiB,
    framesInFlight: 3,
    shrinkAfterIdleFrames: 8,
  });
  const mp = createMemoryPressureController({
    softLimitBytes: 8 * MiB,
    hardLimitBytes: 12 * MiB,
    moderateTargetBytes: 4 * MiB,
    criticalTargetBytes: 0,
  });

  mp.registerPool({
    name: 'staging-idle',
    priority: 80,
    getBytes: () => helper.getTrimmableBytes(),
    trimToBytes: (target, level) => helper.trimIdleSlabs(target, { level }).bytesReclaimed,
  });
  mp.registerPool({
    name: 'uniform-ring-idle',
    priority: 40,
    getBytes: () => ring.getTrimmableBytes(),
    trimToBytes: (target, level) => ring.trimToBytes(target, { level }).reclaimedBytes,
  });

  // Burst frames (0..2): heavy texture + CBV streaming.
  const drawOut = { buffer: null, offset: 0, dynamicOffset: 0, size: 0, paddedSize: 0, alignedSize: 0 };
  const sliceOut = { buffer: null, offset: 0, size: 0, alignedSize: 0 };
  const uniformPayload = new Float32Array(16);

  for (let frame = 0; frame < 3; frame += 1) {
    staging.beginFrame(frame);
    ring.beginFrame(frame);
    staging.allocate(4 * MiB, 256, sliceOut);
    for (let d = 0; d < 1200; d += 1) {
      ring.pushConstantsInto(uniformPayload, drawOut);
    }
    ring.flush();
    staging.endFrame();
    ring.endFrame(frame);
  }

  // Advance quiet frames (3..15) so burst slabs & uniform slots retire and shrink cleanly.
  for (let frame = 3; frame < 16; frame += 1) {
    staging.beginFrame(frame);
    ring.beginFrame(frame);
    ring.pushConstantsInto(uniformPayload, drawOut);
    ring.flush();
    staging.endFrame();
    ring.endFrame(frame);
    mp.notifyAllocation(0);
  }

  // After burst subsides + pressure enforcement, GPU footprint must shrink back to steady state!
  assert.ok(staging.getStats().allocatedBytes <= 4 * MiB);
  assert.equal(ring.capacity, 256 * KiB);
  assert.equal(ring.getStats().allocatedGpuBytes, 3 * 256 * KiB);

  // Critical pressure drops idle staging to 0 and keeps ring at minSlotBytes.
  const crit = mp.applyPressure('critical');
  assert.equal(staging.getTrimmableBytes(), 0);
  assert.equal(helper.idleBytes, 0);
  assert.ok(crit.bytesAfter <= 3 * 256 * KiB);

  staging.destroy();
  helper.destroy();
  ring.destroy();
  mp.destroy();

  assert.ok(createdBuffers.length > 0);
  for (const b of createdBuffers) {
    assert.equal(b.destroyed, true, `buffer ${b.id} (${b.label}) must be destroyed`);
    assert.equal(b.destroyCount, 1);
  }
});

// ---------------------------------------------------------------------------
// 7. Classic Web Worker VM (importScripts) dual compatibility across all 4 modules
// ---------------------------------------------------------------------------

test('Classic Web Worker VM (importScripts): all 4 hardened modules load twice cleanly with zero lexical leaks and full API parity', () => {
  const files = [
    'memory_pressure.js',
    'staging_pool.js',
    'wgpu_staging_pool.js',
    'uniform_ring.js',
  ];

  const sandbox = {
    console,
    performance,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };

  assert.equal(typeof ctx.require, 'undefined');
  assert.equal(typeof ctx.module, 'undefined');

  // Double importScripts verifies strict IIFE isolation (zero top-level const/let/class leaks).
  ctx.importScripts(...files);
  ctx.importScripts(...files);

  const summary = vm.runInContext(
    `(() => {
      const dev = {
        limits: { minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536, maxBufferSize: 8 * 1024 * 1024 },
        createBuffer(desc) {
          return { size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
        },
        queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
      };
      const mp = PlayGta6MemoryPressure.createMemoryPressureController({
        softLimitBytes: 4096, hardLimitBytes: 8192, hysteresisRatio: 0.75, minRecoverySamples: 2,
      });
      const sp = new PlayGta6StagingPool.GpuStagingPool({ device: dev, chunkSize: 1024, maxPoolBytes: 8192 });
      const wsp = PlayGta6WgpuStagingPool.createWgpuStagingPool({ device: dev, backingPool: sp, maxPoolBytes: 8192 });
      const ur = new PlayGta6UniformRing.DynamicUniformRing({ device: dev, byteSize: 1024, maxByteSize: 4096, framesInFlight: 2 });

      sp.beginFrame(0);
      sp.allocate(256);
      sp.endFrame();
      sp.beginFrame(3);
      sp.endFrame();
      const trimBytes = sp.trimToBytes(0, { level: 'critical' }).reclaimedBytes;

      ur.beginFrame(0);
      const alloc = ur.pushConstants(new Uint32Array([1, 2, 3, 4]));
      ur.flush();
      ur.onDeviceLost();
      ur.rebindDevice(dev);

      sp.onDeviceLost();
      sp.reset(dev);
      wsp.onDeviceLost();
      mp.onDeviceLost();

      const ok = {
        hasMp: typeof mp.normalRecoveryBytes === 'number' && mp.normalRecoveryBytes === 3072,
        hasSp: typeof sp.trimToBytes === 'function' && typeof sp.onDeviceLost === 'function' && trimBytes === 1024,
        hasWsp: typeof wsp.onDeviceLost === 'function',
        hasUr: typeof ur.onDeviceLost === 'function' && typeof ur.rebindDevice === 'function' && alloc.dynamicOffset === 0,
      };
      sp.destroy();
      wsp.destroy();
      ur.destroy();
      mp.destroy();
      return ok;
    })()`,
    ctx
  );

  assert.deepEqual(
    { ...summary },
    {
      hasMp: true,
      hasSp: true,
      hasWsp: true,
      hasUr: true,
    }
  );
});
