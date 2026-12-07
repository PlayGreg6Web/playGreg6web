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

const { GpuStagingPool, STAGING_MODE } = stagingPoolMod;
const {
  WgpuStagingPool,
  createWgpuStagingPool,
  DEFAULT_IDLE_SHRINK_FRAMES,
} = wgpuStagingPoolMod;
const { DynamicUniformRing } = uniformRingMod;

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

function createMock3dDevice(opts = {}) {
  const createdBuffers = [];
  const queueWrites = [];
  const textureWrites = [];
  const copyBufferCalls = [];
  const pendingFences = [];
  let nextId = 1;

  const device = {
    label: opts.label || 'mock-3d-device',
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
      const backing = opts.allocateBacking !== false ? new ArrayBuffer(desc.size) : null;
      const buf = {
        id,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        unmapCount: 0,
        mapAsyncCount: 0,
        _data: backing ? new Uint8Array(backing) : null,
        getMappedRange() {
          if (opts.throwOnInitialGetMappedRange) {
            throw new Error('getMappedRange OOM on mappedAtCreation');
          }
          if (buf.destroyed) {
            throw new Error('Cannot getMappedRange on destroyed buffer');
          }
          return backing || new ArrayBuffer(desc.size);
        },
        unmap() {
          buf.unmapCount += 1;
        },
        mapAsync() {
          buf.mapAsyncCount += 1;
          return Promise.resolve();
        },
        destroy() {
          buf.destroyCount += 1;
          buf.destroyed = true;
          if (opts.throwOnDestroy) {
            throw new Error('destroy threw on lost device');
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
    queue: opts.noQueue
      ? undefined
      : {
          writeBuffer(buffer, bufferOffset, data) {
            if (
              opts.rejectSabWriteBuffer &&
              typeof SharedArrayBuffer !== 'undefined' &&
              (data instanceof SharedArrayBuffer || (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer))
            ) {
              throw new TypeError('WebGPU legacy runtime: queue.writeBuffer rejects SharedArrayBuffer');
            }
            assert.equal(bufferOffset % 4, 0, `writeBuffer offset ${bufferOffset} must be 4-byte aligned`);
            const bytes =
              data instanceof Uint8Array
                ? data
                : ArrayBuffer.isView(data)
                  ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
                  : new Uint8Array(data);
            assert.equal(bytes.byteLength % 4, 0, `writeBuffer length ${bytes.byteLength} must be 4-byte aligned`);
            queueWrites.push({
              buffer,
              bufferOffset,
              byteLength: bytes.byteLength,
              bytes: opts.recordBytes ? bytes.slice() : null,
            });
            if (buffer._data && bufferOffset + bytes.byteLength <= buffer._data.byteLength) {
              buffer._data.set(bytes, bufferOffset);
            }
          },
          writeTexture(dst, data, layout, size) {
            textureWrites.push({ dst, data, layout, size });
          },
          submit() {},
          onSubmittedWorkDone() {
            if (opts.manualFences) {
              const d = createDeferred();
              pendingFences.push(d);
              return d.promise;
            }
            return Promise.resolve();
          },
        },
  };

  return { device, createdBuffers, queueWrites, textureWrites, copyBufferCalls, pendingFences };
}

// ---------------------------------------------------------------------------
// 1. GpuStagingPool: 3D-world burst shrink (MRU standard chunks + oversized
//    scratch decay + pressure scratch cap + zero wasted mapAsync under critical)
// ---------------------------------------------------------------------------

test('GpuStagingPool 3D streaming: MRU standard chunk reuse lets cold burst chunks age out and shrinks oversized CPU scratch', () => {
  const { device, createdBuffers } = createMock3dDevice({
    allocateBacking: false,
    rejectSabWriteBuffer: true,
  });
  const pool = new GpuStagingPool({
    device,
    chunkSize: 1 * MiB,
    maxPoolBytes: 32 * MiB,
    maxWriteChunkBytes: 4 * MiB,
    largeSlabMinBytes: 2 * MiB,
    framesInFlight: 2,
    minWarmChunks: 1,
    idleEvictFrames: 6,
    idleShrinkFrames: 6,
    mode: STAGING_MODE.WRITE_BUFFER,
  });

  const enc = device.createCommandEncoder();
  const dstBuf = device.createBuffer({ size: 8 * MiB, usage: 0x0008 });

  // Frame 0: 3D world-load burst allocates 8 standard 1 MiB chunks (8 MiB) + 2x 4 MiB large slabs (8 MiB)
  // plus an oversized 2 MiB SAB upload that grows _uploadScratch to 2 MiB.
  pool.beginFrame(0);
  const sliceOut = { buffer: null, offset: 0, size: 0, alignedSize: 0 };
  for (let i = 0; i < 8; i += 1) {
    pool.allocate(900 * KiB, 256, sliceOut); // forces 8 distinct 1 MiB standard chunks
  }
  pool.allocate(4 * MiB, 256, sliceOut);
  pool.allocate(4 * MiB, 256, sliceOut);
  const sabBig = new Uint8Array(new SharedArrayBuffer(2 * MiB));
  pool.stageBufferUpload(enc, dstBuf, 0, sabBig, { out: sliceOut });
  pool.endFrame();

  assert.equal(pool._uploadScratch.byteLength, 2 * MiB);
  const peakBurstBytes = pool.getStats().allocatedBytes;
  assert.ok(peakBurstBytes >= 16 * MiB && peakBurstBytes <= 32 * MiB);

  // Frames 1..15: steady-state 3D gameplay needs only 1 standard chunk/frame + tiny 64B SAB copy.
  // Because MRU pop() reuses only the hot framesInFlight working set (2 chunks), the other 6 burst
  // standard chunks + both 4 MiB large slabs MUST age out and destroy, AND the 2 MiB _uploadScratch
  // MUST shrink back down despite ongoing tiny 64B scratch uploads!
  const tinySab = new Uint8Array(new SharedArrayBuffer(64));
  for (let frame = 1; frame <= 15; frame += 1) {
    pool.beginFrame(frame);
    pool.stageBufferUpload(enc, dstBuf, 0, tinySab, { out: sliceOut });
    pool.endFrame();
  }

  const afterSteady = pool.getStats();
  assert.ok(
    afterSteady.allocatedBytes <= 3 * MiB,
    `burst standard chunks & large slabs must shrink back to <= 3 MiB working set, got ${afterSteady.allocatedBytes}`
  );
  assert.equal(afterSteady.idleLargeSlabs, 0, 'idle 4 MiB burst slabs must be destroyed');
  assert.ok(
    pool._uploadScratch === null || pool._uploadScratch.byteLength <= 256 * KiB,
    `oversized 2 MiB scratch must shrink during tiny-only steady state, got ${pool._uploadScratch && pool._uploadScratch.byteLength}`
  );

  // Verify moderate pressure immediately trims oversized _uploadScratch > 2 MiB chunk cap.
  pool.beginFrame(16);
  const sab3m = new Uint8Array(new SharedArrayBuffer(3 * MiB));
  pool.stageBufferUpload(enc, dstBuf, 0, sab3m, { out: sliceOut });
  assert.ok(pool._uploadScratch && pool._uploadScratch.byteLength >= 3 * MiB);
  pool.endFrame();

  const modRes = pool.onMemoryPressure('moderate');
  assert.equal(modRes.maxWriteChunkBytes, 2 * MiB);
  assert.ok(modRes.scratchBytesReclaimed >= 3 * MiB);
  assert.equal(pool._uploadScratch, null);

  pool.destroy();
  const stagingBufs = createdBuffers.filter((b) => b !== dstBuf);
  assert.ok(stagingBufs.every((b) => b.destroyed && b.destroyCount === 1));
});

test('GpuStagingPool mapped mode: zero wasted mapAsync under critical pressure, full-slab view reuse, and zero leak on getMappedRange/queue errors', async () => {
  // 1) Critical pressure skips wasted mapAsync IPC on GPU-completed chunks & full-slab view avoids subarray alloc.
  const first = createMock3dDevice({ allocateBacking: true, manualFences: true });
  const pool = new GpuStagingPool({
    device: first.device,
    chunkSize: 4096,
    maxPoolBytes: 32768,
    framesInFlight: 2,
    mode: STAGING_MODE.MAPPED,
  });

  pool.beginFrame(0);
  const fullSlice = pool.allocate(4096, 4);
  const activeChunk = pool._activeChunks[0];
  assert.strictEqual(fullSlice.view, activeChunk.mappedView, 'exact full-slab acquire reuses mappedView directly');
  pool.endFrame();

  // Switch to critical pressure while chunk is still in-flight, then resolve GPU fence!
  pool.onMemoryPressure('critical');
  first.pendingFences[0].resolve();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(first.createdBuffers[0].mapAsyncCount, 0, 'critical pressure must skip wasted mapAsync IPC');

  // Reclaim destroys the completed chunk directly without calling mapAsync.
  pool.beginFrame(1);
  assert.equal(first.createdBuffers[0].destroyed, true);
  assert.equal(first.createdBuffers[0].mapAsyncCount, 0);
  assert.equal(pool.getStats().allocatedBytes, 0);
  pool.endFrame();
  pool.destroy();

  // 2) getMappedRange() throw during _createChunk must destroy the newly created buffer (no GPU leak).
  const badMap = createMock3dDevice({ throwOnInitialGetMappedRange: true });
  const badMapPool = new GpuStagingPool({
    device: badMap.device,
    chunkSize: 4096,
    maxPoolBytes: 16384,
    mode: STAGING_MODE.MAPPED,
  });
  badMapPool.beginFrame(0);
  assert.throws(() => badMapPool.allocate(256), /getMappedRange OOM/);
  assert.equal(badMap.createdBuffers.length, 1);
  assert.equal(badMap.createdBuffers[0].destroyed, true, 'failed getMappedRange buffer must be destroyed');
  assert.equal(badMapPool.getStats().allocatedBytes, 0);
  badMapPool.destroy();

  // 3) stageTextureUpload validates device.queue.writeBuffer BEFORE allocating a chunk.
  const noQueue = createMock3dDevice({ noQueue: true });
  const noQueuePool = new GpuStagingPool({
    device: noQueue.device,
    chunkSize: 4096,
    maxPoolBytes: 16384,
    mode: STAGING_MODE.WRITE_BUFFER,
  });
  const enc = noQueue.device.createCommandEncoder();
  assert.throws(
    () =>
      noQueuePool.stageTextureUpload(enc, {}, new Uint8Array(256 * 4), {
        width: 64,
        height: 4,
        bytesPerRow: 256,
      }),
    TypeError
  );
  assert.equal(noQueue.createdBuffers.length, 0, 'must not allocate GPUBuffer before queue validation');
  assert.equal(noQueuePool.getStats().allocatedBytes, 0);
  noQueuePool.destroy();
});

// ---------------------------------------------------------------------------
// 2. WgpuStagingPool: idle slab/scratch/aux aging, non-pinning best-fit,
//    4-byte alignment, non-Uint8Array chunked writeBuffer, and device-lost safety
// ---------------------------------------------------------------------------

test('WgpuStagingPool 3D streaming: idleShrinkFrames retires burst slabs & aux buffers, tiny acquires do not pin huge slabs, and alignment/types stay exact', () => {
  assert.equal(DEFAULT_IDLE_SHRINK_FRAMES, 120);

  const { device, createdBuffers, queueWrites, textureWrites } = createMock3dDevice({
    allocateBacking: true,
    recordBytes: true,
    maxBufferSize: 16 * MiB,
    maxStorageBufferBindingSize: 32 * MiB,
  });

  const pool = createWgpuStagingPool({
    device,
    maxPoolBytes: 32 * MiB,
    maxIdleSlabs: 16,
    maxWriteBufferChunkBytes: 256,
    idleShrinkFrames: 5,
  });
  assert.equal(pool.idleShrinkFrames, 5);

  // 1) Non-4-byte alignment option still guarantees 4-byte aligned GPUBuffer size.
  const oddAlignSlab = pool.acquire(10, { alignment: 6 });
  assert.equal(oddAlignSlab.size % 4, 0);
  assert.equal(oddAlignSlab.size % 6, 0);
  assert.equal(oddAlignSlab.size, 12);
  pool.release(oddAlignSlab);

  // 2) Burst allocates an 8 MiB slab, then steady-state acquires 4 KiB slabs:
  //    4 KiB acquires must NOT pin the 8 MiB slab so beginFrame() retires it after idleShrinkFrames!
  pool.beginFrame(0);
  const burstSlab = pool.acquire(8 * MiB);
  const auxZero = pool.acquireClearZeroBuffer(device, 128 * KiB);
  const auxDetile = pool.acquireGpuDetileSrcBuffer(device, 256 * KiB);
  assert.ok(auxZero && auxDetile);
  pool.release(burstSlab);

  // acquireGpuDetileSrcBuffer must reject requests > device.limits.maxBufferSize even if <= maxStorageBufferBindingSize!
  assert.equal(pool.acquireGpuDetileSrcBuffer(device, 20 * MiB), null);

  for (let frame = 1; frame <= 6; frame += 1) {
    pool.beginFrame(frame);
    const tiny = pool.acquire(4 * KiB);
    assert.notStrictEqual(tiny, burstSlab, 'tiny 4 KiB acquire must NOT pin an 8 MiB burst slab');
    assert.equal(tiny.size, 4 * KiB);
    pool.release(tiny);
    pool.endFrame();
  }

  assert.equal(burstSlab.buffer.destroyed, true, '8 MiB burst slab must be destroyed after idleShrinkFrames');
  assert.ok(pool.idleBytes <= 8 * KiB);
  assert.ok(pool.getStats().idleSlabsReclaimed >= 1);

  // Reclaim idle aux buffers explicitly with hasPendingGpuDetile=false -> destroys both auxZero and auxDetile!
  const auxReclaim = pool.reclaimIdleSlabs(5, { reclaimAuxBuffers: true, hasPendingGpuDetile: false });
  assert.equal(auxZero.destroyed, true);
  assert.equal(auxDetile.destroyed, true);
  assert.ok(auxReclaim.auxBytesReclaimed >= 128 * KiB + 256 * KiB);

  // 3) Chunked writeBuffer handles Float32Array (non-Uint8Array view) with exact byte slicing & 4B alignment,
  //    AND safely skips a device-lost host.stagingPool without throwing!
  const lostBacking = new GpuStagingPool({ device, chunkSize: 4096, maxPoolBytes: 16384 });
  lostBacking.onDeviceLost();
  const dstBuf = device.createBuffer({ size: 2048, usage: 0x0008 });
  const f32 = new Float32Array(100); // 400 bytes > 256B chunk cap
  for (let i = 0; i < f32.length; i += 1) {
    f32[i] = i * 1.5;
  }
  const fakeHost = {
    device,
    stagingPool: lostBacking,
    _ensurePendingEncoder: () => device.createCommandEncoder(),
  };
  queueWrites.length = 0;
  pool.writeBuffer(fakeHost, dstBuf, 64, f32);
  assert.equal(queueWrites.length, 2, '400B Float32Array must split into 256B + 144B chunks');
  assert.equal(queueWrites[0].byteLength, 256);
  assert.equal(queueWrites[1].byteLength, 144);
  const readBackF32 = new Float32Array(dstBuf._data.buffer, 64, 100);
  for (let i = 0; i < 100; i += 1) {
    assert.equal(readBackF32[i], i * 1.5);
  }

  // 4) ClearTexture writeTexture fallback reuses cached zero-scratch subarray across identical copy sizes.
  const clearHost = {
    device: {
      queue: device.queue,
    },
    textures: new Map([
      [1, { width: 16, height: 16, depthOrArrayLayers: 2, mipLevelCount: 1, format: 'rgba8unorm', usage: 0x02 }],
    ]),
    _textureMeta: new Map(),
    _clearTextureStats: { cleared: 0, missing: 0, invalid: 0, renderPassClears: 0, copyClears: 0, writeTextureClears: 0, copies: 0 },
  };
  const clearRes = pool.clearTextureById(clearHost, 1);
  assert.equal(clearRes.status, 'cleared');
  assert.equal(clearRes.mode, 'writeTexture');
  assert.equal(textureWrites.length, 1);

  pool.onDeviceLost();
  assert.equal(pool.device, null);
  assert.equal(pool.totalBytes, 0);
  pool.destroy();
  lostBacking.destroy();

  const poolOwned = createdBuffers.filter((b) => b !== dstBuf);
  assert.ok(poolOwned.every((b) => b.destroyed));
});

// ---------------------------------------------------------------------------
// 3. DynamicUniformRing: 256B alignment, safe wrap-around across in-flight
//    frames, epoch-elapsed trim, zero-alloc hot loop, and device-lost rebind
// ---------------------------------------------------------------------------

test('DynamicUniformRing 3D streaming: 256B alignment, zero-alloc hot loop, safe wrap, epoch-elapsed reclaim, and clean device-lost rebind', () => {
  const first = createMock3dDevice({
    label: 'ring-3d-primary',
    minUniformBufferOffsetAlignment: 256,
    maxUniformBufferBindingSize: 65536,
    maxBufferSize: 8 * MiB,
    throwOnDestroy: true,
  });

  const ring = new DynamicUniformRing({
    device: first.device,
    byteSize: 4 * KiB,
    minSlotBytes: 4 * KiB,
    maxByteSize: 64 * KiB,
    framesInFlight: 3,
    allowSpill: true,
    maxRingBytes: 128 * KiB,
    shrinkAfterIdleFrames: 10,
  });

  const drawOut = { buffer: null, offset: 0, dynamicOffset: 0, size: 0, paddedSize: 0, alignedSize: 0 };
  const frameOut = { frameIndex: 0, slotIndex: 0, partitionIndex: 0, buffer: null, byteSize: 0, generation: 0, framesInFlight: 0 };
  const flushOut = { uploadedBytes: 0, bytesUploaded: 0, drawCount: 0, stagedWrites: 0, writeBufferCalls: 0, coalescedWrites: 0, dirtyRangesFlushed: 0 };
  const bgEntryOut = { binding: 0, resource: { buffer: null, offset: 0, size: 0 } };
  const payload = new Float32Array(20); // 80 bytes -> 256B aligned

  // Burst on Frame 0 grows slot 0 to 64 KiB + creates a spill page.
  ring.beginFrame(0, frameOut);
  for (let d = 0; d < 280; d += 1) {
    payload[0] = d + 1;
    ring.pushConstantsInto(payload, drawOut);
    assert.equal(drawOut.dynamicOffset % 256, 0, 'every dynamic offset must be 256-byte aligned');
    ring.createBindGroupEntryForAllocation(0, drawOut, bgEntryOut);
    assert.strictEqual(bgEntryOut.resource.buffer, drawOut.buffer);
    assert.equal(bgEntryOut.resource.size, 80);
  }
  ring.flush(flushOut);
  assert.ok(flushOut.uploadedBytes === 280 * 256);
  ring.endFrame(0, { deferReclaim: true });

  // Frame 1 stays genuinely in-flight on slot 1 (1 draw).
  ring.beginFrame(1, frameOut);
  const slot1Buf = ring.currentBuffer;
  payload[0] = 9999;
  ring.pushConstantsInto(payload, drawOut);
  ring.flush(flushOut);
  ring.endFrame(1);

  // Jump ahead to Frame 4 (4 - 0 = 4 >= framesInFlight=3 AND 4 - 1 = 3 >= framesInFlight=3):
  // Non-fenced slots 0 and 1 have elapsed their GPU epoch and MUST become trimmable immediately!
  ring.beginFrame(4, frameOut); // active slot = 4 % 3 = 1 (recycled & resized), slot 0 epoch elapsed!
  assert.equal(slot1Buf.destroyed, false, 'slot 1 reused at same capacity without destroying prematurely');
  assert.ok(ring.getTrimmableBytes() > 0, 'epoch-elapsed oversized slots & spill pages must report trimmable bytes');

  const trimRes = ring.onMemoryPressure('critical');
  assert.equal(trimRes.capacity, 4 * KiB);
  assert.ok(trimRes.reclaimedBytes > 0);
  assert.ok(trimRes.reclaimedPages >= 1);
  assert.equal(ring.getStats().liveSpillPages, 0);
  assert.equal(ring.getStats().allocatedGpuBytes, 3 * 4 * KiB);

  // reset() clears scratch references to destroyed buffers/chunks cleanly.
  ring.reset();
  assert.equal(ring._tmpOverflowAlloc.chunk, null);
  assert.equal(ring._tmpBeginFrameResult.buffer, null);

  // onDeviceLost() destroys all remaining buffers even when destroy() throws, clears scratch refs,
  // and rebindDevice() onto a stricter device (512B alignment, 2 KiB maxBufferSize) clamps limits cleanly!
  ring.onDeviceLost();
  assert.equal(ring.getStats().allocatedGpuBytes, 0);
  assert.equal(ring._tmpOverflowAlloc.chunk, null);
  assert.equal(ring._tmpBeginFrameResult.buffer, null);
  assert.equal(ring._retiredSlicePool.length, 0);
  assert.ok(first.createdBuffers.every((b) => b.destroyed));

  const constrained = createMock3dDevice({
    label: 'ring-3d-fallback',
    minUniformBufferOffsetAlignment: 512,
    maxUniformBufferBindingSize: 65536,
    maxBufferSize: 2048,
  });
  ring.rebindDevice(constrained.device);
  assert.equal(ring.alignment, 512);
  assert.equal(ring.maxByteSize, 2048);
  assert.equal(ring.maxBindingSize, 2048, 'maxBindingSize must clamp to new device maxBufferSize');
  assert.equal(ring.capacity, 2048);

  ring.beginFrame(0, frameOut);
  const r0 = ring.pushConstantsInto(payload, drawOut);
  assert.equal(r0.dynamicOffset, 0);
  const r1 = ring.pushConstantsInto(payload, drawOut);
  assert.equal(r1.dynamicOffset, 512);
  ring.flush(flushOut);
  assert.equal(flushOut.uploadedBytes, 1024);

  ring.destroy();
  assert.ok(constrained.createdBuffers.every((b) => b.destroyed && b.destroyCount === 1));
});

// ---------------------------------------------------------------------------
// 4. Dual Classic Web Worker (importScripts + globalThis.PlayGta6*) + Node CJS
// ---------------------------------------------------------------------------

test('Classic Web Worker VM (importScripts) + Node CommonJS dual compatibility for all 3 upload/ring modules', () => {
  const files = ['staging_pool.js', 'wgpu_staging_pool.js', 'uniform_ring.js'];
  const sandbox = { console, performance, setTimeout, clearTimeout };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  assert.equal(typeof ctx.require, 'undefined');
  assert.equal(typeof ctx.module, 'undefined');

  // Double importScripts verifies strict IIFE isolation (zero top-level const/let/class leaks).
  ctx.importScripts(...files);
  ctx.importScripts(...files);

  assert.deepEqual(Object.keys(ctx.PlayGta6StagingPool).sort(), Object.keys(stagingPoolMod).sort());
  assert.deepEqual(Object.keys(ctx.PlayGta6WgpuStagingPool).sort(), Object.keys(wgpuStagingPoolMod).sort());
  assert.deepEqual(Object.keys(ctx.PlayGta6UniformRing).sort(), Object.keys(uniformRingMod).sort());

  const vmResult = vm.runInContext(
    `(() => {
      const bufs = [];
      const dev = {
        limits: { minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536, maxBufferSize: 4 * 1024 * 1024 },
        createBuffer(desc) {
          const b = { size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
          bufs.push(b);
          return b;
        },
        queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
      };

      const sp = new PlayGta6StagingPool.GpuStagingPool({ device: dev, chunkSize: 4096, maxPoolBytes: 65536, idleEvictFrames: 2, minWarmChunks: 1 });
      const wsp = PlayGta6WgpuStagingPool.createWgpuStagingPool({ device: dev, backingPool: sp, maxPoolBytes: 65536, idleShrinkFrames: 2 });
      const ur = new PlayGta6UniformRing.DynamicUniformRing({ device: dev, byteSize: 1024, maxByteSize: 4096, framesInFlight: 2 });

      wsp.beginFrame(0);
      const big = wsp.acquire(512 * 1024);
      wsp.release(big);
      wsp.beginFrame(3);
      const bigDestroyed = big.buffer.destroyed;

      ur.beginFrame(0);
      const a0 = ur.pushConstants(new Float32Array(8));
      const a1 = ur.pushConstants(new Float32Array(8));
      ur.flush();
      ur.onDeviceLost();
      ur.rebindDevice(dev);

      sp.onDeviceLost();
      sp.reset(dev);
      wsp.onDeviceLost();

      sp.destroy();
      wsp.destroy();
      ur.destroy();

      return {
        bigDestroyed,
        offset0: a0.dynamicOffset,
        offset1: a1.dynamicOffset,
        allDestroyed: bufs.length > 0 && bufs.every((b) => b.destroyed),
      };
    })()`,
    ctx
  );

  assert.deepEqual({ ...vmResult }, {
    bigDestroyed: true,
    offset0: 0,
    offset1: 256,
    allDestroyed: true,
  });
});
