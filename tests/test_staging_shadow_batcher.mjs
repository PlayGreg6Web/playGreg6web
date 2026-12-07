import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const shadowMod = require('../web/workers/staging_shadow_batcher.js');
const stagingPoolMod = require('../web/workers/staging_pool.js');
const wgpuStagingMod = require('../web/workers/wgpu_staging_pool.js');

const {
  StagingShadowBatcher,
  createStagingShadowBatcher,
  copyRangeBytes,
  queueSupportsRangeWrite,
} = shadowMod;
const { GpuStagingPool, STAGING_MODE } = stagingPoolMod;
const { WgpuStagingPool } = wgpuStagingMod;

function makeMockGpu({ supportsRange = true, rejectSab = true, deferredCopies = true } = {}) {
  const events = [];
  const writeBufferCalls = [];
  const createdBuffers = [];
  let nextId = 1;

  function applyWrite(buffer, bufferOffset, data, dataOffset, size) {
    if (rejectSab && typeof SharedArrayBuffer !== 'undefined' && data && data.buffer instanceof SharedArrayBuffer) {
      throw new TypeError('SharedArrayBuffer is not allowed in queue.writeBuffer');
    }
    assert.equal(bufferOffset % 4, 0, `bufferOffset (${bufferOffset}) must be 4-byte aligned`);
    const baseOff = dataOffset !== undefined ? dataOffset : 0;
    const len = size !== undefined ? size : data.byteLength - baseOff;
    assert.equal(len % 4, 0, `writeBuffer size (${len}) must be 4-byte aligned`);
    const srcView =
      data instanceof Uint8Array
        ? data.subarray(baseOff, baseOff + len)
        : new Uint8Array(data.buffer, (data.byteOffset || 0) + baseOff, len);
    const snap = srcView.slice();
    buffer._bytes.set(snap, bufferOffset);
    const rec = {
      buffer,
      bufferOffset,
      dataOffset: baseOff,
      byteLength: len,
      argCount: size !== undefined ? 5 : dataOffset !== undefined ? 4 : 3,
      bytes: snap,
    };
    writeBufferCalls.push(rec);
    events.push({ op: 'queue.writeBuffer', bufferId: buffer.id, bufferOffset, byteLength: len });
  }

  const queue = {
    writeBuffer: supportsRange
      ? function writeBuffer5(buffer, bufferOffset, data, dataOffset, size) {
          applyWrite(buffer, bufferOffset, data, dataOffset, size);
        }
      : function writeBuffer3(buffer, bufferOffset, data) {
          assert.equal(arguments.length, 3, '3-arg queue fallback must pass exactly 3 arguments');
          applyWrite(buffer, bufferOffset, data, undefined, undefined);
        },
    submit(cmdBuffers) {
      events.push({ op: 'queue.submit', count: cmdBuffers.length });
      for (const cb of cmdBuffers) {
        if (cb && Array.isArray(cb._ops)) {
          for (const fn of cb._ops) fn();
        }
      }
    },
  };
  if (supportsRange) queue._supportsWriteBufferRange = true;

  const device = {
    queue,
    createBuffer(desc) {
      const buf = {
        id: nextId++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        _bytes: new Uint8Array(desc.size),
        destroyed: false,
        destroyCount: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      const pendingOps = [];
      let finished = false;
      return {
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          assert.equal(finished, false, 'copyBufferToBuffer must happen before encoder.finish()');
          events.push({ op: 'copyBufferToBuffer', srcId: src.id, srcOffset, dstId: dst.id, dstOffset, size });
          const exec = () => {
            dst._bytes.set(src._bytes.subarray(srcOffset, srcOffset + size), dstOffset);
          };
          if (deferredCopies) pendingOps.push(exec);
          else exec();
        },
        copyBufferToTexture(source, destination, copySize) {
          assert.equal(finished, false, 'copyBufferToTexture must happen before encoder.finish()');
          events.push({ op: 'copyBufferToTexture', srcId: source.buffer.id, offset: source.offset });
          const byteLen = source.bytesPerRow * source.rowsPerImage * (copySize.depthOrArrayLayers || 1);
          const exec = () => {
            if (destination.texture) {
              destination.texture._lastCopy = source.buffer._bytes.slice(source.offset, source.offset + byteLen);
            }
          };
          if (deferredCopies) pendingOps.push(exec);
          else exec();
        },
        finish() {
          finished = true;
          events.push({ op: 'encoder.finish' });
          return { _ops: pendingOps };
        },
      };
    },
  };

  return { device, queue, events, writeBufferCalls, createdBuffers };
}

test('StagingShadowBatcher collapses 1,000 small WriteBuffer uploads into <= 2 queue.writeBuffer calls with 100% bit-exact destination data', () => {
  const gpu = makeMockGpu({ supportsRange: true, rejectSab: true, deferredCopies: true });
  const pool = new GpuStagingPool({
    device: gpu.device,
    chunkSize: 128 * 1024, // 128 KiB chunks; 1,000 x 160B = 160 KiB -> exactly 2 chunks
    maxPoolBytes: 1024 * 1024,
    framesInFlight: 2,
  });

  const COUNT = 1000;
  const WRITE_SIZE = 160;
  const dstBuf = gpu.device.createBuffer({ size: COUNT * WRITE_SIZE, usage: 0x0008 });
  const bigSrc = new Uint8Array(COUNT * WRITE_SIZE);
  for (let i = 0; i < bigSrc.length; i += 1) {
    bigSrc[i] = (i * 37 + 11) & 0xff;
  }

  pool.beginFrame(0);
  const enc = gpu.device.createCommandEncoder();
  const outScratch = { buffer: null, offset: 0, size: 0, srcByteLength: 0 };

  for (let i = 0; i < COUNT; i += 1) {
    const off = i * WRITE_SIZE;
    const res = pool.stageBufferUploadRange(enc, dstBuf, off, bigSrc, off, WRITE_SIZE, outScratch);
    assert.strictEqual(res, outScratch);
    assert.equal(res.size, WRITE_SIZE);
  }

  // Only chunk 0 rolled over mid-batch (1 writeBuffer so far); chunk 1 is still buffered in shadow!
  assert.equal(gpu.writeBufferCalls.length, 1, 'only rolled-over chunk 0 should have flushed before prepareSubmit');

  pool.prepareSubmit();
  gpu.queue.submit([enc.finish()]);
  pool.endFrame();

  assert.ok(
    gpu.writeBufferCalls.length <= 2,
    `expected <= 2 queue.writeBuffer calls for 1,000 uploads, got ${gpu.writeBufferCalls.length}`
  );
  assert.equal(gpu.writeBufferCalls.length, 2);
  assert.ok(gpu.writeBufferCalls.every((c) => c.argCount === 5), '5-arg writeBuffer range must be used');
  assert.deepEqual(dstBuf._bytes, bigSrc, '100% bit-exact destination bytes after batched shadow flush');

  // Verify shadow pool reuse: chunk 1 reused chunk 0's returned CPU shadow buffer!
  const bStats = pool.getStats().shadowBatcher;
  assert.equal(bStats.poolMisses, 1, 'only 1 CPU shadow buffer allocated for both chunks');
  assert.equal(bStats.poolHits, 1, 'chunk 1 reused chunk 0 returned shadow buffer');
  assert.equal(bStats.pooledChunks, 1, 'shadow buffer returned to pool after prepareSubmit');

  pool.destroy();
});

test('WgpuStagingPool.writeBufferRange coalesces 1,000 small SAB and non-SAB packets into <= 2 queue.writeBuffer calls via shadow-batched staging ring', () => {
  for (const useSab of [false, true]) {
    const gpu = makeMockGpu({ supportsRange: true, rejectSab: true, deferredCopies: true });
    const stagingPool = new GpuStagingPool({
      device: gpu.device,
      chunkSize: 128 * 1024,
      maxPoolBytes: 1024 * 1024,
      framesInFlight: 2,
    });
    const helper = new WgpuStagingPool({ device: gpu.device, backingPool: stagingPool });
    const host = {
      device: gpu.device,
      stagingPool,
      _pendingEncoder: null,
      _hasPendingUploadCommands: false,
      _hasPendingGpuDetile: false,
      _hasPendingBatchedCopyOrClear: false,
      _pendingUploadOpCount: 0,
      _gpuStallWarnMs: 0,
      _ensurePendingEncoder() {
        if (!this._pendingEncoder) this._pendingEncoder = this.device.createCommandEncoder();
        return this._pendingEncoder;
      },
      _drainDeferredGpuDestroys() {},
      _flushPendingUploads(retire) {
        return helper.flushPendingUploads(this, retire);
      },
    };

    const COUNT = 1000;
    const STRIDE = 128;
    const rawBuf = useSab ? new SharedArrayBuffer(COUNT * STRIDE) : new ArrayBuffer(COUNT * STRIDE);
    const srcView = new Uint8Array(rawBuf);
    for (let i = 0; i < srcView.length; i += 1) srcView[i] = (i * 19 + (useSab ? 5 : 3)) & 0xff;
    const expected = srcView.slice();
    const dstBuf = gpu.device.createBuffer({ size: COUNT * STRIDE, usage: 0x0008 });

    stagingPool.beginFrame(0);
    for (let i = 0; i < COUNT; i += 1) {
      helper.writeBufferRange(host, dstBuf, i * STRIDE, rawBuf, i * STRIDE, STRIDE);
    }
    // Mutate source immediately after packet decode to prove isolation (especially for SAB!).
    srcView.fill(0xee);

    assert.equal(helper._cachedWriteSrcBuf, rawBuf);
    assert.equal(helper._cachedWriteSrcIsShared, useSab);

    const flushed = helper.flushPendingUploads(host, true);
    assert.equal(flushed, true);
    assert.ok(
      gpu.writeBufferCalls.length <= 2,
      `useSab=${useSab}: expected <= 2 queue.writeBuffer calls, got ${gpu.writeBufferCalls.length}`
    );
    assert.deepEqual(dstBuf._bytes, expected, `useSab=${useSab}: destination bytes must be 100% bit-exact`);

    helper.destroy();
    stagingPool.destroy();
  }
});

test('4-byte alignment rounding, unaligned tail zero-padding, and stale pooled shadow hygiene', () => {
  const gpu = makeMockGpu({ supportsRange: true, rejectSab: true, deferredCopies: false });

  // 1. Standalone StagingShadowBatcher unaligned start/end rounding.
  const batcher = createStagingShadowBatcher({ maxPooledChunks: 2, maxPooledBytes: 4096 });
  const dst1 = gpu.device.createBuffer({ size: 64, usage: 0x0008 });
  const c0 = batcher.acquireChunk(64, dst1);
  // Pre-dirty the shadow buffer with 0xFF and release so it goes into the pool dirty.
  batcher.writeRange(c0, 0, new Uint8Array(64).fill(0xff), 0, 64);
  batcher.releaseChunk(c0);

  // Re-acquire the SAME dirty shadow buffer from the pool and write unaligned range [5..10).
  const c1 = batcher.acquireChunk(64, dst1);
  assert.equal(batcher.getStats().poolHits, 1);
  batcher.writeRange(c1, 5, new Uint8Array([0x11, 0x22, 0x33, 0x44, 0x55]), 0, 5);
  assert.deepEqual(batcher.getDirtyRange(c1), { start: 5, end: 10 });

  const calls = batcher.flushChunk(gpu.queue, dst1, c1);
  assert.equal(calls, 1);
  assert.equal(batcher.hasDirty(c1), false);
  assert.equal(gpu.writeBufferCalls[0].bufferOffset, 4, 'alignedStart rounds down 5 -> 4');
  assert.equal(gpu.writeBufferCalls[0].byteLength, 8, 'alignedEnd rounds up 10 -> 12 (len 8)');
  assert.deepEqual(
    Array.from(dst1._bytes.subarray(4, 12)),
    [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x00, 0x00],
    'boundary alignment padding bytes must be zeroed even on reused dirty shadow'
  );
  batcher.destroy();

  // 2. GpuStagingPool unaligned length uploads (5B -> 8B, 1B -> 4B) across frames reusing shadow.
  const pool = new GpuStagingPool({ device: gpu.device, chunkSize: 256, maxPoolBytes: 1024, framesInFlight: 1 });
  const dst2 = gpu.device.createBuffer({ size: 64, usage: 0x0008 });

  // Frame 0: fill chunk shadow with 0xAA.
  pool.beginFrame(0);
  const enc0 = gpu.device.createCommandEncoder();
  pool.stageBufferUploadRange(enc0, dst2, 0, new Uint8Array(64).fill(0xaa), 0, 64);
  pool.prepareSubmit();
  gpu.queue.submit([enc0.finish()]);
  pool.endFrame();

  // Frame 1: write 5 bytes at dstOffset=0 and 1 byte at dstOffset=16 using reused shadow.
  pool.beginFrame(1);
  const enc1 = gpu.device.createCommandEncoder();
  const payload = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x77, 0x99]);
  pool.stageBufferUploadRange(enc1, dst2, 0, payload, 0, 5);
  pool.stageBufferUploadRange(enc1, dst2, 16, payload, 5, 1);
  pool.prepareSubmit();
  gpu.queue.submit([enc1.finish()]);
  pool.endFrame();

  assert.deepEqual(Array.from(dst2._bytes.subarray(0, 8)), [0xde, 0xad, 0xbe, 0xef, 0x77, 0, 0, 0]);
  assert.deepEqual(Array.from(dst2._bytes.subarray(16, 20)), [0x99, 0, 0, 0]);
  pool.destroy();
});

test('prepareSubmit() and flush() emit queue.writeBuffer strictly BEFORE copyBufferToBuffer and queue.submit(), and interleave safely with stageTextureUpload', () => {
  const gpu = makeMockGpu({ supportsRange: true, rejectSab: true, deferredCopies: false });
  const pool = new GpuStagingPool({
    device: gpu.device,
    chunkSize: 4096,
    maxPoolBytes: 16384,
    framesInFlight: 2,
  });

  const dstBuf = gpu.device.createBuffer({ size: 128, usage: 0x0008 });
  const dstTex = { id: 'tex-1', _lastCopy: null };

  pool.beginFrame(0);
  const enc = gpu.device.createCommandEncoder();

  // Two overlapping writes to the same dst offset (last-writer-wins) + texture upload on same chunk.
  const srcA = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const srcB = new Uint8Array([0xa1, 0xa2, 0xa3, 0xa4]);
  pool.stageBufferUploadRange(enc, dstBuf, 0, srcA, 0, 8);
  pool.stageBufferUploadRange(enc, dstBuf, 4, srcB, 0, 4);

  // Before flush / texture upload, nothing has hit queue.writeBuffer or copyBufferToBuffer yet.
  assert.equal(gpu.writeBufferCalls.length, 0);
  assert.equal(gpu.events.length, 0);

  // Interleaved texture upload on the SAME standard chunk must flush the dirty shadow first!
  const texData = new Uint8Array(16 * 2).fill(0x5c);
  pool.stageTextureUpload(enc, dstTex, texData, { width: 4, height: 2, bytesPerRow: 16 });

  // Another shadow-batched write after texture upload on the same chunk.
  const srcC = new Uint8Array([0x10, 0x20, 0x30, 0x40]);
  pool.stageBufferUploadRange(enc, dstBuf, 16, srcC, 0, 4);

  // Explicit flush() flushes srcC cleanly before prepareSubmit()!
  assert.equal(pool.flush(), 1);
  // Subsequent prepareSubmit() is a clean no-op writeBuffer-wise (0 extra writes).
  const writesBeforePrepare = gpu.writeBufferCalls.length;
  pool.prepareSubmit();
  assert.equal(gpu.writeBufferCalls.length, writesBeforePrepare);
  gpu.queue.submit([enc.finish()]);
  pool.endFrame();

  // Verify ordering: every copyBufferToBuffer in gpu.events was preceded by its queue.writeBuffer!
  const firstWriteIdx = gpu.events.findIndex((e) => e.op === 'queue.writeBuffer');
  const firstCopyIdx = gpu.events.findIndex((e) => e.op === 'copyBufferToBuffer');
  const finishIdx = gpu.events.findIndex((e) => e.op === 'encoder.finish');
  const submitIdx = gpu.events.findIndex((e) => e.op === 'queue.submit');
  assert.ok(firstWriteIdx >= 0 && firstWriteIdx < firstCopyIdx, 'queue.writeBuffer must precede copyBufferToBuffer');
  assert.ok(firstCopyIdx < finishIdx && finishIdx < submitIdx, 'copyBufferToBuffer must precede finish and submit');

  // Verify exact bit-identical results for overlapping buffer writes AND texture rows!
  assert.deepEqual(Array.from(dstBuf._bytes.subarray(0, 8)), [1, 2, 3, 4, 0xa1, 0xa2, 0xa3, 0xa4]);
  assert.deepEqual(Array.from(dstBuf._bytes.subarray(16, 20)), [0x10, 0x20, 0x30, 0x40]);
  assert.equal(dstTex._lastCopy[0], 0x5c);
  assert.equal(dstTex._lastCopy[16], 0x00, 'texture row padding must remain zero');

  pool.destroy();
});

test('3-arg fallback queue works seamlessly for StagingShadowBatcher and GpuStagingPool', () => {
  const gpu = makeMockGpu({ supportsRange: false, rejectSab: true, deferredCopies: true });
  assert.equal(queueSupportsRangeWrite(gpu.queue), false);

  const pool = new GpuStagingPool({
    device: gpu.device,
    chunkSize: 1024,
    maxPoolBytes: 4096,
    framesInFlight: 2,
    shadowBatch: true, // also test opt-in shadowBatch on stageBufferUpload!
  });

  const dst = gpu.device.createBuffer({ size: 256, usage: 0x0008 });
  const sab = new SharedArrayBuffer(128);
  const sabU8 = new Uint8Array(sab);
  for (let i = 0; i < 128; i += 1) sabU8[i] = (i * 7 + 1) & 0xff;

  pool.beginFrame(0);
  const enc = gpu.device.createCommandEncoder();
  // Mix stageBufferUpload (with shadowBatch: true) and stageBufferUploadRange on 3-arg queue!
  pool.stageBufferUpload(enc, dst, 0, sabU8.subarray(0, 64));
  pool.stageBufferUploadRange(enc, dst, 64, sabU8, 64, 64);

  assert.equal(gpu.writeBufferCalls.length, 0);
  pool.prepareSubmit();
  gpu.queue.submit([enc.finish()]);
  pool.endFrame();

  assert.equal(gpu.writeBufferCalls.length, 1, 'both uploads must collapse into 1 3-arg queue.writeBuffer');
  assert.equal(gpu.writeBufferCalls[0].argCount, 3);
  assert.equal(gpu.writeBufferCalls[0].byteLength, 128);
  assert.deepEqual(dst._bytes.subarray(0, 128), sabU8);

  pool.destroy();
});

test('bounded pool cap, trimPool, destroy/reset/onDeviceLost cache cleanup, and queue switch recovery', () => {
  const gpu5 = makeMockGpu({ supportsRange: true, rejectSab: true });
  const gpu3 = makeMockGpu({ supportsRange: false, rejectSab: true });

  // 1. Bounded pool cap on StagingShadowBatcher
  const batcher = new StagingShadowBatcher({ maxPooledChunks: 2, maxPooledBytes: 512 });
  const c0 = batcher.acquireChunk(256);
  const c1 = batcher.acquireChunk(256);
  const c2 = batcher.acquireChunk(256);
  batcher.releaseChunk(c0);
  batcher.releaseChunk(c1);
  batcher.releaseChunk(c2); // must evict oldest to stay <= 2 chunks / 512 bytes!
  const s1 = batcher.getStats();
  assert.equal(s1.pooledChunks, 2);
  assert.equal(s1.pooledBytes, 512);
  assert.equal(s1.poolEvictions, 1);

  assert.equal(batcher.trimPool(0), 512);
  assert.equal(batcher.getPoolBytes(), 0);
  assert.equal(batcher.getStats().pooledChunks, 0);

  // Oversized buffer > maxPooledBytes is never retained on release.
  const cBig = batcher.acquireChunk(1024);
  batcher.releaseChunk(cBig);
  assert.equal(batcher.getPoolBytes(), 0);

  batcher.destroy();
  assert.equal(batcher.getStats().destroyed, true);
  assert.throws(() => batcher.acquireChunk(64), /destroyed/i);

  // 2. GpuStagingPool onDeviceLost() + reset(newDevice) switches from 5-arg queue to 3-arg queue cleanly!
  const pool = new GpuStagingPool({ device: gpu5.device, chunkSize: 1024, maxPoolBytes: 4096 });
  const dst5 = gpu5.device.createBuffer({ size: 64, usage: 0x0008 });
  pool.beginFrame(0);
  const enc5 = gpu5.device.createCommandEncoder();
  pool.stageBufferUploadRange(enc5, dst5, 0, new Uint8Array(32).fill(0x55), 0, 32);
  // Device lost mid-frame while shadow is dirty!
  pool.onDeviceLost();
  assert.equal(pool.getStats().shadowBatcher.activeChunks, 0);
  assert.equal(pool.getStats().shadowBatcher.pooledChunks, 0);
  assert.equal(pool.getStats().shadowBatcher.dirtyChunks, 0);

  // Recover onto 3-arg queue device!
  pool.reset(gpu3.device);
  const dst3 = gpu3.device.createBuffer({ size: 64, usage: 0x0008 });
  pool.beginFrame(0);
  const enc3 = gpu3.device.createCommandEncoder();
  const payload3 = new Uint8Array(32).fill(0x33);
  pool.stageBufferUploadRange(enc3, dst3, 0, payload3, 0, 32);
  pool.prepareSubmit();
  gpu3.queue.submit([enc3.finish()]);
  pool.endFrame();

  assert.equal(gpu3.writeBufferCalls.length, 1);
  assert.equal(gpu3.writeBufferCalls[0].argCount, 3, 'cached queue probe must clear on reset()');
  assert.deepEqual(dst3._bytes.subarray(0, 32), payload3);

  pool.destroy();
  assert.equal(pool._shadowBatcher, null);

  // 3. WgpuStagingPool resetForDeviceLoss clears cached source & queue range probes.
  const helper = new WgpuStagingPool({ device: gpu5.device });
  const raw = new ArrayBuffer(32);
  helper.writeBufferRange(gpu5.device, dst5, 0, raw, 0, 16);
  assert.strictEqual(helper._cachedWriteSrcBuf, raw);
  assert.strictEqual(helper._cachedRangeQueue, gpu5.queue);
  assert.equal(helper._cachedQueueSupportsRange, true);
  helper.resetForDeviceLoss();
  assert.equal(helper._cachedWriteSrcBuf, null);
  assert.equal(helper._cachedWriteSrcBytes, null);
  assert.equal(helper._cachedWriteSrcIsShared, false);
  assert.equal(helper._cachedRangeQueue, null);
  assert.equal(helper._cachedQueueSupportsRange, false);
  helper.destroy();
});

test('hot path does not call performance.now() per upload (only on frame boundaries)', () => {
  const gpu = makeMockGpu({ supportsRange: true });
  let nowCalls = 0;
  const pool = new GpuStagingPool({
    device: gpu.device,
    chunkSize: 64 * 1024,
    maxPoolBytes: 256 * 1024,
    now: () => {
      nowCalls += 1;
      return nowCalls * 16;
    },
  });

  const dst = gpu.device.createBuffer({ size: 64 * 1024, usage: 0x0008 });
  const src = new Uint8Array(1024).fill(0x2a);
  const out = { buffer: null, offset: 0, size: 0, srcByteLength: 0 };

  pool.beginFrame(0);
  const afterBegin = nowCalls;
  const enc = gpu.device.createCommandEncoder();
  for (let i = 0; i < 500; i += 1) {
    pool.stageBufferUploadRange(enc, dst, (i * 64) & 0xfffc, src, 0, 64, out);
  }
  for (let i = 0; i < 500; i += 1) {
    pool.stageBufferUpload(enc, dst, (i * 64) & 0xfffc, src.subarray(0, 64), out);
  }
  assert.equal(nowCalls, afterBegin, '1,000 uploads must invoke now() 0 times on the hot path');
  pool.prepareSubmit();
  gpu.queue.submit([enc.finish()]);
  pool.endFrame();
  assert.equal(nowCalls, afterBegin + 1, 'endFrame records frame-boundary activity time once');
  pool.destroy();
});

test('classic Web Worker VM (double importScripts) + Node CJS dual compatibility', () => {
  const sandbox = {
    self: null,
    globalThis: null,
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    DataView,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Math,
    Number,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Promise,
    performance: { now: () => 0 },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;

  const files = ['staging_shadow_batcher.js', 'staging_pool.js', 'wgpu_staging_pool.js'];
  for (const pass of [1, 2]) {
    for (const file of files) {
      const code = fs.readFileSync(path.join(WORKERS_DIR, file), 'utf8');
      vm.runInNewContext(code, sandbox, { filename: `${file}#pass${pass}` });
    }
  }

  assert.equal(typeof sandbox.PlayGta6StagingShadowBatcher.StagingShadowBatcher, 'function');
  assert.equal(typeof sandbox.PlayGta6StagingPool.GpuStagingPool, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuStagingPool.WgpuStagingPool, 'function');

  // Verify shadow batching actually runs inside the classic Web Worker sandbox!
  const gpu = makeMockGpu({ supportsRange: true, rejectSab: true });
  const pool = new sandbox.PlayGta6StagingPool.GpuStagingPool({
    device: gpu.device,
    chunkSize: 4096,
    maxPoolBytes: 16384,
  });
  const dst = gpu.device.createBuffer({ size: 256, usage: 0x0008 });
  const sab = new SharedArrayBuffer(256);
  const src = new Uint8Array(sab);
  for (let i = 0; i < 256; i += 1) src[i] = i;

  pool.beginFrame(0);
  const enc = gpu.device.createCommandEncoder();
  for (let i = 0; i < 16; i += 1) {
    pool.stageBufferUploadRange(enc, dst, i * 16, src, i * 16, 16);
  }
  assert.equal(gpu.writeBufferCalls.length, 0);
  pool.prepareSubmit();
  gpu.queue.submit([enc.finish()]);
  pool.endFrame();

  assert.equal(gpu.writeBufferCalls.length, 1);
  assert.deepEqual(dst._bytes, src);
  pool.destroy();
});

test('copyRangeBytes handles full-buffer, small <=256B, large >256B, and tail zero-padding', () => {
  const src = new Uint8Array(512);
  for (let i = 0; i < src.length; i += 1) src[i] = (i * 13 + 7) & 0xff;

  const dst = new Uint8Array(600).fill(0xee);
  // Small range (37B, padded to 40B)
  copyRangeBytes(dst, 12, src, 5, 37, 40);
  assert.deepEqual(dst.subarray(12, 49), src.subarray(5, 42));
  assert.deepEqual(Array.from(dst.subarray(49, 52)), [0, 0, 0]);
  assert.equal(dst[52], 0xee);

  // Large range (300B > 256B, padded to 300B)
  copyRangeBytes(dst, 100, src, 20, 300, 300);
  assert.deepEqual(dst.subarray(100, 400), src.subarray(20, 320));
});
