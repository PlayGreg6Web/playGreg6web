import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const { GpuRingBuffer, GPU_PACKET_HEADER_BYTES } = require('../web/workers/gpu_ring.js');
const { GpuStagingPool, WEBGPU_BYTES_PER_ROW_ALIGNMENT } = require('../web/workers/staging_pool.js');
const { DynamicUniformRing } = require('../web/workers/uniform_ring.js');
const { ResourceTable, GPU_BUFFER_USAGE } = require('../web/workers/resource_table.js');

function makePatternBytes(length, seed = 1) {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i += 1) {
    out[i] = (i * 31 + seed * 17 + (i >>> 8)) & 0xff;
  }
  return out;
}

function makeFramedPacket(opcode, flags, payload) {
  const payloadLen = payload ? payload.byteLength : 0;
  const buf = new Uint8Array(GPU_PACKET_HEADER_BYTES + payloadLen);
  const dv = new DataView(buf.buffer);
  dv.setUint16(0, opcode & 0xffff, true);
  dv.setUint16(2, flags & 0xffff, true);
  dv.setUint32(4, payloadLen >>> 0, true);
  if (payloadLen > 0) {
    buf.set(payload, GPU_PACKET_HEADER_BYTES);
  }
  return buf;
}

function createMockGpuDevice(options = {}) {
  const minUniformAlign = options.minUniformBufferOffsetAlignment || 256;
  const maxUniformBindingSize = options.maxUniformBufferBindingSize || 65536;
  const deferWorkDone = options.deferWorkDone === true;
  let nextId = 1;
  const createdBuffers = [];
  const destroyedBuffers = [];
  const destroyedTextures = [];
  const destroyOrder = [];
  const writeBufferCalls = [];
  const copyBufferCalls = [];
  const copyTextureCalls = [];
  const pendingFences = [];

  const queue = {
    writeBuffer(buffer, bufferOffset, data) {
      const copy = new Uint8Array(data.byteLength);
      copy.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      if (buffer._backing) {
        buffer._backing.set(copy, bufferOffset);
      }
      writeBufferCalls.push({
        buffer,
        bufferOffset,
        byteLength: data.byteLength,
        dataRef: data,
        bytes: copy,
      });
    },
    onSubmittedWorkDone() {
      if (!deferWorkDone) {
        return Promise.resolve();
      }
      let resolveFn;
      const p = new Promise((resolve) => {
        resolveFn = resolve;
      });
      pendingFences.push(resolveFn);
      return p;
    },
  };

  const encoder = {
    copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
      if (src._backing && dst._backing) {
        dst._backing.set(src._backing.subarray(srcOffset, srcOffset + size), dstOffset);
      }
      copyBufferCalls.push({ src, srcOffset, dst, dstOffset, size });
    },
    copyBufferToTexture(source, destination, copySize) {
      const staged = source.buffer._backing
        ? source.buffer._backing.slice(
            source.offset,
            source.offset +
              source.bytesPerRow *
                (source.rowsPerImage || copySize.height) *
                (copySize.depthOrArrayLayers || 1)
          )
        : null;
      copyTextureCalls.push({
        source: { ...source },
        destination: {
          ...destination,
          origin: destination.origin ? { ...destination.origin } : undefined,
        },
        copySize: { ...copySize },
        staged,
      });
    },
  };

  const device = {
    features: new Set(['texture-compression-bc']),
    limits: {
      minUniformBufferOffsetAlignment: minUniformAlign,
      maxUniformBufferBindingSize: maxUniformBindingSize,
    },
    queue,
    createBuffer(desc) {
      const id = nextId++;
      const backing = new Uint8Array(desc.size);
      const buf = {
        id,
        kind: 'GPUBuffer',
        label: desc.label || `buf-${id}`,
        size: desc.size,
        usage: desc.usage,
        _backing: backing,
        destroyed: false,
        destroyCount: 0,
        getMappedRange() {
          return backing.buffer;
        },
        unmap() {},
        mapAsync() {
          return Promise.resolve();
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          destroyedBuffers.push(buf);
          destroyOrder.push({ kind: 'buffer', id: buf.id, label: buf.label });
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const id = nextId++;
      const tex = {
        id,
        kind: 'GPUTexture',
        label: desc.label || `tex-${id}`,
        dimension: desc.dimension || '2d',
        format: desc.format,
        size: desc.size,
        destroyed: false,
        destroyCount: 0,
        createView(viewDesc) {
          return {
            id: nextId++,
            kind: 'GPUTextureView',
            textureId: id,
            viewDesc: viewDesc || null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          destroyedTextures.push(tex);
          destroyOrder.push({ kind: 'texture', id: tex.id, label: tex.label });
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { id: nextId++, kind: 'GPUSampler', desc, destroyed: false };
    },
    createShaderModule(desc) {
      return { id: nextId++, kind: 'GPUShaderModule', desc, destroyed: false };
    },
    createBindGroup(desc) {
      return {
        id: nextId++,
        kind: 'GPUBindGroup',
        layout: desc.layout,
        entries: desc.entries,
        label: desc.label,
      };
    },
  };

  function flushFences() {
    while (pendingFences.length > 0) {
      const fn = pendingFences.shift();
      fn();
    }
  }

  return {
    device,
    queue,
    encoder,
    createdBuffers,
    destroyedBuffers,
    destroyedTextures,
    destroyOrder,
    writeBufferCalls,
    copyBufferCalls,
    copyTextureCalls,
    pendingFences,
    flushFences,
  };
}

// -----------------------------------------------------------------------------
// 1. GpuRingBuffer: wrap-around exact byte parity, zero-alloc steady state,
//    trimWrapScratch() and destroy() cleanup.
// -----------------------------------------------------------------------------

test('GpuRingBuffer wrap-around exact byte parity across aligned, unaligned, small, and large payloads', () => {
  const cap = 1024;
  const producer = GpuRingBuffer.create(cap);
  const consumer = GpuRingBuffer.attach(producer.sab);

  // Test varied payload sizes (0B, 1B, 3B, 17B, 64B, 131B, 300B, 512B, 701B) so
  // packets wrap at both 4-byte aligned and unaligned ring offsets (header split & payload split).
  const payloadSizes = [0, 1, 3, 7, 17, 64, 131, 256, 333, 512, 701, 29, 0, 199];
  const initialScratchBuffer = consumer.wrapScratchView.buffer;

  let wrappedCount = 0;
  let seq = 0;
  let firstBatchRes = null;
  let firstPktDesc = null;

  for (let round = 0; round < 12; round += 1) {
    for (let i = 0; i < payloadSizes.length; i += 1) {
      const len = payloadSizes[i];
      const payload = makePatternBytes(len, seq + 1);
      const opcode = (seq % 40) + 1;
      const flags = (seq * 7) & 0xffff;
      assert.equal(producer.writePacket(opcode, flags, payload, false), true);

      // Alternate between drainBatch(directView+reuseResult), drainInto(directView+reuseResult),
      // drainBatch(default), and drainBatchZeroAlloc(directView+reuseResult).
      const mode = seq & 3;
      if (mode === 0) {
        const res = consumer.drainBatch(
          (pkt) => {
            if (firstPktDesc === null) firstPktDesc = pkt;
            assert.strictEqual(pkt, firstPktDesc, 'drainBatch must reuse packet descriptor');
            assert.equal(pkt.opcode, opcode);
            assert.equal(pkt.flags, flags);
            assert.equal(pkt.payloadBytes, len);
            assert.equal(pkt.byteLength, GPU_PACKET_HEADER_BYTES + len);
            if (pkt.wrapped) wrappedCount += 1;
            if (len === 0) {
              assert.equal(pkt.payload.byteLength, 0);
            } else {
              const actual = pkt.bytes.subarray(pkt.payloadOffset, pkt.payloadOffset + len);
              assert.deepEqual(actual, payload);
            }
          },
          { maxPackets: 4, directView: true, reuseResult: true }
        );
        if (firstBatchRes === null) firstBatchRes = res;
        assert.strictEqual(res, firstBatchRes, 'drainBatch reuseResult must reuse result object');
        assert.equal(res.packets, 1);
      } else if (mode === 1) {
        let seen = 0;
        const res = consumer.drainInto(
          (view, meta) => {
            seen += 1;
            assert.equal(meta.opcode, opcode);
            assert.equal(meta.flags, flags);
            assert.equal(meta.payloadBytes, len);
            if (meta.wrapped) wrappedCount += 1;
            const actual = view.subarray(meta.payloadOffset, meta.payloadOffset + len);
            assert.deepEqual(actual, payload);
          },
          { maxPackets: 4, directView: true, reuseResult: true }
        );
        assert.equal(seen, 1);
        assert.equal(res.packets, 1);
      } else if (mode === 2) {
        let seen = 0;
        const res = consumer.drainBatch((pkt) => {
          seen += 1;
          assert.equal(pkt.opcode, opcode);
          assert.equal(pkt.flags, flags);
          assert.equal(pkt.payloadBytes, len);
          if (pkt.wrapped) wrappedCount += 1;
          if (!pkt.wrapped) {
            assert.strictEqual(pkt.payload.buffer, producer.sab);
          }
          assert.deepEqual(pkt.payload, payload);
        });
        assert.equal(seen, 1);
        assert.equal(res.packets, 1);
      } else {
        const expectedFull = makeFramedPacket(opcode, flags, payload);
        let seen = 0;
        const res = consumer.drainBatchZeroAlloc(
          (bytesView, byteOffset, byteLength, span) => {
            seen += 1;
            assert.equal(byteLength, expectedFull.byteLength);
            if (span.wrapped) wrappedCount += 1;
            assert.deepEqual(bytesView.subarray(byteOffset, byteOffset + byteLength), expectedFull);
          },
          { maxPackets: 4, directView: true, reuseResult: true }
        );
        assert.equal(seen, 1);
        assert.equal(res.packets, 1);
      }
      seq += 1;
    }
  }

  assert.ok(wrappedCount >= 20, `expected frequent ring wraps, saw ${wrappedCount}`);
  assert.strictEqual(
    consumer.wrapScratchView.buffer,
    initialScratchBuffer,
    'wrap scratch backing buffer must be reused with zero re-allocations in steady state'
  );

  // Verify 0-byte payload packets reuse cached zero-length subarrays without new allocations.
  const zeroPayloads = [];
  producer.writePacket(11, 0, null, false);
  producer.writePacket(12, 0, new Uint8Array(0), false);
  consumer.drainBatch((pkt) => {
    zeroPayloads.push(pkt.payload);
  });
  assert.equal(zeroPayloads.length, 2);
  assert.strictEqual(zeroPayloads[0], zeroPayloads[1], '0-byte payloads must reuse cached empty subarray');
  assert.strictEqual(zeroPayloads[0].buffer, producer.sab);
});

test('GpuRingBuffer trimWrapScratch(), reset(), and idempotent destroy() release internal buffers cleanly', () => {
  const cap = 128 * 1024; // 128 KiB (> default 64 KiB initial wrap scratch)
  const producer = GpuRingBuffer.create(cap);
  const consumer = GpuRingBuffer.attach(producer.sab);

  // Advance near the end and write a 96 KiB wrapped packet so wrap scratch grows to 128 KiB.
  assert.equal(producer.writeBytes(new Uint8Array(cap - 1024), false), true);
  assert.equal(consumer.drainTo(() => {}), cap - 1024);

  const bigPayload = makePatternBytes(96 * 1024 - GPU_PACKET_HEADER_BYTES, 9);
  assert.equal(producer.writePacket(7, 1, bigPayload, false), true);
  consumer.drainInto(
    (view, meta) => {
      assert.equal(meta.wrapped, true);
      assert.deepEqual(
        view.subarray(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes),
        bigPayload
      );
    },
    { directView: true, reuseResult: true }
  );
  assert.equal(consumer.getStats().wrapScratchBytes, 128 * 1024);

  // Trim back to 32 KiB.
  const trimmed = consumer.trimWrapScratch(32 * 1024);
  assert.equal(trimmed, 96 * 1024);
  assert.equal(consumer.getStats().wrapScratchBytes, 32 * 1024);

  // reset() clears header pointers and descriptor refs cleanly.
  consumer.reset();
  assert.equal(consumer.availableBytes(), 0);
  assert.equal(consumer._spanDescriptor.bytes, null);
  assert.equal(consumer._packetDescriptor.payload, null);

  // destroy() releases scratch memory, is idempotent, and guards subsequent operations.
  consumer.destroy();
  consumer.destroy();
  assert.equal(consumer.wrapScratchView, null);
  assert.equal(consumer.getStats().destroyed, true);
  assert.equal(consumer.getStats().wrapScratchBytes, 0);
  assert.throws(() => consumer.drainTo(() => {}), /destroyed/i);
  assert.throws(() => consumer.drainBatch(() => {}), /destroyed/i);
  assert.throws(() => consumer.drainInto(() => {}), /destroyed/i);
  assert.throws(() => consumer.drainBatchZeroAlloc(() => {}), /destroyed/i);
  assert.throws(() => consumer.writeBytes(new Uint8Array(4)), /destroyed/i);
  assert.throws(() => consumer.writePacket(1, 0, null), /destroyed/i);
  assert.throws(() => consumer.reset(), /destroyed/i);

  // Peer producer handle on the same SAB remains functional.
  assert.equal(producer.writePacket(3, 0, new Uint8Array([1, 2, 3, 4]), false), true);
  producer.destroy();
});

// -----------------------------------------------------------------------------
// 2. GpuStagingPool: 256B texture row-padding byte parity, bucket queue reuse,
//    zero-alloc beginFrame/endFrame/uploadScratch steady state, and cleanup.
// -----------------------------------------------------------------------------

test('GpuStagingPool steady-state zero-alloc frame lifecycle, bucket queue reuse, and 256B texture row-padding parity', async () => {
  const { device, encoder, copyTextureCalls, flushFences } = createMockGpuDevice({
    deferWorkDone: true,
  });
  const pool = new GpuStagingPool({
    device,
    chunkSize: 64 * 1024,
    maxPoolBytes: 32 * 1024 * 1024,
    framesInFlight: 3,
    largeSlabMinBytes: 1 * 1024 * 1024,
    bucketStrategy: 'pow2',
  });

  const beginOut = {};
  const endOut = {};
  const sliceOut = {};
  const texOut = {};
  const bufOut = {};

  // Warmup large slab bucket (2 MiB) & verify bucket queue object is retained across empty/refill cycles.
  pool.beginFrame(0, beginOut);
  assert.strictEqual(pool.allocate(1536 * 1024, 256, sliceOut), sliceOut);
  assert.equal(sliceOut.isLargeSlab, true);
  assert.equal(sliceOut.slabBucketSize, 2 * 1024 * 1024);
  assert.equal(sliceOut.offset % 256, 0);
  // Allocate a second chunk in same frame so retiredList pooling is exercised on endFrame.
  pool.allocate(4096, 256, sliceOut);
  assert.strictEqual(pool.endFrame(endOut), endOut);
  assert.equal(endOut.chunksRetired, 2);
  flushFences();
  await Promise.resolve();

  // Frame 1: recycle slab into bucket, grab reference to bucket queue.
  pool.beginFrame(1, beginOut);
  const bucketQueueRef = pool._largeSlabBuckets.get(2 * 1024 * 1024);
  assert.ok(bucketQueueRef, 'large slab bucket queue must exist after recycling');
  const slabA = pool.allocate(1536 * 1024, 256, sliceOut).buffer;
  assert.equal(bucketQueueRef.size, 0);
  assert.strictEqual(
    pool._largeSlabBuckets.get(2 * 1024 * 1024),
    bucketQueueRef,
    'empty large-slab bucket queue must stay cached for zero-alloc steady-state reuse'
  );
  pool.allocate(4096, 256, sliceOut);
  pool.endFrame(endOut);
  flushFences();
  await Promise.resolve();

  // Run 10 steady-state frames: exact same slab buffer & bucket queue reused with zero new GPUBuffers.
  const createdAfterWarmup = pool.getStats().totalChunksAllocated;
  for (let f = 2; f < 12; f += 1) {
    assert.strictEqual(pool.beginFrame(f, beginOut), beginOut);
    assert.strictEqual(pool._largeSlabBuckets.get(2 * 1024 * 1024), bucketQueueRef);
    const gotBuf = pool.allocate(1536 * 1024, 256, sliceOut).buffer;
    assert.strictEqual(gotBuf, slabA);
    assert.equal(sliceOut.offset % 256, 0);
    pool.allocate(4096, 256, sliceOut);
    assert.strictEqual(pool.endFrame(endOut), endOut);
    flushFences();
    await Promise.resolve();
  }
  assert.equal(pool.getStats().totalChunksAllocated, createdAfterWarmup);

  // Verify 256B texture row-padding byte parity for BOTH:
  // (a) <=256B rows (byte-loop path),
  // (b) >256B 4-byte-aligned multi-row (32-bit word copy path, e.g. 300B/row -> 512B/row, 8 rows),
  // (c) >256B non-4B-aligned multi-row (e.g. 301B/row -> 512B/row, 6 rows).
  const cases = [
    { width: 25, height: 6, bpr: 100 }, // 100 -> 256
    { width: 75, height: 8, bpr: 300 }, // 300 -> 512 (4B aligned, word-copy path)
    { width: 301, height: 6, bpr: 301 }, // 301 -> 512 (unaligned fallback path)
  ];
  pool.beginFrame(12, beginOut);
  const dstTex = { kind: 'GPUTexture', id: 999 };
  for (let c = 0; c < cases.length; c += 1) {
    const { width, height, bpr } = cases[c];
    const alignedBpr = Math.ceil(bpr / WEBGPU_BYTES_PER_ROW_ALIGNMENT) * WEBGPU_BYTES_PER_ROW_ALIGNMENT;
    const src = makePatternBytes(bpr * height, c + 5);
    const res = pool.stageTextureUpload(encoder, dstTex, src, { width, height, bytesPerRow: bpr }, texOut);
    assert.strictEqual(res, texOut);
    assert.equal(res.bytesPerRow, alignedBpr);
    assert.equal(res.offset % WEBGPU_BYTES_PER_ROW_ALIGNMENT, 0);

    const lastCopy = copyTextureCalls[copyTextureCalls.length - 1];
    assert.equal(lastCopy.source.bytesPerRow, alignedBpr);
    assert.equal(lastCopy.staged.byteLength, alignedBpr * height);
    for (let row = 0; row < height; row += 1) {
      const rowSrc = src.subarray(row * bpr, (row + 1) * bpr);
      const rowDst = lastCopy.staged.subarray(row * alignedBpr, row * alignedBpr + bpr);
      assert.deepEqual(rowDst, rowSrc, `row ${row} pixel bytes must match exactly`);
      for (let p = bpr; p < alignedBpr; p += 1) {
        assert.equal(lastCopy.staged[row * alignedBpr + p], 0, `row ${row} padding byte ${p} must be 0`);
      }
    }
  }

  // Verify SAB/padded stageBufferUpload reuses cached uploadScratch subarray view across calls.
  const sab = new SharedArrayBuffer(510); // non-4B aligned + SAB
  const sabView = new Uint8Array(sab);
  sabView.set(makePatternBytes(510, 42));
  const dstBuf = device.createBuffer({ size: 1024, usage: GPU_BUFFER_USAGE.COPY_DST });
  pool.stageBufferUpload(encoder, dstBuf, 0, sabView, bufOut);
  const subView1 = pool._uploadScratchSubView1;
  pool.stageBufferUpload(encoder, dstBuf, 0, sabView, bufOut);
  assert.strictEqual(pool._uploadScratchSubView1, subView1, 'steady-state SAB upload must reuse cached scratch subarray');
  assert.deepEqual(dstBuf._backing.subarray(0, 510), sabView);
  assert.equal(dstBuf._backing[510], 0);
  assert.equal(dstBuf._backing[511], 0);

  // Verify trimScratch() & destroy() clean up all internal scratch/pools idempotently.
  assert.ok(pool.trimScratch() > 0);
  assert.equal(pool._uploadScratchSubView1, null);
  pool.endFrame(endOut);
  pool.destroy();
  pool.destroy();
  assert.equal(pool.getStats().destroyed, true);
  assert.equal(pool._evictCandidatesScratch.length, 0);
  assert.equal(pool._retiredListPool.length, 0);
});

// -----------------------------------------------------------------------------
// 3. DynamicUniformRing: 256B/512B alignment, 2-slot flush view caching,
//    immediateFlush & auto-frame-advance zero-alloc, and reset/destroy cleanup.
// -----------------------------------------------------------------------------

test('DynamicUniformRing 2-slot flush view reuse across wrap-around & incremental flushes, immediateFlush, and cleanup', () => {
  const { device, writeBufferCalls } = createMockGpuDevice({
    minUniformBufferOffsetAlignment: 256,
  });
  const ring = new DynamicUniformRing({
    device,
    byteSize: 1024,
    maxByteSize: 1024,
    framesInFlight: 3,
    allowWrap: true,
  });

  const allocOut = {};
  const flushOut = {};
  const frameOut = {};

  // Frame 0: push 4x64B (fills 1024B), then wrap-around push 1x64B at offset 0.
  // Flush produces 2 dirty ranges? Wait: fill 768B, flush [0, 768), push 256B at [768, 1024) + wrap 256B at [0, 256),
  // then flush emits 2 ranges: [0, 256) and [768, 1024).
  ring.beginFrame(0, frameOut);
  const pA = makePatternBytes(64, 1);
  const pB = makePatternBytes(64, 2);
  const pC = makePatternBytes(64, 3);
  const pD = makePatternBytes(64, 4);
  const pWrap = makePatternBytes(64, 5);

  assert.strictEqual(ring.pushConstantsInto(pA, allocOut), allocOut);
  assert.equal(allocOut.dynamicOffset, 0);
  assert.strictEqual(ring.pushConstantsInto(pB, allocOut), allocOut);
  assert.equal(allocOut.dynamicOffset, 256);
  assert.strictEqual(ring.pushConstantsInto(pC, allocOut), allocOut);
  assert.equal(allocOut.dynamicOffset, 512);
  assert.strictEqual(ring.flush(flushOut), flushOut);
  assert.equal(flushOut.uploadedBytes, 768);

  // Now push D at 768 and wrap payload at 0 -> two disjoint dirty ranges [0, 256) and [768, 1024).
  ring.pushConstantsInto(pD, allocOut);
  assert.equal(allocOut.dynamicOffset, 768);
  assert.equal(allocOut.wrapped, false);
  ring.pushConstantsInto(pWrap, allocOut);
  assert.equal(allocOut.dynamicOffset, 0);
  assert.equal(allocOut.wrapped, true);

  const callsBeforeWrapFlush = writeBufferCalls.length;
  ring.flush(flushOut);
  assert.equal(writeBufferCalls.length - callsBeforeWrapFlush, 2);
  const wrapView0 = writeBufferCalls[callsBeforeWrapFlush].dataRef;
  const wrapView1 = writeBufferCalls[callsBeforeWrapFlush + 1].dataRef;
  assert.deepEqual(wrapView0.subarray(0, 64), pWrap);
  assert.deepEqual(wrapView1.subarray(0, 64), pD);
  ring.endFrame({ out: frameOut });

  // Rotate 3 frames back to slot 0 and repeat the exact same 2-range pattern:
  // both subarray views must be served from slot 0's 2-slot cache with ZERO new subarray allocations!
  for (let f = 1; f <= 2; f += 1) {
    ring.beginFrame(f, frameOut);
    ring.pushConstantsInto(pA, allocOut);
    ring.flush(flushOut);
    ring.endFrame({ out: frameOut });
  }

  ring.beginFrame(3, frameOut);
  assert.equal(frameOut.slotIndex, 0);
  ring.writeStaged(0, pWrap, { out: allocOut });
  ring.writeStaged(768, pD, { out: allocOut });
  const callsBeforeCachedFlush = writeBufferCalls.length;
  ring.flush(flushOut);
  assert.equal(writeBufferCalls.length - callsBeforeCachedFlush, 2);
  assert.strictEqual(
    writeBufferCalls[callsBeforeCachedFlush].dataRef,
    wrapView0,
    'first dirty range must hit slot 2-entry flush view cache'
  );
  assert.strictEqual(
    writeBufferCalls[callsBeforeCachedFlush + 1].dataRef,
    wrapView1,
    'second dirty range must hit slot 2-entry flush view cache'
  );

  // Test immediateFlush + auto-frame-advance after endFrame() (zero-alloc internal scratch path).
  const immRing = new DynamicUniformRing({
    device,
    byteSize: 2048,
    maxByteSize: 2048,
    framesInFlight: 3,
    immediateFlush: true,
  });
  const immOut = {};
  for (let f = 0; f < 6; f += 1) {
    const payload = makePatternBytes(48, f + 10);
    assert.strictEqual(immRing.pushConstantsInto(payload, immOut), immOut);
    assert.equal(immOut.dynamicOffset, 0);
    assert.equal(immOut.dynamicOffset % 256, 0);
    const lastWrite = writeBufferCalls[writeBufferCalls.length - 1];
    assert.deepEqual(lastWrite.bytes.subarray(0, 48), payload);
    immRing.endFrame({ out: frameOut });
  }

  // Test reset() & idempotent destroy().
  ring.reset();
  assert.equal(ring.usedBytes, 0);
  ring.destroy();
  ring.destroy();
  immRing.destroy();
  assert.equal(ring.getStats().destroyed, true);
  assert.equal(ring._tmpBeginFrameResult.buffer, null);
  assert.throws(() => ring.allocate(64, allocOut), /destroyed/i);
});

// -----------------------------------------------------------------------------
// 4. ResourceTable: deferred destroy FIFO ordering & batch pooling, zero-alloc
//    writeBuffer & getBindGroupEntry, O(activeSlots) clearSlots, and cleanup.
// -----------------------------------------------------------------------------

test('ResourceTable deferred destroy FIFO ordering, batch pooling, re-entrancy safety, and zero-alloc hot paths', async () => {
  const { device, queue, destroyOrder, writeBufferCalls, flushFences } = createMockGpuDevice({
    deferWorkDone: true,
  });
  const table = new ResourceTable(device, { maxBindGroups: 16 });

  // 1) Direct Uint8Array writeBuffer skips redundant subarray allocation.
  table.createBuffer(1, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST });
  const alignedData = makePatternBytes(64, 3);
  assert.equal(table.writeBuffer(1, 0, alignedData), true);
  assert.strictEqual(
    writeBufferCalls[writeBufferCalls.length - 1].dataRef,
    alignedData,
    'aligned Uint8Array writeBuffer must pass input directly without subarray allocation'
  );

  // 2) Aligned SAB writeBuffer passes input directly without allocating _writeScratch;
  //    padded writes reuse exact _writeScratch AND cached _writeScratch subarray view across steady-state writes.
  const bigSab = new SharedArrayBuffer(128);
  const bigSabBytes = new Uint8Array(bigSab);
  bigSabBytes.set(makePatternBytes(128, 6));
  table.writeBuffer(1, 0, bigSabBytes);
  assert.strictEqual(
    writeBufferCalls[writeBufferCalls.length - 1].dataRef,
    bigSabBytes,
    'aligned SAB write on SAB-capable queue must pass input directly without scratch copy'
  );
  assert.strictEqual(table._writeScratch, null);

  const bigPadded = makePatternBytes(126, 6);
  table.writeBuffer(1, 0, bigPadded);
  assert.strictEqual(
    writeBufferCalls[writeBufferCalls.length - 1].dataRef,
    table._writeScratch,
    'exact-size padded write must pass _writeScratch directly without subarray'
  );

  const sab = new SharedArrayBuffer(50);
  const sabBytes = new Uint8Array(sab);
  sabBytes.set(makePatternBytes(50, 7));
  table.writeBuffer(1, 0, sabBytes);
  const cachedSub = table._writeScratchSubView;
  assert.equal(table._writeScratchSubLen, 52);
  table.writeBuffer(1, 0, sabBytes);
  assert.strictEqual(
    table._writeScratchSubView,
    cachedSub,
    'repeated padded/SAB writeBuffer must reuse cached scratch subarray view'
  );
  assert.strictEqual(writeBufferCalls[writeBufferCalls.length - 1].dataRef, cachedSub);
  assert.deepEqual(writeBufferCalls[writeBufferCalls.length - 1].bytes.subarray(0, 50), sabBytes);
  assert.equal(writeBufferCalls[writeBufferCalls.length - 1].bytes[50], 0);
  assert.equal(writeBufferCalls[writeBufferCalls.length - 1].bytes[51], 0);

  // 3) Synchronous endFrame() destroys deferred resources in exact FIFO order without allocating batches.
  table.beginFrame();
  const b10 = table.createBuffer(10, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM, label: 'b10' });
  const t20 = table.createTexture(20, { size: { width: 8, height: 8 }, format: 'rgba8unorm', label: 't20' });
  const b30 = table.createBuffer(30, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM, label: 'b30' });
  table.destroyBuffer(10);
  table.destroyTexture(20);
  table.destroyBuffer(30);
  assert.equal(b10.destroyed, false);
  assert.equal(t20.destroyed, false);
  assert.equal(b30.destroyed, false);
  assert.equal(table.getStats().pendingDeferredDestroys, 3);

  destroyOrder.length = 0;
  assert.equal(table.endFrame(), 3);
  assert.deepEqual(
    destroyOrder.map((e) => e.label),
    ['b10', 't20', 'b30'],
    'sync deferred destroy must preserve strict FIFO order'
  );
  assert.equal(table.getStats().pendingDeferredDestroys, 0);
  assert.equal(table.getMemoryStats().pendingDeferredDestroyBytes, 0);

  // 4) Async endFrame(queue) pools and reuses deferred batch objects across frames with FIFO ordering.
  for (let frame = 0; frame < 4; frame += 1) {
    table.beginFrame();
    const idA = 100 + frame * 2;
    const idB = 101 + frame * 2;
    table.createBuffer(idA, { size: 128, usage: GPU_BUFFER_USAGE.STORAGE, label: `f${frame}-a` });
    table.createTexture(idB, { size: { width: 4, height: 4 }, format: 'rgba8unorm', label: `f${frame}-b` });
    table.destroyBuffer(idA);
    table.destroyTexture(idB);
    destroyOrder.length = 0;
    const donePromise = table.endFrame(queue);
    assert.equal(table.getStats().pendingDeferredDestroys, 2);
    flushFences();
    const count = await donePromise;
    assert.equal(count, 2);
    assert.deepEqual(
      destroyOrder.map((e) => e.label),
      [`f${frame}-a`, `f${frame}-b`]
    );
    assert.ok(table._deferredBatchPool.length >= 1, 'completed async batch must return to pool');
  }
  assert.equal(table._deferredBatchPool.length, 1, 'steady-state single-in-flight frames pool exactly 1 batch');

  // 5) Re-entrant destroy() inside a deferred resource callback never double-destroys or infinite-loops.
  let reentrantCalls = 0;
  const trickyRes = {
    destroyed: false,
    destroy() {
      reentrantCalls += 1;
      this.destroyed = true;
      table.flushDeferredDestroys();
    },
  };
  table.beginFrame();
  table._destroyOrDefer(trickyRes, 'buffer');
  assert.equal(table.endFrame(), 1);
  assert.equal(reentrantCalls, 1);

  // 6) O(activeSlots) sparse clearSlots() + clearSlot() + zero-alloc getBindGroupEntry(..., out).
  table.createBuffer(50, { size: 512, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.createTexture(51, { size: { width: 16, height: 16 }, format: 'rgba8unorm' });
  table.createTextureView(52, 51, { mipLevelCount: 1 });
  table.setSlot(0, { kind: 'buffer', handle: 50, offset: 64, size: 128 });
  table.setSlot(511, { kind: 'texture', handle: 51 });
  table.setSlot(1023, { kind: 'buffer', handle: 50, offset: 0, size: 64 });
  table.setSlot(2048, { kind: 'texture', handle: 51 }); // overflow slot

  const bgEntryOut = {};
  assert.strictEqual(table.getBindGroupEntry(0, 0, bgEntryOut), bgEntryOut);
  assert.equal(bgEntryOut.binding, 0);
  assert.equal(bgEntryOut.resource.offset, 64);
  assert.equal(bgEntryOut.resource.size, 128);
  const bufBindingRef = bgEntryOut.resource;
  assert.strictEqual(table.getBindGroupEntry(2, 1023, bgEntryOut), bgEntryOut);
  assert.strictEqual(bgEntryOut.resource, bufBindingRef, 'buffer binding wrapper must be reused on out target');
  assert.equal(bgEntryOut.resource.offset, 0);
  assert.equal(bgEntryOut.resource.size, 64);

  assert.equal(table.clearSlot(511), true);
  assert.equal(table._boundFastSlotIndices.length, 2);
  const cleared = table.clearSlots();
  assert.equal(cleared, 3); // slots 0, 1023, and overflow 2048
  assert.equal(table._boundFastSlotIndices.length, 0);
  assert.equal(table.getStats().activeSlots, 0);

  // 7) Texture with child views destroys cleanly without array allocation & clear() resets pools.
  assert.equal(table.destroyTexture(51), true);
  assert.equal(table.getTextureView(52), undefined);

  table.clear({ resetStats: true });
  assert.equal(table._deferredBatchPool.length, 0);
  assert.equal(table._writeScratchSubView, null);
  assert.equal(table.getStats().liveHandles, 0);
});

// -----------------------------------------------------------------------------
// 5. Classic Worker (importScripts) + Node CJS dual compatibility across all 4 modules.
// -----------------------------------------------------------------------------

test('Classic Worker VM importScripts loads all 4 optimized modules cleanly with zero global leaks', () => {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Date,
    Float32Array,
    Float64Array,
    Uint32Array,
    Uint16Array,
    Uint8Array,
    Uint8ClampedArray,
    Int32Array,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    RegExp,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);

  const runWorkerFile = (rel) => {
    const abs = path.resolve(workersDir, rel);
    vm.runInContext(fs.readFileSync(abs, 'utf8'), sandbox, { filename: abs });
  };
  sandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      runWorkerFile(rel);
    }
  };

  runWorkerFile('./gpu_ring.js');
  runWorkerFile('./staging_pool.js');
  runWorkerFile('./uniform_ring.js');
  runWorkerFile('./resource_table.js');

  assert.ok(sandbox.PlayGta6GpuRing && typeof sandbox.PlayGta6GpuRing.GpuRingBuffer === 'function');
  assert.ok(sandbox.PlayGta6StagingPool && typeof sandbox.PlayGta6StagingPool.GpuStagingPool === 'function');
  assert.ok(sandbox.PlayGta6UniformRing && typeof sandbox.PlayGta6UniformRing.DynamicUniformRing === 'function');
  assert.ok(sandbox.PlayGta6ResourceTable && typeof sandbox.PlayGta6ResourceTable.ResourceTable === 'function');

  // Verify no internal helper symbols leaked to Worker global scope.
  assert.equal(sandbox.noop, undefined);
  assert.equal(sandbox.compareIdleEviction, undefined);
  assert.equal(sandbox.align4Fast, undefined);
  assert.equal(sandbox.bindCodec, undefined);
});
