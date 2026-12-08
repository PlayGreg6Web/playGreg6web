// Wave 6G-1 (#2419): Unit tests for:
//   1. RingDrainSlicer DEFAULT_BATCH_PACKETS 64 -> 512 (with explicit override preservation)
//   2. wgpu_pass_stream_ops MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN 256 -> 1024
//   3. Single-pass header scan (gpu_ring.js -> wgpu_pass_stream_ops.js): zero double scans
//      with exact intermediate Present coalescing parity (contiguous & wrapped) + direct fallback
//   4. Gated Atomics.notify(READ_POS, 1) on SPACE_WAITERS (Dekker protocol) or >=50% backpressure
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { Worker } from 'node:worker_threads';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const slicerMod = require('../web/workers/ring_drain_slicer.js');
const gpuRingMod = require('../web/workers/gpu_ring.js');
const streamOpsMod = require('../web/workers/wgpu_pass_stream_ops.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const { GpuRingBuffer, HEADER_INDEX, GPU_PACKET_HEADER_BYTES } = gpuRingMod;
const { WgpuCommandProcessor, OPCODES } = wgpuWorkerMod;

function makePacket(opcode, payloadBytes = 0, flags = 0) {
  const buf = new Uint8Array(GPU_PACKET_HEADER_BYTES + payloadBytes);
  const dv = new DataView(buf.buffer);
  dv.setUint16(0, opcode & 0xffff, true);
  dv.setUint16(2, flags & 0xffff, true);
  dv.setUint32(4, payloadBytes >>> 0, true);
  return buf;
}

function createMinimalMockGpu() {
  let submitCount = 0;
  const device = {
    features: new Set(),
    limits: {
      maxTextureDimension2D: 8192,
      maxBufferSize: 256 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    queue: {
      submit() {
        submitCount += 1;
      },
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { end() {} };
        },
        beginComputePass() {
          return { end() {} };
        },
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToBuffer() {},
        copyTextureToTexture() {},
        finish() {
          return {};
        },
      };
    },
    createBuffer(desc) {
      return {
        size: desc.size,
        usage: desc.usage,
        destroy() {},
      };
    },
    createTexture(desc) {
      return {
        size: desc.size,
        format: desc.format,
        createView() {
          return {};
        },
        destroy() {},
      };
    },
    createSampler() {
      return {};
    },
    createShaderModule() {
      return {};
    },
    createBindGroupLayout() {
      return {};
    },
    createPipelineLayout() {
      return {};
    },
    createBindGroup() {
      return {};
    },
    createRenderPipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
  };
  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture() {
      return {
        width: 1280,
        height: 720,
        format: 'bgra8unorm',
        createView() {
          return {};
        },
      };
    },
  };
  return {
    device,
    ctx,
    getSubmitCount: () => submitCount,
  };
}

// =============================================================================
// 1. RingDrainSlicer DEFAULT_BATCH_PACKETS === 512 + explicit override support
// =============================================================================

test('RingDrainSlicer defaults batchPackets to 512 and preserves explicit caller overrides', () => {
  assert.equal(slicerMod.DEFAULT_BATCH_PACKETS, 512);

  const procDefault = {
    _zeroAllocDrainOpts: { maxPackets: 256, reuseResult: true, directView: true },
    _drainIntoOpts: { maxPackets: 256, reuseResult: true, directView: true },
    drainRing() {
      return { bytesDrained: 0, presents: 0, frameCount: 0 };
    },
  };
  const slicerDefault = slicerMod.install(procDefault, 12, { schedule: () => {} });
  assert.ok(slicerDefault);
  assert.equal(procDefault._zeroAllocDrainOpts.maxPackets, 512);
  assert.equal(procDefault._drainIntoOpts.maxPackets, 512);
  slicerDefault.dispose();

  const procExplicit = {
    _zeroAllocDrainOpts: { maxPackets: 256, reuseResult: true, directView: true },
    _drainIntoOpts: { maxPackets: 256, reuseResult: true, directView: true },
    drainRing() {
      return { bytesDrained: 0, presents: 0, frameCount: 0 };
    },
  };
  const slicerExplicit = slicerMod.install(procExplicit, 12, {
    schedule: () => {},
    batchPackets: 64,
  });
  assert.ok(slicerExplicit);
  assert.equal(procExplicit._zeroAllocDrainOpts.maxPackets, 64);
  assert.equal(procExplicit._drainIntoOpts.maxPackets, 64);
  slicerExplicit.dispose();
});

// =============================================================================
// 2. wgpu_pass_stream_ops MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN === 1024
// =============================================================================

test('wgpu_pass_stream_ops drains up to 1024 batches per drainRing call and preserves explicit small caps', () => {
  assert.equal(streamOpsMod.MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN, 1024);

  // Real WgpuCommandProcessor (via wgpu_pass_dispatch.js) drains 600 batches (> old 256 cap) in 1 call
  // and caps cleanly at 1024 on 1100 queued batches.
  const gpu = createMinimalMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  let remaining = 1100;
  let calls = 0;
  proc.attachRing({
    drainBatchZeroAlloc() {
      if (remaining <= 0) return { bytes: 0, remainingBytes: 0 };
      calls += 1;
      remaining -= 1;
      return { bytes: 16, remainingBytes: remaining * 16 };
    },
  });

  const first = proc.drainRing();
  assert.equal(calls, 1024, 'drainRing must drain 1024 batches (up from 256) in a single call');
  assert.equal(remaining, 76);
  assert.equal(first.bytesDrained, 1024 * 16);

  const second = proc.drainRing();
  assert.equal(calls, 1100);
  assert.equal(remaining, 0);
  assert.equal(second.bytesDrained, 76 * 16);
  proc.destroy();

  // Explicit small override (e.g. unit test passing 4) is preserved.
  const customOps = {};
  streamOpsMod.installWgpuPassStreamOps(customOps, { MAX_ZERO_ALLOC_RING_DRAIN_BATCHES: 4 });
  let customCalls = 0;
  let customRem = 10;
  const mockProc = {
    _destroyed: false,
    device: {},
    ctx: {},
    frameCount: 0,
    _zeroAllocDrains: 0,
    _zeroAllocDrainOpts: {},
    _onZeroAllocDrainSpan() {},
    ring: {
      drainBatchZeroAlloc() {
        customCalls += 1;
        customRem -= 1;
        return { bytes: 8, remainingBytes: customRem * 8 };
      },
    },
  };
  customOps.drainRing(mockProc);
  assert.equal(customCalls, 4, 'explicit non-legacy batch cap override must be respected');
});

// =============================================================================
// 3. Single-pass header scan (zero double scan + exact Present coalescing)
// =============================================================================

test('GpuRingBuffer.drainBatchZeroAlloc pre-scans PRESENT count & lastPresentOffset across contiguous and wrapped spans', () => {
  const cap = 256;
  const producer = GpuRingBuffer.create(cap);
  const consumer = GpuRingBuffer.attach(producer.sab);

  // Case A: Contiguous span with 0 Presents.
  producer.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);
  producer.writePacket(OPCODES.NOP, 0, new Uint8Array(16), false);
  let scanRef = null;
  consumer.drainBatchZeroAlloc((_v, _off, _len, span) => {
    scanRef = span.presentScan;
    assert.strictEqual(consumer._activeSpan, span, '_activeSpan must be set during handler');
    assert.equal(span.presentScanned, true);
    assert.equal(span.presentCount, 0);
    assert.equal(span.lastPresentOffset, -1);
    assert.equal(span.presentScan.count, 0);
    assert.equal(span.presentScan.lastOffset, -1);
  }, { directView: true, reuseResult: true });
  assert.strictEqual(consumer._activeSpan, null, '_activeSpan must be cleared after handler');

  // Case B: Contiguous span with 2 Presents (plus trailing truncated PRESENT header ignored).
  const startB = consumer.readPos & (cap - 1);
  producer.writePacket(OPCODES.NOP, 0, new Uint8Array(4), false);      // +0, len 12
  producer.writePacket(OPCODES.PRESENT, 0, null, false);               // +12, len 8
  producer.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);      // +20, len 16
  producer.writePacket(OPCODES.PRESENT, 0, null, false);               // +36, len 8
  const partialPresent = makePacket(OPCODES.PRESENT, 8);
  producer.writeBytes(partialPresent.subarray(0, 10), false);          // truncated (needs 16B)

  consumer.drainBatchZeroAlloc((_v, _off, len, span) => {
    assert.strictEqual(span.presentScan, scanRef, 'presentScan scratch object must be reused');
    assert.equal(span.wrapped, false);
    assert.equal(len, 44);
    assert.equal(span.presentScanned, true);
    assert.equal(span.presentCount, 2);
    assert.equal(span.lastPresentOffset, startB + 36);
    assert.equal(span.dataView.getUint16(span.lastPresentOffset, true), OPCODES.PRESENT);
  }, { directView: true, reuseResult: true });

  // Finish the truncated packet and drain it.
  producer.writeBytes(partialPresent.subarray(10), false);
  consumer.drainBatchZeroAlloc(() => {}, { directView: true, reuseResult: true });

  // Case C: Wrapped span where a PRESENT header itself straddles the ring wrap boundary!
  // Advance readPos to cap - 20 = 236.
  const pad = ((cap - 20) - (consumer.readPos & (cap - 1)) + cap) & (cap - 1);
  if (pad > 0) {
    producer.writeBytes(new Uint8Array(pad), false);
    consumer.drainTo(() => {});
  }
  assert.equal(consumer.readPos & (cap - 1), cap - 20);
  // Write: 16B NOP (236..252), then 8B PRESENT straddling 252..256 + 0..4, then 8B NOP (4..12), then 8B PRESENT (12..20).
  producer.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);      // rel 0..16
  producer.writePacket(OPCODES.PRESENT, 0, null, false);               // rel 16..24 (header splits across wrap!)
  producer.writePacket(OPCODES.NOP, 0, null, false);                   // rel 24..32
  producer.writePacket(OPCODES.PRESENT, 0, null, false);               // rel 32..40

  consumer.drainBatchZeroAlloc((_v, _off, len, span) => {
    assert.equal(span.wrapped, true);
    assert.equal(span.viewOffset, 0);
    assert.equal(len, 40);
    assert.equal(span.presentScanned, true);
    assert.equal(span.presentCount, 2);
    assert.equal(span.lastPresentOffset, 32);
    assert.equal(span.dataView.getUint16(span.lastPresentOffset, true), OPCODES.PRESENT);
  }, { directView: true, reuseResult: true });

  // Case D: framed: false sets presentScanned === false; handler throw still clears _activeSpan.
  producer.writePacket(OPCODES.PRESENT, 0, null, false);
  assert.throws(() => {
    consumer.drainBatchZeroAlloc((_v, _off, _len, span) => {
      assert.equal(span.presentScanned, false);
      assert.strictEqual(consumer._activeSpan, span);
      throw new Error('boom');
    }, { framed: false });
  }, /boom/);
  assert.strictEqual(consumer._activeSpan, null, '_activeSpan must be cleared even if handler throws');
});

test('WgpuCommandProcessor.drainRing skips scanCommandViewPresents while preserving exact Present coalescing and direct fallback', () => {
  const gpu = createMinimalMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const ring = GpuRingBuffer.create(1024);
  proc.attachRing(ring);

  let scanCalls = 0;
  const origScan = proc._scanCommandViewPresents.bind(proc);
  proc._scanCommandViewPresents = (view, start, end) => {
    scanCalls += 1;
    return origScan(view, start, end);
  };

  // Enqueue 3 Presents + NOPs (contiguous) -> intermediate 2 must coalesce, 1 final Present executes, 0 scan calls!
  ring.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);
  ring.writePacket(OPCODES.PRESENT, 0, null, false);
  ring.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);
  ring.writePacket(OPCODES.PRESENT, 0, null, false);
  ring.writePacket(OPCODES.NOP, 0, new Uint8Array(8), false);
  ring.writePacket(OPCODES.PRESENT, 0, null, false);

  const r1 = proc.drainRing();
  assert.equal(scanCalls, 0, 'drainBatchZeroAlloc path must reuse pre-scanned presents with 0 second header scans');
  assert.equal(r1.presents, 1, '3 queued Presents in one span must coalesce 2 intermediate and execute 1 final');
  assert.equal(proc._coalescedPresents, 2);

  // Advance near ring wrap boundary and enqueue 2 wrapped Presents -> still 0 scan calls and exact coalescing!
  const cap = ring.capacityBytes;
  const pad = ((cap - 12) - (ring.readPos & (cap - 1)) + cap) & (cap - 1);
  if (pad > 0) {
    ring.writeBytes(new Uint8Array(pad), false);
    ring.drainTo(() => {});
  }
  ring.writePacket(OPCODES.PRESENT, 0, null, false); // at cap - 12..cap - 4
  ring.writePacket(OPCODES.PRESENT, 0, null, false); // straddles cap - 4..4
  // Force a single multi-packet wrapped span here to verify wrapped Present coalescing & scan skip.
  proc._zeroAllocDrainOpts.stopAtWrap = false;
  const r2 = proc.drainRing();
  proc._zeroAllocDrainOpts.stopAtWrap = true;
  assert.equal(scanCalls, 0, 'wrapped drainBatchZeroAlloc span must also skip second header scan');
  assert.equal(r2.presents, 1);
  assert.equal(proc._coalescedPresents, 3);

  // Direct _executeCommandView call without drainBatchZeroAlloc must fall back to _scanCommandViewPresents!
  const directBuf = new Uint8Array(16);
  directBuf.set(makePacket(OPCODES.PRESENT, 0), 0);
  directBuf.set(makePacket(OPCODES.PRESENT, 0), 8);
  const directView = new DataView(directBuf.buffer);
  const directPresents = proc._executeCommandView(directView, 0, 16, true, false);
  assert.equal(scanCalls, 1, 'direct executeCommandView without preScannedPresents must fall back to scanCommandViewPresents');
  assert.equal(directPresents, 1);
  assert.equal(proc._coalescedPresents, 4);

  // Direct _executeCommandView with explicit preScannedPresents skips scanCommandViewPresents.
  const prePresents = proc._executeCommandView(directView, 0, 16, true, false, { count: 2, lastOffset: 8 });
  assert.equal(scanCalls, 1);
  assert.equal(prePresents, 1);
  assert.equal(proc._coalescedPresents, 5);

  proc.destroy();
});

// =============================================================================
// 4. Gated Atomics.notify(READ_POS, 1) on SPACE_WAITERS & Backpressure
// =============================================================================

test('GpuRingBuffer gates Atomics.notify(READ_POS) when uncontended and wakes waitForSpaceAsync at low occupancy via SPACE_WAITERS', async () => {
  assert.equal(HEADER_INDEX.SPACE_WAITERS, 10, 'SPACE_WAITERS must live at word 10 (padding[2]), leaving words 8 & 9 untouched');

  const cap = 4096;
  const producer = GpuRingBuffer.create(cap);
  const consumer = GpuRingBuffer.attach(producer.sab);

  // Preserve word 8 (DEVICE_RECOVERY_GEN) and word 9 (WAKER_FLAGS_IDX) sentinel values.
  Atomics.store(producer.headerU32, HEADER_INDEX.DEVICE_RECOVERY_GEN, 0x12345678);
  Atomics.store(producer.headerU32, 9, 0x00000001);

  const origNotify = Atomics.notify;
  let readPosNotifies = 0;
  Atomics.notify = (ta, idx, count) => {
    if (idx === HEADER_INDEX.READ_POS) readPosNotifies += 1;
    return origNotify(ta, idx, count);
  };

  try {
    // 1) Low occupancy (128B / 4096B = 3.1%), 0 SPACE_WAITERS -> 0 READ_POS notifies across all drain methods.
    for (let i = 0; i < 4; i += 1) {
      producer.writePacket(OPCODES.NOP, 0, new Uint8Array(24), false);
    }
    consumer.drainBatchZeroAlloc(() => {}, { maxPackets: 2, directView: true, reuseResult: true });
    consumer.drainInto(() => {}, { maxPackets: 1, directView: true, reuseResult: true });
    consumer.drainBatch(() => {}, 1);
    assert.equal(readPosNotifies, 0, 'uncontended <50% drains must issue 0 Atomics.notify(READ_POS) calls');

    // 2) High occupancy (>=50% full, 0 SPACE_WAITERS) -> notifies READ_POS once (protects external C++/loader waiters).
    producer.writeBytes(new Uint8Array(2048), false);
    consumer.drainTo(() => {});
    assert.equal(readPosNotifies, 1, 'backpressured >=50% drain must notify READ_POS');

    // 3) Low occupancy (512B / 4096B = 12.5%) WITH active waitForSpaceAsync(3800) waiter:
    //    must increment SPACE_WAITERS, notify READ_POS on drain, wake immediately ('ok'), and decrement back to 0.
    if (typeof Atomics.waitAsync === 'function') {
      producer.writePacket(OPCODES.NOP, 0, new Uint8Array(504), false); // 512B used -> 3584B free < 3800B needed
      const waitPromise = producer.waitForSpaceAsync(3800, 2000);
      assert.equal(Atomics.load(producer.headerI32, HEADER_INDEX.SPACE_WAITERS), 1);

      const notifiesBefore = readPosNotifies;
      consumer.drainBatchZeroAlloc(() => {}, { directView: true, reuseResult: true });
      assert.equal(
        readPosNotifies,
        notifiesBefore + 1,
        'consumer MUST notify READ_POS at low occupancy when SPACE_WAITERS > 0'
      );

      const status = await waitPromise;
      assert.equal(status, 'ok', 'waitForSpaceAsync must wake immediately with ok (no lost wakeup)');
      assert.equal(Atomics.load(producer.headerI32, HEADER_INDEX.SPACE_WAITERS), 0, 'SPACE_WAITERS must return to 0 after wake');
    }
  } finally {
    Atomics.notify = origNotify;
  }

  assert.equal(Atomics.load(producer.headerU32, HEADER_INDEX.DEVICE_RECOVERY_GEN), 0x12345678);
  assert.equal(Atomics.load(producer.headerU32, 9), 0x00000001);
});

test('Multi-thread Dekker stress: worker waitForSpace on low-occupancy ring never loses a wakeup', async () => {
  const cap = 4096;
  const consumer = GpuRingBuffer.create(cap);
  const gpuRingPath = path.join(repoRoot, 'web', 'workers', 'gpu_ring.js');
  const rounds = 200;

  // Worker writes 512B (12.5% occupancy < 50% watermark!), then waits for 3800B free
  // (only possible if SPACE_WAITERS Dekker wakeup fires on low-occupancy drain!).
  const workerCode = `
    const { parentPort, workerData } = require('node:worker_threads');
    const { GpuRingBuffer } = require(workerData.gpuRingPath);
    const prod = GpuRingBuffer.attach(workerData.sab);
    const payload = new Uint8Array(504); // 512B total packet
    let timeouts = 0;
    let wakes = 0;
    for (let i = 0; i < workerData.rounds; i += 1) {
      while (!prod.writePacket(1, i & 0xffff, payload, true)) {
        const w = prod.waitForSpace(512, 1000);
        if (w === 'timed-out') timeouts += 1;
      }
      // Ring now has 512B (12.5% full < 50%), wait for 3800B free (needs consumer drain!).
      while (prod.freeBytes() < 3800) {
        const w = prod.waitForSpace(3800, 1000);
        if (w === 'timed-out') {
          timeouts += 1;
          break;
        }
        wakes += 1;
      }
    }
    parentPort.postMessage({ timeouts, wakes, spaceWaiters: Atomics.load(prod.headerI32, 10) });
  `;

  const worker = new Worker(workerCode, {
    eval: true,
    workerData: { sab: consumer.sab, gpuRingPath, rounds },
  });

  let workerResult = null;
  const donePromise = new Promise((resolve, reject) => {
    worker.on('message', (msg) => {
      workerResult = msg;
      resolve();
    });
    worker.on('error', reject);
    worker.on('exit', (code) => {
      if (code !== 0) reject(new Error(`worker exited with code ${code}`));
    });
  });

  let drainedPackets = 0;
  const deadline = Date.now() + 10000;
  while (workerResult === null && Date.now() < deadline) {
    const res = consumer.drainBatchZeroAlloc(() => {}, { maxPackets: 512, directView: true, reuseResult: true });
    if (res.packets > 0) {
      drainedPackets += res.packets;
    } else {
      await new Promise((r) => setImmediate(r));
    }
  }

  await donePromise;
  // Drain any final packet.
  consumer.drainBatchZeroAlloc((_v, _o, _l, span) => {
    drainedPackets += span.packets;
  }, { maxPackets: 512, directView: true, reuseResult: true });

  assert.equal(workerResult.timeouts, 0, 'zero lost wakeups / timeouts under 200-round low-occupancy Dekker stress');
  assert.equal(workerResult.spaceWaiters, 0, 'SPACE_WAITERS must return to 0');
  assert.equal(drainedPackets, rounds);
});

test('Classic Web Worker UMD compatibility for ring_drain_slicer.js, gpu_ring.js, and wgpu_pass_stream_ops.js', () => {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Date,
    Math,
    Number,
    String,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    RangeError,
    TypeError,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    setTimeout,
    clearTimeout,
    MessageChannel,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  for (const rel of ['web/workers/ring_drain_slicer.js', 'web/workers/gpu_ring.js', 'web/workers/wgpu_pass_stream_ops.js']) {
    const full = path.join(repoRoot, rel);
    vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
  }
  assert.equal(sandbox.PlayGta6RingDrainSlicer.DEFAULT_BATCH_PACKETS, 512);
  assert.equal(sandbox.PlayGta6GpuRing.HEADER_INDEX.SPACE_WAITERS, 10);
  assert.equal(sandbox.PlayGta6WgpuPassStreamOps.MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN, 1024);
});
