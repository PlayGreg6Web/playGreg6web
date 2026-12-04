// Cross-channel ordering & observability between the SAB GPU command ring and
// postMessage fallback packets (#2419):
//   1. RingDrainSlicer.settleBefore drains unread ring bytes even when pending === false.
//   2. createWgpuWorkerHandler drains unread ring bytes before ordered postMessage payloads
//      both when _drainSlicer is active (pending or idle) and when _drainSlicer is null/disabled.
//   3. host_wgpu_submit / submitViaGpuRing (in both loader_wasm_imports.js and loader.js)
//      emits a rate-limited diagnostic warning + telemetry counter on too-large fallback and
//      pokes ring drain when unread ring bytes precede a fallback postMessage.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  install,
  settleBeforeMessage,
  RingDrainSlicer,
} = require('../web/workers/ring_drain_slicer.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const { installWgpuPassStreamOps } = require('../web/workers/wgpu_pass_stream_ops.js');
const { createWgpuWorkerHandler } = require('../web/workers/wgpu_worker_message_handler.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');

const REPO_ROOT = path.resolve(import.meta.dirname, '..');
const LOADER_PATH = path.join(REPO_ROOT, 'web', 'loader.js');

const TEST_OPCODE = 0x7f;

function encodeSeqPacket(seq, opcode = TEST_OPCODE, extraBytes = 0) {
  const payloadBytes = 4 + extraBytes;
  const out = new Uint8Array(8 + payloadBytes);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  view.setUint32(8, seq >>> 0, true);
  return out;
}

function decodeSeqPackets(bufOrView, events, source) {
  const u8 =
    bufOrView instanceof Uint8Array
      ? bufOrView
      : ArrayBuffer.isView(bufOrView)
        ? new Uint8Array(bufOrView.buffer, bufOrView.byteOffset, bufOrView.byteLength)
        : new Uint8Array(bufOrView);
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let off = 0;
  while (off + 8 <= u8.byteLength) {
    const opcode = view.getUint16(off, true);
    const payloadBytes = view.getUint32(off + 4, true);
    if (off + 8 + payloadBytes > u8.byteLength) break;
    const seq = payloadBytes >= 4 ? view.getUint32(off + 8, true) : -1;
    events.push({ source, opcode, seq });
    off += 8 + payloadBytes;
  }
}

function makeOrderingProcessor({
  ring,
  events,
  maxBatchesPerDrain = 64,
  maxPacketsPerBatch = 256,
  clock = null,
}) {
  const streamOps = {};
  installWgpuPassStreamOps(streamOps, { MAX_ZERO_ALLOC_RING_DRAIN_BATCHES: maxBatchesPerDrain });
  const p = {
    ring,
    device: {},
    ctx: {},
    frameCount: 0,
    drainCalls: 0,
    _destroyed: false,
    _zeroAllocDrains: 0,
    _zeroAllocDrainOpts: { reuseResult: true, directView: true, maxPackets: maxPacketsPerBatch },
    _drainRingResultScratch: { frameCount: 0, presents: 0, bytesDrained: 0 },
  };
  p._onZeroAllocDrainSpan = (_bytesView, _byteOffset, byteLength, span) => {
    p._zeroAllocDrainSpanBytes = byteLength;
    const view = span.dataView;
    let off = span.viewOffset;
    const end = off + byteLength;
    while (off + 8 <= end) {
      const opcode = view.getUint16(off, true);
      const payloadBytes = view.getUint32(off + 4, true);
      const seq = payloadBytes >= 4 ? view.getUint32(off + 8, true) : -1;
      events.push({ source: 'ring', opcode, seq });
      if (clock) clock.t += 1;
      off += 8 + payloadBytes;
    }
  };
  p.drainRing = function drainRing(opts) {
    p.drainCalls += 1;
    return streamOps.drainRing(p, opts);
  };
  p.executeCommandBuffer = function executeCommandBuffer(input) {
    decodeSeqPackets(input, events, 'postMessage');
    return { frameCount: p.frameCount, presents: 0 };
  };
  p.attachRing = function attachRing(nextRing) {
    p.ring = nextRing;
  };
  return p;
}

function loaderJsCreateHostImports() {
  const sandbox = {
    console: { log() {}, warn() {}, error() {}, info() {} },
    ArrayBuffer, Uint8Array, Int32Array, Uint32Array, Float32Array, Float64Array, BigInt64Array, BigUint64Array,
    DataView, SharedArrayBuffer, Atomics, BigInt, TextEncoder, TextDecoder, URL, URLSearchParams,
    Map, Set, WeakMap, Promise, Error, RangeError, TypeError, Date, Math, JSON, Number, String, Object, Array,
    Symbol, Reflect, WebAssembly, setTimeout, clearTimeout, queueMicrotask,
  };
  sandbox.globalThis = sandbox;
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), vm.createContext(sandbox), { filename: LOADER_PATH });
  return sandbox.PlayGta6Loader.createHostImports;
}

test('RingDrainSlicer.settleBefore drains unread ring bytes even when pending === false', () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  const packetCount = 40;
  for (let i = 0; i < packetCount; i += 1) {
    ring.writeBytes(encodeSeqPacket(i));
  }
  const clock = { t: 0, now: () => clock.t };
  const events = [];
  let scheduled = 0;
  // Cap to 2 batches * 4 packets = 8 packets per drainRing call so settleBefore must loop.
  const processor = makeOrderingProcessor({
    ring,
    events,
    maxBatchesPerDrain: 2,
    maxPacketsPerBatch: 4,
    clock,
  });
  const slicer = install(processor, 6, {
    now: clock.now,
    schedule: () => { scheduled += 1; },
    batchPackets: 4,
  });
  assert.ok(slicer instanceof RingDrainSlicer);
  assert.equal(slicer.pending, false, 'no sliced drain continuation is pending yet');
  assert.ok(ring.availableBytes() > 0);

  const drain = () => {
    const res = processor.drainRing({ reuseResult: true });
    slicer.afterDrain(res, drain);
  };

  // Non-ordered messages must not flush the ring.
  assert.equal(slicer.settleBefore({ type: 'drain-ring' }, drain), false);
  assert.equal(events.length, 0);
  assert.equal(slicer.stats.orderFlushes, 0);

  // Ordered cmdBuffer must synchronously drain all unread bytes even though pending === false.
  assert.equal(slicer.settleBefore({ cmdBuffer: new ArrayBuffer(12) }, drain), true);
  assert.equal(ring.availableBytes(), 0, 'ring must be completely drained');
  assert.deepEqual(
    events.map((e) => e.seq),
    Array.from({ length: packetCount }, (_, i) => i),
  );
  assert.equal(slicer.stats.orderFlushes, 1);
  assert.equal(slicer.pending, false, 'unbounded settleBefore must not schedule a sliced continuation');
  assert.equal(slicer.stats.cutDrains, 0, 'unbounded settleBefore must not record a cutDrain');
  assert.equal(scheduled, 0);

  // When ring is already empty and pending === false, settleBefore is a no-op.
  assert.equal(slicer.settleBefore({ cmdBuffer: new ArrayBuffer(12) }, drain), false);
  assert.equal(slicer.stats.orderFlushes, 1);
});

test('wgpu_worker_message_handler drains unread SAB ring bytes before cmdBuffer when _drainSlicer is null', () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  const ringPackets = 24;
  for (let i = 0; i < ringPackets; i += 1) {
    ring.writeBytes(encodeSeqPacket(i));
  }
  const events = [];
  // Force multiple drainRing iterations (2 batches * 4 packets = 8 packets per drain call).
  const processor = makeOrderingProcessor({
    ring,
    events,
    maxBatchesPerDrain: 2,
    maxPacketsPerBatch: 4,
  });
  assert.equal(processor._drainSlicer, undefined, 'slicer is disabled/null');

  const handler = createWgpuWorkerHandler({
    processor,
    postMessage() {},
  });

  // Non-ordered message must leave ring bytes untouched.
  handler.handleMessage({ type: 'gpu-stats', id: 1 });
  assert.equal(events.length, 0);
  assert.ok(ring.availableBytes() > 0);

  // Ordered cmdBuffer message arrives with unread ring bytes and no prior drain-ring message.
  const fallbackPkt = encodeSeqPacket(999);
  handler.handleMessage({ cmdBuffer: fallbackPkt.buffer, byteLength: fallbackPkt.byteLength });

  assert.equal(ring.availableBytes(), 0, 'ring must be empty after ordered cmdBuffer');
  assert.equal(events.length, ringPackets + 1);
  assert.deepEqual(
    events.slice(0, ringPackets).map((e) => e.seq),
    Array.from({ length: ringPackets }, (_, i) => i),
    'all unread ring packets must execute before cmdBuffer',
  );
  assert.deepEqual(events[ringPackets], { source: 'postMessage', opcode: TEST_OPCODE, seq: 999 });
  assert.ok(processor.drainCalls >= 3, `expected multi-pass ring drain, got ${processor.drainCalls}`);
});

test('wgpu_worker_message_handler drains unread SAB ring bytes before cmdBuffer when _drainSlicer is idle (pending === false)', () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  for (let i = 0; i < 10; i += 1) {
    ring.writeBytes(encodeSeqPacket(i));
  }
  const clock = { t: 0, now: () => clock.t };
  const events = [];
  const processor = makeOrderingProcessor({ ring, events, clock });
  const slicer = install(processor, 6, { now: clock.now, schedule: (fn) => setImmediate(fn), batchPackets: 4 });
  assert.equal(slicer.pending, false);

  const handler = createWgpuWorkerHandler({
    processor,
    postMessage() {},
  });

  const fallbackPkt = encodeSeqPacket(500);
  handler.handleMessage({ type: 'submit', buffer: fallbackPkt.buffer });

  assert.equal(ring.availableBytes(), 0);
  assert.deepEqual(
    events.map((e) => e.seq),
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 500],
  );
  assert.equal(events[10].source, 'postMessage');
  assert.equal(slicer.stats.orderFlushes, 1);
});

test('settleBeforeMessage stops safely on a stuck mock ring without infinite looping', () => {
  let drainCalls = 0;
  const stuckProcessor = {
    _destroyed: false,
    ring: { availableBytes: () => 32 },
    drainRing() {
      drainCalls += 1;
      return { bytesDrained: 0, presents: 0, frameCount: 0 };
    },
  };
  const flushed = settleBeforeMessage(stuckProcessor, { cmdBuffer: new ArrayBuffer(8) }, () => {
    stuckProcessor.drainRing();
  });
  assert.equal(flushed, true);
  assert.equal(drainCalls, 1, 'must break immediately when drain makes no progress');
});

for (const [name, createHostImports] of [
  ['loader_wasm_imports.js', wasmImports.createHostImports],
  ['loader.js', loaderJsCreateHostImports()],
]) {
  test(`${name}: too-large fallback emits rate-limited warning, counts stat, pokes drain, and preserves end-to-end order`, () => {
    const ring = GpuRingBuffer.create(1024); // 1 KiB ring capacity
    const logs = [];
    const fallbackBatches = [];
    let drainPokes = 0;

    // Build a 16 KiB guest memory containing:
    //  - offset 0: small packet seq=1 (12 bytes)
    //  - offset 64: mid-batch [small seq=2 (12B), oversized opcode=13 seq=3 (1200B), trailing small seq=4 (12B)]
    //  - offset 2048: standalone oversized opcode=5 seq=10 (1200B)
    const memory = new SharedArrayBuffer(16 * 1024);
    const heap = new Uint8Array(memory);

    const p1 = encodeSeqPacket(1, 35); // CreateTexture2
    heap.set(p1, 0);

    const p2 = encodeSeqPacket(2, 22); // CreateBindGroupLayout (fits in ring)
    const p3 = encodeSeqPacket(3, 13, 1188); // WriteTexture, total = 8 + 4 + 1188 = 1200 > 1024
    const p4 = encodeSeqPacket(4, 32); // CreateBindGroup2 (trailing after oversized)
    heap.set(p2, 64);
    heap.set(p3, 64 + p2.byteLength);
    heap.set(p4, 64 + p2.byteLength + p3.byteLength);
    const midBatchLen = p2.byteLength + p3.byteLength + p4.byteLength;

    const pStandaloneBig = encodeSeqPacket(10, 5, 1188); // CreateShaderModule, total = 1200 > 1024
    heap.set(pStandaloneBig, 2048);

    const imports = createHostImports({
      memory,
      gpuRing: ring,
      log: (msg) => logs.push(msg),
      report: () => {},
      onSabRingDrainNeeded: () => { drainPokes += 1; },
      wgpuSubmit: (bytes) => {
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        fallbackBatches.push(copy);
      },
    });

    // 1. Submit small packet p1 onto SAB ring (still unread in ring).
    imports.env.host_wgpu_submit(0n, BigInt(p1.byteLength));
    assert.equal(fallbackBatches.length, 0);
    assert.equal(ring.availableBytes(), p1.byteLength);

    // 2. Submit mid-batch [p2, p3(too-large), p4]: p2 goes to ring, [p3, p4] fall back to postMessage with warning.
    imports.env.host_wgpu_submit(64n, BigInt(midBatchLen));
    assert.equal(fallbackBatches.length, 1);
    assert.equal(logs.length, 1);
    assert.match(
      logs[0],
      /\[wgpu-submit\] SAB ring packet too-large \(opcode=13 packetBytes=1200 ringCap=1024\): 1212 bytes go by postMessage, out of ring order/,
    );
    assert.equal(imports.getWgpuSubmitStats().sabRingTooLargeFallbacks, 1);

    // Verify receiver executes [p1, p2] from SAB ring BEFORE [p3, p4] from postMessage even with _drainSlicer === null!
    const events = [];
    const processor = makeOrderingProcessor({ ring, events });
    const handler = createWgpuWorkerHandler({ processor, postMessage() {} });
    handler.handleMessage({ cmdBuffer: fallbackBatches[0].buffer, byteLength: fallbackBatches[0].byteLength });
    assert.deepEqual(
      events.map((e) => e.seq),
      [1, 2, 3, 4],
      'receiver must drain p1+p2 from SAB ring before executing fallback [p3, p4]',
    );
    assert.deepEqual(
      events.map((e) => e.source),
      ['ring', 'ring', 'postMessage', 'postMessage'],
    );

    // 3. Submit another small packet to ring, then a standalone oversized packet at offset 0 (consumedBytes === 0).
    //    Verify drain poke fires before postMessage fallback!
    imports.env.host_wgpu_submit(0n, BigInt(p1.byteLength));
    const pokesBefore = drainPokes;
    imports.env.host_wgpu_submit(2048n, BigInt(pStandaloneBig.byteLength));
    assert.ok(drainPokes > pokesBefore, 'must poke ring drain when unread ring bytes exist before consumedBytes===0 fallback');
    assert.equal(logs.length, 2);
    assert.match(
      logs[1],
      /\[wgpu-submit\] SAB ring packet too-large \(opcode=5 packetBytes=1200 ringCap=1024\): 1200 bytes go by postMessage/,
    );

    // 4. Rate-limit check: 10 more too-large submits -> counter reaches 12, warnings capped at 8.
    for (let i = 0; i < 10; i += 1) {
      imports.env.host_wgpu_submit(2048n, BigInt(pStandaloneBig.byteLength));
    }
    assert.equal(imports.getWgpuSubmitStats().sabRingTooLargeFallbacks, 12);
    assert.equal(logs.length, 8, 'too-large diagnostic warnings must be rate-limited to 8');
  });
}
