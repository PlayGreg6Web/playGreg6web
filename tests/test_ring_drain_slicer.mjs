// Time-sliced SAB ring drain (#2419): web/workers/ring_drain_slicer.js with the real
// GpuRingBuffer and the real drainRing from web/workers/wgpu_pass_stream_ops.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { install, resolveSliceMs, needsRingOrder, RingDrainSlicer } = require('../web/workers/ring_drain_slicer.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const { installWgpuPassStreamOps } = require('../web/workers/wgpu_pass_stream_ops.js');

const streamOps = {};
installWgpuPassStreamOps(streamOps, { MAX_ZERO_ALLOC_RING_DRAIN_BATCHES: 64 });

const PACKETS = 200;
const OPCODE = 0x7f;

// Each packet costs 1 ms of fake time; packet 3 queues a "mapAsync callback" macrotask.
function fakeProcessor(clock, events) {
  const ring = GpuRingBuffer.create(64 * 1024);
  for (let i = 0; i < PACKETS; i += 1) {
    const payload = new Uint8Array(4);
    new DataView(payload.buffer).setUint32(0, i, true);
    ring.writePacket(OPCODE, 0, payload, false);
  }
  const p = {
    ring,
    device: {},
    ctx: {},
    frameCount: 0,
    drainCalls: 0,
    _zeroAllocDrains: 0,
    _zeroAllocDrainOpts: { reuseResult: true, directView: true },
    _drainRingResultScratch: { frameCount: 0, presents: 0, bytesDrained: 0 },
  };
  p._onZeroAllocDrainSpan = (bytesView, byteOffset, byteLength, span) => {
    p._zeroAllocDrainSpanBytes = byteLength;
    const view = span.dataView;
    let off = span.viewOffset;
    const end = off + byteLength;
    while (off + 8 <= end) {
      const payloadBytes = view.getUint32(off + 4, true);
      const seq = view.getUint32(off + 8, true);
      events.push(seq);
      clock.t += 1;
      if (seq === 3) setImmediate(() => events.push('cb'));
      off += 8 + payloadBytes;
    }
  };
  p.drainRing = function drainRing(opts) {
    p.drainCalls += 1;
    return streamOps.drainRing(p, opts);
  };
  return p;
}

function setup(sliceMs) {
  const clock = { t: 0, now: () => clock.t };
  const events = [];
  const p = fakeProcessor(clock, events);
  const slicer = install(p, sliceMs, { now: clock.now, schedule: (fn) => setImmediate(fn), batchPackets: 8 });
  // Mirrors the worker message handler's drain-ring branch.
  const drain = () => {
    const res = p.drainRing({ reuseResult: true });
    if (p._drainSlicer) p._drainSlicer.afterDrain(res, drain);
  };
  return { clock, events, p, slicer, drain };
}

async function settle(p) {
  for (let i = 0; i < 1000 && (p.ring.availableBytes() > 0 || p._drainSlicer?.pending); i += 1) {
    await new Promise((resolve) =>
      p._drainSlicer?._pendingTimerId !== null ? setTimeout(resolve, 0) : setImmediate(resolve),
    );
  }
  await new Promise((resolve) => setImmediate(resolve));
}

const seqs = (events) => events.filter((e) => typeof e === 'number');
const inOrder = Array.from({ length: PACKETS }, (_, i) => i);

test('without slicing one drain runs every packet before the map callback gets a turn', async () => {
  const { events, p, drain } = setup(0);
  assert.equal(p._drainSlicer, undefined);
  drain();
  await settle(p);
  assert.equal(p.drainCalls, 1);
  assert.deepEqual(seqs(events), inOrder);
  assert.equal(events.indexOf('cb'), PACKETS);
});

test('sliced drain yields so the map callback runs between slices, packet order preserved', async () => {
  const { events, p, slicer, drain } = setup(6);
  assert.ok(slicer instanceof RingDrainSlicer);
  assert.equal(p._zeroAllocDrainOpts.maxPackets, 8);
  drain();
  // The first slice stops at the first 8-packet batch boundary at or past 6 ms.
  assert.deepEqual(events, [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.equal(slicer.pending, true);
  await settle(p);
  assert.deepEqual(seqs(events), inOrder);
  const cb = events.indexOf('cb');
  assert.ok(cb > 3 && cb <= 8, `callback ran after slice 1, got index ${cb}`);
  assert.equal(p.drainCalls, PACKETS / 8);
  assert.equal(slicer.stats.cutDrains, PACKETS / 8 - 1);
  assert.equal(p.ring.availableBytes(), 0);
});

test('a cmdBuffer message first drains the rest of the ring unsliced (ring bytes stay first)', async () => {
  const { events, p, slicer, drain } = setup(6);
  drain();
  assert.equal(slicer.pending, true);
  slicer.settleBefore({ type: 'drain-ring' }, drain);
  assert.equal(seqs(events).length, 8, 'drain-ring messages are not order flushes');
  slicer.settleBefore({ cmdBuffer: new ArrayBuffer(8) }, drain);
  assert.deepEqual(seqs(events), inOrder);
  assert.equal(p.ring.availableBytes(), 0);
  assert.equal(slicer.stats.orderFlushes, 1);
  await settle(p);
  assert.deepEqual(seqs(events), inOrder);
});

test('resolveSliceMs / needsRingOrder', () => {
  assert.equal(resolveSliceMs(undefined), 12);
  assert.equal(resolveSliceMs(null), 12);
  assert.equal(resolveSliceMs(0), 0);
  assert.equal(resolveSliceMs('0'), 0);
  assert.equal(resolveSliceMs(false), 0);
  assert.equal(resolveSliceMs(4), 4);
  assert.equal(resolveSliceMs('8'), 8);
  assert.equal(resolveSliceMs(1e6), 100);
  assert.equal(needsRingOrder({ cmdBuffer: new ArrayBuffer(4) }), true);
  assert.equal(needsRingOrder({ type: 'execute-batch-queue' }), true);
  assert.equal(needsRingOrder({ type: 'drain-ring' }), false);
  assert.equal(needsRingOrder({ resize: true }), false);
});
