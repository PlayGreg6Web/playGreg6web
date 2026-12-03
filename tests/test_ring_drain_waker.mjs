// Direct ring wake-up for the WebGPU worker (#2419): web/workers/ring_drain_waker.js with the
// real SAB-backed GpuRingBuffer. The worker must drain on producer writes without a relayed
// `drain-ring` message (the coordinator that relays it can be blocked for the whole producer wait).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { RingDrainWaker, armFor } = require('../web/workers/ring_drain_waker.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function setup(watchdogMs = 5000) {
  const ring = GpuRingBuffer.create(64 * 1024);
  const processor = { ring, _destroyed: false, _drainSlicer: null, drains: 0 };
  const drain = () => {
    processor.drains += 1;
    ring.drainTo(() => {});
  };
  const waker = armFor(processor, drain, { watchdogMs });
  return { ring, processor, waker, drain };
}

test('a producer write wakes the worker and drains without any drain-ring message', async () => {
  const { ring, processor, waker } = setup();
  assert.ok(waker instanceof RingDrainWaker);
  assert.equal(processor._ringDrainWaker, waker);
  ring.writePacket(0x7f, 0, new Uint8Array(16), true);
  await sleep(20);
  assert.equal(processor.drains, 1);
  assert.equal(ring.availableBytes(), 0);
  ring.writePacket(0x7f, 0, new Uint8Array(16), true);
  await sleep(20);
  assert.equal(processor.drains, 2);
  assert.equal(waker.stats.watchdogDrains, 0);
  waker.stop();
});

test('re-arming from the drain-ring path keeps a single wait', async () => {
  const { ring, processor, drain } = setup();
  for (let i = 0; i < 5; i += 1) armFor(processor, drain);
  ring.writePacket(0x7f, 0, new Uint8Array(16), true);
  await sleep(20);
  assert.equal(processor.drains, 1);
  processor._ringDrainWaker.stop();
});

test('watchdog drains bytes left on the ring when no write notifies', async () => {
  const { ring, processor, waker } = setup(10);
  ring.writePacket(0x7f, 0, new Uint8Array(16), false); // no notify
  await sleep(80);
  assert.ok(processor.drains >= 1);
  assert.ok(waker.stats.watchdogDrains >= 1);
  assert.equal(ring.availableBytes(), 0);
  waker.stop();
});

test('a pending sliced-drain continuation keeps the bytes; destroy stops the waker', async () => {
  const { ring, processor, waker } = setup(10);
  processor._drainSlicer = { pending: true };
  ring.writePacket(0x7f, 0, new Uint8Array(16), true);
  await sleep(50);
  assert.equal(processor.drains, 0);
  assert.ok(waker.stats.wakes >= 1);
  processor._drainSlicer.pending = false;
  await sleep(50);
  assert.equal(processor.drains, 1);
  processor._destroyed = true;
  ring.writePacket(0x7f, 0, new Uint8Array(16), true);
  await sleep(50);
  assert.equal(processor.drains, 1);
});

test('no SharedArrayBuffer header: nothing is armed', () => {
  const processor = { ring: { headerI32: new Int32Array(8), availableBytes: () => 0 } };
  const waker = armFor(processor, () => {});
  assert.equal(waker.arm(), false);
  waker.stop();
});
