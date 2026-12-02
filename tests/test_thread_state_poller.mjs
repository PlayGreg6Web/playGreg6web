// Page-side stall poller (web/telemetry/thread_state_poller.js, #2419): decodes the runtime's thread
// state table (runtime/os/thread_state_table.h layout) from shared memory, the GPU ring header and the
// read-back counters, and logs snapshots plus one stack line per long futex wait.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  THREAD_STATE_MAGIC,
  createThreadStatePoller,
  decodeGpuRing,
  decodeThreadStateTable,
  startThreadStatePoller,
} from '../web/telemetry/thread_state_poller.js';

const BASE = 256;
const SLOT_COUNT = 4;
const STACK_BYTES = 1024;
const SLOT_BYTES = 128 + STACK_BYTES;

function writeStr(u8, at, s) {
  for (let i = 0; i < s.length; i += 1) u8[at + i] = s.charCodeAt(i);
  u8[at + s.length] = 0;
}

function makeMemory(now) {
  const buffer = new SharedArrayBuffer(BASE + 128 + SLOT_COUNT * SLOT_BYTES + 64);
  const dv = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  dv.setUint32(BASE, THREAD_STATE_MAGIC, true);
  dv.setUint32(BASE + 4, 1, true);
  dv.setUint32(BASE + 8, SLOT_COUNT, true);
  dv.setUint32(BASE + 12, SLOT_BYTES, true);
  dv.setUint32(BASE + 16, STACK_BYTES, true);
  dv.setUint32(BASE + 20, 3, true); // high water: slots 0..2
  dv.setFloat64(BASE + 32, now - 500, true); // coordinator heartbeat
  const doneAddr = buffer.byteLength - 64;
  dv.setBigUint64(BASE + 56, 2042n, true);
  dv.setBigUint64(BASE + 64, BigInt(doneAddr), true);
  dv.setUint32(doneAddr, 2014, true);
  const slot = (i) => BASE + 128 + i * SLOT_BYTES;
  // 0: coordinator (main runtime thread), blocked in a futex for 40 s with a captured stack.
  dv.setUint32(slot(0), 1, true);
  dv.setUint32(slot(0) + 4, 1, true);
  dv.setUint32(slot(0) + 12, 1 | 2, true);
  dv.setBigUint64(slot(0) + 48, 0x12340n, true);
  dv.setFloat64(slot(0) + 56, now - 40000, true);
  dv.setFloat64(slot(0) + 40, now - 40000, true);
  writeStr(u8, slot(0) + 128, 'Error\n    at playgta6_runtime_diagnostics_json (wasm)\n    at "readRuntimeDiagnostics"');
  // 1: guest thread parked on an event.
  dv.setUint32(slot(1), 2, true);
  dv.setUint32(slot(1) + 4, 2, true);
  dv.setUint32(slot(1) + 8, 72, true);
  dv.setBigUint64(slot(1) + 16, 0x40n, true);
  dv.setBigUint64(slot(1) + 24, 0x142215a60n, true);
  dv.setFloat64(slot(1) + 32, now - 31000, true);
  writeStr(u8, slot(1) + 80, 'event');
  writeStr(u8, slot(1) + 96, 'Main');
  // 2: a free row (tid 0) is skipped.
  return { buffer, dv };
}

function makeRing() {
  const sab = new SharedArrayBuffer(64 + 1024);
  const u32 = new Uint32Array(sab, 0, 16);
  u32[2] = 1024;
  u32[4] = 5000;
  u32[5] = 4100;
  return sab;
}

test('decodes the table, the ring and the read-back counters', () => {
  const now = 1_000_000;
  const { buffer } = makeMemory(now);
  const snap = decodeThreadStateTable(buffer, BigInt(BASE), now);
  assert.equal(snap.coordinator.heartbeatMs, 500);
  assert.deepEqual(snap.readback, { issued: 2042, done: 2014, pending: 28 });
  assert.equal(snap.threads.length, 2);
  const [coord, guest] = snap.threads;
  assert.equal(coord.main, true);
  assert.equal(coord.futex, 0x12340);
  assert.equal(coord.futexMs, 40000);
  assert.equal(coord.stack, "Error | at playgta6_runtime_diagnostics_json (wasm) | at 'readRuntimeDiagnostics'");
  assert.equal(guest.state, 'wait');
  assert.equal(guest.kind, 'event');
  assert.equal(guest.guestTid, 72);
  assert.equal(guest.caller, 0x142215a60);
  assert.equal(guest.stateMs, 31000);
  assert.deepEqual(decodeGpuRing(makeRing()), { cap: 1024, w: 5000, r: 4100, used: 900, shutdown: false });
  assert.equal(decodeThreadStateTable(buffer, BASE + 8, now), null, 'no magic, no table');
  assert.equal(decodeThreadStateTable(buffer, 0, now), null);
});

test('logs every 10 s, every poll while the coordinator is stale, and each long-wait stack once', () => {
  let now = 1_000_000;
  const { buffer, dv } = makeMemory(now);
  const lines = [];
  const poller = createThreadStatePoller({ buffer, ptr: BASE, gpuRingSab: makeRing(), log: (l) => lines.push(l), now: () => now });
  poller.poll();
  assert.equal(lines.filter((l) => l.startsWith('[state-poll] ')).length, 1);
  const first = JSON.parse(lines[0].slice('[state-poll] '.length));
  assert.equal(first.stalled, false);
  assert.equal(first.ring.used, 900);
  assert.equal(first.rows.length, 2);
  assert.deepEqual(first.rows[1], [1, 72, 'Main', 'wait:event', '0x40', '0x142215a60', 31000, 0, null, null]);
  assert.equal(lines.filter((l) => l.startsWith('[state-poll-stack] ')).length, 1, '40 s futex wait logs its stack');

  now += 2000; // heartbeat now 2.5 s old: not stale, not 10 s since the last line
  poller.poll();
  assert.equal(lines.filter((l) => l.startsWith('[state-poll] ')).length, 1);

  now += 2000; // 4.5 s: stale
  poller.poll();
  now += 2000;
  poller.poll();
  const polls = lines.filter((l) => l.startsWith('[state-poll] ')).map((l) => JSON.parse(l.slice(13)));
  assert.equal(polls.length, 3);
  assert.equal(polls[2].stalled, true);
  assert.equal(lines.filter((l) => l.startsWith('[state-poll-stack] ')).length, 1, 'same wait, no repeat');

  dv.setFloat64(BASE + 128 + 56, now - 15000, true); // a new wait episode on the coordinator row
  poller.poll();
  assert.equal(lines.filter((l) => l.startsWith('[state-poll-stack] ')).length, 2);
  const state = poller.getState();
  assert.equal(state.snapshots.length, 5);
  assert.equal(state.stacks.length, 1);
});

test('startThreadStatePoller starts once and exposes the snapshots', () => {
  const now = Date.now();
  const { buffer } = makeMemory(now);
  const g = {};
  const msg = { type: 'thread-state-table', buffer, ptr: BASE, gpuRingSab: null, log: () => {} };
  const p1 = startThreadStatePoller(msg, g);
  p1.stop();
  assert.ok(p1);
  assert.equal(startThreadStatePoller(msg, g), p1);
  assert.equal(startThreadStatePoller({ type: 'other' }, g), null);
  p1.update({ gpuRingSab: makeRing() });
  const line = p1.poll();
  assert.equal(line.ring.cap, 1024);
  assert.ok(Array.isArray(g.__playgta6ThreadStatePoll.snapshots));
});
