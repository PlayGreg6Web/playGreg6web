// Wasm-trap fault record (web/workers/fault_context_table.js, #2419): decodes the runtime's fault context
// table (runtime/guest/fault_context.h layout) through the thread state table that publishes it, and
// turns a trap message into one `[fault-record]` line per module.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const fct = require('../web/workers/fault_context_table.js');

const TS = 1024; // thread state table
const TS_SLOT_BYTES = 128 + 1024;
const FC = 16384; // fault context table
const HOST_RING = 32;
const D3D12_RING = 16;
const FC_SLOT_BYTES = 64 + (HOST_RING + D3D12_RING) * 16;
const RING = 40960; // dispatch ring (4 records of 32 bytes)
const COUNT = 41216;
const NAMES = 41472;
const MEMORY_BYTES = 1 << 17;
const SYNTHETIC = 0x5047000000000000n;

function writeStr(u8, at, s) {
  for (let i = 0; i < s.length; i += 1) u8[at + i] = s.charCodeAt(i);
  u8[at + s.length] = 0;
}

function buildMemory({ running = true } = {}) {
  const buffer = new ArrayBuffer(MEMORY_BYTES);
  const v = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  v.setUint32(TS, 0x54364750, true);
  v.setUint32(TS + 8, 4, true);
  v.setUint32(TS + 12, TS_SLOT_BYTES, true);
  v.setBigUint64(TS + 80, BigInt(FC), true);
  v.setUint32(FC, 0x46364750, true);
  v.setUint32(FC + 8, 4, true);
  v.setUint32(FC + 12, FC_SLOT_BYTES, true);
  v.setUint32(FC + 16, HOST_RING, true);
  v.setUint32(FC + 20, D3D12_RING, true);
  v.setUint32(FC + 24, 32, true);
  v.setBigUint64(FC + 32, 0x100000000n, true); // arena [4 GiB, 16 GiB)
  v.setBigUint64(FC + 40, 0x400000000n, true);
  v.setBigUint64(FC + 48, 0x600000000000n, true);
  v.setBigUint64(FC + 56, 0x700000000000n, true);
  v.setBigUint64(FC + 64, SYNTHETIC, true);
  v.setBigUint64(FC + 72, SYNTHETIC + (16n << 20n), true);
  v.setBigUint64(FC + 80, 0x7e0000000000n, true);
  v.setBigUint64(FC + 88, 0x400000000n, true);
  v.setBigUint64(FC + 96, 0xa00000000n, true);

  // Slot 0: a parked thread (skipped). Slot 1: the running thread.
  v.setUint32(TS + 128, 3, true);
  v.setUint32(TS + 128 + 4, 2, true);
  v.setUint32(FC + 128, 3, true);
  const ts = TS + 128 + TS_SLOT_BYTES;
  const fc = FC + 128 + FC_SLOT_BYTES;
  v.setUint32(ts, 7, true);
  v.setUint32(ts + 4, running ? 1 : 2, true);
  writeStr(u8, ts + 96, 'pg6-streaming');
  v.setUint32(fc, 7, true);
  v.setUint32(fc + 4, 0x1234, true);
  v.setUint32(fc + 8, 4, true);
  v.setBigUint64(fc + 16, BigInt(RING), true);
  v.setBigUint64(fc + 24, BigInt(COUNT), true);
  // Five dispatches into a ring of four: the oldest is overwritten.
  v.setBigUint64(COUNT, 5n, true);
  const rec = (k, target, from, rcx, rdx) => {
    const at = RING + (k % 4) * 32;
    v.setBigUint64(at, target, true);
    v.setBigUint64(at + 8, from, true);
    v.setBigUint64(at + 16, rcx, true);
    v.setBigUint64(at + 24, rdx, true);
  };
  rec(1, 0x140001000n, 0x140000010n, 0x100001000n, 0n);
  rec(2, SYNTHETIC + 0x20n, 0x140001010n, 0x600000010000n, 0x7e0000000040n);
  rec(3, 0x140002000n, 0x140001020n, 0x500000000n, 0x2000n);
  rec(4, 0x140003000n, 0x140002020n, 0xc0ffee0000000n, 0x18000n);
  writeStr(u8, NAMES, 'WaitForSingleObject');
  writeStr(u8, NAMES + 64, 'ID3D12CommandQueue::ExecuteCommandLists');
  v.setBigUint64(fc + 32, 3n, true);
  v.setBigUint64(fc + 40, 1n, true);
  const host = fc + 64;
  const call = (at, target, name) => {
    v.setBigUint64(at, target, true);
    v.setBigUint64(at + 8, BigInt(name), true);
  };
  call(host, SYNTHETIC + 0x30n, NAMES);
  call(host + 16, SYNTHETIC + 0x40n, NAMES + 64);
  call(host + 32, SYNTHETIC + 0x50n, 0);
  call(host + HOST_RING * 16, SYNTHETIC + 0x40n, NAMES + 64);
  return buffer;
}

test('addressClass separates the browser ranges', () => {
  const buffer = buildMemory();
  const hdr = { syntheticBase: SYNTHETIC, syntheticLimit: SYNTHETIC + (16n << 20n), fakeGpuVaBase: 0x7e0000000000n,
    phantomBase: 0x600000000000n, phantomLimit: 0x700000000000n, windowBase: 0x400000000n, windowLimit: 0xa00000000n,
    arenaBase: 0x100000000n, arenaEnd: 0x400000000n };
  const mem = 0x300000000; // 12 GiB of linear memory
  assert.equal(fct.addressClass(0, hdr, mem), 'null_page');
  assert.equal(fct.addressClass(0xfff8n, hdr, mem), 'null_page');
  assert.equal(fct.addressClass(SYNTHETIC + 16n, hdr, mem), 'host_thunk');
  assert.equal(fct.addressClass(0x7e0000001000n, hdr, mem), 'fake_gpu_va');
  assert.equal(fct.addressClass(0x600000020000n, hdr, mem), 'gpu_mirror');
  assert.equal(fct.addressClass(0x500000000n, hdr, mem), 'translated_window');
  assert.equal(fct.addressClass(0x380000000n, hdr, mem), 'beyond_linear_memory');
  assert.equal(fct.addressClass(0x100010000n, hdr, mem), 'guest_arena');
  assert.equal(fct.addressClass(0x20000n, hdr, mem), 'runtime_heap');
  assert.ok(buffer.byteLength > 0);
});

test('decode reports the running thread with its dispatches and calls', () => {
  const rec = fct.decode(buildMemory(), TS, 'RuntimeError: memory access out of bounds');
  assert.equal(rec.kind, 'wasm_trap');
  assert.equal(rec.candidate_threads, 1);
  assert.equal(rec.thread, 0x1234);
  const t = rec.threads[0];
  assert.equal(t.slot, 1);
  assert.equal(t.name, 'pg6-streaming');
  assert.equal(t.state, 'running');
  assert.equal(t.host_calls, 3);
  assert.deepEqual(t.recent_host_calls, [
    'WaitForSingleObject',
    'ID3D12CommandQueue::ExecuteCommandLists',
    '0x5047000000000050',
  ]);
  assert.deepEqual(t.recent_d3d12_calls, ['ID3D12CommandQueue::ExecuteCommandLists']);
  assert.equal(t.recent_dispatches.length, 4);
  assert.deepEqual(t.recent_dispatches.map((d) => d.function), [
    'sub_140001000',
    'host_thunk',
    'sub_140002000',
    'sub_140003000',
  ]);
  const last = t.recent_dispatches[3];
  assert.equal(last.from, '0x140002020');
  assert.equal(last.rcx_class, 'beyond_linear_memory');
  assert.equal(last.rdx_class, 'runtime_heap');
  assert.equal(t.recent_dispatches[1].rcx_class, 'gpu_mirror');
  assert.equal(t.recent_dispatches[1].rdx_class, 'fake_gpu_va');
  assert.equal(t.recent_dispatches[2].rdx_class, 'null_page');
});

test('decode skips parked threads and rejects bad tables', () => {
  const rec = fct.decode(buildMemory({ running: false }), TS, 'unreachable');
  assert.equal(rec.candidate_threads, 0);
  assert.equal(rec.thread, null);
  assert.equal(fct.decode(buildMemory(), TS + 8, 'x'), null);
  assert.equal(fct.decode(null, TS, 'x'), null);
  const noFc = buildMemory();
  new DataView(noFc).setBigUint64(TS + 80, 0n, true);
  assert.equal(fct.decode(noFc, TS, 'x'), null);
});

test('wasmTrapFaultRecordLine emits once per module and only for trap text', () => {
  const mod = { HEAPU8: new Uint8Array(buildMemory()), _playgta6_thread_state_table: () => BigInt(TS) };
  assert.equal(fct.wasmTrapFaultRecordLine(mod, 'pipeline compiled'), null);
  assert.equal(fct.wasmTrapFaultRecordLine(mod, '[trap] indirect call to unknown target 0x0'), null);
  const line = fct.wasmTrapFaultRecordLine(mod, 'worker sent an error! RuntimeError: memory access out of bounds');
  assert.match(line, /^\[fault-record\] \{"kind":"wasm_trap"/);
  const parsed = JSON.parse(line.slice('[fault-record] '.length));
  assert.equal(parsed.threads[0].name, 'pg6-streaming');
  assert.equal(fct.wasmTrapFaultRecordLine(mod, 'RuntimeError: unreachable'), null);
  const other = { HEAPU8: new Uint8Array(buildMemory()) };
  assert.ok(fct.wasmTrapFaultRecordLine(other, 'RuntimeError: unreachable', TS));
  assert.equal(fct.wasmTrapFaultRecordLine({}, 'RuntimeError: unreachable'), null);
});

test('reportWasmTrap reports a captured line once', () => {
  const mod = { HEAPU8: new Uint8Array(buildMemory()), _playgta6_thread_state_table: () => TS };
  const reported = [];
  assert.equal(fct.reportWasmTrap(mod, 'RuntimeError: memory access out of bounds', () => true, (l) => reported.push(l)) !== null, true);
  assert.equal(reported.length, 1);
  assert.match(reported[0], /^\[wasm\] \[fault-record\] /);
  assert.equal(fct.reportWasmTrap(mod, 'RuntimeError: unreachable', () => true, (l) => reported.push(l)), null);
  const other = { HEAPU8: new Uint8Array(buildMemory()), _playgta6_thread_state_table: () => TS };
  assert.equal(fct.reportWasmTrap(other, 'RuntimeError: unreachable', () => null, (l) => reported.push(l)), null);
  assert.equal(reported.length, 1);
});
