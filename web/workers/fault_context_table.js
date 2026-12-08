'use strict';

// Wasm-trap fault record from the runtime's per-thread fault context table (runtime/guest/fault_context.h,
// #2419). A wasm trap ("memory access out of bounds", "unreachable", ...) kills a runtime thread without
// running any runtime code, so the runtime cannot log what the thread was doing. The table lives in shared
// linear memory and survives the trap: this reads it (and the thread state table that publishes its address
// at header offset 80, runtime/os/thread_state_table.h) and builds one sanitized `[fault-record]` line:
// per running thread its name and ids, the last dispatched guest functions (sub_<va>) with the address
// range class of their first two arguments, and the last host (import / HLE) and D3D12 calls by name.
// Only names, addresses and counts: no guest memory contents.
//
// Dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/fault_context_table.js')` -> `globalThis.PlayGta6FaultContextTable`) and
// Node.js CommonJS.

(function initPlayGta6FaultContextTable(root) {
  const FC_MAGIC = 0x46364750; // 'PG6F'
  const TS_MAGIC = 0x54364750; // 'PG6T'
  const HEADER_BYTES = 128;
  const SLOT_HEAD_BYTES = 64;
  const TS_STATE_NAMES = ['free', 'running', 'wait', 'gpu_wait', 'gpu_submit', 'host_io'];
  const NULL_PAGE_LIMIT = 0x10000n;
  const FAKE_GPU_VA_SPAN = 1n << 40n;
  const MAX_THREADS = 8;
  const MAX_DISPATCHES = 8;
  const MAX_CALLS = 16;
  const MAX_NAME_CHARS = 96;
  // Wasm RuntimeError messages only: the runtime's own `[trap]` lines (in-process faults) carry their own
  // `[fault-record]`.
  const TRAP_TEXT_RE =
    /\b(?:RuntimeError|memory access out of bounds|null function or function signature mismatch|table index is out of bounds)\b/;
  const reported = typeof WeakSet === 'function' ? new WeakSet() : null;

  const hex = (v) => '0x' + BigInt.asUintN(64, BigInt(v)).toString(16);

  function readCString(u8, addr, cap) {
    if (addr <= 0 || addr >= u8.length) return null;
    let s = '';
    for (let i = 0; i < cap && addr + i < u8.length; i += 1) {
      const c = u8[addr + i];
      if (c === 0) return s;
      s += c >= 0x20 && c < 0x7f ? String.fromCharCode(c) : '?';
    }
    return s;
  }

  function readHeader(view, ptr) {
    if (ptr <= 0 || ptr + HEADER_BYTES > view.byteLength || view.getUint32(ptr, true) !== FC_MAGIC) return null;
    return {
      slotCount: view.getUint32(ptr + 8, true),
      slotBytes: view.getUint32(ptr + 12, true),
      hostRing: view.getUint32(ptr + 16, true),
      d3d12Ring: view.getUint32(ptr + 20, true),
      recordBytes: view.getUint32(ptr + 24, true),
      arenaBase: view.getBigUint64(ptr + 32, true),
      arenaEnd: view.getBigUint64(ptr + 40, true),
      phantomBase: view.getBigUint64(ptr + 48, true),
      phantomLimit: view.getBigUint64(ptr + 56, true),
      syntheticBase: view.getBigUint64(ptr + 64, true),
      syntheticLimit: view.getBigUint64(ptr + 72, true),
      fakeGpuVaBase: view.getBigUint64(ptr + 80, true),
      windowBase: view.getBigUint64(ptr + 88, true),
      windowLimit: view.getBigUint64(ptr + 96, true),
    };
  }

  // Range class of a guest address in the browser build (guest VA == linear memory address). Names match
  // runtime/guest/fault_context.h where they overlap; `beyond_linear_memory` is what an access traps on.
  function addressClass(va, hdr, memoryBytes) {
    const v = BigInt.asUintN(64, BigInt(va));
    if (v < NULL_PAGE_LIMIT) return 'null_page';
    if (hdr) {
      if (v >= hdr.syntheticBase && v < hdr.syntheticLimit) return 'host_thunk';
      if (v >= hdr.fakeGpuVaBase && v < hdr.fakeGpuVaBase + FAKE_GPU_VA_SPAN) return 'fake_gpu_va';
      if (v >= hdr.phantomBase && v < hdr.phantomLimit) return 'gpu_mirror';
      if (v >= hdr.windowBase && v < hdr.windowLimit) return 'translated_window';
    }
    if (v >= BigInt(memoryBytes)) return 'beyond_linear_memory';
    if (hdr && v >= hdr.arenaBase && v < hdr.arenaEnd) return 'guest_arena';
    return 'runtime_heap';
  }

  function readCalls(view, u8, base, ring, count) {
    const out = [];
    const n = Math.min(Number(count), ring, MAX_CALLS);
    for (let k = Number(count) - n; k < Number(count); k += 1) {
      const at = base + (k % ring) * 16;
      const target = view.getBigUint64(at, true);
      const name = readCString(u8, Number(view.getBigUint64(at + 8, true)), MAX_NAME_CHARS);
      out.push(name || hex(target));
    }
    return out;
  }

  function readDispatches(view, hdr, memoryBytes, ringPtr, ringLen, countPtr) {
    if (ringPtr <= 0 || ringLen <= 0 || countPtr <= 0 || countPtr + 8 > view.byteLength) return [];
    const count = Number(view.getBigUint64(countPtr, true));
    const n = Math.min(count, ringLen, MAX_DISPATCHES);
    const out = [];
    for (let k = count - n; k < count; k += 1) {
      const at = ringPtr + (k % ringLen) * hdr.recordBytes;
      if (at + 32 > view.byteLength) break;
      const target = view.getBigUint64(at, true);
      const rcx = view.getBigUint64(at + 16, true);
      const rdx = view.getBigUint64(at + 24, true);
      const synthetic = target >= hdr.syntheticBase && target < hdr.syntheticLimit;
      out.push({
        target: hex(target),
        function: synthetic ? 'host_thunk' : `sub_${target.toString(16)}`,
        from: hex(view.getBigUint64(at + 8, true)),
        rcx: hex(rcx),
        rcx_class: addressClass(rcx, hdr, memoryBytes),
        rdx: hex(rdx),
        rdx_class: addressClass(rdx, hdr, memoryBytes),
      });
    }
    return out;
  }

  // The fault record of a wasm trap from the two tables in `buffer` (thread state table at `tsPtr`), or null.
  function decode(buffer, tsPtr, message) {
    if (!buffer || !(tsPtr > 0) || tsPtr + HEADER_BYTES > buffer.byteLength) return null;
    const view = new DataView(buffer);
    const u8 = new Uint8Array(buffer);
    if (view.getUint32(tsPtr, true) !== TS_MAGIC) return null;
    const tsSlotCount = view.getUint32(tsPtr + 8, true);
    const tsSlotBytes = view.getUint32(tsPtr + 12, true);
    const fcPtr = Number(view.getBigUint64(tsPtr + 80, true));
    const hdr = readHeader(view, fcPtr);
    if (!hdr) return null;
    const threads = [];
    const slots = Math.min(hdr.slotCount, tsSlotCount);
    for (let i = 0; i < slots && threads.length < MAX_THREADS; i += 1) {
      const ts = tsPtr + HEADER_BYTES + i * tsSlotBytes;
      const fc = fcPtr + HEADER_BYTES + i * hdr.slotBytes;
      if (fc + hdr.slotBytes > buffer.byteLength || ts + 128 > buffer.byteLength) break;
      const tid = view.getUint32(ts, true);
      const state = view.getUint32(ts + 4, true);
      // A trapped thread never left its last state: guest code runs in `running`.
      if (tid === 0 || view.getUint32(fc, true) !== tid || state !== 1) continue;
      const hostCalls = view.getBigUint64(fc + 32, true);
      const d3d12Calls = view.getBigUint64(fc + 40, true);
      const hostBase = fc + SLOT_HEAD_BYTES;
      threads.push({
        slot: i,
        tid,
        guest_tid: view.getUint32(fc + 4, true),
        name: readCString(u8, ts + 96, 32) || null,
        state: TS_STATE_NAMES[state] || String(state),
        host_calls: Number(hostCalls),
        recent_dispatches: readDispatches(
          view,
          hdr,
          buffer.byteLength,
          Number(view.getBigUint64(fc + 16, true)),
          view.getUint32(fc + 8, true),
          Number(view.getBigUint64(fc + 24, true)),
        ),
        recent_host_calls: readCalls(view, u8, hostBase, hdr.hostRing, hostCalls),
        recent_d3d12_calls: readCalls(view, u8, hostBase + hdr.hostRing * 16, hdr.d3d12Ring, d3d12Calls),
      });
    }
    const record = {
      kind: 'wasm_trap',
      message: typeof message === 'string' ? message.slice(0, 200) : null,
      thread: threads.length === 1 ? threads[0].guest_tid : null,
      candidate_threads: threads.length,
      threads,
    };
    return record;
  }

  function memoryBufferOf(mod) {
    if (!mod) return null;
    if (mod.wasmMemory && mod.wasmMemory.buffer) return mod.wasmMemory.buffer;
    return mod.HEAPU8 ? mod.HEAPU8.buffer : null;
  }

  // A `[fault-record] {...}` line for a wasm trap message seen on `mod` (once per module), or null when
  // the text is not a trap or the tables are not readable. `tsPtr` (optional) skips calling the export.
  function wasmTrapFaultRecordLine(mod, text, tsPtr) {
    if (!mod || typeof text !== 'string' || !TRAP_TEXT_RE.test(text) || text.includes('[fault-record]')) return null;
    if (reported && reported.has(mod)) return null;
    let ptr = tsPtr;
    try {
      if (!(ptr > 0) && typeof mod._playgta6_thread_state_table === 'function') {
        const raw = mod._playgta6_thread_state_table();
        ptr = typeof raw === 'bigint' ? Number(raw) : raw;
      }
      const record = decode(memoryBufferOf(mod), ptr, text);
      if (!record) return null;
      if (reported) reported.add(mod);
      return `[fault-record] ${JSON.stringify(record)}`;
    } catch {
      return null;
    }
  }

  // wasmTrapFaultRecordLine, handed to `capture` (the loader's fault-record capture) and, when captured,
  // to `report` as a `[wasm]` progress line. Returns the line or null.
  function reportWasmTrap(mod, text, capture, report) {
    const line = wasmTrapFaultRecordLine(mod, text);
    if (!line || !capture(line)) return null;
    try {
      report(`[wasm] ${line}`);
    } catch {
      // Ignore progress report failures.
    }
    return line;
  }

  const api = { FC_MAGIC, TRAP_TEXT_RE, addressClass, decode, wasmTrapFaultRecordLine, reportWasmTrap };
  if (root) root.PlayGta6FaultContextTable = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
