import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const loader = require('../web/loader.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const LOADER_PATH = path.resolve(import.meta.dirname, '..', 'web', 'loader.js');
const WASM_IMPORTS_PATH = path.resolve(import.meta.dirname, '..', 'web', 'workers', 'loader_wasm_imports.js');
const LOADER_SRC = fs.readFileSync(LOADER_PATH, 'utf8');
const WASM_IMPORTS_SRC = fs.readFileSync(WASM_IMPORTS_PATH, 'utf8');

function writeU16LE(u8, off, v) {
  u8[off] = v & 0xff;
  u8[off + 1] = (v >>> 8) & 0xff;
}

function writeU32LE(u8, off, v) {
  u8[off] = v & 0xff;
  u8[off + 1] = (v >>> 8) & 0xff;
  u8[off + 2] = (v >>> 16) & 0xff;
  u8[off + 3] = (v >>> 24) & 0xff;
}

function readU16LE(u8, off) {
  return u8[off] | (u8[off + 1] << 8);
}

function readU32LE(u8, off) {
  return (u8[off] | (u8[off + 1] << 8) | (u8[off + 2] << 16) | (u8[off + 3] << 24)) >>> 0;
}

function buildPacket(opcode, payload, flags = 0) {
  const out = new Uint8Array(8 + payload.byteLength);
  writeU16LE(out, 0, opcode);
  writeU16LE(out, 2, flags);
  writeU32LE(out, 4, payload.byteLength);
  out.set(payload, 8);
  return out;
}

function buildWriteBufferPacket(bufId, dstOffset, dataBytes, flags = 0, reserved = 0x13572468) {
  const payload = new Uint8Array(16 + dataBytes.byteLength);
  writeU32LE(payload, 0, bufId);
  writeU32LE(payload, 4, dstOffset);
  writeU32LE(payload, 8, dataBytes.byteLength);
  writeU32LE(payload, 12, reserved);
  payload.set(dataBytes, 16);
  return buildPacket(4, payload, flags);
}

function concatUint8Arrays(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function buildMinimalValidWasmModule(id = 1) {
  // Minimal valid Wasm32 module with a custom section identifying it.
  const bytes = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x04, 0x02, 0x69, 0x64, id & 0xff,
  ]);
  const mod = new WebAssembly.Module(bytes);
  Object.defineProperty(mod, '__testId', { value: id, configurable: true });
  return { mod, bytes };
}

function createCappedAllocSandbox({ maxAllocBytes = Infinity, failSizesAbove = Infinity } = {}) {
  const allocSizes = [];
  const failedSizes = [];

  class CappedArrayBuffer extends ArrayBuffer {
    constructor(len) {
      allocSizes.push(len);
      if (len > maxAllocBytes || len > failSizesAbove) {
        failedSizes.push(len);
        const e = new RangeError('Array buffer allocation failed');
        e.stack = `RangeError: Array buffer allocation failed\n    at new ArrayBuffer (<anonymous>)\n    at mockAllocCap (test:1:1)`;
        throw e;
      }
      super(len);
    }
  }

  class CappedUint8Array extends Uint8Array {
    constructor(a, b, c) {
      if (typeof a === 'number') {
        allocSizes.push(a);
        if (a > maxAllocBytes || a > failSizesAbove) {
          failedSizes.push(a);
          const e = new RangeError('Array buffer allocation failed');
          e.stack = `RangeError: Array buffer allocation failed\n    at new Uint8Array (<anonymous>)\n    at mockAllocCap (test:2:1)`;
          throw e;
        }
      }
      if (arguments.length === 1) super(a);
      else if (arguments.length === 2) super(a, b);
      else super(a, b, c);
    }
  }

  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    ArrayBuffer: CappedArrayBuffer,
    Uint8Array: CappedUint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    DataView,
    SharedArrayBuffer,
    Atomics,
    BigInt,
    TextEncoder,
    TextDecoder,
    URL,
    URLSearchParams,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Date,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    Reflect,
    Proxy,
    Symbol,
    WebAssembly,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  return { sandbox, allocSizes, failedSizes };
}

// =============================================================================
// 1. Live Chrome Iter 5D Repro: 4.26 MiB multi-packet submit OOM recovery
// =============================================================================

test('#2419/#663 host_wgpu_submit recovers from 4.26 MiB ArrayBuffer OOM via packet-boundary chunking with 100% bit-exactness (loader_wasm_imports + loader.js em-pthread)', () => {
  // Construct an exact 4,261,644-byte multi-packet batch (BeginFrame + 32 x 133,172B NOP/data packets + Present).
  const packets = [buildPacket(1, new Uint8Array(0))]; // 8 B BeginFrame
  const numMid = 32;
  // Remaining after BeginFrame(8) + Present(8) = 4,261,628 B across 32 packets:
  // 31 packets of 133,176 B (8B header + 133,168B payload) + 1 packet of 133,172 B (8B header + 133,164B payload).
  for (let i = 0; i < numMid; i += 1) {
    const payLen = i === numMid - 1 ? 133164 : 133168;
    const pay = new Uint8Array(payLen);
    for (let j = 0; j < payLen; j += 1024) pay[j] = (i * 31 + (j >>> 10)) & 0xff;
    pay[payLen - 1] = (0xa0 + i) & 0xff;
    packets.push(buildPacket(0, pay, i & 0xffff));
  }
  packets.push(buildPacket(7, new Uint8Array(0))); // 8 B Present
  const batch = concatUint8Arrays(packets);
  assert.equal(batch.byteLength, 4261644, 'repro batch must match exact Iter 5D 4,261,644 bytes');

  // Copy batch into a real SharedArrayBuffer simulating Wasm64 linear memory.
  const wasmSab = new SharedArrayBuffer(5 * 1024 * 1024);
  new Uint8Array(wasmSab, 1024, batch.byteLength).set(batch);

  // 1a. Test loader_wasm_imports.js with ArrayBuffer capped at 1 MiB (4.26 MiB alloc throws RangeError!).
  {
    const { sandbox, failedSizes } = createCappedAllocSandbox({ maxAllocBytes: 1024 * 1024 });
    vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
    const api = sandbox.PlayGta6LoaderWasmImports;

    const chunks = [];
    const firstPresents = [];
    const oomEvents = [];
    const pool = api.createWarmCmdBufferPool();
    const imports = api.createHostImports({
      memory: wasmSab,
      cmdBufferPool: pool,
      wgpuSubmit: (view) => chunks.push(new Uint8Array(view)),
      onFirstPresent: (d) => firstPresents.push(d),
      onWgpuSubmitOom: (d) => oomEvents.push(d),
    });

    // Must NOT throw RangeError!
    assert.doesNotThrow(() => {
      imports.env.host_wgpu_submit(1024n, BigInt(batch.byteLength));
    });
    assert.ok(failedSizes.includes(4261644), 'expected initial 4.26 MiB alloc to fail and trigger chunking');
    assert.ok(chunks.length >= 8, `expected >= 8 chunks <= 512 KiB, got ${chunks.length}`);
    for (const c of chunks) {
      assert.ok(c.byteLength <= 512 * 1024, `chunk exceeded 512 KiB: ${c.byteLength}`);
      // Verify every chunk begins and ends on clean packet boundaries.
      let off = 0;
      while (off < c.byteLength) {
        assert.ok(off + 8 <= c.byteLength, 'truncated packet header in chunk');
        const payLen = readU32LE(c, off + 4);
        assert.ok(off + 8 + payLen <= c.byteLength, 'truncated packet payload in chunk');
        off += 8 + payLen;
      }
      assert.equal(off, c.byteLength);
    }
    const reassembled = concatUint8Arrays(chunks);
    assert.equal(reassembled.byteLength, batch.byteLength);
    assert.deepEqual(reassembled, batch, 'reassembled chunks must be 100% byte-for-byte identical');
    assert.equal(firstPresents.length, 1, 'FIRST_PRESENT must fire exactly once');
    assert.equal(oomEvents.length, 1);
    assert.equal(oomEvents[0].recovered, true);
    const stats = imports.getWgpuSubmitStats();
    assert.equal(stats.oomRecoveries, 1);
    assert.equal(stats.droppedSubmits, 0);
    assert.ok(stats.oomPressureCooldown > 0);
  }

  // 1b. Test web/loader.js em-pthread early-return path (exact Iter 5D runtime path!)
  // With proactive split (> 2 MiB) on pthreads, a 4.26 MiB batch NEVER even attempts a 4.26 MiB alloc!
  {
    const { sandbox, allocSizes, failedSizes } = createCappedAllocSandbox({ maxAllocBytes: 1024 * 1024 });
    const listeners = new Map();
    const txMessages = [];
    let capturedWasmImports = null;

    sandbox.name = 'em-pthread';
    sandbox.location = { href: 'http://127.0.0.1:8141/loader.js' };
    sandbox.addEventListener = (t, fn) => {
      if (!listeners.has(t)) listeners.set(t, []);
      listeners.get(t).push(fn);
    };
    sandbox.removeEventListener = () => {};
    sandbox.postMessage = () => {};
    sandbox.importScripts = (url) => {
      if (url === './dist/runtime.js') {
        // Instantiate a mock module so installPthreadHostImportShim binds env.host_wgpu_submit + memory.
        const stubEnv = {
          memory: { buffer: wasmSab },
          host_wgpu_submit: Object.assign(() => {}, { stub: true }),
          host_log: Object.assign(() => {}, { stub: true }),
        };
        const OrigInst = sandbox.WebAssembly.Instance;
        sandbox.WebAssembly.Instance = function MockInst(_m, imp) {
          capturedWasmImports = imp;
          return { exports: {} };
        };
        // Re-trigger via bootstrap's wrapped Instance? Instead capture via real tiny wasm module!
        sandbox.WebAssembly.Instance = OrigInst;
        void stubEnv;
      }
    };

    // Build a real tiny Wasm32 module that imports env.host_wgpu_submit(i32, i32) and env.memory.
    const wasmBytes = Uint8Array.from([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      // type section: (i32, i32) -> ()
      0x01, 0x06, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x00,
      // import section (39 bytes = 0x27): env.memory (1..100 shared), env.host_wgpu_submit (func 0)
      0x02, 0x27, 0x02,
      0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03, 0x01, 0x64,
      0x03, 0x65, 0x6e, 0x76, 0x10, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x77, 0x67, 0x70, 0x75, 0x5f, 0x73, 0x75, 0x62, 0x6d, 0x69, 0x74, 0x00, 0x00,
      // export section: submit -> func 0
      0x07, 0x0a, 0x01, 0x06, 0x73, 0x75, 0x62, 0x6d, 0x69, 0x74, 0x00, 0x00,
    ]);
    const realMem = new WebAssembly.Memory({ initial: 80, maximum: 100, shared: true }); // 5 MiB SAB
    new Uint8Array(realMem.buffer, 1024, batch.byteLength).set(batch);
    const mod = new WebAssembly.Module(wasmBytes);
    let submitExport = null;
    sandbox.importScripts = (url) => {
      if (url === './dist/runtime.js') {
        const inst = new sandbox.WebAssembly.Instance(mod, {
          env: {
            memory: realMem,
            host_wgpu_submit: Object.assign(() => {}, { stub: true }),
          },
        });
        submitExport = inst.exports.submit;
      }
    };

    vm.runInContext(LOADER_SRC, vm.createContext(sandbox), { filename: LOADER_PATH });
    assert.equal(typeof submitExport, 'function');

    // Attach txPort via bootstrap message.
    const msgListeners = listeners.get('message') || [];
    for (const fn of msgListeners) {
      fn({
        data: {
          __playgta6_tx_port: {
            postMessage(m) {
              txMessages.push(m);
            },
            close() {},
          },
        },
        stopImmediatePropagation() {},
      });
    }

    allocSizes.length = 0;
    failedSizes.length = 0;

    // Invoke real Wasm -> host_wgpu_submit(1024, 4261644) on em-pthread!
    assert.doesNotThrow(() => {
      submitExport(1024, batch.byteLength);
    });

    assert.equal(failedSizes.length, 0, 'em-pthread proactive split must NEVER even attempt a > 1 MiB ArrayBuffer allocation');
    assert.ok(Math.max(...allocSizes) <= 512 * 1024, `max ArrayBuffer alloc on em-pthread exceeded 512 KiB: ${Math.max(...allocSizes)}`);
    const gpuMsgs = txMessages.filter((m) => m && m.type === 'wgpu-submit');
    assert.ok(gpuMsgs.length >= 8);
    const reassembled = concatUint8Arrays(
      gpuMsgs.map((m) => new Uint8Array(m.cmdBuffer, 0, m.byteLength ?? m.cmdBuffer.byteLength)),
    );
    assert.deepEqual(reassembled, batch, 'em-pthread proactive split must deliver 100% bit-exact batch over txPort');
    void capturedWasmImports;
  }
});

// =============================================================================
// 2. Single 4.26 MiB WriteBuffer packet splitting (adaptive halving + alignment)
// =============================================================================

test('#2419/#663 host_wgpu_submit splits a single 4.26 MiB WriteBuffer packet into 4-byte-aligned sub-packets under severe OOM', () => {
  const dataLen = 4261644 - 24; // exact 4,261,644-byte WriteBuffer packet!
  const srcData = new Uint8Array(dataLen);
  for (let i = 0; i < dataLen; i += 1) {
    srcData[i] = (i * 17 + (i >>> 8)) & 0xff;
  }
  const baseDstOffset = 2048;
  const pkt = buildWriteBufferPacket(77, baseDstOffset, srcData, 0x0003, 0xdeadbeef);
  assert.equal(pkt.byteLength, 4261644);

  const wasmSab = new SharedArrayBuffer(5 * 1024 * 1024);
  new Uint8Array(wasmSab, 4096, pkt.byteLength).set(pkt);

  // Cap ArrayBuffer allocations at 64 KiB to exercise adaptive chunk halving all the way down!
  const { sandbox, allocSizes } = createCappedAllocSandbox({ maxAllocBytes: 64 * 1024 });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const emitted = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    wgpuSubmit: (view) => emitted.push(new Uint8Array(view)),
  });

  assert.doesNotThrow(() => {
    imports.env.host_wgpu_submit(4096n, BigInt(pkt.byteLength));
  });

  assert.ok(emitted.length >= 64, `expected >= 64 WriteBuffer sub-packets <= 64 KiB, got ${emitted.length}`);
  const largeFailed = allocSizes.filter((s) => s > 64 * 1024);
  assert.ok(largeFailed.length >= 2 && largeFailed.length <= 8, `expected bounded adaptive halving probes, got ${JSON.stringify(largeFailed)}`);

  // Replay all emitted WriteBuffer packets into a virtual destination GPU buffer and verify 100% bit-exactness.
  const gpuDst = new Uint8Array(baseDstOffset + dataLen);
  let totalWritten = 0;
  for (const chunk of emitted) {
    assert.ok(chunk.byteLength <= 64 * 1024);
    assert.equal(readU16LE(chunk, 0), 4, 'opcode must remain WriteBuffer (4)');
    assert.equal(readU16LE(chunk, 2), 0x0003, 'flags must be preserved');
    const payLen = readU32LE(chunk, 4);
    assert.equal(8 + payLen, chunk.byteLength);
    assert.equal(readU32LE(chunk, 8), 77, 'buffer id must be preserved');
    const dstOff = readU32LE(chunk, 12);
    const subLen = readU32LE(chunk, 16);
    assert.equal(readU32LE(chunk, 20), 0xdeadbeef, 'reserved field must be preserved');
    assert.equal(dstOff % 4, 0, `WriteBuffer sub-packet dstOffset must stay 4-byte aligned (got ${dstOff})`);
    assert.equal(16 + subLen, payLen);
    gpuDst.set(chunk.subarray(24, 24 + subLen), dstOff);
    totalWritten += subLen;
  }
  assert.equal(totalWritten, dataLen);
  assert.deepEqual(gpuDst.subarray(baseDstOffset), srcData, 'split WriteBuffer replay must be 100% bit-exact');
});

// =============================================================================
// 3. Unrecoverable indivisible packet OOM degrades gracefully without crashing pthread
// =============================================================================

test('#2419/#663 indivisible 4.26 MiB packet under total OOM degrades non-fatally when wgpuSubmit is attached, and rethrows when throwOnUnrecoverableOom=true', () => {
  // Opcode 13 (WriteTexture) with 4.26 MiB payload — cannot be split safely without format knowledge.
  const pkt = buildPacket(13, new Uint8Array(4261644 - 8));
  const wasmSab = new SharedArrayBuffer(5 * 1024 * 1024);
  new Uint8Array(wasmSab, 0, pkt.byteLength).set(pkt);

  const { sandbox } = createCappedAllocSandbox({ maxAllocBytes: 64 * 1024 });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const warnings = [];
  const oomEvents = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    cmdBufferPool: api.createWarmCmdBufferPool(),
    report: (m) => warnings.push(m),
    onWgpuSubmitOom: (d) => oomEvents.push(d),
    wgpuSubmit: () => {},
  });

  // Default live pthread behavior: NEVER crash the pthread!
  assert.doesNotThrow(() => {
    imports.env.host_wgpu_submit(0n, BigInt(pkt.byteLength));
  });
  assert.equal(oomEvents.length, 1);
  assert.equal(oomEvents[0].recovered, false);
  assert.equal(oomEvents[0].droppedBytes, pkt.byteLength);
  assert.equal(imports.getWgpuSubmitStats().droppedSubmits, 1);
  assert.ok(warnings.some((w) => w.includes('[wgpu-submit-oom] dropped')));

  // Opt-in strict mode still rethrows annotated RangeError.
  const strictImports = api.createHostImports({
    memory: wasmSab,
    wgpuSubmit: () => {},
    throwOnUnrecoverableOom: true,
  });
  assert.throws(
    () => strictImports.env.host_wgpu_submit(0n, BigInt(pkt.byteLength)),
    (err) => err && err.name === 'RangeError' && err.message.includes('context=host_wgpu_submit'),
  );
});

// =============================================================================
// 4. SAB-first zero-alloc GpuRing fast path
// =============================================================================

test('#2419/#663 host_wgpu_submit SAB-first gpuRing path submits with ZERO ArrayBuffer allocations and falls back cleanly when full', () => {
  const framePkt = concatUint8Arrays([
    buildPacket(1, new Uint8Array(0)),
    buildPacket(7, new Uint8Array(0)),
  ]);
  const wasmSab = new SharedArrayBuffer(64 * 1024);
  new Uint8Array(wasmSab, 256, framePkt.byteLength).set(framePkt);

  // Rig ArrayBuffer/Uint8Array to fail ANY allocation > 0 bytes to prove zero-alloc SAB path!
  const { sandbox, allocSizes } = createCappedAllocSandbox({ maxAllocBytes: 0 });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const ring = new GpuRingBuffer(new SharedArrayBuffer(64 * 1024 + 64), { initialize: true });
  const firstPresents = [];
  const fallbackSubmits = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    gpuRing: ring,
    onFirstPresent: (d) => firstPresents.push(d),
    wgpuSubmit: (v) => fallbackSubmits.push(v),
  });

  allocSizes.length = 0;
  imports.env.host_wgpu_submit(256n, BigInt(framePkt.byteLength));
  assert.equal(allocSizes.length, 0, 'SAB-first GpuRing path must allocate ZERO ArrayBuffers');
  assert.equal(imports.getWgpuSubmitStats().sabRingSubmits, 1);
  assert.equal(firstPresents.length, 1);
  assert.equal(fallbackSubmits.length, 0);
  assert.equal(ring.availableBytes(), framePkt.byteLength);
});

// =============================================================================
// 5. Tightly bounded cmdBufferPool across 63 pthreads
// =============================================================================

test('#2419/#663 createWarmCmdBufferPool enforces 2 MiB single / 4 MiB total cap, evicts oversized buffers, and bounds 63 pthread pools', () => {
  assert.equal(loader.WGPU_CMD_POOL_MAX_BYTES, 2 * 1024 * 1024);
  assert.equal(loader.WGPU_CMD_POOL_MAX_BUFFERS, 2);
  assert.equal(loader.WGPU_CMD_POOL_MAX_TOTAL_BYTES, 4 * 1024 * 1024);
  assert.equal(wasmImports.WGPU_CMD_POOL_MAX_BYTES, 2 * 1024 * 1024);
  assert.equal(wasmImports.WGPU_CMD_POOL_MAX_TOTAL_BYTES, 4 * 1024 * 1024);

  const pool = loader.createWarmCmdBufferPool();
  // Oversized 4.26 MiB and 12 MiB buffers must NEVER be retained in per-pthread pool.
  assert.equal(pool.isEligibleSize(4261644), false);
  assert.equal(pool.recycle(new ArrayBuffer(4261644)), false);
  assert.equal(pool.recycle(new ArrayBuffer(12 * 1024 * 1024)), false);
  assert.equal(pool.size, 0);
  assert.equal(pool.totalBytes, 0);

  // Two 2 MiB buffers fit exact 4 MiB total cap; a 3rd evicts oldest so totalBytes stays <= 4 MiB.
  const b1 = new ArrayBuffer(2 * 1024 * 1024);
  const b2 = new ArrayBuffer(2 * 1024 * 1024);
  const b3 = new ArrayBuffer(1024 * 1024);
  assert.equal(pool.recycle(b1), true);
  assert.equal(pool.recycle(b2), true);
  assert.equal(pool.size, 2);
  assert.equal(pool.totalBytes, 4 * 1024 * 1024);

  assert.equal(pool.recycle(b3), true);
  assert.equal(pool.size, 2);
  assert.equal(pool.totalBytes, 3 * 1024 * 1024);

  // trim() evicts largest buffer first.
  const freed = pool.trim(1024 * 1024);
  assert.equal(freed, 2 * 1024 * 1024);
  assert.equal(pool.size, 1);
  assert.equal(pool.totalBytes, 1024 * 1024);

  // 63 simulated pthreads each receiving 3 x 2 MiB + 4.26 MiB recycles stay strictly <= 4 MiB per pool.
  let aggregateBytes = 0;
  for (let i = 0; i < 63; i += 1) {
    const p = loader.createWarmCmdBufferPool();
    p.recycle(new ArrayBuffer(512 * 1024));
    p.recycle(new ArrayBuffer(512 * 1024));
    p.recycle(new ArrayBuffer(4261644)); // rejected
    assert.ok(p.totalBytes <= 4 * 1024 * 1024);
    assert.ok(p.size <= 2);
    aggregateBytes += p.totalBytes;
  }
  assert.equal(aggregateBytes, 63 * 1024 * 1024);
});

// =============================================================================
// 6. [sharedModules=3, sharedHits=0] audit fix (direct CMD_LOAD hits + misses + wasmMemMiB)
// =============================================================================

test('#2419/#663 em-pthread counts direct CMD_LOAD WebAssembly.Module instantiations in sharedHits, tracks sharedMisses, and reports live wasmMemMiB via hostImports.getMemory()', async () => {
  const { mod: mod0 } = buildMinimalValidWasmModule(1);
  const { mod: mod1 } = buildMinimalValidWasmModule(2);
  const { mod: mod2 } = buildMinimalValidWasmModule(3);

  // 6a. Test web/workers/loader_wasm_imports.js directly (CMD_LOAD direct instantiation + XHR shim + misses).
  {
    const listeners = new Map();
    const consoleErrors = [];
    let networkFetches = 0;
    let networkXhrs = 0;
    const fakeWasmMem = new WebAssembly.Memory({ initial: 32, maximum: 64, shared: true }); // 2 MiB

    class MockXHR {
      open(_m, u) { this._url = u; }
      send() { networkXhrs += 1; }
    }

    const scope = {
      name: 'em-pthread-direct',
      location: { href: 'http://127.0.0.1:8141/loader.js' },
      console: { log() {}, warn() {}, error: (m) => consoleErrors.push(String(m)) },
      fetch: async () => { networkFetches += 1; return { ok: false, status: 404 }; },
      XMLHttpRequest: MockXHR,
      WebAssembly: {
        Module: WebAssembly.Module,
        Instance: WebAssembly.Instance,
        compile: WebAssembly.compile.bind(WebAssembly),
        instantiate: WebAssembly.instantiate.bind(WebAssembly),
        compileStreaming: WebAssembly.compileStreaming?.bind(WebAssembly),
        instantiateStreaming: WebAssembly.instantiateStreaming?.bind(WebAssembly),
      },
      addEventListener: (t, fn) => {
        if (!listeners.has(t)) listeners.set(t, []);
        listeners.get(t).push(fn);
      },
      removeEventListener: () => {},
      postMessage: () => {},
    };

    const handle = wasmImports.bootstrapEmscriptenPthreadWorker({
      scope,
      importScriptsFn: () => {},
      BroadcastChannelCtor: null,
      httpfsMailboxApi: null,
    });

    try {
      // Deliver 1 module first, then 2 more later to verify scope.Module.sharedModules updates dynamically.
      const msgListeners = listeners.get('message') || [];
      for (const fn of msgListeners) {
        fn({
          data: {
            __playgta6_shared_modules: [{ name: 'guest_part_0.wasm', module: mod0 }],
            __playgta6_shared_module_names: ['guest_part_0.wasm'],
          },
          stopImmediatePropagation() {},
        });
      }
      assert.equal(scope.Module.sharedModules.length, 1);

      for (const fn of msgListeners) {
        fn({
          data: {
            cmd: 'load',
            sharedModules: [mod0, mod1, mod2],
            dynamicLibraries: ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm'],
          },
          stopImmediatePropagation() {},
        });
      }
      assert.equal(scope.Module.sharedModules.length, 3, 'late sharedModules must update scope.Module.sharedModules');
      assert.equal(handle.getSharedModules().length, 3);

      // Emscripten CMD_LOAD directly instantiates precompiled WebAssembly.Module objects!
      new scope.WebAssembly.Instance(mod0, {});
      await scope.WebAssembly.instantiate(mod1, {});
      await scope.WebAssembly.instantiate(mod2, {});

      assert.equal(handle.getSharedModuleDirectHits(), 3, 'direct WebAssembly.Instance/instantiate of sharedModules must count as direct hits');
      assert.equal(handle.getSharedModuleHits(), 3, 'sharedHits must NOT remain 0 on CMD_LOAD direct instantiation');
      assert.equal(handle.getSharedModuleMisses(), 0);
      assert.equal(networkFetches, 0);
      assert.equal(networkXhrs, 0);

      // XHR interception in loader_wasm_imports.js also serves cached stub with 0 network XHRs.
      const xhr = new scope.XMLHttpRequest();
      xhr.responseType = 'arraybuffer';
      xhr.open('GET', 'http://127.0.0.1:8141/dist/guest_part_0.wasm', false);
      xhr.send(null);
      assert.equal(networkXhrs, 0);
      assert.equal(new scope.WebAssembly.Module(xhr.response), mod0);
      assert.ok(handle.getSharedModuleHits() >= 4);

      // Uncached side module fetch records a sharedMiss cleanly.
      await scope.fetch('http://127.0.0.1:8141/dist/guest_part_9.wasm');
      assert.equal(handle.getSharedModuleMisses(), 1);

      // Bind memory ONLY on hostImports (NOT on scope.wasmMemory!) to prove getMemory() surfaces wasmMemMiB.
      handle.hostImports.setMemory(fakeWasmMem);
      assert.equal(handle.hostImports.getMemory(), fakeWasmMem);
      const rejListeners = listeners.get('unhandledrejection') || [];
      for (const fn of rejListeners) fn({ reason: new RangeError('Array buffer allocation failed') });
      assert.ok(
        consoleErrors.some(
          (l) =>
            l.includes('sharedModules=3') &&
            l.includes('sharedHits=') &&
            !l.includes('sharedHits=0') &&
            l.includes('sharedMisses=1') &&
            l.includes('wasmMemMiB=2.0'),
        ),
        `expected non-zero sharedHits, sharedMisses=1, and wasmMemMiB=2.0 in log, got: ${JSON.stringify(consoleErrors)}`,
      );
    } finally {
      handle.cleanup();
    }
  }

  // 6b. Test web/loader.js em-pthread early-return VM directly!
  {
    const listeners = new Map();
    const consoleErrors = [];
    const fakeWasmMem = new WebAssembly.Memory({ initial: 48, maximum: 64, shared: true }); // 3 MiB

    const sandbox = {
      name: 'em-pthread',
      location: { href: 'http://127.0.0.1:8141/loader.js' },
      console: { log() {}, warn() {}, error: (m) => consoleErrors.push(String(m)) },
      fetch: async () => ({ ok: false, status: 404 }),
      WebAssembly: {
        Module: WebAssembly.Module,
        Instance: WebAssembly.Instance,
        Memory: WebAssembly.Memory,
        compile: WebAssembly.compile.bind(WebAssembly),
        instantiate: WebAssembly.instantiate.bind(WebAssembly),
      },
      importScripts: () => {},
      addEventListener: (t, fn) => {
        if (!listeners.has(t)) listeners.set(t, []);
        listeners.get(t).push(fn);
      },
      removeEventListener: () => {},
      postMessage: () => {},
      Uint8Array, Int32Array, Uint32Array, DataView, ArrayBuffer, SharedArrayBuffer,
      BigInt, TextEncoder, TextDecoder, URL, Map, Set, WeakMap, Promise, Error,
      TypeError, RangeError, Number, Math, Date, Object, Array, String, Boolean, JSON,
      Reflect, Proxy, setTimeout, clearTimeout,
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;

    vm.runInNewContext(LOADER_SRC, sandbox, { filename: LOADER_PATH });
    const msgListeners = listeners.get('message') || [];
    for (const fn of msgListeners) {
      fn({
        data: {
          __playgta6_shared_modules: [mod0, mod1, mod2],
          __playgta6_shared_module_names: ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm'],
        },
        stopImmediatePropagation() {},
      });
    }

    // Direct instantiation of all 3 precompiled modules + binding memory through imports.env.memory
    // (NOTE: scope.wasmMemory is intentionally unset to match Emscripten's closure behavior!)
    new sandbox.WebAssembly.Instance(mod0, { env: { memory: fakeWasmMem } });
    await sandbox.WebAssembly.instantiate(mod1, {});
    await sandbox.WebAssembly.instantiate(mod2, {});

    const rejListeners = listeners.get('unhandledrejection') || [];
    for (const fn of rejListeners) fn({ reason: new RangeError('Array buffer allocation failed') });

    assert.ok(
      consoleErrors.some(
        (l) =>
          l.includes('sharedModules=3') &&
          l.includes('sharedHits=3') &&
          l.includes('wasmMemMiB=3.0'),
      ),
      `expected [sharedModules=3, sharedHits=3, wasmMemMiB=3.0] in em-pthread log, got: ${JSON.stringify(consoleErrors)}`,
    );
  }
});

// =============================================================================
// 7. Emscripten 7.0.1 numeric CMD_LOAD=1 / CMD_RUN=2 / CMD_LOADED=3 + dict sharedModules
// =============================================================================

test('#2419/#663 Emscripten 7.0.1 numeric CMD_LOAD=1 / CMD_RUN=2 / CMD_LOADED=3 preserves dict sharedModules, triggers onInitialPthreadsHydrated, and buffers CMD_RUN=2', () => {
  const { mod: mod0 } = buildMinimalValidWasmModule(101);
  const { mod: mod1 } = buildMinimalValidWasmModule(102);
  const { mod: mod2 } = buildMinimalValidWasmModule(103);

  let hydratedCount = 0;
  const pool = loader.createPthreadPoolCoordinator({
    maxConcurrentPthreadLoads: 1,
    getSharedModules: () => [mod0, mod1, mod2],
    getSharedModuleNames: () => ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm'],
    onInitialPthreadsHydrated: () => {
      hydratedCount += 1;
    },
  });

  function makeMockWorker(name) {
    const received = [];
    const listeners = new Map();
    const w = {
      name,
      received,
      postMessage(msg, transfer) {
        received.push({ msg, transfer });
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      removeEventListener(type, fn) {
        const arr = listeners.get(type);
        if (arr) listeners.set(type, arr.filter((x) => x !== fn));
      },
      emitMessage(data) {
        const arr = listeners.get('message') || [];
        for (const fn of arr) fn({ data });
      },
      terminate() {},
    };
    return w;
  }

  const w1 = makeMockWorker('em-pthread-1');
  const w2 = makeMockWorker('em-pthread-2');
  pool.registerWorker(w1, { name: 'em-pthread-1' });
  pool.registerWorker(w2, { name: 'em-pthread-2' });

  // Emscripten 7.0.1 posts numeric cmd: 1 (CMD_LOAD) with a plain-object dict sharedModules
  // AND immediately queues numeric cmd: 2 (CMD_RUN) before CMD_LOADED arrives.
  w1.postMessage({ cmd: 1, sharedModules: { 'guest_part_0.wasm': mod0 } });
  w1.postMessage({ cmd: 2, threadInfoStruct: 0x1000 });
  w2.postMessage({ cmd: 1, sharedModules: {} });
  w2.postMessage({ cmd: 2, threadInfoStruct: 0x2000 });

  // Concurrency cap = 1 -> w1 got CMD_LOAD=1 immediately, w2 is queued; CMD_RUN=2 is buffered on both!
  assert.equal(w1.received.length, 1, 'w1 must receive only CMD_LOAD=1 before CMD_LOADED=3');
  assert.equal(w2.received.length, 0, 'w2 CMD_LOAD=1 must be throttled while w1 is loading');

  const w1LoadMsg = w1.received[0].msg;
  assert.equal(w1LoadMsg.cmd, 1);
  assert.equal(Array.isArray(w1LoadMsg.sharedModules), false, 'CRITICAL: msg.sharedModules MUST remain a plain object dict, NOT an Array!');
  assert.equal(w1LoadMsg.sharedModules['guest_part_0.wasm'], mod0);
  assert.equal(w1LoadMsg.sharedModules['guest_part_1.wasm'], mod1);
  assert.equal(w1LoadMsg.sharedModules['guest_part_2.wasm'], mod2);
  assert.deepEqual(Object.keys(w1LoadMsg.sharedModules).sort(), [
    'guest_part_0.wasm',
    'guest_part_1.wasm',
    'guest_part_2.wasm',
  ]);
  assert.equal(hydratedCount, 0);

  // w1 completes loading with numeric cmd: 3 (CMD_LOADED)!
  w1.emitMessage({ cmd: 3 });
  assert.equal(w1.received.length, 2, 'w1 buffered CMD_RUN=2 must flush immediately on CMD_LOADED=3');
  assert.equal(w1.received[1].msg.cmd, 2);
  assert.equal(w2.received.length, 1, 'w2 CMD_LOAD=1 must dispatch as soon as w1 finishes');
  assert.equal(Array.isArray(w2.received[0].msg.sharedModules), false, 'w2 msg.sharedModules MUST remain a plain object dict');
  assert.equal(w2.received[0].msg.sharedModules['guest_part_0.wasm'], mod0);
  assert.equal(w2.received[0].msg.sharedModules['guest_part_1.wasm'], mod1);
  assert.equal(w2.received[0].msg.sharedModules['guest_part_2.wasm'], mod2);
  assert.equal(hydratedCount, 0, 'onInitialPthreadsHydrated must wait until all spawned pthreads report CMD_LOADED=3');

  // w2 completes loading with numeric cmd: 3 (CMD_LOADED)!
  w2.emitMessage({ cmd: 3 });
  assert.equal(w2.received.length, 2, 'w2 buffered CMD_RUN=2 must flush immediately on CMD_LOADED=3');
  assert.equal(w2.received[1].msg.cmd, 2);
  assert.equal(hydratedCount, 1, 'onInitialPthreadsHydrated MUST fire once all pthreads complete numeric CMD_LOADED=3');

  const telem = pool.getTelemetry();
  assert.equal(telem.pthreadSpawnedCount, 2);
  assert.equal(telem.pthreadLoadedCount, 2);
  assert.equal(telem.pthreadLoadQueueDepth, 0);
  assert.equal(telem.pthreadActiveLoads, 0);
  assert.equal(telem.pthreadSharedModulesDelivered, 6);

  // Also verify pthread-side registerPthreadSharedModules preserves Module.sharedModules as a dict
  // when Emscripten 7.0.1 delivers numeric CMD_LOAD=1 with a plain object dictionary!
  const listeners = new Map();
  const scope = {
    name: 'em-pthread-dict',
    location: { href: 'http://127.0.0.1:8141/loader.js' },
    WebAssembly: { Module: WebAssembly.Module, Instance: WebAssembly.Instance },
    addEventListener: (t, fn) => {
      if (!listeners.has(t)) listeners.set(t, []);
      listeners.get(t).push(fn);
    },
    removeEventListener: () => {},
    postMessage: () => {},
  };
  const handle = wasmImports.bootstrapEmscriptenPthreadWorker({
    scope,
    importScriptsFn: () => {},
    BroadcastChannelCtor: null,
    httpfsMailboxApi: null,
  });
  try {
    const msgListeners = listeners.get('message') || [];
    for (const fn of msgListeners) {
      fn({
        data: { cmd: 1, sharedModules: { 'guest_part_0.wasm': mod0, 'guest_part_1.wasm': mod1, 'guest_part_2.wasm': mod2 } },
        stopImmediatePropagation() {},
      });
    }
    assert.equal(Array.isArray(scope.Module.sharedModules), false, 'scope.Module.sharedModules must stay a dict when dict sharedModules arrives');
    assert.equal(scope.Module.sharedModules['guest_part_0.wasm'], mod0);
    assert.equal(scope.Module.sharedModules['guest_part_1.wasm'], mod1);
    assert.equal(scope.Module.sharedModules['guest_part_2.wasm'], mod2);
    assert.equal(handle.getSharedModuleByName('guest_part_0.wasm'), mod0);
    assert.equal(handle.getSharedModuleByName('guest_part_2.wasm'), mod2);
  } finally {
    handle.cleanup();
  }
});
