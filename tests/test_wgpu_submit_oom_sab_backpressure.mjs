import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { Worker } from 'node:worker_threads';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const loader = require('../web/loader.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const REPO_ROOT = path.resolve(import.meta.dirname, '..');
const LOADER_PATH = path.join(REPO_ROOT, 'web', 'loader.js');
const WASM_IMPORTS_PATH = path.join(REPO_ROOT, 'web', 'workers', 'loader_wasm_imports.js');
const GPU_RING_PATH = path.join(REPO_ROOT, 'web', 'workers', 'gpu_ring.js');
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

function buildPacket(opcode, payload, flags = 0) {
  const out = new Uint8Array(8 + payload.byteLength);
  writeU16LE(out, 0, opcode);
  writeU16LE(out, 2, flags);
  writeU32LE(out, 4, payload.byteLength);
  out.set(payload, 8);
  return out;
}

function buildWriteBufferPacket(bufId, dstOffset, dataBytes, flags = 0, reserved = 0x2468ace0) {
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

function buildSixMiBMultiPacketBurst() {
  const packets = [buildPacket(1, new Uint8Array(0))]; // BeginFrame (8 B)
  // 60 packets * 104,856 B = 6,291,360 B + BeginFrame(8) + Present(8) = 6,291,376 B (~6.00 MiB)
  const numMid = 60;
  for (let i = 0; i < numMid; i += 1) {
    const payLen = 104848;
    const pay = new Uint8Array(payLen);
    for (let j = 0; j < payLen; j += 1024) {
      pay[j] = (i * 29 + (j >>> 10) * 7 + 0x13) & 0xff;
    }
    pay[0] = i & 0xff;
    pay[payLen - 1] = (0xe0 ^ i) & 0xff;
    packets.push(buildPacket(0, pay, i & 0xffff));
  }
  packets.push(buildPacket(7, new Uint8Array(0))); // Present (8 B)
  const batch = concatUint8Arrays(packets);
  assert.ok(batch.byteLength >= 6 * 1024 * 1024 - 128, `expected ~6 MiB burst, got ${batch.byteLength}`);
  return { batch, packetCount: packets.length };
}

function createOomSandbox({ maxAllocBytes = 0, atomicsOverride = null } = {}) {
  const allocSizes = [];
  const failedSizes = [];

  class CappedArrayBuffer extends ArrayBuffer {
    constructor(len) {
      allocSizes.push(len);
      if (len > maxAllocBytes) {
        failedSizes.push(len);
        throw new RangeError('Array buffer allocation failed');
      }
      super(len);
    }
  }

  class CappedUint8Array extends Uint8Array {
    constructor(a, b, c) {
      if (typeof a === 'number') {
        allocSizes.push(a);
        if (a > maxAllocBytes) {
          failedSizes.push(a);
          throw new RangeError('Array buffer allocation failed');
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
    Atomics: atomicsOverride || Atomics,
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

function spawnRingConsumerWorker({ ringSab, expectedBytes, drainDelayMs = 4, maxBytesPerDrain = 128 * 1024 }) {
  const workerScript = `
    const { parentPort, workerData } = require('node:worker_threads');
    const crypto = require('node:crypto');
    const { GpuRingBuffer } = require(workerData.gpuRingPath);

    const ring = GpuRingBuffer.attach(workerData.ringSab);
    const hash = crypto.createHash('sha256');
    const sleepArr = new Int32Array(new SharedArrayBuffer(4));
    let totalBytes = 0;
    let totalPackets = 0;
    let drainPasses = 0;
    const deadline = Date.now() + 15000;

    while (totalBytes < workerData.expectedBytes && Date.now() < deadline) {
      const avail = ring.availableBytes();
      if (avail === 0) {
        ring.waitForData(5);
        continue;
      }
      if (workerData.drainDelayMs > 0) {
        Atomics.wait(sleepArr, 0, 0, workerData.drainDelayMs);
      }
      const res = ring.drainInto(
        (view, meta) => {
          const slice = view.subarray(meta.byteOffset, meta.byteOffset + meta.byteLength);
          hash.update(slice);
          totalBytes += meta.byteLength;
          totalPackets += 1;
        },
        { maxBytes: workerData.maxBytesPerDrain, directView: true, reuseResult: true }
      );
      if (res.bytes > 0) {
        drainPasses += 1;
      }
    }

    parentPort.postMessage({
      totalBytes,
      totalPackets,
      drainPasses,
      sha256: hash.digest('hex'),
      droppedPackets: ring.droppedPackets,
    });
  `;
  return new Worker(workerScript, {
    eval: true,
    workerData: {
      gpuRingPath: GPU_RING_PATH,
      ringSab,
      expectedBytes,
      drainDelayMs,
      maxBytesPerDrain,
    },
  });
}

function waitWorkerMessage(worker) {
  return new Promise((resolve, reject) => {
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.once('exit', (code) => {
      if (code !== 0) reject(new Error(`consumer worker exited with code ${code}`));
    });
  });
}

// =============================================================================
// 1. 6 MiB burst through full 512 KiB SAB ring with concurrent consumer + total
//    ArrayBuffer OOM on fallback path: 0 dropped bytes, 0 heap allocs!
// =============================================================================

test('#2419/#663 6 MiB GPU burst streams through 512 KiB SAB ring with Atomics.wait backpressure under total ArrayBuffer OOM (0 dropped bytes, 0 allocs) in both loader_wasm_imports and loader.js', async () => {
  const { batch, packetCount } = buildSixMiBMultiPacketBurst();
  const expectedSha256 = crypto.createHash('sha256').update(batch).digest('hex');

  const wasmSab = new SharedArrayBuffer(batch.byteLength + 4096);
  new Uint8Array(wasmSab, 1024, batch.byteLength).set(batch);

  // 1a. web/workers/loader_wasm_imports.js
  {
    const ring = GpuRingBuffer.create(512 * 1024);
    const consumer = spawnRingConsumerWorker({
      ringSab: ring.sab,
      expectedBytes: batch.byteLength,
      drainDelayMs: 3,
      maxBytesPerDrain: 256 * 1024,
    });
    const consumerDone = waitWorkerMessage(consumer);

    // Rig ArrayBuffer/Uint8Array to throw RangeError for ANY > 0 allocation!
    const { sandbox, allocSizes, failedSizes } = createOomSandbox({ maxAllocBytes: 0 });
    vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
    const api = sandbox.PlayGta6LoaderWasmImports;

    const fallbackSubmits = [];
    const oomEvents = [];
    const firstPresents = [];
    let drainPokes = 0;

    const imports = api.createHostImports({
      memory: wasmSab,
      gpuRing: ring,
      sabRingWaitStepMs: 4,
      sabRingWaitDeadlineMs: 5000,
      onSabRingDrainNeeded: () => {
        drainPokes += 1;
      },
      onFirstPresent: (d) => firstPresents.push(d),
      onWgpuSubmitOom: (d) => oomEvents.push(d),
      wgpuSubmit: (v) => fallbackSubmits.push(v),
    });

    allocSizes.length = 0;
    failedSizes.length = 0;

    assert.doesNotThrow(() => {
      imports.env.host_wgpu_submit(1024n, BigInt(batch.byteLength));
    });

    const result = await consumerDone;
    await consumer.terminate();

    assert.equal(allocSizes.length, 0, 'SAB ring path must allocate 0 ArrayBuffers on a 6 MiB burst');
    assert.equal(failedSizes.length, 0, 'SAB ring path must never hit fallback ArrayBuffer OOM');
    assert.equal(fallbackSubmits.length, 0, 'must not spill to postMessage fallback while SAB ring drains');
    assert.equal(oomEvents.length, 0, 'must emit 0 [wgpu-submit-oom] events');
    assert.equal(firstPresents.length, 1, 'FIRST_PRESENT must fire exactly once');
    assert.ok(drainPokes > 0, 'must notify consumer drain during burst');

    const stats = imports.getWgpuSubmitStats();
    assert.equal(stats.droppedSubmits, 0);
    assert.equal(stats.droppedBytes, 0);
    assert.equal(stats.sabRingSubmits, 1);
    assert.equal(stats.sabRingBytes, batch.byteLength);
    assert.ok(stats.sabRingChunks >= 20, `expected >= 20 SAB chunks for 6 MiB on 512 KiB ring, got ${stats.sabRingChunks}`);
    assert.ok(stats.sabRingBackpressureWaits > 0, 'expected real Atomics.wait backpressure waits');

    assert.equal(result.totalBytes, batch.byteLength, 'consumer must receive 100% of 6 MiB burst');
    assert.equal(result.totalPackets, packetCount, 'consumer must receive all packets intact');
    assert.equal(result.sha256, expectedSha256, '6 MiB stream must be 100% bit-exact');
    assert.equal(result.droppedPackets, 0, 'GpuRingBuffer.droppedPackets must remain 0');
  }

  // 1b. web/loader.js em-pthread early-return path (exact live Chrome pthread runtime path!)
  {
    const init = loader.initGpuRingSab(512 * 1024);
    assert.ok(init && init.sab instanceof SharedArrayBuffer);
    const consumer = spawnRingConsumerWorker({
      ringSab: init.sab,
      expectedBytes: batch.byteLength,
      drainDelayMs: 3,
      maxBytesPerDrain: 256 * 1024,
    });
    const consumerDone = waitWorkerMessage(consumer);

    const { sandbox, allocSizes, failedSizes } = createOomSandbox({ maxAllocBytes: 0 });
    const listeners = new Map();
    const txMessages = [];
    let submitExport = null;

    const wasmBytes = Uint8Array.from([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x06, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x00,
      0x02, 0x28, 0x02,
      0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x03, 0x01, 0x80, 0x01,
      0x03, 0x65, 0x6e, 0x76, 0x10, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x77, 0x67, 0x70, 0x75, 0x5f, 0x73, 0x75, 0x62, 0x6d, 0x69, 0x74, 0x00, 0x00,
      0x07, 0x0a, 0x01, 0x06, 0x73, 0x75, 0x62, 0x6d, 0x69, 0x74, 0x00, 0x00,
    ]);
    const realMem = new WebAssembly.Memory({ initial: 112, maximum: 128, shared: true }); // 7 MiB SAB
    new Uint8Array(realMem.buffer, 1024, batch.byteLength).set(batch);
    const mod = new WebAssembly.Module(wasmBytes);

    try {
      sandbox.name = 'em-pthread-iter11';
      sandbox.location = { href: 'http://127.0.0.1:8141/loader.js' };
      sandbox.addEventListener = (t, fn) => {
        if (!listeners.has(t)) listeners.set(t, []);
        listeners.get(t).push(fn);
      };
      sandbox.removeEventListener = () => {};
      sandbox.postMessage = () => {};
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

      // Deliver txPort + SAB GPU ring via bootstrap message (0 importScripts of gpu_ring.js!).
      for (const fn of listeners.get('message') || []) {
        fn({
          data: {
            __playgta6_tx_port: {
              postMessage(m) {
                txMessages.push(m);
              },
              close() {},
            },
            __playgta6_gpu_ring_sab: init.sab,
            __playgta6_gpu_ring_lock_sab: init.lockSab,
          },
          stopImmediatePropagation() {},
        });
      }

      allocSizes.length = 0;
      failedSizes.length = 0;

      assert.doesNotThrow(() => {
        submitExport(1024, batch.byteLength);
      });

      const result = await consumerDone;
      assert.equal(allocSizes.length, 0, 'em-pthread SAB ring path must allocate 0 ArrayBuffers');
      assert.equal(failedSizes.length, 0);
      assert.equal(txMessages.filter((m) => m && m.type === 'wgpu-submit').length, 0);
      const drainMsgs = txMessages.filter((m) => m && m.type === 'wgpu-ring-drain');
      assert.ok(drainMsgs.length > 0, 'em-pthread must send zero-alloc wgpu-ring-drain control pokes');
      assert.ok(drainMsgs.some((m) => m.hasPresent === true), 'must flag hasPresent on FIRST_PRESENT');
      assert.equal(result.totalBytes, batch.byteLength);
      assert.equal(result.totalPackets, packetCount);
      assert.equal(result.sha256, expectedSha256);
      assert.equal(result.droppedPackets, 0);
    } finally {
      await consumer.terminate();
    }
  }
});

// =============================================================================
// 2. Single 6 MiB WriteBuffer packet (> ring capacity) splits & streams cleanly
//    through a 256 KiB SAB ring with concurrent draining
// =============================================================================

test('#2419/#663 single 6 MiB WriteBuffer packet exceeding SAB ring capacity splits 4-byte-aligned through 256 KiB SAB ring with 0 dropped bytes', async () => {
  const dataLen = 6 * 1024 * 1024 - 24;
  const srcData = new Uint8Array(dataLen);
  for (let i = 0; i < dataLen; i += 251) {
    srcData[i] = ((i >>> 8) * 19 + (i & 0xff)) & 0xff;
  }
  srcData[dataLen - 1] = 0x5a;
  const baseDstOffset = 4096;
  const pkt = buildWriteBufferPacket(42, baseDstOffset, srcData, 0x0007, 0xcafebabe);

  const wasmSab = new SharedArrayBuffer(pkt.byteLength + 4096);
  new Uint8Array(wasmSab, 512, pkt.byteLength).set(pkt);

  const ring = GpuRingBuffer.create(256 * 1024);

  const consumerScript = `
    const { parentPort, workerData } = require('node:worker_threads');
    const crypto = require('node:crypto');
    const { GpuRingBuffer } = require(workerData.gpuRingPath);

    const ring = GpuRingBuffer.attach(workerData.ringSab);
    const dst = new Uint8Array(workerData.dataLen);
    let receivedDataBytes = 0;
    let subPackets = 0;
    let misaligned = 0;
    const deadline = Date.now() + 15000;

    while (receivedDataBytes < workerData.dataLen && Date.now() < deadline) {
      if (ring.availableBytes() === 0) {
        ring.waitForData(5);
        continue;
      }
      ring.drainInto((view, meta) => {
        const dv = meta.dataView;
        const off = meta.viewOffset;
        const op = dv.getUint16(off, true);
        const bufId = dv.getUint32(off + 8, true);
        const dstOff = dv.getUint32(off + 12, true);
        const subLen = dv.getUint32(off + 16, true);
        if (op !== 4 || bufId !== 42 || (dstOff & 3) !== 0) {
          misaligned += 1;
        }
        const rel = dstOff - workerData.baseDstOffset;
        dst.set(view.subarray(meta.byteOffset + 24, meta.byteOffset + 24 + subLen), rel);
        receivedDataBytes += subLen;
        subPackets += 1;
      }, { directView: true, reuseResult: true });
    }

    parentPort.postMessage({
      receivedDataBytes,
      subPackets,
      misaligned,
      sha256: crypto.createHash('sha256').update(dst).digest('hex'),
    });
  `;

  const consumer = new Worker(consumerScript, {
    eval: true,
    workerData: {
      gpuRingPath: GPU_RING_PATH,
      ringSab: ring.sab,
      dataLen,
      baseDstOffset,
    },
  });
  const consumerDone = waitWorkerMessage(consumer);

  // Cap ArrayBuffer allocations at 64 KiB (the 6 MiB WriteBuffer could NEVER fit in fallback!).
  const { sandbox } = createOomSandbox({ maxAllocBytes: 64 * 1024 });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const fallbackSubmits = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    gpuRing: ring,
    sabRingWaitStepMs: 4,
    sabRingWaitDeadlineMs: 5000,
    wgpuSubmit: (v) => fallbackSubmits.push(v),
  });

  imports.env.host_wgpu_submit(512n, BigInt(pkt.byteLength));
  const res = await consumerDone;
  await consumer.terminate();

  const expectedSha = crypto.createHash('sha256').update(srcData).digest('hex');
  assert.equal(fallbackSubmits.length, 0);
  assert.equal(res.misaligned, 0);
  assert.equal(res.receivedDataBytes, dataLen);
  assert.ok(res.subPackets >= 96, `expected >= 96 split WriteBuffer sub-packets, got ${res.subPackets}`);
  assert.equal(res.sha256, expectedSha, 'split WriteBuffer over SAB ring must be 100% bit-exact');
  assert.equal(imports.getWgpuSubmitStats().droppedBytes, 0);
});

// =============================================================================
// 3. Shutdown / device.lost immediately unblocks Atomics.wait backpressure
// =============================================================================

test('#2419/#663 ring.shutdown() / device.lost immediately wakes Atomics.wait backpressure without stalling for deadline', async () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  // Completely fill the 64 KiB SAB ring so freeBytes() === 0.
  assert.equal(ring.writeBytes(new Uint8Array(64 * 1024)), true);
  assert.equal(ring.freeBytes(), 0);

  const pkt = buildPacket(7, new Uint8Array(0));
  const wasmSab = new SharedArrayBuffer(4096);
  new Uint8Array(wasmSab, 0, pkt.byteLength).set(pkt);

  // Shut down the ring from another worker after 30 ms.
  const killer = new Worker(
    `
      const { workerData } = require('node:worker_threads');
      const { GpuRingBuffer } = require(workerData.gpuRingPath);
      const sleep = new Int32Array(new SharedArrayBuffer(4));
      Atomics.wait(sleep, 0, 0, 30);
      GpuRingBuffer.attach(workerData.ringSab).onDeviceLost();
    `,
    { eval: true, workerData: { gpuRingPath: GPU_RING_PATH, ringSab: ring.sab } },
  );

  const fallbackSubmits = [];
  const imports = wasmImports.createHostImports({
    memory: wasmSab,
    gpuRing: ring,
    sabRingWaitStepMs: 4,
    sabRingWaitDeadlineMs: 5000,
    wgpuSubmit: (v) => fallbackSubmits.push(new Uint8Array(v)),
  });

  const t0 = Date.now();
  imports.env.host_wgpu_submit(0n, BigInt(pkt.byteLength));
  const elapsedMs = Date.now() - t0;
  await killer.terminate();

  assert.ok(elapsedMs < 1500, `shutdown must wake wait promptly (not stall 5000ms), took ${elapsedMs}ms`);
  assert.equal(imports.getWgpuSubmitStats().sabRingShutdownFallbacks, 1);
  assert.equal(fallbackSubmits.length, 1);
  assert.deepEqual(fallbackSubmits[0], pkt);
});

// =============================================================================
// 4. Atomics.wait unsupported (main thread) degrades cleanly without hanging
// =============================================================================

test('#2419/#663 Atomics.wait unsupported on main thread immediately falls back to postMessage with 0 dropped bytes', () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  assert.equal(ring.writeBytes(new Uint8Array(64 * 1024)), true);

  const pkt = buildPacket(0, new Uint8Array(1024));
  const wasmSab = new SharedArrayBuffer(4096);
  new Uint8Array(wasmSab, 0, pkt.byteLength).set(pkt);

  // Simulate main thread where Atomics.wait throws TypeError.
  const mainThreadAtomics = Object.assign(Object.create(null), {
    load: Atomics.load.bind(Atomics),
    store: Atomics.store.bind(Atomics),
    add: Atomics.add.bind(Atomics),
    or: Atomics.or.bind(Atomics),
    compareExchange: Atomics.compareExchange.bind(Atomics),
    notify: Atomics.notify.bind(Atomics),
    wait() {
      throw new TypeError('Atomics.wait cannot be called in this context');
    },
  });

  const { sandbox } = createOomSandbox({ maxAllocBytes: 1024 * 1024, atomicsOverride: mainThreadAtomics });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const prod = api.createSabGpuRingProducer(ring.sab);
  assert.ok(prod);
  const fallbackSubmits = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    gpuRing: prod,
    sabRingWaitStepMs: 4,
    sabRingWaitDeadlineMs: 5000,
    wgpuSubmit: (v) => fallbackSubmits.push(new Uint8Array(v)),
  });

  const t0 = Date.now();
  imports.env.host_wgpu_submit(0n, BigInt(pkt.byteLength));
  const elapsedMs = Date.now() - t0;

  assert.ok(elapsedMs < 250, `main-thread fallback must not stall, took ${elapsedMs}ms`);
  assert.equal(imports.getWgpuSubmitStats().sabRingUnsupportedFallbacks, 1);
  assert.equal(imports.getWgpuSubmitStats().droppedBytes, 0);
  assert.equal(fallbackSubmits.length, 1);
  assert.deepEqual(fallbackSubmits[0], pkt);
});

// =============================================================================
// 5. Bounded <= 256 KiB fallback chunk pool reuse under OOM + diagnostics
// =============================================================================

test('#2419/#663 bounded <= 256 KiB fallbackChunkPool reuses warm buffers with 0 fresh allocs under OOM and emits clear reason diagnostics when unrecoverable', () => {
  assert.equal(wasmImports.WGPU_CMD_OOM_CHUNK_BYTES, 256 * 1024);
  assert.equal(wasmImports.WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES, 256 * 1024);
  assert.equal(loader.WGPU_CMD_OOM_CHUNK_BYTES, 256 * 1024);
  assert.equal(loader.WGPU_CMD_FALLBACK_CHUNK_POOL_BYTES, 256 * 1024);
  assert.strictEqual(loader.createBoundedFallbackChunkPool, wasmImports.createBoundedFallbackChunkPool);
  assert.strictEqual(loader.createSabGpuRingProducer, wasmImports.createSabGpuRingProducer);
  assert.strictEqual(loader.initGpuRingSab, wasmImports.initGpuRingSab);

  const fbPool = wasmImports.createBoundedFallbackChunkPool();
  assert.equal(fbPool.maxBytes, 256 * 1024);
  assert.equal(fbPool.maxTotalBytes, 512 * 1024);
  assert.equal(fbPool.recycle(new ArrayBuffer(512 * 1024)), false, 'must reject buffers > 256 KiB');
  const warm1 = new ArrayBuffer(256 * 1024);
  const warm2 = new ArrayBuffer(256 * 1024);
  assert.equal(fbPool.recycle(warm1), true);
  assert.equal(fbPool.recycle(warm2), true);
  assert.equal(fbPool.size, 2);

  // Batch of two 128 KiB packets (total 256 KiB + 16 B > 256 KiB) under total ArrayBuffer OOM:
  // both chunks are <= 256 KiB so they reuse warm1 & warm2 with 0 fresh ArrayBuffer allocations!
  const p1 = buildPacket(0, new Uint8Array(128 * 1024));
  const p2 = buildPacket(0, new Uint8Array(128 * 1024));
  p1[8] = 0x33;
  p2[8] = 0x77;
  const batch = concatUint8Arrays([p1, p2]);
  const wasmSab = new SharedArrayBuffer(512 * 1024);
  new Uint8Array(wasmSab, 0, batch.byteLength).set(batch);

  const { sandbox, allocSizes } = createOomSandbox({ maxAllocBytes: 0 });
  vm.runInContext(WASM_IMPORTS_SRC, vm.createContext(sandbox), { filename: WASM_IMPORTS_PATH });
  const api = sandbox.PlayGta6LoaderWasmImports;

  const received = [];
  const imports = api.createHostImports({
    memory: wasmSab,
    fallbackChunkPool: fbPool,
    maxSingleSubmitBytes: 256 * 1024,
    wgpuSubmit: (view, meta) => {
      received.push({
        buf: meta && meta.cmdBuffer,
        bytes: new Uint8Array(view),
        recycle: Boolean(meta && meta.recycleBuffer),
      });
    },
  });

  allocSizes.length = 0;
  imports.env.host_wgpu_submit(0n, BigInt(batch.byteLength));
  assert.equal(allocSizes.length, 0, 'reusing pre-allocated <= 256 KiB fallback buffers must do 0 fresh allocs');
  assert.equal(received.length, 2);
  assert.equal(received[0].recycle, true);
  assert.equal(received[1].recycle, true);
  assert.deepEqual(concatUint8Arrays(received.map((r) => r.bytes)), batch);
  assert.equal(imports.getWgpuSubmitStats().fallbackPoolHits, 2);
  assert.equal(imports.getWgpuSubmitStats().droppedBytes, 0);

  // Unrecoverable indivisible packet with no SAB ring emits clear reason=no-sab-ring diagnostic.
  const hugeIndivisible = buildPacket(13, new Uint8Array(300 * 1024));
  new Uint8Array(wasmSab, 0, hugeIndivisible.byteLength).set(hugeIndivisible);
  const warnings = [];
  const imports2 = api.createHostImports({
    memory: wasmSab,
    report: (m) => warnings.push(m),
    wgpuSubmit: () => {},
  });
  imports2.env.host_wgpu_submit(0n, BigInt(hugeIndivisible.byteLength));
  assert.equal(imports2.getWgpuSubmitStats().droppedBytes, hugeIndivisible.byteLength);
  assert.ok(
    warnings.some((w) => w.includes('[wgpu-submit-oom] dropped') && w.includes('reason=no-sab-ring')),
    `expected clear reason=no-sab-ring diagnostic, got ${JSON.stringify(warnings)}`,
  );
});

// =============================================================================
// 6. Live web/loader.js coordinator <-> wgpu_worker <-> em-pthread SAB ring
//    handshake, drain-ring relay, FIRST_PRESENT, and device-lost shutdown
// =============================================================================

test('#2419/#663 loader.js coordinator attaches SAB gpuRing to wgpu_worker, propagates it to em-pthread on ringAttached, relays drain-ring, and shuts down ring on device-lost', () => {
  const coordWorkers = new Map();
  class MockWorker {
    constructor(script, opts) {
      this.script = script;
      this.opts = opts;
      this.posted = [];
      this.onmessage = null;
      this.onerror = null;
      this.listeners = new Map();
      coordWorkers.set(opts && opts.name ? opts.name : script, this);
    }
    postMessage(msg, transfer) {
      this.posted.push({ msg, transfer });
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    removeEventListener() {}
    terminate() {}
  }

  class MockPort {
    constructor() {
      this.peer = null;
      this.onmessage = null;
      this.closed = false;
    }
    postMessage(data) {
      if (this.closed || !this.peer || this.peer.closed) return;
      if (typeof this.peer.onmessage === 'function') {
        this.peer.onmessage({ data });
      }
    }
    close() {
      this.closed = true;
    }
  }
  class MockMessageChannel {
    constructor() {
      this.port1 = new MockPort();
      this.port2 = new MockPort();
      this.port1.peer = this.port2;
      this.port2.peer = this.port1;
    }
  }

  const progressLabels = [];
  class MockBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
    }
    postMessage(data) {
      if (this.name === 'game-progress' && data && data.label) {
        progressLabels.push(data.label);
      }
    }
    close() {}
  }

  const coordSelf = {
    name: '',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    MessageChannel: MockMessageChannel,
    BroadcastChannel: MockBroadcastChannel,
    onmessage: null,
    postMessage() {},
  };
  const coordSandbox = {
    self: coordSelf,
    globalThis: null,
    URL,
    BroadcastChannel: MockBroadcastChannel,
    MessageChannel: MockMessageChannel,
    Worker: MockWorker,
    indexedDB: null,
    Uint8Array,
    Int32Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    BigInt,
    TextEncoder,
    TextDecoder,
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
    Proxy,
    Reflect,
    JSON,
    setTimeout,
    clearTimeout,
    fetch: async () => ({ ok: false, status: 404 }),
    importScripts(scriptPath) {
      const resolved = path.resolve(REPO_ROOT, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), coordContext, { filename: resolved });
    },
  };
  coordSandbox.globalThis = coordSandbox;
  const coordContext = vm.createContext(coordSandbox);
  vm.runInContext(LOADER_SRC, coordContext, { filename: LOADER_PATH });

  // 1. Coordinator boots and posts attachRing with initialized SAB to gpuWorker.
  coordSelf.onmessage({
    data: { canvas: { id: 'c' }, width: 1280, height: 720, dataBase: '/data/', gpuRingCapacityBytes: 256 * 1024 },
  });
  const gpuWorker = coordWorkers.get('./workers/wgpu_worker.js');
  assert.ok(gpuWorker);
  const attachRingPost = gpuWorker.posted.find((p) => p.msg && p.msg.attachRing === true);
  assert.ok(attachRingPost && attachRingPost.msg.ringSab instanceof SharedArrayBuffer);
  const attachedRing = GpuRingBuffer.attach(attachRingPost.msg.ringSab);
  assert.equal(attachedRing.capacityBytes, 256 * 1024);

  // 2. Simulate wgpu_worker confirming ringAttached -> coordinator enables SAB ring for pthreads!
  gpuWorker.onmessage({ data: { ringAttached: true, capacityBytes: attachedRing.capacityBytes } });

  // 3. Spawn an em-pthread worker via coordinator proxy -> receives __playgta6_gpu_ring_sab + lock + txPort.
  const pthreadWorker = new coordSelf.Worker('./dist/runtime.js', { name: 'em-pthread-sab-test' });
  const bootMsg = pthreadWorker.posted[0].msg;
  assert.ok(bootMsg.__playgta6_tx_port);
  assert.equal(bootMsg.__playgta6_gpu_ring_sab, attachRingPost.msg.ringSab);
  assert.ok(bootMsg.__playgta6_gpu_ring_lock_sab instanceof SharedArrayBuffer);

  // 4. Wire pthread bootstrap and submit a Present frame -> goes through SAB ring with 0 cmdBuffer posts!
  const handle = wasmImports.bootstrapEmscriptenPthreadWorker({
    scope: { name: 'em-pthread-sab-test', WebAssembly: { Instance: WebAssembly.Instance } },
    importScriptsFn: () => {},
    BroadcastChannelCtor: MockBroadcastChannel,
    httpfsMailboxApi: null,
    txPort: bootMsg.__playgta6_tx_port,
    gpuRingSab: bootMsg.__playgta6_gpu_ring_sab,
    gpuRingLockSab: bootMsg.__playgta6_gpu_ring_lock_sab,
  });

  const frameBytes = new Uint8Array(loader.encodeTestFramePacket(0.2, 0.4, 0.6, 1.0));
  const wasmMem = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
  new Uint8Array(wasmMem.buffer, 64, frameBytes.byteLength).set(frameBytes);
  handle.hostImports.setMemory(wasmMem);

  handle.hostImports.env.host_wgpu_submit(64n, BigInt(frameBytes.byteLength));

  assert.equal(attachedRing.availableBytes(), frameBytes.byteLength);
  assert.equal(gpuWorker.posted.filter((p) => p.msg && p.msg.cmdBuffer instanceof ArrayBuffer).length, 0);
  assert.ok(
    gpuWorker.posted.some((p) => p.msg && p.msg.type === 'drain-ring'),
    'coordinator must relay drain-ring to gpuWorker',
  );
  assert.ok(
    progressLabels.includes('[boot] FIRST_PRESENT'),
    'coordinator must emit FIRST_PRESENT for SAB ring Present packet',
  );

  // 5. Device-lost message from gpuWorker shuts down SAB ring immediately!
  assert.equal(attachedRing.isShutdown, false);
  gpuWorker.onmessage({ data: { type: 'device-lost', reason: 'Adapter reset' } });
  assert.equal(attachedRing.isShutdown, true, 'device-lost must set RING_FLAG_SHUTDOWN on SAB ring');

  handle.cleanup();
});

// =============================================================================
// 7. Concurrent multi-pthread producer lock serialization across 2 worker threads
// =============================================================================

test('#2419/#663 two concurrent pthread producers sharing gpuRingLockSab stream 4 MiB total into 256 KiB SAB ring with 0 packet corruption', async () => {
  const init = loader.initGpuRingSab(256 * 1024);
  assert.ok(init);
  const perThreadPackets = 32;
  const payloadLen = 65528; // 64 KiB packet (8 + 65528 = 65536)
  const expectedPerThreadBytes = perThreadPackets * (8 + payloadLen);
  const expectedTotalBytes = expectedPerThreadBytes * 2;

  const consumerScript = `
    const { parentPort, workerData } = require('node:worker_threads');
    const { GpuRingBuffer } = require(workerData.gpuRingPath);
    const ring = GpuRingBuffer.attach(workerData.ringSab);
    let totalBytes = 0;
    let totalPackets = 0;
    let corruptPackets = 0;
    const seenFlags = { 1: 0, 2: 0 };
    const deadline = Date.now() + 15000;

    while (totalBytes < workerData.expectedTotalBytes && Date.now() < deadline) {
      if (ring.availableBytes() === 0) {
        ring.waitForData(4);
        continue;
      }
      ring.drainInto((view, meta) => {
        if (meta.payloadBytes !== workerData.payloadLen || (meta.flags !== 1 && meta.flags !== 2)) {
          corruptPackets += 1;
        } else {
          const b0 = view[meta.byteOffset + 8];
          const bLast = view[meta.byteOffset + meta.byteLength - 1];
          if (b0 !== meta.flags || bLast !== (meta.flags ^ 0xaa)) {
            corruptPackets += 1;
          }
          seenFlags[meta.flags] += 1;
        }
        totalBytes += meta.byteLength;
        totalPackets += 1;
      }, { directView: true, reuseResult: true });
    }
    parentPort.postMessage({ totalBytes, totalPackets, corruptPackets, seenFlags });
  `;

  const producerScript = `
    const { parentPort, workerData } = require('node:worker_threads');
    const api = require(workerData.wasmImportsPath);
    const pktLen = 8 + workerData.payloadLen;
    const totalLen = pktLen * workerData.packetCount;
    const wasmSab = new SharedArrayBuffer(totalLen);
    const u8 = new Uint8Array(wasmSab);
    const dv = new DataView(wasmSab);
    for (let i = 0; i < workerData.packetCount; i += 1) {
      const off = i * pktLen;
      dv.setUint16(off, 0, true);
      dv.setUint16(off + 2, workerData.tag, true);
      dv.setUint32(off + 4, workerData.payloadLen, true);
      u8[off + 8] = workerData.tag;
      u8[off + pktLen - 1] = workerData.tag ^ 0xaa;
    }
    const imports = api.createHostImports({
      memory: wasmSab,
      gpuRing: workerData.ringSab,
      gpuRingLockSab: workerData.lockSab,
      sabRingWaitStepMs: 4,
      sabRingWaitDeadlineMs: 10000,
    });
    // Submit as 4 bursts of 512 KiB each concurrently with the sibling thread.
    const burstBytes = (totalLen / 4) | 0;
    for (let b = 0; b < 4; b += 1) {
      imports.env.host_wgpu_submit(BigInt(b * burstBytes), BigInt(burstBytes));
    }
    parentPort.postMessage(imports.getWgpuSubmitStats());
  `;

  const consumer = new Worker(consumerScript, {
    eval: true,
    workerData: {
      gpuRingPath: GPU_RING_PATH,
      ringSab: init.sab,
      expectedTotalBytes,
      payloadLen,
    },
  });
  const p1 = new Worker(producerScript, {
    eval: true,
    workerData: {
      wasmImportsPath: WASM_IMPORTS_PATH,
      ringSab: init.sab,
      lockSab: init.lockSab,
      packetCount: perThreadPackets,
      payloadLen,
      tag: 1,
    },
  });
  const p2 = new Worker(producerScript, {
    eval: true,
    workerData: {
      wasmImportsPath: WASM_IMPORTS_PATH,
      ringSab: init.sab,
      lockSab: init.lockSab,
      packetCount: perThreadPackets,
      payloadLen,
      tag: 2,
    },
  });

  const [cRes, s1, s2] = await Promise.all([
    waitWorkerMessage(consumer),
    waitWorkerMessage(p1),
    waitWorkerMessage(p2),
  ]);
  await Promise.all([consumer.terminate(), p1.terminate(), p2.terminate()]);

  assert.equal(cRes.corruptPackets, 0, 'concurrent multi-pthread SAB submits must have 0 packet corruption');
  assert.equal(cRes.totalBytes, expectedTotalBytes);
  assert.equal(cRes.totalPackets, perThreadPackets * 2);
  assert.equal(cRes.seenFlags[1], perThreadPackets);
  assert.equal(cRes.seenFlags[2], perThreadPackets);
  assert.equal(s1.droppedBytes, 0);
  assert.equal(s2.droppedBytes, 0);
});
