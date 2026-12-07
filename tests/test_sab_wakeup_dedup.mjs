// #2419 R9 Task 5: SAB ring wakeup deduplication when RingDrainWaker (Atomics.waitAsync) is armed.
// Verifies atomic WAKER_ARMED_BIT coordination on header word 9 (padding[1], offset 36 — leaving
// word 8 / padding[0] untouched for DEVICE_RECOVERY_GEN #3147), redundant postMessage suppression
// in both loader_wasm_imports.js and loader.js, first-present milestone preservation, clean
// fallback when stopped or when Atomics.waitAsync is unavailable, and classic Worker UMD compat.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const ringDrainWakerMod = require('../web/workers/ring_drain_waker.js');
const { RingDrainWaker, armFor, isWakerArmed, WAKER_FLAGS_IDX, WAKER_ARMED_BIT } = ringDrainWakerMod;
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const LOADER_PATH = path.join(REPO_ROOT, 'web', 'loader.js');
const WAKER_PATH = path.join(REPO_ROOT, 'web', 'workers', 'ring_drain_waker.js');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitUntil(predicate, timeoutMs = 2000, stepMs = 5) {
  const deadline = Date.now() + timeoutMs;
  while (!predicate() && Date.now() < deadline) {
    await sleep(stepMs);
  }
}

function loadBareLoaderJs() {
  const sandbox = {
    console: { log() {}, warn() {}, error() {}, info() {} },
    ArrayBuffer, Uint8Array, Int32Array, Uint32Array, Float32Array, Float64Array,
    BigInt64Array, BigUint64Array, DataView, SharedArrayBuffer, Atomics, BigInt,
    TextEncoder, TextDecoder, URL, URLSearchParams, Map, Set, WeakMap, Promise,
    Error, RangeError, TypeError, Date, Math, JSON, Number, String, Object, Array,
    Symbol, Reflect, WebAssembly, setTimeout, clearTimeout, queueMicrotask,
  };
  sandbox.globalThis = sandbox;
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), vm.createContext(sandbox), {
    filename: LOADER_PATH,
  });
  return sandbox.PlayGta6Loader;
}

const bareLoaderJs = loadBareLoaderJs();

function makePacket(opcode, payloadBytes = 8, tag = 1) {
  const buf = new Uint8Array(8 + payloadBytes);
  const dv = new DataView(buf.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, payloadBytes, true);
  if (payloadBytes > 0) buf[8] = tag & 0xff;
  return buf;
}

function makePresentPacket() {
  // Opcode 7 = Present (docs/gpu_commands.md)
  return makePacket(7, 0);
}

function makeNonPresentBatch(count = 1, payloadBytes = 8) {
  const pktLen = 8 + payloadBytes;
  const out = new Uint8Array(pktLen * count);
  for (let i = 0; i < count; i += 1) {
    out.set(makePacket(1, payloadBytes, i + 1), i * pktLen);
  }
  return out;
}

test('WAKER_FLAGS_IDX uses header word 9 (offset 36), leaving word 8 (DEVICE_RECOVERY_GEN) untouched', () => {
  assert.equal(WAKER_FLAGS_IDX, 9);
  assert.equal(WAKER_ARMED_BIT, 1);

  const ring = GpuRingBuffer.create(64 * 1024);
  const canaryWord8 = 0x12345678;
  const otherFlagBits = 0x2a; // upper bits in word 9 should be preserved by Atomics.or/and
  Atomics.store(ring.headerI32, 8, canaryWord8);
  Atomics.store(ring.headerI32, WAKER_FLAGS_IDX, otherFlagBits);

  const processor = { ring, _destroyed: false, _drainSlicer: null };
  const waker = new RingDrainWaker(processor, () => ring.drainTo(() => {}), { watchdogMs: 5000 });
  assert.equal(isWakerArmed(ring), false);
  assert.equal(waker.isArmed, false);

  assert.equal(waker.start(), true);
  assert.equal(Atomics.load(ring.headerI32, 8), canaryWord8, 'word 8 must not be modified');
  assert.equal(Atomics.load(ring.headerI32, WAKER_FLAGS_IDX), otherFlagBits | WAKER_ARMED_BIT);
  assert.equal(isWakerArmed(ring), true);
  assert.equal(waker.isArmed, true);

  waker.stop();
  assert.equal(Atomics.load(ring.headerI32, 8), canaryWord8, 'word 8 must remain untouched on stop');
  assert.equal(Atomics.load(ring.headerI32, WAKER_FLAGS_IDX), otherFlagBits, 'stop must clear only WAKER_ARMED_BIT');
  assert.equal(isWakerArmed(ring), false);
  assert.equal(waker.isArmed, false);
});

test('ring switch, processor destroy, and ring shutdown cleanly clear WAKER_ARMED_BIT', async () => {
  const ring1 = GpuRingBuffer.create(64 * 1024);
  const ring2 = GpuRingBuffer.create(64 * 1024);
  const processor = { ring: ring1, _destroyed: false, _drainSlicer: null };
  const waker = armFor(processor, () => processor.ring.drainTo(() => {}), { watchdogMs: 5000 });

  assert.equal(isWakerArmed(ring1), true);
  assert.equal(isWakerArmed(ring2), false);

  // Switch to ring2 and shutdown ring1 so its pending wait resolves immediately.
  processor.ring = ring2;
  ring1.shutdown();
  await waitUntil(() => !isWakerArmed(ring1) && isWakerArmed(ring2));

  assert.equal(isWakerArmed(ring1), false, 'old ring must have armed bit cleared after switch');
  assert.equal(isWakerArmed(ring2), true, 'new ring must have armed bit set');

  // Destroy processor and trigger wake on ring2.
  processor._destroyed = true;
  ring2.writePacket(1, 0, new Uint8Array(8), true);
  await waitUntil(() => !isWakerArmed(ring2));
  assert.equal(isWakerArmed(ring2), false, 'destroyed processor must clear armed bit');
});

for (const [label, createHostImports] of [
  ['loader_wasm_imports.js', wasmImports.createHostImports],
  ['loader.js', bareLoaderJs.createHostImports],
]) {
  test(`${label}: armed RingDrainWaker suppresses redundant pokeDrain calls while updating notifySeq and draining`, async () => {
    const ring = GpuRingBuffer.create(64 * 1024);
    const memory = new SharedArrayBuffer(4096);
    const heap = new Uint8Array(memory);
    const batch = makeNonPresentBatch(1, 8);
    heap.set(batch, 0);

    const pokes = [];
    const imports = createHostImports({
      memory,
      gpuRing: ring,
      log: () => {},
      report: () => {},
      onSabRingDrainNeeded: (meta) => {
        pokes.push({ hasPresent: meta.hasPresent, bytesWritten: meta.bytesWritten });
      },
    });

    // Before arming RingDrainWaker: fallback pokeDrain MUST fire.
    const seq0 = ring.notifySeq;
    imports.env.host_wgpu_submit(0n, BigInt(batch.byteLength));
    assert.equal(pokes.length, 1, 'unarmed ring must invoke pokeDrain');
    assert.equal(ring.notifySeq, seq0 + 1, 'notifySeq must still increment');
    ring.drainTo(() => {});

    // Arm RingDrainWaker on the SAB ring.
    let drainedPackets = 0;
    const processor = { ring, _destroyed: false, _drainSlicer: null };
    const waker = armFor(processor, () => {
      ring.drainBatch(256, () => {
        drainedPackets += 1;
      });
    }, { watchdogMs: 5000 });
    assert.equal(isWakerArmed(ring), true);

    try {
      // Submit 10 non-present batches while waker is armed: zero redundant pokes, notifySeq += 10.
      const seqBeforeArmed = ring.notifySeq;
      for (let i = 0; i < 10; i += 1) {
        imports.env.host_wgpu_submit(0n, BigInt(batch.byteLength));
      }
      assert.equal(ring.notifySeq, seqBeforeArmed + 10, 'every submit must still bump notifySeq');
      assert.equal(pokes.length, 1, 'armed waker must suppress redundant pokeDrain postMessages');
      assert.equal(imports.getWgpuSubmitStats().sabRingDrainPokesSkipped, 10);

      await waitUntil(() => drainedPackets === 10 && ring.availableBytes() === 0);
      assert.equal(drainedPackets, 10, 'RingDrainWaker must drain all 10 packets via Atomics.waitAsync');
      assert.equal(ring.availableBytes(), 0);

      // First-present milestone MUST still force a pokeDrain(hasPresent=true) even while armed.
      const presentBatch = makePresentPacket();
      heap.set(presentBatch, 256);
      imports.env.host_wgpu_submit(256n, BigInt(presentBatch.byteLength));
      assert.equal(pokes.length, 2, 'first-present milestone must force a pokeDrain');
      assert.equal(pokes[1].hasPresent, true);

      // Subsequent Present frames MUST skip redundant pokeDrain while armed.
      imports.env.host_wgpu_submit(256n, BigInt(presentBatch.byteLength));
      imports.env.host_wgpu_submit(256n, BigInt(presentBatch.byteLength));
      assert.equal(pokes.length, 2, 'subsequent presents must suppress redundant pokeDrain');
      assert.equal(imports.getWgpuSubmitStats().sabRingDrainPokesSkipped, 12);

      await waitUntil(() => drainedPackets === 13 && ring.availableBytes() === 0);
      assert.equal(drainedPackets, 13);
      assert.equal(ring.availableBytes(), 0);

      // Stopping RingDrainWaker clears WAKER_ARMED_BIT and restores pokeDrain fallback.
      waker.stop();
      assert.equal(isWakerArmed(ring), false);
      imports.env.host_wgpu_submit(0n, BigInt(batch.byteLength));
      assert.equal(pokes.length, 3, 'stopped waker must fall back to pokeDrain');
      assert.equal(pokes[2].hasPresent, false);
    } finally {
      waker.stop();
    }
  });

  test(`${label}: streaming batches (> ringCap/2) suppress per-group pokes when armed, except first-present`, async () => {
    const ring = GpuRingBuffer.create(2048); // tgtCap = 1024
    const memory = new SharedArrayBuffer(4096);
    const heap = new Uint8Array(memory);
    // 100 packets * 16 bytes = 1600 bytes (> 1024 tgtCap, <= 2048 ringCap) -> enters streaming path.
    const streamBatch = makeNonPresentBatch(100, 8);
    heap.set(streamBatch, 0);

    const pokes = [];
    const imports = createHostImports({
      memory,
      gpuRing: ring,
      log: () => {},
      report: () => {},
      onSabRingDrainNeeded: (meta) => {
        pokes.push({ hasPresent: meta.hasPresent, bytesWritten: meta.bytesWritten });
      },
    });

    // Arm waker (drain empties ring when notified).
    const processor = { ring, _destroyed: false, _drainSlicer: null };
    const waker = armFor(processor, () => ring.drainTo(() => {}), { watchdogMs: 5000 });
    assert.equal(isWakerArmed(ring), true);

    try {
      // Write a 1200-byte batch (> tgtCap 1024, fits in 2048 so we prefill 1024 bytes after making
      // space synchronously via a custom drain-on-freeBytes mock? Simpler: write 1200 bytes while
      // freeBytes is 1536 -> hasImmediateSpace is true, wait: we want streaming path without blocking!)
      // Use a ring wrapper that delegates to the real SAB ring and drains when space is low.
      const streamingRing = {
        capacityBytes: ring.capacityBytes,
        headerI32: ring.headerI32,
        headerU32: ring.headerU32,
        freeBytes() {
          // Force streaming path by advertising <= tgtCap free bytes on the initial check.
          return Math.min(ring.freeBytes(), 1024);
        },
        availableBytes: () => ring.availableBytes(),
        writeBytes: (slice) => ring.writeBytes(slice),
      };
      imports.setGpuRing(streamingRing);

      // Streaming batch with no Present: zero pokes while armed.
      imports.env.host_wgpu_submit(0n, BigInt(streamBatch.byteLength));
      assert.equal(pokes.length, 0, 'streaming non-present batch must suppress all per-group pokes');
      assert.ok(imports.getWgpuSubmitStats().sabRingDrainPokesSkipped >= 2);
      ring.drainTo(() => {});

      // Streaming batch containing first Present: exactly ONE forced poke with hasPresent=true.
      const batchWithPresent = new Uint8Array(streamBatch.byteLength + 8);
      batchWithPresent.set(streamBatch, 0);
      batchWithPresent.set(makePresentPacket(), streamBatch.byteLength);
      heap.set(batchWithPresent, 0);
      imports.env.host_wgpu_submit(0n, BigInt(batchWithPresent.byteLength));
      assert.equal(pokes.length, 1, 'streaming batch with first Present must force exactly 1 poke');
      assert.equal(pokes[0].hasPresent, true);
      ring.drainTo(() => {});

      // Second streaming batch with Present (no longer first present): zero additional pokes.
      imports.env.host_wgpu_submit(0n, BigInt(batchWithPresent.byteLength));
      assert.equal(pokes.length, 1, 'subsequent streaming batch with Present must suppress pokes');
      ring.drainTo(() => {});
    } finally {
      waker.stop();
    }
  });
}

test('em-pthread bootstrap skips redundant txPort wgpu-ring-drain messages when RingDrainWaker is armed', async () => {
  const init = wasmImports.initGpuRingSab(64 * 1024);
  assert.ok(init && init.sab instanceof SharedArrayBuffer);
  const consumerRing = GpuRingBuffer.attach(init.sab);

  const memory = new SharedArrayBuffer(4096);
  const heap = new Uint8Array(memory);
  const nonPresent = makeNonPresentBatch(1, 8);
  const present = makePresentPacket();
  heap.set(nonPresent, 0);
  heap.set(present, 128);

  const listeners = new Map();
  const scope = {
    name: 'em-pthread',
    WebAssembly: { Instance: WebAssembly.Instance },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener() {},
    postMessage() {},
  };

  const boot = wasmImports.bootstrapEmscriptenPthreadWorker({
    scope,
    importScriptsFn: () => {},
    BroadcastChannelCtor: null,
    httpfsMailboxApi: null,
    gpuRingSab: init.sab,
    gpuRingLockSab: init.lockSab,
  });
  boot.hostImports.setMemory(memory);

  const txMessages = [];
  for (const fn of listeners.get('message') || []) {
    fn({
      data: {
        __playgta6_tx_port: {
          postMessage(msg) {
            txMessages.push(msg);
          },
          close() {},
        },
        __playgta6_gpu_ring_sab: init.sab,
        __playgta6_gpu_ring_lock_sab: init.lockSab,
      },
      stopImmediatePropagation() {},
    });
  }

  let drained = 0;
  const processor = { ring: consumerRing, _destroyed: false, _drainSlicer: null };
  const waker = armFor(processor, () => {
    consumerRing.drainBatch(256, () => {
      drained += 1;
    });
  }, { watchdogMs: 5000 });
  assert.equal(isWakerArmed(consumerRing), true);

  try {
    const seqBefore = consumerRing.notifySeq;
    for (let i = 0; i < 5; i += 1) {
      boot.hostImports.env.host_wgpu_submit(0n, BigInt(nonPresent.byteLength));
    }
    assert.equal(consumerRing.notifySeq, seqBefore + 5);
    assert.equal(
      txMessages.filter((m) => m && m.type === 'wgpu-ring-drain').length,
      0,
      'armed waker must suppress all redundant pthread wgpu-ring-drain messages',
    );

    await waitUntil(() => drained === 5 && consumerRing.availableBytes() === 0);
    assert.equal(drained, 5);
    assert.equal(consumerRing.availableBytes(), 0);

    // First Present still notifies coordinator via txPort with hasPresent: true.
    boot.hostImports.env.host_wgpu_submit(128n, BigInt(present.byteLength));
    let drainMsgs = txMessages.filter((m) => m && m.type === 'wgpu-ring-drain');
    assert.equal(drainMsgs.length, 1);
    assert.equal(drainMsgs[0].hasPresent, true);

    // Second Present is deduplicated.
    boot.hostImports.env.host_wgpu_submit(128n, BigInt(present.byteLength));
    drainMsgs = txMessages.filter((m) => m && m.type === 'wgpu-ring-drain');
    assert.equal(drainMsgs.length, 1);

    // Disarm waker -> txPort receives fallback wgpu-ring-drain again.
    waker.stop();
    assert.equal(isWakerArmed(consumerRing), false);
    boot.hostImports.env.host_wgpu_submit(0n, BigInt(nonPresent.byteLength));
    drainMsgs = txMessages.filter((m) => m && m.type === 'wgpu-ring-drain');
    assert.equal(drainMsgs.length, 2);
    assert.equal(drainMsgs[1].hasPresent, undefined);
  } finally {
    waker.stop();
    boot.cleanup();
  }
});

test('write landing during drain() wakes immediately via seqBeforeDrain without waiting for watchdogMs', async () => {
  const ring = GpuRingBuffer.create(64 * 1024);
  let drainedCount = 0;
  let injectedDuringDrain = false;
  const processor = { ring, _destroyed: false, _drainSlicer: null };
  const waker = armFor(
    processor,
    () => {
      ring.drainTo(() => {
        drainedCount += 1;
      });
      // Simulate a concurrent producer writing right after drainRing() observed an empty ring
      // (skipping postMessage because WAKER_ARMED_BIT is set).
      if (!injectedDuringDrain) {
        injectedDuringDrain = true;
        ring.writePacket(1, 0, new Uint8Array(8), true);
      }
    },
    { watchdogMs: 5000 },
  );

  try {
    ring.writePacket(1, 0, new Uint8Array(8), true);
    await waitUntil(() => drainedCount === 2 && ring.availableBytes() === 0, 2000);
    assert.equal(drainedCount, 2, 'second packet written during drain must be drained immediately');
    assert.equal(ring.availableBytes(), 0);
    assert.equal(waker.stats.watchdogDrains, 0, 'must not wait for 5s watchdog');
  } finally {
    waker.stop();
  }
});

test('unsupported Atomics.waitAsync leaves WAKER_ARMED_BIT=0 and falls back to pokeDrain', () => {
  const noWaitAsyncAtomics = {
    load: Atomics.load.bind(Atomics),
    store: Atomics.store.bind(Atomics),
    add: Atomics.add.bind(Atomics),
    or: Atomics.or.bind(Atomics),
    and: Atomics.and.bind(Atomics),
    notify: Atomics.notify.bind(Atomics),
    compareExchange: Atomics.compareExchange.bind(Atomics),
    // waitAsync intentionally omitted
  };
  const sandbox = {
    Int32Array,
    Uint32Array,
    SharedArrayBuffer,
    Atomics: noWaitAsyncAtomics,
    Promise,
    Number,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInContext(fs.readFileSync(WAKER_PATH, 'utf8'), vm.createContext(sandbox), {
    filename: WAKER_PATH,
  });

  const api = sandbox.PlayGta6RingDrainWaker;
  const ring = GpuRingBuffer.create(64 * 1024);
  const processor = { ring, _destroyed: false, _drainSlicer: null };

  assert.equal(api.armFor(processor, () => {}), null, 'armFor must return null without waitAsync');
  const waker = new api.RingDrainWaker(processor, () => {});
  assert.equal(waker.arm(), false, 'arm() must return false without waitAsync');
  assert.equal(Atomics.load(ring.headerI32, WAKER_FLAGS_IDX), 0, 'flag must stay 0');
  assert.equal(api.isWakerArmed(ring), false);

  const memory = new SharedArrayBuffer(256);
  new Uint8Array(memory).set(makeNonPresentBatch(1, 8), 0);
  let pokeCount = 0;
  const imports = wasmImports.createHostImports({
    memory,
    gpuRing: ring,
    log: () => {},
    report: () => {},
    onSabRingDrainNeeded: () => {
      pokeCount += 1;
    },
  });
  imports.env.host_wgpu_submit(0n, 16n);
  assert.equal(pokeCount, 1, 'producer must fall back to pokeDrain when waitAsync is unavailable');
});

test('dual classic Web Worker (importScripts -> globalThis.PlayGta6RingDrainWaker) + Node CommonJS compat', () => {
  // Node CommonJS surface
  assert.equal(typeof ringDrainWakerMod.RingDrainWaker, 'function');
  assert.equal(typeof ringDrainWakerMod.armFor, 'function');
  assert.equal(typeof ringDrainWakerMod.isWakerArmed, 'function');
  assert.equal(ringDrainWakerMod.WAKER_FLAGS_IDX, 9);
  assert.equal(ringDrainWakerMod.WAKER_ARMED_BIT, 1);

  // Classic Web Worker global scope (no module/exports)
  const workerScope = {
    Int32Array,
    Uint32Array,
    SharedArrayBuffer,
    Atomics,
    Promise,
    Number,
  };
  workerScope.globalThis = workerScope;
  workerScope.self = workerScope;
  vm.runInContext(fs.readFileSync(WAKER_PATH, 'utf8'), vm.createContext(workerScope), {
    filename: WAKER_PATH,
  });

  const umdApi = workerScope.PlayGta6RingDrainWaker;
  assert.ok(umdApi && typeof umdApi === 'object', 'classic worker must publish globalThis.PlayGta6RingDrainWaker');
  assert.equal(typeof umdApi.RingDrainWaker, 'function');
  assert.equal(typeof umdApi.armFor, 'function');
  assert.equal(typeof umdApi.isWakerArmed, 'function');
  assert.equal(umdApi.WAKER_FLAGS_IDX, 9);
  assert.equal(umdApi.WAKER_ARMED_BIT, 1);

  const ring = GpuRingBuffer.create(64 * 1024);
  const processor = { ring, _destroyed: false, _drainSlicer: null };
  const waker = umdApi.armFor(processor, () => ring.drainTo(() => {}), { watchdogMs: 5000 });
  assert.ok(waker instanceof umdApi.RingDrainWaker);
  assert.equal(umdApi.isWakerArmed(ring), true);
  assert.equal(isWakerArmed(ring), true);
  waker.stop();
  assert.equal(umdApi.isWakerArmed(ring), false);
});
