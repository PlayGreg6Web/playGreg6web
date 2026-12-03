import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

// #2419: a SAB-ring backpressure time-out used to hand the rest of a batch to the postMessage fallback,
// which is not ordered with the ring. The next batch went back on the ring and reached the GPU worker
// first: at world load the worker stalls 1-4 s on pipeline compiles, so a CreateBindGroup2 / SetPipeline
// arrived before the CreateBindGroupLayout / CreateRenderPipeline2 it needs ("unknown bind group layout",
// then "SetBindGroup2: unknown bind group"). The default deadline now outlasts those stalls.

const require = createRequire(import.meta.url);
const wasmImports = require('../web/workers/loader_wasm_imports.js');

const REPO_ROOT = path.resolve(import.meta.dirname, '..');
const LOADER_PATH = path.join(REPO_ROOT, 'web', 'loader.js');

// loader.js keeps its own createHostImports copy: browser pthreads bootstrap from loader.js and never
// import loader_wasm_imports.js. Loaded bare, without that module, it exports that copy.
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

// A ring whose consumer (the GPU worker) is stalled until `stallUntilMs` on a fake clock; every wait step
// advances the clock. Batches written to it land in `order`.
function stalledRing(clock, stallUntilMs, capacityBytes = 4096) {
  let used = capacityBytes;  // full until the stall ends
  const order = [];
  return {
    order,
    capacityBytes,
    freeBytes() {
      if (clock.now >= stallUntilMs) used = 0;
      return capacityBytes - used;
    },
    waitForSpace(required, stepMs) {
      clock.now += stepMs;
      return this.freeBytes() >= required ? 'ok' : 'timed-out';
    },
    writeBytes(slice) {
      if (this.freeBytes() < slice.byteLength) return false;
      used += slice.byteLength;
      order.push({ via: 'ring', tag: slice[8] });
      return true;
    },
  };
}

function packet(tag) {
  const out = new Uint8Array(16);
  out[0] = 1;  // opcode
  out[4] = 8;  // payload bytes
  out[8] = tag;
  return out;
}

function submitTwoBatches(createHostImports, deadlineMs) {
  const clock = { now: 0 };
  const ring = stalledRing(clock, 2500);  // a 2.5 s compile stall with a full ring
  const logs = [];
  const memory = new SharedArrayBuffer(64);
  const heap = new Uint8Array(memory);
  heap.set(packet(1), 0);   // e.g. CreateBindGroupLayout
  heap.set(packet(2), 32);  // e.g. CreateBindGroup2 naming it
  const imports = createHostImports({
    memory,
    gpuRing: ring,
    nowFn: () => clock.now,
    sabRingWaitStepMs: 4,
    ...(deadlineMs !== undefined ? { sabRingWaitDeadlineMs: deadlineMs } : {}),
    log: (msg) => logs.push(msg),
    report: () => {},
    wgpuSubmit: (bytes) => ring.order.push({ via: 'postMessage', tag: new Uint8Array(bytes)[8] }),
  });
  imports.env.host_wgpu_submit(0n, 16n);
  // The worker handles postMessage batches only after the ring bytes already queued: the next batch
  // goes ahead of a fallback batch.
  imports.env.host_wgpu_submit(32n, 16n);
  return { order: ring.order, stats: imports.getWgpuSubmitStats(), logs };
}

for (const [name, createHostImports] of [
  ['loader_wasm_imports.js', wasmImports.createHostImports],
  ['loader.js', loaderJsCreateHostImports()],
]) {
  test(`#2419 ${name}: a 2.5 s worker stall keeps both batches on the ring, in order`, () => {
    const { order, stats, logs } = submitTwoBatches(createHostImports);
    assert.deepEqual(order, [{ via: 'ring', tag: 1 }, { via: 'ring', tag: 2 }]);
    assert.equal(stats.sabRingBackpressureTimeouts, 0);
    assert.equal(stats.sabRingLongWaits, 1);
    assert.equal(logs.length, 1);
    assert.match(logs[0], /SAB ring backpressure wait \d+ ms \(long wait 1\), batch kept on the ring/);
  });

  test(`#2419 ${name}: a deadline shorter than the stall still falls back for liveness and logs it`, () => {
    const { order, stats, logs } = submitTwoBatches(createHostImports, 2000);  // the old default
    assert.equal(order[0].via, 'postMessage');
    assert.equal(order[0].tag, 1);
    assert.equal(stats.sabRingBackpressureTimeouts >= 1, true);
    assert.match(logs[0], /time-out after \d+ ms: 16 bytes go by postMessage, out of ring order/);
  });
}
