import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const {
  KIND_RENDER,
  KIND_COMPUTE,
  KIND_MODULE,
  KIND_BGL,
  KIND_LAYOUT,
  hashDescriptor,
  encodeWarmList,
  encodeWarmListAsync,
  decodeWarmList,
  canonicalJson,
  PipelineWarmList,
  packPrewarmUrl,
  createWorkerAttacher,
} = require('../web/workers/pipeline_warm_list.js');
const zlib = require('node:zlib');

// Minimal GPUDevice double: create* return tagged objects; *Async resolve when `release()` is called.
function makeDevice() {
  const pending = [];
  const calls = { pipelines: 0, modules: 0, order: [] };
  const scopes = [];
  const proto = {
    createShaderModule(desc) {
      calls.modules += 1;
      return { kind: 'module', code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'bgl', desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'layout', desc };
    },
    createRenderPipeline(desc) {
      calls.pipelines += 1;
      return { kind: 'render', desc };
    },
    createComputePipeline(desc) {
      calls.pipelines += 1;
      return { kind: 'compute', desc };
    },
    createRenderPipelineAsync(desc) {
      calls.pipelines += 1;
      calls.order.push('render');
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'render', desc })));
    },
    createComputePipelineAsync(desc) {
      calls.pipelines += 1;
      calls.order.push('compute');
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'compute', desc })));
    },
    pushErrorScope(filter) {
      scopes.push(filter);
    },
    popErrorScope() {
      scopes.pop();
      return Promise.resolve(null);
    },
  };
  const device = Object.create(proto);
  return {
    device,
    calls,
    pending,
    scopes,
    release(n = Infinity) {
      let k = 0;
      while (pending.length > 0 && k < n) {
        pending.shift()();
        k += 1;
      }
    },
  };
}

function makeClock() {
  let now = 0;
  let fires = 0;
  const timers = [];
  return {
    now: () => now,
    activeCount: () => timers.length,
    get fires() {
      return fires;
    },
    setTimeout(fn, ms) {
      const t = { at: now + ms, fn };
      timers.push(t);
      return t;
    },
    clearTimeout(t) {
      const i = timers.indexOf(t);
      if (i >= 0) timers.splice(i, 1);
    },
    async advance(ms) {
      const end = now + ms;
      for (;;) {
        await new Promise((r) => setImmediate(r));
        timers.sort((a, b) => a.at - b.at);
        if (timers.length === 0 || timers[0].at > end) break;
        const t = timers.shift();
        now = Math.max(now, t.at);
        fires += 1;
        t.fn();
      }
      now = end;
      await new Promise((r) => setImmediate(r));
    },
  };
}

// The executor's sequence for one render and one compute pipeline (explicit layouts) plus an auto one.
function createTitlePipelines(device, codeSuffix = '') {
  const vs = device.createShaderModule({ code: `@vertex fn main() {}${codeSuffix}`, label: 'vs' });
  const fs = device.createShaderModule({ code: `@fragment fn main() {}${codeSuffix}` });
  const cs = device.createShaderModule({ code: `@compute fn main() {}${codeSuffix}` });
  const bgl = device.createBindGroupLayout({
    label: 'bgl',
    entries: [{ binding: 0, visibility: 4, buffer: { type: 'storage' } }],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const render = device.createRenderPipelineAsync({
    label: 'title-render',
    layout,
    vertex: { module: vs, entryPoint: 'main', buffers: [undefined, { arrayStride: 16, attributes: [] }] },
    fragment: { module: fs, entryPoint: 'main', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const compute = device.createComputePipelineAsync({ layout, compute: { module: cs, entryPoint: 'main' } });
  device.createRenderPipeline({ layout: 'auto', vertex: { module: vs, entryPoint: 'main' } });
  return { render, compute };
}

function recordList() {
  const clock = makeClock();
  const gpu = makeDevice();
  const warm = new PipelineWarmList({ store: null, logger: null, now: clock.now, setTimeout: () => null });
  assert.equal(warm.instrumentDevice(gpu.device), true);
  createTitlePipelines(gpu.device);
  gpu.release();
  const built = warm.buildWarmList();
  return { warm, built, bytes: encodeWarmList(built.entries) };
}

test('canonicalJson sorts keys, drops labels and rejects unknown objects', () => {
  assert.equal(canonicalJson({ b: 1, a: [undefined, 'x'], label: 'z' }, null), '{"a":[null,"x"],"b":1}');
  assert.throws(() => canonicalJson({ m: new Map() }, null));
});

test('records explicit and layout:auto pipelines with their modules and layouts; round-trips the PG6W list', () => {
  const { warm, built, bytes } = recordList();
  assert.equal(built.pipelines, 3);
  assert.equal(warm.stats.recorded, 3);
  assert.equal(warm.stats.unrecordedAuto, 0);
  const kinds = built.entries.map((e) => e.kind);
  assert.deepEqual(
    kinds.sort(),
    [KIND_RENDER, KIND_RENDER, KIND_COMPUTE, KIND_MODULE, KIND_MODULE, KIND_MODULE, KIND_BGL, KIND_LAYOUT].sort()
  );
  assert.equal(String.fromCharCode(...bytes.subarray(0, 4)), 'PG6W');
  const parsed = decodeWarmList(bytes);
  assert.equal(parsed.ok, true);
  assert.deepEqual(parsed.entries, built.entries.map((e) => ({ ...e, age: e.age })));
  // Opting out of layout:'auto' recording keeps backward-compatible unrecordedAuto accounting.
  const gpuOptOut = makeDevice();
  const warmOptOut = new PipelineWarmList({ store: null, logger: null, recordAutoLayout: false, setTimeout: () => null });
  warmOptOut.instrumentDevice(gpuOptOut.device);
  createTitlePipelines(gpuOptOut.device);
  gpuOptOut.release();
  assert.equal(warmOptOut.stats.recorded, 2);
  assert.equal(warmOptOut.stats.unrecordedAuto, 1);
  warmOptOut.destroy();
  // A native list version is refused.
  const native = new Uint8Array(bytes);
  new DataView(native.buffer).setUint32(4, 2, true);
  assert.equal(decodeWarmList(native).ok, false);
});

test('prewarms a loaded list with <= maxInFlight builds, pauses while the title compiles, counts hits', async () => {
  const { bytes } = recordList();
  const clock = makeClock();
  const gpu = makeDevice();
  let titleBusy = false;
  const warm = new PipelineWarmList({
    store: { load: async () => bytes, save: async () => {} },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    maxInFlight: 1,
    startDelayMs: 100,
    isTitleBusy: () => titleBusy,
  });
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  await clock.advance(50);
  assert.equal(warm.stats.loaded, 3);
  assert.equal(gpu.calls.pipelines, 0, 'nothing before startDelayMs');

  titleBusy = true;
  await clock.advance(500);
  assert.equal(gpu.calls.pipelines, 0, 'paused while the title has compiles');

  titleBusy = false;
  await clock.advance(200);
  assert.equal(gpu.calls.pipelines, 1, 'one build in flight at a time');
  assert.equal(gpu.calls.modules, 2, 'modules of the first entry only');
  assert.equal(gpu.scopes.length, 0, 'error scope popped');
  gpu.release();
  await clock.advance(200);
  assert.equal(gpu.calls.pipelines, 2);
  gpu.release();
  await clock.advance(200);
  assert.equal(gpu.calls.pipelines, 3);
  gpu.release();
  await clock.advance(200);
  assert.equal(warm.stats.prewarmed, 3);
  assert.equal(warm.getStats().held, 3);
  assert.equal(warm.stats.recorded, 0, 'prewarm builds are not recorded as title pipelines');

  // The title now creates the same descriptors (new module objects, same WGSL): all 3 hit without calling Dawn again.
  createTitlePipelines(gpu.device);
  assert.equal(warm.stats.hits, 3);
  assert.equal(gpu.calls.pipelines, 3, 'prewarmed pipelines returned directly without re-invoking Dawn');
  assert.equal(warm.getStats().held, 3, 'built cache retained for duplicate PSO IDs until device loss/destroy');
  gpu.release();
  warm.destroy();
  assert.equal(warm.getStats().held, 0, 'built cache cleared on destroy');
});

test('unreached loaded entries age and drop out; opt-out leaves the device untouched', () => {
  const { bytes } = recordList();
  const warm = new PipelineWarmList({ store: null, logger: null, maxAge: 1, setTimeout: () => null });
  assert.equal(warm.loadWarmList(bytes), 3);
  const once = warm.buildWarmList();
  assert.equal(once.pipelines, 3);
  assert.ok(once.entries.filter((e) => e.kind <= KIND_COMPUTE).every((e) => e.age === 1));
  const next = new PipelineWarmList({ store: null, logger: null, maxAge: 1, setTimeout: () => null });
  next.loadWarmList(encodeWarmList(once.entries));
  assert.equal(next.buildWarmList().pipelines, 0);

  const gpu = makeDevice();
  const off = new PipelineWarmList({ enabled: false, store: null, logger: null });
  assert.equal(off.instrumentDevice(gpu.device), false);
  assert.equal(Object.prototype.hasOwnProperty.call(gpu.device, 'createShaderModule'), false);
});

test('hashDescriptor is order-independent, type-distinct, and hot create paths never invoke JSON.stringify', () => {
  // Order independence, label dropping, undefined/null equivalence, -0 normalization, non-finite -> null.
  const h1 = hashDescriptor('0', { b: 1, a: [undefined, 'x', -0, NaN], label: 'first', skip: undefined }, null);
  const h2 = hashDescriptor('0', { a: [null, 'x', 0, Infinity], b: 1, label: 'second' }, null);
  assert.equal(h1, h2);
  assert.match(h1, /^[0-9a-f]{16}$/);

  // Key-value swaps and primitive types produce distinct hashes.
  assert.notEqual(hashDescriptor('0', { a: 1, b: 2 }, null), hashDescriptor('0', { a: 2, b: 1 }, null));
  assert.notEqual(hashDescriptor('0', 0, null), hashDescriptor('0', '0', null));
  assert.notEqual(hashDescriptor('0', false, null), hashDescriptor('0', null, null));
  assert.notEqual(hashDescriptor('0', [], null), hashDescriptor('0', {}, null));
  assert.throws(() => hashDescriptor('0', { m: new Map() }, null), /unrecordable/);

  // Verify zero JSON.stringify calls on hot shader/BGL/layout/pipeline create paths (first-time AND hits).
  const gpu = makeDevice();
  const clock = makeClock();
  const warm = new PipelineWarmList({ store: null, logger: null, now: clock.now, setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout });
  warm.instrumentDevice(gpu.device);

  const origStringify = JSON.stringify;
  let stringifyCalls = 0;
  JSON.stringify = function spyStringify(...args) {
    stringifyCalls += 1;
    return origStringify.apply(this, args);
  };
  let bglDesc;
  let pipeDesc;
  try {
    const vs = gpu.device.createShaderModule({ code: '@vertex fn main() {}' });
    const fs = gpu.device.createShaderModule({ code: '@fragment fn main() {}' });
    bglDesc = { entries: [{ binding: 0, visibility: 4, buffer: { type: 'storage' } }] };
    const bgl = gpu.device.createBindGroupLayout(bglDesc);
    const layout = gpu.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    pipeDesc = {
      layout,
      vertex: { module: vs, entryPoint: 'main' },
      fragment: { module: fs, entryPoint: 'main', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    };
    gpu.device.createRenderPipelineAsync(pipeDesc);
    // Repeat create (cache hit on BGL, layout, and pipeline) also does zero JSON.stringify.
    const bgl2 = gpu.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: 'storage' } }] });
    const layout2 = gpu.device.createPipelineLayout({ bindGroupLayouts: [bgl2] });
    gpu.device.createRenderPipelineAsync({ ...pipeDesc, layout: layout2 });
    assert.equal(stringifyCalls, 0, 'hot GPU create paths must not call JSON.stringify');
  } finally {
    JSON.stringify = origStringify;
  }

  // Mutating caller descriptors after create must not corrupt the deferred warm-list snapshot.
  bglDesc.entries[0].binding = 99;
  pipeDesc.primitive.topology = 'point-list';
  const built = warm.buildWarmList();
  assert.equal(built.pipelines, 1);
  const bglEntry = built.entries.find((e) => e.kind === KIND_BGL);
  const pipeEntry = built.entries.find((e) => e.kind === KIND_RENDER);
  assert.match(bglEntry.detail, /"binding":0/);
  assert.match(pipeEntry.detail, /"topology":"triangle-list"/);
  gpu.release();
  warm.destroy();
});

test('no 50 ms idle poll loop: zero timers when idle or sinkless, single save timer when dirty with store', async () => {
  // 1. Empty store, no dirty recordings -> zero timers across 2 minutes of idle time.
  const clock1 = makeClock();
  const gpu1 = makeDevice();
  let savedPayloads = [];
  const warm1 = new PipelineWarmList({
    store: { load: async () => null, save: async (_k, b) => savedPayloads.push(b) },
    logger: null,
    now: clock1.now,
    setTimeout: clock1.setTimeout,
    clearTimeout: clock1.clearTimeout,
    saveIntervalMs: 60000,
    compress: false,
  });
  warm1.instrumentDevice(gpu1.device);
  await clock1.advance(120000);
  assert.equal(clock1.fires, 0, 'zero timer fires while completely idle');
  assert.equal(clock1.activeCount(), 0, 'zero active timers while idle');

  // 2. Recording dirty pipelines with a store schedules a single save timer (not 50ms polling).
  createTitlePipelines(gpu1.device);
  gpu1.release();
  assert.equal(clock1.activeCount(), 1, 'exactly one save timer scheduled when dirty');
  await clock1.advance(59000);
  assert.equal(clock1.fires, 0, 'no 50 ms poll wakeups before saveIntervalMs');
  assert.equal(savedPayloads.length, 0);
  await clock1.advance(2000);
  assert.equal(clock1.fires, 1, 'fires once when saveIntervalMs elapses');
  assert.equal(savedPayloads.length, 1);
  assert.equal(warm1.stats.saves, 1);
  assert.equal(clock1.activeCount(), 0, 'returns to zero active timers after save completes');
  await clock1.advance(120000);
  assert.equal(clock1.fires, 1, 'no further timers fire while idle after save');
  warm1.destroy();

  // 3. No persistence sink (store: null, no exportUrl) -> zero timers even when recording, save() skips encoding.
  const clock2 = makeClock();
  const gpu2 = makeDevice();
  const warm2 = new PipelineWarmList({
    store: null,
    logger: null,
    now: clock2.now,
    setTimeout: clock2.setTimeout,
    clearTimeout: clock2.clearTimeout,
  });
  warm2.instrumentDevice(gpu2.device);
  await clock2.advance(1000);
  createTitlePipelines(gpu2.device);
  gpu2.release();
  await clock2.advance(120000);
  assert.equal(clock2.fires, 0, 'sinkless warm list never arms periodic save/poll timers');
  assert.equal(clock2.activeCount(), 0);
  assert.equal(await warm2.save(), 0, 'save() skips encoding when no OPFS/export sink is attached');
  warm2.destroy();
});

test('encodeWarmListAsync yields across slices, matches encodeWarmList bit-for-bit, and skips unchanged saves', async () => {
  const { built, bytes: syncBytes } = recordList();
  let yields = 0;
  const asyncBytes = await encodeWarmListAsync(built.entries, {
    compress: false,
    sliceBytes: 64,
    sliceMs: 0,
    yieldFn: async () => {
      yields += 1;
    },
  });
  assert.ok(yields >= 2, `expected multiple chunked yields, got ${yields}`);
  assert.deepEqual(asyncBytes, syncBytes, 'chunked async encode must be bit-identical to sync encode');

  // Mid-encode cancellation returns null cleanly.
  let cancelYields = 0;
  const cancelled = await encodeWarmListAsync(built.entries, {
    compress: false,
    sliceBytes: 32,
    sliceMs: 0,
    yieldFn: async () => {
      cancelYields += 1;
    },
    isCancelled: () => cancelYields >= 1,
  });
  assert.equal(cancelled, null);

  // save() uses chunked encoding, persists valid PG6W, and skips re-encoding when unchanged.
  const clock = makeClock();
  const gpu = makeDevice();
  const storeWrites = [];
  let saveYields = 0;
  const warm = new PipelineWarmList({
    store: { load: async () => null, save: async (_k, b) => storeWrites.push(b) },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    compress: false,
    encodeSliceBytes: 1024,
    yieldFn: async () => {
      saveYields += 1;
    },
  });
  warm.instrumentDevice(gpu.device);
  createTitlePipelines(gpu.device, ' '.repeat(1200));
  gpu.release();

  const firstLen = await warm.save();
  assert.ok(firstLen > 0);
  assert.ok(saveYields >= 1, 'chunked save yielded across slices');
  assert.equal(storeWrites.length, 1);
  assert.equal(decodeWarmList(storeWrites[0]).ok, true);

  const yieldsAfterFirst = saveYields;
  const secondLen = await warm.save();
  assert.equal(secondLen, firstLen);
  assert.equal(saveYields, yieldsAfterFirst, 'unchanged save skips re-encoding');
  assert.equal(storeWrites.length, 1, 'unchanged save skips redundant store write');
  assert.equal(warm.stats.saves, 1);
  warm.destroy();
});

test('pipeline_warm_list.js works in classic Web Worker importScripts global scope without lexical collisions', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'web', 'workers', 'pipeline_warm_list.js'), 'utf8');
  const sandbox = {
    console,
    Math,
    Number,
    Object,
    String,
    Boolean,
    Array,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    BigInt,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float64Array,
    DataView,
    TextEncoder,
    TextDecoder,
    JSON,
    setTimeout,
    clearTimeout,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  // Sibling modules (codec, prewarm modules) load through importScripts like in the GPU worker.
  sandbox.importScripts = (rel) =>
    vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'web', 'workers', rel), 'utf8'), sandbox);
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox);
  vm.runInContext(src, sandbox); // repeated importScripts must not throw
  assert.equal(typeof sandbox.PlayGta6PipelineWarmList.hashDescriptor, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWarmList.encodeWarmListAsync, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWarmList.PipelineWarmList, 'function');
});

// Synthetic in-game run: `n` distinct render pipelines (one per entry point) over shared modules and layout.
function createSyntheticPipelines(device, from, n) {
  const vs = device.createShaderModule({ code: '@vertex fn v() {}' });
  const fs = device.createShaderModule({ code: '@fragment fn f() {}' });
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, buffer: {} }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  for (let i = from; i < from + n; i += 1) {
    device.createRenderPipelineAsync({
      layout,
      vertex: { module: vs, entryPoint: `v${i}` },
      fragment: { module: fs, entryPoint: 'f', targets: [{ format: 'rgba8unorm' }] },
    });
  }
}

function pipelineKeys(bytes) {
  const parsed = decodeWarmList(bytes);
  assert.equal(parsed.ok, true);
  return parsed.entries.filter((e) => e.kind === KIND_RENDER || e.kind === KIND_COMPUTE).map((e) => e.key);
}

test('1,000 recorded pipelines save and load back as the same 1,000 keys; maxPipelines caps both', async () => {
  const gpu = makeDevice();
  const writes = [];
  const warm = new PipelineWarmList({
    store: { load: async () => null, save: async (_k, b) => writes.push(b) },
    logger: null,
    setTimeout: () => null,
    compress: false,
  });
  warm.instrumentDevice(gpu.device);
  createSyntheticPipelines(gpu.device, 0, 1000);
  gpu.release();
  assert.equal(warm.stats.recorded, 1000);
  await warm.save();
  assert.equal(warm.stats.savedEntries, 1000);
  const keys = pipelineKeys(writes[0]);
  assert.equal(new Set(keys).size, 1000);

  const next = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
  assert.equal(next.loadWarmList(writes[0]), 1000);
  assert.deepEqual(pipelineKeys(encodeWarmList(next.buildWarmList().entries)).sort(), [...keys].sort());

  // Cap: recording stops at maxPipelines (overBudget counts the rest), and load queues at most the cap.
  const capped = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null, maxPipelines: 100 });
  const gpu2 = makeDevice();
  capped.instrumentDevice(gpu2.device);
  createSyntheticPipelines(gpu2.device, 0, 150);
  gpu2.release();
  assert.equal(capped.stats.recorded, 100);
  assert.equal(capped.stats.overBudget, 50);
  assert.equal(capped.buildWarmList().pipelines, 100);
  const small = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null, maxPipelines: 300 });
  assert.equal(small.loadWarmList(writes[0]), 300);
  assert.equal(small.buildWarmList().pipelines, 300);
  warm.destroy();
});

test('a title that never goes quiet (in-game compile backlog) still saves late-arriving pipelines', async () => {
  const clock = makeClock();
  const gpu = makeDevice();
  const writes = [];
  const warm = new PipelineWarmList({
    store: { load: async () => null, save: async (_k, b) => writes.push(b) },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    saveIntervalMs: 60000,
    maxSaveDeferMs: 15000,
    compress: false,
    isTitleBusy: () => true,
  });
  warm.instrumentDevice(gpu.device);
  await clock.advance(10);
  // Menus: 31 pipelines, then ~400 s of in-game creates (one batch every 5 s) while the backlog never drains.
  createSyntheticPipelines(gpu.device, 0, 31);
  await clock.advance(5000);
  for (let i = 31; i < 1000; ) {
    const n = Math.min(12, 1000 - i);
    createSyntheticPipelines(gpu.device, i, n);
    i += n;
    await clock.advance(5000);
  }
  gpu.release();
  await clock.advance(80000);
  assert.ok(writes.length >= 5, `periodic saves while busy, got ${writes.length}`);
  // First save at 75 s (60 s interval + 15 s max defer): the 31 menu pipelines plus 14 in-game batches.
  assert.equal(pipelineKeys(writes[0]).length, 31 + 12 * 14);
  assert.equal(warm.stats.savedEntries, 1000);
  assert.equal(pipelineKeys(writes[writes.length - 1]).length, 1000);
  assert.equal(warm.stats.saveError, null);
  warm.destroy();
});

// Pack-shipped list (<pack>.prewarm.pg6w, tools/pack_prewarm_list.py): synthetic WGSL / descriptors only.
function packWarm(storeBytes, packBytes, clock, isTitleBusy) {
  const fetched = [];
  const warm = new PipelineWarmList({
    store: { load: async () => storeBytes, save: async () => {} },
    packUrl: '/shaders/synthetic.wgsl.pack.prewarm.pg6w',
    fetch: async (url) => {
      fetched.push(url);
      if (!packBytes) return { ok: false, status: 404 };
      const { buffer, byteOffset, byteLength } = packBytes;
      return { ok: true, arrayBuffer: async () => buffer.slice(byteOffset, byteOffset + byteLength) };
    },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    maxInFlight: 1,
    startDelayMs: 100,
    isTitleBusy,
  });
  return { warm, fetched };
}

test('first launch prewarms the gzipped pack-shipped list in list order, behind demand compiles', async () => {
  const { bytes } = recordList();
  const clock = makeClock();
  const gpu = makeDevice();
  let titleBusy = true;
  const { warm, fetched } = packWarm(null, new Uint8Array(zlib.gzipSync(bytes)), clock, () => titleBusy);
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  await clock.advance(50);
  assert.deepEqual(fetched, ['/shaders/synthetic.wgsl.pack.prewarm.pg6w']);
  assert.equal(warm.stats.loadedFrom, 'pack');
  assert.equal(warm.stats.packLoaded, 3);
  assert.equal(warm.stats.loadError, null);
  await clock.advance(1000);
  assert.equal(gpu.calls.pipelines, 0, 'demand compiles keep priority over the pack list');
  titleBusy = false;
  for (let i = 0; i < 4; i += 1) {
    await clock.advance(200);
    gpu.release();
  }
  const expected = decodeWarmList(bytes)
    .entries.filter((e) => e.kind <= KIND_COMPUTE)
    .map((e) => (e.kind === KIND_RENDER ? 'render' : 'compute'));
  assert.deepEqual(gpu.calls.order, expected, 'list order kept');
  assert.equal(warm.stats.prewarmed, 3);
  warm.destroy();
});

test('pack list merges missing entries into profile list; a missing pack list is not an error', async () => {
  const { bytes } = recordList();
  const all = decodeWarmList(bytes).entries;
  const firstPipe = all.find((e) => e.kind <= KIND_COMPUTE);
  const smaller = encodeWarmList(all.filter((e) => e.kind > KIND_COMPUTE || e === firstPipe));
  const clock = makeClock();

  const topUp = packWarm(smaller, bytes, clock, () => false);
  topUp.warm.instrumentDevice(makeDevice().device);
  await clock.advance(50);
  assert.equal(topUp.warm.stats.loadedFrom, 'store+pack');
  assert.equal(topUp.warm.stats.packLoaded, 2, 'profile entries are not queued twice');
  assert.equal(topUp.warm.stats.loaded, 3);
  topUp.warm.destroy();

  const same = packWarm(bytes, bytes, clock, () => false);
  same.warm.instrumentDevice(makeDevice().device);
  await clock.advance(50);
  assert.equal(same.warm.stats.loadedFrom, 'store');
  assert.equal(same.warm.stats.packLoaded, 0);
  same.warm.destroy();

  const missing = packWarm(null, null, clock, () => false);
  missing.warm.instrumentDevice(makeDevice().device);
  await clock.advance(50);
  assert.equal(missing.warm.stats.loaded, 0);
  assert.equal(missing.warm.stats.loadError, null);
  missing.warm.destroy();
});

test('worker attacher derives the pack list URL from shaderPackUrl; pipelineWarmPack: false turns it off', () => {
  assert.equal(packPrewarmUrl('/shaders/a.wgsl.pack?v=1'), '/shaders/a.wgsl.pack.prewarm.pg6w');
  assert.equal(packPrewarmUrl(''), null);
  assert.equal(packPrewarmUrl(undefined), null);
  for (const [payload, want] of [
    [{ shaderPackUrl: '/shaders/a.wgsl.pack' }, '/shaders/a.wgsl.pack.prewarm.pg6w'],
    [{ shaderPackUrl: '/shaders/a.wgsl.pack', pipelineWarmPack: false }, null],
  ]) {
    const attacher = createWorkerAttacher({ logger: null }, () => null);
    attacher.attach(makeDevice().device, { ...payload, pipelineWarm: true });
    assert.equal(attacher.list._packUrl, want);
    attacher.list.destroy();
  }
});

test('loadWarmList / _queueEntries respects total _pipelines.size cap and skips modules when already full', () => {
  // Build two disjoint lists with distinct shader modules.
  const srcA = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
  const gpuA = makeDevice();
  srcA.instrumentDevice(gpuA.device);
  createSyntheticPipelines(gpuA.device, 100, 10);
  gpuA.release();
  const listA = encodeWarmList(srcA.buildWarmList().entries);
  srcA.destroy();

  const srcB = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
  const gpuB = makeDevice();
  srcB.instrumentDevice(gpuB.device);
  const vsExtra = gpuB.device.createShaderModule({ code: '@vertex fn v_extra() {} // ' + 'x'.repeat(256) });
  const fsExtra = gpuB.device.createShaderModule({ code: '@fragment fn f_extra() {} // ' + 'y'.repeat(256) });
  const bgl = gpuB.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, buffer: {} }] });
  const layout = gpuB.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  gpuB.device.createRenderPipelineAsync({
    layout,
    vertex: { module: vsExtra, entryPoint: 'v_extra' },
    fragment: { module: fsExtra, entryPoint: 'f_extra', targets: [{ format: 'rgba8unorm' }] },
  });
  gpuB.release();
  const listB = encodeWarmList(srcB.buildWarmList().entries);
  srcB.destroy();

  // Title already recorded 3 of 5 maxPipelines: loading listA (10 pipelines) queues only 2.
  const warm = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null, maxPipelines: 5 });
  const gpu = makeDevice();
  warm.instrumentDevice(gpu.device);
  createSyntheticPipelines(gpu.device, 0, 3);
  gpu.release();
  assert.equal(warm._pipelines.size, 3);
  assert.equal(warm.loadWarmList(listA), 2);
  assert.equal(warm._pipelines.size, 5);
  assert.equal(warm.stats.loaded, 2);

  // Now full (5/5): loading listB must return 0 early without adding its modules to _moduleBytes.
  const modulesBefore = warm._modules.size;
  const moduleBytesBefore = warm._moduleBytes;
  assert.equal(warm.loadWarmList(listB), 0);
  assert.equal(warm._pipelines.size, 5);
  assert.equal(warm._modules.size, modulesBefore);
  assert.equal(warm._moduleBytes, moduleBytesBefore);
  warm.destroy();
});
