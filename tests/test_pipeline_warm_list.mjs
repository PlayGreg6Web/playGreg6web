import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  KIND_RENDER,
  KIND_COMPUTE,
  KIND_MODULE,
  KIND_BGL,
  KIND_LAYOUT,
  encodeWarmList,
  decodeWarmList,
  canonicalJson,
  PipelineWarmList,
} = require('../web/workers/pipeline_warm_list.js');

// Minimal GPUDevice double: create* return tagged objects; *Async resolve when `release()` is called.
function makeDevice() {
  const pending = [];
  const calls = { pipelines: 0, modules: 0 };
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
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'render', desc })));
    },
    createComputePipelineAsync(desc) {
      calls.pipelines += 1;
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
  const timers = [];
  return {
    now: () => now,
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

test('records explicit-layout pipelines with their modules and layouts; round-trips the PG6W list', () => {
  const { warm, built, bytes } = recordList();
  assert.equal(built.pipelines, 2);
  assert.equal(warm.stats.recorded, 2);
  assert.equal(warm.stats.unrecordedAuto, 1);
  const kinds = built.entries.map((e) => e.kind);
  assert.deepEqual(
    kinds.sort(),
    [KIND_RENDER, KIND_COMPUTE, KIND_MODULE, KIND_MODULE, KIND_MODULE, KIND_BGL, KIND_LAYOUT].sort()
  );
  assert.equal(String.fromCharCode(...bytes.subarray(0, 4)), 'PG6W');
  const parsed = decodeWarmList(bytes);
  assert.equal(parsed.ok, true);
  assert.deepEqual(parsed.entries, built.entries.map((e) => ({ ...e, age: e.age })));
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
  await clock.advance(50);
  assert.equal(warm.stats.loaded, 2);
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
  assert.equal(warm.stats.prewarmed, 2);
  assert.equal(warm.getStats().held, 2);
  assert.equal(warm.stats.recorded, 0, 'prewarm builds are not recorded as title pipelines');

  // The title now creates the same descriptors (new module objects, same WGSL): both are hits.
  createTitlePipelines(gpu.device);
  assert.equal(warm.stats.hits, 2);
  assert.equal(warm.getStats().held, 0, 'references handed over to the title');
  gpu.release();
  warm.destroy();
});

test('unreached loaded entries age and drop out; opt-out leaves the device untouched', () => {
  const { bytes } = recordList();
  const warm = new PipelineWarmList({ store: null, logger: null, maxAge: 1, setTimeout: () => null });
  assert.equal(warm.loadWarmList(bytes), 2);
  const once = warm.buildWarmList();
  assert.equal(once.pipelines, 2);
  assert.ok(once.entries.filter((e) => e.kind <= KIND_COMPUTE).every((e) => e.age === 1));
  const next = new PipelineWarmList({ store: null, logger: null, maxAge: 1, setTimeout: () => null });
  next.loadWarmList(encodeWarmList(once.entries));
  assert.equal(next.buildWarmList().pipelines, 0);

  const gpu = makeDevice();
  const off = new PipelineWarmList({ enabled: false, store: null, logger: null });
  assert.equal(off.instrumentDevice(gpu.device), false);
  assert.equal(Object.prototype.hasOwnProperty.call(gpu.device, 'createShaderModule'), false);
});
