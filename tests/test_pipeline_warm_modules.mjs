// #2419: the pipeline warm list releases its prewarm shader modules (web/workers/pipeline_warm_modules.js) and
// skips a list whose modules differ from the loaded pack's WGSL. Synthetic WGSL / descriptors / keys only.
import test from 'node:test';
import assert from 'node:assert/strict';
import v8 from 'node:v8';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { PipelineWarmList, encodeWarmList, decodeWarmList, KIND_MODULE } = require('../web/workers/pipeline_warm_list.js');
const { WarmModulePool, samplePackMatch, normalizePackKey } = require('../web/workers/pipeline_warm_modules.js');

v8.setFlagsFromString('--expose-gc');
const gc = vm.runInNewContext('gc');

// GPUDevice double. Pipelines do not reference their modules (as in WebGPU, where the JS object is opaque);
// every module the device creates is tracked by WeakRef only. `packKey(code)` tags modules like the executor.
function makeDevice({ packKey = null } = {}) {
  const pending = [];
  const modules = [];
  const proto = {
    createShaderModule(desc) {
      const mod = { kind: 'module', bytes: desc.code.length };
      if (packKey) mod.__pg6Shader = { hash: packKey(desc.code), bytes: desc.code.length };
      modules.push(new WeakRef(mod));
      return mod;
    },
    createBindGroupLayout: () => ({ kind: 'bgl' }),
    createPipelineLayout: () => ({ kind: 'layout' }),
    createRenderPipelineAsync: () => new Promise((resolve) => pending.push(() => resolve({ kind: 'render' }))),
    createComputePipelineAsync: () => new Promise((resolve) => pending.push(() => resolve({ kind: 'compute' }))),
  };
  return {
    device: Object.create(proto),
    modules,
    started: () => pending.length,
    release() {
      while (pending.length > 0) pending.shift()();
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

const SHARED_VS = '@vertex fn v() {}';
// The first fragment module carries the subgroup diagnostic the executor inserts into pack WGSL lacking it.
const fragment = (i) =>
  `${i === 0 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : ''}@fragment fn f() { /* synthetic ${i} */ }`;
function syntheticPackKey(code) {
  let h = 0x811c9dc5;
  for (let i = 0; i < code.length; i += 1) h = Math.imul(h ^ code.charCodeAt(i), 0x01000193) >>> 0;
  return `0x00000000${h.toString(16).padStart(8, '0')}`;
}

// Record `n` render pipelines (one shared vertex module, a fragment module each) and return the saved list.
function recordList(n, packKey = null) {
  const gpu = makeDevice({ packKey });
  const warm = new PipelineWarmList({ store: null, logger: null, setTimeout: () => null });
  warm.instrumentDevice(gpu.device);
  const { device } = gpu;
  const vs = device.createShaderModule({ code: SHARED_VS });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [] })] });
  for (let i = 0; i < n; i += 1) {
    device.createRenderPipelineAsync({
      layout,
      vertex: { module: vs, entryPoint: 'v' },
      fragment: { module: device.createShaderModule({ code: fragment(i) }), entryPoint: 'f', targets: [{ format: 'rgba8unorm' }] },
    });
  }
  gpu.release();
  const bytes = encodeWarmList(warm.buildWarmList().entries);
  warm.destroy();
  return bytes;
}

function prewarmer(bytes, clock, extra = {}) {
  const warnings = [];
  const warm = new PipelineWarmList({
    store: { load: async () => bytes, save: async () => {} },
    logger: { info() {}, warn: (line) => warnings.push(line) },
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    maxInFlight: 1,
    startDelayMs: 100,
    ...extra,
  });
  return { warm, warnings };
}

async function runToCompletion(warm, gpu, clock) {
  for (let i = 0; i < 40 && warm.getStats().queued + warm.getStats().inFlight > 0; i += 1) {
    await clock.advance(100);
    gpu.release();
  }
  await clock.advance(100);
}

test('WarmModulePool drops a module after its last queued user and keeps at most maxLive', () => {
  const pool = new WarmModulePool({ maxLive: 2 });
  pool.retain(['a', 'b']);
  pool.retain(['a', 'c']);
  let created = 0;
  const make = () => ({ id: (created += 1) });
  const a = pool.acquire('a', make);
  pool.acquire('b', make);
  pool.release(['a', 'b']);
  assert.equal(pool.size, 1, 'b had one user: dropped; a still has one queued user');
  assert.equal(pool.acquire('a', make), a, 'shared module reused while a queued pipeline needs it');
  pool.acquire('c', make);
  pool.acquire('d', make);
  assert.equal(pool.size, 2, 'least recently used dropped past maxLive');
  pool.release(['a', 'c']);
  pool.clear();
  assert.equal(pool.size, 0);
  assert.equal(pool.stats.peakLive, 2);
});

test('prewarm releases its shader modules: none stays reachable after prewarm finishes', async () => {
  const bytes = recordList(6);
  const clock = makeClock();
  const gpu = makeDevice();
  const { warm } = prewarmer(bytes, clock, { maxLiveModules: 2 });
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  await runToCompletion(warm, gpu, clock);
  const stats = warm.getStats();
  assert.equal(stats.prewarmed, 6);
  assert.equal(stats.held, 6, 'the prewarmed pipelines stay alive until the title creates them');
  assert.equal(stats.liveModules, 0, 'module map cleared at prewarm completion');
  assert.ok(stats.modulesPeakLive <= 2, `peak live modules ${stats.modulesPeakLive} within maxLiveModules`);
  assert.equal(gpu.modules.length, 7, 'shared vertex module created once, one fragment module per pipeline');
  await new Promise((r) => setImmediate(r));
  gc();
  assert.deepEqual(gpu.modules.filter((ref) => ref.deref() !== undefined), [], 'no module object is still referenced');
  warm.destroy();
});

test('pack shader keys round-trip in key1 of module entries', () => {
  const bytes = recordList(2, syntheticPackKey);
  const modules = decodeWarmList(bytes).entries.filter((e) => e.kind === KIND_MODULE);
  assert.equal(modules.length, 3);
  for (const m of modules) assert.equal(`0x${m.pack}`, syntheticPackKey(m.detail));
  assert.equal(normalizePackKey('0x00000000000000AB'), '00000000000000ab');
  assert.equal(normalizePackKey('0x0'), null);
});

// A pack lookup over synthetic WGSL keyed like the recorder's executor: `edit` changes what the pack holds.
function packFor(bytes, edit = (code) => code) {
  const byKey = new Map();
  for (const e of decodeWarmList(bytes).entries) if (e.kind === KIND_MODULE) byKey.set(e.pack, edit(e.detail));
  return { packReady: () => true, packWgsl: async (key) => (byKey.has(key) ? byKey.get(key) : null) };
}

test('a list whose modules differ from the loaded pack (other translator) is skipped with one warning', async () => {
  const bytes = recordList(4, syntheticPackKey);
  const clock = makeClock();
  const gpu = makeDevice();
  const pack = packFor(bytes, (code) => `${code}\n// newer translator`);
  const { warm, warnings } = prewarmer(bytes, clock, pack);
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  await runToCompletion(warm, gpu, clock);
  assert.deepEqual(warnings, ['[prewarm] list does not match this pack (0% of entries)']);
  assert.equal(warm.stats.packSkipped, 4);
  assert.equal(warm.stats.prewarmStarted, 0, 'no useless compiles queued');
  warm.destroy();
});

test('a matching list prewarms after the pack index loads; the executor subgroup diagnostic is ignored', async () => {
  const bytes = recordList(3, syntheticPackKey);
  const clock = makeClock();
  const gpu = makeDevice();
  let ready = false;
  const pack = packFor(bytes, (code) => code.replace('\ndiagnostic(off, subgroup_uniformity);', ''));
  const { warm, warnings } = prewarmer(bytes, clock, { packWgsl: pack.packWgsl, packReady: () => ready });
  warm.instrumentDevice(gpu.device);
  await warm._loadPromise;
  await clock.advance(500);
  assert.equal(gpu.started(), 0, 'waits for the pack index before the check');
  ready = true;
  await runToCompletion(warm, gpu, clock);
  assert.deepEqual(warnings, []);
  assert.equal(warm.stats.packMatch, 100);
  assert.equal(warm.stats.prewarmed, 3);
  warm.destroy();
});

test('lists without pack keys, or a pack that never loads, are prewarmed unchecked', async () => {
  for (const extra of [packFor(recordList(1)), { packReady: () => false, packWgsl: async () => null, packWaitMs: 1000 }]) {
    const bytes = recordList(2, extra.packReady() ? null : syntheticPackKey);
    const clock = makeClock();
    const gpu = makeDevice();
    const { warm, warnings } = prewarmer(bytes, clock, extra);
    warm.instrumentDevice(gpu.device);
    await warm._loadPromise;
    await clock.advance(2000);
    await runToCompletion(warm, gpu, clock);
    assert.deepEqual(warnings, []);
    assert.equal(warm.stats.prewarmed, 2);
    warm.destroy();
  }
});

test('samplePackMatch compares an even sample and does not count fetch errors', async () => {
  const key = (i) => String(i).padStart(16, '0');
  const modules = new Map([[key(1), 'a'], [key(2), 'b'], [key(3), 'c']]);
  const modulePack = new Map([[key(1), 'k1'], [key(2), 'k2'], [key(3), 'k3']]);
  const pipelines = [1, 2, 3].map((i) => ({ json: `{"m":{"$m":"${key(i)}"}}` }));
  const pack = { k1: 'a', k2: 'changed' };
  const res = await samplePackMatch(pipelines, modules, modulePack, async (k) => {
    if (k === 'k3') throw new Error('range fetch failed');
    return pack[k] ?? null;
  });
  assert.deepEqual(res, { sampled: 2, matched: 1, share: 0.5, ok: true });
  const none = await samplePackMatch(pipelines, modules, new Map(), async () => null);
  assert.deepEqual(none, { sampled: 0, matched: 0, share: null, ok: true });
});
