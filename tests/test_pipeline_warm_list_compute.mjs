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
  COMPUTE_DEFAULTS,
  encodeWarmList,
  hashString,
  PipelineWarmList,
} = require('../web/workers/pipeline_warm_list.js');

// GPUDevice double: *Async pipelines resolve on release(); records the order of pipeline kinds started.
function makeDevice() {
  const pending = [];
  const started = [];
  const modules = [];
  const device = Object.create({
    createShaderModule(desc) {
      modules.push(desc.code.length);
      return { kind: 'module' };
    },
    createBindGroupLayout(desc) {
      return { kind: 'bgl', desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'layout', desc };
    },
    createRenderPipelineAsync(desc) {
      started.push('render');
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'render', desc })));
    },
    createComputePipelineAsync(desc) {
      started.push('compute');
      return new Promise((resolve) => pending.push(() => resolve({ kind: 'compute', desc })));
    },
  });
  return {
    device,
    started,
    modules,
    pending,
    release(n = Infinity) {
      for (let k = 0; pending.length > 0 && k < n; k += 1) pending.shift()();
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

// Synthetic PG6W list: one module per pipeline (`bytes` long), one shared layout. specs: [{kind, bytes}].
function makeList(specs) {
  const bgl = '{"entries":[]}';
  const bglKey = hashString('b' + bgl);
  const layout = `{"bindGroupLayouts":[{"$b":"${bglKey}"}]}`;
  const layoutKey = hashString('l' + layout);
  const entries = [
    { kind: KIND_BGL, key: bglKey, detail: bgl, age: 0 },
    { kind: KIND_LAYOUT, key: layoutKey, detail: layout, age: 0 },
  ];
  specs.forEach((s, i) => {
    const code = `// synthetic ${i}\n`.padEnd(s.bytes || 64, ' ');
    const m = hashString('m' + code);
    entries.push({ kind: KIND_MODULE, key: m, detail: code, age: 0 });
    const stage = `{"entryPoint":"main","module":{"$m":"${m}"}}`;
    const json =
      s.kind === KIND_COMPUTE
        ? `{"compute":${stage},"layout":{"$l":"${layoutKey}"}}`
        : `{"layout":{"$l":"${layoutKey}"},"vertex":${stage}}`;
    entries.push({ kind: s.kind, key: hashString(s.kind + json), detail: json, age: 0 });
  });
  return encodeWarmList(entries);
}

function makeWarm(bytes, clock, extra = {}) {
  return new PipelineWarmList({
    store: { load: async () => bytes, save: async () => {} },
    logger: null,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    startDelayMs: 0,
    ...extra,
  });
}

const R = { kind: KIND_RENDER };
const C = { kind: KIND_COMPUTE };

test('compute mode queues compute pipelines before render ones; only skips render', async () => {
  const bytes = makeList([R, C, R, C, C]);
  for (const [mode, expect] of [
    ['first', ['compute', 'compute', 'compute', 'render', 'render']],
    ['only', ['compute', 'compute', 'compute']],
    [null, ['render', 'compute', 'render', 'compute', 'compute']],
  ]) {
    const clock = makeClock();
    const gpu = makeDevice();
    const warm = makeWarm(bytes, clock, { computeMode: mode, maxInFlight: 1, interCompileYieldMs: 0 });
    warm.instrumentDevice(gpu.device);
    for (let i = 0; i < 8; i += 1) {
      await clock.advance(100);
      gpu.release();
    }
    await clock.advance(100);
    assert.deepEqual(gpu.started, expect, `mode ${mode}`);
    assert.equal(warm.stats.renderSkipped, mode === 'only' ? 2 : 0);
    assert.equal(warm.stats.computePrewarmed, 3);
    warm.destroy();
  }
});

test('compute mode paces builds: one start per tick, 2 in flight, longer yield after a slow compile', async () => {
  const clock = makeClock();
  const gpu = makeDevice();
  const warm = makeWarm(makeList([C, C, C, C]), clock, { computeMode: 'first', pollMs: 10 });
  assert.equal(warm._maxInFlight, COMPUTE_DEFAULTS.maxInFlight);
  warm.instrumentDevice(gpu.device);
  for (let i = 0; i < 100 && gpu.started.length === 0; i += 1) await clock.advance(1);
  assert.equal(gpu.started.length, 1, 'one start per tick');
  await clock.advance(10);
  assert.equal(gpu.started.length, 2);
  await clock.advance(100);
  assert.equal(gpu.started.length, 2, 'at most 2 in flight');

  // Both settle >= slowCompileMs after start: the next start waits slowCompileYieldMs.
  gpu.release();
  await clock.advance(0);
  assert.equal(warm.stats.slowCompiles, 2);
  await clock.advance(COMPUTE_DEFAULTS.slowCompileYieldMs - 20);
  assert.equal(gpu.started.length, 2, 'still yielding after a slow compile');
  await clock.advance(40);
  assert.ok(gpu.started.length >= 3, 'starts again once the yield has passed');
  warm.destroy();
});

test('compute mode runs one mega shader at a time and drops to 1 in flight while presents stall', async () => {
  const clock = makeClock();
  const gpu = makeDevice();
  const mega = { kind: KIND_COMPUTE, bytes: 300 * 1024 };
  let presents = 0;
  const warm = makeWarm(makeList([mega, mega, C]), clock, {
    computeMode: 'first',
    pollMs: 10,
    interCompileYieldMs: 0,
    slowCompileMs: 1e9,
    getPresentCount: () => presents,
  });
  warm.instrumentDevice(gpu.device);
  await clock.advance(100);
  assert.equal(gpu.started.length, 1, 'second mega waits for the first (order kept)');
  assert.equal(warm.stats.megaPrewarmStarted, 1);

  // Presents frozen for > presentStallMs: 1 in flight, so the plain pipeline does not join the next mega.
  await clock.advance(COMPUTE_DEFAULTS.presentStallMs + 50);
  gpu.release();
  await clock.advance(50);
  assert.equal(warm.stats.megaPrewarmStarted, 2);
  assert.equal(gpu.started.length, 2);
  assert.ok(warm.stats.presentStallTicks > 0);
  presents += 1;
  await clock.advance(15);
  assert.equal(gpu.started.length, 3, 'presents resumed: the plain compute pipeline starts');
  gpu.release();
  await clock.advance(20);
  assert.equal(warm.stats.prewarmed, 3);
  warm.destroy();
});

test('compute mode keeps prewarm-held shader modules under the byte budget; held pipelines stay', async () => {
  const clock = makeClock();
  const gpu = makeDevice();
  const specs = [];
  for (let i = 0; i < 6; i += 1) specs.push({ kind: KIND_COMPUTE, bytes: 1000 });
  const warm = makeWarm(makeList(specs), clock, {
    computeMode: 'first',
    pollMs: 10,
    interCompileYieldMs: 0,
    sessionModuleBytes: 2500,
  });
  warm.instrumentDevice(gpu.device);
  for (let i = 0; i < 10; i += 1) {
    await clock.advance(10);
    assert.ok(warm.getStats().sessionModuleBytes <= 2500 + 2 * 1000, 'over budget only by in-flight modules');
    gpu.release();
  }
  await clock.advance(50);
  const s = warm.getStats();
  assert.equal(s.computePrewarmed, 6);
  assert.ok(s.sessionModuleBytes <= 2500);
  assert.equal(s.sessionModuleEvictions, 6 - s.sessionModules);
  assert.equal(s.held, 6, 'compiled pipelines stay referenced');
  warm.destroy();
});

test('default mode keeps the old behaviour (no compute pacing, unbounded session modules)', async () => {
  const clock = makeClock();
  const gpu = makeDevice();
  const warm = makeWarm(makeList([C, C, C, C, C]), clock, { sessionModuleBytes: 1 });
  warm.instrumentDevice(gpu.device);
  await clock.advance(60);
  assert.equal(gpu.started.length, 4, 'maxInFlight 4 started in one tick');
  gpu.release();
  await clock.advance(60);
  gpu.release();
  await clock.advance(60);
  assert.equal(warm.getStats().computeMode, null);
  assert.equal(warm.getStats().sessionModules, 5);
  assert.equal(warm.stats.sessionModuleEvictions, 0);
  warm.destroy();
});
