import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { PresentPipelineWait, normalizeWaitMs, activePassWritesSwapchain, installIfEnabled, DEFAULT_MAX_WGSL_BYTES } =
  require('../web/workers/present_pipeline_wait.js');

const swapPass = () => ({ activePassKind: 'render', activeRenderPassIsSwapchain: true, activeRenderPassDesc: null });
const offscreenPass = () => ({
  activePassKind: 'render',
  activeRenderPassIsSwapchain: false,
  swapchainView: { kind: 'swap' },
  activeRenderPassDesc: { colorAttachments: [{ view: { kind: 'gbuffer' }, textureId: 3 }] },
});

// Fake processor: resolveAsyncPipelineNow "compiles" in `compileMs` of fake clock time.
function fakeProcessor({ compileMs = 2, status = 'ready', wgslBytes = 1024, ranged = false } = {}) {
  const clock = { t: 0 };
  const calls = [];
  const proc = {
    frameCount: 1,
    pipelines: new Map(),
    _pendingRangedPipelines: new Map(ranged ? [[9, {}]] : []),
    asyncPipelineCache: { _entries: new Map([[9, { job: { wgslBytes } }]]) },
    _getRenderStateExtension: () => ({
      resolveAsyncPipelineNow(kind, id) {
        calls.push([kind, id]);
        clock.t += compileMs;
        if (status === 'ready') proc.pipelines.set(id, { id });
        return status;
      },
    }),
  };
  return { proc, clock, calls };
}

test('normalizeWaitMs: 0/invalid = off, capped at 1000', () => {
  assert.equal(normalizeWaitMs(undefined), 0);
  assert.equal(normalizeWaitMs('x'), 0);
  assert.equal(normalizeWaitMs(-5), 0);
  assert.equal(normalizeWaitMs(8), 8);
  assert.equal(normalizeWaitMs(5000), 1000);
  assert.equal(DEFAULT_MAX_WGSL_BYTES, 65536);
});

test('activePassWritesSwapchain', () => {
  assert.equal(activePassWritesSwapchain(swapPass()), true);
  assert.equal(activePassWritesSwapchain(offscreenPass()), false);
  const v = offscreenPass();
  v.activeRenderPassDesc.colorAttachments[0].view = v.swapchainView;
  assert.equal(activePassWritesSwapchain(v), true);
  const id = offscreenPass();
  id.activeRenderPassDesc.colorAttachments[0].textureId = 0xffffffff;
  assert.equal(activePassWritesSwapchain(id), true);
});

test('builds a pending swapchain pipeline now; never for offscreen passes', () => {
  const { proc, clock, calls } = fakeProcessor();
  const wait = new PresentPipelineWait({ waitMs: 10, now: () => clock.t });
  assert.equal(wait.tryResolve(proc, offscreenPass(), 9), false);
  assert.equal(calls.length, 0);
  assert.equal(wait.tryResolve(proc, swapPass(), 9), true);
  assert.deepEqual(calls, [['render', 9]]);
  assert.equal(wait.stats.ready, 1);
  assert.equal(wait.stats.waitedMs, 2);
});

test('per-frame budget: stops waiting once X ms were spent, resets next frame', () => {
  const { proc, clock, calls } = fakeProcessor({ compileMs: 6, status: 'started' });
  const wait = new PresentPipelineWait({ waitMs: 10, now: () => clock.t });
  assert.equal(wait.tryResolve(proc, swapPass(), 9), false); // 6 ms, not ready
  assert.equal(wait.tryResolve(proc, swapPass(), 9), false); // 12 ms: one compile may run past X
  assert.equal(wait.tryResolve(proc, swapPass(), 9), false); // budget spent: no call
  assert.equal(calls.length, 2);
  assert.equal(wait.stats.budgetSkips, 1);
  assert.equal(wait.stats.notReady, 2);
  proc.frameCount = 2;
  wait.tryResolve(proc, swapPass(), 9);
  assert.equal(calls.length, 3, 'new frame, new budget');
});

test('large or still-fetching shaders keep the skip path', () => {
  const big = fakeProcessor({ wgslBytes: DEFAULT_MAX_WGSL_BYTES + 1 });
  const w1 = new PresentPipelineWait({ waitMs: 10, now: () => big.clock.t });
  assert.equal(w1.tryResolve(big.proc, swapPass(), 9), false);
  assert.equal(w1.stats.tooLarge, 1);
  assert.equal(big.calls.length, 0);
  const ranged = fakeProcessor({ ranged: true });
  const w2 = new PresentPipelineWait({ waitMs: 10, now: () => ranged.clock.t });
  assert.equal(w2.tryResolve(ranged.proc, swapPass(), 9), false);
  assert.equal(w2.stats.ranged, 1);
  assert.equal(ranged.calls.length, 0);
});

test('off when waitMs is 0; installIfEnabled only installs for > 0', () => {
  const { proc, calls } = fakeProcessor();
  assert.equal(new PresentPipelineWait({ waitMs: 0 }).tryResolve(proc, swapPass(), 9), false);
  assert.equal(calls.length, 0);
  const p = {};
  assert.equal(installIfEnabled(p, 0), null);
  assert.equal(installIfEnabled(p, undefined), null);
  assert.equal(p._presentPipelineWait, undefined);
  const w = installIfEnabled(p, 16);
  assert.equal(p._presentPipelineWait, w);
  assert.equal(w.budgetMs, 16);
});

test('allPasses: builds pending pipelines in offscreen passes too, with no WGSL size limit', () => {
  const { proc, clock, calls } = fakeProcessor({ wgslBytes: DEFAULT_MAX_WGSL_BYTES * 4 });
  const wait = new PresentPipelineWait({ waitMs: 10, now: () => clock.t, allPasses: true });
  assert.equal(wait.tryResolve(proc, offscreenPass(), 9), true);
  assert.deepEqual(calls, [['render', 9]]);
  const swapOnly = new PresentPipelineWait({ waitMs: 10, now: () => clock.t });
  assert.equal(swapOnly.tryResolve(fakeProcessor({ wgslBytes: DEFAULT_MAX_WGSL_BYTES * 4 }).proc, swapPass(), 9), false);
  assert.equal(swapOnly.stats.tooLarge, 1);
});

test('installIfEnabled: third argument selects all passes', () => {
  const a = {};
  assert.equal(installIfEnabled(a, 50, true).allPasses, true);
  const b = {};
  assert.equal(installIfEnabled(b, 50).allPasses, false);
  assert.equal(installIfEnabled({}, 0, true), null);
});
