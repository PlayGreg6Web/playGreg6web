import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const PP = require('../web/workers/present_policy.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');
const {
  PresentPolicy,
  normalizeMode,
  normalizeMaxHoldMs,
  activePassWritesSwapchain,
  decideFrameAction,
  installIfEnabled,
  ACTION_CAPTURE,
  ACTION_RESTORE,
  ACTION_PRESENT,
} = PP;

const SWAPCHAIN_ID = 0xffffffff;

function fakeCanvasTexture(overrides = {}) {
  return { width: 64, height: 32, format: 'bgra8unorm', usage: 0x10 | 0x01, createView: (d) => ({ kind: 'canvasView', d }), ...overrides };
}

function fakeDevice() {
  const log = [];
  const device = {
    log,
    createTexture(desc) {
      const tex = { desc, destroyed: false, createView: () => ({ kind: 'lastGoodView' }), destroy() { this.destroyed = true; } };
      log.push(['createTexture', desc]);
      return tex;
    },
    createBindGroupLayout: (d) => (log.push(['createBindGroupLayout']), { d }),
    createPipelineLayout: (d) => ({ d }),
    createShaderModule: (d) => (log.push(['createShaderModule']), { d }),
    createRenderPipeline: (d) => (log.push(['createRenderPipeline', d.fragment.targets[0].format]), { d }),
    createBindGroup: (d) => (log.push(['createBindGroup']), { d }),
  };
  return device;
}

function fakeEncoder() {
  const ops = [];
  return {
    ops,
    copyTextureToTexture: (src, dst, size) => ops.push(['copy', src, dst, size]),
    beginRenderPass(desc) {
      ops.push(['beginRenderPass', desc]);
      return {
        setPipeline: () => ops.push(['setPipeline']),
        setBindGroup: () => ops.push(['setBindGroup']),
        draw: (n) => ops.push(['draw', n]),
        end: () => ops.push(['end']),
      };
    },
  };
}

function swapchainPassState() {
  return { activePassKind: 'render', activeRenderPassIsSwapchain: true, activeRenderPassDesc: null, swapchainView: {} };
}

function offscreenPassState() {
  return {
    activePassKind: 'render',
    activeRenderPassIsSwapchain: false,
    swapchainView: { kind: 'swap' },
    activeRenderPassDesc: { colorAttachments: [{ view: { kind: 'gbuffer' }, textureId: 7 }] },
  };
}

test('normalizeMode accepts the documented spellings and defaults to always', () => {
  assert.equal(normalizeMode('lastGood'), 'lastGood');
  assert.equal(normalizeMode('last_good'), 'lastGood');
  assert.equal(normalizeMode('LASTGOODANY'), 'lastGoodAny');
  assert.equal(normalizeMode('always'), 'always');
  assert.equal(normalizeMode('bogus'), 'always');
  assert.equal(normalizeMode(undefined), 'always');
  assert.equal(normalizeMaxHoldMs(undefined), PP.DEFAULT_MAX_HOLD_MS);
  assert.equal(normalizeMaxHoldMs(500), 500);
  assert.equal(normalizeMaxHoldMs(10 ** 9), 60000);
});

test('activePassWritesSwapchain covers the swapchain pass, a swapchain attachment and offscreen passes', () => {
  assert.equal(activePassWritesSwapchain(swapchainPassState()), true);
  assert.equal(activePassWritesSwapchain(offscreenPassState()), false);
  const byId = offscreenPassState();
  byId.activeRenderPassDesc.colorAttachments.push({ view: { kind: 'x' }, textureId: SWAPCHAIN_ID });
  assert.equal(activePassWritesSwapchain(byId), true);
  const byView = offscreenPassState();
  byView.activeRenderPassDesc.colorAttachments[0].view = byView.swapchainView;
  assert.equal(activePassWritesSwapchain(byView), true);
  assert.equal(activePassWritesSwapchain({ activePassKind: 'compute', activeRenderPassIsSwapchain: true }), false);
  assert.equal(activePassWritesSwapchain(null), false);
});

test('decideFrameAction: capture good frames, restore bad ones, present after the hold limit', () => {
  const st = { hasLastGood: false, holdStartMs: -1 };
  assert.equal(decideFrameAction('always', true, st, 0, 2000), ACTION_PRESENT);
  assert.equal(decideFrameAction('lastGood', false, st, 0, 2000), ACTION_CAPTURE);
  assert.equal(decideFrameAction('lastGood', true, st, 0, 2000), ACTION_PRESENT, 'no good frame yet');
  st.hasLastGood = true;
  assert.equal(decideFrameAction('lastGood', true, st, 0, 2000), ACTION_RESTORE);
  st.holdStartMs = 100;
  assert.equal(decideFrameAction('lastGood', true, st, 2099, 2000), ACTION_RESTORE);
  assert.equal(decideFrameAction('lastGood', true, st, 2100, 2000), ACTION_PRESENT);
});

test('lastGood ignores skips in offscreen passes; lastGoodAny counts them', () => {
  const swapOnly = new PresentPolicy({ mode: 'lastGood' });
  swapOnly.noteSkippedDraw(offscreenPassState());
  assert.equal(swapOnly._tainted, false);
  swapOnly.noteSkippedDraw(swapchainPassState());
  assert.equal(swapOnly._tainted, true);
  const any = new PresentPolicy({ mode: 'lastGoodAny' });
  any.noteSkippedDraw(offscreenPassState());
  assert.equal(any._tainted, true);
  const off = new PresentPolicy({ mode: 'always' });
  off.noteSkippedDraw(swapchainPassState());
  assert.equal(off._tainted, false);
});

test('good frame copies the canvas; a frame with a skipped swapchain draw draws the copy back', () => {
  let now = 0;
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => now });
  const device = fakeDevice();
  const canvas = fakeCanvasTexture();

  const enc1 = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc1, canvas), ACTION_CAPTURE);
  assert.equal(enc1.ops.length, 1);
  assert.equal(enc1.ops[0][0], 'copy');
  assert.equal(enc1.ops[0][1].texture, canvas);
  assert.deepEqual(enc1.ops[0][3], { width: 64, height: 32, depthOrArrayLayers: 1 });
  const lastGood = enc1.ops[0][2].texture;
  assert.equal(lastGood.desc.format, 'bgra8unorm');
  assert.equal(lastGood.desc.usage, 0x02 | 0x04);

  now = 16;
  policy.noteSkippedDraw(swapchainPassState());
  const enc2 = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc2, canvas), ACTION_RESTORE);
  assert.deepEqual(enc2.ops.map((o) => o[0]), ['beginRenderPass', 'setPipeline', 'setBindGroup', 'draw', 'end']);
  const att = enc2.ops[0][1].colorAttachments[0];
  assert.deepEqual(att.view.d, { format: 'bgra8unorm' }, 'restore targets the base format view');
  assert.equal(att.storeOp, 'store');
  assert.equal(enc2.ops[3][1], 3);
  assert.ok(device.log.some((e) => e[0] === 'createRenderPipeline' && e[1] === 'bgra8unorm'));

  // The next good frame is captured again and the pipeline is reused.
  now = 32;
  const enc3 = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc3, canvas), ACTION_CAPTURE);
  assert.equal(enc3.ops[0][2].texture, lastGood, 'same-size copy texture is reused');
  assert.equal(device.log.filter((e) => e[0] === 'createRenderPipeline').length, 1);
  assert.equal(policy.stats.captured, 2);
  assert.equal(policy.stats.restored, 1);
});

test('hold limit: frames with skipped draws are presented after maxHoldMs until a good frame', () => {
  let now = 0;
  const lines = [];
  const policy = new PresentPolicy({ mode: 'lastGood', maxHoldMs: 100, maxHoldFrames: 5, now: () => now, log: (_l, line) => lines.push(line) });
  const device = fakeDevice();
  const canvas = fakeCanvasTexture();
  policy.finishFrame(device, fakeEncoder(), canvas);
  for (now = 10; now < 110; now += 20) {
    policy.noteSkippedDraw(swapchainPassState());
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_RESTORE, `held at ${now}`);
  }
  policy.noteSkippedDraw(swapchainPassState());
  const enc = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc, canvas), ACTION_PRESENT);
  assert.equal(enc.ops.length, 0);
  assert.equal(policy.stats.holdTimeouts, 1);
  assert.equal(lines.filter((l) => l.includes('no fully rendered frame')).length, 1);
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_PRESENT, 'no stale copy after the timeout');
  assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_CAPTURE);
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_RESTORE, 'holds again after a good frame');
});

test('decideFrameAction: the hold expires only once maxHoldMs and maxHoldFrames are both reached', () => {
  const st = { hasLastGood: true, holdStartMs: 0, holdFrames: 2 };
  assert.equal(decideFrameAction('lastGood', true, st, 9000, 2000, 3), ACTION_RESTORE, 'ms passed, frames not');
  st.holdFrames = 3;
  assert.equal(decideFrameAction('lastGood', true, st, 1000, 2000, 3), ACTION_RESTORE, 'frames passed, ms not');
  assert.equal(decideFrameAction('lastGood', true, st, 2000, 2000, 3), ACTION_PRESENT);
});

test('frames seconds apart (world entry) keep the last good frame instead of expiring at the second one', () => {
  let now = 0;
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => now });
  assert.equal(policy.maxHoldMs, 2000);
  assert.equal(policy.maxHoldFrames, PP.DEFAULT_MAX_HOLD_FRAMES);
  const device = fakeDevice();
  const canvas = fakeCanvasTexture();
  assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_CAPTURE);
  for (let i = 1; i <= 20; i += 1) {
    now = i * 3000;
    policy.noteSkippedDraw(swapchainPassState());
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas), ACTION_RESTORE, `held frame ${i} at ${now} ms`);
  }
  assert.equal(policy.stats.holdTimeouts, 0);
  assert.equal(policy.stats.restored, 20);
});

test('window lines count held frames and why a frame was presented as rendered', () => {
  let now = 0;
  const lines = [];
  const policy = new PresentPolicy({ mode: 'lastGood', maxHoldMs: 10, maxHoldFrames: 1, windowMs: 1000, now: () => now, log: (_l, line) => lines.push(line) });
  const device = fakeDevice();
  const canvas = fakeCanvasTexture();
  policy.noteSkippedDraw(swapchainPassState());
  policy.finishFrame(device, fakeEncoder(), canvas); // no good frame yet
  now = 100;
  policy.finishFrame(device, fakeEncoder(), canvas); // captured
  now = 200;
  policy.noteSkippedDraw(swapchainPassState());
  policy.finishFrame(device, fakeEncoder(), canvas); // held
  now = 300;
  policy.noteSkippedDraw(swapchainPassState());
  policy.finishFrame(device, fakeEncoder(), canvas); // hold expired
  now = 400;
  policy.finishFrame(device, null, canvas); // no encoder
  assert.equal(lines.filter((l) => l.includes('window')).length, 0, 'not before windowMs');
  now = 1000;
  policy.finishFrame(device, fakeEncoder(), canvas);
  const windows = lines.filter((l) => l.startsWith('[present_policy] window'));
  assert.equal(windows.length, 1);
  const line = windows[0];
  for (const part of ['ms=1000', 'mode=lastGood', 'active=1', 'frames=6', 'captured=2', 'held=1', 'tainted_draws=3',
    'presented_tainted=2', 'inactive_no_last_good=1', 'inactive_hold_expired=1', 'inactive_no_canvas=1', 'holding_frames=0']) {
    assert.ok(line.includes(part), `${part} in ${line}`);
  }
  now = 2500;
  policy.finishFrame(device, fakeEncoder(), canvas);
  const next = lines.filter((l) => l.startsWith('[present_policy] window'))[1];
  assert.ok(next.includes('frames=1 captured=1 held=0') && next.includes('ms=1500'), next);
});

test('a resized canvas never gets the old copy; a canvas without COPY_SRC pauses the policy', () => {
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => 0 });
  const device = fakeDevice();
  policy.finishFrame(device, fakeEncoder(), fakeCanvasTexture());
  policy.noteSkippedDraw(swapchainPassState());
  const enc = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc, fakeCanvasTexture({ width: 128 })), ACTION_PRESENT);
  assert.equal(enc.ops.length, 0);

  const lines = [];
  const noCopy = new PresentPolicy({ mode: 'lastGood', now: () => 0, log: (_l, line) => lines.push(line) });
  const enc2 = fakeEncoder();
  assert.equal(noCopy.finishFrame(device, enc2, fakeCanvasTexture({ usage: 0x10 })), ACTION_PRESENT);
  assert.equal(noCopy.finishFrame(device, enc2, fakeCanvasTexture({ usage: 0x10 })), ACTION_PRESENT);
  assert.equal(enc2.ops.length, 0);
  assert.equal(noCopy.enabled, true, 'paused, not off');
  assert.equal(noCopy.snapshot().active, false);
  assert.equal(lines.length, 1, 'one warning per canvas size/format');
});

test('resizing or reformatting the canvas during a hold resets holdFrames to 0', () => {
  let now = 0;
  const policy = new PresentPolicy({ mode: 'lastGood', maxHoldMs: 5000, maxHoldFrames: 10, now: () => now });
  const device = fakeDevice();
  const baseCanvas = fakeCanvasTexture();

  assert.equal(policy.finishFrame(device, fakeEncoder(), baseCanvas), ACTION_CAPTURE);
  now = 16;
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), baseCanvas), ACTION_RESTORE);
  now = 32;
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), baseCanvas), ACTION_RESTORE);
  assert.equal(policy._state.holdFrames, 2);

  now = 48;
  policy.noteSkippedDraw(swapchainPassState());
  const resized = fakeCanvasTexture({ width: 128 });
  assert.equal(policy.finishFrame(device, fakeEncoder(), resized), ACTION_PRESENT);
  assert.equal(policy._state.hasLastGood, false);
  assert.equal(policy._state.holdStartMs, -1);
  assert.equal(policy._state.holdFrames, 0);
  assert.equal(policy.stats.inactiveRestoreFailed, 1);
  assert.ok(policy.windowLine(now).includes('holding_frames=0'));

  now = 64;
  assert.equal(policy.finishFrame(device, fakeEncoder(), resized), ACTION_CAPTURE);
  now = 80;
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), resized), ACTION_RESTORE);
  assert.equal(policy._state.holdFrames, 1);

  now = 96;
  policy.noteSkippedDraw(swapchainPassState());
  const reformatted = fakeCanvasTexture({ width: 128, format: 'rgba8unorm' });
  assert.equal(policy.finishFrame(device, fakeEncoder(), reformatted), ACTION_PRESENT);
  assert.equal(policy._state.hasLastGood, false);
  assert.equal(policy._state.holdStartMs, -1);
  assert.equal(policy._state.holdFrames, 0);
  assert.equal(policy.stats.inactiveRestoreFailed, 2);
  assert.ok(policy.windowLine(now).includes('holding_frames=0'));
});

// Stub WgpuSwapchain-like context: keeps COPY_SRC only until the first visible frame unless the
// usage is explicit, like wgpu_swapchain.js (`preserveCopySrcUntilVisible`).
function stubSwapchain() {
  const sc = {
    _explicitUsage: null,
    firstVisible: false,
    width: 64,
    usage: 0x10 | 0x01,
    configures: [],
    configure(cfg) {
      sc.configures.push(cfg);
      if (cfg.usage !== undefined) sc._explicitUsage = cfg.usage;
      if (cfg.width !== undefined) sc.width = cfg.width;
      const base = sc._explicitUsage !== null ? sc._explicitUsage : 0x10;
      sc.usage = sc.firstVisible ? base : base | 0x01;
    },
    texture: () => fakeCanvasTexture({ width: sc.width, usage: sc.usage }),
  };
  return sc;
}

test('a reconfigure without COPY_SRC re-arms lastGood instead of disabling it for the run', () => {
  const device = fakeDevice();
  const deferred = [];
  const lines = [];
  const sc = stubSwapchain();
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => 0, defer: (fn) => deferred.push(fn), log: (_l, line) => lines.push(line), ensureCopySrc: () => PP.ensureSwapchainCopySrc({ _swapchain: sc }) });
  sc.firstVisible = true;
  sc.configure({ width: 96 }); // resize after the first visible frame drops COPY_SRC
  assert.equal(sc.usage & 0x01, 0);
  assert.equal(policy.finishFrame(device, fakeEncoder(), sc.texture()), ACTION_PRESENT);
  assert.equal(sc.configures.length, 1, 'no reconfigure while this frame still uses the texture');
  assert.equal(deferred.length, 1);
  deferred.shift()();
  assert.equal(sc.usage & 0x01, 0x01, 'COPY_SRC requested back as explicit usage');
  const enc = fakeEncoder();
  assert.equal(policy.finishFrame(device, enc, sc.texture()), ACTION_CAPTURE, 're-armed');
  assert.equal(policy.snapshot().active, true);
  assert.equal(policy.stats.rearms, 1);
  sc.configure({ width: 128 }); // a later resize keeps the explicit COPY_SRC
  assert.equal(policy.finishFrame(device, fakeEncoder(), sc.texture()), ACTION_CAPTURE);
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(device, fakeEncoder(), sc.texture()), ACTION_RESTORE);
  assert.equal(deferred.length, 0);
  assert.ok(lines.some((l) => l.includes('re-armed')));
});

test('installIfEnabled pins COPY_SRC on the processor swapchain', () => {
  const sc = stubSwapchain();
  const proc = { _swapchain: sc, _logDiagnostic() {} };
  installIfEnabled(proc, 'lastGood');
  sc.firstVisible = true;
  sc.configure({ width: 200 });
  assert.equal(sc.usage & 0x01, 0x01);
  assert.equal(PP.ensureSwapchainCopySrc({ _swapchain: sc }), true);
  assert.equal(PP.ensureSwapchainCopySrc({}), false);
});

test('a new device drops the old copy and resources', () => {
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => 0 });
  const d1 = fakeDevice();
  const canvas = fakeCanvasTexture();
  policy.finishFrame(d1, fakeEncoder(), canvas);
  const old = policy._lastGood;
  const d2 = fakeDevice();
  policy.noteSkippedDraw(swapchainPassState());
  assert.equal(policy.finishFrame(d2, fakeEncoder(), canvas), ACTION_PRESENT);
  assert.equal(old.destroyed, true);
});

test('installIfEnabled installs only for a non-always mode', () => {
  const p1 = {};
  assert.equal(installIfEnabled(p1, undefined), null);
  assert.equal(installIfEnabled(p1, 'always'), null);
  assert.equal(installIfEnabled(p1, { mode: 'nope' }), null);
  assert.equal(p1._presentPolicy, undefined);
  const p2 = { _logDiagnostic() {} };
  const pol = installIfEnabled(p2, { mode: 'lastGood', maxHoldMs: 750 });
  assert.equal(p2._presentPolicy, pol);
  assert.equal(pol.maxHoldMs, 750);
  assert.equal(pol.snapshot().mode, 'lastGood');
});

test('WgpuCommandProcessor._executePresentRenderDraw reports skipped draws to the policy', () => {
  const noted = [];
  const ps = swapchainPassState();
  const fake = {
    _diagnosticsTracker: null,
    _presentState: ps,
    _skippedDrawCount: 0,
    _pendingAsyncPipelineSkips: 0,
    _presentPolicy: { noteSkippedDraw: (s) => noted.push(s) },
    _passDispatch: {
      executePresentRenderDraw(proc, op) {
        if (op === 'pending') proc._pendingAsyncPipelineSkips += 1;
        if (op === 'failed') proc._skippedDrawCount += 1;
      },
    },
  };
  const draw = WgpuCommandProcessor.prototype._executePresentRenderDraw;
  draw.call(fake, 'ok', {}, false);
  assert.equal(noted.length, 0);
  draw.call(fake, 'pending', {}, false);
  draw.call(fake, 'failed', {}, true);
  assert.deepEqual(noted, [ps, ps]);
  fake._presentPolicy = null;
  draw.call(fake, 'failed', {}, true);
  assert.equal(noted.length, 2);
});

test('async pipeline drops (render or compute, any pass) hold the frame in lastGood and lastGoodAny', () => {
  for (const mode of ['lastGood', 'lastGoodAny']) {
    let now = 0;
    const lines = [];
    const policy = new PresentPolicy({ mode, maxHoldMs: 100, maxHoldFrames: 3, windowMs: 1000, now: () => now, log: (_l, line) => lines.push(line) });
    const device = fakeDevice();
    const canvas = fakeCanvasTexture();
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, 0), ACTION_CAPTURE, `${mode}: clean frame updates last good`);
    now = 10;
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, 500), ACTION_RESTORE, `${mode}: only async drops, held`);
    now = 20;
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, 500), ACTION_CAPTURE, `${mode}: count unchanged, clean`);
    assert.equal(policy.stats.asyncSkips, 500);
    assert.equal(policy.stats.asyncTaintedFrames, 1);
    assert.equal(policy.stats.taintedDraws, 0);
    // Long compile phase: held for maxHoldMs and maxHoldFrames, then presented as rendered.
    let total = 500;
    for (now = 30; now < 130; now += 30) {
      total += 7;
      assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, total), ACTION_RESTORE, `${mode}: held at ${now}`);
    }
    total += 7;
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, total), ACTION_PRESENT, `${mode}: hold expired`);
    assert.equal(policy.stats.holdTimeouts, 1);
    total += 7;
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, total), ACTION_PRESENT, `${mode}: no good frame yet, not pinned`);
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, total), ACTION_CAPTURE);
    now = 1000;
    policy.finishFrame(device, fakeEncoder(), canvas, total);
    const line = lines.find((l) => l.startsWith('[present_policy] window'));
    assert.ok(line && line.includes('async_skips=542') && line.includes('async_frames=7'), line);
  }
});

test('no good frame yet: frames with async drops are presented as rendered, never pinned', () => {
  const policy = new PresentPolicy({ mode: 'lastGood', now: () => 0 });
  const device = fakeDevice();
  const canvas = fakeCanvasTexture();
  for (let i = 1; i <= 200; i += 1) {
    assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, i), ACTION_PRESENT);
  }
  assert.equal(policy.stats.inactiveNoLastGood, 200);
  assert.equal(policy.finishFrame(device, fakeEncoder(), canvas, 0), ACTION_CAPTURE, 'a reset counter rebases, not taints');
});
