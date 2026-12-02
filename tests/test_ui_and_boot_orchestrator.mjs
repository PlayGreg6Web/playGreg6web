import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import { HudController } from '../web/ui/hud_controller.js';
import { DEFAULT_GAMEPLAY_RENDER_INTERVAL_MS } from '../web/ui/hud_constants.js';
import { ViewportUxController, createViewportUxController } from '../web/ui/viewport_ux.js';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

const { SplashOverlayController } = require('../web/ui/splash_overlay.js');
const {
  BootOrchestrator,
  BOOT_PHASE,
  BOOT_MILESTONE_STATE,
  BOOT_MODE,
} = require('../web/runtime/boot_orchestrator.js');
const {
  PgimPreloader,
  PGIM_MAGIC_BYTES,
  PGIM_VERSION,
  PGIM_HEADER_BYTES,
  PGIM_SECTION_ENTRY_BYTES,
  PGIM_PAGE_SIZE,
} = require('../web/runtime/pgim_preloader.js');

function createTrackedElement(tag = 'div', initialClasses = []) {
  const classes = new Set(initialClasses);
  const attrs = new Map();
  const listeners = new Map();
  let text = '';
  let title = '';
  let hidden = false;
  const counts = {
    textWrites: 0,
    titleWrites: 0,
    hiddenWrites: 0,
    attrWrites: 0,
    datasetWrites: 0,
  };

  const datasetTarget = {};
  const dataset = new Proxy(datasetTarget, {
    set(obj, prop, val) {
      counts.datasetWrites += 1;
      obj[prop] = val;
      return true;
    },
  });

  const el = {
    tagName: tag.toUpperCase(),
    counts,
    dataset,
    style: {
      setProperty(k, v) {
        this[k] = String(v);
      },
      removeProperty(k) {
        delete this[k];
      },
    },
    attrs,
    width: 1920,
    height: 1080,
    get textContent() {
      return text;
    },
    set textContent(v) {
      counts.textWrites += 1;
      text = String(v);
    },
    get title() {
      return title;
    },
    set title(v) {
      counts.titleWrites += 1;
      title = String(v);
    },
    get hidden() {
      return hidden;
    },
    set hidden(v) {
      counts.hiddenWrites += 1;
      hidden = Boolean(v);
    },
    get className() {
      return Array.from(classes).join(' ');
    },
    set className(v) {
      classes.clear();
      for (const tok of String(v || '').split(/\s+/)) {
        if (tok) classes.add(tok);
      }
    },
    classList: {
      add(...names) {
        for (const n of names) classes.add(n);
      },
      remove(...names) {
        for (const n of names) classes.delete(n);
      },
      contains(name) {
        return classes.has(name);
      },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) {
            classes.delete(name);
            return false;
          }
          classes.add(name);
          return true;
        }
        if (force) {
          classes.add(name);
          return true;
        }
        classes.delete(name);
        return false;
      },
    },
    setAttribute(k, v) {
      counts.attrWrites += 1;
      attrs.set(k, String(v));
    },
    getAttribute(k) {
      return attrs.has(k) ? attrs.get(k) : null;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      if (listeners.has(type)) listeners.get(type).delete(fn);
    },
    dispatch(type, event = {}) {
      const set = listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) {
        fn(event);
      }
    },
    listenerCount(type) {
      if (type) return listeners.has(type) ? listeners.get(type).size : 0;
      let total = 0;
      for (const set of listeners.values()) total += set.size;
      return total;
    },
  };
  return el;
}

function createEventTargetDoc() {
  const listeners = new Map();
  return {
    pointerLockElement: null,
    fullscreenElement: null,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      if (listeners.has(type)) listeners.get(type).delete(fn);
    },
    dispatch(type, event = {}) {
      const set = listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) {
        fn(event);
      }
    },
    listenerCount(type) {
      if (type) return listeners.has(type) ? listeners.get(type).size : 0;
      let total = 0;
      for (const set of listeners.values()) total += set.size;
      return total;
    },
  };
}

function buildMinimalPgimBuffer() {
  const fileSize = PGIM_HEADER_BYTES;
  const out = new Uint8Array(fileSize);
  const view = new DataView(out.buffer);
  out.set(PGIM_MAGIC_BYTES, 0);
  view.setUint32(4, PGIM_VERSION, true);
  view.setUint32(8, PGIM_HEADER_BYTES, true);
  view.setUint32(12, PGIM_SECTION_ENTRY_BYTES, true);
  view.setUint32(16, 0, true); // flags
  view.setUint32(20, PGIM_PAGE_SIZE, true);
  view.setBigUint64(24, 0x140000000n, true); // imageBase
  view.setUint32(32, 0x4000, true); // sizeOfImage
  view.setUint32(36, 0x1000, true); // sectionAlignment
  view.setUint32(40, 0x1000, true); // entryPointRva
  view.setUint32(44, 0, true); // sectionCount
  view.setUint32(48, 0, true); // dir64Count
  view.setUint32(52, 0, true); // highlowCount
  view.setBigUint64(56, BigInt(fileSize), true); // fileSize
  return out;
}

test('HudController (?hud=0 strict capture mode): zero DOM writes while hidden, internal telemetry live, full flush on reveal', () => {
  let nowMs = 1000;
  const hudRootEl = createTrackedElement('aside');
  const bootModeBadge = createTrackedElement('span');
  const framesEl = createTrackedElement('span');
  const fpsEl = createTrackedElement('span');
  const pillFpsEl = createTrackedElement('span');
  const bootStageEl = createTrackedElement('span');
  const staleBuildBadge = createTrackedElement('span');
  const scriptedInputBadge = createTrackedElement('span');

  const controller = new HudController({
    bootMode: 'real-wasm64',
    visible: false,
    skipHiddenDomWrites: true,
    now: () => nowMs,
    displayElements: {
      hudRootEl,
      bootModeBadge,
      framesEl,
      fpsEl,
      pillFpsEl,
      bootStageEl,
      staleBuildBadge,
      scriptedInputBadge,
    },
  });

  // Initial hide marks root hidden once without touching any telemetry/badge nodes.
  assert.equal(hudRootEl.hidden, true);
  assert.equal(hudRootEl.getAttribute('aria-hidden'), 'true');
  assert.equal(hudRootEl.dataset.hudVisible, 'false');
  assert.equal(controller.getSkipHiddenDomWrites(), true);

  const initialDomWrites = controller.domWrites;
  assert.equal(framesEl.counts.textWrites, 0);
  assert.equal(fpsEl.counts.textWrites, 0);
  assert.equal(pillFpsEl.counts.textWrites, 0);
  assert.equal(bootStageEl.counts.textWrites, 0);
  assert.equal(staleBuildBadge.counts.textWrites, 0);
  assert.equal(scriptedInputBadge.counts.textWrites, 0);

  // Simulate 120 frames across 2 seconds (well past 500 ms) while ?hud=0 is active.
  for (let i = 1; i <= 120; i += 1) {
    nowMs += 16.67;
    controller.updateTelemetry({
      gpu: { presentCount: i, fps: 60 },
      memory: { jsHeapUsedMb: 256, liveBufferBytes: 64 * 1024 * 1024 },
    });
  }
  controller.setStaleBuildStatus('runtime.wasm is older than source tree');
  controller.setScriptedInputStatus('menu-flow');

  // Strictly ZERO DOM writes occurred during all hidden updates.
  assert.equal(controller.domWrites, initialDomWrites);
  assert.equal(framesEl.counts.textWrites, 0);
  assert.equal(fpsEl.counts.textWrites, 0);
  assert.equal(pillFpsEl.counts.textWrites, 0);
  assert.equal(staleBuildBadge.counts.textWrites, 0);
  assert.equal(scriptedInputBadge.counts.textWrites, 0);

  // Internal telemetry state remained 100% live.
  assert.equal(controller.getTelemetry().gpu.presentCount, 120);
  assert.equal(controller.getStaleBuildStatus().stale, true);
  assert.equal(controller.getScriptedInputStatus(), 'menu-flow');

  // Revealing HUD (e.g. pressing F3) flushes every deferred DOM node cleanly.
  controller.setVisible(true);
  assert.equal(hudRootEl.hidden, false);
  assert.equal(framesEl.textContent, '120');
  assert.equal(pillFpsEl.textContent, '60 fps');
  assert.equal(staleBuildBadge.hidden, false);
  assert.equal(staleBuildBadge.textContent, 'STALE BUILD');
  assert.equal(scriptedInputBadge.hidden, false);
  assert.equal(scriptedInputBadge.textContent, 'Scripted input: menu-flow');

  controller.destroy();
});

test('HudController (collapsed #hud.collapsed): skips hidden #hud-body writes, updates header pills, and flushes on expand', () => {
  let nowMs = 5000;
  const hudRootEl = createTrackedElement('aside', ['collapsed']);
  const bootModeBadge = createTrackedElement('span');
  const pillFpsEl = createTrackedElement('span');
  const framesEl = createTrackedElement('span');
  const fpsEl = createTrackedElement('span');
  const bootStageEl = createTrackedElement('span');
  const gpuAdapterEl = createTrackedElement('span');

  const controller = new HudController({
    bootMode: 'real-wasm64',
    visible: true,
    minRenderIntervalMs: DEFAULT_GAMEPLAY_RENDER_INTERVAL_MS,
    now: () => nowMs,
    displayElements: {
      hudRootEl,
      bootModeBadge,
      pillFpsEl,
      framesEl,
      fpsEl,
      bootStageEl,
      gpuAdapterEl,
    },
  });

  assert.equal(DEFAULT_GAMEPLAY_RENDER_INTERVAL_MS, 250);
  assert.equal(controller.isCollapsed(), true);

  const framesWritesBefore = framesEl.counts.textWrites;
  const fpsWritesBefore = fpsEl.counts.textWrites;
  const adapterWritesBefore = gpuAdapterEl.counts.textWrites;

  // 4 Hz gameplay updates while collapsed update header pill only, skipping #hud-body nodes.
  nowMs += 300;
  controller.updateTelemetry({
    gpu: { presentCount: 300, fps: 59, gpuAdapter: 'NVIDIA RTX 4090' },
  });
  nowMs += 300;
  controller.updateTelemetry({
    gpu: { presentCount: 318, fps: 60, gpuAdapter: 'NVIDIA RTX 4090' },
  });

  assert.equal(pillFpsEl.textContent, '60 fps');
  assert.equal(framesEl.counts.textWrites, framesWritesBefore, 'framesEl inside #hud-body skipped while collapsed');
  assert.equal(fpsEl.counts.textWrites, fpsWritesBefore, 'fpsEl inside #hud-body skipped while collapsed');
  assert.equal(gpuAdapterEl.counts.textWrites, adapterWritesBefore, 'gpuAdapterEl inside #hud-body skipped while collapsed');

  // Rapid 60 fps updates within 250 ms throttle window incur zero extra DOM writes.
  const writesBeforeBurst = controller.domWrites;
  for (let i = 1; i <= 10; i += 1) {
    nowMs += 16;
    controller.updateTelemetry({ gpu: { presentCount: 318 + i, fps: 60 } });
  }
  assert.equal(controller.domWrites, writesBeforeBurst);

  // Expanding HUD immediately flushes all deferred #hud-body telemetry.
  controller.setCollapsed(false);
  assert.equal(controller.isCollapsed(), false);
  assert.equal(hudRootEl.classList.contains('collapsed'), false);
  assert.equal(framesEl.textContent, '328');
  assert.equal(gpuAdapterEl.textContent, 'nvidia rtx 4090');

  controller.destroy();
});

test('SplashOverlayController: zero DOM writes in setScriptedInput when hidden under ?hud=0 or dismissed', () => {
  const makeNode = (tag) => {
    const el = createTrackedElement(tag);
    el.children = [];
    el.appendChild = (child) => {
      el.children.push(child);
      child.parentNode = el;
      return child;
    };
    el.removeChild = (child) => {
      const idx = el.children.indexOf(child);
      if (idx >= 0) el.children.splice(idx, 1);
      child.parentNode = null;
      return child;
    };
    el.remove = () => {
      if (el.parentNode) el.parentNode.removeChild(el);
    };
    el.querySelector = () => null;
    return el;
  };
  const body = makeNode('body');
  const head = makeNode('head');
  const container = makeNode('div');
  body.appendChild(container);
  const doc = {
    body,
    head,
    createElement: (tag) => makeNode(tag),
    getElementById: () => null,
    querySelector: () => null,
  };

  const controller = new SplashOverlayController({
    documentObj: doc,
    container,
    visible: false,
    autoInjectStyles: false,
  });

  const root = controller.getState().root;
  const writesAfterInit = root.counts.attrWrites + root.counts.hiddenWrites + root.counts.datasetWrites;
  controller.setScriptedInput('menu-flow');
  assert.equal(controller.getState().scriptedInputPreset, 'menu-flow');
  assert.equal(root.counts.attrWrites + root.counts.hiddenWrites + root.counts.datasetWrites, writesAfterInit);

  controller.destroy();
});

test('ViewportUxController + HudController.bindViewport: safe AudioContext unlock, Pointer Lock fallback/error handling, never swallows Escape, lossless canvas, zero leaked listeners', async () => {
  const canvas = createTrackedElement('canvas');
  const doc = createEventTargetDoc();
  const win = createEventTargetDoc();

  // Suspended AudioContext (Chrome Iter 2 scenario: suspended before user gesture).
  let resumeCalls = 0;
  let failFirstResume = true;
  const audioCtx = {
    state: 'suspended',
    async resume() {
      resumeCalls += 1;
      if (failFirstResume) {
        failFirstResume = false;
        throw new Error('NotAllowedError: play blocked before gesture');
      }
      this.state = 'running';
    },
  };

  // Pointer Lock API: rejects unadjustedMovement with NotSupportedError, then succeeds on fallback.
  const lockCalls = [];
  canvas.requestPointerLock = (opts) => {
    lockCalls.push(opts || null);
    if (opts && opts.unadjustedMovement) {
      const err = new Error('unadjustedMovement unsupported');
      err.name = 'NotSupportedError';
      return Promise.reject(err);
    }
    doc.pointerLockElement = canvas;
    doc.dispatch('pointerlockchange');
    return Promise.resolve();
  };
  doc.exitPointerLock = () => {
    doc.pointerLockElement = null;
    doc.dispatch('pointerlockchange');
  };

  // Fullscreen API: rejects once (headless Chrome), succeeds next.
  let failFullscreen = true;
  canvas.requestFullscreen = () => {
    if (failFullscreen) {
      failFullscreen = false;
      return Promise.reject(new Error('Fullscreen not allowed in headless mode'));
    }
    doc.fullscreenElement = canvas;
    doc.dispatch('fullscreenchange');
    return Promise.resolve();
  };
  doc.exitFullscreen = () => {
    doc.fullscreenElement = null;
    doc.dispatch('fullscreenchange');
    return Promise.resolve();
  };

  const lockEvents = [];
  const hud = new HudController({ bootMode: 'real-wasm64' });
  const unbind = hud.bindViewport(canvas, {
    documentObj: doc,
    windowObj: win,
    audioContext: audioCtx,
    onPointerLockChange: (locked) => lockEvents.push(locked),
  });

  // 1. First unlock attempt rejects cleanly (zero unhandled rejection), retries on next gesture.
  const firstUnlock = await hud.unlockAudio('manual');
  assert.equal(firstUnlock.ok, false);
  assert.equal(firstUnlock.state, 'suspended');
  assert.equal(resumeCalls, 1);

  // 2. Canvas click unlocks audio AND acquires Pointer Lock via unadjustedMovement fallback.
  canvas.dispatch('click', { button: 0 });
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(audioCtx.state, 'running');
  assert.equal(hud.getViewportState().audioUnlocked, true);
  assert.equal(hud.getViewportState().pointerLocked, true);
  assert.equal(canvas.dataset.pointerLocked, 'true');
  assert.equal(canvas.dataset.audioUnlocked, 'true');
  assert.equal(lockCalls.length, 2);
  assert.deepEqual(lockCalls[0], { unadjustedMovement: true });
  assert.equal(lockCalls[1], null);
  assert.deepEqual(lockEvents, [true]);

  // 3. Pressing Escape is NEVER swallowed (preventDefault must NOT be called).
  let escapePrevented = false;
  win.dispatch('keydown', {
    key: 'Escape',
    preventDefault() {
      escapePrevented = true;
    },
  });
  assert.equal(escapePrevented, false);

  // Browser releases pointer lock on Escape -> state & dataset sync cleanly.
  doc.pointerLockElement = null;
  doc.dispatch('pointerlockchange');
  assert.equal(hud.getViewportState().pointerLocked, false);
  assert.equal(canvas.dataset.pointerLocked, 'false');

  // 4. Declined / headless Pointer Lock rejection never throws unhandled rejection.
  canvas.requestPointerLock = () => {
    const err = new Error('User exited lock before completion');
    err.name = 'SecurityError';
    return Promise.reject(err);
  };
  const declined = await hud.requestPointerLock();
  assert.equal(declined.ok, false);
  assert.equal(declined.locked, false);
  assert.match(declined.error, /User exited lock/);

  // 5. Fullscreen handles rejection cleanly, then succeeds and exits cleanly.
  const fsDenied = await hud.toggleFullscreen();
  assert.equal(fsDenied.ok, false);
  assert.equal(fsDenied.fullscreen, false);

  const fsOk = await hud.toggleFullscreen();
  assert.equal(fsOk.ok, true);
  assert.equal(fsOk.fullscreen, true);
  assert.equal(canvas.dataset.fullscreen, 'true');

  const fsExit = await hud.toggleFullscreen();
  assert.equal(fsExit.ok, true);
  assert.equal(fsExit.fullscreen, false);
  assert.equal(canvas.dataset.fullscreen, 'false');

  // 6. 100% lossless invariant: canvas resolution is NEVER modified.
  assert.equal(canvas.width, 1920);
  assert.equal(canvas.height, 1080);

  // 7. Zero leaked listeners after unbind / destroy.
  assert.ok(canvas.listenerCount() > 0);
  assert.ok(doc.listenerCount() > 0);
  unbind();
  assert.equal(canvas.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
  assert.equal(win.listenerCount(), 0);
  assert.equal(hud.getViewportState(), null);

  hud.destroy();
});

test('ViewportUxController: coalesces concurrent AudioContext.resume() calls and handles missing Pointer Lock API gracefully', async () => {
  const canvas = createTrackedElement('canvas');
  const doc = createEventTargetDoc();
  let resumeCalls = 0;
  let resolveResume;
  const audioCtx = {
    state: 'suspended',
    resume() {
      resumeCalls += 1;
      return new Promise((resolve) => {
        resolveResume = () => {
          this.state = 'running';
          resolve();
        };
      });
    },
  };

  const ux = createViewportUxController({
    canvas,
    documentObj: doc,
    windowObj: null,
    audioContext: audioCtx,
  });

  const p1 = ux.unlockAudio('click-1');
  const p2 = ux.unlockAudio('click-2');
  assert.equal(resumeCalls, 1, 'concurrent unlockAudio calls must coalesce into one resume()');
  resolveResume();
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.unlocked, true);
  assert.equal(r2.unlocked, true);

  // Missing requestPointerLock returns unsupported cleanly without throwing.
  const noLock = await ux.requestPointerLock();
  assert.equal(noLock.ok, false);
  assert.equal(noLock.unsupported, true);

  ux.destroy();
  assert.equal(canvas.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
});

test('BootOrchestrator: monotonic PGIM_LOAD -> FIRST_PRESENT -> FIRST_VISIBLE_FRAME -> INGAME transitions & holdUntilVisible splash cooperation', async () => {
  const milestones = [];
  const tracer = {
    stage: null,
    readyForSplash: false,
    markMilestone(name) {
      milestones.push(name);
      this.stage = name;
      if (name === 'FIRST_PRESENT') this.readyForSplash = true;
    },
    ingestLogLine(line) {
      if (typeof line === 'string' && line.includes('FIRST_VISIBLE_FRAME')) {
        this.markMilestone('FIRST_VISIBLE_FRAME');
        return { milestone: 'FIRST_VISIBLE_FRAME' };
      }
      if (typeof line === 'string' && line.includes('IN_GAME')) {
        this.markMilestone('IN_GAME');
        return { milestone: 'IN_GAME' };
      }
      return null;
    },
    getSummary() {
      return { stage: this.stage, readyForSplash: this.readyForSplash, milestones: [...milestones] };
    },
  };

  const overlayCalls = [];
  const overlay = {
    holdUntilVisible: true,
    getState() {
      return { holdUntilVisible: this.holdUntilVisible };
    },
    init() { overlayCalls.push('init'); },
    update() {},
    updateProgress() {},
    updateTracer() {},
    onFirstPresent() { overlayCalls.push('onFirstPresent'); },
    notifyFirstVisibleFrame() { overlayCalls.push('notifyFirstVisibleFrame'); },
    dismiss() { overlayCalls.push('dismiss'); },
    destroy() { overlayCalls.push('destroy'); },
  };

  let onVisibleCount = 0;
  let onInGameCount = 0;
  const orch = new BootOrchestrator({
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({
        hasWasmBinary: true,
        runtimeWasmUrl: '/dist/runtime.wasm',
        pgimUrl: '/game/game.pgim',
      }),
    }),
    preloader: {
      async preloadBootBundle({ onProgress }) {
        onProgress?.({ phase: 'complete', asset: 'pgim', loadedBytes: 80, totalBytes: 80, pct: 100 });
        return { pgim: { bytes: buildMinimalPgimBuffer() }, bytesLoaded: 80 };
      },
    },
    bootTracer: tracer,
    splashOverlay: overlay,
    onLaunchRuntime: async () => {},
    onFirstVisibleFrame: () => { onVisibleCount += 1; },
    onInGame: () => { onInGameCount += 1; },
  });

  const startRes = await orch.start();
  assert.equal(startRes.ok, true);
  assert.equal(orch.getState().milestoneState, BOOT_MILESTONE_STATE.PGIM_LOAD);

  // Duplicate start() while already running returns alreadyStarted cleanly.
  const dupRes = await orch.start();
  assert.equal(dupRes.alreadyStarted, true);

  // FIRST_PRESENT respects holdUntilVisible: calls overlay.onFirstPresent instead of dismiss().
  orch.notifyFirstPresent();
  assert.equal(orch.getState().phase, BOOT_PHASE.PRESENTING);
  assert.equal(orch.getState().milestoneState, BOOT_MILESTONE_STATE.FIRST_PRESENT);
  assert.equal(orch.getState().firstPresent, true);
  assert.equal(orch.getState().firstVisibleFrame, false);
  assert.ok(overlayCalls.includes('onFirstPresent'));
  assert.ok(!overlayCalls.includes('dismiss'));

  // Runtime log FIRST_VISIBLE_FRAME advances cleanly and releases splash.
  orch.feedRuntimeLog('[boot] FIRST_VISIBLE_FRAME luma=42');
  assert.equal(orch.getState().milestoneState, BOOT_MILESTONE_STATE.FIRST_VISIBLE_FRAME);
  assert.equal(orch.getState().firstVisibleFrame, true);
  assert.equal(onVisibleCount, 1);
  assert.ok(overlayCalls.includes('notifyFirstVisibleFrame'));

  // Idempotent duplicate FIRST_VISIBLE_FRAME does not double-fire callback.
  const dupVis = orch.notifyFirstVisibleFrame();
  assert.equal(dupVis.alreadyVisible, true);
  assert.equal(onVisibleCount, 1);

  // Runtime log IN_GAME advances to INGAME cleanly.
  orch.feedRuntimeLog('[boot] IN_GAME active');
  assert.equal(orch.getState().milestoneState, BOOT_MILESTONE_STATE.INGAME);
  assert.equal(orch.getState().inGame, true);
  assert.equal(onInGameCount, 1);

  // reset() clears all milestone flags back to IDLE.
  orch.reset();
  assert.equal(orch.getState().phase, BOOT_PHASE.IDLE);
  assert.equal(orch.getState().milestoneState, BOOT_MILESTONE_STATE.IDLE);
  assert.equal(orch.getState().firstPresent, false);
  assert.equal(orch.getState().firstVisibleFrame, false);
  assert.equal(orch.getState().inGame, false);

  orch.destroy();
});

test('BootOrchestrator: stale session resolving after reset()+start() releases stale bundle and never clobbers session 2', async () => {
  let preloadCall = 0;
  let resolveSession1;
  let session2LaunchedBundle = null;

  const staleBuf = buildMinimalPgimBuffer();
  const freshBuf = buildMinimalPgimBuffer();

  const orch = new BootOrchestrator({
    releasePreloadBuffers: false,
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({
        hasWasmBinary: true,
        runtimeWasmUrl: '/dist/runtime.wasm',
        pgimUrl: '/game/game.pgim',
      }),
    }),
    preloader: {
      preloadBootBundle() {
        preloadCall += 1;
        if (preloadCall === 1) {
          // Non-cooperative slow preload that ignores AbortSignal and resolves later!
          return new Promise((resolve) => {
            resolveSession1 = () => resolve({ pgim: { bytes: staleBuf }, tag: 'session-1', bytesLoaded: staleBuf.byteLength });
          });
        }
        return Promise.resolve({ pgim: { bytes: freshBuf }, tag: 'session-2', bytesLoaded: freshBuf.byteLength });
      },
    },
    onLaunchRuntime: async (payload) => {
      session2LaunchedBundle = payload.bundle;
    },
  });

  const p1 = orch.start();
  // Wait until session 1 enters PRELOADING.
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(preloadCall, 1);

  // Reset and immediately start session 2 before session 1 resolves.
  orch.reset();
  const res2 = await orch.start();
  assert.equal(res2.ok, true);
  assert.equal(res2.bootMode, BOOT_MODE.WASM_GUEST);
  assert.equal(session2LaunchedBundle.tag, 'session-2');
  assert.equal(orch.getState().bundle.tag, 'session-2');

  // Now stale session 1 resolves — must NOT overwrite session 2's bundle or stats!
  resolveSession1();
  const res1 = await p1;
  assert.equal(res1.ok, false);
  assert.equal(res1.aborted, true);
  assert.equal(orch.getState().bundle.tag, 'session-2');

  orch.destroy();
});

test('PgimPreloader: post-dispose rejects with zero network fetches, non-ok cancels response body, and partial boot-bundle failure releases fulfilled buffers', async () => {
  // 1. Disposed preloader makes zero fetch calls.
  let fetchCalls = 0;
  const disposedPreloader = new PgimPreloader({
    fetchImpl: async () => {
      fetchCalls += 1;
      throw new Error('should never fetch after dispose');
    },
  });
  disposedPreloader.dispose();

  await assert.rejects(
    () => disposedPreloader.preloadGuestImage('/game/game.pgim'),
    (err) => err && err.name === 'AbortError'
  );
  await assert.rejects(
    () => disposedPreloader.preloadShaderPack('/game/shaders.wgsl.pack'),
    (err) => err && err.name === 'AbortError'
  );
  assert.equal(fetchCalls, 0);

  // 2. Non-ok response cancels open HTTP stream body cleanly on every failed attempt.
  let cancelledCount = 0;
  let getCount = 0;
  const cancelPreloader = new PgimPreloader({
    maxRetries: 0,
    fetchImpl: async (url, init) => {
      if (init && init.method === 'HEAD') {
        return { ok: false, status: 405, headers: new Headers() };
      }
      getCount += 1;
      return {
        ok: false,
        status: 500,
        headers: new Headers(),
        body: {
          cancel() {
            cancelledCount += 1;
            return Promise.resolve();
          },
        },
      };
    },
  });

  await assert.rejects(() => cancelPreloader.preloadShaderPack('/game/broken.wgsl.pack'));
  assert.equal(cancelledCount, getCount, 'every non-ok HTTP response body must be cancelled to prevent stream leaks');
  assert.ok(cancelledCount >= 1);
  cancelPreloader.dispose();

  // 3. Partial failure in preloadBootBundle releases already-fulfilled PGIM bytes cleanly.
  const pgimBytes = buildMinimalPgimBuffer();
  const partialPreloader = new PgimPreloader({
    opfsEnabled: false,
    maxRetries: 0,
    fetchImpl: async (url, init) => {
      if (init && init.method === 'HEAD') {
        return { ok: false, status: 405, headers: new Headers() };
      }
      if (String(url).includes('.pgim')) {
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'content-length': String(pgimBytes.byteLength) }),
          arrayBuffer: async () => pgimBytes.slice().buffer,
        };
      }
      // Sibling shader pack fails with HTTP 500 after a short delay so PGIM finishes first.
      await new Promise((resolve) => setTimeout(resolve, 15));
      return {
        ok: false,
        status: 500,
        headers: new Headers(),
        body: { cancel: () => Promise.resolve() },
      };
    },
  });

  await assert.rejects(() =>
    partialPreloader.preloadBootBundle({
      pgimUrl: '/game/game.pgim',
      shaderPackUrl: '/game/fail.wgsl.pack',
    })
  );
  // Preloader's tracked wire bytes released must cover the fulfilled PGIM payload.
  assert.ok(
    partialPreloader.getStats().wireBytesReleased >= pgimBytes.byteLength,
    'partial preloadBootBundle failure must release already-fulfilled PGIM buffer bytes'
  );
  partialPreloader.dispose();
});

test('Static invariants: zero forced synchronous layout reads in UI/orchestrator modules and overlay.css pointer-lock/fullscreen/hidden-HUD rules exist', () => {
  const layoutReadRe = /\b(getBoundingClientRect|offsetWidth|offsetHeight|clientWidth|clientHeight|scrollWidth|scrollHeight)\b/;
  const checkedFiles = [
    'web/ui/viewport_ux.js',
    'web/ui/hud_controller.js',
    'web/ui/splash_overlay.js',
    'web/runtime/boot_orchestrator.js',
  ];
  for (const relPath of checkedFiles) {
    const src = fs.readFileSync(path.join(repoRoot, relPath), 'utf8');
    assert.equal(layoutReadRe.test(src), false, `${relPath} must not perform forced synchronous layout reads`);
  }

  const css = fs.readFileSync(path.join(repoRoot, 'web/ui/overlay.css'), 'utf8');
  assert.match(css, /\[data-pointer-locked="true"\]/);
  assert.match(css, /cursor:\s*none/);
  assert.match(css, /#viewport:fullscreen/);
  assert.match(css, /#hud\[data-hud-visible="false"\]/);
});
