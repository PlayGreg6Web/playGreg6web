import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

import { PerfMonitor, PERF_PHASES } from '../web/telemetry/perf_monitor.js';
import { HudController, HIDDEN_HUD_MIN_RENDER_INTERVAL_MS } from '../web/ui/hud_controller.js';

const require = createRequire(import.meta.url);
const { GpuBootPanelController } = require('../web/ui/gpu_boot_panel.js');

function referencePercentiles(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const count = sorted.length;
  const pick = (fraction) => sorted[Math.min(count - 1, Math.max(0, Math.ceil(fraction * count) - 1))];
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  const avg = sum / count;
  const p50 = pick(0.5);
  const p95 = pick(0.95);
  const p99 = pick(0.99);
  return {
    avg,
    min: sorted[0],
    max: sorted[count - 1],
    p50,
    p95,
    p99,
    fps: avg > 0 ? 1000 / avg : 0,
    onePercentLowFps: p99 > 0 ? 1000 / p99 : 0,
  };
}

function createTrackedMockElement(tagName = 'div', ownerDocument = null) {
  let _textContent = '';
  let _title = '';
  let _hidden = false;
  let _className = '';
  const _attrs = new Map();
  const _datasetBacking = {};
  const _styleBacking = {};
  const _listeners = new Map();
  const counts = {
    textReads: 0,
    textWrites: 0,
    titleReads: 0,
    titleWrites: 0,
    hiddenReads: 0,
    hiddenWrites: 0,
    attrReads: 0,
    attrWrites: 0,
    datasetReads: 0,
    datasetWrites: 0,
    styleReads: 0,
    styleWrites: 0,
    appendChildCalls: 0,
    removeChildCalls: 0,
    querySelectorCalls: 0,
    listenerAdds: 0,
    listenerRemoves: 0,
  };

  const dataset = new Proxy(_datasetBacking, {
    get(target, prop, receiver) {
      if (typeof prop === 'string') counts.datasetReads += 1;
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === 'string') counts.datasetWrites += 1;
      return Reflect.set(target, prop, value, receiver);
    },
    deleteProperty(target, prop) {
      if (typeof prop === 'string') counts.datasetWrites += 1;
      return Reflect.deleteProperty(target, prop);
    },
  });

  const style = new Proxy(_styleBacking, {
    get(target, prop, receiver) {
      if (typeof prop === 'string') counts.styleReads += 1;
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === 'string') counts.styleWrites += 1;
      return Reflect.set(target, prop, value, receiver);
    },
  });

  const el = {
    tagName: String(tagName).toUpperCase(),
    ownerDocument,
    parentNode: null,
    children: [],
    dataset,
    style,
    counts,
    get className() {
      return _className;
    },
    set className(v) {
      _className = String(v ?? '');
    },
    get textContent() {
      counts.textReads += 1;
      return _textContent;
    },
    set textContent(v) {
      counts.textWrites += 1;
      _textContent = String(v ?? '');
    },
    get title() {
      counts.titleReads += 1;
      return _title;
    },
    set title(v) {
      counts.titleWrites += 1;
      _title = String(v ?? '');
    },
    get hidden() {
      counts.hiddenReads += 1;
      return _hidden;
    },
    set hidden(v) {
      counts.hiddenWrites += 1;
      _hidden = Boolean(v);
    },
    get firstChild() {
      return el.children.length > 0 ? el.children[0] : null;
    },
    get childElementCount() {
      return el.children.length;
    },
    setAttribute(name, value) {
      counts.attrWrites += 1;
      _attrs.set(String(name), String(value));
    },
    getAttribute(name) {
      counts.attrReads += 1;
      return _attrs.has(String(name)) ? _attrs.get(String(name)) : null;
    },
    appendChild(child) {
      counts.appendChildCalls += 1;
      if (child.parentNode && child.parentNode !== el && typeof child.parentNode.removeChild === 'function') {
        child.parentNode.removeChild(child);
      }
      child.parentNode = el;
      el.children.push(child);
      return child;
    },
    removeChild(child) {
      counts.removeChildCalls += 1;
      const idx = el.children.indexOf(child);
      if (idx !== -1) {
        el.children.splice(idx, 1);
        child.parentNode = null;
      }
      return child;
    },
    addEventListener(type, fn) {
      counts.listenerAdds += 1;
      if (!_listeners.has(type)) _listeners.set(type, new Set());
      _listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      counts.listenerRemoves += 1;
      const set = _listeners.get(type);
      if (set) set.delete(fn);
    },
    dispatchEvent(event) {
      const set = _listeners.get(event.type);
      if (!set) return true;
      for (const fn of [...set]) {
        fn(event);
      }
      return true;
    },
    activeListenerCount(type) {
      const set = _listeners.get(type);
      return set ? set.size : 0;
    },
    querySelector(selector) {
      counts.querySelectorCalls += 1;
      const classMatch = selector.startsWith('.') ? selector.slice(1) : null;
      const idMatch = selector.startsWith('#') ? selector.slice(1) : null;
      const visit = (node) => {
        for (const child of node.children) {
          if (classMatch && child.className.split(/\s+/).includes(classMatch)) {
            return child;
          }
          if (idMatch && child.id === idMatch) {
            return child;
          }
          const nested = visit(child);
          if (nested) return nested;
        }
        return null;
      };
      return visit(el);
    },
  };

  return el;
}

function createTrackedMockDocument() {
  const doc = {
    head: null,
    body: null,
    createElement(tag) {
      return createTrackedMockElement(tag, doc);
    },
    getElementById() {
      return null;
    },
  };
  doc.head = createTrackedMockElement('head', doc);
  doc.body = createTrackedMockElement('body', doc);
  return doc;
}

test('PerfMonitor: exact numeric parity on FPS / 1%-low / p50 / p95 / p99 without per-frame sorts or allocations', () => {
  let nowMs = 1000;
  const monitor = new PerfMonitor({ windowSize: 120, jankThresholdMs: 33.34, now: () => nowMs });

  const initialFrameDeltas = monitor._frameDeltas;
  const initialScratch = monitor._scratchSorted;
  const initialDrawCalls = monitor._frameDrawCalls;
  const initialGpuPackets = monitor._gpuPacketsRing;
  const initialIoBytes = monitor._ioBytesRing;
  const initialCachedSnapshot = monitor._cachedSnapshot;
  const initialGameplayStatsRef = monitor._phaseBuckets.gameplay.cachedStats;

  let scratchSorts = 0;
  const origSubarray = monitor._scratchSorted.subarray.bind(monitor._scratchSorted);
  monitor._scratchSorted.subarray = (...args) => {
    const view = origSubarray(...args);
    const origSort = view.sort.bind(view);
    view.sort = (...sortArgs) => {
      scratchSorts += 1;
      return origSort(...sortArgs);
    };
    return view;
  };

  let phaseComputes = 0;
  const origComputePhase = monitor._computePhaseStats.bind(monitor);
  monitor._computePhaseStats = (bucket) => {
    phaseComputes += 1;
    return origComputePhase(bucket);
  };

  // Record 240 frames (2 full ring wraps) at 60 Hz with deterministic spikes + GPU batches.
  // ZERO sorts may happen during recordFrame / recordDetailedFrame / recordGpuBatch!
  monitor.setPhase(PERF_PHASES.GAMEPLAY);
  const recordedDeltas = [];
  let ts = 1000;
  monitor.recordFrame(ts);
  for (let i = 0; i < 240; i += 1) {
    const dt =
      i % 60 === 59 ? 42.5 :
      i % 20 === 19 ? 24.0 :
      16.0 + (i % 5) * 0.25;
    ts += dt;
    nowMs = ts;
    recordedDeltas.push(dt);
    monitor.recordDetailedFrame({
      timestampMs: ts,
      gpuMs: dt * 0.6,
      cpuMs: dt * 0.4,
    });
    monitor.recordGpuBatch({
      packets: 32,
      drawCalls: 12,
      bytes: 4096,
      durationMs: dt,
    });
  }

  assert.equal(scratchSorts, 0, '60 Hz recordFrame/recordDetailedFrame/recordGpuBatch must NEVER sort');
  assert.equal(phaseComputes, 0, '60 Hz recording must NEVER compute phase histograms');

  // toHudMetrics() & getSummary() sort ONLY the global window (1 sort), skipping phase histograms!
  const hudMetrics = monitor.toHudMetrics();
  assert.equal(scratchSorts, 1, 'toHudMetrics() should sort global window exactly once');
  assert.equal(phaseComputes, 0, 'toHudMetrics() must skip phase histogram sorting');

  const summary = monitor.getSummary();
  assert.equal(scratchSorts, 1, 'back-to-back getSummary() hits cache with 0 additional sorts');
  assert.equal(phaseComputes, 0, 'getSummary() must skip phase histogram sorting');

  // Verify exact numeric parity against an independent reference sort of the last 120 samples.
  const expected = referencePercentiles(recordedDeltas.slice(-120));
  assert.ok(Math.abs(hudMetrics.fps - expected.fps) < 1e-9);
  assert.ok(Math.abs(hudMetrics.onePercentLowFps - expected.onePercentLowFps) < 1e-9);
  assert.ok(Math.abs(hudMetrics.avgFrameTimeMs - expected.avg) < 1e-9);
  assert.equal(hudMetrics.minFrameTimeMs, expected.min);
  assert.equal(hudMetrics.p50FrameTimeMs, expected.p50);
  assert.equal(hudMetrics.p95FrameTimeMs, expected.p95);
  assert.equal(hudMetrics.p99FrameTimeMs, expected.p99);
  assert.equal(hudMetrics.maxFrameTimeMs, expected.max);
  assert.equal(summary.p95FrameMs, expected.p95);
  assert.equal(summary.p99FrameMs, expected.p99);

  // Non-frame mutations (GPU batch, I/O read, audio telemetry) must NEVER re-sort _scratchSorted!
  monitor.recordGpuBatch({ packets: 64, drawCalls: 16, durationMs: 16 });
  monitor.recordIoRead({ bytes: 1024 * 1024, cacheHit: true, opfsHit: true, durationMs: 10 });
  monitor.updateAudioTelemetry({ bufferedFrames: 2048, activeVoices: 12 });
  const hudAfterNonFrame = monitor.toHudMetrics();
  assert.equal(
    scratchSorts,
    1,
    'GPU/IO/audio mutations must NOT trigger redundant Float64Array frame sorts'
  );
  assert.equal(hudAfterNonFrame.audioBufferedFrames, 2048);
  assert.equal(hudAfterNonFrame.opfsCacheHits, 1);

  // Full getSnapshot() computes phase histograms on demand and matches exact gameplay parity.
  const snap = monitor.getSnapshot();
  assert.equal(phaseComputes, 4);
  assert.ok(Math.abs(snap.phases.gameplay.avgFps - expected.fps) < 1e-9);
  assert.ok(Math.abs(snap.phases.gameplay.onePercentLowFps - expected.onePercentLowFps) < 1e-9);
  assert.equal(snap.phases.gameplay.p95FrameMs, expected.p95);
  assert.equal(snap.phases.gameplay.p99FrameMs, expected.p99);

  // Pre-allocated typed arrays and internal snapshot objects must be reused in-place (0 reallocations).
  assert.equal(monitor._frameDeltas, initialFrameDeltas);
  assert.equal(monitor._scratchSorted, initialScratch);
  assert.equal(monitor._frameDrawCalls, initialDrawCalls);
  assert.equal(monitor._gpuPacketsRing, initialGpuPackets);
  assert.equal(monitor._ioBytesRing, initialIoBytes);
  assert.equal(monitor._cachedSnapshot, initialCachedSnapshot);
  assert.equal(monitor._phaseBuckets.gameplay.cachedStats, initialGameplayStatsRef);

  monitor.reset();
  assert.equal(monitor._cachedSnapshot, initialCachedSnapshot);
  assert.equal(monitor._phaseBuckets.gameplay.cachedStats, initialGameplayStatsRef);
});

test('HudController: WeakMap DOM cache elides both DOM reads and writes on unchanged metrics, and updates cleanly on change', () => {
  const framesEl = createTrackedMockElement('span');
  const fpsEl = createTrackedMockElement('span');
  const pillFpsEl = createTrackedMockElement('span');
  const validationCountEl = createTrackedMockElement('span');
  const bootStageEl = createTrackedMockElement('span');
  const bootProgressFillEl = createTrackedMockElement('div');
  const bootModeBadge = createTrackedMockElement('span');

  const controller = new HudController({
    bootMode: 'real-wasm64',
    displayElements: {
      framesEl,
      fpsEl,
      pillFpsEl,
      validationCountEl,
      bootStageEl,
      bootProgressFillEl,
      bootModeBadge,
    },
  });

  // Push initial live state.
  controller.updateTelemetry({
    bootSummary: { stage: 'FIRST_PRESENT', progressPct: 100, readyForSplash: true },
    gpu: { presentCount: 60, fps: 60, validationErrorCount: 0 },
  });

  assert.equal(framesEl.textContent, '60');
  assert.equal(fpsEl.textContent, '60');
  assert.equal(validationCountEl.textContent, '0');
  assert.equal(bootStageEl.textContent, 'FIRST_PRESENT');
  assert.equal(bootProgressFillEl.style.width, '100.0%');

  const snapshotCounts = () => ({
    domWrites: controller.domWrites,
    domWritesElided: controller.domWritesElided,
    fpsReads: fpsEl.counts.textReads,
    fpsWrites: fpsEl.counts.textWrites,
    valReads: validationCountEl.counts.textReads,
    valWrites: validationCountEl.counts.textWrites,
    stageReads: bootStageEl.counts.textReads,
    stageWrites: bootStageEl.counts.textWrites,
    progStyleReads: bootProgressFillEl.counts.styleReads,
    progStyleWrites: bootProgressFillEl.counts.styleWrites,
    framesWrites: framesEl.counts.textWrites,
  });

  const beforeIdentical = snapshotCounts();

  // Repeat identical telemetry 10 times: ZERO DOM writes AND ZERO DOM getter reads via WeakMap cache!
  for (let i = 0; i < 10; i += 1) {
    controller.updateTelemetry({
      bootSummary: { stage: 'FIRST_PRESENT', progressPct: 100, readyForSplash: true },
      gpu: { presentCount: 60, fps: 60, validationErrorCount: 0 },
    });
  }

  const afterIdentical = snapshotCounts();
  assert.equal(afterIdentical.domWrites, beforeIdentical.domWrites, '0 DOM writes on identical telemetry');
  assert.equal(afterIdentical.fpsReads, beforeIdentical.fpsReads, '0 DOM textContent reads on cache hit');
  assert.equal(afterIdentical.valReads, beforeIdentical.valReads, '0 validation textContent reads on cache hit');
  assert.equal(afterIdentical.stageReads, beforeIdentical.stageReads, '0 stage textContent reads on cache hit');
  assert.equal(afterIdentical.progStyleReads, beforeIdentical.progStyleReads, '0 style.width reads on cache hit');

  // Change ONLY presentCount (60 -> 61) while FPS, validationCount, stage, and progress remain unchanged.
  controller.updateTelemetry({
    gpu: { presentCount: 61, fps: 60, validationErrorCount: 0 },
  });

  const afterFrameStep = snapshotCounts();
  assert.equal(framesEl.textContent, '61');
  assert.equal(afterFrameStep.framesWrites, beforeIdentical.framesWrites + 1);
  assert.equal(afterFrameStep.fpsWrites, beforeIdentical.fpsWrites, 'unchanged FPS integer triggers 0 writes');
  assert.equal(afterFrameStep.fpsReads, beforeIdentical.fpsReads, 'unchanged FPS triggers 0 DOM reads');
  assert.equal(afterFrameStep.valWrites, beforeIdentical.valWrites, 'unchanged GPU Errors: 0 triggers 0 writes');
  assert.equal(afterFrameStep.stageWrites, beforeIdentical.stageWrites, 'unchanged stage triggers 0 writes');
  assert.equal(afterFrameStep.progStyleWrites, beforeIdentical.progStyleWrites, 'unchanged progress width triggers 0 style writes');

  // Changing FPS updates fpsEl + pillFpsEl accurately.
  controller.updateTelemetry({ gpu: { presentCount: 62, fps: 59 } });
  assert.equal(fpsEl.textContent, '59');
  assert.equal(pillFpsEl.textContent, '59 fps');

  controller.destroy();
});

test('HudController: skips collapsed diagnostics drawer DOM mutations, caches querySelector, flushes on toggle open, and cleans up on destroy()', () => {
  const doc = createTrackedMockDocument();
  const hudRootEl = createTrackedMockElement('div', doc);
  const disclosureEl = createTrackedMockElement('details', doc);
  disclosureEl.id = 'hud-diagnostics-disclosure';
  disclosureEl.open = false; // Collapsed by default, matching web/index.html!
  const collapsibleContent = createTrackedMockElement('div', doc);
  collapsibleContent.className = 'astryx-collapsible-content';
  disclosureEl.appendChild(collapsibleContent);
  hudRootEl.appendChild(disclosureEl);

  hudRootEl.querySelector = (selector) => {
    hudRootEl.counts.querySelectorCalls += 1;
    if (selector === '#hud-diagnostics-disclosure') return disclosureEl;
    if (selector === '#hud-diagnostics-disclosure .astryx-collapsible-content') return collapsibleContent;
    return null;
  };

  const controller = new HudController({
    displayElements: { hudRootEl },
  });

  const initialQueries = hudRootEl.counts.querySelectorCalls;
  assert.equal(disclosureEl.activeListenerCount('toggle'), 1, 'toggle listener attached to disclosure');

  // Stream live diagnostics updates while drawer is collapsed:
  // ZERO child mounts or mutations inside collapsed drawer, ZERO repeated querySelector walks!
  for (let i = 1; i <= 10; i += 1) {
    controller.updateTelemetry({
      fps30ComplianceRate: 0.95,
      dominantBottleneck: 'gpu_bound',
      jsHeapUsedMb: 200 + i,
      jsHeapTotalMb: 512,
      mailboxLanes: 8,
    });
  }

  assert.equal(collapsibleContent.children.length, 0, 'collapsed diagnostics drawer must not mount/mutate sub-nodes');
  assert.equal(
    hudRootEl.counts.querySelectorCalls,
    initialQueries,
    'cached diagnostics target must avoid repeated querySelector walks'
  );
  // Internal telemetry state stays 100% live while collapsed!
  assert.equal(controller.getTelemetry().memory.jsHeapUsedMb, 210);
  assert.equal(controller.getTelemetry().io.mailboxLanes, 8);

  // Expanding the <details> disclosure immediately flushes live metrics into the drawer!
  disclosureEl.open = true;
  disclosureEl.dispatchEvent({ type: 'toggle' });

  assert.equal(collapsibleContent.children.length, 1, 'expanding disclosure mounts diagnostics section immediately');
  const section = collapsibleContent.children[0];
  const kvList = section.children[1];
  const [, heapRow, lanesRow] = kvList.children;
  assert.equal(heapRow.children[1].textContent, '210 / 512 MB');
  assert.equal(lanesRow.children[1].textContent, '8');

  // Collapsing again defers further updates while keeping internal state live.
  const heapWritesWhileOpen = heapRow.children[1].counts.textWrites;
  disclosureEl.open = false;
  disclosureEl.dispatchEvent({ type: 'toggle' });
  controller.updateTelemetry({ jsHeapUsedMb: 256, jsHeapTotalMb: 512 });
  assert.equal(controller.getTelemetry().memory.jsHeapUsedMb, 256);
  assert.equal(heapRow.children[1].counts.textWrites, heapWritesWhileOpen, 'no writes while re-collapsed');

  // Re-expanding immediately syncs the latest 256 MB value.
  disclosureEl.open = true;
  disclosureEl.dispatchEvent({ type: 'toggle' });
  assert.equal(heapRow.children[1].textContent, '256 / 512 MB');

  // destroy() removes disclosure toggle listener and unmounts cleanly.
  controller.destroy();
  assert.equal(disclosureEl.activeListenerCount('toggle'), 0, 'destroy() must remove disclosure toggle listener');
  assert.equal(collapsibleContent.children.length, 0, 'destroy() must unmount diagnostics section');
  assert.equal(controller.getState().destroyed, true);
});

test('HudController: hidden HUD skips visual-only DOM updates while keeping internal state current and flushes on setVisible(true)', () => {
  let nowMs = 5000;
  const hudRootEl = createTrackedMockElement('div');
  const framesEl = createTrackedMockElement('span');
  const pillFpsEl = createTrackedMockElement('span');
  const audioStatusEl = createTrackedMockElement('span');

  const controller = new HudController({
    bootMode: 'real-wasm64',
    visible: false,
    now: () => nowMs,
    displayElements: { hudRootEl, framesEl, pillFpsEl, audioStatusEl },
  });

  assert.equal(HIDDEN_HUD_MIN_RENDER_INTERVAL_MS, 500);

  controller.updateTelemetry({
    gpu: { presentCount: 120, fps: 60 },
    audio: { outputState: 'active', framesDrained: 48000, guestRingAttached: true, guestFramesDrained: 48000 },
  });

  assert.equal(pillFpsEl.counts.textWrites, 0, 'visual-only pillFpsEl skipped while HUD hidden');
  assert.equal(audioStatusEl.counts.textWrites, 0, 'visual-only audioStatusEl skipped while HUD hidden');

  // Unhiding flushes all deferred visual elements immediately.
  controller.setVisible(true);
  assert.equal(pillFpsEl.textContent, '60 fps');
  assert.notEqual(audioStatusEl.textContent, '');
  controller.destroy();
});

test('GpuBootPanelController: skips redundant DOM mutations on identical telemetry, scopes partial updates, and defers while collapsed/hidden', () => {
  const doc = createTrackedMockDocument();
  const panel = new GpuBootPanelController({
    documentObj: doc,
    container: doc.body,
    maxRows: 4,
  });

  const payload = {
    bootSummary: {
      stage: 'FIRST_PRESENT',
      progressPct: 100,
      milestonesReached: 9,
      totalMilestones: 9,
      readyForSplash: true,
    },
    frameStats: { framesPresented: 120, droppedFrames: 0 },
    fallbackStats: { packHits: 90, fallbackHits: 10, builtinHits: 0, hitRatePct: 90 },
    onePercentLowFps: 58.2,
    p99FrameMs: 17.2,
    zeroCopyUploads: 120,
    totalElidedStateCalls: 4200,
    bindGroupCacheHits: 8500,
    missingShaders: [
      { hash: '0x00000000000000aa', stage: 'pixel', hits: 5 },
      { hash: '0x00000000000000bb', stage: 'vertex', hits: 2 },
    ],
  };

  panel.update(payload);

  const root = panel.getState().root;
  const framesEl = root.querySelector('.pg6-gpu-panel__frames-presented');
  const stageEl = root.querySelector('.pg6-gpu-panel__boot-stage');
  const p99El = root.querySelector('.pg6-gpu-panel__p99-frame-ms');
  const tbody = root.querySelector('.pg6-gpu-panel__table-body');
  const toggleBtn = root.querySelector('.pg6-gpu-panel__toggle-btn');

  assert.equal(framesEl.textContent, '120');
  assert.equal(stageEl.textContent, 'FIRST_PRESENT');
  assert.equal(tbody.children.length, 2);

  // Spy on _render() to prove identical periodic telemetry short-circuits before formatting/DOM!
  let renderCalls = 0;
  const origRender = panel._render.bind(panel);
  panel._render = () => {
    renderCalls += 1;
    return origRender();
  };

  const baseFramesWrites = framesEl.counts.textWrites;
  const baseStageWrites = stageEl.counts.textWrites;
  const baseP99Writes = p99El.counts.textWrites;
  const baseTbodyAppends = tbody.counts.appendChildCalls;
  const baseRootHiddenWrites = root.counts.hiddenWrites;
  const baseToggleTextWrites = toggleBtn.counts.textWrites;

  // 1. Identical periodic updates must trigger ZERO _render() calls and ZERO DOM writes.
  for (let i = 0; i < 15; i += 1) {
    panel.update({
      ...payload,
      missingShaders: payload.missingShaders.map((r) => ({ ...r })),
    });
  }
  assert.equal(renderCalls, 0, 'identical periodic telemetry must skip _render() completely');
  assert.equal(framesEl.counts.textWrites, baseFramesWrites);
  assert.equal(stageEl.counts.textWrites, baseStageWrites);
  assert.equal(p99El.counts.textWrites, baseP99Writes);
  assert.equal(tbody.counts.appendChildCalls, baseTbodyAppends);

  // 2. Partial update touching ONLY frameStats updates framesPresented without touching other sections or tbody.
  panel.update({ frameStats: { framesPresented: 121, droppedFrames: 0 } });
  assert.equal(renderCalls, 1);
  assert.equal(framesEl.textContent, '121');
  assert.equal(framesEl.counts.textWrites, baseFramesWrites + 1);
  assert.equal(stageEl.counts.textWrites, baseStageWrites);
  assert.equal(p99El.counts.textWrites, baseP99Writes);
  assert.equal(tbody.counts.appendChildCalls, baseTbodyAppends);

  // 3. Redundant show() / toggle(false) trigger ZERO DOM mutations.
  panel.show();
  panel.toggle(false);
  assert.equal(root.counts.hiddenWrites, baseRootHiddenWrites, 'redundant show() must not rewrite root.hidden');
  assert.equal(toggleBtn.counts.textWrites, baseToggleTextWrites, 'redundant toggle(false) must not rewrite toggleBtn');

  // 4. Collapsing defers body DOM writes while keeping internal state live; expanding syncs immediately.
  panel.toggle(true);
  const writesWhileCollapsed = framesEl.counts.textWrites;
  panel.update({
    frameStats: { framesPresented: 240, droppedFrames: 1 },
    missingShaders: [
      { hash: '0x00000000000000cc', stage: 'compute', hits: 9 },
    ],
  });
  assert.equal(panel.getState().frameStats.framesPresented, 240);
  assert.equal(panel.getState().totalMissingShaders, 1);
  assert.equal(framesEl.counts.textWrites, writesWhileCollapsed, 'collapsed panel skips body DOM writes');
  assert.equal(tbody.counts.appendChildCalls, baseTbodyAppends, 'collapsed panel skips tbody rebuilds');

  panel.toggle(false);
  assert.equal(framesEl.textContent, '240');
  assert.equal(tbody.children.length, 1);
  assert.equal(tbody.children[0].children[0].textContent, '0x00000000000000cc');

  // 5. Hiding defers ALL DOM writes (including header badge) until show().
  const summaryBadge = root.querySelector('.pg6-gpu-panel__summary-badge');
  const badgeWritesBeforeHide = summaryBadge.counts.textWrites;
  panel.hide();
  panel.hide(); // redundant hide() must be a no-op on root.hidden
  const hiddenWritesAfterDoubleHide = root.counts.hiddenWrites;
  panel.hide();
  assert.equal(root.counts.hiddenWrites, hiddenWritesAfterDoubleHide, 'redundant hide() triggers 0 hidden writes');

  panel.update({
    bootSummary: { stage: 'IN_GAME', progressPct: 100, milestonesReached: 9, totalMilestones: 9, readyForSplash: true },
    frameStats: { framesPresented: 300, droppedFrames: 1 },
  });
  assert.equal(panel.getState().boot.stage, 'IN_GAME');
  assert.equal(summaryBadge.counts.textWrites, badgeWritesBeforeHide, 'hidden panel skips header DOM writes');
  assert.equal(framesEl.textContent, '240', 'hidden panel defers body DOM writes');

  panel.show();
  assert.equal(summaryBadge.textContent, 'IN_GAME · 100%');
  assert.equal(framesEl.textContent, '300');

  panel.destroy();
  assert.equal(panel.getState().destroyed, true);
});
