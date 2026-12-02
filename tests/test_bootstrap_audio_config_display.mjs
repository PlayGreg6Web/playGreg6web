// Focused unit tests hardening the 4 Chrome browser bootstrap modules:
// - web/bootstrap/audio_and_lifecycle.js
// - web/bootstrap/config_and_urls.js
// - web/bootstrap/display_and_perf.js
// - web/bootstrap/runtime_launchers.js
// Refs #2419, #663.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  AUDIO_RING_HEADER_BYTES,
  DEFAULT_AUDIO_CHANNELS,
  DEFAULT_AUDIO_SAMPLE_RATE,
  createAudioAndLifecycleController,
  createAudioRingManager,
  validateAudioRingSab,
} from '../web/bootstrap/audio_and_lifecycle.js';
import {
  MAX_GUEST_RELAUNCHES,
  extractBootAssetUrls,
  parseBcpackTablesOption,
  parseBcpackTablesQuery,
  parseBootUrlOptions,
  parseConsoleWasmLogQuery,
  parseHudQuery,
  parseLowRamQuery,
  parseMemoryProfileQuery,
  parseOpfsL2Query,
  parseShaderPackQuery,
  resolveDefaultBootBase,
  resolveDefaultDataBase,
  resolveDefaultDocument,
  resolveDefaultFetch,
  resolveDefaultGameBase,
  resolveDefaultNavigator,
  resolveDefaultStorage,
  resolveDefaultWindow,
  resolveDumpConfigOverride,
  resolveInputScriptStartOptions,
  resolveStreamConfigOverride,
  sanitizeSideModuleUrls,
  sanitizeTelemetryUrl,
  shouldRelaunchGuest,
  toUrlSearchParams,
} from '../web/bootstrap/config_and_urls.js';
import {
  createDisplayAndPerfController,
  resolveBootstrapPerfProfile,
  resolveDisplayBounds,
  resolveViewportMetrics,
  toCloneablePerfProfile,
} from '../web/bootstrap/display_and_perf.js';
import { createRuntimeLaunchers } from '../web/bootstrap/runtime_launchers.js';
import { bootstrapPlayGta6App } from '../web/app_bootstrap.js';
import { AudioEngine, createAudioRingSab } from '../web/audio/audio_engine.js';
import { CrashReporter } from '../web/telemetry/crash_report.js';

function createFakeEventTarget(extra = {}) {
  const listeners = new Map();
  return {
    ...extra,
    addEventListener(type, fn, opts) {
      if (!listeners.has(type)) {
        listeners.set(type, new Set());
      }
      listeners.get(type).add({ fn, once: Boolean(opts && opts.once) });
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (!set) return;
      for (const entry of set) {
        if (entry.fn === fn) {
          set.delete(entry);
        }
      }
    },
    dispatch(type, event = {}) {
      const set = listeners.get(type);
      if (!set) return false;
      for (const entry of [...set]) {
        if (entry.once) {
          set.delete(entry);
        }
        entry.fn({ type, ...event });
      }
      return true;
    },
    listenerCount(type) {
      if (type) {
        return listeners.get(type)?.size ?? 0;
      }
      let total = 0;
      for (const set of listeners.values()) {
        total += set.size;
      }
      return total;
    },
  };
}

function createFakeTimers() {
  let nextId = 1;
  const intervals = new Map();
  const timeouts = new Map();
  return {
    setInterval(fn, ms) {
      const id = nextId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearInterval(id) {
      intervals.delete(id);
    },
    setTimeout(fn, ms) {
      const id = nextId++;
      timeouts.set(id, { fn, ms });
      return id;
    },
    clearTimeout(id) {
      timeouts.delete(id);
    },
    tickIntervals() {
      for (const entry of [...intervals.values()]) {
        entry.fn();
      }
    },
    flushTimeouts() {
      const entries = [...timeouts.entries()];
      timeouts.clear();
      for (const [, entry] of entries) {
        entry.fn();
      }
    },
    activeIntervalCount() {
      return intervals.size;
    },
    activeTimeoutCount() {
      return timeouts.size;
    },
  };
}

function createMockWebAudioHost({
  initialState = 'running',
  failAddModuleCount = 0,
  failResumeCount = 0,
  sampleRate = 48000,
} = {}) {
  let remainingAddModuleFails = failAddModuleCount;
  let remainingResumeFails = failResumeCount;
  const contexts = [];
  let addModuleAttempts = 0;
  let resumeAttempts = 0;

  class MockAudioContext {
    constructor(opts = {}) {
      this.state = initialState;
      this.sampleRate = opts.sampleRate || sampleRate;
      this.currentTime = 0;
      this.destination = { kind: 'destination' };
      this._listeners = new Map();
      this.audioWorklet = {
        addModule: async () => {
          addModuleAttempts += 1;
          if (remainingAddModuleFails > 0) {
            remainingAddModuleFails -= 1;
            throw new Error('Transient AudioWorklet fetch error');
          }
        },
      };
      contexts.push(this);
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    }
    removeEventListener(type, fn) {
      this._listeners.get(type)?.delete(fn);
    }
    emitStateChange(nextState) {
      this.state = nextState;
      const set = this._listeners.get('statechange');
      if (set) {
        for (const fn of [...set]) fn({ type: 'statechange' });
      }
    }
    createGain() {
      return {
        gain: {
          value: 1,
          setValueAtTime(v) {
            this.value = v;
          },
          linearRampToValueAtTime(v) {
            this.value = v;
          },
          cancelScheduledValues() {},
        },
        connect() {},
        disconnect() {},
      };
    }
    async resume() {
      resumeAttempts += 1;
      if (remainingResumeFails > 0) {
        remainingResumeFails -= 1;
        throw new Error('NotAllowedError: play() failed without user gesture');
      }
      this.state = 'running';
    }
    async close() {
      this.state = 'closed';
    }
  }

  class MockAudioWorkletNode {
    constructor(ctx, name, opts) {
      this.ctx = ctx;
      this.name = name;
      this.opts = opts;
      this.port = { postMessage() {}, close() {} };
    }
    connect() {}
    disconnect() {}
  }

  return {
    MockAudioContext,
    MockAudioWorkletNode,
    contexts,
    getAddModuleAttempts: () => addModuleAttempts,
    getResumeAttempts: () => resumeAttempts,
  };
}

// ---------------------------------------------------------------------------
// 1. audio_and_lifecycle.js
// ---------------------------------------------------------------------------

test('audio_and_lifecycle: Chrome --autoplay-policy=no-user-gesture-required starts 48 kHz float32 ring active immediately on Wasm boot', async () => {
  const webAudio = createMockWebAudioHost({ initialState: 'running', sampleRate: 48000 });
  const timers = createFakeTimers();
  const win = createFakeEventTarget({
    crossOriginIsolated: true,
    innerWidth: 1280,
    innerHeight: 720,
    devicePixelRatio: 1,
    location: { origin: 'http://127.0.0.1:8080', search: '' },
    AudioContext: webAudio.MockAudioContext,
    AudioWorkletNode: webAudio.MockAudioWorkletNode,
    setInterval: timers.setInterval,
    clearInterval: timers.clearInterval,
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
  });
  const doc = createFakeEventTarget({ visibilityState: 'visible', hidden: false, pointerLockElement: null });
  const canvas = createFakeEventTarget({ width: 1280, height: 720, getContext: () => null });
  const loaderMessages = [];

  const app = bootstrapPlayGta6App({
    windowObj: win,
    documentObj: doc,
    navigatorObj: { gpu: {}, getGamepads: () => [] },
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      async json() {
        return { ok: true, coopCoep: true, hasWasmBinary: true };
      },
    }),
    canvas,
    setInterval: timers.setInterval,
    clearInterval: timers.clearInterval,
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    createWasmWorker: () =>
      createFakeEventTarget({
        postMessage(msg) {
          loaderMessages.push(msg);
        },
        terminate() {},
      }),
  });

  try {
    const startRes = await app.start();
    assert.equal(startRes.ok, true);
    // Let autoplay microtasks settle.
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(app.audioEngine.state, 'running');
    const status = app.getAudioStatus();
    assert.equal(status.state, 'running');
    assert.equal(status.unlocked, true);
    assert.equal(status.sampleRate, DEFAULT_AUDIO_SAMPLE_RATE);
    assert.equal(status.ringValid, true);
    assert.equal(status.gestureArmed, false);

    const activeMsg = loaderMessages.find(
      (m) => m && m.type === 'audio-context-state' && m.outputState === 'active'
    );
    assert.ok(activeMsg, 'loader worker must receive active audio-context-state under autoplay');
    assert.equal(activeMsg.sampleRate, 48000);
    assert.equal(activeMsg.ringSab, app.audioEngine.sab);

    // Restarting Wasm runtime re-forwards active state to the newly spawned worker immediately.
    loaderMessages.length = 0;
    await app.stop();
    await app.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(
      loaderMessages.some((m) => m && m.type === 'audio-context-state' && m.outputState === 'active'),
      'restarted Wasm worker must immediately receive active audio-context-state'
    );
  } finally {
    await app.destroy();
  }

  assert.equal(win.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
  assert.equal(canvas.listenerCount(), 0);
  assert.equal(timers.activeIntervalCount(), 0);
  assert.equal(timers.activeTimeoutCount(), 0);
});

test('audio_and_lifecycle: concurrent unlockAudio() calls coalesce onto one resume() promise and never reject in restricted contexts', async () => {
  const win = createFakeEventTarget();
  const doc = createFakeEventTarget({ visibilityState: 'visible', hidden: false });
  let resolveResume;
  let resumeCalls = 0;

  const mockAudioEngine = {
    state: 'suspended',
    sampleRate: 48000,
    unlockedOnGesture: false,
    sab: createAudioRingSab(4096, 2),
    unlockOnUserGesture() {
      resumeCalls += 1;
      return new Promise((resolve) => {
        resolveResume = () => {
          this.state = 'running';
          this.unlockedOnGesture = true;
          resolve(true);
        };
      });
    },
  };

  const posted = [];
  const state = {
    destroyed: false,
    canvas: null,
    session: null,
    activeWasmHandle: { worker: { postMessage: (m) => posted.push(m) } },
  };

  const ctrl = createAudioAndLifecycleController({
    options: {},
    windowObj: win,
    documentObj: doc,
    navigatorObj: { getGamepads: () => [] },
    hud: null,
    inputBridge: null,
    audioEngine: mockAudioEngine,
    hasExplicitAudioEngine: true,
    hasWebAudioSupport: true,
    resolvedSetInterval: null,
    resolvedClearInterval: null,
    state,
  });

  ctrl.armAudioGestureUnlock();
  const p1 = ctrl.unlockAudio({ source: 'pointerdown' });
  const p2 = ctrl.unlockAudio({ source: 'keydown' });
  const p3 = ctrl.unlockAudio({ source: 'click' });
  assert.strictEqual(p1, p2, 'concurrent unlockAudio() must coalesce onto the same promise');
  assert.strictEqual(p2, p3);
  assert.equal(resumeCalls, 1);

  resolveResume();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1.ok, true);
  assert.equal(r1.unlocked, true);
  assert.equal(r2.ok, true);
  assert.equal(r3.ok, true);
  assert.equal(resumeCalls, 1);
  assert.ok(posted.some((m) => m.type === 'audio-context-state' && m.outputState === 'active'));

  state.destroyed = true;
  ctrl.destroy();
  assert.equal(win.listenerCount(), 0);

  // Restricted/hostile host: throwing state getter + rejecting resume never throw unhandled rejections.
  const hostileEngine = {
    get state() {
      throw new Error('SecurityError: blocked');
    },
    resume() {
      return Promise.reject(new Error('NotAllowedError'));
    },
  };
  const hostileState = { destroyed: false, canvas: null, session: null, activeWasmHandle: null };
  const hostileCtrl = createAudioAndLifecycleController({
    options: {},
    windowObj: {
      addEventListener() {
        throw new Error('Blocked');
      },
      removeEventListener() {
        throw new Error('Blocked');
      },
    },
    documentObj: null,
    navigatorObj: null,
    hud: null,
    inputBridge: null,
    audioEngine: hostileEngine,
    hasExplicitAudioEngine: true,
    hasWebAudioSupport: false,
    resolvedSetInterval: null,
    resolvedClearInterval: null,
    state: hostileState,
  });

  hostileCtrl.armAudioGestureUnlock();
  const hostileRes = await hostileCtrl.unlockAudio({ source: 'manual' });
  assert.equal(hostileRes.ok, false);
  assert.equal(hostileRes.unlocked, false);
  assert.equal(hostileCtrl.getAudioStatus().state, 'unknown');
  hostileState.destroyed = true;
  hostileCtrl.destroy();
});

test('audio_and_lifecycle: bounded retry on AudioWorklet startup, clean cancellation on destroy(), and lossless 48 kHz SAB validation', async () => {
  // 1. Validate 48 kHz float32 SAB layout helper.
  const validSab = createAudioRingSab(4096, DEFAULT_AUDIO_CHANNELS);
  const validInfo = validateAudioRingSab(validSab);
  assert.equal(validInfo.valid, true);
  assert.equal(validInfo.capacityFrames, 4096);
  assert.equal(validInfo.channels, 2);

  assert.equal(validateAudioRingSab(null).valid, false);
  assert.equal(validateAudioRingSab(new SharedArrayBuffer(16)).valid, false);
  const corruptSab = new SharedArrayBuffer(AUDIO_RING_HEADER_BYTES + 64);
  const corruptHdr = new Int32Array(corruptSab, 0, 8);
  Atomics.store(corruptHdr, 2, 1024); // claims 1024 frames > 64 bytes available
  Atomics.store(corruptHdr, 3, 2);
  assert.equal(validateAudioRingSab(corruptSab).valid, false);
  assert.equal(validateAudioRingSab(corruptSab).reason, 'truncated-buffer');

  // 2. Transient AudioWorklet startup failure recovers within retry bound.
  {
    const webAudio = createMockWebAudioHost({ initialState: 'running', failAddModuleCount: 2 });
    const audioEngine = new AudioEngine({
      sampleRate: 48000,
      channels: 2,
      AudioContextCtor: webAudio.MockAudioContext,
      AudioWorkletNodeCtor: webAudio.MockAudioWorkletNode,
      listenTelemetryBroadcast: false,
    });
    const state = { destroyed: false, canvas: null, session: null, activeWasmHandle: null };
    const ctrl = createAudioAndLifecycleController({
      options: { audioWorkletMaxRetries: 3, audioWorkletRetryDelayMs: 0 },
      windowObj: createFakeEventTarget(),
      documentObj: createFakeEventTarget({ visibilityState: 'visible' }),
      navigatorObj: { getGamepads: () => [] },
      hud: null,
      inputBridge: null,
      audioEngine,
      hasExplicitAudioEngine: false,
      hasWebAudioSupport: true,
      resolvedSetInterval: null,
      resolvedClearInterval: null,
      state,
    });

    const res = await ctrl.attemptAutoplayResume({ workletRetryDelayMs: 0 });
    assert.equal(res.ok, true);
    assert.equal(res.state, 'running');
    assert.equal(webAudio.getAddModuleAttempts(), 3);
    assert.equal(ctrl.getAudioStatus().workletStartAttempts, 3);
    assert.equal(ctrl.getAudioStatus().workletStartFailures, 0);
    assert.equal(ctrl.getAudioStatus().workletStartExhausted, false);

    state.destroyed = true;
    ctrl.destroy();
    await audioEngine.destroy();
  }

  // 3. Persistent AudioWorklet failures exhaust cleanly at maxWorkletStartRetries.
  {
    const webAudio = createMockWebAudioHost({ initialState: 'running', failAddModuleCount: 10 });
    const audioEngine = new AudioEngine({
      sampleRate: 48000,
      channels: 2,
      AudioContextCtor: webAudio.MockAudioContext,
      AudioWorkletNodeCtor: webAudio.MockAudioWorkletNode,
      listenTelemetryBroadcast: false,
    });
    const state = { destroyed: false, canvas: null, session: null, activeWasmHandle: null };
    const ctrl = createAudioAndLifecycleController({
      options: { audioWorkletMaxRetries: 2, audioWorkletRetryDelayMs: 0 },
      windowObj: createFakeEventTarget(),
      documentObj: createFakeEventTarget({ visibilityState: 'visible' }),
      navigatorObj: { getGamepads: () => [] },
      hud: null,
      inputBridge: null,
      audioEngine,
      hasExplicitAudioEngine: false,
      hasWebAudioSupport: true,
      resolvedSetInterval: null,
      resolvedClearInterval: null,
      state,
    });

    const res = await ctrl.attemptAutoplayResume({ workletRetryDelayMs: 0 });
    assert.equal(res.ok, false);
    assert.equal(res.reason, 'worklet-retries-exhausted');
    assert.equal(webAudio.getAddModuleAttempts(), 3, '1 initial + 2 retries = 3 total attempts');
    assert.equal(ctrl.getAudioStatus().workletStartExhausted, true);

    // Further calls do not loop infinitely once exhausted.
    const res2 = await ctrl.attemptAutoplayResume({ workletRetryDelayMs: 0 });
    assert.equal(res2.ok, false);
    assert.equal(webAudio.getAddModuleAttempts(), 3);

    state.destroyed = true;
    ctrl.destroy();
    await audioEngine.destroy();
  }

  // 4. destroy() mid-retry cancels pending retry timer cleanly without hanging.
  {
    const timers = createFakeTimers();
    const webAudio = createMockWebAudioHost({ initialState: 'running', failAddModuleCount: 5 });
    const audioEngine = new AudioEngine({
      sampleRate: 48000,
      channels: 2,
      AudioContextCtor: webAudio.MockAudioContext,
      AudioWorkletNodeCtor: webAudio.MockAudioWorkletNode,
      listenTelemetryBroadcast: false,
    });
    const state = { destroyed: false, canvas: null, session: null, activeWasmHandle: null };
    const ctrl = createAudioAndLifecycleController({
      options: {
        audioWorkletMaxRetries: 3,
        audioWorkletRetryDelayMs: 5000,
        setTimeout: timers.setTimeout,
        clearTimeout: timers.clearTimeout,
      },
      windowObj: createFakeEventTarget(),
      documentObj: createFakeEventTarget({ visibilityState: 'visible' }),
      navigatorObj: { getGamepads: () => [] },
      hud: null,
      inputBridge: null,
      audioEngine,
      hasExplicitAudioEngine: false,
      hasWebAudioSupport: true,
      resolvedSetInterval: timers.setInterval,
      resolvedClearInterval: timers.clearInterval,
      state,
    });

    const pendingPromise = ctrl.attemptAutoplayResume();
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(timers.activeTimeoutCount(), 1);

    state.destroyed = true;
    ctrl.destroy();
    assert.equal(timers.activeTimeoutCount(), 0);
    const destroyedRes = await pendingPromise;
    assert.equal(destroyedRes.ok, false);
    assert.equal(destroyedRes.reason, 'destroyed');
    await audioEngine.destroy();
  }
});

test('audio_and_lifecycle: visibilitychange/pagehide preserves active audio and deduplicates shared worker listeners', async () => {
  const timers = createFakeTimers();
  const win = createFakeEventTarget();
  const doc = createFakeEventTarget({ visibilityState: 'visible', hidden: false, pointerLockElement: null });
  const loaderMessages = [];
  let destroyedAudio = false;
  const mockAudioEngine = {
    state: 'running',
    sampleRate: 48000,
    unlockedOnGesture: true,
    sab: createAudioRingSab(4096, 2),
    destroy() {
      destroyedAudio = true;
      this.state = 'closed';
    },
  };
  const state = {
    destroyed: false,
    canvas: null,
    session: null,
    activeWasmHandle: { worker: { postMessage: (m) => loaderMessages.push(m) } },
  };
  const ctrl = createAudioAndLifecycleController({
    options: {},
    windowObj: win,
    documentObj: doc,
    navigatorObj: { getGamepads: () => [{ connected: true, buttons: [{ pressed: false }], axes: [0] }] },
    hud: null,
    inputBridge: null,
    audioEngine: mockAudioEngine,
    hasExplicitAudioEngine: true,
    hasWebAudioSupport: true,
    resolvedSetInterval: timers.setInterval,
    resolvedClearInterval: timers.clearInterval,
    state,
  });

  ctrl.attachVisibilityAndPointerLockLifecycle();
  // pagehide flushes userdata without killing active audio permanently (bfcache-safe).
  win.dispatch('pagehide', { persisted: true });
  assert.equal(destroyedAudio, false);
  assert.equal(mockAudioEngine.state, 'running');
  assert.ok(loaderMessages.some((m) => m.type === 'flush-userdata' && m.reason === 'pagehide'));

  // pageshow re-notifies active state when still running.
  win.dispatch('pageshow', { persisted: true });
  assert.ok(loaderMessages.some((m) => m.type === 'audio-context-state' && m.outputState === 'active'));

  // Shared worker passed to both gpuWorker & audioWorker slots only attaches 1 listener.
  const sharedWorker = createFakeEventTarget();
  let handledCount = 0;
  const ringMgr = createAudioRingManager({
    options: { gpuWorker: sharedWorker, audioWorker: sharedWorker },
    windowObj: win,
    globalObj: {},
    state: {
      destroyed: false,
      audioRingTelemetry: { audioRingAttached: false, audioRingAttachAttempts: 0, audioRingLastReason: null },
    },
    actions: {
      handleWorkerMessage() {
        handledCount += 1;
      },
      ingestAudioRingTelemetry() {},
    },
  });
  ringMgr.attachExternalWorkerListeners();
  assert.equal(sharedWorker.listenerCount('message'), 1);
  sharedWorker.dispatch('message', { data: { type: 'ping' } });
  assert.equal(handledCount, 1);

  ringMgr.destroy();
  assert.equal(sharedWorker.listenerCount('message'), 0);

  state.destroyed = true;
  ctrl.destroy();
  assert.equal(win.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
});

// ---------------------------------------------------------------------------
// 2. config_and_urls.js
// ---------------------------------------------------------------------------

test('config_and_urls: query parsers validate ?hud, ?consoleWasmLog, ?bcpackTables, ?inputScript, ?lowRam, ?ramProfile, ?opfsL2, ?shaderPack and reject injections', () => {
  // ?hud=
  assert.equal(parseHudQuery('?hud=0'), false);
  assert.equal(parseHudQuery('?HUD=false'), false);
  assert.equal(parseHudQuery('?hud=0&hud=1'), true);
  assert.equal(parseHudQuery('?hud=NaN'), null);
  assert.equal(parseHudQuery('?hud=-1'), null);
  assert.equal(parseHudQuery('/index.html'), null);

  // ?consoleWasmLog=
  assert.equal(parseConsoleWasmLogQuery('?consoleWasmLog=1'), true);
  assert.equal(parseConsoleWasmLogQuery('?console_wasm_log=true'), true);
  assert.equal(parseConsoleWasmLogQuery('?consoleWasmLog=1&consoleWasmLog=0'), false);
  assert.equal(parseConsoleWasmLogQuery('?consoleWasmLog=NaN'), false);

  // ?lowRam= & ?ramProfile=
  assert.equal(parseLowRamQuery('?lowRam=1'), true);
  assert.equal(parseLowRamQuery('?low_ram=0'), false);
  assert.equal(parseLowRamQuery('?lowRam=maybe'), null);
  assert.equal(parseMemoryProfileQuery('?ramProfile=LOW'), 'low');
  assert.equal(parseMemoryProfileQuery('?lowRam=1'), 'low');
  assert.equal(parseMemoryProfileQuery('?ramProfile=16gb'), '16gb');
  assert.equal(parseMemoryProfileQuery('?ramProfile=../../etc/passwd'), null);
  assert.equal(parseMemoryProfileQuery('?ramProfile=NaN'), null);

  // ?opfsL2=
  assert.equal(parseOpfsL2Query('?opfsL2=0'), false);
  assert.equal(parseOpfsL2Query('?opfs_l2=1'), true);
  assert.equal(parseOpfsL2Query('?opfsL2=invalid'), null);

  // ?shaderPack=
  assert.equal(parseShaderPackQuery('?shaderPack=/shaders/real.wgsl.pack'), '/shaders/real.wgsl.pack');
  assert.equal(
    parseShaderPackQuery('?shaderPack=https://cdn.local/shaders/pack.wgsl.pack?token=secret'),
    'https://cdn.local/shaders/pack.wgsl.pack'
  );
  for (const badPack of [
    'NaN',
    '-1',
    '0',
    'javascript:alert(1)',
    'file:///C:/Users/alice/game.pack',
    '//evil.example/pack.wgsl.pack',
    '/etc/passwd',
    '/Users/alice/pack.wgsl.pack',
    '~/secret/pack.wgsl.pack',
    'C:\\Users\\alice\\pack.wgsl.pack',
    '/shaders/../etc/passwd',
    '/shaders/%2e%2e/secret.pack',
    'https://cdn.local/shaders/../secret.pack',
    '/shaders/bad\nline.pack',
  ]) {
    assert.equal(
      parseShaderPackQuery(`?shaderPack=${encodeURIComponent(badPack)}`),
      null,
      `parseShaderPackQuery must reject ${JSON.stringify(badPack)}`
    );
  }

  // ?bcpackTables= host-path & double-encoded traversal rejections
  assert.equal(parseBcpackTablesQuery('?bcpackTables=0&bcpack_tables=/boot/tables.pg6bcpak'), '/boot/tables.pg6bcpak');
  for (const badBcpack of [
    '/etc/passwd',
    '/Users/alice/tables.pg6bcpak',
    '/home/dev/tables.pg6bcpak',
    '~/tables.pg6bcpak',
    '//evil.com/tables.pg6bcpak',
    'C:/Windows/win.ini',
    '/data/%2e%2e/secret.pg6bcpak',
    '/data/%252e%252e/secret.pg6bcpak',
    '/data/bad%0aline.pg6bcpak',
    '/data/bad%00null.pg6bcpak',
  ]) {
    assert.equal(
      parseBcpackTablesOption(badBcpack),
      null,
      `parseBcpackTablesOption must reject ${JSON.stringify(badBcpack)}`
    );
  }

  // sanitizeTelemetryUrl & sanitizeSideModuleUrls protocol-relative, tilde, and pre-normalization traversal rejections
  assert.equal(sanitizeTelemetryUrl('//evil.example/a.pack'), null);
  assert.equal(sanitizeTelemetryUrl('~/secret.pack'), null);
  assert.equal(sanitizeTelemetryUrl('https://cdn.local/boot/../secret.pack'), null);
  assert.equal(sanitizeTelemetryUrl('/boot/%252e%252e/secret.pack'), null);
  assert.deepEqual(
    sanitizeSideModuleUrls([
      '//evil.example/shard.wasm',
      '~/shard.wasm',
      'https://cdn.local/boot/../secret.wasm',
      '/boot/shard_0.wasm',
    ]),
    ['/boot/shard_0.wasm']
  );

  // parseBootUrlOptions malformed/NaN/negative values fall back safely
  const badBoot = parseBootUrlOptions('?inputScript=../../evil&streamThresholdMb=-5&dumpPipelines=NaN&allowDumpWrites=2');
  assert.equal(badBoot.inputScript, null);
  assert.equal(badBoot.streamThresholdMb, 64);
  assert.equal(badBoot.dumpPipelines, false);
  assert.equal(badBoot.allowDumpWrites, false);
  assert.equal(badBoot.dumpEndpoint, null);

  // toUrlSearchParams hostile getter & path-only safety
  const hostileLocation = {};
  Object.defineProperty(hostileLocation, 'search', {
    get() {
      throw new Error('SecurityError');
    },
  });
  assert.equal(toUrlSearchParams(hostileLocation), null);
  assert.equal(toUrlSearchParams('/index.html'), null);

  // shouldRelaunchGuest guards NaN/negative max and negative corrupted storage count
  const store = new Map([['pg6.guestRelaunchCount', '-999']]);
  const fakeWin = {
    sessionStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
    },
  };
  assert.equal(shouldRelaunchGuest(fakeWin, 0), false);
  assert.equal(shouldRelaunchGuest(fakeWin, Number.NaN), true);
  assert.equal(store.get('pg6.guestRelaunchCount'), '1', 'negative corrupted count must reset to 0 before incrementing');
  for (let i = 1; i < MAX_GUEST_RELAUNCHES; i += 1) {
    assert.equal(shouldRelaunchGuest(fakeWin, -5), true);
  }
  assert.equal(shouldRelaunchGuest(fakeWin, Number.NaN), false);
});

test('config_and_urls: zero unintended mutations of caller config objects and null-safe resolvers', () => {
  const callerScriptOpts = Object.freeze({ repeat: 2, customTag: 'keep' });
  const anchored = resolveInputScriptStartOptions('chrome-menu-flow', callerScriptOpts);
  assert.notStrictEqual(anchored, callerScriptOpts);
  assert.equal(anchored.repeat, 2);
  assert.equal(anchored.startOn, 'FIRST_VISIBLE_FRAME');

  const unanchored = resolveInputScriptStartOptions('custom-non-anchor', callerScriptOpts);
  assert.notStrictEqual(unanchored, callerScriptOpts);
  assert.deepEqual(unanchored, { repeat: 2, customTag: 'keep' });

  const sourceObj = Object.freeze({
    bootBase: '/boot/',
    shaderPackUrl: '/shaders/real.wgsl.pack',
    pgimUrl: '/etc/passwd', // rejected by sanitizer
    sideModuleUrls: Object.freeze(['/boot/s0.wasm', '//evil.com/s1.wasm']),
  });
  const extracted = extractBootAssetUrls(sourceObj);
  assert.equal(extracted.bootBase, '/boot/');
  assert.equal(extracted.shaderPackUrl, '/shaders/real.wgsl.pack');
  assert.equal(extracted.pgimUrl, undefined);
  assert.deepEqual(extracted.sideModuleUrls, ['/boot/s0.wasm']);

  const dumpSrc = Object.freeze({ dumpPipelines: '1', allowDumpWrites: 'true', dumpEndpoint: '/__pg6_dump' });
  const dumpCfg = resolveDumpConfigOverride(dumpSrc, Object.freeze({}));
  assert.equal(dumpCfg.dumpPipelines, true);
  assert.equal(dumpCfg.allowDumpWrites, true);
  assert.equal(dumpCfg.dumpEndpoint, '/__pg6_dump/');

  const streamSrc = Object.freeze({ streamThresholdMb: 128 });
  const streamCfg = resolveStreamConfigOverride(streamSrc, Object.freeze({ streamThresholdMb: 64, streamThresholdBytes: 64 * 1024 * 1024 }));
  assert.equal(streamCfg.streamThresholdMb, 128);

  // Null/undefined options never throw.
  assert.doesNotThrow(() => {
    resolveDefaultWindow(null);
    resolveDefaultDocument(undefined, null);
    resolveDefaultNavigator(null, null);
    resolveDefaultStorage(null, null, false);
    resolveDefaultFetch(null, null);
    assert.equal(resolveDefaultDataBase(null, null), '/data/');
    assert.equal(resolveDefaultBootBase(undefined, null), '/boot/');
    assert.equal(resolveDefaultGameBase(null, null), '/game/');
  });
});

// ---------------------------------------------------------------------------
// 3. display_and_perf.js
// ---------------------------------------------------------------------------

test('display_and_perf: enforces 100% lossless DPR/mip invariants, zero forced layout reflow in ResizeObserver, and clean fullscreen/destroy teardown', () => {
  // 1. Lossless DPR floor (>= 1.0) even with sub-1 DPR or sub-1 maxDevicePixelRatio.
  const metrics1 = resolveViewportMetrics(
    { clientWidth: 1920, clientHeight: 1080 },
    { devicePixelRatio: 0.5 },
    { maxDevicePixelRatio: 0.25 }
  );
  assert.equal(metrics1.dpr, 1);
  assert.equal(metrics1.width, 1920);
  assert.equal(metrics1.height, 1080);

  const metrics2 = resolveViewportMetrics(
    { clientWidth: 1280, clientHeight: 720 },
    { devicePixelRatio: 1 },
    { devicePixelRatio: 0.5 }
  );
  assert.equal(metrics2.dpr, 1);

  const bounds = resolveDisplayBounds({ screenWidth: 1920, screenHeight: 1080, devicePixelRatio: 0.5 });
  assert.equal(bounds.devicePixelRatio, 1);
  assert.equal(bounds.width, 1920);
  assert.equal(bounds.height, 1080);

  // 2. Perf profile never allows lossy mip capping or DPR downscaling and never mutates caller objects.
  const callerProfile = Object.freeze({
    name: 'low',
    textureMipCap: 3,
    dprCap: 0.5,
    preserveFullQuality: false,
  });
  const cloned = toCloneablePerfProfile(callerProfile);
  assert.equal(cloned.textureMipCap, 0);
  assert.equal(cloned.dprCap, null);
  assert.equal(cloned.preserveFullQuality, true);

  const resolved = resolveBootstrapPerfProfile({
    perfProfile: callerProfile,
    screenWidth: 1920,
    screenHeight: 1080,
    devicePixelRatio: 1,
  });
  assert.equal(resolved.perfProfile.textureMipCap, 0);
  assert.equal(resolved.perfProfile.dprCap, null);
  assert.equal(resolved.perfProfile.preserveFullQuality, true);

  // 3. Zero forced synchronous layout read inside ResizeObserver when entries carry box/rect dimensions.
  let layoutReads = 0;
  const canvas = {};
  Object.defineProperty(canvas, 'clientWidth', {
    get() {
      layoutReads += 1;
      return 1280;
    },
  });
  Object.defineProperty(canvas, 'clientHeight', {
    get() {
      layoutReads += 1;
      return 720;
    },
  });

  const observers = [];
  class MockResizeObserver {
    constructor(cb) {
      this.cb = cb;
      this.observed = [];
      this.unobserved = [];
      this.disconnected = 0;
      observers.push(this);
    }
    observe(el) {
      this.observed.push(el);
    }
    unobserve(el) {
      this.unobserved.push(el);
    }
    disconnect() {
      this.disconnected += 1;
    }
  }

  let rafQueue = [];
  let nextRafId = 1;
  let cancelRafCalls = 0;
  const doc = createFakeEventTarget();
  const win = createFakeEventTarget({
    document: doc,
    devicePixelRatio: 1,
    innerWidth: 1920,
    innerHeight: 1080,
    screen: { width: 1920, height: 1080 },
    ResizeObserver: MockResizeObserver,
    requestAnimationFrame(cb) {
      const id = nextRafId++;
      rafQueue.push({ id, cb });
      return id;
    },
    cancelAnimationFrame(id) {
      cancelRafCalls += 1;
      rafQueue = rafQueue.filter((item) => item.id !== id);
    },
  });

  const resizeCalls = [];
  const state = {
    destroyed: false,
    canvas,
    activeWasmHandle: {
      worker: { postMessage() {} },
      resize(w, h, dpr) {
        resizeCalls.push({ w, h, dpr });
        return true;
      },
    },
    activeSmokeRunner: null,
    viewportWidth: 1280,
    viewportHeight: 720,
    viewportDpr: 1,
    activeDisplayBounds: null,
    activePerfProfile: resolved.perfProfile,
    lastSentDisplayBoundsKey: '',
  };

  const ctrl = createDisplayAndPerfController({
    options: {},
    windowObj: win,
    navigatorObj: null,
    externalIoWorker: null,
    externalGpuWorker: null,
    maxDevicePixelRatio: 0.5, // sub-1 cap must be clamped to >= 1.0
    state,
  });

  ctrl.attachResizeListeners();
  assert.equal(observers.length, 1);
  assert.equal(win.listenerCount('resize'), 1);
  assert.equal(doc.listenerCount('fullscreenchange'), 1);

  // ResizeObserver delivers contentBoxSize -> ZERO clientWidth/clientHeight layout reads!
  observers[0].cb([
    {
      target: canvas,
      contentBoxSize: [{ inlineSize: 2560, blockSize: 1440 }],
    },
  ]);
  assert.equal(layoutReads, 0, 'ResizeObserver with contentBoxSize must perform zero forced layout reads');
  assert.deepEqual(resizeCalls[0], { w: 2560, h: 1440, dpr: 1 });

  // Rapid fullscreenchange events coalesce into a single rAF frame (zero thrash).
  doc.dispatch('fullscreenchange');
  doc.dispatch('fullscreenchange');
  doc.dispatch('fullscreenchange');
  assert.equal(rafQueue.length, 1, 'rapid fullscreenchange events must coalesce into 1 rAF');
  const firstRaf = rafQueue.shift();
  firstRaf.cb();
  assert.equal(resizeCalls.length, 2);

  // reobserveCanvas unobserves old canvas and observes replacement canvas on same observer.
  const replacementCanvas = {};
  ctrl.reobserveCanvas(replacementCanvas, canvas);
  assert.deepEqual(observers[0].unobserved, [canvas]);
  assert.equal(observers[0].observed.at(-1), replacementCanvas);

  // Pending fullscreen rAF is cancelled and all listeners/observers torn down cleanly on destroy().
  doc.dispatch('fullscreenchange');
  assert.equal(rafQueue.length, 1);
  state.destroyed = true;
  ctrl.destroy();
  assert.equal(cancelRafCalls, 1);
  assert.equal(observers[0].disconnected, 1);
  assert.equal(win.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
});

// ---------------------------------------------------------------------------
// 4. runtime_launchers.js
// ---------------------------------------------------------------------------

test('runtime_launchers: hardens overlapping start/restart races, suppresses stale onmessage callbacks, and cleans up leaked workers', async () => {
  const workers = [];
  const channels = [];
  let pendingWorker1Resolve = null;

  class MockBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
      this.onmessageerror = null;
      this.closed = false;
      channels.push(this);
    }
    close() {
      this.closed = true;
    }
  }

  function makeWorker(id, { useOnMessageProp = false } = {}) {
    const posted = [];
    if (useOnMessageProp) {
      const w = {
        id,
        posted,
        terminated: 0,
        onmessage: null,
        onerror: null,
        postMessage(msg) {
          posted.push(msg);
        },
        terminate() {
          this.terminated += 1;
        },
      };
      workers.push(w);
      return w;
    }
    const et = createFakeEventTarget({
      id,
      posted,
      terminated: 0,
      postMessage(msg) {
        posted.push(msg);
      },
      terminate() {
        this.terminated += 1;
      },
    });
    workers.push(et);
    return et;
  }

  const receivedMessages = [];
  let callIndex = 0;
  const state = {
    destroyed: false,
    canvas: { width: 1280, height: 720, clientWidth: 1280, clientHeight: 720 },
    viewportWidth: 1280,
    viewportHeight: 720,
    viewportDpr: 1,
    activeWasmHandle: null,
    activeWasmWorker: null,
    activeSmokeRunner: null,
    wgpuFramesPresented: 0,
    firstPresentNotified: false,
    gpuTelemetry: { presentCount: 0 },
    latestDiscoveredBootAssets: {},
    activeDisplayBounds: null,
    activePerfProfile: null,
    lastSentDisplayBoundsKey: '',
  };

  const launchers = createRuntimeLaunchers({
    options: {},
    windowObj: { BroadcastChannel: MockBroadcastChannel, devicePixelRatio: 1 },
    navigatorObj: {},
    hud: null,
    perfMonitor: { getSnapshot: () => null },
    crashReporter: new CrashReporter(),
    inputBridge: { sab: null },
    audioEngine: { sab: null },
    webgpuAdapterFactory: null,
    createWasmWorker: async () => {
      callIndex += 1;
      if (callIndex === 1) {
        // Slow first worker creation that resolves AFTER launch #2 starts!
        return new Promise((resolve) => {
          pendingWorker1Resolve = () => resolve(makeWorker(1));
        });
      }
      if (callIndex === 2) {
        return makeWorker(2);
      }
      return makeWorker(3, { useOnMessageProp: true });
    },
    loaderUrl: '/loader.js',
    dataBase: '/data/',
    externalIoWorker: null,
    externalGpuWorker: null,
    smokeDemoOptions: {},
    maxDevicePixelRatio: 2,
    swapchainOptions: null,
    resolvedRaf: null,
    resolvedCancelRaf: null,
    now: () => 1000,
    isHudHidden: () => false,
    recordDiscoveredBootAssets: () => {},
    resolveBootForwardFields: () => ({}),
    state,
    actions: {
      resetWasmPerfTracking: () => {},
      handleWorkerMessage: (data) => {
        receivedMessages.push(data);
        return false;
      },
      ingestGpuAdapterFromPayload: () => {},
      ingestLoaderTelemetry: () => {},
      feedBootLog: () => {},
      recordRealWasmPerfUpdate: () => {},
      notifyFirstPresent: () => {},
      isSplashOverlayHolding: () => false,
      updateSplashLoadingAssetsProgress: () => {},
    },
  });

  // 1. Overlapping start #1 (slow) superseded by start #2: slow worker #1 is terminated immediately on resolution!
  const p1 = launchers.startWasmRuntime({});
  const h2 = await launchers.startWasmRuntime({});
  assert.equal(state.activeWasmWorker, workers[0]); // worker id=2 was created first synchronously
  assert.equal(workers[0].id, 2);

  // Now worker #1 finishes late -> must be terminated and p1 must reject cleanly!
  pendingWorker1Resolve();
  await assert.rejects(p1, /superseded/i);
  const worker1 = workers.find((w) => w.id === 1);
  assert.ok(worker1);
  assert.equal(worker1.terminated, 1, 'superseded worker must be terminated with zero leaks');

  // 2. Starting #3 while #2 is still active automatically stops #2 and closes #2's BroadcastChannel!
  const worker2 = workers.find((w) => w.id === 2);
  const channel2 = channels[0];
  const staleChannel2Handler = channel2.onmessage;

  const h3 = await launchers.startWasmRuntime({});
  assert.equal(worker2.terminated, 1, 'prior active worker must be terminated on restart');
  assert.equal(channel2.closed, true, 'prior BroadcastChannel must be closed on restart');
  assert.equal(worker2.listenerCount('message'), 0);

  // Stale callback from old channel #2 or old worker #2 must be completely ignored!
  staleChannel2Handler({ data: { type: 'stale-from-worker2' } });
  worker2.dispatch('message', { data: { type: 'stale-direct-worker2' } });
  assert.equal(receivedMessages.length, 0);

  // 3. Non-EventTarget onmessage-property worker (#3) delivers messages while active and suppresses after stop().
  const worker3 = workers.find((w) => w.id === 3);
  assert.equal(typeof worker3.onmessage, 'function');
  const savedOnMessage3 = worker3.onmessage;
  worker3.onmessage({ data: { type: 'live-from-worker3' } });
  assert.deepEqual(receivedMessages, [{ type: 'live-from-worker3' }]);

  // Invalid NaN/negative resize is rejected cleanly without posting garbage.
  assert.equal(h3.resize(Number.NaN, 720, 1), false);
  assert.equal(h3.resize(1280, -10, 1), false);

  await h3.stop();
  assert.equal(worker3.terminated, 1);
  assert.equal(worker3.onmessage, null, 'onmessage property must be restored/cleared on stop()');
  // Calling previously captured reference after stop() is still a no-op!
  savedOnMessage3({ data: { type: 'stale-from-worker3' } });
  assert.equal(receivedMessages.length, 1);
  assert.equal(h3.resize(1920, 1080, 1), false);
  assert.equal(state.activeWasmHandle, null);
  assert.equal(state.activeWasmWorker, null);
});

test('runtime_launchers: startSmokeDemo destroys superseded GPUDevice on overlapping launch', async () => {
  let resolveAdapter1;
  let device1Destroyed = 0;
  let device2Destroyed = 0;
  let callNum = 0;

  const mockDevice1 = {
    addEventListener() {},
    removeEventListener() {},
    lost: new Promise(() => {}),
    destroy() {
      device1Destroyed += 1;
    },
  };
  const mockDevice2 = {
    addEventListener() {},
    removeEventListener() {},
    lost: new Promise(() => {}),
    destroy() {
      device2Destroyed += 1;
    },
  };

  const state = {
    destroyed: false,
    canvas: {
      width: 640,
      height: 360,
      getContext: () => ({
        configure() {},
        getCurrentTexture: () => ({ createView: () => ({}) }),
      }),
    },
    viewportWidth: 640,
    viewportHeight: 360,
    viewportDpr: 1,
    activeSmokeRunner: null,
  };

  const launchers = createRuntimeLaunchers({
    options: {},
    windowObj: {},
    navigatorObj: {},
    hud: null,
    perfMonitor: null,
    crashReporter: new CrashReporter(),
    inputBridge: { sab: null },
    audioEngine: { sab: null },
    webgpuAdapterFactory: async () => {
      callNum += 1;
      if (callNum === 1) {
        return new Promise((resolve) => {
          resolveAdapter1 = () => resolve({ device: mockDevice1, adapter: null });
        });
      }
      // Second launch rejects after superseding launch #1.
      throw new Error('Adapter #2 unavailable');
    },
    createWasmWorker: null,
    loaderUrl: '/loader.js',
    dataBase: '/data/',
    externalIoWorker: null,
    externalGpuWorker: null,
    smokeDemoOptions: { autoStartLoop: false },
    maxDevicePixelRatio: 2,
    swapchainOptions: null,
    resolvedRaf: null,
    resolvedCancelRaf: null,
    now: () => 1000,
    isHudHidden: () => false,
    recordDiscoveredBootAssets: () => {},
    resolveBootForwardFields: () => ({}),
    state,
    actions: {
      recordGpuAdapter: () => {},
      recordValidationError: () => {},
      notifyFirstPresent: () => {},
      notifyFirstVisibleFrame: () => {},
      isSplashOverlayHolding: () => false,
    },
  });

  const p1 = launchers.startSmokeDemo({});
  await assert.rejects(() => launchers.startSmokeDemo({}), /Adapter #2 unavailable/);
  resolveAdapter1();
  await assert.rejects(p1, /superseded/i);
  assert.equal(device1Destroyed, 1, 'superseded GPUDevice must be destroyed cleanly');
  assert.equal(device2Destroyed, 0);
});
